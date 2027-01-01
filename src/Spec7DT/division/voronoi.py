"""Adaptive 2-D Voronoi binning with correlated pixel noise (Spec7DT 0.19).

Bins grow until a reference reaches ``target_snr`` (Cappellari & Copin 2003), with the
S/N computed from the full noise correlation ``rho`` of the reference band(s):

    Var(sum over B) = sum_{p,q in B} s_p s_q rho(p - q).

White noise would give bins that are too small: for 7DT coadds the error of a bin of
tens of pixels is two to three times the white value.

1. Pixels that reach the target on their own are single-pixel bins and stay so.
2. Accretion: bins are seeded next to the binned area and take the nearest free pixel
   while they stay round. The variance is updated in O(1) per candidate pixel.
3. Pixels of bins below ``0.8 target_snr`` go to the neighbouring bins.
4. Centroidal (CVT) and S/N-weighted (WVT) relaxation. The partition with the most even
   S/N is kept, which can be the accreted one.
5. Every bin is one connected component, also around star masks.
6. Bins still below ``0.8 target_snr`` are merged with a neighbour when that raises the
   lower S/N of the two; an alert counts those that remain.

One bin map per galaxy is applied to all its bands. Afterwards the images are
``(1, n_bins)`` arrays of integrated bin fluxes and errors; the 2-D geometry is in
:class:`VoronoiBinResult`, and in the ``<GAL>_VORBIN`` and ``<GAL>_BINMAP`` HDUs of FITS
catalogues.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_area
from scipy import ndimage
from scipy.spatial import cKDTree

from ..core import AnalysisProduct
from ..noise.correlation import NoiseCorrelation, region_variance
from ..utils.effective_wavelength import voronoi_bin_wavelength_maps
from ..utils.reporting import emit_alert, emit_detail
from ..utils.unit import INVALID_ERROR_FILL
from .binning import current_noise_correlation, noise_correlation_keys

VORBIN_EXTNAME_SUFFIX = "_VORBIN"
BINMAP_EXTNAME_SUFFIX = "_BINMAP"
VORBIN_VERSION = 1
# Value of ``bin_map`` outside the bins.
UNBINNED = -1
# Pixels waiting for reassignment (internal).
_STRANDED = -2
# An accreted bin is kept above this fraction of the target S/N.
_SUCCESS_FRACTION = 0.8
# Variance floor relative to white noise, for a rho that is not positive definite.
_MIN_VARIANCE_FRACTION = 1e-6
# Candidates this close [pixel] to the nearest one compete by S/N.
_DISTANCE_TIE = 0.1
_WCS_CARDS = (
    "WCSAXES", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "PC1_1", "PC1_2", "PC2_1", "PC2_2",
    "CDELT1", "CDELT2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CTYPE1", "CTYPE2",
    "CUNIT1", "CUNIT2", "RADESYS", "EQUINOX", "LONPOLE", "LATPOLE",
)


@dataclass(frozen=True)
class VoronoiBinConfig:
    """Settings of the Voronoi binning (``execute_pipeline(bin=VoronoiBinConfig(...))``).

    target_snr: S/N of the reference in a bin (statistical errors with their correlation).
    reference: ``(observatory, band)``, a list of such pairs, or ``'white'`` for the
        inverse-variance mean of all bands.
    combine: ``'min'`` (every reference band must reach the target) or ``'ivar'`` (their
        inverse-variance mean). Default: ``'ivar'`` for ``'white'``, else ``'min'``.
    cvt / wvt / max_cvt_iter / cvt_tol: centroidal relaxation, its S/N weighting, and the
        largest number of iterations and generator shift [pixel] at which it stops.
    roundness_max: largest roundness of a growing bin (0 is a disk).
    connectivity: 4 or 8, for the growth and the connected-bin rule.
    min_pixel_snr: leave out pixels with a lower reference S/N.
    max_bin_pixels: largest bin made by the accretion.
    min_valid_band_fraction: a pixel is binned when this fraction of the bands is valid.
    strict_validity: a bin with an invalid pixel in a band is invalid in that band, as in
        the square binning. Otherwise its flux and error are scaled by the pixels of the bin
        over its valid pixels, and it is invalid below ``min_bin_coverage``.
    min_bin_coverage: smallest fraction of valid pixels of a bin with
        ``strict_validity=False``.
    """

    target_snr: float = 20.0
    reference: str | tuple[str, str] | Sequence[tuple[str, str]] = "white"
    combine: Literal["min", "ivar"] | None = None
    cvt: bool = True
    wvt: bool = True
    max_cvt_iter: int = 30
    cvt_tol: float = 1e-3
    roundness_max: float = 0.3
    connectivity: Literal[4, 8] = 4
    min_pixel_snr: float | None = None
    max_bin_pixels: int | None = None
    min_valid_band_fraction: float = 0.5
    strict_validity: bool = True
    min_bin_coverage: float = 0.8

    def __post_init__(self):
        for name in (
            "target_snr", "max_cvt_iter", "cvt_tol", "roundness_max", "connectivity",
            "min_pixel_snr", "max_bin_pixels", "min_valid_band_fraction", "min_bin_coverage",
        ):
            if isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f"{name} must be a number, got {getattr(self, name)!r}")

        def positive(name):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a finite number above 0, got {value!r}")
            object.__setattr__(self, name, value)

        for name in ("target_snr", "roundness_max", "cvt_tol", "min_valid_band_fraction",
                     "min_bin_coverage"):
            positive(name)
        for name in ("min_valid_band_fraction", "min_bin_coverage"):
            if getattr(self, name) > 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        object.__setattr__(self, "reference", _normalize_reference(self.reference))
        combine = self.combine
        if combine is None:
            combine = "ivar" if self.reference == "white" else "min"
        if combine not in {"min", "ivar"}:
            raise ValueError("combine must be 'min', 'ivar' or None")
        if self.reference == "white" and combine == "min":
            raise ValueError("reference='white' requires combine='ivar' (or combine=None)")
        object.__setattr__(self, "combine", combine)
        if self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        object.__setattr__(self, "connectivity", int(self.connectivity))
        if int(self.max_cvt_iter) != self.max_cvt_iter or self.max_cvt_iter < 0:
            raise ValueError("max_cvt_iter must be an integer >= 0")
        object.__setattr__(self, "max_cvt_iter", int(self.max_cvt_iter))
        if self.max_bin_pixels is not None:
            if int(self.max_bin_pixels) != self.max_bin_pixels or self.max_bin_pixels < 1:
                raise ValueError("max_bin_pixels must be None or an integer >= 1")
            object.__setattr__(self, "max_bin_pixels", int(self.max_bin_pixels))
        if self.min_pixel_snr is not None:
            value = float(self.min_pixel_snr)
            if not math.isfinite(value):
                raise ValueError("min_pixel_snr must be None or a finite number")
            object.__setattr__(self, "min_pixel_snr", value)
        for name in ("cvt", "wvt", "strict_validity"):
            object.__setattr__(self, name, bool(getattr(self, name)))

    @classmethod
    def from_value(cls, value) -> "VoronoiBinConfig | None":
        """A config from a config, a mapping of its fields, or ``None``."""
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(**dict(value))
        raise TypeError("voronoi_config must be a VoronoiBinConfig, a mapping, or None")

    @property
    def reference_summary(self) -> str:
        if self.reference == "white":
            return "white"
        return ",".join(f"{observatory}/{band}" for observatory, band in self.reference)


def _normalize_reference(reference):
    """``'white'`` or a tuple of ``(observatory, band)`` string pairs."""
    message = "reference must be 'white', an (observatory, band) pair, or a list of pairs"
    if isinstance(reference, str):
        if reference.strip().casefold() == "white":
            return "white"
        raise ValueError(f"{message}, got {reference!r}")
    if not isinstance(reference, Sequence):
        raise TypeError(message)
    items = list(reference)
    if len(items) == 2 and all(isinstance(item, str) for item in items):
        items = [tuple(items)]
    if not items:
        raise ValueError(f"{message}; it is empty")
    pairs = []
    for item in items:
        if isinstance(item, str) or not isinstance(item, Sequence) or len(item) != 2:
            raise TypeError(f"{message}, got {item!r}")
        observatory, band = item
        if not (isinstance(observatory, str) and isinstance(band, str)
                and observatory.strip() and band.strip()):
            raise ValueError(f"{message} of non-empty names, got {item!r}")
        if (observatory, band) not in pairs:
            pairs.append((observatory, band))
    return tuple(pairs)


@dataclass
class VoronoiBinResult:
    """Voronoi bins of one galaxy.

    ``bin_map`` is the ``(ny, nx)`` int32 map of bin ids (-1 outside the bins); the other
    arrays have one entry per bin. ``x_cen``/``y_cen`` are 0-based pixel positions
    weighted with the reference flux, ``ra``/``dec`` are ICRS degrees, and ``ref_snr`` is
    the reference S/N with correlated noise.
    """

    galaxy: str
    bin_map: np.ndarray
    n_bins: int
    x_cen: np.ndarray
    y_cen: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    n_pixels: np.ndarray
    area_arcsec2: np.ndarray
    ref_snr: np.ndarray
    wcs_header: fits.Header
    pixel_area_arcsec2: float
    target_snr: float
    reference_summary: str
    combine: str
    connectivity: int = 4
    cvt: bool = True
    wvt: bool = True

    @property
    def shape_2d(self) -> tuple[int, int]:
        return (int(self.bin_map.shape[0]), int(self.bin_map.shape[1]))

    def to_dataframe(self) -> pd.DataFrame:
        """The ``<GAL>_VORBIN`` table: one row per bin."""
        return pd.DataFrame({
            "bin_id": np.arange(self.n_bins, dtype=np.int32),
            "x_cen": np.asarray(self.x_cen, dtype=np.float64),
            "y_cen": np.asarray(self.y_cen, dtype=np.float64),
            "ra": np.asarray(self.ra, dtype=np.float64),
            "dec": np.asarray(self.dec, dtype=np.float64),
            "n_pixels": np.asarray(self.n_pixels, dtype=np.int32),
            "area_arcsec2": np.asarray(self.area_arcsec2, dtype=np.float64),
            "ref_snr": np.asarray(self.ref_snr, dtype=np.float64),
        })

    def to_hdus(self, safe_name_fn=str) -> list:
        """``[<GAL>_VORBIN table, <GAL>_BINMAP image]`` (neither has a GALAXY card)."""
        name = str(safe_name_fn(self.galaxy)).upper()
        table = fits.table_to_hdu(Table.from_pandas(self.to_dataframe()))
        table.name = f"{name}{VORBIN_EXTNAME_SUFFIX}"
        for column, unit in (
            ("x_cen", "pixel"), ("y_cen", "pixel"), ("ra", "deg"), ("dec", "deg"),
            ("area_arcsec2", "arcsec2"),
        ):
            table.columns[column].unit = unit
        ny, nx = self.shape_2d
        table.header["VBGAL"] = (str(self.galaxy), "Galaxy of these Voronoi bins")
        table.header["VBVER"] = (VORBIN_VERSION, "Voronoi table version")
        table.header["VBNY"] = (ny, "BINMAP rows")
        table.header["VBNX"] = (nx, "BINMAP columns")
        table.header["VBNBINS"] = (int(self.n_bins), "Number of Voronoi bins")
        table.header["VBTSNR"] = (float(self.target_snr), "Target S/N")
        table.header["VBREF"] = str(self.reference_summary)
        table.header["VBCOMB"] = (str(self.combine), "Reference combination")
        table.header["VBCONN"] = (int(self.connectivity), "Pixel connectivity")
        table.header["VBCVT"] = (bool(self.cvt), "Centroidal relaxation")
        table.header["VBWVT"] = (bool(self.wvt), "S/N-weighted relaxation")
        table.header["VBPXAREA"] = (float(self.pixel_area_arcsec2), "BINMAP pixel area [arcsec2]")

        image = fits.ImageHDU(
            np.asarray(self.bin_map, dtype=np.int32),
            header=self.wcs_header.copy(),
            name=f"{name}{BINMAP_EXTNAME_SUFFIX}",
        )
        image.header["OBJECT"] = str(self.galaxy)
        image.header["VBGAL"] = (str(self.galaxy), "Galaxy of this bin map")
        image.header["VBVER"] = (VORBIN_VERSION, "Voronoi table version")
        image.header["VBNBINS"] = (int(self.n_bins), "Number of Voronoi bins")
        image.header["VBUNBIN"] = (UNBINNED, "Value outside the bins")
        image.header["BUNIT"] = "bin_id"
        return [table, image]

    def paint_2d(self, values_1d, *, per_pixel=False, fill_value=np.nan) -> np.ndarray:
        """Put one value per bin on the 2-D grid.

        ``per_pixel=True`` divides by the pixels of each bin, which turns integrated
        fluxes (and their errors) into a surface brightness per pixel.
        """
        values = np.asarray(values_1d).ravel()
        if values.size != self.n_bins:
            raise ValueError(f"expected one value per bin ({self.n_bins}), got {values.size}")
        return paint_bins(
            self.bin_map, values, self.n_pixels if per_pixel else None, fill_value
        )


def paint_bins(bin_map, values, n_pixels=None, fill_value=np.nan):
    """Map per-bin ``values`` (divided by ``n_pixels`` when given) onto ``bin_map``."""
    values = np.asarray(values)
    if n_pixels is not None:
        values = np.asarray(values, dtype=np.float64) / np.asarray(n_pixels, dtype=np.float64)
    if isinstance(fill_value, float) and not np.issubdtype(values.dtype, np.floating):
        values = values.astype(np.float64)
    bin_map = np.asarray(bin_map)
    inside = bin_map >= 0
    image = np.full(bin_map.shape, fill_value, dtype=values.dtype)
    image[inside] = values[bin_map[inside]]
    return image


# ---------------------------------------------------------------------------
# Correlated noise
# ---------------------------------------------------------------------------

@dataclass
class _Channel:
    """One reference image; ``flux`` and ``sigma`` are 0 outside its valid pixels."""

    flux: np.ndarray
    sigma: np.ndarray
    rho: np.ndarray


class _BinAccumulator:
    """Flux sums and correlated variances of one growing bin.

    ``potential[y, x] = sum_q s_q rho(p - q)`` over the pixels ``q`` of the bin makes the
    variance with one more pixel an O(1) expression. ``reset`` clears only the touched
    area, so the arrays are allocated once.
    """

    def __init__(self, channels):
        self.channels = channels
        self.shape = channels[0].flux.shape
        self.half = [channel.rho.shape[0] // 2 for channel in channels]
        self.potential = [np.zeros(self.shape) for _ in channels]
        self.flux = [0.0] * len(channels)
        self.variance = [0.0] * len(channels)
        self.white = [0.0] * len(channels)
        self._box = None

    def reset(self):
        if self._box is not None:
            y0, y1, x0, x1 = self._box
            for half, potential in zip(self.half, self.potential):
                potential[max(0, y0 - half):y1 + half + 1, max(0, x0 - half):x1 + half + 1] = 0.0
        self._box = None
        for values in (self.flux, self.variance, self.white):
            values[:] = [0.0] * len(values)

    def add(self, y, x):
        ny, nx = self.shape
        for index, channel in enumerate(self.channels):
            sigma = float(channel.sigma[y, x])
            self.variance[index] += sigma * (
                sigma * float(channel.rho[self.half[index], self.half[index]])
                + 2.0 * float(self.potential[index][y, x])
            )
            self.white[index] += sigma * sigma
            self.flux[index] += float(channel.flux[y, x])
            half = self.half[index]
            y0, y1 = max(0, y - half), min(ny, y + half + 1)
            x0, x1 = max(0, x - half), min(nx, x + half + 1)
            self.potential[index][y0:y1, x0:x1] += sigma * channel.rho[
                y0 - y + half:y1 - y + half, x0 - x + half:x1 - x + half
            ]
        box = self._box
        self._box = (y, y, x, x) if box is None else (
            min(box[0], y), max(box[1], y), min(box[2], x), max(box[3], x)
        )

    def snr(self):
        return min(
            flux / math.sqrt(max(variance, _MIN_VARIANCE_FRACTION * white))
            for flux, variance, white in zip(self.flux, self.variance, self.white)
        )

    def snr_with(self, y, x):
        """S/N of the bin with each of the candidate pixels ``(y, x)`` added."""
        result = None
        for index, channel in enumerate(self.channels):
            sigma = channel.sigma[y, x]
            center = float(channel.rho[self.half[index], self.half[index]])
            variance = self.variance[index] + sigma * (
                sigma * center + 2.0 * self.potential[index][y, x]
            )
            white = self.white[index] + sigma * sigma
            snr = (self.flux[index] + channel.flux[y, x]) / np.sqrt(
                np.maximum(variance, _MIN_VARIANCE_FRACTION * white)
            )
            result = snr if result is None else np.minimum(result, snr)
        return result


def correlated_bin_variances(bin_map, n_bins, sigmas, rhos):
    """``sum_{p,q in bin} s_p s_q rho(p - q)`` of every bin, for several images at once.

    The same as :func:`~Spec7DT.noise.region_variance` per bin; the pixel pairs are found
    once per lag and shared by all images. Returns an ``(n_images, n_bins)`` array. Pixels
    with a non-finite sigma do not count.
    """
    bin_map = np.asarray(bin_map)
    inside = bin_map >= 0
    sigmas = [np.where(inside & np.isfinite(sigma), sigma, 0.0).ravel() for sigma in sigmas]
    rhos = [np.asarray(rho, dtype=np.float64) for rho in rhos]
    halves = [rho.shape[0] // 2 for rho in rhos]
    members = np.flatnonzero(inside)
    labels = bin_map.ravel()
    variances = np.stack([
        rho[half, half] * np.bincount(labels[members], sigma[members] ** 2, minlength=n_bins)
        for sigma, rho, half in zip(sigmas, rhos, halves)
    ])
    reach = max(halves)
    counts = np.bincount(labels[members], minlength=n_bins)
    if reach == 0 or members.size == 0 or counts.max() < 2:
        return variances
    # Only bins with several pixels have pairs; lags cannot exceed their extent.
    multiple = inside & (counts[np.where(inside, bin_map, 0)] > 1)
    boxes = [box for box in ndimage.find_objects(np.where(multiple, bin_map + 1, 0)) if box]
    height = max(box[0].stop - box[0].start for box in boxes)
    width = max(box[1].stop - box[1].start for box in boxes)
    rows, columns = np.flatnonzero(multiple.any(axis=1)), np.flatnonzero(multiple.any(axis=0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    window = np.where(multiple, bin_map, UNBINNED)[y0:y1, x0:x1]
    position = np.arange(bin_map.size).reshape(bin_map.shape)[y0:y1, x0:x1]
    ny, nx = window.shape
    for dy in range(0, min(reach, height - 1) + 1):
        limit = min(reach, width - 1)
        for dx in range(-limit if dy else 1, limit + 1):
            used = []
            for index, (rho, half) in enumerate(zip(rhos, halves)):
                if dy > half or abs(dx) > half:
                    continue
                value = rho[half + dy, half + dx] + rho[half - dy, half - dx]
                if value != 0:
                    used.append((index, value))
            if not used:
                continue
            first = (slice(0, ny - dy), slice(max(0, -dx), nx - max(0, dx)))
            second = (slice(dy, ny), slice(max(0, dx), nx - max(0, -dx)))
            same = (window[first] == window[second]) & (window[first] >= 0)
            p = position[first][same]
            if p.size == 0:
                continue
            q = position[second][same]
            bins = labels[p]
            for index, value in used:
                sigma = sigmas[index]
                variances[index] += value * np.bincount(
                    bins, sigma[p] * sigma[q], minlength=n_bins
                )
    return variances


def unit_sigma_map(bin_map, shape, bin_ids, errors, rho):
    """Pixel error map that gives back the bin errors, with a constant error in each bin.

    For catalogues read from a file, where the pixel errors are not known. Bins not in
    ``bin_ids`` are NaN.
    """
    bin_map = np.asarray(bin_map, dtype=np.int64).reshape(shape)
    n_bins = max(int(bin_map.max()) + 1, 1)
    unit = correlated_bin_variances(bin_map, n_bins, [np.ones(bin_map.shape)], [rho])[0]
    counts = np.bincount(bin_map[bin_map >= 0], minlength=n_bins)
    # A rho that is not positive definite: use the white value.
    unit = np.where(unit > 0, unit, np.maximum(counts, 1))
    values = np.full(n_bins, np.nan)
    values[np.asarray(bin_ids, dtype=np.int64)] = errors
    return paint_bins(bin_map, values / np.sqrt(unit))


# ---------------------------------------------------------------------------
# Tessellation
# ---------------------------------------------------------------------------

def _offsets(connectivity):
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    return steps


def _structure(connectivity):
    return ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)


def accrete_bins(domain, snr, channels, config, locked):
    """First partition: bin ids, ``-2`` for pixels of bins that stay too faint, ``-1`` outside.

    The ``locked`` pixels are the first bins; no growing bin takes them.
    """
    ny, nx = domain.shape
    steps = _offsets(config.connectivity)
    target = config.target_snr
    roundness = 1.0 + config.roundness_max
    bin_map = np.full(domain.shape, UNBINNED, dtype=np.int32)
    free = domain & ~locked
    queued = np.zeros(domain.shape, dtype=bool)
    remaining_y, remaining_x = np.nonzero(free)
    remaining_snr = snr[remaining_y, remaining_x]
    frontier_y = np.empty(remaining_y.size + 8, dtype=np.int64)
    frontier_x = np.empty(remaining_y.size + 8, dtype=np.int64)
    first_x = np.zeros(ny, dtype=np.int64)
    last_x = np.zeros(ny, dtype=np.int64)
    accumulator = _BinAccumulator(channels)
    locked_y, locked_x = np.nonzero(locked)
    n_bins = total_count = int(locked_y.size)
    bin_map[locked_y, locked_x] = np.arange(n_bins)
    total_y, total_x = float(locked_y.sum()), float(locked_x.sum())

    while True:
        keep = free[remaining_y, remaining_x]
        if not keep.all():
            remaining_y, remaining_x = remaining_y[keep], remaining_x[keep]
            remaining_snr = remaining_snr[keep]
        if remaining_y.size == 0:
            break
        # Seed: the brightest pixel, then the free pixel nearest to everything binned.
        # Pixels are in (y, x) order, so argmax breaks ties that way.
        if total_count == 0:
            seed = int(np.argmax(remaining_snr))
        else:
            distance = (remaining_y - total_y / total_count) ** 2 + (
                remaining_x - total_x / total_count
            ) ** 2
            nearest = np.flatnonzero(distance <= distance.min() + 1e-9)
            seed = int(nearest[np.argmax(remaining_snr[nearest])])

        y, x = int(remaining_y[seed]), int(remaining_x[seed])
        accumulator.reset()
        pixels_y, pixels_x = [], []
        sum_y = sum_x = 0.0
        size = waiting = 0
        top, bottom = y, y
        current = -np.inf
        while True:
            # Add (y, x) to the bin.
            free[y, x] = False
            accumulator.add(y, x)
            pixels_y.append(y)
            pixels_x.append(x)
            sum_y += y
            sum_x += x
            if size == 0:
                first_x[y] = last_x[y] = x
            elif y < top or y > bottom:
                # With 4- or 8-connected growth a new row is next to the old ones.
                first_x[y] = last_x[y] = x
            else:
                first_x[y], last_x[y] = min(first_x[y], x), max(last_x[y], x)
            top, bottom = min(top, y), max(bottom, y)
            size += 1
            current = accumulator.snr()
            if current >= target or (
                config.max_bin_pixels is not None and size >= config.max_bin_pixels
            ):
                break
            for dy, dx in steps:
                ky, kx = y + dy, x + dx
                if 0 <= ky < ny and 0 <= kx < nx and free[ky, kx] and not queued[ky, kx]:
                    queued[ky, kx] = True
                    frontier_y[waiting], frontier_x[waiting] = ky, kx
                    waiting += 1
            if waiting == 0:
                break

            # Candidates that keep the bin round. The farthest pixel is at a row end.
            candidate_y, candidate_x = frontier_y[:waiting], frontier_x[:waiting]
            center_y, center_x = sum_y / size, sum_x / size
            offset_y, offset_x = candidate_y - center_y, candidate_x - center_x
            distance = np.hypot(offset_y, offset_x)
            rows = np.arange(top, bottom + 1)
            edge_y = np.concatenate([rows, rows])
            edge_x = np.concatenate([first_x[top:bottom + 1], last_x[top:bottom + 1]])
            radius = float(np.hypot(edge_y - center_y, edge_x - center_x).max())
            limit = roundness * math.sqrt((size + 1) / math.pi)
            shift = distance / (size + 1)
            own = distance - shift
            usable = np.maximum(radius + shift, own) <= limit
            unsure = np.flatnonzero(~usable & (np.maximum(radius - shift, own) <= limit))
            if unsure.size:
                new_y = center_y + offset_y[unsure] / (size + 1)
                new_x = center_x + offset_x[unsure] / (size + 1)
                farthest = np.hypot(
                    edge_y[:, None] - new_y[None, :], edge_x[:, None] - new_x[None, :]
                ).max(axis=0)
                usable[unsure] = np.maximum(farthest, own[unsure]) <= limit
            choice = np.flatnonzero(usable)
            if choice.size == 0:
                break
            gain = accumulator.snr_with(candidate_y[choice], candidate_x[choice])
            if current > 0 and gain.max() < 0.5 * current:
                break
            near = np.flatnonzero(distance[choice] <= distance[choice].min() + _DISTANCE_TIE)
            best = near[0] if near.size == 1 else near[np.lexsort((
                candidate_x[choice[near]], candidate_y[choice[near]], -gain[near]
            ))[0]]
            picked = int(choice[best])
            y, x = int(candidate_y[picked]), int(candidate_x[picked])
            waiting -= 1
            frontier_y[picked], frontier_x[picked] = frontier_y[waiting], frontier_x[waiting]
            queued[y, x] = False

        queued[frontier_y[:waiting], frontier_x[:waiting]] = False
        total_y += sum_y
        total_x += sum_x
        total_count += size
        if current >= target or current >= _SUCCESS_FRACTION * target:
            bin_map[pixels_y, pixels_x] = n_bins
            n_bins += 1
        else:
            bin_map[pixels_y, pixels_x] = _STRANDED
    return bin_map, n_bins


def _centroids(bin_map, n_bins, weight=None):
    y, x = np.nonzero(bin_map >= 0)
    labels = bin_map[y, x]
    weights = np.ones(labels.size) if weight is None else weight[y, x]
    total = np.bincount(labels, weights, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (
            np.bincount(labels, weights * y, minlength=n_bins) / total,
            np.bincount(labels, weights * x, minlength=n_bins) / total,
        )


def reassign_stranded(bin_map, n_bins, connectivity, locked=None):
    """Give ``-2`` pixels to touching bins, in waves, nearest centroid first (in place).

    ``locked`` pixels (single-pixel bins) take no others. Areas that touch no bin become
    bins of their own. Returns the number of bins.
    """
    ny, nx = bin_map.shape
    center_y, center_x = _centroids(bin_map, n_bins)
    if locked is None:
        locked = np.zeros(bin_map.shape, dtype=bool)
    steps = _offsets(connectivity)
    waiting_y, waiting_x = np.nonzero(bin_map == _STRANDED)
    while waiting_y.size:
        best = np.full(waiting_y.size, np.inf)
        chosen = np.full(waiting_y.size, _STRANDED, dtype=np.int64)
        for dy, dx in steps:
            ky, kx = waiting_y + dy, waiting_x + dx
            inside = (ky >= 0) & (ky < ny) & (kx >= 0) & (kx < nx)
            neighbour = np.full(waiting_y.size, _STRANDED, dtype=np.int64)
            neighbour[inside] = np.where(
                locked[ky[inside], kx[inside]], _STRANDED, bin_map[ky[inside], kx[inside]]
            )
            touching = np.flatnonzero(neighbour >= 0)
            labels = neighbour[touching]
            distance = np.hypot(
                waiting_y[touching] - center_y[labels], waiting_x[touching] - center_x[labels]
            )
            better = (distance < best[touching]) | (
                (distance == best[touching]) & (labels < chosen[touching])
            )
            best[touching[better]] = distance[better]
            chosen[touching[better]] = labels[better]
        assigned = chosen >= 0
        if not assigned.any():
            break
        bin_map[waiting_y[assigned], waiting_x[assigned]] = chosen[assigned]
        waiting_y, waiting_x = waiting_y[~assigned], waiting_x[~assigned]
    if waiting_y.size:
        islands, count = ndimage.label(bin_map == _STRANDED, structure=_structure(connectivity))
        island = islands > 0
        bin_map[island] = n_bins + islands[island] - 1
        n_bins += count
    return n_bins


def _nearest_generators(points, generators, scale=None):
    """Index of the generator minimizing ``|r - g|^2 / scale^2`` for every point."""
    tree = cKDTree(generators)
    if scale is None or np.ptp(scale) == 0:
        return tree.query(points)[1]
    count = min(16, len(generators))
    distance, index = tree.query(points, k=count)
    metric = distance / scale[index]
    best = np.argmin(metric, axis=1)
    rows = np.arange(len(points))
    result = index[rows, best]
    if count < len(generators):
        # A generator beyond the k nearest can only win with a larger scale.
        unsure = np.flatnonzero(distance[:, -1] / scale.max() < metric[rows, best])
        for start in range(0, unsure.size, 2048):
            part = unsure[start:start + 2048]
            full = np.hypot(
                points[part, None, 0] - generators[None, :, 0],
                points[part, None, 1] - generators[None, :, 1],
            ) / scale
            result[part] = np.argmin(full, axis=1)
    return result


def _bin_snr(bin_map, n_bins, channels):
    """Reference S/N of every bin with correlated noise."""
    inside = bin_map >= 0
    labels = bin_map[inside]
    variances = correlated_bin_variances(
        bin_map, n_bins, [channel.sigma for channel in channels],
        [channel.rho for channel in channels],
    )
    result = np.full(n_bins, np.inf)
    for channel, variance in zip(channels, variances):
        flux = np.bincount(labels, channel.flux[inside], minlength=n_bins)
        white = np.bincount(labels, channel.sigma[inside] ** 2, minlength=n_bins)
        result = np.minimum(
            result, flux / np.sqrt(np.maximum(variance, _MIN_VARIANCE_FRACTION * white))
        )
    return result


def _partition_score(bin_snr, target):
    """How uneven a partition is (lower is better): S/N scatter plus the share of faint bins."""
    ratio = np.maximum(bin_snr, 0.01 * target) / target
    return float(np.std(np.log(ratio)) + np.mean(ratio < _SUCCESS_FRACTION))


def relax_bins(bin_map, n_bins, locked, snr, channels, config):
    """CVT/WVT relaxation of the bins outside ``locked`` pixels; returns ``(map, n_bins)``.

    Of the input partition and all iterations, the one with the best
    :func:`_partition_score` is returned.
    """
    movable = (bin_map >= 0) & ~locked
    labels = np.unique(bin_map[movable])
    y, x = np.nonzero(movable)
    points = np.column_stack([y, x]).astype(np.float64)
    target = config.target_snr
    density = np.maximum(snr[y, x], 0.05 * target) ** 4
    current = np.searchsorted(labels, bin_map[y, x])

    def generators_of(assignment, count):
        total = np.bincount(assignment, density, minlength=count)
        return np.column_stack([
            np.bincount(assignment, density * points[:, axis], minlength=count) / total
            for axis in (0, 1)
        ])

    def compact(assignment, *arrays):
        """Drop generators without pixels."""
        used, assignment = np.unique(assignment, return_inverse=True)
        return assignment.ravel(), [array[used] for array in arrays]

    generators = generators_of(current, labels.size)
    scale = np.ones(labels.size)
    partial = np.full(bin_map.shape, UNBINNED, dtype=np.int32)

    def snr_of(assignment, count):
        partial[y, x] = assignment
        return _bin_snr(partial, count, channels)

    best, best_count, best_score = current, labels.size, np.inf
    if labels.size > 1:
        bin_snr = snr_of(current, labels.size)
        best_score = _partition_score(bin_snr, target)
    # A single bin has nothing to relax, but the locked pixels still leave it.
    for iteration in range(config.max_cvt_iter if labels.size > 1 else 0):
        if config.wvt and iteration > 0:
            ratio = (target / np.maximum(bin_snr, 0.1 * target)) ** 0.25
            scale = scale * np.clip(ratio, 0.7, 1.4)
            scale = scale / np.median(scale)
            current = _nearest_generators(points, generators, scale)
            if np.bincount(current, minlength=len(generators)).min() == 0:
                current = _nearest_generators(points, generators)
        else:
            current = _nearest_generators(points, generators)
        previous = generators
        if np.bincount(current, minlength=len(generators)).min() == 0:
            current, (previous, scale) = compact(current, previous, scale)
        generators = generators_of(current, len(previous))
        bin_snr = snr_of(current, len(previous))
        score = _partition_score(bin_snr, target)
        if score <= best_score:
            best, best_count, best_score = current, len(previous), score
        if np.hypot(*(generators - previous).T).max() < config.cvt_tol:
            break

    result = np.full(bin_map.shape, UNBINNED, dtype=np.int32)
    result[y, x] = best
    count = best_count
    fixed_y, fixed_x = np.nonzero(locked)
    result[fixed_y, fixed_x] = count + np.arange(fixed_y.size)
    return result, count + fixed_y.size


def strand_fragments(bin_map, flux, connectivity):
    """Keep the largest connected part of every bin; the rest becomes ``-2`` (in place)."""
    structure = _structure(connectivity)
    boxes = ndimage.find_objects(np.where(bin_map >= 0, bin_map + 1, 0))
    for index, box in enumerate(boxes):
        if box is None:
            continue
        member = bin_map[box] == index
        parts, count = ndimage.label(member, structure=structure)
        if count < 2:
            continue
        sizes = np.bincount(parts.ravel(), minlength=count + 1)[1:]
        fluxes = np.bincount(parts.ravel(), flux[box].ravel(), minlength=count + 1)[1:]
        kept = np.lexsort((-fluxes, -sizes))[0] + 1
        bin_map[box][member & (parts != kept)] = _STRANDED


def merge_faint_bins(bin_map, n_bins, locked, channels, config):
    """Merge bins below ``0.8 target_snr`` with a neighbour (in place); returns ``n_bins``.

    Faintest first. A merger must raise the lower S/N of the two and respect
    ``max_bin_pixels``; among those, the one ending nearest to the target is taken.
    ``locked`` pixels take no part.
    """
    target = config.target_snr
    limit = _SUCCESS_FRACTION * target
    bin_snr = _bin_snr(bin_map, n_bins, channels)
    movable = np.ones(n_bins, dtype=bool)
    movable[bin_map[locked]] = False
    heap = [(value, index) for index, value in enumerate(bin_snr) if movable[index] and value < limit]
    if not heap:
        return n_bins
    heapq.heapify(heap)

    ny, nx = bin_map.shape
    neighbours = [set() for _ in range(n_bins)]
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1))[:2 if config.connectivity == 4 else 4]:
        first = bin_map[:ny - dy, max(0, -dx):nx - max(0, dx)]
        second = bin_map[dy:, max(0, dx):nx - max(0, -dx)]
        touching = (first >= 0) & (second >= 0) & (first != second)
        for a, b in np.unique(np.column_stack([first[touching], second[touching]]), axis=0):
            if movable[a] and movable[b]:
                neighbours[a].add(int(b))
                neighbours[b].add(int(a))
    flat = bin_map.ravel()
    order = np.argsort(flat, kind="stable")
    starts = np.searchsorted(flat[order], np.arange(n_bins + 1))
    members = [order[starts[index]:starts[index + 1]] for index in range(n_bins)]

    def snr_of(pixels):
        y, x = np.unravel_index(pixels, bin_map.shape)
        box = (slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1))
        inside = np.zeros((box[0].stop - box[0].start, box[1].stop - box[1].start), dtype=bool)
        inside[y - box[0].start, x - box[1].start] = True
        result = np.inf
        for channel in channels:
            variance = region_variance(channel.sigma[box], inside, channel.rho, clip=False)
            white = float(np.sum(channel.sigma[y, x] ** 2))
            result = min(result, float(channel.flux[y, x].sum()) / math.sqrt(
                max(variance, _MIN_VARIANCE_FRACTION * white)
            ))
        return result

    alive = np.ones(n_bins, dtype=bool)
    while heap:
        value, index = heapq.heappop(heap)
        if not alive[index] or value != bin_snr[index]:
            continue
        best = None
        for other in sorted(neighbours[index]):
            size = members[index].size + members[other].size
            if config.max_bin_pixels is not None and size > config.max_bin_pixels:
                continue
            merged = snr_of(np.concatenate([members[index], members[other]]))
            if merged <= min(value, bin_snr[other]):
                continue
            distance = abs(math.log(max(merged, 0.01 * target) / target))
            if best is None or distance < best[0]:
                best = (distance, other, merged)
        if best is None:
            continue
        _, other, merged = best
        members[other] = np.concatenate([members[other], members[index]])
        alive[index] = False
        bin_snr[other] = merged
        for near in neighbours[index]:
            neighbours[near].discard(index)
            if near != other:
                neighbours[near].add(other)
                neighbours[other].add(near)
        if merged < limit:
            heapq.heappush(heap, (merged, other))
    for rank, index in enumerate(np.flatnonzero(alive)):
        flat[members[index]] = rank
    return int(np.count_nonzero(alive))


def tessellate(domain, channels, config, label="voronoi"):
    """Connected Voronoi bins of ``domain`` and the single-pixel reference S/N.

    Returns ``(bin_map, n_bins, snr)``.
    """
    snr = np.full(domain.shape, -np.inf)
    snr[domain] = np.min([
        channel.flux[domain] / channel.sigma[domain] for channel in channels
    ], axis=0)
    locked = domain & (snr >= config.target_snr)
    bin_map, n_bins = accrete_bins(domain, snr, channels, config, locked)
    if n_bins == 0:
        bin_map, n_bins = ndimage.label(domain, structure=_structure(config.connectivity))
        bin_map = bin_map.astype(np.int32) - 1
        reached = _bin_snr(bin_map, n_bins, channels)
        emit_alert(
            f"no Voronoi bin reaches {_SUCCESS_FRACTION:g} of the target S/N "
            f"{config.target_snr:g}; each connected area is one bin ({n_bins} bins, S/N "
            f"{np.min(reached):.3g} to {np.max(reached):.3g}). Lower target_snr",
            context=label,
            dedupe_key=("voronoi-no-bins", label),
        )
        return bin_map, n_bins, snr
    n_bins = reassign_stranded(bin_map, n_bins, config.connectivity, locked)
    if config.cvt and config.max_cvt_iter > 0:
        bin_map, n_bins = relax_bins(bin_map, n_bins, locked, snr, channels, config)
    strand_fragments(bin_map, _reference_weight(domain, channels, config), config.connectivity)
    n_bins = reassign_stranded(bin_map, n_bins, config.connectivity, locked)
    n_bins = merge_faint_bins(bin_map, n_bins, locked, channels, config)
    return bin_map, n_bins, snr


def _reference_weight(domain, channels, config):
    """Reference flux per pixel: the coadd, or the summed S/N of several bands."""
    if config.combine == "ivar":
        return np.where(domain, channels[0].flux, 0.0)
    weight = np.zeros(domain.shape)
    for channel in channels:
        weight[domain] += channel.flux[domain] / channel.sigma[domain]
    return weight


# ---------------------------------------------------------------------------
# Image-set step
# ---------------------------------------------------------------------------

def _valid_pixels(flux, error):
    with np.errstate(invalid="ignore"):
        return (
            np.isfinite(flux) & np.isfinite(error) & (error > 0) & (error < INVALID_ERROR_FILL)
        )


@dataclass
class _Band:
    observatory: str
    band: str
    flux: np.ndarray
    error: np.ndarray
    valid: np.ndarray
    header: Any
    rho: np.ndarray


class VoronoiBinning:
    """Voronoi binning step of the pipeline."""

    @classmethod
    def bin_image_set(cls, image_set, voronoi_config=None):
        """Bin every galaxy of ``image_set`` (in place); returns a per-galaxy summary."""
        config = VoronoiBinConfig.from_value(voronoi_config) or VoronoiBinConfig()
        summary = {}
        for galaxy in list(image_set.data):
            result = cls.bin_galaxy(image_set, galaxy, config)
            summary[str(galaxy)] = {
                "n_bins": int(result.n_bins),
                "n_single": int(np.count_nonzero(result.n_pixels == 1)),
                "median_snr": float(np.median(result.ref_snr)),
                "target_snr": float(config.target_snr),
                "reference": config.reference_summary,
                "combine": config.combine,
            }
        return AnalysisProduct(kind="voronoi_binning", data=summary)

    @classmethod
    def bin_galaxy(cls, image_set, galaxy, config):
        """Tessellate one galaxy and replace its images by the bin values."""
        if getattr(image_set, "has_voronoi_binning", lambda name: False)(galaxy):
            raise ValueError(f"Galaxy '{galaxy}' is already Voronoi binned.")
        bands = cls._load_bands(image_set, galaxy)
        result = cls.measure(galaxy, bands, config)
        cls._apply(image_set, galaxy, bands, result, config)
        image_set.set_voronoi_binning(galaxy, result)
        emit_detail(
            f"Voronoi binning {galaxy}: {result.n_bins} bins "
            f"({int(np.count_nonzero(result.n_pixels == 1))} single pixels), reference "
            f"{result.reference_summary}, S/N {np.percentile(result.ref_snr, 16):.3g} to "
            f"{np.percentile(result.ref_snr, 84):.3g} (16-84 %), target {config.target_snr:g}"
        )
        return result

    @staticmethod
    def _load_bands(image_set, galaxy):
        bands = []
        shape = None
        for observatory, items in image_set.data[galaxy].items():
            for band, image in items.items():
                target = f"{galaxy}/{observatory}/{band}"
                flux = np.asarray(image)
                error = (
                    (getattr(image_set, "error", None) or {})
                    .get(galaxy, {}).get(observatory, {}).get(band)
                )
                if error is None:
                    raise ValueError(f"Voronoi binning needs an error map for {target}.")
                error = np.asarray(error)
                if flux.ndim != 2 or error.shape != flux.shape:
                    raise ValueError(
                        f"Voronoi binning needs 2-D science and error images for {target}: "
                        f"science={flux.shape}, error={error.shape}."
                    )
                if shape is None:
                    shape = flux.shape
                elif flux.shape != shape:
                    raise ValueError(
                        f"Voronoi binning needs one registered grid per galaxy: {target} has "
                        f"shape {flux.shape}, expected {shape}."
                    )
                header = image_set.header[galaxy][observatory][band]
                correlation = current_noise_correlation(
                    image_set, galaxy, observatory, band, header
                )
                if correlation is None:
                    emit_alert(
                        "the noise correlation is known only from header cards (no rho); "
                        "white noise is assumed, so the Voronoi bin errors are too small",
                        context=target,
                        dedupe_key=("voronoi-header-only-rho", target),
                    )
                    correlation = NoiseCorrelation.white()
                rho = np.asarray(correlation.rho, dtype=np.float64)
                bands.append(_Band(
                    observatory=observatory, band=band, flux=flux.astype(np.float64),
                    error=error.astype(np.float64), valid=_valid_pixels(flux, error),
                    header=header, rho=0.5 * (rho + rho[::-1, ::-1]),
                ))
        if not bands:
            raise ValueError(f"Galaxy '{galaxy}' has no images to bin.")
        return bands

    @staticmethod
    def _check_grid(galaxy, bands):
        """Every band needs a 2-D celestial WCS, and all of them the same one."""
        from ..utils.file_generator import _validate_white_image_alignment, _white_image_wcs

        reference = None
        for item in bands:
            context = f"Voronoi binning of {galaxy}/{item.observatory}/{item.band}"
            wcs = _white_image_wcs(item.header, item.flux.shape, context)
            if not wcs.has_celestial or wcs.naxis != 2:
                raise ValueError(f"{context}: a two-dimensional celestial WCS is required")
            if reference is None:
                reference = wcs
            else:
                _validate_white_image_alignment(reference, wcs, item.flux.shape, context)

    @staticmethod
    def _check_units(galaxy, selected):
        """Bands that are averaged must have one flux unit."""
        units = {}
        for item in selected:
            text = str(item.header.get("BUNIT") or "").strip()
            units.setdefault(text.casefold(), (text, f"{item.observatory}/{item.band}"))
        missing = units.pop("", None)
        if len(units) > 1:
            listed = ", ".join(f"{name}: {text}" for text, name in units.values())
            raise ValueError(
                f"Voronoi reference bands of '{galaxy}' have different flux units ({listed}). "
                "Run the unit conversion first, or use one reference band."
            )
        if missing is not None and len(selected) > 1:
            emit_alert(
                f"no BUNIT in {missing[1]}; the Voronoi reference assumes that all its bands "
                "have the same flux unit",
                context=str(galaxy),
                dedupe_key=("voronoi-no-bunit", str(galaxy)),
            )

    @classmethod
    def measure(cls, galaxy, bands, config):
        """The :class:`VoronoiBinResult` of ``bands`` (see :meth:`_load_bands`)."""
        cls._check_grid(galaxy, bands)
        channels, domain, parts = cls._reference(galaxy, bands, config)
        bin_map, n_bins, _ = tessellate(domain, channels, config, label=str(galaxy))

        weight = np.maximum(_reference_weight(domain, channels, config), 0.0)
        y_weighted, x_weighted = _centroids(bin_map, n_bins, weight)
        y_mean, x_mean = _centroids(bin_map, n_bins)
        y_cen = np.where(np.isfinite(y_weighted), y_weighted, y_mean)
        x_cen = np.where(np.isfinite(x_weighted), x_weighted, x_mean)
        order = np.lexsort((np.round(x_cen, 6), np.round(y_cen, 6)))
        rank = np.empty(n_bins, dtype=np.int32)
        rank[order] = np.arange(n_bins, dtype=np.int32)
        inside = bin_map >= 0
        ordered = np.full(bin_map.shape, UNBINNED, dtype=np.int32)
        ordered[inside] = rank[bin_map[inside]]
        x_cen, y_cen = x_cen[order], y_cen[order]
        n_pixels = np.bincount(ordered[inside], minlength=n_bins).astype(np.int32)

        ref_snr = cls._reference_snr(ordered, n_bins, channels, parts)
        faint = int(np.count_nonzero(ref_snr < _SUCCESS_FRACTION * config.target_snr))
        if 0 < faint < n_bins:
            emit_alert(
                f"{faint} of {n_bins} Voronoi bins stay below {_SUCCESS_FRACTION:g} of the target "
                f"S/N {config.target_snr:g} (lowest {ref_snr.min():.3g}); merging them with a "
                "neighbour does not help. See ref_snr in the bin table",
                context=str(galaxy),
                dedupe_key=("voronoi-faint-bins", str(galaxy)),
            )
        wcs = WCS(bands[0].header, relax=True).celestial
        pixel_area = float(proj_plane_pixel_area(wcs) * 3600.0 ** 2)
        sky = wcs.pixel_to_world(x_cen, y_cen).icrs
        return VoronoiBinResult(
            galaxy=str(galaxy),
            bin_map=ordered,
            n_bins=int(n_bins),
            x_cen=x_cen,
            y_cen=y_cen,
            ra=np.asarray(sky.ra.deg, dtype=np.float64),
            dec=np.asarray(sky.dec.deg, dtype=np.float64),
            n_pixels=n_pixels,
            area_arcsec2=n_pixels * pixel_area,
            ref_snr=ref_snr,
            wcs_header=wcs.to_header(relax=True),
            pixel_area_arcsec2=pixel_area,
            target_snr=config.target_snr,
            reference_summary=config.reference_summary,
            combine=config.combine,
            connectivity=config.connectivity,
            cvt=config.cvt,
            wvt=config.wvt,
        )

    @staticmethod
    def _reference_snr(bin_map, n_bins, channels, parts):
        """S/N of the reference in every bin; exact for a mean of bands (``parts``)."""
        if parts is None:
            return _bin_snr(bin_map, n_bins, channels)
        inside = bin_map >= 0
        labels = bin_map[inside]
        flux = np.bincount(labels, channels[0].flux[inside], minlength=n_bins)
        white = np.bincount(labels, channels[0].sigma[inside] ** 2, minlength=n_bins)
        sigmas, rhos = zip(*parts)
        variance = correlated_bin_variances(bin_map, n_bins, sigmas, rhos).sum(axis=0)
        return flux / np.sqrt(np.maximum(variance, _MIN_VARIANCE_FRACTION * white))

    @classmethod
    def _reference(cls, galaxy, bands, config):
        """Reference images, the mask of pixels to bin and the noise parts of their mean.

        The errors include ``max(ERR_CHI, 1)`` (``ERRCHIF``) when the catalogue applies it.
        ``parts`` has, for a mean of bands, each band's share of the pixel error and its
        rho; the single rho of the mean is their average over the binned pixels.
        """
        def reference_error(item):
            factor = float(item.header.get("ERRCHIF") or 1.0)
            return np.where(item.valid, item.error * factor, 0.0)

        parts = None
        if config.reference == "white":
            selected = bands
        else:
            by_key = {(item.observatory, item.band): item for item in bands}
            missing = [key for key in config.reference if key not in by_key]
            if missing:
                raise ValueError(
                    f"Voronoi reference band(s) {', '.join('/'.join(key) for key in missing)} "
                    f"not available for galaxy '{galaxy}'. Available: "
                    + ", ".join(f"{o}/{b}" for o, b in by_key) + "."
                )
            selected = [by_key[key] for key in config.reference]
        needed = math.ceil(config.min_valid_band_fraction * len(bands) - 1e-9)
        domain = np.sum([item.valid for item in bands], axis=0) >= needed

        if config.combine == "min":
            for item in selected:
                domain &= item.valid
            channels = [
                _Channel(np.where(item.valid, item.flux, 0.0), reference_error(item), item.rho)
                for item in selected
            ]
        else:
            cls._check_units(galaxy, selected)
            shape = bands[0].flux.shape
            weights = np.zeros((len(selected), *shape))
            weighted = np.zeros(shape)
            for weight, item in zip(weights, selected):
                weight[item.valid] = reference_error(item)[item.valid] ** -2
                weighted[item.valid] += weight[item.valid] * item.flux[item.valid]
            total = weights.sum(axis=0)
            covered = total > 0
            domain &= covered
            flux, sigma = np.zeros(shape), np.zeros(shape)
            flux[covered] = weighted[covered] / total[covered]
            sigma[covered] = 1.0 / np.sqrt(total[covered])
            share = np.zeros(len(selected))
            if domain.any():
                fractions = weights[:, domain] / total[domain]
                share = np.median(fractions, axis=1)
                if not share.sum() > 0:
                    share = fractions.mean(axis=1)
                share = share / share.sum()
                largest = int(np.argmax(share))
                if config.reference == "white" and len(selected) > 4 and share[largest] > 0.8:
                    name = f"{selected[largest].observatory}/{selected[largest].band}"
                    emit_alert(
                        f"{name} has {100 * share[largest]:.0f} % of the weight of the 'white' "
                        f"Voronoi reference of {len(selected)} bands (inverse variance), so the "
                        "bins follow that band. Choose reference bands in VoronoiBinConfig when "
                        "they should follow another one",
                        context=str(galaxy),
                        dedupe_key=("voronoi-dominant-band", str(galaxy), name),
                    )
            half = max(item.rho.shape[0] // 2 for item in selected)
            rho = np.zeros((2 * half + 1, 2 * half + 1))
            for fraction, item in zip(share, selected):
                pad = half - item.rho.shape[0] // 2
                rho += fraction * np.pad(item.rho, pad)
            if domain.any():
                rho = NoiseCorrelation.from_map(rho, "white-ivar").crop().rho
            channels = [_Channel(flux, sigma, rho)]
            # weight * error / total = sqrt(weight) / total
            parts = [
                (np.where(covered, np.sqrt(weight) / np.where(covered, total, 1.0), 0.0), item.rho)
                for weight, item in zip(weights, selected)
            ]

        if config.min_pixel_snr is not None and domain.any():
            for channel in channels:
                with np.errstate(invalid="ignore", divide="ignore"):
                    domain &= channel.flux / channel.sigma >= config.min_pixel_snr
        if not domain.any():
            raise ValueError(f"No valid pixels remain for Voronoi binning in galaxy '{galaxy}'.")
        return channels, domain, parts

    @classmethod
    def _apply(cls, image_set, galaxy, bands, result, config):
        """Replace the images of every band by ``(1, n_bins)`` bin fluxes and errors.

        With ``strict_validity=False`` the values of a partly covered bin are scaled to all
        its pixels, so its colours are right for uniform light.
        """
        bin_map, n_bins = result.bin_map, result.n_bins
        inside = bin_map >= 0
        labels = bin_map[inside]
        valid_counts, scales, pixel_errors = [], [], []
        for item in bands:
            n_valid = np.bincount(labels, item.valid[inside], minlength=n_bins)
            scale = np.ones(n_bins)
            if not config.strict_validity:
                scale = result.n_pixels / np.maximum(n_valid, 1)
            sigma = np.where(item.valid & inside, item.error, np.nan)
            sigma[inside] *= scale[labels]
            valid_counts.append(n_valid)
            scales.append(scale)
            pixel_errors.append(sigma)
        variances = correlated_bin_variances(
            bin_map, n_bins, pixel_errors, [item.rho for item in bands]
        )
        for item, n_valid, scale, sigma, variance in zip(
            bands, valid_counts, scales, pixel_errors, variances
        ):
            target = f"{galaxy}/{item.observatory}/{item.band}"
            good = item.valid[inside]
            flux = scale * np.bincount(
                labels, np.where(good, item.flux[inside], 0.0), minlength=n_bins
            )
            white = np.bincount(labels, np.where(good, sigma[inside] ** 2, 0.0), minlength=n_bins)
            bad_variance = ~(variance > 0) & (white > 0)
            if bad_variance.any():
                emit_alert(
                    f"the noise correlation gives no positive variance in "
                    f"{int(bad_variance.sum())} Voronoi bins (rho not positive definite); "
                    "white noise is used there, so those errors may be too small",
                    context=target,
                    dedupe_key=("voronoi-nonpositive-variance", target),
                )
                variance = np.where(bad_variance, white, variance)
            error = np.sqrt(np.maximum(variance, 0.0))
            coverage = 1.0 if config.strict_validity else config.min_bin_coverage
            invalid = n_valid < coverage * result.n_pixels * (1.0 - 1e-9)
            error[invalid] = np.maximum(error[invalid], INVALID_ERROR_FILL)

            kept = np.zeros(bin_map.shape, dtype=bool)
            kept[inside] = ~invalid[labels]
            total_variance = region_variance(sigma, kept, item.rho, clip=False)
            if not total_variance > 0:
                total_variance = float(np.sum(white[~invalid]))
            voronoi_bin_wavelength_maps(
                image_set, galaxy, item.observatory, item.band,
                np.where(item.valid, item.flux, np.nan), item.header, bin_map, n_bins,
            )
            image_set.update_data(
                flux.astype(np.float32)[None, :], galaxy, item.observatory, item.band
            )
            image_set.update_error(
                error.astype(np.float32)[None, :], galaxy, item.observatory, item.band
            )
            image_set.update_header(
                cls._bin_header(
                    item.header, n_bins, int(np.count_nonzero(invalid)), math.sqrt(total_variance)
                ),
                galaxy, item.observatory, item.band,
            )
            image_set.set_voronoi_pixel_error(
                galaxy, item.observatory, item.band, sigma.astype(np.float32)
            )

    @staticmethod
    def _bin_header(header, n_bins, n_invalid, total_error):
        """Band header of the bin arrays: no celestial WCS (that is in the bin map)."""
        result = header.copy()
        stale = [key for key in result.keys() if str(key).startswith("PV")]
        for key in (*_WCS_CARDS, *noise_correlation_keys(result), *stale):
            while key in result:
                del result[key]
        result["NAXIS"] = 2
        result["NAXIS1"] = n_bins
        result["NAXIS2"] = 1
        result["BINMODE"] = ("VORONOI", "Spec7DT adaptive 2D Voronoi binning")
        result["NBINS"] = (n_bins, "Number of Voronoi bins")
        result["NBININV"] = (n_invalid, "Invalid Voronoi bins of this band")
        result["VBTOTERR"] = (float(total_error), "Correlated stat error, all valid bins")
        return result


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def voronoi_results_from_hdul(hdul):
    """``{galaxy: VoronoiBinResult}`` of the VORBIN/BINMAP extensions of an open FITS file."""
    maps = {
        str(hdu.header["VBGAL"]): hdu
        for hdu in hdul[1:]
        if str(hdu.name).upper().endswith(BINMAP_EXTNAME_SUFFIX) and "VBGAL" in hdu.header
    }
    results = {}
    for hdu in hdul[1:]:
        if not str(hdu.name).upper().endswith(VORBIN_EXTNAME_SUFFIX) or "VBGAL" not in hdu.header:
            continue
        header = hdu.header
        galaxy = str(header["VBGAL"])
        if galaxy not in maps:
            raise ValueError(f"The FITS file has Voronoi bins but no bin map for '{galaxy}'.")
        image = maps[galaxy]

        def column(name, dtype):
            return np.array(hdu.data[name], dtype=dtype)

        results[galaxy] = VoronoiBinResult(
            galaxy=galaxy,
            bin_map=np.array(image.data, dtype=np.int32),
            n_bins=int(header["VBNBINS"]),
            x_cen=column("x_cen", np.float64),
            y_cen=column("y_cen", np.float64),
            ra=column("ra", np.float64),
            dec=column("dec", np.float64),
            n_pixels=column("n_pixels", np.int32),
            area_arcsec2=column("area_arcsec2", np.float64),
            ref_snr=column("ref_snr", np.float64),
            wcs_header=WCS(image.header, relax=True).celestial.to_header(relax=True),
            pixel_area_arcsec2=float(header["VBPXAREA"]),
            target_snr=float(header["VBTSNR"]),
            reference_summary=str(header["VBREF"]),
            combine=str(header["VBCOMB"]),
            connectivity=int(header["VBCONN"]),
            cvt=bool(header["VBCVT"]),
            wvt=bool(header["VBWVT"]),
        )
    return results


def read_catalog_voronoi(path, galaxy=None):
    """Voronoi bins stored in a FITS catalogue.

    Returns the :class:`VoronoiBinResult` of ``galaxy``, or ``{galaxy: result}`` for all
    galaxies when it is not given (empty without Voronoi bins).
    """
    with fits.open(path, memmap=False) as hdul:
        results = voronoi_results_from_hdul(hdul)
    if galaxy is None:
        return results
    if str(galaxy) not in results:
        available = ", ".join(results) or "none"
        raise KeyError(f"No Voronoi bins for '{galaxy}' in {path}. Available: {available}.")
    return results[str(galaxy)]
