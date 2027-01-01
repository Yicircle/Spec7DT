"""Sky around the galaxy on the final grid (Spec7DT 0.18, form 2 items 1-2).

Both opt-in features use the same pixels, the "sky around the galaxy":

* bins beyond ``r0`` times the R25 ellipse of the galaxy (``galaxy_metadata``:
  ``r25_arcsec``, ``pa_deg``, ``axis_ratio``, optional ``sky_r0``), inside the
  trimmed and binned image;
* without invalid bins (error not finite, <= 0 or >= 999, which includes the
  user's mask);
* without sources: one mask per galaxy, detected on the S/N stack of all bands
  and dilated.

``BackgroundConfig(residual_region='r25')`` subtracts the 3-sigma clipped mean
of these bins from every band (the residual background step), the same
estimator on the same grid and region for every observatory. With fewer than 16
sky bins no constant is subtracted, with an alert.

``ErrorModelConfig(background_term=...)`` measures there the large-scale sky
background sigma_b per bin of the final grid,

    sigma_b^2 = max(0, var_4sigma(sky - constant) - ERR_CHI^2 median(err^2)),

and the catalogue adds it to the bin errors:
``err^2 = max(ERR_CHI, 1)^2 err_stat^2 + sigma_b^2``. With fewer than 1000
registered pixels of sky (``n_bins * bin^2``) or fewer than 16 sky bins, the frame
value of the product header is used instead,
``sigma_b,hdr^2 = max(BLKB16 - 1, 0) NCORR16 ERR_CHI^2 SIG_SKY^2 / 256`` per native
pixel, scaled to one bin. Total rows use the zero-level term ``(N delta0)^2``
instead, with ``delta0`` the larger of sigma_b and the largest clipped mean of
the 1-R25-wide rings beyond ``r0`` after the constant is removed.

Voronoi bins (0.19) have any number of pixels, so one sigma_b per pixel is not enough:
the excess scatter of single pixels can be independent from pixel to pixel (an error map
that is too small) or common to all of them (the sky level). On unbinned images the excess
is therefore measured in sky blocks of 1, 2, 4 and 8 pixels (:func:`multiscale_sky_excess`)
and split as ``c1 N + c2 N^2`` for N pixels: cards SIGBUC (c1), SIGBCOH (sqrt(c2)) and
DELTA0C (the larger of sqrt(c2) and the ring deviation, for Total rows).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS

from ..utils.reporting import emit_alert

# Sky region and estimators.
SKY_CLIP_SIGMA = 3.0
SKY_VARIANCE_CLIP_SIGMA = 4.0
SKY_CLIP_MAXITERS = 10
MIN_LOCAL_SKY_PIXELS = 1000
# Sky blocks [pixel] of the pixel/coherent split, and the fewest complete blocks of a size.
SKY_BLOCK_SIZES = (1, 2, 4, 8)
MIN_SKY_BLOCKS = 16
RING_WIDTH_R25 = 1.0
MIN_RING_BINS = 30
# Source mask on the final grid (S/N stack of all bands).
SOURCE_SIGMA = 2.5
SOURCE_NPIXELS = 2
SOURCE_DILATION = 1
INVALID_ERROR_LIMIT = 999.0
_AB_MJY_ZERO_POINT = 16.4

# Header cards.
SKY_CARDS = {
    "SKYREG": "Sky region (r_ell > r0 R25, source mask)",
    "SKYNBIN": "Sky bins beyond r0 R25 (constant needs 16)",
    "SKYCONST": "Residual sky constant subtracted (3-sigma mean)",
    "SIGBGRID": "Sky background sigma_b per bin (final unit)",
    "SIGBSRC": "Origin of SIGBGRID: local, header",
    "DELTA0": "Zero-level error per bin for Total rows",
    "ERRCHIF": "max(ERR_CHI, 1) applied to the bin errors",
    "SIGBUC": "Independent sky excess variance per pixel (c1)",
    "SIGBCOH": "Coherent sky error per pixel (sqrt c2)",
    "SIGBCSRC": "Origin of SIGBCOH: blocks, header, none",
    "DELTA0C": "Coherent zero-level error per pixel for Totals",
}


@dataclass(frozen=True)
class SkyEllipse:
    ra: float
    dec: float
    r25_arcsec: float
    pa_deg: float
    axis_ratio: float
    r0: float

    def describe(self):
        return (
            f"r_ell>{self.r0:g} R25 (R25={self.r25_arcsec:g}\", PA={self.pa_deg:g}, "
            f"b/a={self.axis_ratio:g})"
        )


def galaxy_sky_ellipse(galaxy, metadata_resolver, default_r0, header=None, shape=None):
    """R25 ellipse of ``galaxy`` from ``galaxy_metadata``, or ``None`` when not given."""
    getter = getattr(metadata_resolver, "get_sky_ellipse", None)
    record = getter(galaxy) if callable(getter) else None
    if not record:
        return None
    coord = metadata_resolver.get_coord(galaxy, header=header, required=True, image_shape=shape)
    return SkyEllipse(
        ra=float(coord[0]),
        dec=float(coord[1]),
        r25_arcsec=float(record["r25_arcsec"]),
        pa_deg=float(record["pa_deg"]),
        axis_ratio=float(record["axis_ratio"]),
        r0=float(record.get("sky_r0") or default_r0),
    )


def elliptical_radius(header, shape, ellipse):
    """Elliptical radius of every pixel in units of R25 (PA east of north)."""
    wcs = WCS(header, relax=True).celestial
    yy, xx = np.indices(shape, dtype=np.float64)
    ra, dec = wcs.pixel_to_world_values(xx, yy)
    east = ((ra - ellipse.ra + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(ellipse.dec)) * 3600.0
    north = (dec - ellipse.dec) * 3600.0
    pa = np.deg2rad(ellipse.pa_deg)
    major = east * np.sin(pa) + north * np.cos(pa)
    minor = -east * np.cos(pa) + north * np.sin(pa)
    return np.hypot(major, minor / ellipse.axis_ratio) / ellipse.r25_arcsec


def valid_bins(flux, error):
    """Finite flux and a finite error in (0, 999)."""
    flux = np.asarray(flux, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (
            np.isfinite(flux) & np.isfinite(error) & (error > 0) & (error < INVALID_ERROR_LIMIT)
        )


def common_source_mask(bands, sky_hint):
    """Sources of the galaxy's field, detected on the S/N stack of all bands.

    ``bands`` is a list of ``(flux, error)``; ``sky_hint`` marks the bins whose
    robust location and scale set the detection threshold.
    """
    from photutils.segmentation import detect_sources
    from scipy.ndimage import binary_dilation

    total = None
    count = None
    for flux, error in bands:
        valid = valid_bins(flux, error)
        snr = np.zeros(np.shape(flux), dtype=np.float64)
        snr[valid] = np.asarray(flux, dtype=np.float64)[valid] / np.asarray(error, dtype=np.float64)[valid]
        total = snr if total is None else total + snr
        count = valid.astype(np.int32) if count is None else count + valid
    if total is None:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        stack = np.where(count > 0, total / np.sqrt(np.maximum(count, 1)), np.nan)
    values = stack[sky_hint & np.isfinite(stack)]
    if values.size < 10:
        return np.zeros(stack.shape, dtype=bool)
    _, median, rms = sigma_clipped_stats(values, sigma=3.0, maxiters=SKY_CLIP_MAXITERS)
    if not np.isfinite(rms) or rms <= 0:
        return np.zeros(stack.shape, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        segments = detect_sources(
            np.nan_to_num(stack - median, nan=0.0),
            threshold=float(SOURCE_SIGMA * rms),
            npixels=SOURCE_NPIXELS,
            mask=~np.isfinite(stack),
        )
    if segments is None:
        return np.zeros(stack.shape, dtype=bool)
    return binary_dilation(segments.data > 0, iterations=SOURCE_DILATION)


def clipped_mean(values, sigma=SKY_CLIP_SIGMA):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    mean, _, _ = sigma_clipped_stats(values, sigma=sigma, maxiters=SKY_CLIP_MAXITERS)
    return float(mean)


def _positive_card(header, key):
    try:
        value = float(header[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def err_chi(header):
    """ERR_CHI of the product (``[_err]`` card), or ``None``."""
    return _positive_card(header, "ERR_CHI") if header is not None else None


def bin_scale_arcsec(header):
    from astropy.wcs.utils import proj_plane_pixel_scales

    scales = proj_plane_pixel_scales(WCS(header, relax=True).celestial)
    return float(np.mean(np.abs(scales)) * 3600.0)


def header_sigma_b(header):
    """Frame sigma_b of the product header in final units per bin, or ``(None, reason)``.

    ``sigma_b,hdr^2 = max(BLKB16 - 1, 0) NCORR16 ERR_CHI^2 SIG_SKY^2 / 256`` [ADU^2 per
    native pixel], times the native pixels per bin (``(bin scale / PXSCLIN)^2``), the
    ADU-to-mJy factor of ``ZPUSED`` and the dereddening factor ``10^(0.4 EXTAMAG)``.
    """
    missing = [
        key for key in ("BLKB16", "NCORR16", "ERR_CHI", "SIG_SKY", "PXSCLIN", "ZPUSED")
        if header is None or key not in header
    ]
    if missing:
        return None, f"no {'/'.join(missing)} card"
    try:
        blkb16 = float(header["BLKB16"])
        ncorr16 = float(header["NCORR16"])
        chi = float(header["ERR_CHI"])
        sig_sky = float(header["SIG_SKY"])
        native = float(header["PXSCLIN"])
        zero_point = float(header["ZPUSED"])
    except (TypeError, ValueError) as exc:
        return None, f"unreadable header card ({exc})"
    native_variance = max(blkb16 - 1.0, 0.0) * ncorr16 * chi**2 * sig_sky**2 / 256.0
    pixels_per_bin = (bin_scale_arcsec(header) / native) ** 2
    scale = 10.0 ** (-0.4 * (zero_point - _AB_MJY_ZERO_POINT))
    # EXTAMAG is written only when the dereddening was applied.
    try:
        extinction = float(header.get("EXTAMAG", 0.0))
    except (TypeError, ValueError):
        extinction = 0.0
    if np.isfinite(extinction):
        scale *= 10.0 ** (0.4 * extinction)
    return float(np.sqrt(native_variance) * pixels_per_bin * scale), None


def local_sigma_b(residual, error, chi):
    """sigma_b per bin from sky bins of ``residual`` (constant removed) and their errors."""
    residual = np.asarray(residual, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    _, _, std = sigma_clipped_stats(residual, sigma=SKY_VARIANCE_CLIP_SIGMA, maxiters=SKY_CLIP_MAXITERS)
    stat = float(np.median(error**2))
    return float(np.sqrt(max(0.0, float(std) ** 2 - (chi or 1.0) ** 2 * stat)))


def multiscale_sky_excess(residual, error, sky, chi, rho):
    """Split the sky excess variance into an independent and a coherent part per pixel.

    The sky is cut into complete ``m x m`` blocks of ``A = m^2`` pixels (sizes with at
    least 16 of them). Their sums scatter more than the errors allow by

        var_4sigma(sums) - ERR_CHI^2 median(V_stat) = c1 A + c2 A^2,

    with ``V_stat`` the variance of a block with the noise correlation ``rho``. ``c1``
    and ``c2`` (both >= 0) come from a least-squares fit weighted by ``sqrt(blocks) / A``.
    Returns ``(c1, c2, {m: excess})``; ``c2`` is ``None`` when no size above one pixel has
    enough blocks, and ``c1`` is then the excess of single pixels.
    """
    from scipy.optimize import nnls

    from ..division.voronoi import correlated_bin_variances

    residual = np.asarray(residual, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    ny, nx = sky.shape
    yy, xx = np.indices(sky.shape)
    excess, rows, values = {}, [], []
    for size in SKY_BLOCK_SIZES:
        rows_n, columns_n = ny // size, nx // size
        if rows_n * columns_n < MIN_SKY_BLOCKS:
            break
        inside = sky & (yy < rows_n * size) & (xx < columns_n * size)
        label = (yy // size) * columns_n + xx // size
        complete = np.bincount(label[inside], minlength=rows_n * columns_n) == size**2
        n_blocks = int(np.count_nonzero(complete))
        if n_blocks < MIN_SKY_BLOCKS:
            continue
        rank = np.cumsum(complete) - 1
        inside[inside] = complete[label[inside]]
        blocks = np.full(sky.shape, -1, dtype=np.int64)
        blocks[inside] = rank[label[inside]]
        sums = np.bincount(blocks[inside], residual[inside], minlength=n_blocks)
        stat = correlated_bin_variances(blocks, n_blocks, [error], [rho])[0]
        _, _, std = sigma_clipped_stats(
            sums, sigma=SKY_VARIANCE_CLIP_SIGMA, maxiters=SKY_CLIP_MAXITERS
        )
        area = float(size**2)
        excess[size] = float(std) ** 2 - (chi or 1.0) ** 2 * float(np.median(stat))
        weight = np.sqrt(n_blocks) / area
        rows.append([weight * area, weight * area**2])
        values.append(weight * excess[size])
    if not any(size > 1 for size in excess):
        return max(0.0, excess.get(1, 0.0)), None, excess
    # Fit in units of the largest value: images in mJy can have variances near 1e-20.
    scale = max(np.max(np.abs(values)), np.finfo(np.float64).tiny)
    (independent, coherent), _ = nnls(np.array(rows), np.array(values) / scale)
    return float(independent * scale), float(coherent * scale), excess


def ring_deviation(residual, r_ell, sky, r0):
    """Largest |clipped mean| of 1-R25-wide rings beyond ``r0`` (constant removed)."""
    deviations = []
    edges = np.arange(r0, float(np.nanmax(r_ell)) + RING_WIDTH_R25, RING_WIDTH_R25)
    for inner, outer in zip(edges[:-1], edges[1:]):
        ring = sky & (r_ell >= inner) & (r_ell < outer)
        if np.count_nonzero(ring) >= MIN_RING_BINS:
            deviations.append(abs(clipped_mean(residual[ring])))
    return max(deviations) if deviations else None


def report_missing_ellipse(galaxy, feature):
    emit_alert(
        f"{feature} needs the galaxy's R25 ellipse: give galaxy_metadata={{'{galaxy}': "
        "{'r25_arcsec': ..., 'pa_deg': ..., 'axis_ratio': ...}} (optional 'sky_r0', "
        "default BackgroundConfig.residual_r0). It cannot be used for this galaxy",
        context=str(galaxy),
        dedupe_key=("sky-region-no-ellipse", str(galaxy), feature),
    )


__all__ = [
    "MIN_LOCAL_SKY_PIXELS",
    "SKY_CARDS",
    "SkyEllipse",
    "bin_scale_arcsec",
    "clipped_mean",
    "common_source_mask",
    "elliptical_radius",
    "err_chi",
    "galaxy_sky_ellipse",
    "header_sigma_b",
    "local_sigma_b",
    "multiscale_sky_excess",
    "report_missing_ellipse",
    "ring_deviation",
    "valid_bins",
]
