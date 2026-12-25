"""Pixel noise-correlation model propagated through the image pipeline.

``rho`` is the normalised noise autocorrelation of one image, stored as an odd
square array centred on zero lag: ``rho[c + dy, c + dx]`` is the correlation
between pixels separated by ``(dx, dy)``. Lags outside the array are zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

DEFAULT_CROP_THRESHOLD = 1e-4
_NCORR_HEADER_KEY = re.compile(r"^NCORR(?:F\d+|SC|TOT)$")


@dataclass(eq=False)
class NoiseCorrelation:
    """Normalised pixel noise autocorrelation (``rho[c, c] == 1``)."""

    rho: np.ndarray
    source: str = "white"

    def __post_init__(self):
        self.rho = np.array(self.rho, dtype=np.float64, ndmin=2)

    @classmethod
    def white(cls) -> "NoiseCorrelation":
        return cls(np.ones((1, 1)), "white")

    @classmethod
    def from_map(cls, array, source) -> "NoiseCorrelation":
        """Validate a correlation map (odd square, finite) and normalise its centre to 1."""
        rho = np.array(array, dtype=np.float64)
        if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or rho.shape[0] % 2 != 1:
            raise ValueError(f"noise correlation must be an odd square 2-D array, got shape {rho.shape}")
        if not np.isfinite(rho).all():
            raise ValueError("noise correlation contains non-finite values")
        center = rho.shape[0] // 2
        if not rho[center, center] > 0:
            raise ValueError("noise correlation must be positive at zero lag")
        return cls(rho / rho[center, center], str(source))

    @property
    def half_width(self) -> int:
        return self.rho.shape[0] // 2

    @property
    def is_white(self) -> bool:
        return not np.any(np.delete(self.rho.ravel(), self.rho.size // 2))

    def block_factor(self, n: int) -> float:
        """Var(sum of an n x n block) / (n^2 sigma^2), exact for the stored lags."""
        n = int(n)
        if n < 1:
            raise ValueError("block size must be >= 1")
        lags = np.arange(-self.half_width, self.half_width + 1)
        weights = np.clip(n - np.abs(lags), 0, None).astype(np.float64)
        return float(weights @ self.rho @ weights) / n ** 2

    def total(self) -> float:
        """Sum of rho: the large-aperture variance factor."""
        return float(self.rho.sum())

    def crop(self, threshold=DEFAULT_CROP_THRESHOLD) -> "NoiseCorrelation":
        """Drop outer rings whose |rho| is below ``threshold`` (or exactly zero)."""
        rho = self.rho
        while rho.shape[0] > 1:
            ring = np.concatenate([rho[0], rho[-1], rho[1:-1, 0], rho[1:-1, -1]])
            if np.any(ring) and np.max(np.abs(ring)) >= threshold:
                break
            rho = rho[1:-1, 1:-1]
        return NoiseCorrelation(rho.copy(), self.source)

    def convolve(self, kernel) -> tuple["NoiseCorrelation", float]:
        """Correlation after convolving the noise with ``kernel``.

        Returns ``(rho', vf0)``: ``vf0`` multiplies the variance propagated as
        ``conv(sigma^2, kernel^2)``, i.e. the propagated error must be scaled by
        ``sqrt(vf0)``. Kernel normalisation does not matter.
        """
        kernel = np.asarray(kernel, dtype=np.float64)
        if kernel.ndim != 2 or not kernel.size or not np.isfinite(kernel).all():
            raise ValueError("kernel must be a finite, non-empty 2-D array")
        if not np.any(kernel):
            raise ValueError("kernel must not be identically zero")
        autocorr = signal.fftconvolve(kernel, kernel[::-1, ::-1])
        covariance = _centred_square(signal.fftconvolve(self.rho, autocorr))
        center = covariance.shape[0] // 2
        zero_lag = covariance[center, center]
        vf0 = zero_lag / np.sum(kernel ** 2)
        result = NoiseCorrelation(covariance / zero_lag, self.source + "|conv").crop()
        return result, float(vf0)

    def bin(self, n: int) -> "NoiseCorrelation":
        """Correlation of n x n block sums (or means) on the binned grid."""
        n = int(n)
        if n < 1:
            raise ValueError("bin size must be >= 1")
        if n == 1:
            return NoiseCorrelation(self.rho.copy(), self.source)
        triangle = n - np.abs(np.arange(-(n - 1), n, dtype=np.float64))
        block_covariance = signal.convolve(self.rho, np.outer(triangle, triangle), method="direct")
        center = block_covariance.shape[0] // 2
        reach = center // n
        picks = center + n * np.arange(-reach, reach + 1)
        binned = block_covariance[np.ix_(picks, picks)]
        return NoiseCorrelation(binned / block_covariance[center, center], self.source + f"|bin{n}")

    def resample_block(self, out_step_in_input_px, block) -> tuple["NoiseCorrelation", float]:
        """Correlation after SWarp NEAREST resampling with automatic oversampling.

        ``out_step_in_input_px`` is the 2x2 Jacobian ``M`` mapping an output-pixel
        offset ``(dx, dy)`` to the input-pixel offset ``M @ (dx, dy)`` (x first, as
        in FITS/WCS pixel axes); ``block`` is ``scale_out / scale_in``.

        SWarp (OVERSAMPLING 0) averages ``N x N`` nearest-neighbour samples per
        output pixel, ``N = round(block)`` (>= 1), on a regular sub-grid; it also
        resamples the error map linearly, so the true output sigma is
        ``errmap * error_factor``. Averaged over the sub-pixel phase of the grids,
        the covariance at output lag ``D`` is
        ``sum_{k} tri(kx) tri(ky) rho_lin(M @ (D + k / N))`` with
        ``tri(k) = (N - |k|) / N^2`` and ``rho_lin`` the bilinear interpolation of
        rho. For an integer ``block`` with ``M = block * I`` this is the exact block
        average and ``error_factor = sqrt(block_factor(N)) / N``.

        Returns ``(rho_out, error_factor)``; same-scale grids give the identity.
        """
        matrix = np.asarray(out_step_in_input_px, dtype=np.float64)
        if matrix.ndim == 0:
            matrix = float(matrix) * np.eye(2)
        matrix = matrix.reshape(2, 2)
        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) <= 0:
            raise ValueError("out_step_in_input_px must be a finite, invertible 2x2 matrix")
        block = float(block)
        samples = max(1, int(np.floor(block + 0.5)))
        if samples == 1 and np.allclose(matrix, np.eye(2), atol=1e-4):
            return NoiseCorrelation(self.rho.copy(), self.source), 1.0
        integer_matrix = np.round(matrix)
        if np.allclose(matrix, integer_matrix, atol=1e-9):
            matrix = integer_matrix

        center = self.half_width
        smallest_step = np.linalg.svd(matrix, compute_uv=False).min()
        reach = int(np.ceil(np.sqrt(2.0) * (center + 1.0) / smallest_step + np.sqrt(2.0)))
        sub = np.arange(-(samples - 1), samples, dtype=np.float64)
        weights = (samples - np.abs(sub)) / samples ** 2
        lags = np.arange(-reach, reach + 1, dtype=np.float64)
        # Axes: (Dy, Dx, ky, kx); offsets in output pixels.
        out_x = lags[None, :, None, None] + sub[None, None, None, :] / samples
        out_y = lags[:, None, None, None] + sub[None, None, :, None] / samples
        in_x = matrix[0, 0] * out_x + matrix[0, 1] * out_y
        in_y = matrix[1, 0] * out_x + matrix[1, 1] * out_y
        in_x, in_y = np.broadcast_arrays(in_x, in_y)
        # One zero ring lets the bilinear tent decay to 0 one pixel beyond the
        # stored lags ("constant" mode alone returns 0 for any coordinate
        # outside the array, which would turn a white [[1]] into a delta).
        values = ndimage.map_coordinates(
            np.pad(self.rho, 1),
            [center + 1 + in_y.ravel(), center + 1 + in_x.ravel()],
            order=1,
            mode="constant",
            cval=0.0,
        ).reshape(in_x.shape)
        covariance = np.einsum("abij,i,j->ab", values, weights, weights)
        zero_lag = covariance[reach, reach]
        result = NoiseCorrelation(covariance / zero_lag, self.source + "|resample").crop()
        return result, float(np.sqrt(zero_lag))

    def write_header(self, header, pixel_scale_arcsec, sizes=range(2, 17)):
        """Rewrite NCORRF<n>, NCORRSC and NCORRTOT from this correlation.

        Block factors are clipped at 1 like the 0.16 header cards, whose readers
        treat values below 1 as invalid; the stored rho keeps the exact values.
        """
        for key in [key for key in header.keys() if _NCORR_HEADER_KEY.match(str(key).upper())]:
            while key in header:
                del header[key]
        for size in sizes:
            header[f"NCORRF{int(size)}"] = (
                max(self.block_factor(size), 1.0),
                f"Noise variance factor of a {int(size)}x{int(size)} block sum",
            )
        try:
            scale = float(pixel_scale_arcsec)
        except (TypeError, ValueError):
            scale = None
        if scale is not None and np.isfinite(scale):
            header["NCORRSC"] = (scale, "Pixel scale [arcsec] valid for NCORRF*")
        header["NCORRTOT"] = (self.total(), "Sum of the noise correlation (rho)")
        return header


def estimate_noise_correlation(data, mask=None, max_lag=3, source="measured") -> NoiseCorrelation:
    """Measure rho from source-free sky pixels (lags ``|dx|, |dy| <= max_lag``).

    ``data`` should be background subtracted; ``mask`` selects usable sky pixels
    (sources and coverage gaps excluded). Each lag uses only pairs of valid
    pixels: ``rho(D) = <x_i x_{i+D}> / <x_i^2>`` with ``x`` the data minus the
    mean of the valid pixels. Lags beyond ``max_lag`` are taken as zero, so a
    small ``max_lag`` may under-estimate a broad correlation.
    """
    max_lag = int(max_lag)
    if max_lag < 0:
        raise ValueError("max_lag must be >= 0")
    values = np.asarray(data, dtype=np.float64)
    valid = np.isfinite(values)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if np.count_nonzero(valid) < 2:
        raise ValueError("not enough valid sky pixels to measure the noise correlation")
    x = np.where(valid, values - values[valid].mean(), 0.0)
    weight = valid.astype(np.float64)
    ny, nx = x.shape
    size = 2 * max_lag + 1
    covariance = np.zeros((size, size))
    for dy in range(0, max_lag + 1):
        for dx in range(-max_lag, max_lag + 1):
            if dy == 0 and dx < 0:
                continue
            a = (slice(0, ny - dy), slice(max(0, -dx), nx - max(0, dx)))
            b = (slice(dy, ny), slice(max(0, dx), nx + min(0, dx)))
            pairs = float(np.sum(weight[a] * weight[b]))
            value = float(np.sum(x[a] * x[b])) / pairs if pairs else 0.0
            covariance[max_lag + dy, max_lag + dx] = value
            covariance[max_lag - dy, max_lag - dx] = value
    return NoiseCorrelation.from_map(covariance, source)


def _sky_tile_mask(tile, invalid, clip, grow, smooth_size=5, pixel_clip=6.0):
    """Source-free pixels of one tile.

    Sources are pixels whose ``smooth_size`` x ``smooth_size`` mean lies more
    than ``clip`` times its robust scatter *above* the median, plus single pixels
    beyond ``pixel_clip`` sigma either way; the mask is grown by ``grow`` pixels.
    Detecting positive excursions on a smoothed map keeps the mask nearly
    independent of pixel-scale noise, so the measured covariance is not biased
    by the masking itself.
    """
    from scipy.ndimage import binary_dilation, uniform_filter

    valid = np.isfinite(tile) & ~invalid
    if np.count_nonzero(valid) < 16:
        return valid
    filled = np.where(valid, tile, 0.0)
    norm = uniform_filter(valid.astype(np.float64), smooth_size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = np.where(
            norm > 0, uniform_filter(filled, smooth_size, mode="constant") / norm, np.nan
        )
    values = tile[valid]
    median = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - median)))
    smooth_values = smooth[valid & np.isfinite(smooth)]
    smooth_median = float(np.median(smooth_values))
    smooth_scale = 1.4826 * float(np.median(np.abs(smooth_values - smooth_median)))
    if not (np.isfinite(scale) and scale > 0 and np.isfinite(smooth_scale) and smooth_scale > 0):
        return np.zeros_like(valid)
    bright = valid & np.isfinite(smooth) & (smooth - smooth_median > clip * smooth_scale)
    bright |= valid & (np.abs(tile - median) > pixel_clip * scale)
    if grow > 0 and bright.any():
        bright = binary_dilation(bright, iterations=int(grow))
    return valid & ~bright


DEFAULT_MEASURE_MAX_LAG = 20
# Pixels per measured lag needed for a usable rho (100 (2L+1)^2 by default).
_MIN_PIXELS_PER_LAG = 100


def _block_mean(values, invalid, factor):
    """Mean of the valid pixels in ``factor`` x ``factor`` blocks (NaN where none), row-chunked."""
    ny, nx = values.shape
    by, bx = ny // factor, nx // factor
    out = np.full((by, bx), np.nan)
    rows_per_chunk = max(1, int(8_000_000 // max(1, factor * bx * factor)))
    for first in range(0, by, rows_per_chunk):
        last = min(by, first + rows_per_chunk)
        rows = slice(first * factor, last * factor)
        chunk = np.asarray(values[rows, : bx * factor], dtype=np.float64)
        bad = np.asarray(invalid[rows, : bx * factor], dtype=bool) | ~np.isfinite(chunk)
        shape = (last - first, factor, bx, factor)
        total = np.where(bad, 0.0, chunk).reshape(shape).sum(axis=(1, 3))
        count = (~bad).reshape(shape).sum(axis=(1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[first:last] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return out


def galaxy_segment(values, invalid=None, *, center_yx=None, nsigma=2.0, max_axis=1024):
    """The extended galaxy as a segment of a block-averaged copy of the image.

    The image is averaged in blocks so that its longer side has at most
    ``max_axis`` blocks. The segment ``nsigma`` above the block median that
    contains ``center_yx`` (else the largest one) is returned as
    ``(segment, factor)``: a boolean block map and the block size in pixels.
    Returns ``(None, factor)`` when nothing is found.
    """
    from photutils.segmentation import detect_sources

    values = np.asarray(values)
    ny, nx = values.shape
    invalid = (
        np.zeros(values.shape, dtype=bool) if invalid is None else np.asarray(invalid, dtype=bool)
    )
    factor = max(1, int(np.ceil(max(ny, nx) / float(max_axis))))
    blocks = _block_mean(values, invalid, factor)
    good = np.isfinite(blocks)
    if np.count_nonzero(good) < 64:
        return None, factor
    median = float(np.median(blocks[good]))
    scale = 1.4826 * float(np.median(np.abs(blocks[good] - median)))
    if not (np.isfinite(scale) and scale > 0):
        return None, factor
    segments = detect_sources(
        np.where(good, blocks - median, 0.0),
        nsigma * scale,
        npixels=max(50, (64 // factor) ** 2),
        mask=~good,
    )
    if segments is None:
        return None, factor
    labels = segments.data
    label = 0
    if center_yx is not None:
        cy = min(max(int(center_yx[0] // factor), 0), labels.shape[0] - 1)
        cx = min(max(int(center_yx[1] // factor), 0), labels.shape[1] - 1)
        label = int(labels[cy, cx])
    if label == 0:
        label = int(np.argmax(np.bincount(labels.ravel())[1:]) + 1)
    return labels == label, factor


def expand_blocks(blocks, factor, shape):
    """Block map back to an image of ``shape``; rows and columns beyond the last whole block stay False."""
    full = np.zeros(shape, dtype=bool)
    ny, nx = min(shape[0], blocks.shape[0] * factor), min(shape[1], blocks.shape[1] * factor)
    full[:ny, :nx] = np.repeat(np.repeat(blocks, factor, axis=0), factor, axis=1)[:ny, :nx]
    return full


def _galaxy_mask(values, invalid, *, center_yx=None, nsigma=2.0, max_axis=1024,
                 grow_fraction=0.5, min_grow=25):
    """Pixels of the extended galaxy (:func:`galaxy_segment`), dilated.

    The segment is dilated by ``max(min_grow, grow_fraction * radius)``
    pixels. Returns ``(mask, radius_px)``; an empty mask when nothing is found.
    """
    from scipy.ndimage import binary_dilation

    galaxy, factor = galaxy_segment(
        values, invalid, center_yx=center_yx, nsigma=nsigma, max_axis=max_axis
    )
    if galaxy is None:
        return np.zeros(np.shape(values), dtype=bool), 0.0
    radius = float(np.sqrt(np.count_nonzero(galaxy) / np.pi))
    galaxy = binary_dilation(galaxy, iterations=int(max(min_grow / factor, grow_fraction * radius)))
    return expand_blocks(galaxy, factor, np.shape(values)), radius * factor


def _tile_plane(tile, sky):
    """Least-squares plane through the sky pixels of a tile."""
    yy, xx = np.indices(tile.shape, dtype=np.float64)
    design = np.column_stack([np.ones(int(np.count_nonzero(sky))), xx[sky], yy[sky]])
    coefficients, *_ = np.linalg.lstsq(design, tile[sky], rcond=None)
    return coefficients[0] + coefficients[1] * xx + coefficients[2] * yy


def _lag_sums(x, weight, max_lag):
    """Sums of ``x_i x_{i+D}`` and of valid pairs for ``|D| <= max_lag`` (FFT, no wrap-around)."""
    from scipy.fft import irfft2, next_fast_len, rfft2

    ny, nx = x.shape
    fy, fx = next_fast_len(ny + max_lag + 1), next_fast_len(nx + max_lag + 1)
    xf = rfft2(x, s=(fy, fx))
    wf = rfft2(weight, s=(fy, fx))
    products = irfft2(xf * np.conj(xf), s=(fy, fx))
    pairs = irfft2(wf * np.conj(wf), s=(fy, fx))
    rows = np.r_[fy - max_lag: fy, 0: max_lag + 1]
    cols = np.r_[fx - max_lag: fx, 0: max_lag + 1]
    return products[np.ix_(rows, cols)], np.rint(pairs[np.ix_(rows, cols)])


def measure_sky_noise_correlation(
    data,
    invalid=None,
    *,
    max_lag=DEFAULT_MEASURE_MAX_LAG,
    tile=512,
    max_tiles=8,
    clip=4.0,
    highpass=None,
    grow=5,
    min_sky_fraction=0.5,
    mask_galaxy=True,
    center_yx=None,
    min_tiles=3,
    min_pixels=None,
    source="measured-sky",
):
    """Measure the native pixel correlation of an image from its source-free sky.

    ``data`` is the background-subtracted image and ``invalid`` marks coverage
    gaps.

    - The extended galaxy is masked first (``mask_galaxy``; see
      :func:`_galaxy_mask`, ``center_yx`` picks its segment).
    - The image is cut into square tiles of at most ``tile`` pixels, and at
      most a third of the shorter side, so that there are several. The
      ``max_tiles`` tiles with the most usable sky (at least
      ``min_sky_fraction``) are used.
    - In each tile sources are masked (:func:`_sky_tile_mask`, grown by
      ``grow`` pixels). A plane fitted to the sky pixels is subtracted, or a
      masked boxcar mean of ``highpass`` pixels when ``highpass`` is given.
    - Covariances for lags up to ``max_lag`` are pooled over the tiles (FFT).
      The bias of the background removal is corrected, then rho is normalised
      at zero lag.

    Spec7DT 0.18 changed this measurer. 0.17 subtracted a 33-px boxcar, which
    removed correlated power at the longer lags, and used ``max_lag=3``. On
    PHANGS-7DT NGC3627 that gave 16x16 block factors 34-63 % low. The 0.18
    measurer is within -2 to -11 % (median -5 %) of the product NOISECOR.

    Returns ``(NoiseCorrelation, info)``. Raises ``ValueError`` with the reason
    when there is not enough sky (fewer than ``min_tiles`` tiles, or fewer than
    ``min_pixels`` sky pixels; default ``100 (2 max_lag + 1)**2``), when the
    bias correction is unstable, or when the result is unphysical (sum of rho
    or a block factor not positive).
    """
    from scipy.ndimage import uniform_filter

    max_lag = int(max_lag)
    if max_lag < 0:
        raise ValueError("max_lag must be >= 0")
    values = np.asarray(data)
    ny, nx = values.shape
    invalid = (
        np.zeros(values.shape, dtype=bool) if invalid is None else np.asarray(invalid, dtype=bool)
    )
    size = 2 * max_lag + 1
    if min_pixels is None:
        min_pixels = _MIN_PIXELS_PER_LAG * size * size
    info = {"max_lag": max_lag, "background": "plane" if not highpass else f"boxcar{int(highpass)}"}
    if mask_galaxy:
        galaxy, radius = _galaxy_mask(values, invalid, center_yx=center_yx)
        info["galaxy_mask_fraction"] = float(galaxy.mean())
        info["galaxy_radius_px"] = radius
        if galaxy.any():
            invalid = invalid | galaxy
    min_tile = 4 * max_lag + 8
    tile = int(min(int(tile), max(min(ny, nx) // 3, min_tile), ny, nx))
    info["tile_size"] = tile
    scored = []
    for y0 in range(0, max(ny - tile, 0) + 1, tile):
        for x0 in range(0, max(nx - tile, 0) + 1, tile):
            window = (slice(y0, y0 + tile), slice(x0, x0 + tile))
            block = invalid[window]
            if 1.0 - float(np.count_nonzero(block)) / block.size < min_sky_fraction:
                continue
            tile_data = np.asarray(values[window], dtype=np.float64)
            sky = _sky_tile_mask(tile_data, block, clip, grow)
            fraction = float(np.count_nonzero(sky)) / sky.size
            if fraction >= min_sky_fraction:
                scored.append((fraction, tile_data, sky))
    scored.sort(key=lambda item: -item[0])
    scored = scored[: int(max_tiles)]
    sky_pixels = float(sum(np.count_nonzero(item[2]) for item in scored))
    info.update(tiles=len(scored), sky_pixels=sky_pixels)
    if not scored:
        raise ValueError("no tile has enough source-free sky to measure the noise correlation")
    if len(scored) < int(min_tiles) or sky_pixels < float(min_pixels):
        raise ValueError(
            f"not enough source-free sky: {len(scored)} tiles of {tile} px, "
            f"{sky_pixels:.0f} sky pixels (need {int(min_tiles)} tiles and "
            f"{float(min_pixels):.0f} pixels for max_lag={max_lag})"
        )

    numerator = np.zeros((size, size))
    pairs = np.zeros((size, size))
    bias_terms = []
    width = None
    for _, tile_data, sky in scored:
        weight = sky.astype(np.float64)
        if highpass:
            width = int(highpass) | 1
            norm = uniform_filter(weight, width, mode="constant")
            mean = uniform_filter(np.where(sky, tile_data, 0.0), width, mode="constant")
            with np.errstate(invalid="ignore", divide="ignore"):
                local = np.where(norm > 0, mean / np.maximum(norm, 1e-12), 0.0)
            counts = norm * float(width) ** 2
            bias_terms.append(float(np.mean(1.0 / counts[sky])))
            x = np.where(sky, tile_data - local, 0.0)
        else:
            x = np.where(sky, tile_data - _tile_plane(tile_data, sky), 0.0)
            bias_terms.append(3.0 / float(np.count_nonzero(sky)))
        products, counts = _lag_sums(x, weight, max_lag)
        numerator += products
        pairs += counts
    with np.errstate(invalid="ignore", divide="ignore"):
        covariance = np.where(pairs > 0, numerator / np.maximum(pairs, 1.0), 0.0)
    # Removing a background fitted to N pixels lowers every short lag by about
    # S k (S the summed covariance, k ~ 3/N for a plane); for a boxcar of width
    # w the transfer is g(D) = 2 - (1 - |dx|/w)(1 - |dy|/w).
    k = float(np.mean(bias_terms))
    if width is None:
        transfer = np.ones((size, size))
    else:
        d = np.abs(np.arange(-max_lag, max_lag + 1)) / float(width)
        transfer = 2.0 - np.outer(1.0 - d, 1.0 - d)
    denominator = 1.0 - k * float(transfer.sum())
    info["bias_denominator"] = denominator
    if not denominator > 0.5:
        raise ValueError(
            f"background-removal bias correction unstable (1 - k sum(g) = {denominator:.3f}); "
            "use larger tiles or a smaller max_lag"
        )
    covariance = covariance + covariance.sum() / denominator * k * transfer
    if not covariance[max_lag, max_lag] > 0:
        raise ValueError("measured sky variance is not positive")
    correlation = NoiseCorrelation.from_map(covariance, source)
    total = correlation.total()
    block_factors = [correlation.block_factor(n) for n in range(2, size + 1)] or [1.0]
    ring = np.ones((size, size), dtype=bool)
    ring[1:-1, 1:-1] = False
    info.update(
        pairs_zero_lag=float(pairs[max_lag, max_lag]),
        sum=total,
        min_block_factor=float(min(block_factors)),
        outer_ring_sum=float(correlation.rho[ring].sum()) if size > 1 else 0.0,
    )
    if not np.isfinite(total) or total <= 0 or min(block_factors) <= 0:
        raise ValueError(
            f"unphysical measured correlation (sum(rho)={total:.3g}, "
            f"min block factor={min(block_factors):.3g})"
        )
    return correlation, info


# Isotropic model for rho fitted to block factors (NCORRn cards): a delta core
# plus non-negative Gaussians of 12 widths 0.35 * 2**(k/2) px (0.35-15.8 px).
_FIT_WIDTHS = 0.35 * 2.0 ** (np.arange(12) / 2.0)
DEFAULT_FIT_HALF_WIDTH = 20
DEFAULT_FIT_RIDGE = 1e-4


def fit_block_factors(block_factors, *, half_width=DEFAULT_FIT_HALF_WIDTH,
                      ridge=DEFAULT_FIT_RIDGE, source="NCORR-fit"):
    """Isotropic rho whose block factors match ``block_factors`` (``{n: BF(n)}``).

    Meant for the ``NCORRn`` cards of a PHANGS-7DT ``_err`` header (n = 2, 4,
    8, 16), when no NOISECOR is available. The model is
    ``rho = (1 - sum a) delta + sum a_k exp(-r^2 / 2 s_k^2)`` with ``a_k >= 0``
    and ``sum a <= 1``, stored on ``(2 half_width + 1)`` pixels like NOISECOR. It is
    fitted by non-negative least squares on the relative block-factor residuals,
    with a small ridge term that spreads the weights.

    On the 20 NGC3627 bands this reproduces the product NOISECOR block
    factors within 3.3 % for n <= 16 and within 6.3 % for n = 24-40. sum(rho)
    is within 3 % (median) and -12 to +6 % at worst.

    Returns ``(NoiseCorrelation, info)`` with the per-size residuals.
    Raises ``ValueError`` with fewer than two usable sizes (n >= 2, finite, > 0).
    """
    from scipy.optimize import minimize, nnls

    targets = {}
    for size, value in dict(block_factors).items():
        try:
            size, value = int(size), float(value)
        except (TypeError, ValueError):
            continue
        if size >= 2 and np.isfinite(value) and value > 0:
            targets[size] = value
    if len(targets) < 2:
        raise ValueError("need block factors for at least two block sizes (n >= 2)")
    half_width = int(half_width)
    sizes = sorted(targets)
    lags = np.arange(-half_width, half_width + 1, dtype=np.float64)
    r2 = lags[:, None] ** 2 + lags[None, :] ** 2
    basis = [np.exp(-r2 / (2.0 * width ** 2)) for width in _FIT_WIDTHS]
    delta = (r2 == 0).astype(np.float64)
    goal = np.array([targets[n] for n in sizes])
    model = np.array([[NoiseCorrelation(b).block_factor(n) for b in basis] for n in sizes])
    design = (model - 1.0) / goal[:, None]
    rhs = (goal - 1.0) / goal
    if ridge and ridge > 0:
        design = np.vstack([design, np.sqrt(float(ridge)) * np.eye(len(basis))])
        rhs = np.concatenate([rhs, np.zeros(len(basis))])
    weights, _ = nnls(design, rhs)
    if weights.sum() > 1.0:
        result = minimize(
            lambda v: float(np.sum((design @ v - rhs) ** 2)),
            weights / weights.sum(),
            method="SLSQP",
            bounds=[(0.0, None)] * len(weights),
            constraints=[{"type": "ineq", "fun": lambda v: 1.0 - v.sum()}],
        )
        weights = np.clip(result.x, 0.0, None)
        if weights.sum() > 1.0:
            weights = weights / weights.sum()
    rho = (1.0 - weights.sum()) * delta + sum(w * b for w, b in zip(weights, basis))
    fitted = NoiseCorrelation.from_map(rho, source)
    residuals = {n: fitted.block_factor(n) / targets[n] - 1.0 for n in sizes}
    info = {
        "sizes": sizes,
        "targets": targets,
        "residuals": residuals,
        "max_residual": float(max(abs(v) for v in residuals.values())),
        "terms": int(np.count_nonzero(weights > 1e-9)),
    }
    return fitted, info


def empty_aperture_check(data, sigma, mask, rho, sizes=(3, 5, 9, 15), n_apertures=400, seed=0):
    """Compare the scatter of empty-aperture sums with the propagated error.

    Square ``n x n`` apertures are placed at random where every pixel is valid
    sky (``mask`` true, finite ``data`` and ``sigma``). For each size the result
    holds the number of apertures, the measured scatter of their sums
    (1.4826 x MAD), the median predicted error ``sqrt(sum_ij s_i s_j rho(i - j))``
    and their ratio (``> 1``: the propagated errors are too small).
    """
    values = np.asarray(data, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values) & np.isfinite(sigma)
    integral = np.pad(np.cumsum(np.cumsum(valid, axis=0), axis=1), ((1, 0), (1, 0)))
    rng = np.random.default_rng(seed)
    results = []
    for size in sizes:
        size = int(size)
        counts = (
            integral[size:, size:] - integral[:-size, size:]
            - integral[size:, :-size] + integral[:-size, :-size]
        )
        corners = np.argwhere(counts == size * size)
        if corners.shape[0] == 0:
            results.append({"size": size, "n": 0, "measured": np.nan, "predicted": np.nan, "ratio": np.nan})
            continue
        picks = corners[rng.choice(corners.shape[0], min(n_apertures, corners.shape[0]), replace=False)]
        sums = []
        predicted = []
        for y, x in picks:
            window = (slice(y, y + size), slice(x, x + size))
            sums.append(values[window].sum())
            predicted.append(np.sqrt(region_variance(sigma[window], None, rho)))
        sums = np.asarray(sums)
        measured = 1.4826 * float(np.median(np.abs(sums - np.median(sums))))
        expected = float(np.median(predicted))
        results.append({
            "size": size,
            "n": int(len(sums)),
            "measured": measured,
            "predicted": expected,
            "ratio": measured / expected if expected > 0 else np.nan,
        })
    return results


def resample_jacobian(input_wcs, output_wcs) -> np.ndarray:
    """``M`` for :meth:`NoiseCorrelation.resample_block`: input-pixel offset per output pixel.

    ``M = inv(J_in) @ J_out`` with ``J`` the celestial pixel-scale matrices, so
    ``M @ (dx, dy)`` is the input offset of an output step ``(dx, dy)``.
    """
    j_in = np.asarray(input_wcs.celestial.pixel_scale_matrix, dtype=np.float64)
    j_out = np.asarray(output_wcs.celestial.pixel_scale_matrix, dtype=np.float64)
    return np.linalg.solve(j_in, j_out)


def _centred_square(array):
    """Zero-pad a centred odd-shaped array to an odd square."""
    size = max(array.shape)
    pad_y = (size - array.shape[0]) // 2
    pad_x = (size - array.shape[1]) // 2
    return np.pad(array, ((pad_y, pad_y), (pad_x, pad_x)))


def region_variance(sigma_map, mask, rho, clip=True) -> float:
    """Variance of the sum over ``mask``: ``sum_ij s_i s_j rho(i - j)``.

    Pixels with non-finite sigma are excluded. ``rho`` is a NoiseCorrelation or a
    centred odd square array. A rho that is not positive definite can give a
    negative sum; it is clipped at 0 unless ``clip=False``.
    """
    if isinstance(rho, NoiseCorrelation):
        rho = rho.rho
    rho = np.asarray(rho, dtype=np.float64)
    sigma = np.asarray(sigma_map, dtype=np.float64)
    valid = np.isfinite(sigma)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if not valid.any():
        return 0.0
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    window = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    weights = np.where(valid[window], sigma[window], 0.0)
    if rho.size == 1:
        return float(rho.ravel()[0] * np.sum(weights ** 2))
    smoothed = signal.convolve(weights, rho, mode="same")
    variance = float(np.sum(weights * smoothed))
    return max(variance, 0.0) if clip else variance
