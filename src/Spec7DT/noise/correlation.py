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


def measure_sky_noise_correlation(
    data,
    invalid=None,
    *,
    max_lag=3,
    tile=512,
    max_tiles=8,
    clip=4.0,
    highpass=33,
    grow=5,
    min_sky_fraction=0.5,
    source="measured-sky",
):
    """Measure the native pixel correlation of an image from its source-free sky.

    ``data`` is the background-subtracted image and ``invalid`` marks coverage
    gaps. The image is cut into ``tile`` x ``tile`` tiles; the ``max_tiles``
    tiles with the most usable sky (at least ``min_sky_fraction``) are used, so
    the galaxy itself is avoided. In each tile sources (5 x 5 mean more than ``clip``
    sigma above the median, see :func:`_sky_tile_mask`) are masked and the mask is grown by ``grow`` pixels; a masked boxcar mean
    of ``highpass`` pixels is subtracted to remove residual large-scale structure
    (the resulting bias of about ``-sum(cov) / highpass**2`` per lag is
    corrected). Covariances of all tiles are pooled per lag, then normalised at
    zero lag.

    Returns ``(NoiseCorrelation, info)``; ``info`` holds the tile count and pixel
    pairs. Raises ``ValueError`` when no tile has enough sky.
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
    tile = int(max(min(tile, ny, nx), 4 * max_lag + 8))
    candidates = []
    for y0 in range(0, max(ny - tile, 0) + 1, tile):
        for x0 in range(0, max(nx - tile, 0) + 1, tile):
            window = (slice(y0, y0 + tile), slice(x0, x0 + tile))
            block = invalid[window]
            covered = 1.0 - float(np.count_nonzero(block)) / block.size
            if covered >= min_sky_fraction:
                candidates.append((covered, window))
    scored = []
    for covered, window in candidates:
        tile_data = np.asarray(values[window], dtype=np.float64)
        sky = _sky_tile_mask(tile_data, invalid[window], clip, grow)
        fraction = float(np.count_nonzero(sky)) / sky.size
        if fraction >= min_sky_fraction:
            scored.append((fraction, window, tile_data, sky))
    scored.sort(key=lambda item: -item[0])
    scored = scored[: int(max_tiles)]
    if not scored:
        raise ValueError("no tile has enough source-free sky to measure the noise correlation")

    size = 2 * max_lag + 1
    numerator = np.zeros((size, size))
    pairs = np.zeros((size, size))
    inverse_count = 0.0
    sky_count = 0.0
    for _, _, tile_data, sky in scored:
        weight = sky.astype(np.float64)
        x = np.where(sky, tile_data, 0.0)
        if highpass and highpass > 1:
            norm = uniform_filter(weight, int(highpass), mode="constant")
            mean = uniform_filter(x, int(highpass), mode="constant")
            with np.errstate(invalid="ignore", divide="ignore"):
                local = np.where(norm > 0, mean / norm, 0.0)
                counts = norm * float(highpass) ** 2
                inverse_count += float(np.sum(1.0 / counts[sky]))
            sky_count += float(np.count_nonzero(sky))
            x = np.where(sky, tile_data - local, 0.0)
        else:
            x = np.where(sky, tile_data - tile_data[sky].mean(), 0.0)
        ty, tx = x.shape
        for dy in range(0, max_lag + 1):
            for dx in range(-max_lag, max_lag + 1):
                if dy == 0 and dx < 0:
                    continue
                a = (slice(0, ty - dy), slice(max(0, -dx), tx - max(0, dx)))
                b = (slice(dy, ty), slice(max(0, dx), tx + min(0, dx)))
                value = float(np.sum(x[a] * x[b]))
                count = float(np.sum(weight[a] * weight[b]))
                for iy, ix in ((max_lag + dy, max_lag + dx), (max_lag - dy, max_lag - dx)):
                    numerator[iy, ix] += value
                    pairs[iy, ix] += count
                    if dy == 0 and dx == 0:
                        break
    with np.errstate(invalid="ignore", divide="ignore"):
        covariance = np.where(pairs > 0, numerator / np.maximum(pairs, 1.0), 0.0)
    if sky_count:
        # Subtracting a local mean of N valid pixels lowers every short lag by
        # about S <1/N>, with S the summed covariance; undo it
        # (S' = S (1 - L**2 <1/N>), L**2 the number of measured lags).
        k = inverse_count / sky_count
        if size * size * k < 0.5:
            covariance = covariance + covariance.sum() / (1.0 - size * size * k) * k
    correlation = NoiseCorrelation.from_map(covariance, source)
    info = {
        "tiles": len(scored),
        "tile_size": tile,
        "pairs_zero_lag": float(pairs[max_lag, max_lag]),
        "max_lag": max_lag,
    }
    return correlation, info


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
