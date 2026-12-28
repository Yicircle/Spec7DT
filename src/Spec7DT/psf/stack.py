"""Stacked empirical PSF out to the wings (Spec7DT 0.18, design item P5; opt-in).

``SafePSFConfig(empirical_method="stack")`` uses :func:`build_stacked_epsf`
instead of the Gaussian-mixture fit:

- stamps reach ``radius_arcsec`` (30" by default; 121 px at 0.505"/px);
- the local background is the clipped median of the annulus between the
  normalization radius and the stamp edge;
- neighbouring sources are masked from a segmentation of each stamp, and stars
  with a bright neighbour or a masked core are skipped;
- only point sources are stacked: from up to ``star_pool`` (200) candidates, those
  whose half-light radius lies on the stellar locus, and of these the
  ``max_stars`` (100) brightest (0.18.3). Galaxies and stars with a saturated,
  flattened core are larger;
- every star is normalized by its flux inside ``norm_radius_arcsec`` (25" by
  default, the ZP_TOT aperture), integrated over its masked radial profile;
- the stack is the per-pixel median; beyond the core it is replaced by its
  azimuthal profile, which suppresses noise in the wings.

The result is checked against the growth curves of the stars themselves: the
encircled energy at ``growth_radii_arcsec`` (9" and 12") must agree with the
median star within ``growth_tolerance`` (0.3 %). The stack is returned at the
native pixel scale (an effective PSF). It is instrument-independent: every
size is given in arcsec.
"""

from __future__ import annotations

import numpy as np

DEFAULT_STACK_RADIUS_ARCSEC = 30.0
DEFAULT_NORM_RADIUS_ARCSEC = 25.0
DEFAULT_GROWTH_RADII_ARCSEC = (9.0, 12.0)
DEFAULT_GROWTH_TOLERANCE = 0.003
# Width of the stellar locus in ln(half-light radius): measured within these bounds,
# cut at LOCUS_NSIGMA.
LOCUS_SIGMA_RANGE = (0.07, 0.10)
LOCUS_NSIGMA = 3.0


def _radius_grid(size):
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    return np.hypot(x, y)


def _ring_profile(stamp, valid, radius, ring_index, nrings, statistic="mean"):
    """Per-ring mean (or median) of the valid pixels; NaN for empty rings."""
    profile = np.full(nrings, np.nan)
    flat_index = ring_index[valid]
    flat_value = stamp[valid]
    if statistic == "mean":
        sums = np.bincount(flat_index, weights=flat_value, minlength=nrings)[:nrings]
        counts = np.bincount(flat_index, minlength=nrings)[:nrings]
        with np.errstate(invalid="ignore", divide="ignore"):
            profile = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        return profile
    for ring in range(nrings):
        values = flat_value[flat_index == ring]
        if values.size:
            profile[ring] = float(np.median(values))
    return profile


def _enclosed(profile, ring_area, ring_radius, radius_px):
    """Flux inside ``radius_px`` from a ring profile (empty rings interpolated)."""
    finite = np.isfinite(profile)
    if not finite.any():
        return np.nan
    filled = np.interp(ring_radius, ring_radius[finite], profile[finite])
    inside = ring_radius <= radius_px
    return float(np.sum(filled[inside] * ring_area[inside]))


def _point_source_locus(half_light_radii):
    """``(keep, centre)``: which half-light radii lie on the stellar locus, and its centre.

    The centre is the half-sample mode of ln(r50), which a tail of extended sources does
    not move. The width is measured on the compact side only.
    """
    values = np.log(np.asarray(half_light_radii, dtype=float))
    ordered = np.sort(values)
    sample = ordered
    while len(sample) > 3:
        count = (len(sample) + 1) // 2
        widths = sample[count - 1:] - sample[:len(sample) - count + 1]
        start = int(np.argmin(widths))
        sample = sample[start:start + count]
    mode = float(np.mean(sample))
    compact = mode - ordered[ordered <= mode]
    low, high = LOCUS_SIGMA_RANGE
    sigma = 1.4826 * float(np.median(compact)) if len(compact) >= 5 else low
    sigma = min(max(sigma, low), high)
    return np.abs(values - mode) < LOCUS_NSIGMA * sigma, float(np.exp(mode))


def build_stacked_epsf(
    image,
    pixel_scale,
    *,
    fwhm_arcsec=None,
    saturation=None,
    radius_arcsec=DEFAULT_STACK_RADIUS_ARCSEC,
    norm_radius_arcsec=DEFAULT_NORM_RADIUS_ARCSEC,
    growth_radii_arcsec=DEFAULT_GROWTH_RADII_ARCSEC,
    growth_tolerance=DEFAULT_GROWTH_TOLERANCE,
    min_stars=20,
    max_stars=100,
    star_pool=200,
    neighbour_flux_limit=0.1,
    thresholds=(50.0, 25.0, 15.0, 8.0),
):
    """Stacked effective PSF of ``image`` (see module docstring).

    Returns ``(psf, info)``: ``psf`` is a ``(2R+1, 2R+1)`` array, non-negative,
    normalized to 1 inside ``norm_radius_arcsec``. Raises ``ValueError`` with the
    reason when there are too few usable stars or the growth-curve check fails.
    """
    from astropy.stats import sigma_clipped_stats
    from photutils.detection import DAOStarFinder
    from photutils.segmentation import detect_sources
    from scipy.ndimage import binary_dilation, shift

    pixel_scale = float(pixel_scale)
    if not np.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError("pixel scale is not positive")
    if not radius_arcsec > norm_radius_arcsec:
        raise ValueError("radius_arcsec must exceed norm_radius_arcsec (background annulus)")
    image = np.asarray(image)
    half = int(np.ceil(radius_arcsec / pixel_scale))
    size = 2 * half + 1
    norm_px = norm_radius_arcsec / pixel_scale
    fwhm_px = max(2.0, (fwhm_arcsec or 3.0 * pixel_scale) / pixel_scale)
    core_px = 3.0 * fwhm_px
    radius = _radius_grid(size)
    ring_index = np.rint(radius).astype(int)
    nrings = half + 1
    ring_area = np.bincount(ring_index.ravel(), minlength=nrings)[:nrings].astype(float)
    ring_radius = np.arange(nrings, dtype=float)
    annulus = (radius >= norm_px) & (radius <= half)
    growth_px = [r / pixel_scale for r in growth_radii_arcsec]

    _, median, std = sigma_clipped_stats(image, sigma=5.0)
    if not np.isfinite(std) or std <= 0:
        raise ValueError("image noise could not be measured")
    sources = None
    for threshold in thresholds:
        sources = DAOStarFinder(fwhm=fwhm_px, threshold=threshold * std)(image - median)
        if sources is not None and len(sources) >= 5 * min_stars:
            break
    if sources is None or len(sources) < min_stars:
        raise ValueError(f"only {0 if sources is None else len(sources)} star candidates")
    column = "flux" if "flux" in sources.colnames else "peak"
    order = np.argsort(np.asarray(sources[column], dtype=float))[::-1]

    stamps, growth, half_light = [], [], []
    curve_px = np.arange(int(norm_px) + 1, dtype=float)
    skipped = {"edge": 0, "invalid": 0, "saturated": 0, "background": 0, "neighbour": 0,
               "core": 0, "flux": 0, "extended": 0}
    for row in sources[order]:
        ix, iy = int(round(float(row["xcentroid"]))), int(round(float(row["ycentroid"])))
        if iy - half < 0 or ix - half < 0 or iy + half >= image.shape[0] or ix + half >= image.shape[1]:
            skipped["edge"] += 1
            continue
        stamp = np.array(image[iy - half:iy + half + 1, ix - half:ix + half + 1], dtype=np.float64)
        valid = np.isfinite(stamp)
        if valid.mean() < 0.99:
            skipped["invalid"] += 1
            continue
        if saturation is not None and np.nanmax(stamp) >= float(saturation):
            skipped["saturated"] += 1
            continue
        ring = stamp[annulus & valid]
        _, background, ring_std = sigma_clipped_stats(ring, sigma=3.0)
        if not np.isfinite(background) or not np.isfinite(ring_std) or ring_std > 2.0 * std:
            skipped["background"] += 1
            continue
        stamp = np.where(valid, stamp - background, 0.0)
        segments = detect_sources(stamp, 3.0 * max(ring_std, 1e-12),
                                  npixels=max(5, int(np.pi * (fwhm_px / 2.0) ** 2)), mask=~valid)
        if segments is None:
            skipped["flux"] += 1
            continue
        labels = segments.data
        central = int(labels[half, half])
        if central == 0:
            skipped["core"] += 1
            continue
        central_flux = float(np.sum(stamp[labels == central]))
        others = (labels > 0) & (labels != central)
        if others.any():
            neighbour_flux = np.bincount(labels[others], weights=stamp[others])
            if central_flux <= 0 or np.max(neighbour_flux) > neighbour_flux_limit * central_flux:
                skipped["neighbour"] += 1
                continue
            others = binary_dilation(others, iterations=int(max(2, round(fwhm_px))))
        masked = ~valid | others
        if np.any(masked & (radius <= core_px)):
            skipped["core"] += 1
            continue
        # Centre on the flux-weighted centroid of the core.
        core = (radius <= 2.0 * fwhm_px) & ~masked
        weights = np.maximum(stamp, 0.0) * core
        total = float(weights.sum())
        if total <= 0:
            skipped["flux"] += 1
            continue
        y, x = np.mgrid[-half:half + 1, -half:half + 1]
        cy, cx = float(np.sum(y * weights) / total), float(np.sum(x * weights) / total)
        stamp = shift(np.where(masked, 0.0, stamp), (-cy, -cx), order=3, mode="constant", cval=0.0)
        masked = shift(masked.astype(float), (-cy, -cx), order=0, mode="constant", cval=1.0) > 0.5
        masked = binary_dilation(masked, iterations=1) if masked.any() else masked
        good = ~masked
        profile = _ring_profile(stamp, good, radius, ring_index, nrings)
        flux = _enclosed(profile, ring_area, ring_radius, norm_px)
        if not np.isfinite(flux) or flux <= 0:
            skipped["flux"] += 1
            continue
        curve = [_enclosed(profile / flux, ring_area, ring_radius, r) for r in curve_px]
        r50 = float(np.interp(0.5, curve, curve_px))
        if not r50 > 0:
            skipped["flux"] += 1
            continue
        half_light.append(r50 * pixel_scale)
        stamp = stamp / flux
        growth.append([_enclosed(profile / flux, ring_area, ring_radius, r) for r in growth_px])
        stamps.append(np.where(good, stamp, np.nan).astype(np.float32))
        if len(stamps) >= max(star_pool, max_stars):
            break
    pool, locus = len(stamps), None
    if pool >= min_stars:
        # Sources are in order of brightness, so the first ones kept are the brightest.
        keep, locus = _point_source_locus(half_light)
        skipped["extended"] = int(pool - np.count_nonzero(keep))
        chosen = np.flatnonzero(keep)[:max_stars]
        stamps, growth = [stamps[i] for i in chosen], [growth[i] for i in chosen]
    if len(stamps) < min_stars:
        raise ValueError(
            f"only {len(stamps)} isolated unsaturated point sources with full {radius_arcsec:g}\" stamps "
            f"(need {min_stars}; skipped: "
            + ", ".join(f"{key} {value}" for key, value in skipped.items() if value)
            + ")"
        )

    cube = np.stack(stamps)
    coverage = np.mean(np.isfinite(cube), axis=0)
    with np.errstate(invalid="ignore"):
        stack = np.nanmedian(cube, axis=0)
    stack[coverage < 0.5] = np.nan
    # Wings: the azimuthal profile of the stack beyond the core.
    profile = _ring_profile(np.nan_to_num(stack), np.isfinite(stack), radius, ring_index, nrings,
                            statistic="median")
    finite = np.isfinite(profile)
    if not finite.any():
        raise ValueError("stacked PSF has no valid pixels")
    smooth = np.interp(radius, ring_radius[finite], profile[finite])
    wing = (radius > core_px) | ~np.isfinite(stack)
    psf = np.where(wing, smooth, stack)
    psf = np.maximum(psf, 0.0)
    model_profile = _ring_profile(psf, np.ones_like(psf, dtype=bool), radius, ring_index, nrings)
    norm = _enclosed(model_profile, ring_area, ring_radius, norm_px)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("stacked PSF has no flux inside the normalization radius")
    psf = psf / norm
    model_profile = model_profile / norm
    model_growth = [_enclosed(model_profile, ring_area, ring_radius, r) for r in growth_px]
    star_growth = np.median(np.asarray(growth, dtype=float), axis=0)
    differences = [float(m - s) for m, s in zip(model_growth, star_growth)]
    info = {
        "stars": len(stamps),
        "candidates": pool,
        "half_light_radius_arcsec": locus,
        "stamp_size": size,
        "norm_radius_arcsec": float(norm_radius_arcsec),
        "growth_radii_arcsec": [float(r) for r in growth_radii_arcsec],
        "growth_model": [float(v) for v in model_growth],
        "growth_stars": [float(v) for v in star_growth],
        "growth_difference": differences,
        "skipped": skipped,
    }
    worst = max(abs(value) for value in differences)
    if worst > growth_tolerance:
        raise ValueError(
            f"stacked PSF growth curve differs from the stars by {100 * worst:.2f} % "
            f"(> {100 * growth_tolerance:.2g} %) at "
            + ", ".join(f'{r:g}"' for r in growth_radii_arcsec)
        )
    return psf, info


__all__ = [
    "DEFAULT_GROWTH_RADII_ARCSEC",
    "DEFAULT_GROWTH_TOLERANCE",
    "DEFAULT_NORM_RADIUS_ARCSEC",
    "DEFAULT_STACK_RADIUS_ARCSEC",
    "build_stacked_epsf",
]
