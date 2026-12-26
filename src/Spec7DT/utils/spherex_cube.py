from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from ..handlers.filter_handler import Filters
from ..noise.correlation import NoiseCorrelation
from ..handlers.spherex_response import (
    SPHEREX_CALIBRATION_VERSION,
    band_name_for_channel,
    register_spherex_filter,
)
from ..psf.models import ImageProductMetadata, make_product_id
from ..psf.products import sampling_from_header, wcs_metadata_from_header
from .effective_wavelength import PROVENANCE_KEY as WAVELENGTH_MAPS_KEY, map_record
from .reporting import emit_alert, emit_detail


PSF_COMMON_MODE = "CUBE-COMMON"
PSF_PLANE_MODE = "CUBE-PLANE"
PSF_MISMATCH_POLICIES = ("keep", "broaden", "drop")
# Noise-correlation block sizes written as NCORRF<n> band-header keys.  Lags
# beyond the stored NOISE_CORR stamp are taken as zero.
NOISE_CORRELATION_BLOCK_SIZES = tuple(range(2, 17))
# Largest |rho| allowed on the outermost NOISE_CORR ring before the zero
# extension used for large blocks is reported as unreliable.
NOISE_CORRELATION_RING_TOLERANCE = 1e-3
NOISE_CORRELATION_METHOD = "OS-COVARIANCE"
MIN_PLANE_QUALITY_VERSION = (6,)
MIN_PROJECTION_VERSION = 7
# PROJVER 8 rejects single-pixel negative L2 outliers before the coadd; older
# products get the producer's interim per-plane "negative hole" mask.
NEGATIVE_HOLE_FIXED_PROJECTION_VERSION = 8
NEGATIVE_HOLE_SIGMA = 10.0
NEGATIVE_HOLE_DILATION = 3
# SYSCORR grammar of PLQVER 6.x: COMPONENT:SCOPE with these scopes.
SYS_SCOPES = ("PLANE", "DETECTOR")
PARTIAL_REJECTION_BIT_NAME = "PARTIAL_REJECTION"
# Optional PLANE_QUALITY v6 component columns and their band-header keys.
SYS_COMPONENT_KEYS = {
    "PLANE": "SPXSYSPL",
    "DICHROIC": "SPXSYSDI",
    "PSF": "SPXSYSPS",
    "CAL": "SPXSYSCA",
}
_HOMOGENIZED_REQUIRED_HDUS = (
    "PSF_COVERAGE",
    "FLAGS",
    "PLANE_QUALITY",
    "PSF_INPUTS",
    "NOISE_CORR",
)
_PLANE_QUALITY_COLUMNS = {
    "PLANE",
    "PLANEQ",
    "QFLAGS",
    "ERRSCALE",
    "PSFQ",
    "PSF_R80_EXCESS",
    "SYS_FRAC",
}


_STRUCTURAL_KEYS = {
    "SIMPLE",
    "BITPIX",
    "EXTEND",
    "XTENSION",
    "PCOUNT",
    "GCOUNT",
    "CHECKSUM",
    "DATASUM",
    "EXTNAME",
}
_WCS_KEY = re.compile(
    r"^(?:WCSAXES|CRPIX\d+|CDELT\d+|CUNIT\d+|CTYPE\d+|CRVAL\d+|"
    r"CROTA\d+|CD\d+_\d+|PC\d+_\d+|PV\d+_\d+|PS\d+_\d+|"
    r"RADESYS|RADECSYS|EQUINOX|LONPOLE|LATPOLE|WCSNAME|MJDREF)[A-Z]?$"
)


def _is_mjy_per_pixel(value) -> bool:
    normalized = str(value).strip().lower().replace(" ", "")
    return normalized in {"mjy/pixel", "mjy/pix", "mjypixel-1", "mjypix-1"}


def _band_from_wavelength(wavelength_um: float) -> str:
    if not np.isfinite(wavelength_um) or wavelength_um <= 0:
        raise ValueError(f"Invalid SPHEREx channel wavelength: {wavelength_um}")
    wavelength_nm = int(np.floor(float(wavelength_um) * 1000.0 + 0.5))
    return f"m{wavelength_nm}"


def _selected_indices(channels, channel_count: int) -> list[int]:
    if channels is None:
        return list(range(channel_count))
    if isinstance(channels, slice):
        return list(range(channel_count))[channels]
    if isinstance(channels, (int, np.integer)) and not isinstance(channels, (bool, np.bool_)):
        channels = [int(channels)]

    try:
        indices = [int(value) for value in channels]
    except (TypeError, ValueError) as exc:
        raise TypeError("channels must be None, a slice, or zero-based integer indices") from exc
    if len(indices) != len(set(indices)):
        raise ValueError("channels contains duplicate indices")
    if any(index < 0 or index >= channel_count for index in indices):
        raise IndexError(
            f"SPHEREx channel indices must be within [0, {channel_count - 1}]"
        )
    return indices


def _slice_header(primary_header, image_header, hdul, shape, channel) -> fits.Header:
    from .file_handler import GalaxyImageSet

    merged = GalaxyImageSet._merge_primary_and_image_headers(
        primary_header,
        image_header,
    )
    cleaned = merged.copy()
    for key in list(cleaned.keys()):
        normalized = str(key).strip().upper()
        if (
            normalized in _STRUCTURAL_KEYS
            or re.fullmatch(r"NAXIS\d*", normalized)
            or _WCS_KEY.fullmatch(normalized)
        ):
            while key in cleaned:
                del cleaned[key]

    try:
        celestial = WCS(image_header, fobj=hdul, relax=True).celestial
        celestial_header = celestial.to_header(relax=True)
    except Exception as exc:
        raise ValueError(f"SPHEREx cube celestial WCS could not be extracted: {exc}") from exc
    if celestial.pixel_n_dim != 2 or celestial.world_n_dim != 2:
        raise ValueError("SPHEREx cube must contain exactly two celestial WCS axes")

    cleaned.update(celestial_header)
    cleaned["NAXIS"] = 2
    cleaned["NAXIS1"] = int(shape[1])
    cleaned["NAXIS2"] = int(shape[0])
    cleaned["BUNIT"] = ("mJy", "Flux density assigned to one output pixel")
    cleaned["ORIGUNIT"] = ("mJy/pixel", "Unit in source cube extension")
    cleaned["FILTER"] = (channel["band"], "Spec7DT SPHEREx channel label")
    cleaned["DETECTOR"] = (channel["detector"], "SPHEREx detector band")
    cleaned["SUBCHAN"] = (channel["subchannel"], "17-channel subchannel")
    cleaned["WAVELEN"] = (channel["wavelength"], "Nominal wavelength [um]")
    cleaned["WL_MIN"] = (channel["wl_min"], "Nominal lower wavelength [um]")
    cleaned["WL_MAX"] = (channel["wl_max"], "Nominal upper wavelength [um]")
    cleaned["BANDWID"] = (channel["bandwidth"], "Nominal bandwidth [um]")
    cleaned["SPEC_R"] = (channel["resolution"], "Nominal resolving power")
    cleaned["SPHPLN"] = (channel["index"] + 1, "One-based source cube plane")
    cleaned["SRCEXT"] = ("IMAGE_MJYPIX", "Source cube science extension")
    cleaned.add_history(
        "Spec7DT imported this 2-D band from a SPHEREx spectro-photometric mosaic."
    )
    return cleaned


def _header_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    return str(value).strip().upper() in {"T", "TRUE", "1", "Y", "YES"}


def psf_homogenization_mode(primary_header) -> str | None:
    """Return ``'CUBE-COMMON'`` for a supported homogenized cube, else ``None``.

    ``CUBE-PLANE`` products have plane-dependent resolution and cannot be used
    for pixel SEDs, so they are rejected.  A cube that claims ``PSFMATCH`` with
    any other mode is also rejected rather than treated as a native mosaic,
    because the native path would synthesize a pre-homogenization PSF for it.
    """

    mode = str(primary_header.get("PSFMODE", "") or "").strip().upper()
    if mode == PSF_PLANE_MODE:
        raise ValueError(
            "SPHEREx PSFMODE='CUBE-PLANE' cubes have plane-dependent resolution and "
            "cannot be used for pixel SEDs; use the CUBE-COMMON (*-PSFCOMMON) product"
        )
    if not _header_bool(primary_header.get("PSFMATCH")):
        return None
    if mode == PSF_COMMON_MODE:
        return PSF_COMMON_MODE
    raise ValueError(
        f"SPHEREx cube has PSFMATCH=T with unsupported PSFMODE={mode or None!r}; "
        f"only {PSF_COMMON_MODE!r} is supported"
    )


def spherex_prf(sigma_px: float, oversample: int = 5) -> np.ndarray:
    """Gaussian(sigma_px) convolved with a one-native-pixel box.

    The stamp is sampled at sub-pixel centres, has odd size, is centred on a
    native pixel centre, and sums to one.
    """

    sigma_px = float(sigma_px)
    oversample = int(oversample)
    if not np.isfinite(sigma_px) or sigma_px <= 0:
        raise ValueError(f"PRF sigma must be finite and positive; got {sigma_px}")
    if oversample < 1 or oversample % 2 == 0:
        raise ValueError("PRF oversampling must be a positive odd integer")
    from scipy.special import erf

    half = int(np.ceil(8.0 * np.hypot(sigma_px, np.sqrt(1.0 / 12.0))))
    size = (2 * half + 1) * oversample
    x = (np.arange(size) - (size - 1) / 2.0) / oversample
    scale = np.sqrt(2.0) * sigma_px
    profile = 0.5 * (erf((x + 0.5) / scale) - erf((x - 0.5) / scale))
    prf = np.outer(profile, profile)
    return prf / prf.sum()


def block_correlation_factor(noise_corr: np.ndarray, size: int) -> float:
    """Var(sum of a size x size block) / (size^2 sigma^2); 1 means uncorrelated.

    Legacy header value: non-finite lags count as zero and the result is clipped
    at 1.  Otherwise identical to :meth:`NoiseCorrelation.block_factor`.
    """

    noise_corr = np.asarray(noise_corr, dtype=float)
    if not np.isfinite(noise_corr).any():
        return 1.0
    finite = np.where(np.isfinite(noise_corr), noise_corr, 0.0)
    return max(NoiseCorrelation(finite).block_factor(size), 1.0)


def plane_noise_correlation(noise_corr, source) -> NoiseCorrelation:
    """NoiseCorrelation of one NOISE_CORR plane (non-finite lags count as zero).

    A plane without a positive finite zero lag cannot be normalised and is
    treated as white noise, like the legacy all-NaN NCORRF=1 cards.
    """

    noise_corr = np.asarray(noise_corr, dtype=float)
    try:
        return NoiseCorrelation.from_map(
            np.where(np.isfinite(noise_corr), noise_corr, 0.0), source
        )
    except ValueError as exc:
        emit_alert(
            f"{source} is unusable ({exc}); the band is treated as uncorrelated",
            context="SPHEREx import",
            dedupe_key=("spherex-noise-corr-unusable", source),
        )
        return NoiseCorrelation.white()


def _finite_or_none(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _set_header(header, key, value, comment=None):
    """Set a card unless its value cannot be represented in a FITS header."""

    if isinstance(value, (float, np.floating)):
        value = _finite_or_none(value)
    if value is None:
        if key in header:
            del header[key]
        return
    if isinstance(value, np.generic):
        value = value.item()
    header[key] = value if comment is None else (value, comment)


def _header_text(value) -> str | None:
    text = "" if value is None else str(value).strip()
    return text or None


def parse_version_tuple(value) -> tuple[int, ...] | None:
    """Parse a product version such as ``'6.1'``, ``'4   '``, ``7`` or ``[6, 1]``.

    Returns a tuple of integers, or ``None`` when the value is missing or not a
    dotted integer version.
    """

    if isinstance(value, (list, tuple)):
        try:
            parts = tuple(int(part) for part in value)
        except (TypeError, ValueError):
            return None
        return parts or None
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    if isinstance(value, (float, np.floating)):
        value = repr(float(value)) if np.isfinite(value) else None
    match = re.fullmatch(r"[vV]?(\d+(?:\.\d+)*)", _header_text(value) or "")
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def parse_version_int(value) -> int | None:
    """Major version as an integer (``'7'`` -> 7, ``'6.1'`` -> 6), else ``None``."""

    parts = parse_version_tuple(value)
    return None if parts is None else parts[0]


def parse_syscorr(value) -> dict[str, str]:
    """Parse ``SYSCORR`` (``'PLANE:PLANE,PSF:DETECTOR,...'``) to ``{component: scope}``."""

    scopes = {}
    for item in str(value or "").split(","):
        component, separator, scope = item.partition(":")
        component, scope = component.strip().upper(), scope.strip().upper()
        if separator and component and scope:
            scopes[component] = scope
    return scopes


def parse_extbias(value) -> tuple[float | None, ...]:
    """Parse ``EXTBIAS`` (per-detector percentages ``'1.9,1.4,...'``) to fractions."""

    if _header_text(value) is None:
        return ()
    return tuple(
        None if (percent := _finite_or_none(item)) is None else percent / 100.0
        for item in str(value).split(",")
    )


def syscorr_problems(value) -> list[str]:
    """Entries of a ``SYSCORR`` string outside the PLQVER 6.x grammar.

    Each comma-separated item must be ``COMPONENT:SCOPE`` with a known
    ``SYS_<COMPONENT>`` column and a scope in :data:`SYS_SCOPES`.
    """

    problems = []
    for item in str(value or "").split(","):
        if not item.strip():
            continue
        component, separator, scope = item.partition(":")
        component, scope = component.strip().upper(), scope.strip().upper()
        if not separator or component not in SYS_COMPONENT_KEYS or scope not in SYS_SCOPES:
            problems.append(item.strip())
    return problems


def resolve_error_scale(quality, median=None):
    """``(scale, source)`` of one plane's ERRSCALE with the producer's fallbacks.

    ``ERRSCALE`` -> ``ERRSCALE_REF`` (detector median over clean planes) ->
    primary ``ERRSCMED``.  ``(None, None)`` when none is finite and positive;
    1.0 is never assumed because it is about 15 % low.
    """

    for source, value in (
        ("ERRSCALE", quality.get("errscale")),
        ("ERRSCALE_REF", quality.get("errscale_ref")),
        ("ERRSCMED", median),
    ):
        value = _finite_or_none(value)
        if value is not None and value > 0:
            return value, source
    return None, None


def negative_hole_mask(
    plane,
    previous,
    following,
    error,
    valid,
    *,
    sigma=NEGATIVE_HOLE_SIGMA,
    dilation=NEGATIVE_HOLE_DILATION,
):
    """Producer's interim mask (Q9b) for single-plane negative holes.

    A hole core is a valid pixel below ``-sigma*error`` and ``sigma*error``
    below the lower of the finite adjacent-plane values (the one existing
    neighbour at the cube ends; pixels without a finite neighbour are not
    tested).  Cores are dilated ``dilation`` times in this plane only.
    Returns ``(mask, core_count)``; ``mask`` is restricted to ``valid``.
    """

    from scipy.ndimage import binary_dilation

    plane = np.asarray(plane, dtype=float)
    error = np.asarray(error, dtype=float)
    neighbours = [np.asarray(item, dtype=float) for item in (previous, following) if item is not None]
    if not neighbours:
        return np.zeros(plane.shape, dtype=bool), 0
    stacked = np.stack(neighbours)
    finite = np.isfinite(stacked)
    lowest = np.min(np.where(finite, stacked, np.inf), axis=0)
    threshold = sigma * error
    with np.errstate(invalid="ignore"):
        core = (
            np.asarray(valid, dtype=bool)
            & finite.any(axis=0)
            & np.isfinite(threshold)
            & (plane < -threshold)
            & (plane < lowest - threshold)
        )
    count = int(np.count_nonzero(core))
    if count == 0:
        return core, 0
    return binary_dilation(core, iterations=int(dilation)) & valid, count


def _wing_state(primary):
    """Per-detector PLQVER 6.2 wing keys as fractions; recorded, never applied."""

    def per_detector(prefix):
        values = tuple(
            None if (value := _finite_or_none(primary.get(f"{prefix}{detector}"))) is None
            else value / 100.0
            for detector in range(1, 7)
        )
        return values if any(value is not None for value in values) else ()

    return {
        "radius_px": _finite_or_none(primary.get("WINGR")),
        "fraction": per_detector("WINGF"),
        "error": per_detector("WINGE"),
        "beyond": per_detector("WINGX"),
        # A missing EXTBAPP means "not applied" (producer Q16).
        "extbias_applied": _header_bool(primary.get("EXTBAPP")),
    }


def _check_wing_model_cards(wing, filepath):
    """``psf_wing_model=True`` needs WINGR and a WINGF value for every detector."""
    missing = []
    if wing.get("radius_px") is None:
        missing.append("WINGR")
    fractions = tuple(wing.get("fraction") or ())
    for detector in range(1, 7):
        value = fractions[detector - 1] if detector <= len(fractions) else None
        if value is None or not value >= 0:
            missing.append(f"WINGF{detector}")
    if missing:
        raise ValueError(
            f"psf_wing_model=True needs the PLQVER 6.2 wing cards; {Path(filepath).name} "
            f"lacks or has invalid {', '.join(missing)}"
        )


def _detector_value(values, detector):
    return values[detector - 1] if 0 < detector <= len(values) else None


def _plane_quality_records(hdul, plane_count):
    table = hdul["PLANE_QUALITY"].data
    names = {str(name).upper(): str(name) for name in (table.columns.names or ())}
    missing = sorted(_PLANE_QUALITY_COLUMNS - set(names))
    if missing:
        raise ValueError("SPHEREx PLANE_QUALITY is missing columns: " + ", ".join(missing))
    records = {}
    for row in table:
        plane = int(row[names["PLANE"]])
        records[plane] = {
            "planeq": str(row[names["PLANEQ"]]).strip().upper(),
            "qflags": int(row[names["QFLAGS"]]),
            "errscale": _finite_or_none(row[names["ERRSCALE"]]),
            "errscale_ref": (
                _finite_or_none(row[names["ERRSCALE_REF"]]) if "ERRSCALE_REF" in names else None
            ),
            "psfq": str(row[names["PSFQ"]]).strip().upper(),
            "r80_excess": _finite_or_none(row[names["PSF_R80_EXCESS"]]),
            "sys_frac": _finite_or_none(row[names["SYS_FRAC"]]),
            # None when the optional v6 component column is absent.
            "sys_components": {
                component: (
                    _finite_or_none(row[names[f"SYS_{component}"]])
                    if f"SYS_{component}" in names
                    else None
                )
                for component in SYS_COMPONENT_KEYS
            },
        }
    missing_planes = sorted(set(range(plane_count)) - set(records))
    if missing_planes:
        raise ValueError(
            f"SPHEREx PLANE_QUALITY has no row for zero-based planes {missing_planes}"
        )
    return records


def _target_sigma_pixel(hdul):
    table = hdul["PSF_INPUTS"].data
    names = {str(name).upper(): str(name) for name in (table.columns.names or ())}
    if "TARGET_SIGMA" not in names:
        raise ValueError("SPHEREx PSF_INPUTS has no TARGET_SIGMA column")
    if "MODE" in names:
        modes = {str(value).strip().upper() for value in table[names["MODE"]]}
        if modes != {PSF_COMMON_MODE}:
            raise ValueError(f"SPHEREx PSF_INPUTS modes {sorted(modes)} are not {PSF_COMMON_MODE}")
    sigma = np.asarray(table[names["TARGET_SIGMA"]], dtype=float)
    sigma = sigma[np.isfinite(sigma)]
    if sigma.size == 0 or np.any(sigma <= 0):
        raise ValueError("SPHEREx PSF_INPUTS TARGET_SIGMA must be finite and positive")
    if np.ptp(sigma) > 1e-6 * float(np.max(sigma)):
        raise ValueError(
            "SPHEREx CUBE-COMMON cube has more than one TARGET_SIGMA "
            f"({float(np.min(sigma)):.6g}-{float(np.max(sigma)):.6g} px)"
        )
    return float(np.median(sigma))


def _reject_mask(hdul, filepath):
    value = hdul["FLAGS"].header.get("REJMASK")
    if value is None:
        emit_alert(
            f"SPHEREx FLAGS HDU in {filepath} has no REJMASK; flag-based pixel "
            "rejection was skipped",
            context="SPHEREx import",
            dedupe_key=("spherex-rejmask", str(filepath)),
        )
        return None
    return np.uint64(int(value))


def _named_bit(header, name) -> int | None:
    """Bit number whose ``BIT<n>`` header card equals ``name``, else ``None``."""

    for key, value in header.items():
        match = re.fullmatch(r"BIT(\d+)", str(key).strip().upper())
        if match and str(value).strip().upper() == name:
            return int(match.group(1))
    return None


def _partial_rejection_state(hdul, filepath, mask_partial_rejection):
    """Return ``(bit, PSF_MASK cube)`` for PARTIAL_REJECTION, or ``(None, None)``."""

    bit = None
    if "PSF_MASK" in hdul:
        bit = _named_bit(hdul["PSF_MASK"].header, PARTIAL_REJECTION_BIT_NAME)
    if bit is None:
        if mask_partial_rejection:
            emit_alert(
                f"SPHEREx cube {filepath} has no PSF_MASK bit named "
                f"{PARTIAL_REJECTION_BIT_NAME}; mask_partial_rejection masks nothing",
                context="SPHEREx import",
                dedupe_key=("spherex-no-partial-rejection", str(filepath)),
            )
        return None, None
    # PSF_MASK is a BZERO-scaled uint16 cube, which cannot be memory-mapped.
    return bit, fits.getdata(filepath, "PSF_MASK", memmap=False)


def _warn_product_versions(filepath, plq_version, proj_version, ncorr_method):
    name = Path(filepath).name
    if plq_version is None or plq_version < MIN_PLANE_QUALITY_VERSION:
        emit_alert(
            f"{name}: PLANE_QUALITY PLQVER="
            f"{'.'.join(map(str, plq_version)) if plq_version else 'missing'} < 6 is not "
            "supported by the SYS error model; SYS_FRAC is used as given but lacks the "
            "plane-to-plane and calibration terms (about 1-1.5 % too small)",
            context="SPHEREx import",
            dedupe_key=("spherex-plqver", str(filepath)),
        )
    if proj_version is None or proj_version < MIN_PROJECTION_VERSION:
        emit_alert(
            f"{name}: PROJVER={proj_version if proj_version is not None else 'missing'} < 7; "
            "saturated-star cores may be biased by partially rejected exposures "
            "and PSF_MASK may lack the PARTIAL_REJECTION bit",
            context="SPHEREx import",
            dedupe_key=("spherex-projver", str(filepath)),
        )
    if ncorr_method != NOISE_CORRELATION_METHOD:
        emit_alert(
            f"{name}: NOISE_CORR NCORRMTH={ncorr_method or 'missing'} is not "
            f"{NOISE_CORRELATION_METHOD}; it under-predicts pixel correlation, so "
            "binned errors are about 2 % low",
            context="SPHEREx import",
            dedupe_key=("spherex-ncorrmth", str(filepath)),
        )


def _warn_noise_corr_ring(noise_corr, filepath):
    """Warn when NOISE_CORR is not negligible at its outermost stored lag."""

    lag = noise_corr.shape[-1] // 2
    ring = np.concatenate([
        noise_corr[:, 0, :], noise_corr[:, -1, :], noise_corr[:, :, 0], noise_corr[:, :, -1],
    ], axis=None)
    ring = np.abs(ring[np.isfinite(ring)])
    peak = float(ring.max()) if ring.size else 0.0
    if peak > NOISE_CORRELATION_RING_TOLERANCE and max(NOISE_CORRELATION_BLOCK_SIZES) > lag + 1:
        emit_alert(
            f"{Path(filepath).name}: NOISE_CORR reaches |rho|={peak:.2g} at its outermost lag "
            f"{lag}; NCORRF<n> for n > {lag + 1} assume zero correlation beyond it and may be low",
            context="SPHEREx import",
            dedupe_key=("spherex-ncorr-ring", str(filepath)),
        )


def _invalid_pixels(science_plane, coverage_plane, flags_plane, coverage_threshold, reject_mask):
    invalid = ~np.isfinite(science_plane)
    coverage = np.asarray(coverage_plane, dtype=float)
    invalid |= ~(coverage >= coverage_threshold)
    if reject_mask is not None:
        flags = np.asarray(flags_plane).astype(np.uint64, copy=False)
        invalid |= (flags & reject_mask) != 0
    return invalid


def _effective_wavelength_summary(hdul, index, valid):
    if "WAVELENGTH_EFF" not in hdul or not np.any(valid):
        return None, None
    values = np.asarray(hdul["WAVELENGTH_EFF"].data[index], dtype=float)[valid]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None, None
    p1, p50, p99 = np.percentile(values, [1.0, 50.0, 99.0])
    return float(p50), float(p99 - p1)


def _homogenized_header(header, primary_header, quality, target_sigma, noise_correlation, wavelength):
    for key in ("PSFMATCH", "PSFMODE"):
        while key in header:
            del header[key]
    header["SPXPSFH"] = (True, "SPHEREx cube is PSF homogenized")
    header["SPXPSFMD"] = (
        str(primary_header.get("PSFMODE", PSF_COMMON_MODE)).strip(),
        "Source SPHEREx PSFMODE",
    )
    _set_header(header, "SPXTSIG", target_sigma, "Target Gaussian sigma [native px]")
    _set_header(header, "SPXPLQ", quality["planeq"], "SPHEREx plane quality PLANEQ")
    _set_header(header, "SPXQFLG", quality["qflags"], "SPHEREx plane QFLAGS")
    _set_header(header, "SPXSYS", quality["sys_frac"], "Fractional systematic error")
    _set_header(header, "SPXERRSC", quality["errscale"], "PLANE_QUALITY ERRSCALE")
    _set_header(header, "SPXPSFQ", quality["psfq"], "SPHEREx plane PSF quality")
    _set_header(header, "SPXR80X", quality["r80_excess"], "Fractional r80 excess over target")
    sampling = sampling_from_header(header)
    noise_correlation.write_header(
        header,
        None if sampling is None else float(sampling.equivalent_scale_arcsec),
        sizes=NOISE_CORRELATION_BLOCK_SIZES,
    )
    median, spread = wavelength
    _set_header(header, "SPXLAMEF", median, "Median effective wavelength [um]")
    _set_header(header, "SPXLAMSP", spread, "P1-P99 effective wavelength spread [um]")
    return header


def _error_metadata_header(header, quality, state, extbias, partial_fraction, plane_state=None):
    """Write the SYS, NOISE_CORR, EXTBIAS/wing, PSF_MASK, ERRSCALE and hole keys."""

    components = quality["sys_components"]
    for component, key in SYS_COMPONENT_KEYS.items():
        _set_header(header, key, components[component], f"SYS_{component} fraction")
    # SYSCORR is long; a comment would be truncated with a VerifyWarning.
    _set_header(header, "SPXSYSCR", state["syscorr"])
    _set_header(
        header, "SPXNCMTH", state["ncorr_method"] or "UNKNOWN", "NOISE_CORR NCORRMTH"
    )
    _set_header(header, "SPXEXTB", extbias, "EXTBIAS fraction; recorded, not applied")
    _set_header(header, "SPXPRJF", partial_fraction, "PARTIAL_REJECTION fraction of valid px")
    if plane_state is None:
        return header
    wing = plane_state["wing"]
    _set_header(header, "SPXWINGR", state["wing"]["radius_px"], "Wing budget radius [px]")
    _set_header(header, "SPXWINGF", wing["fraction"], "Wing light frac <WINGR; not applied")
    _set_header(header, "SPXWINGE", wing["error"], "Wing light frac uncertainty")
    _set_header(header, "SPXWINGX", wing["beyond"], "Max wing frac beyond WINGR")
    header["SPXEXTBA"] = (state["wing"]["extbias_applied"], "Product applied EXTBIAS (EXTBAPP)")
    header["SPXWINGM"] = (
        bool(state.get("psf_wing_model", False)), "PSF model has the WINGF wing (0.18 opt-in)"
    )
    header["SPXERRSA"] = (plane_state["errscale_applied"], "ERRSCALE applied to error")
    _set_header(header, "SPXERRSV", plane_state["errscale"], "Error scale used")
    _set_header(header, "SPXERRSS", plane_state["errscale_source"], "Source of the error scale")
    holes = plane_state["negative_holes"]
    if holes is not None:
        header["SPXHOLEN"] = (holes["cores"], "Negative-hole cores masked (Q9b rule)")
        _set_header(header, "SPXHOLEF", holes["fraction"], "Negative-hole masked frac of valid px")
    return header


class SpherexMosaicImporter:
    """Import an IRSA-style SPHEREx mosaic cube as ordinary 2-D bands."""

    science_extension = "IMAGE_MJYPIX"
    error_extension = "ERROR_MJYPIX"
    channel_extension = "SPECTRAL_CHANNELS"
    required_channel_columns = {
        "DETECTOR",
        "SUBCHAN",
        "WAVELENGTH",
        "WL_MIN",
        "WL_MAX",
        "R",
        "BANDWIDTH",
    }

    def __init__(self, *, response_root=None, strict_version: bool = True):
        self.response_root = response_root
        self.strict_version = bool(strict_version)

    def load(
        self,
        filepath,
        *,
        galaxy_name: str | None = None,
        channels=None,
        drop_flagged_planes: bool = True,
        psf_mismatch_policy: str = "keep",
        mask_partial_rejection: bool = False,
        apply_errscale: bool = True,
        mask_negative_holes: bool = True,
        psf_wing_model: bool = False,
    ):
        """Load a SPHEREx mosaic cube as 2-D bands.

        Native mosaics are imported unchanged.  PSF-homogenized
        (``PSFMODE='CUBE-COMMON'``) cubes are screened and masked:

        * ``drop_flagged_planes`` drops ``PLANEQ='HE1083'`` planes and planes
          without a finite pixel unless ``channels`` selects planes explicitly,
          in which case the selection is kept and a warning is emitted.
        * ``psf_mismatch_policy`` controls ``PSFQ='MISMATCH'`` planes:
          ``'keep'`` (warn), ``'broaden'`` (the PSF provider widens sigma to
          the measured r80 excess), or ``'drop'``.
        * ``mask_partial_rejection`` also masks valid pixels whose ``PSF_MASK``
          bit named ``PARTIAL_REJECTION`` is set.  The flagged fraction is
          always recorded as ``SPXPRJF``.
        * ``apply_errscale`` multiplies each plane's ERROR by its
          ``PLANE_QUALITY`` ``ERRSCALE`` (fallbacks ``ERRSCALE_REF``, then
          ``ERRSCMED``), as the producer recommends; the SYS components were
          measured on top of the rescaled error.
        * ``mask_negative_holes`` masks single-plane negative holes left by
          unflagged negative L2 outliers with the producer's interim rule
          (:func:`negative_hole_mask`).  Only ``PROJVER < 8`` products need it;
          ``PROJVER >= 8`` products are left untouched.
        * ``psf_wing_model`` (0.18, opt-in; default off) gives each plane's PSF
          model the detector's wing: the Gaussian core plus an r^-3 wing between
          the ePSF stamp edge (``EPSFSTMP``, 3.3 px) and ``WINGR`` (12 px) holding
          ``WINGF<d>`` of the core light. The safe PSF matcher then matches every
          band, cube planes included, to the widest model (D6 when present). It
          needs the PLQVER 6.2 ``WINGF1..6`` and ``WINGR`` cards. ``WINGX`` (light
          beyond 12 px) stays recorded only.

        Product versions are checked and warned about (``PLQVER < 6``,
        ``PROJVER < 7`` or missing, ``NCORRMTH != 'OS-COVARIANCE'``).  The
        ``SYS_*`` components, ``SYSCORR``, ``EXTBIAS`` and the PLQVER 6.2 wing
        keys are recorded in band headers and provenance; ``SYS_*`` is used
        by the catalogue error model, EXTBIAS and the wing keys are not applied.

        Dropped planes and reasons are stored on the returned image set as
        ``_spherex_dropped_planes`` (``{galaxy: [{"plane", "band", "reasons"}]}``).
        """

        from .file_handler import GalaxyImageSet, Parsers

        if psf_mismatch_policy not in PSF_MISMATCH_POLICIES:
            raise ValueError(
                f"psf_mismatch_policy must be one of {PSF_MISMATCH_POLICIES}; "
                f"got {psf_mismatch_policy!r}"
            )
        psf_wing_model = bool(psf_wing_model)
        filepath = Path(filepath).expanduser()
        if not filepath.is_file():
            raise FileNotFoundError(f"SPHEREx mosaic not found: {filepath}")

        with fits.open(filepath, memmap=True) as hdul:
            self._validate_extensions(hdul, filepath)
            science_hdu = hdul[self.science_extension]
            error_hdu = hdul[self.error_extension]
            channel_hdu = hdul[self.channel_extension]
            self._validate_version(hdul[0].header, channel_hdu.header, filepath)
            self._validate_units(science_hdu.header, error_hdu.header, filepath)
            homogenized = psf_homogenization_mode(hdul[0].header) == PSF_COMMON_MODE

            science = science_hdu.data
            error = error_hdu.data
            channel_table = channel_hdu.data
            if science is None or error is None or channel_table is None:
                raise ValueError(f"SPHEREx mosaic contains an empty required HDU: {filepath}")
            if science.ndim != 3 or error.ndim != 3:
                raise ValueError(
                    "SPHEREx IMAGE_MJYPIX and ERROR_MJYPIX must both be 3-D; "
                    f"got {science.shape} and {error.shape}"
                )
            if science.shape != error.shape:
                raise ValueError(
                    f"SPHEREx science/error cube shape mismatch: {science.shape} != {error.shape}"
                )
            if len(channel_table) != science.shape[0]:
                raise ValueError(
                    "SPHEREx SPECTRAL_CHANNELS row count does not match cube planes: "
                    f"{len(channel_table)} != {science.shape[0]}"
                )

            homogenized_state = None
            dropped = []
            if psf_wing_model and not homogenized:
                emit_alert(
                    f"psf_wing_model=True applies only to PSF-homogenized (CUBE-COMMON) cubes; "
                    f"{filepath.name} is imported without a wing model",
                    context=f"SPHEREx import {filepath.name}",
                    dedupe_key=("spherex-wing-native", str(filepath)),
                )
            if homogenized:
                homogenized_state = self._homogenized_state(
                    hdul,
                    filepath,
                    science.shape,
                    mask_partial_rejection=bool(mask_partial_rejection),
                    apply_errscale=bool(apply_errscale),
                    mask_negative_holes=bool(mask_negative_holes),
                )
                homogenized_state["psf_wing_model"] = psf_wing_model
                if psf_wing_model:
                    _check_wing_model_cards(homogenized_state["wing"], filepath)
                selected, dropped = self._screen_planes(
                    channels,
                    science,
                    homogenized_state["quality"],
                    drop_flagged_planes=drop_flagged_planes,
                    psf_mismatch_policy=psf_mismatch_policy,
                    filepath=filepath,
                )
            else:
                selected = _selected_indices(channels, science.shape[0])
            channel_specs = self._channel_specs(channel_table, selected)
            resolved_galaxy = galaxy_name or Parsers._galaxy_name_parser(filepath.stem)
            if not resolved_galaxy:
                raise ValueError(
                    "Could not infer a galaxy name from the cube filename; "
                    "provide galaxy_name explicitly."
                )
            if dropped:
                dropped_specs = self._channel_specs(
                    channel_table, [item["plane"] for item in dropped]
                )
                for item, spec in zip(dropped, dropped_specs):
                    item["band"] = spec["band"]

            # Resolve all calibration inputs before allocating and mutating the
            # returned image set, so malformed cubes fail atomically.
            replaced_filters = {}
            for channel in channel_specs:
                register_spherex_filter(
                    Filters,
                    detector=channel["detector"],
                    subchannel=channel["subchannel"],
                    band_name=channel["band"],
                    response_root=self.response_root,
                    replaced=replaced_filters,
                )

            image_set = GalaxyImageSet(auto_ensure_filters=False)
            product_group_id = make_product_id(
                filepath,
                self.science_extension,
                None,
                "spherex-mosaic",
            )
            for channel in channel_specs:
                index = channel["index"]
                image = np.array(science[index], dtype=np.float32, copy=True)
                uncertainty = np.array(error[index], dtype=np.float32, copy=True)
                header = _slice_header(
                    hdul[0].header,
                    science_hdu.header,
                    hdul,
                    image.shape,
                    channel,
                )
                provenance = {
                    "adapter": "spherex-mosaic-cube",
                    "spectral_channel_hdu": self.channel_extension,
                    "subchannel": channel["subchannel"],
                    "source_plane": int(index),
                    "nhits_hdu": "NHITS" if "NHITS" in hdul else None,
                    "inputs_hdu": "INPUTS" if "INPUTS" in hdul else None,
                    "wl_min_um": channel["wl_min"],
                    "wl_max_um": channel["wl_max"],
                }
                # Per-pixel WAVELENGTH_EFF/BANDWIDTH_EFF/WAVELENGTH_STD of a
                # PSF-homogenized cube, read again at the binning step for the
                # effective wavelength of each bin (0.18, 14a). Native mosaics
                # are imported unchanged.
                wavelength_maps = (
                    map_record(hdul, filepath, index, self.science_extension)
                    if homogenized else None
                )
                if wavelength_maps is not None:
                    provenance[WAVELENGTH_MAPS_KEY] = wavelength_maps
                if homogenized:
                    image, uncertainty, header, plane_state = self._apply_homogenized_plane(
                        hdul[self.science_extension].data,
                        hdul,
                        index,
                        image,
                        uncertainty,
                        header,
                        homogenized_state,
                    )
                    quality = homogenized_state["quality"][index]
                    provenance.update({
                        "psf_homogenized": True,
                        "target_sigma_pixel": homogenized_state["target_sigma"],
                        "psf_grid_hdu": "PSF_GRID" if "PSF_GRID" in hdul else None,
                        "psf_tiles_hdu": "PSF_TILES" if "PSF_TILES" in hdul else None,
                        "psf_quality": {
                            "psfq": quality["psfq"],
                            "r80_excess": quality["r80_excess"],
                        },
                        "psf_mismatch_policy": psf_mismatch_policy,
                        "registration_check": "unresampled",
                        "plane_quality_version": homogenized_state["plq_version"],
                        "projection_version": homogenized_state["proj_version"],
                        "sys_components": dict(quality["sys_components"]),
                        "sys_correlation": dict(homogenized_state["sys_correlation"]),
                        "noise_corr_method": homogenized_state["ncorr_method"],
                        "noise_corr_version": homogenized_state["ncorr_version"],
                        "sys_correlation_problems": list(homogenized_state["syscorr_problems"]),
                        "extbias_fraction": plane_state["extbias_fraction"],
                        "extbias_applied": homogenized_state["wing"]["extbias_applied"],
                        "wing": {
                            "radius_px": homogenized_state["wing"]["radius_px"],
                            **plane_state["wing"],
                        },
                        "partial_rejection_fraction": plane_state["partial_rejection_fraction"],
                        "mask_partial_rejection": homogenized_state["mask_partial_rejection"],
                        "errscale": plane_state["errscale"],
                        "errscale_source": plane_state["errscale_source"],
                        "errscale_applied": plane_state["errscale_applied"],
                        "negative_holes": plane_state["negative_holes"],
                        "epsf_stamp": homogenized_state["epsf_stamp"],
                        "psf_wing_model": homogenized_state["psf_wing_model"],
                        # Origin of a same-name curve replaced by the IRSA response (0.18.1).
                        "filter_curve_replaced": replaced_filters.get(f"SPHEREx.{channel['band']}"),
                    })
                image_set.add_array(
                    image,
                    header,
                    galaxy_name=resolved_galaxy,
                    observatory="SPHEREx",
                    band=channel["band"],
                    error=uncertainty,
                    source_path=filepath,
                    error_source="file",
                    ensure_filter=False,
                    product_metadata=ImageProductMetadata(
                        product_kind="coadd",
                        facility="SPHEREx",
                        instrument="SPHEREx mosaic",
                        release=str(hdul[0].header.get("SPCVER", "")) or None,
                        version=str(hdul[0].header.get("SPCVER", "")) or None,
                        detector=channel["detector"],
                        channel=channel["band"],
                        source_path=str(filepath),
                        hdu=self.science_extension,
                        plane=int(index),
                        product_group_id=product_group_id,
                        sampling=sampling_from_header(header),
                        output_wcs=wcs_metadata_from_header(header),
                        requires_output_effective_psf=True,
                        provenance=provenance,
                    ),
                )
                if homogenized:
                    plane_correlation = plane_state["noise_correlation"]
                    image_set.set_noise_correlation(
                        resolved_galaxy,
                        "SPHEREx",
                        channel["band"],
                        plane_correlation,
                    )
                    from ..noise.provenance import record_rho_source

                    plane_header = image_set.header[resolved_galaxy]["SPHEREx"][channel["band"]]
                    if plane_correlation.source == "white":
                        # _plane_noise_correlation fell back after an alert.
                        record_rho_source(plane_header, "WHITE", reason="unusable-plane")
                    else:
                        record_rho_source(
                            plane_header, "SPHEREX-CUBE", provenance=plane_correlation.source
                        )
        if homogenized:
            image_set._spherex_dropped_planes = {resolved_galaxy: dropped}
            if dropped:
                summary = ", ".join(
                    f"{item['plane']}({item['band']}: {'+'.join(item['reasons'])})"
                    for item in dropped
                )
                emit_alert(
                    f"Dropped {len(dropped)} SPHEREx planes from {filepath.name}: {summary}",
                    level="info",
                    context=f"{resolved_galaxy}/SPHEREx",
                    dedupe_key=("spherex-dropped-planes", str(filepath)),
                )
            emit_detail(
                f"SPHEREx PSF-homogenized cube {filepath.name}: imported "
                f"{len(channel_specs)} planes, dropped {len(dropped)}, "
                f"target sigma={homogenized_state['target_sigma']:.6g} px"
            )
        return image_set

    @classmethod
    def _homogenized_state(
        cls,
        hdul,
        filepath,
        cube_shape,
        *,
        mask_partial_rejection=False,
        apply_errscale=True,
        mask_negative_holes=True,
    ):
        missing = [name for name in _HOMOGENIZED_REQUIRED_HDUS if name not in hdul]
        if missing:
            raise ValueError(
                f"PSF-homogenized SPHEREx cube {filepath} is missing HDUs: {', '.join(missing)}"
            )
        for name in ("PSF_COVERAGE", "FLAGS"):
            shape = tuple(hdul[name].shape)
            if shape != tuple(cube_shape):
                raise ValueError(
                    f"SPHEREx {name} shape {shape} does not match the science cube {tuple(cube_shape)}"
                )
        noise_shape = tuple(hdul["NOISE_CORR"].shape)
        if len(noise_shape) != 3 or noise_shape[0] != cube_shape[0]:
            raise ValueError(f"SPHEREx NOISE_CORR shape {noise_shape} does not match the cube")
        threshold = _finite_or_none(hdul[0].header.get("PSFCOVTH", 0.999))
        if threshold is None:
            threshold = 0.999
        primary = hdul[0].header
        quality_header = hdul["PLANE_QUALITY"].header
        plq_version = parse_version_tuple(quality_header.get("PLQVER", primary.get("PLQVER")))
        proj_version = parse_version_int(primary.get("PROJVER"))
        ncorr_method = _header_text(hdul["NOISE_CORR"].header.get("NCORRMTH"))
        if ncorr_method is not None:
            ncorr_method = ncorr_method.upper()
        syscorr = _header_text(quality_header.get("SYSCORR"))
        quality = _plane_quality_records(hdul, int(cube_shape[0]))
        target_sigma = _target_sigma_pixel(hdul)
        # Warn only about cubes that passed the structural checks above.
        _warn_product_versions(filepath, plq_version, proj_version, ncorr_method)
        _warn_noise_corr_ring(np.asarray(hdul["NOISE_CORR"].data, dtype=float), filepath)
        partial_bit, psf_mask = _partial_rejection_state(hdul, filepath, mask_partial_rejection)
        problems = syscorr_problems(syscorr)
        if problems:
            emit_alert(
                f"{Path(filepath).name}: SYSCORR has entries outside the PLQVER 6.x grammar "
                f"({', '.join(problems)}); the catalogue error model falls back to a "
                "plane-diagonal SYS_FRAC",
                context="SPHEREx import",
                dedupe_key=("spherex-syscorr", str(filepath)),
            )
        hole_fixed = proj_version is not None and proj_version >= NEGATIVE_HOLE_FIXED_PROJECTION_VERSION
        if mask_negative_holes and hole_fixed:
            emit_detail(
                f"{Path(filepath).name}: PROJVER={proj_version} already rejects negative L2 "
                "outliers; the interim negative-hole mask is not applied"
            )
        errscale_median = _finite_or_none(primary.get("ERRSCMED"))
        return {
            "quality": quality,
            "target_sigma": target_sigma,
            "coverage_threshold": float(threshold),
            "reject_mask": _reject_mask(hdul, filepath),
            # FLAGS is a BZERO-scaled uint32 cube, which cannot be memory-mapped.
            "flags": fits.getdata(filepath, "FLAGS", memmap=False),
            "plq_version": plq_version,
            "proj_version": proj_version,
            "ncorr_method": ncorr_method,
            "ncorr_version": parse_version_int(primary.get("NCORRVER")),
            "syscorr": syscorr,
            "sys_correlation": parse_syscorr(syscorr),
            "extbias": parse_extbias(primary.get("EXTBIAS", quality_header.get("EXTBIAS"))),
            "epsf_stamp": _header_text(primary.get("EPSFSTMP")),
            "partial_rejection_bit": partial_bit,
            "psf_mask": psf_mask,
            "mask_partial_rejection": bool(mask_partial_rejection),
            "syscorr_problems": tuple(problems),
            "wing": _wing_state(primary),
            "apply_errscale": bool(apply_errscale),
            "errscale_median": errscale_median,
            "mask_negative_holes": bool(mask_negative_holes) and not hole_fixed,
        }

    @staticmethod
    def _screen_planes(
        channels,
        science,
        quality,
        *,
        drop_flagged_planes,
        psf_mismatch_policy,
        filepath,
    ):
        plane_count = int(science.shape[0])
        reasons = {}
        for plane in range(plane_count):
            plane_reasons = []
            if drop_flagged_planes:
                if quality[plane]["planeq"] == "HE1083":
                    plane_reasons.append("HE1083")
                if not np.isfinite(science[plane]).any():
                    plane_reasons.append("empty")
            if psf_mismatch_policy == "drop" and quality[plane]["psfq"] == "MISMATCH":
                plane_reasons.append("PSF_MISMATCH")
            if plane_reasons:
                reasons[plane] = plane_reasons

        if channels is not None:
            selected = _selected_indices(channels, plane_count)
            for plane in selected:
                if plane in reasons:
                    emit_alert(
                        f"explicitly selected SPHEREx plane {plane} would have been dropped "
                        f"({'+'.join(reasons[plane])}); it is kept",
                        context=f"SPHEREx import {Path(filepath).name}",
                        dedupe_key=("spherex-selected-flagged", str(filepath), plane),
                    )
            dropped = []
        else:
            selected = [plane for plane in range(plane_count) if plane not in reasons]
            dropped = [
                {"plane": plane, "reasons": list(reasons[plane])}
                for plane in sorted(reasons)
            ]
        if not selected:
            raise ValueError(f"No usable SPHEREx planes remain in {filepath}")

        if psf_mismatch_policy == "keep":
            mismatched = [plane for plane in selected if quality[plane]["psfq"] == "MISMATCH"]
            if mismatched:
                emit_alert(
                    f"{len(mismatched)} SPHEREx planes have PSFQ='MISMATCH' (planes "
                    f"{mismatched[0]}-{mismatched[-1]}); they keep the target PSF "
                    "(psf_mismatch_policy='keep')",
                    context=f"SPHEREx import {Path(filepath).name}",
                    dedupe_key=("spherex-psf-mismatch", str(filepath)),
                )
        return selected, dropped

    @staticmethod
    def _apply_homogenized_plane(science, hdul, index, image, uncertainty, header, state):
        invalid = _invalid_pixels(
            image,
            hdul["PSF_COVERAGE"].data[index],
            state["flags"][index],
            state["coverage_threshold"],
            state["reject_mask"],
        )
        negative_holes = None
        if state["mask_negative_holes"]:
            # Adjacent planes of the full cube, including planes dropped later.
            previous = science[index - 1] if index > 0 else None
            following = science[index + 1] if index + 1 < science.shape[0] else None
            valid = ~invalid
            holes, cores = negative_hole_mask(image, previous, following, uncertainty, valid)
            valid_count = int(np.count_nonzero(valid))
            negative_holes = {
                "cores": cores,
                "fraction": (int(np.count_nonzero(holes)) / valid_count) if valid_count else None,
            }
            invalid |= holes
        partial_fraction = None
        if state["psf_mask"] is not None:
            bit = np.uint64(1) << np.uint64(state["partial_rejection_bit"])
            partial = (state["psf_mask"][index].astype(np.uint64, copy=False) & bit) != 0
            valid_count = int(np.count_nonzero(~invalid))
            if valid_count:
                partial_fraction = int(np.count_nonzero(partial & ~invalid)) / valid_count
            if state["mask_partial_rejection"]:
                invalid |= partial
        detector = int(header["DETECTOR"])
        extbias_fraction = _detector_value(state["extbias"], detector)
        image[invalid] = np.nan
        uncertainty[invalid] = np.nan
        quality = state["quality"][index]
        errscale, errscale_source = resolve_error_scale(quality, state["errscale_median"])
        errscale_applied = bool(state["apply_errscale"] and errscale is not None)
        if state["apply_errscale"] and errscale is None:
            emit_alert(
                f"SPHEREx plane {int(index)} has no finite ERRSCALE, ERRSCALE_REF or ERRSCMED; "
                "its error is not rescaled and is about 15 % low",
                context="SPHEREx import",
                dedupe_key=("spherex-no-errscale", int(index), id(state)),
            )
        if errscale_applied:
            uncertainty *= np.float32(errscale)
        noise_correlation = plane_noise_correlation(
            hdul["NOISE_CORR"].data[index], f"SPHEREx NOISE_CORR plane {int(index)}"
        )
        header = _homogenized_header(
            header,
            hdul[0].header,
            state["quality"][index],
            state["target_sigma"],
            noise_correlation,
            _effective_wavelength_summary(hdul, index, ~invalid),
        )
        plane_state = {
            "extbias_fraction": extbias_fraction,
            "partial_rejection_fraction": partial_fraction,
            "noise_correlation": noise_correlation,
            "errscale": errscale,
            "errscale_source": errscale_source,
            "errscale_applied": errscale_applied,
            "negative_holes": negative_holes,
            "wing": {
                "fraction": _detector_value(state["wing"]["fraction"], detector),
                "error": _detector_value(state["wing"]["error"], detector),
                "beyond": _detector_value(state["wing"]["beyond"], detector),
            },
        }
        header = _error_metadata_header(
            header,
            quality,
            state,
            extbias_fraction,
            partial_fraction,
            plane_state,
        )
        return image, uncertainty, header, plane_state

    @classmethod
    def _validate_extensions(cls, hdul, filepath):
        missing = [
            name
            for name in (
                cls.science_extension,
                cls.error_extension,
                cls.channel_extension,
            )
            if name not in hdul
        ]
        if missing:
            raise ValueError(
                f"SPHEREx mosaic {filepath} is missing required HDUs: {', '.join(missing)}"
            )
        columns = set(hdul[cls.channel_extension].columns.names or ())
        missing_columns = sorted(cls.required_channel_columns - columns)
        if missing_columns:
            raise ValueError(
                "SPHEREx SPECTRAL_CHANNELS is missing columns: "
                + ", ".join(missing_columns)
            )

    def _validate_version(self, primary_header, channel_header, filepath):
        version = primary_header.get("SPCVER") or channel_header.get("SPCVER")
        if version is None:
            if self.strict_version:
                raise ValueError(f"SPHEREx mosaic {filepath} has no SPCVER calibration version")
            return
        if self.strict_version and SPHEREX_CALIBRATION_VERSION not in str(version):
            raise ValueError(
                f"SPHEREx mosaic calibration {version!r} is incompatible with packaged "
                f"responses {SPHEREX_CALIBRATION_VERSION}"
            )

    @staticmethod
    def _validate_units(science_header, error_header, filepath):
        for extension, header in (
            ("IMAGE_MJYPIX", science_header),
            ("ERROR_MJYPIX", error_header),
        ):
            if not _is_mjy_per_pixel(header.get("BUNIT")):
                raise ValueError(
                    f"SPHEREx {extension} in {filepath} must use mJy/pixel; "
                    f"got {header.get('BUNIT')!r}"
                )

    @staticmethod
    def _channel_specs(channel_table, indices):
        specs = []
        channel_keys = set()
        band_names = set()
        for index in indices:
            row = channel_table[index]
            detector = int(row["DETECTOR"])
            subchannel = int(row["SUBCHAN"])
            band = _band_from_wavelength(float(row["WAVELENGTH"]))
            expected = band_name_for_channel(detector, subchannel)
            if band.lower() != expected.lower():
                raise ValueError(
                    "SPHEREx SPECTRAL_CHANNELS does not match the 202607 response index: "
                    f"plane={index + 1}, detector={detector}, subchannel={subchannel}, "
                    f"cube={band}, expected={expected}"
                )
            key = (detector, subchannel)
            if key in channel_keys:
                raise ValueError(f"Duplicate SPHEREx detector/subchannel in cube: {key}")
            if band.lower() in band_names:
                raise ValueError(f"Duplicate SPHEREx band label in cube: {band}")
            channel_keys.add(key)
            band_names.add(band.lower())
            specs.append({
                "index": int(index),
                "detector": detector,
                "subchannel": subchannel,
                "band": band,
                "wavelength": float(row["WAVELENGTH"]),
                "wl_min": float(row["WL_MIN"]),
                "wl_max": float(row["WL_MAX"]),
                "resolution": float(row["R"]),
                "bandwidth": float(row["BANDWIDTH"]),
            })
        return specs


__all__ = [
    "SpherexMosaicImporter",
    "negative_hole_mask",
    "parse_extbias",
    "parse_syscorr",
    "parse_version_int",
    "parse_version_tuple",
    "resolve_error_scale",
    "syscorr_problems",
]
