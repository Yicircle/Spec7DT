"""Default fractional calibration floors for non-SPHEREx bands (Spec7DT 0.17, design section 4)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

from ..utils.reporting import emit_alert

# 7DT: max(1 - 10**(-0.4 EZP), 1%), >= 1.5% at m400 and bluer (Kim+2024; Paek+2026; J-PLUS DR3).
# EZP is the error card of the zero point used for ADU->mJy (header EZPKEY, e.g. EZP_TOT;
# EZP_AUTO when EZPKEY is absent).
SEVEN_DT_MIN_FLOOR = 0.01
SEVEN_DT_BLUE_FLOOR = 0.015
SEVEN_DT_BLUE_LIMIT_NM = 400

# DustPedia (Clark+2018) calibration uncertainties.
DEFAULT_CALIBRATION_FLOOR = {
    "GALEX": {"FUV": 0.045, "NUV": 0.027},
    "SDSS": {"u": 0.013, "g": 0.008, "r": 0.008, "i": 0.007, "z": 0.008},
    "2MASS": {"J": 0.017, "H": 0.019, "Ks": 0.019},
    "WISE": {"w1": 0.029, "w2": 0.034, "w3": 0.046, "w4": 0.056},
    "Spitzer": {
        "ch1": 0.03, "ch2": 0.03, "ch3": 0.03, "ch4": 0.03,
        "24mu": 0.05, "70mu": 0.10, "160mu": 0.12,
    },
}

_OBSERVATORY_ALIASES = {
    "7dt": "7DT",
    "galex": "GALEX",
    "sdss": "SDSS",
    "sloan": "SDSS",
    "2mass": "2MASS",
    "twomass": "2MASS",
    "wise": "WISE",
    "allwise": "WISE",
    "unwise": "WISE",
    "spitzer": "Spitzer",
    "irac": "Spitzer",
    "mips": "Spitzer",
}

_BAND_ALIASES = {
    "2MASS": {"k": "Ks", "kshort": "Ks"},
    "WISE": {"1": "w1", "2": "w2", "3": "w3", "4": "w4"},
    "Spitzer": {
        "irac1": "ch1", "irac2": "ch2", "irac3": "ch3", "irac4": "ch4",
        "i1": "ch1", "i2": "ch2", "i3": "ch3", "i4": "ch4",
        "3.6": "ch1", "4.5": "ch2", "5.8": "ch3", "8.0": "ch4", "8": "ch4",
        "24": "24mu", "mips24": "24mu", "m24": "24mu",
        "70": "70mu", "mips70": "70mu", "m70": "70mu",
        "160": "160mu", "mips160": "160mu", "m160": "160mu",
    },
}

_BAND_SUFFIX = re.compile(r"(?:mu|um|micron|microns)$")
# 7DT band names with the centre in nm: medium bands (m650) and wide bands (m375w).
SEVEN_DT_BAND_NAME = re.compile(r"^m(\d{3,4})w?$", re.IGNORECASE)
_WARNED = set()


def normalize_observatory(observatory):
    """Canonical observatory name used by the floor table (case-insensitive)."""
    name = str(observatory).strip()
    return _OBSERVATORY_ALIASES.get(name.casefold(), name)


def normalize_band(observatory, band):
    """Canonical band name of the floor table for ``observatory``, or the input band."""
    observatory = normalize_observatory(observatory)
    raw = str(band).strip()
    key = raw.casefold()
    known = DEFAULT_CALIBRATION_FLOOR.get(observatory, {})
    for name in known:
        if key == name.casefold():
            return name
    aliases = _BAND_ALIASES.get(observatory, {})
    stripped = _BAND_SUFFIX.sub("", key)
    return aliases.get(key, aliases.get(stripped, raw))


def calibration_floor(observatory, band, header=None, overrides=None, use_defaults=True):
    """Fractional calibration floor of one band and the label of its source.

    ``overrides`` follows ``ErrorModelConfig.calibration_floor``:
    ``{observatory: fraction}`` or ``{observatory: {band: fraction}}``; a band entry
    wins over an observatory-wide one, both win over the defaults. An
    ``ErrorModelConfig`` is also accepted. Unknown observatory/band: ``(0.0,
    "unknown")`` with one warning.
    """
    if hasattr(overrides, "calibration_floor"):
        if use_defaults is True:
            use_defaults = bool(getattr(overrides, "use_default_calibration_floor", True))
        overrides = overrides.calibration_floor
    canonical_obs = normalize_observatory(observatory)
    canonical_band = normalize_band(canonical_obs, band)

    override = _find_override(overrides, canonical_obs, canonical_band)
    if override is not None:
        return override, "override"
    if not use_defaults:
        return 0.0, "disabled"
    if canonical_obs == "7DT":
        return _seven_dt_floor(canonical_band, header)
    fraction = DEFAULT_CALIBRATION_FLOOR.get(canonical_obs, {}).get(canonical_band)
    if fraction is not None:
        return fraction, "default:DustPedia"
    _warn_once(
        ("calibration-floor-unknown", canonical_obs.casefold(), canonical_band.casefold()),
        f"no default calibration floor for {observatory}/{band}; using 0 "
        "(set ErrorModelConfig.calibration_floor to override)",
    )
    return 0.0, "unknown"


def _find_override(overrides, observatory, band):
    if not overrides:
        return None
    if not isinstance(overrides, Mapping):
        raise TypeError("calibration floor overrides must be a mapping")
    for obs_key, value in overrides.items():
        if normalize_observatory(obs_key).casefold() != observatory.casefold():
            continue
        if isinstance(value, Mapping):
            for band_key, fraction in value.items():
                if normalize_band(observatory, band_key).casefold() == band.casefold():
                    return _check_fraction(fraction, f"{obs_key}/{band_key}")
        else:
            return _check_fraction(value, obs_key)
    return None


def _check_fraction(value, label):
    fraction = float(value)
    if not (math.isfinite(fraction) and 0.0 <= fraction < 1.0):
        raise ValueError(f"calibration floor for {label!r} must be in [0, 1), got {value!r}")
    return fraction


def _seven_dt_ezp_key(header):
    """Error card of the zero point the unit conversion used (``EZPKEY``), else ``EZP_AUTO``."""
    key = None
    if header is not None:
        try:
            key = header.get("EZPKEY")
        except AttributeError:
            key = None
    key = str(key).strip().upper() if key else ""
    return key or "EZP_AUTO"


def _seven_dt_floor(band, header):
    minimum = SEVEN_DT_BLUE_FLOOR if _is_blue_7dt_band(band) else SEVEN_DT_MIN_FLOOR
    ezp_key = _seven_dt_ezp_key(header)
    ezp = None
    if header is not None:
        try:
            ezp = float(header.get(ezp_key))
        except (TypeError, ValueError):
            ezp = None
    if ezp is None or not math.isfinite(ezp) or ezp < 0:
        _warn_once(
            ("calibration-floor-ezp", band.casefold()),
            f"7DT {band}: {ezp_key} missing or invalid; calibration floor set to {minimum:.3g}",
        )
        return minimum, "7DT:minimum"
    fraction = 1.0 - 10.0 ** (-0.4 * ezp)
    if fraction >= minimum:
        return fraction, f"7DT:{ezp_key}"
    return minimum, "7DT:minimum"


def _is_blue_7dt_band(band):
    match = SEVEN_DT_BAND_NAME.match(band)
    if match:
        return int(match.group(1)) <= SEVEN_DT_BLUE_LIMIT_NM
    return band.casefold() == "u"


def _warn_once(key, message):
    if key in _WARNED:
        return
    _WARNED.add(key)
    emit_alert(message, context="calibration floor", dedupe_key=key)
