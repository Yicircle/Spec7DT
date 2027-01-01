from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .calibration import normalize_band, normalize_observatory

# Catalogue S/N cut of 0.18 and earlier: entries with F < 2 sigma_stat become NaN.
DEFAULT_MIN_SNR: float = 2.0
_MIN_SNR_DEFAULT_KEYS = ("default", "*")


def _normalize_min_snr_leaf(value, label) -> float | None:
    """One S/N threshold: a positive float, or ``None`` when the cut is off."""
    if isinstance(value, (bool, np.bool_)):
        if value:
            raise TypeError(
                f"min_snr for {label!r} cannot be True; use a float threshold, None, False, "
                "or a mapping"
            )
        return None
    if value is None:
        return None
    threshold = float(value)
    if not math.isfinite(threshold):
        raise ValueError(f"min_snr for {label!r} must be finite, got {value!r}")
    return threshold if threshold > 0.0 else None


def _is_min_snr_default(key) -> bool:
    return str(key).strip().casefold() in _MIN_SNR_DEFAULT_KEYS


def _normalize_min_snr_mapping(mapping, label=None) -> dict:
    """Validated plain copy of a ``min_snr`` mapping (one nested level at most)."""
    if sum(_is_min_snr_default(key) for key in mapping) > 1:
        raise ValueError("min_snr mapping cannot specify both 'default' and '*'")
    result = {}
    for key, value in mapping.items():
        name = str(key) if label is None else f"{label}/{key}"
        _check_min_snr_key(key, label)
        if isinstance(value, Mapping):
            if label is not None or _is_min_snr_default(key) or _split_band_key(key) is not None:
                raise TypeError(f"min_snr for {name!r} must be a number, None or False")
            result[str(key)] = _normalize_min_snr_mapping(value, label=name)
        else:
            result[str(key)] = _normalize_min_snr_leaf(value, name)
    return result


def _check_min_snr_key(key, label=None):
    """Keys need a name on both sides of a separator (not ``""``, ``"GALEX/"``, ``".FUV"``)."""
    text = str(key).strip()
    parts = [text]
    if label is None:
        separator = next((item for item in ("/", ".") if item in text), None)
        if separator is not None:
            parts = list(text.partition(separator)[::2])
    if not all(part.strip(" /.") for part in parts):
        raise ValueError(
            f"min_snr has an invalid key {key!r}; use 'OBS', 'OBS/BAND' or 'default'"
        )


def _split_band_key(key):
    """``(observatory, band)`` of a flat ``OBS/BAND`` or ``OBS.BAND`` key, else ``None``."""
    text = str(key).strip()
    for separator in ("/", "."):
        observatory, found, band = text.partition(separator)
        if found:
            return observatory.strip(), band.strip()
    return None


def _band_matcher(observatory, band):
    """Tests whether a key names this observatory, and this band (any case, with aliases)."""
    canonical = normalize_observatory(observatory)
    names = {normalize_band(canonical, band).casefold(), str(band).strip().casefold()}

    def same_observatory(key):
        return normalize_observatory(key).casefold() == canonical.casefold()

    def same_band(key):
        return bool(names & {
            normalize_band(canonical, key).casefold(), str(key).strip().casefold()
        })

    return same_observatory, same_band


@dataclass(frozen=True)
class ErrorModelConfig:
    """Settings for statistical/systematic error modelling (Spec7DT 0.17).

    poisson: observatories whose *estimated* error maps get a source Poisson
        term (``True`` for every observatory with a known gain, ``False`` for none).
    frame_exptime / effective_gain: overrides used by the Poisson term, keyed by
        observatory (``"7DT"``) or by band (``"7DT/m650"``, which wins).
    calibration_floor: overrides of the default fractional calibration floor,
        ``{observatory: fraction}`` or ``{observatory: {band: fraction}}``. Not
        applied to SPHEREx, whose fractions come from the product (a SPHEREx
        entry is ignored with a warning).
    use_default_calibration_floor: apply the built-in floor table for bands not overridden.
    measure_correlation: observatories whose native pixel correlation (rho) is
        measured from source-free sky in the background/error step, for images
        that carry no correlation of their own (``True`` for all, ``False`` for none).
        Resampled coadds such as 7DT (SWarp LANCZOS3) are correlated; assuming
        white noise under-estimates aperture and binned errors by about 25%.
    correlation_max_lag: largest lag (pixels) measured; larger lags are taken as zero.
        Default 20 since 0.18, like the PHANGS-7DT NOISECOR (3 in 0.17, which
        under-estimated 16x16 block factors by 34-63 %).
    correlated_totals: use the propagated pixel correlation for integrated (total) errors.
    background_term: observatories whose catalogue errors get the additive sky
        background term (0.18, opt-in; ``True`` for all). Bin rows get
        ``err^2 = max(ERR_CHI, 1)^2 err_stat^2 + sigma_b^2`` and Total rows the
        zero-level term ``(N delta0)^2``; sigma_b and delta0 are measured in the
        "sky around the galaxy" (:mod:`Spec7DT.reduction.sky_region`), so it needs
        ``BackgroundConfig(residual_region='r25')``. Voronoi bins of N pixels get
        ``c1 N + c2 N^2`` instead of ``sigma_b^2`` (independent and coherent sky error).
    systematic_errors: add systematic/calibration terms to catalogue ``_err`` columns.
    min_snr: catalogue S/N cut on the statistical error; entries with
        ``F < min_snr * err_stat`` become NaN (default 2, as before 0.19). ``None``,
        ``False`` or a value <= 0 turns it off, which keeps low-S/N and negative
        linear fluxes. A mapping sets it per observatory or band:
        ``{"GALEX": None}``, ``{"GALEX/FUV": None, "default": 3}`` or
        ``{"GALEX": {"FUV": None, "default": 1}}``; bands it does not cover keep the
        default 2. Invalid pixels are NaN whatever the cut (:meth:`min_snr_for`).
    """

    poisson: tuple[str, ...] | bool = ("7DT",)
    frame_exptime: Mapping[str, float] = field(default_factory=dict)
    effective_gain: Mapping[str, float] = field(default_factory=dict)
    calibration_floor: Mapping[str, Any] = field(default_factory=dict)
    use_default_calibration_floor: bool = True
    correlated_totals: bool = True
    systematic_errors: bool = True
    measure_correlation: tuple[str, ...] | bool = ("7DT",)
    correlation_max_lag: int = 20
    background_term: tuple[str, ...] | bool = False
    min_snr: float | None | bool | Mapping[str, Any] = DEFAULT_MIN_SNR

    def __post_init__(self):
        for name in ("poisson", "measure_correlation", "background_term"):
            value = getattr(self, name)
            if isinstance(value, str):
                value = (value,)
            if not isinstance(value, bool):
                value = tuple(str(item) for item in value)
            object.__setattr__(self, name, value)
        max_lag = int(self.correlation_max_lag)
        if max_lag < 1:
            raise ValueError("correlation_max_lag must be >= 1")
        object.__setattr__(self, "correlation_max_lag", max_lag)
        for name in ("frame_exptime", "effective_gain", "calibration_floor"):
            value = getattr(self, name)
            if value is None:
                value = {}
            if not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping")
            object.__setattr__(self, name, dict(value))
        for name, value in list(self.frame_exptime.items()) + list(self.effective_gain.items()):
            if not float(value) > 0:
                raise ValueError(f"frame_exptime/effective_gain for {name!r} must be positive")
        object.__setattr__(
            self,
            "min_snr",
            _normalize_min_snr_mapping(self.min_snr)
            if isinstance(self.min_snr, Mapping)
            else _normalize_min_snr_leaf(self.min_snr, "all bands"),
        )

    @classmethod
    def from_value(cls, value=None):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(**dict(value))
        raise TypeError("error_model_config must be an ErrorModelConfig, a mapping, or None")

    @staticmethod
    def _enabled(setting, observatory) -> bool:
        if isinstance(setting, bool):
            return setting
        key = str(observatory).strip().casefold()
        return any(key == item.strip().casefold() for item in setting)

    def poisson_enabled(self, observatory) -> bool:
        return self._enabled(self.poisson, observatory)

    def measure_correlation_enabled(self, observatory) -> bool:
        return self._enabled(self.measure_correlation, observatory)

    def background_term_enabled(self, observatory) -> bool:
        return self._enabled(self.background_term, observatory)

    def min_snr_for(self, observatory, band) -> float | None:
        """S/N cut of one band, or ``None`` when it has none.

        Most specific entry first: ``OBS/BAND`` key, nested band, nested default,
        observatory, mapping default, :data:`DEFAULT_MIN_SNR`. Names are matched
        case-insensitively, with the aliases of the calibration table.
        """
        setting = self.min_snr
        if not isinstance(setting, Mapping):
            return setting
        same_observatory, same_band = _band_matcher(observatory, band)

        for key, value in setting.items():
            parts = _split_band_key(key)
            if parts is not None and same_observatory(parts[0]) and same_band(parts[1]):
                return value
        matches = [value for key, value in setting.items() if same_observatory(key)]
        nested = [value for value in matches if isinstance(value, Mapping)]
        for entries in nested:
            for key, value in entries.items():
                if not _is_min_snr_default(key) and same_band(key):
                    return value
        for entries in nested:
            for key, value in entries.items():
                if _is_min_snr_default(key):
                    return value
        for value in matches:
            if not isinstance(value, Mapping):
                return value
        for key, value in setting.items():
            if _is_min_snr_default(key):
                return value
        return DEFAULT_MIN_SNR

    def unmatched_min_snr_keys(self, bands) -> list[str]:
        """Observatory and band keys of ``min_snr`` that fit none of the ``(obs, band)`` pairs."""
        if not isinstance(self.min_snr, Mapping):
            return []
        matchers = [_band_matcher(observatory, band) for observatory, band in bands]
        unused = []
        for key, value in self.min_snr.items():
            if _is_min_snr_default(key):
                continue
            parts = _split_band_key(key)
            if parts is not None:
                if not any(obs(parts[0]) and name(parts[1]) for obs, name in matchers):
                    unused.append(str(key))
                continue
            same = [name for obs, name in matchers if obs(key)]
            if not same:
                unused.append(str(key))
            elif isinstance(value, Mapping):
                unused.extend(
                    f"{key}/{item}" for item in value
                    if not _is_min_snr_default(item) and not any(name(item) for name in same)
                )
        return unused

    @property
    def any_background_term(self) -> bool:
        return bool(self.background_term)
