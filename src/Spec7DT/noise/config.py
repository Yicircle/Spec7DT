from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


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
        ``BackgroundConfig(residual_region='r25')``.
    systematic_errors: add systematic/calibration terms to catalogue ``_err`` columns.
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

    @property
    def any_background_term(self) -> bool:
        return bool(self.background_term)
