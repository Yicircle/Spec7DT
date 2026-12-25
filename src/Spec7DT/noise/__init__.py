"""Noise, correlation and systematic-error models shared by the pipeline and the catalogue."""

from .calibration import DEFAULT_CALIBRATION_FLOOR, calibration_floor
from .config import ErrorModelConfig
from .correlation import (
    NoiseCorrelation,
    empty_aperture_check,
    estimate_noise_correlation,
    fit_block_factors,
    measure_sky_noise_correlation,
    region_variance,
    resample_jacobian,
)
from .product_cards import product_noise_cards
from .provenance import RHO_SOURCES, audit_noise_correlation_supply, record_rho_source

__all__ = [
    "DEFAULT_CALIBRATION_FLOOR",
    "ErrorModelConfig",
    "NoiseCorrelation",
    "RHO_SOURCES",
    "audit_noise_correlation_supply",
    "calibration_floor",
    "empty_aperture_check",
    "estimate_noise_correlation",
    "fit_block_factors",
    "measure_sky_noise_correlation",
    "product_noise_cards",
    "record_rho_source",
    "region_variance",
    "resample_jacobian",
]
