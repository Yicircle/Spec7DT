"""Positive-kernel PSF matching facade for spatially resolved SED analysis.

Product recognition and instrument-specific ePSF rules live in registered PSF
providers.  This module contains only instrument-independent matching and keeps
the public safe-PSF API beside the untouched legacy implementation in
``PSF.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.nddata.utils import NoOverlapError
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import affine_transform, gaussian_filter, laplace, map_coordinates, shift
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.signal import fftconvolve
from scipy.optimize import least_squares, lsq_linear
from scipy.sparse.linalg import LinearOperator

from photutils.detection import DAOStarFinder

from ..core import AnalysisProduct
from ..psf.models import (
    EffectivePSF,
    ImageProductMetadata,
    PixelSampling,
    PSFEnsemble,
    PSFRequest,
    PSFSample,
    ResolvedPSF,
)
from ..psf.providers import (
    ExternalPSFProvider,
    FunctionalPSFProvider,
    PSFProviderRegistry,
    ProviderUnavailable,
)
from ..psf.render import (
    centered_coordinates as _centered_coordinates,
    encircled_energy_difference as _encircled_energy_difference,
    psf_statistics as _psf_statistics,
    singleton_ensemble,
    validate_effective_psf,
)
from ..utils.reporting import emit_alert, emit_detail
from ..utils.utility import useful_functions
from .PSF import PSFConvolutionConfig, PSFConvolutionEngine, PointSpreadFunction

if TYPE_CHECKING:
    from ..handlers.spherex_mosaic_psf import SpherexMosaicPSFSynthesisConfig


def _normalize_fov(value):
    if value is None:
        return None
    values = (value, value) if isinstance(value, u.Quantity) and value.isscalar else tuple(value)
    if len(values) != 2:
        raise ValueError("pretrim_fov must contain (ny, nx)")
    result = []
    for item in values:
        if not isinstance(item, u.Quantity) or not item.unit.is_equivalent(u.arcsec):
            raise TypeError("pretrim_fov values must be angular quantities")
        item = item.to(u.arcsec)
        if not item.isscalar or not np.isfinite(item.value) or item.value <= 0:
            raise ValueError("pretrim_fov values must be finite and positive")
        result.append(item)
    return tuple(result)


@dataclass(frozen=True)
class SafePSFConfig:
    """Configuration for full-profile, non-negative PSF matching."""

    psf_manifest: str | Path | Mapping[str, Any] | None = None
    calibration_registry: str | Path | Mapping[str, Any] | None = None
    mosaic_synthesis: SpherexMosaicPSFSynthesisConfig | Mapping[str, Any] | None = None
    pretrim_fov: u.Quantity | tuple[u.Quantity, u.Quantity] | None = None
    measurement_region: Literal["pretrim", "full"] = "full"
    min_stars: int = 20
    fit_oversampling: int = 4
    undersampled_fwhm_pixels: float = 2.0
    spatial_mode: Literal["validated_stationary"] = "validated_stationary"
    spatial_sample_pattern: Literal["center_corners"] = "center_corners"
    spatial_r80_tolerance: float = 0.02
    spatial_ee_tolerance: float = 0.01
    spatial_l1_tolerance: float = 0.02
    allow_unvalidated_stationary: bool = False
    phase_sampling: Literal["native", "center"] = "native"
    psf_edge_mass_tolerance: float = 1e-4
    # Empirical PSF of images without a supplied PSF: "mixture" (Gaussian-mixture fit to
    # 10" stamps, the default) or "stack" (0.18, opt-in): median stack of stamps out to
    # ``stack_radius_arcsec`` with neighbour masking and an annulus background, normalized
    # inside ``ee_normalization_radius_arcsec`` and checked against the stars' growth
    # curves at 9" and 12" (``stack_growth_tolerance``); see Spec7DT.psf.stack.
    empirical_method: Literal["mixture", "stack"] = "mixture"
    stack_radius_arcsec: float = 30.0
    ee_normalization_radius_arcsec: float = 25.0
    stack_growth_tolerance: float = 0.003
    # What to do when every measured or supplied PSF source fails and the model falls
    # back to a Gaussian built from the header FWHM (no wings): "alert" (default),
    # "error" (raise), or "allow" (detail message only).
    analytic_fallback: Literal["alert", "error", "allow"] = "alert"
    negative_peak_tolerance: float = 1e-8
    negative_mass_tolerance: float = 1e-6
    level2_stamp_size: int = 11
    use_gpu: bool = False
    gpu_fallback: Literal["cpu", "error"] = "cpu"
    kernel_regularization: tuple[float, ...] = (1e-2, 1e-4, 1e-6)
    max_kernel_size: int = 63
    # When the matching kernel needs more than ``max_kernel_size`` native pixels
    # (e.g. 0.5"/px images matched to a ~17" PSF), "auto" solves it on an
    # odd-integer binned grid, interpolates it back, and re-checks every QC
    # metric on the native grid.  "off" fails immediately instead.
    kernel_solve_binning: Literal["auto", "off"] = "auto"
    max_target_trials: int = 12
    target_bisection_steps: int = 5
    # Kernels solved in parallel (worker processes) per target trial; 1 = serial (0.18 default 4).
    kernel_workers: int = 4
    kernel_sum_tolerance: float = 1e-6
    kernel_centroid_tolerance: float = 0.05
    kernel_edge_tolerance: float = 1e-4
    encircled_energy_tolerance: float = 0.01
    l1_tolerance: float = 0.02
    # Policy when the target PSF models only the core (``wing_light_modeled=False``)
    # while an input PSF includes an extended outer wing: "match_target" (default)
    # tapers the input PSF outside its core / the target's modeled core scope and
    # solves core-to-core under the full QC tolerances (emitting an alert and recording
    # ``PSFWINGF``); "strict" matches the full input wing against the core-only target.
    wing_scope_policy: Literal["match_target", "strict"] = "match_target"
    # An output pixel is NaN (flux and error) when more than this fraction of
    # the |kernel| weight falls on invalid input (NaN flux, or an error that is
    # NaN or <= 0) or outside the image. 0.18 (form 2, item 4): 1 %; it was
    # 1e-6, which invalidated the whole kernel footprint around every hole.
    support_tolerance: float = 0.01

    def __post_init__(self):
        if self.measurement_region not in {"pretrim", "full"}:
            raise ValueError("measurement_region must be 'pretrim' or 'full'")
        if self.gpu_fallback not in {"cpu", "error"}:
            raise ValueError("gpu_fallback must be 'cpu' or 'error'")
        if self.spatial_mode != "validated_stationary":
            raise ValueError("spatial_mode currently supports only 'validated_stationary'")
        if self.spatial_sample_pattern != "center_corners":
            raise ValueError("spatial_sample_pattern currently supports only 'center_corners'")
        if self.phase_sampling not in {"native", "center"}:
            raise ValueError("phase_sampling must be 'native' or 'center'")
        if not isinstance(self.min_stars, int) or isinstance(self.min_stars, bool) or self.min_stars < 3:
            raise ValueError("min_stars must be an integer >= 3")
        if not isinstance(self.fit_oversampling, int) or self.fit_oversampling < 1:
            raise ValueError("fit_oversampling must be a positive integer")
        if self.undersampled_fwhm_pixels <= 0:
            raise ValueError("undersampled_fwhm_pixels must be positive")
        if self.level2_stamp_size < 3 or self.level2_stamp_size % 2 == 0:
            raise ValueError("level2_stamp_size must be an odd integer >= 3")
        if self.max_kernel_size < 3 or self.max_kernel_size % 2 == 0:
            raise ValueError("max_kernel_size must be an odd integer >= 3")
        if self.kernel_solve_binning not in {"auto", "off"}:
            raise ValueError("kernel_solve_binning must be 'auto' or 'off'")
        if self.empirical_method not in {"mixture", "stack"}:
            raise ValueError("empirical_method must be 'mixture' or 'stack'")
        if not self.stack_radius_arcsec > self.ee_normalization_radius_arcsec > 0:
            raise ValueError(
                "stack_radius_arcsec must exceed ee_normalization_radius_arcsec (> 0); the "
                "annulus between them gives the local background"
            )
        if not 0 < self.stack_growth_tolerance < 1:
            raise ValueError("stack_growth_tolerance must lie in (0, 1)")
        if self.analytic_fallback not in {"alert", "error", "allow"}:
            raise ValueError("analytic_fallback must be 'alert', 'error' or 'allow'")
        if self.wing_scope_policy not in {"match_target", "strict"}:
            raise ValueError("wing_scope_policy must be 'match_target' or 'strict'")
        if self.max_target_trials < 1:
            raise ValueError("max_target_trials must be positive")
        if self.target_bisection_steps < 0:
            raise ValueError("target_bisection_steps cannot be negative")
        if (
            not isinstance(self.kernel_workers, int)
            or isinstance(self.kernel_workers, bool)
            or self.kernel_workers < 1
        ):
            raise ValueError("kernel_workers must be a positive integer")
        regularization = tuple(float(value) for value in self.kernel_regularization)
        if not regularization or any(not np.isfinite(value) or value < 0 for value in regularization):
            raise ValueError("kernel_regularization must contain finite non-negative values")
        for name in (
            "kernel_sum_tolerance",
            "kernel_centroid_tolerance",
            "kernel_edge_tolerance",
            "encircled_energy_tolerance",
            "l1_tolerance",
            "support_tolerance",
            "spatial_r80_tolerance",
            "spatial_ee_tolerance",
            "spatial_l1_tolerance",
            "psf_edge_mass_tolerance",
            "negative_peak_tolerance",
            "negative_mass_tolerance",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not self.support_tolerance < 1:
            raise ValueError("support_tolerance must lie in (0, 1)")
        object.__setattr__(self, "pretrim_fov", _normalize_fov(self.pretrim_fov))
        object.__setattr__(self, "kernel_regularization", regularization)
        object.__setattr__(self, "use_gpu", bool(self.use_gpu))
        object.__setattr__(self, "allow_unvalidated_stationary", bool(self.allow_unvalidated_stationary))
        if self.mosaic_synthesis is not None:
            from ..handlers.spherex_mosaic_psf import SpherexMosaicPSFSynthesisConfig

            object.__setattr__(
                self,
                "mosaic_synthesis",
                SpherexMosaicPSFSynthesisConfig.from_value(self.mosaic_synthesis),
            )

    @classmethod
    def from_value(cls, value=None):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(**dict(value))
        raise TypeError("safe_psf_config must be SafePSFConfig, a mapping, or None")

    def convolution_config(self):
        return PSFConvolutionConfig(
            use_gpu=self.use_gpu,
            gpu_fallback=self.gpu_fallback,
        )


@dataclass
class PSFMatchResult:
    input_psf: EffectivePSF
    target_psf: EffectivePSF
    kernel: np.ndarray
    matched_psf: np.ndarray
    metrics: dict[str, float]


class PSFMatchError(RuntimeError):
    """Raised after collecting all bands which failed safe PSF processing."""

    def __init__(self, failures):
        self.failures = dict(failures)
        lines = ["Safe PSF matching failed; no legacy fallback was applied:"]
        lines.extend(f"  {key}: {value}" for key, value in sorted(self.failures.items()))
        super().__init__("\n".join(lines))


class KernelSizeError(RuntimeError):
    """The matching kernel cannot fit the allowed size; widening the target cannot help."""


def _validate_psf(
    data,
    pixel_scale,
    source,
    *,
    edge_tolerance=1e-4,
    frame="image",
    negative_peak_tolerance=1e-8,
    negative_mass_tolerance=1e-6,
    centroid_limit=0.5,
    provenance=None,
):
    return validate_effective_psf(
        data,
        pixel_scale,
        source,
        edge_tolerance=edge_tolerance,
        frame=frame,
        negative_peak_tolerance=negative_peak_tolerance,
        negative_mass_tolerance=negative_mass_tolerance,
        centroid_limit=centroid_limit,
        provenance=provenance,
    )


def _pad_center(array, shape):
    array = np.asarray(array)
    if array.shape[0] > shape[0] or array.shape[1] > shape[1]:
        y0 = max(0, (array.shape[0] - shape[0]) // 2)
        x0 = max(0, (array.shape[1] - shape[1]) // 2)
        array = array[y0:y0 + shape[0], x0:x0 + shape[1]]
    result = np.zeros(shape, dtype=float)
    y0 = (shape[0] - array.shape[0]) // 2
    x0 = (shape[1] - array.shape[1]) // 2
    result[y0:y0 + array.shape[0], x0:x0 + array.shape[1]] = array
    return result


def _common_shape(first, second):
    ny = max(first.shape[0], second.shape[0])
    nx = max(first.shape[1], second.shape[1])
    ny += 1 - ny % 2
    nx += 1 - nx % 2
    return _pad_center(first, (ny, nx)), _pad_center(second, (ny, nx))


_RESAMPLED_PSF_CACHE = {}


def _resample_psf_affine(data, old_sampling, new_sampling):
    array = np.asarray(data, dtype=float)
    old_sampling = PixelSampling.from_value(old_sampling)
    new_sampling = PixelSampling.from_value(new_sampling)
    old_matrix = np.asarray(old_sampling.matrix_arcsec, dtype=float)
    new_matrix = np.asarray(new_sampling.matrix_arcsec, dtype=float)
    digest = sha256()
    digest.update(np.ascontiguousarray(array).view(np.uint8))
    digest.update(np.ascontiguousarray(old_matrix).view(np.uint8))
    digest.update(np.ascontiguousarray(new_matrix).view(np.uint8))
    key = digest.hexdigest()
    cached = _RESAMPLED_PSF_CACHE.get(key)
    if cached is not None:
        return cached.copy()
    if np.allclose(old_matrix, new_matrix, rtol=1e-7, atol=1e-10):
        result = array.copy()
    else:
        output_from_input_xy = np.linalg.solve(new_matrix, old_matrix)
        input_from_output_xy = np.linalg.solve(old_matrix, new_matrix)
        input_bounds_xy = np.array([
            [-array.shape[1] / 2.0, -array.shape[0] / 2.0],
            [-array.shape[1] / 2.0, array.shape[0] / 2.0],
            [array.shape[1] / 2.0, -array.shape[0] / 2.0],
            [array.shape[1] / 2.0, array.shape[0] / 2.0],
        ]).T
        output_bounds_xy = output_from_input_xy @ input_bounds_xy
        output_nx = max(3, int(np.ceil(2.0 * np.max(np.abs(output_bounds_xy[0])))))
        output_ny = max(3, int(np.ceil(2.0 * np.max(np.abs(output_bounds_xy[1])))))
        output_nx += 1 - output_nx % 2
        output_ny += 1 - output_ny % 2
        swap = np.array(((0.0, 1.0), (1.0, 0.0)))
        matrix_yx = swap @ input_from_output_xy @ swap
        input_center = (np.asarray(array.shape, dtype=float) - 1.0) / 2.0
        output_center = (np.asarray((output_ny, output_nx), dtype=float) - 1.0) / 2.0
        result = affine_transform(
            array,
            matrix_yx,
            offset=input_center - matrix_yx @ output_center,
            output_shape=(output_ny, output_nx),
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
    if result.shape[0] % 2 == 0:
        result = np.pad(result, ((0, 1), (0, 0)))
    if result.shape[1] % 2 == 0:
        result = np.pad(result, ((0, 0), (0, 1)))
    result = np.maximum(result, 0.0)
    total = np.sum(result, dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("PSF resampling produced no finite flux")
    result = result / total
    if len(_RESAMPLED_PSF_CACHE) >= 512:
        _RESAMPLED_PSF_CACHE.pop(next(iter(_RESAMPLED_PSF_CACHE)))
    _RESAMPLED_PSF_CACHE[key] = np.asarray(result, dtype=np.float32)
    return _RESAMPLED_PSF_CACHE[key].copy()


def _resample_psf(data, old_scale, new_scale):
    """Scalar compatibility wrapper around affine PSF resampling."""

    return _resample_psf_affine(
        data,
        PixelSampling.isotropic(float(old_scale)),
        PixelSampling.isotropic(float(new_scale)),
    )


def _resample_model(model, output_sampling):
    return _resample_psf_affine(model.data, model.sampling, output_sampling)


def _kernel_metrics(kernel, matched, target):
    kernel = np.asarray(kernel, dtype=float)
    y, x = _centered_coordinates(kernel.shape)
    total = float(np.sum(kernel, dtype=np.float64))
    cx = float(np.sum(x * kernel) / total)
    cy = float(np.sum(y * kernel) / total)
    if kernel.shape == (1, 1):
        edge_mass = 0.0
    else:
        edge = np.zeros(kernel.shape, dtype=bool)
        edge[[0, -1], :] = True
        edge[:, [0, -1]] = True
        edge_mass = float(np.sum(kernel[edge]))
    matched, target = _common_shape(matched, target)
    matched /= np.sum(matched, dtype=np.float64)
    target /= np.sum(target, dtype=np.float64)
    return {
        "kernel_min": float(np.min(kernel)),
        "kernel_sum_error": abs(total - 1.0),
        "kernel_centroid": float(np.hypot(cx, cy)),
        "kernel_edge_mass": edge_mass,
        "ee_max_error": _encircled_energy_difference(matched, target),
        "l1_error": float(np.sum(np.abs(matched - target), dtype=np.float64)),
    }


def _passes_qc(metrics, config):
    return (
        metrics["kernel_min"] >= -1e-8
        and metrics["kernel_sum_error"] < config.kernel_sum_tolerance
        and metrics["kernel_centroid"] < config.kernel_centroid_tolerance
        and metrics["kernel_edge_mass"] < config.kernel_edge_tolerance
        and metrics["ee_max_error"] < config.encircled_energy_tolerance
        and metrics["l1_error"] < config.l1_tolerance
    )


def _fails_only_on_edge_mass(metrics, config):
    """QC fails on ``kernel_edge_mass`` alone: the kernel is too small.

    The binned and native-grid loops then go to the next size without the weaker
    regularizations, whose bounded solves are the slow ones (0.18.3, native 0.19.1).
    The largest size still tries them all. A weaker regularization can sometimes lower
    the edge mass enough to pass at the same size, so the accepted kernel can be one size
    larger than before for a source with wings; it passes the same QC.
    """
    return metrics["kernel_edge_mass"] >= config.kernel_edge_tolerance and _passes_qc(
        {**metrics, "kernel_edge_mass": 0.0}, config
    )


def _required_kernel_size(
    variance_source,
    variance_target,
    *,
    core_sigma_source=0.0,
    core_sigma_target=0.0,
):
    """Odd kernel size covering +-4 sigma of the Gaussian-equivalent matching kernel.

    When an input PSF has extended outer wings, its total second moment can approach or
    exceed a wingless or narrower-wing target's second moment even though the input core
    is much sharper. Falling back to the FWHM-based core-sigma difference whenever the
    second-moment difference is suppressed avoids starting the solver from a 3-5 px kernel,
    while keeping pure-Gaussian behavior unchanged.
    """
    var_diff = float(variance_target) - float(variance_source)
    core_diff = float(core_sigma_target) ** 2 - float(core_sigma_source) ** 2
    effective_diff = core_diff if (core_diff > 0.0 and var_diff < 0.5 * core_diff) else var_diff
    sigma = np.sqrt(max(effective_diff, 0.25))
    return max(3, int(2 * np.ceil(4.0 * sigma) + 1))


_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def _core_sigma_pixels(model, native_sampling):
    scale = float(PixelSampling.from_value(native_sampling).equivalent_scale_arcsec)
    fwhm = float(getattr(model, "fwhm_arcsec", 0.0) or 0.0)
    if not (np.isfinite(scale) and scale > 0 and np.isfinite(fwhm) and fwhm > 0):
        return 0.0
    return fwhm * _FWHM_TO_SIGMA / scale


def _target_scope_provenance(models, sigma_arcsec=0.0):
    """Propagate generic core-only scope provenance onto a rendered target PSF."""
    models = list(models)
    if not models:
        return {}
    all_core_only = all(
        (getattr(item, "provenance", None) or {}).get("wing_light_modeled") is False
        for item in models
    )
    if not all_core_only:
        return {}
    scopes = {
        (getattr(item, "provenance", None) or {}).get("psf_model_scope")
        for item in models
    }
    scopes.discard(None)
    radii_arcsec = []
    for item in models:
        prov = getattr(item, "provenance", None) or {}
        if prov.get("target_core_scope_arcsec") is not None:
            radii_arcsec.append(float(prov["target_core_scope_arcsec"]))
        elif prov.get("validation_radius_pixel") is not None:
            oversample = float(prov.get("oversample", 1) or 1.0)
            radii_arcsec.append(
                float(prov["validation_radius_pixel"]) * float(item.pixel_scale_arcsec) * oversample
            )
    broaden = 3.0 * max(float(sigma_arcsec), 0.0)
    provenance = {"wing_light_modeled": False}
    if len(scopes) == 1:
        provenance["psf_model_scope"] = next(iter(scopes))
    if radii_arcsec:
        provenance["target_core_scope_arcsec"] = float(max(radii_arcsec) + broaden)
    return provenance


def _align_source_wing_scope(source, source_model, target_model, native_sampling, config):
    """Align an extended-wing source PSF to a core-only target's modeled core scope.

    Returns ``(array, scope_metrics_or_None)``. No modification is made when
    ``config.wing_scope_policy != 'match_target'``, when the target models wings
    (``wing_light_modeled`` is not ``False``), when the source itself is core-only, or
    when the source light outside the core taper does not exceed half the encircled-energy
    tolerance.
    """
    if getattr(config, "wing_scope_policy", "match_target") != "match_target":
        return source, None
    target_prov = getattr(target_model, "provenance", None) or {}
    if target_prov.get("wing_light_modeled") is not False:
        return source, None
    source_prov = getattr(source_model, "provenance", None) or {}
    if source_prov.get("wing_light_modeled") is False:
        return source, None

    array = np.asarray(source, dtype=np.float64)
    total_raw = float(np.sum(array, dtype=np.float64))
    if not (np.isfinite(total_raw) and total_raw > 0):
        return source, None

    sampling = PixelSampling.from_value(native_sampling)
    eq_scale = float(sampling.equivalent_scale_arcsec)
    val_rad = target_prov.get("target_core_scope_arcsec")
    if val_rad is None and target_prov.get("validation_radius_pixel") is not None:
        oversample = float(target_prov.get("oversample", 1) or 1.0)
        val_rad = (
            float(target_prov["validation_radius_pixel"])
            * float(target_model.pixel_scale_arcsec)
            * oversample
        )
    target_scope_arcsec = max(
        1.2 * float(target_model.fwhm_arcsec),
        1.5 * float(target_model.r80_arcsec),
        float(val_rad or 0.0),
    )
    source_core_arcsec = max(
        2.5 * float(source_model.fwhm_arcsec),
        2.0 * float(source_model.r80_arcsec),
    )
    r_core = max(
        1.5 * float(source_model.r80_arcsec),
        min(source_core_arcsec, target_scope_arcsec),
    )
    taper = max(0.5 * float(source_model.fwhm_arcsec), 1.5 * eq_scale)

    y_px, x_px = _centered_coordinates(array.shape)
    matrix = np.asarray(sampling.matrix_arcsec, dtype=np.float64)
    dx_arc = matrix[0, 0] * x_px + matrix[0, 1] * y_px
    dy_arc = matrix[1, 0] * x_px + matrix[1, 1] * y_px
    r_arcsec = np.hypot(dx_arc, dy_arc)

    phase = np.clip((r_core + taper - r_arcsec) / taper, 0.0, 1.0)
    weight = 0.5 - 0.5 * np.cos(np.pi * phase)
    scoped = array * weight
    kept = float(np.sum(scoped, dtype=np.float64))
    if not (np.isfinite(kept) and kept > 0):
        return source, None
    wing_fraction = max(0.0, 1.0 - kept / total_raw)
    if wing_fraction <= 0.5 * float(config.encircled_energy_tolerance):
        return source, None

    cy, cx = scoped.shape[0] // 2, scoped.shape[1] // 2
    nz_y, nz_x = np.nonzero(scoped > 0)
    half_y = min(cy, int(np.max(np.abs(nz_y - cy))) + 1)
    half_x = min(cx, int(np.max(np.abs(nz_x - cx))) + 1)
    scoped = scoped[cy - half_y : cy + half_y + 1, cx - half_x : cx + half_x + 1]
    scoped = scoped / np.sum(scoped, dtype=np.float64)
    return scoped, {
        "wing_scope_aligned": 1.0,
        "wing_scope_radius_arcsec": float(r_core),
        "unmodeled_wing_fraction": float(wing_fraction),
    }


def _exceeds_nonnegative_ee_bound(source, target, max_size, config):
    """Exact probability bound: True when no non-negative kernel <= ``max_size`` can pass EE QC.

    Let X ~ source on [-H, H]^2 and Y ~ kernel >= 0 on [-h, h]^2 (h = (max_size - 1) / 2)
    be independent, and Z = X + Y. Any matched profile passing ``encircled_energy_tolerance``
    satisfies P(|Z| > a) <= 1 - EE_target(a) + tol_ee + rim_mass(h), where rim_mass(h) is
    the mass of X outside [-(H - h), H - h]^2 that can spill outside the finite stamp.
    From {|X| <= r0} & {|Y| > rho} => {|Z| > rho - r0} we get
    P(|Y| > rho) <= P(|Z| > rho - r0) / EE_source(r0), and from
    {|X| > R + rho, X in interior} & {|Y| <= rho} => {|Z| > R, Z in stamp} we obtain a
    strict lower bound on 1 - EE_matched(R) without any symmetry or unimodality assumption.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    s_sum = float(np.sum(source))
    t_sum = float(np.sum(target))
    if not (s_sum > 0 and t_sum > 0):
        return False
    source = source / s_sum
    target = target / t_sum
    y, x = _centered_coordinates(source.shape)
    hy = (source.shape[0] - 1) / 2.0
    hx = (source.shape[1] - 1) / 2.0
    if min(hy, hx) <= 2.0:
        return False
    r = np.hypot(x, y)
    half_k = max(0.0, (int(max_size) - 1) / 2.0)
    interior = (np.abs(y) <= max(0.0, hy - half_k)) & (np.abs(x) <= max(0.0, hx - half_k))
    rim_mass = float(np.sum(source[~interior]))
    tol_ee = float(config.encircled_energy_tolerance)

    r_flat = r.ravel()
    order = np.argsort(r_flat, kind="mergesort")
    sorted_r = r_flat[order]
    cdf_s = np.cumsum(source.ravel()[order])
    cdf_t = np.cumsum(target.ravel()[order])

    r_int = r[interior].ravel()
    if r_int.size == 0:
        return False
    order_int = np.argsort(r_int, kind="mergesort")
    sorted_r_int = r_int[order_int]
    s_int_sorted = source[interior].ravel()[order_int]
    cdf_int = np.cumsum(s_int_sorted)
    total_int = float(cdf_int[-1])

    def ee_s(rad):
        idx = int(np.searchsorted(sorted_r, rad, side="right")) - 1
        return float(cdf_s[idx]) if idx >= 0 else 0.0

    def ee_t(rad):
        idx = int(np.searchsorted(sorted_r, rad, side="right")) - 1
        return float(cdf_t[idx]) if idx >= 0 else 0.0

    def p_int_gt(rad):
        idx = int(np.searchsorted(sorted_r_int, rad, side="right")) - 1
        return max(0.0, total_int - (float(cdf_int[idx]) if idx >= 0 else 0.0))

    r0_candidates = [rad for rad in (2.0, 3.0, 4.0, 6.0, 8.0) if ee_s(rad) > 0.5]
    if not r0_candidates:
        return False
    radii = np.linspace(4.0, max(5.0, min(0.6 * min(hy, hx), 40.0)), 15)
    eps = 1e-9
    for r0 in r0_candidates:
        c0 = ee_s(r0)
        for rho in radii:
            if rho <= r0 + 1.0:
                continue
            u = ((1.0 - ee_t(max(0.0, rho - r0 - eps)) + tol_ee) + rim_mass) / c0
            if u >= 1.0:
                continue
            keep_k = 1.0 - u
            for rad in radii:
                req_upper = 1.0 - ee_t(rad) + tol_ee
                lower = p_int_gt(rad + rho + eps) * keep_k
                if lower > req_upper + eps:
                    return True
    return False


def _bin_psf_centered(array, factor):
    """Sum an odd-sized PSF into odd ``factor`` x ``factor`` blocks around its centre."""
    array = np.asarray(array, dtype=float)
    sizes = []
    pads = []
    for length in array.shape:
        blocks = -(-length // factor)
        blocks += 1 - blocks % 2
        total = factor * blocks - length
        sizes.append(blocks)
        pads.append((total // 2, total - total // 2))
    padded = np.pad(array, pads)
    return padded.reshape(sizes[0], factor, sizes[1], factor).sum(axis=(1, 3))


def _upsample_kernel(kernel, factor):
    """Linearly interpolate a binned-grid kernel back onto the native grid."""
    kernel = np.asarray(kernel, dtype=float)
    shape = (factor * kernel.shape[0], factor * kernel.shape[1])
    y = (np.arange(shape[0]) - (shape[0] - 1) / 2.0) / factor + (kernel.shape[0] - 1) / 2.0
    x = (np.arange(shape[1]) - (shape[1] - 1) / 2.0) / factor + (kernel.shape[1] - 1) / 2.0
    yy, xx = np.meshgrid(y, x, indexing="ij")
    result = map_coordinates(
        kernel, (yy, xx), order=1, mode="constant", cval=0.0, prefilter=False
    )
    result = np.maximum(result, 0.0)
    total = float(np.sum(result, dtype=np.float64))
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("binned kernel interpolation produced no positive flux")
    return result / total


def _worst_metrics(per_sample):
    metrics = dict(per_sample[int(np.argmax([item["l1_error"] for item in per_sample]))])
    metrics["l1_error"] = max(item["l1_error"] for item in per_sample)
    metrics["ee_max_error"] = max(item["ee_max_error"] for item in per_sample)
    metrics["kernel_min"] = min(item["kernel_min"] for item in per_sample)
    metrics["kernel_sum_error"] = max(item["kernel_sum_error"] for item in per_sample)
    metrics["kernel_centroid"] = max(item["kernel_centroid"] for item in per_sample)
    metrics["kernel_edge_mass"] = max(item["kernel_edge_mass"] for item in per_sample)
    return metrics


# Retry of a binned solve whose largest kernel still has too much edge mass (0.18).
# Targets with an extended wing (a core plus an r^-n halo) need kernels
# that reach the target's support, far beyond the Gaussian-equivalent estimate.
# The retry sizes the kernel from that support (SUPPORT_OUTSIDE_MASS, margin
# SUPPORT_MARGIN), may exceed max_kernel_size up to 2 * max_kernel_size + 1
# binned pixels, keeps the binning factor if it can, and removes the solver's
# flat floor (the median of the kernel edge) before the QC. Solves that pass
# without the retry are unchanged.
SUPPORT_OUTSIDE_MASS = 1e-6
SUPPORT_MARGIN = 1.1
MAX_SOLVE_BINNING = 15


def _support_radius(array, outside_mass=SUPPORT_OUTSIDE_MASS):
    """Radius [px] outside which less than ``outside_mass`` of ``array`` lies."""
    array = np.maximum(np.asarray(array, dtype=float), 0.0)
    total = float(np.sum(array, dtype=np.float64))
    if not total > 0:
        return 0.0
    y, x = _centered_coordinates(array.shape)
    radius = np.hypot(x, y).ravel()
    order = np.argsort(radius, kind="stable")
    outside = 1.0 - np.cumsum(array.ravel()[order], dtype=np.float64) / total
    index = int(np.argmax(outside < outside_mass))
    return float(radius[order][index])


def _remove_kernel_floor(kernel):
    """Kernel minus the median of its edge (the solver's flat floor), or ``(None, 0)``."""
    kernel = np.asarray(kernel, dtype=float)
    if kernel.shape[0] < 3 or kernel.shape[1] < 3:
        return None, 0.0
    edge = np.zeros(kernel.shape, dtype=bool)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    floor = float(np.median(kernel[edge]))
    if not floor > 0:
        return None, 0.0
    cleaned = np.maximum(kernel - floor, 0.0)
    total = float(np.sum(cleaned, dtype=np.float64))
    if not total > 0:
        return None, 0.0
    return cleaned / total, floor


def _binned_kernel_match(sources, targets, weights, required_size, max_size, config):
    """Solve an oversized matching kernel on a binned grid and verify it natively.

    Returns ``(kernel, matched_mean, target_mean, metrics)`` on the native grid.
    Raises :class:`KernelSizeError` when no binned solve can fit the kernel.
    When even the largest kernel fails QC with too much mass on its edge, one
    retry sizes the kernel from the target's support (0.18).
    """
    if config.kernel_solve_binning == "off":
        raise KernelSizeError(
            f"matching kernel needs about {required_size} px but max_kernel_size is "
            f"{max_size} px and kernel_solve_binning='off'"
        )
    factor = int(np.ceil(required_size / max_size))
    factor += 1 - factor % 2
    status, best, coarse_max, edge_at_max = _binned_kernel_attempt(
        sources, targets, weights, required_size, factor, config
    )
    if status == "ok":
        return best
    if edge_at_max >= config.kernel_edge_tolerance:
        support = max(_support_radius(target) for target in targets)
        needed = 2 * int(np.ceil(SUPPORT_MARGIN * support)) + 1
        limit = 2 * int(config.max_kernel_size) + 1
        retry_factor = factor
        while retry_factor <= MAX_SOLVE_BINNING:
            stamp = min(_bin_psf_centered(sources[0], retry_factor).shape)
            coarse_needed = int(np.ceil(needed / retry_factor))
            coarse_needed += 1 - coarse_needed % 2
            if coarse_needed <= min(limit, stamp):
                break
            retry_factor += 2
        if retry_factor <= MAX_SOLVE_BINNING:
            emit_detail(
                f"Binned PSF kernel reached {coarse_max} px on a {factor}x grid with edge mass "
                f"{edge_at_max:.3g}; retrying with the target support ({support:.4g} px): "
                f"{coarse_needed} px or more on a {retry_factor}x grid"
            )
            status, retry_best, _, _ = _binned_kernel_attempt(
                sources, targets, weights, needed, retry_factor, config,
                size_limit=limit, floor_fallback=True,
            )
            if status == "ok":
                return retry_best
            if retry_best is not None and retry_best[3]["l1_error"] < best[3]["l1_error"]:
                best = retry_best
                factor = retry_factor
    raise RuntimeError(
        f"positive kernel solved on a {factor}x binned grid did not pass native QC: "
        + ", ".join(
            f"{key}={value:.4g}"
            for key, value in best[3].items()
            if isinstance(value, (int, float, np.number))
        )
    )


def _binned_kernel_attempt(
    sources, targets, weights, required_size, factor, config, *, size_limit=None,
    floor_fallback=False,
):
    """One binned solve.

    Returns ``(status, payload, coarse_max, edge_at_max)``: ``("ok", candidate, ...)``
    or ``("failed", best, ...)`` with the smallest edge mass of the largest kernels.
    ``size_limit`` replaces ``max_kernel_size``; with ``floor_fallback`` a kernel
    that fails QC with edge mass is checked again without its flat floor.
    """
    coarse_sources = [_bin_psf_centered(item, factor) for item in sources]
    coarse_targets = [_bin_psf_centered(item, factor) for item in targets]
    coarse_sources = [item / np.sum(item, dtype=np.float64) for item in coarse_sources]
    coarse_targets = [item / np.sum(item, dtype=np.float64) for item in coarse_targets]
    coarse_required = int(np.ceil(required_size / factor))
    coarse_required += 1 - coarse_required % 2
    limit = config.max_kernel_size if size_limit is None else int(size_limit)
    coarse_max = min(limit, min(coarse_sources[0].shape))
    coarse_max -= 1 - coarse_max % 2
    if coarse_required > coarse_max:
        raise KernelSizeError(
            f"matching kernel needs about {required_size} px and does not fit "
            f"max_kernel_size={config.max_kernel_size} even on a {factor}x binned grid; "
            "check the input PSFs or reduce the resolution mismatch"
        )
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    best = None
    sizes = list(range(coarse_required, coarse_max + 1, 4))
    edge_at_max = np.inf
    for size in sizes:
        at_max = size == sizes[-1]
        for regularization in config.kernel_regularization:
            if len(coarse_sources) == 1:
                coarse_kernel, coarse_matched = _solve_kernel(
                    coarse_sources[0], coarse_targets[0], size, regularization
                )
                coarse_matched = [coarse_matched]
            else:
                coarse_kernel, coarse_matched = _solve_kernel_ensemble(
                    coarse_sources, coarse_targets, weights, size, regularization
                )
            coarse_metrics = _worst_metrics([
                _kernel_metrics(coarse_kernel, matched, target)
                for matched, target in zip(coarse_matched, coarse_targets)
            ])
            if at_max:
                edge_at_max = min(edge_at_max, coarse_metrics["kernel_edge_mass"])
            floor = 0.0
            if (
                floor_fallback
                and not _passes_qc(coarse_metrics, config)
                and coarse_metrics["kernel_edge_mass"] >= config.kernel_edge_tolerance
            ):
                cleaned, floor = _remove_kernel_floor(coarse_kernel)
                if cleaned is not None:
                    cleaned_matched = []
                    for source in coarse_sources:
                        matched = np.maximum(fftconvolve(source, cleaned, mode="same"), 0.0)
                        cleaned_matched.append(matched / np.sum(matched, dtype=np.float64))
                    cleaned_metrics = _worst_metrics([
                        _kernel_metrics(cleaned, matched, target)
                        for matched, target in zip(cleaned_matched, coarse_targets)
                    ])
                    if _passes_qc(cleaned_metrics, config):
                        coarse_kernel, coarse_metrics = cleaned, cleaned_metrics
                    else:
                        floor = 0.0
            if not _passes_qc(coarse_metrics, config):
                if best is None or coarse_metrics["l1_error"] < best[3]["l1_error"]:
                    coarse_metrics.update({"solve_binning": float(factor), "kernel_size": float(size)})
                    best = (None, None, None, coarse_metrics)
                if not at_max and _fails_only_on_edge_mass(coarse_metrics, config):
                    break
                continue
            kernel = _upsample_kernel(coarse_kernel, factor)
            matched_items = []
            for source in sources:
                matched = np.maximum(fftconvolve(source, kernel, mode="same"), 0.0)
                matched_items.append(matched / np.sum(matched, dtype=np.float64))
            metrics = _worst_metrics([
                _kernel_metrics(kernel, matched, target)
                for matched, target in zip(matched_items, targets)
            ])
            metrics.update({
                "regularization": float(regularization),
                "kernel_size": float(kernel.shape[0]),
                "solve_binning": float(factor),
                "binned_kernel_size": float(size),
                "ensemble_size": float(len(sources)),
            })
            if floor:
                metrics["kernel_floor_removed"] = float(floor * coarse_kernel.size)
            matched_mean = sum(weight * item for weight, item in zip(weights, matched_items))
            target_mean = sum(weight * item for weight, item in zip(weights, targets))
            candidate = (kernel.astype(np.float32), matched_mean, target_mean, metrics)
            if _passes_qc(metrics, config):
                return "ok", candidate, coarse_max, edge_at_max
            if best is None or metrics["l1_error"] < best[3]["l1_error"]:
                best = candidate
            if not at_max and _fails_only_on_edge_mass(metrics, config):
                break
    return "failed", best, coarse_max, edge_at_max


class _KernelOperator(LinearOperator):
    def __init__(self, source, kernel_shape, regularization, constraint_weight=100.0):
        self.source = np.asarray(source, dtype=float)
        self.kernel_shape = tuple(kernel_shape)
        self.regularization = float(regularization)
        self.constraint_weight = float(constraint_weight)
        self.output_size = self.source.size
        self.kernel_size = int(np.prod(self.kernel_shape))
        y, x = _centered_coordinates(self.kernel_shape)
        scale = max(self.kernel_shape) // 2 or 1
        self.x = (x / scale).ravel()
        self.y = (y / scale).ravel()
        self.plan = _FFTConvolutionPlan(self.source, self.kernel_shape)
        rows = self.output_size + self.kernel_size + 3
        super().__init__(dtype=np.dtype(float), shape=(rows, self.kernel_size))

    def _matvec(self, vector):
        kernel = np.asarray(vector).reshape(self.kernel_shape)
        science = self.plan.convolve(kernel).ravel()
        smooth = np.sqrt(self.regularization) * laplace(kernel, mode="constant").ravel()
        constraints = self.constraint_weight * np.array([
            np.sum(vector),
            np.dot(self.x, vector),
            np.dot(self.y, vector),
        ])
        return np.concatenate((science, smooth, constraints))

    def _rmatvec(self, vector):
        vector = np.asarray(vector)
        science = vector[:self.output_size].reshape(self.source.shape)
        smooth = vector[self.output_size:self.output_size + self.kernel_size].reshape(self.kernel_shape)
        constraints = vector[-3:]
        result = self.plan.adjoint(science).ravel()
        result += np.sqrt(self.regularization) * laplace(smooth, mode="constant").ravel()
        result += self.constraint_weight * (
            constraints[0] + constraints[1] * self.x + constraints[2] * self.y
        )
        return result


class _FFTConvolutionPlan:
    """Cache the fixed source FFT used by iterative kernel optimization."""

    def __init__(self, source, kernel_shape):
        self.source = np.asarray(source, dtype=float)
        self.kernel_shape = tuple(kernel_shape)
        self.full_shape = tuple(
            self.source.shape[index] + self.kernel_shape[index] - 1
            for index in range(2)
        )
        self.fft_shape = tuple(next_fast_len(size) for size in self.full_shape)
        self.source_fft = rfft2(self.source, s=self.fft_shape)

        self.adjoint_full_shape = tuple(2 * size - 1 for size in self.source.shape)
        self.adjoint_fft_shape = tuple(next_fast_len(size) for size in self.adjoint_full_shape)
        self.reversed_source_fft = rfft2(
            self.source[::-1, ::-1],
            s=self.adjoint_fft_shape,
        )

    def convolve(self, kernel):
        kernel = np.asarray(kernel, dtype=float)
        full = irfft2(
            self.source_fft * rfft2(kernel, s=self.fft_shape),
            s=self.fft_shape,
        )[:self.full_shape[0], :self.full_shape[1]]
        y0 = (kernel.shape[0] - 1) // 2
        x0 = (kernel.shape[1] - 1) // 2
        return full[y0:y0 + self.source.shape[0], x0:x0 + self.source.shape[1]]

    def adjoint(self, residual):
        residual = np.asarray(residual, dtype=float)
        full = irfft2(
            rfft2(residual, s=self.adjoint_fft_shape) * self.reversed_source_fft,
            s=self.adjoint_fft_shape,
        )[:self.adjoint_full_shape[0], :self.adjoint_full_shape[1]]
        y0 = (self.source.shape[0] - 1) // 2
        x0 = (self.source.shape[1] - 1) // 2
        same = full[y0:y0 + self.source.shape[0], x0:x0 + self.source.shape[1]]
        ky0 = (same.shape[0] - self.kernel_shape[0]) // 2
        kx0 = (same.shape[1] - self.kernel_shape[1]) // 2
        return same[ky0:ky0 + self.kernel_shape[0], kx0:kx0 + self.kernel_shape[1]]


class _EnsembleKernelOperator(LinearOperator):
    def __init__(self, sources, weights, kernel_shape, regularization, constraint_weight=100.0):
        self.sources = [np.asarray(source, dtype=float) for source in sources]
        self.weights = np.sqrt(np.asarray(weights, dtype=float))
        self.kernel_shape = tuple(kernel_shape)
        self.regularization = float(regularization)
        self.constraint_weight = float(constraint_weight)
        self.output_size = self.sources[0].size
        self.kernel_size = int(np.prod(self.kernel_shape))
        self.plans = [_FFTConvolutionPlan(source, self.kernel_shape) for source in self.sources]
        y, x = _centered_coordinates(self.kernel_shape)
        scale = max(self.kernel_shape) // 2 or 1
        self.x = (x / scale).ravel()
        self.y = (y / scale).ravel()
        rows = len(self.sources) * self.output_size + self.kernel_size + 3
        super().__init__(dtype=np.dtype(float), shape=(rows, self.kernel_size))

    def _matvec(self, vector):
        kernel = np.asarray(vector).reshape(self.kernel_shape)
        science = [
            weight * plan.convolve(kernel).ravel()
            for weight, plan in zip(self.weights, self.plans)
        ]
        smooth = np.sqrt(self.regularization) * laplace(kernel, mode="constant").ravel()
        constraints = self.constraint_weight * np.array([
            np.sum(vector),
            np.dot(self.x, vector),
            np.dot(self.y, vector),
        ])
        return np.concatenate((*science, smooth, constraints))

    def _rmatvec(self, vector):
        vector = np.asarray(vector)
        result = np.zeros(self.kernel_shape, dtype=float)
        offset = 0
        for weight, plan in zip(self.weights, self.plans):
            residual = vector[offset:offset + self.output_size].reshape(self.sources[0].shape)
            result += weight * plan.adjoint(residual)
            offset += self.output_size
        smooth = vector[offset:offset + self.kernel_size].reshape(self.kernel_shape)
        constraints = vector[-3:]
        result = result.ravel()
        result += np.sqrt(self.regularization) * laplace(smooth, mode="constant").ravel()
        result += self.constraint_weight * (
            constraints[0] + constraints[1] * self.x + constraints[2] * self.y
        )
        return result


def _solve_kernel(source, target, size, regularization):
    shape = (size, size)
    operator = _KernelOperator(source, shape, regularization)
    rhs = np.concatenate((
        np.asarray(target, dtype=float).ravel(),
        np.zeros(size * size, dtype=float),
        np.array([operator.constraint_weight, 0.0, 0.0]),
    ))
    fit = lsq_linear(
        operator,
        rhs,
        bounds=(0.0, np.inf),
        method="trf",
        tol=1e-8,
        lsmr_tol="auto",
        max_iter=200,
        verbose=0,
    )
    if not fit.success and fit.optimality > 1e-5:
        raise RuntimeError(f"bounded kernel optimizer did not converge: {fit.message}")
    kernel = np.maximum(fit.x.reshape(shape), 0.0)
    total = float(np.sum(kernel, dtype=np.float64))
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("bounded kernel optimizer returned an empty kernel")
    kernel /= total
    matched = operator.plan.convolve(kernel)
    matched = np.maximum(matched, 0.0)
    matched /= np.sum(matched, dtype=np.float64)
    return kernel, matched


def _solve_kernel_ensemble(sources, targets, weights, size, regularization):
    shape = (size, size)
    operator = _EnsembleKernelOperator(sources, weights, shape, regularization)
    rhs_parts = [
        np.sqrt(weight) * np.asarray(target, dtype=float).ravel()
        for weight, target in zip(weights, targets)
    ]
    rhs = np.concatenate((
        *rhs_parts,
        np.zeros(size * size, dtype=float),
        np.array([operator.constraint_weight, 0.0, 0.0]),
    ))
    fit = lsq_linear(
        operator,
        rhs,
        bounds=(0.0, np.inf),
        method="trf",
        tol=1e-8,
        lsmr_tol="auto",
        max_iter=200,
        verbose=0,
    )
    if not fit.success and fit.optimality > 1e-5:
        raise RuntimeError(f"bounded ensemble kernel optimizer did not converge: {fit.message}")
    kernel = np.maximum(fit.x.reshape(shape), 0.0)
    total = float(np.sum(kernel, dtype=np.float64))
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("bounded ensemble kernel optimizer returned an empty kernel")
    kernel /= total
    matched = []
    for plan in operator.plans:
        item = np.maximum(plan.convolve(kernel), 0.0)
        item /= np.sum(item, dtype=np.float64)
        matched.append(item)
    return kernel, matched


def _mixture_parameters(parameters):
    sigmas = np.cumsum(np.exp(parameters[:3]))
    logits = parameters[3:6] - np.max(parameters[3:6])
    weights = np.exp(logits)
    weights /= np.sum(weights)
    q = 0.35 + 0.65 / (1.0 + np.exp(-parameters[6]))
    theta = parameters[7]
    return sigmas, weights, q, theta


def _integrated_gaussian_mixture(shape, parameters, oversampling):
    sigmas, weights, q, theta = _mixture_parameters(parameters)
    y, x = _centered_coordinates(shape)
    offsets = (np.arange(oversampling) + 0.5) / oversampling - 0.5
    model = np.zeros(shape, dtype=float)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    for oy in offsets:
        for ox in offsets:
            xx = x + ox
            yy = y + oy
            xr = cos_t * xx + sin_t * yy
            yr = -sin_t * xx + cos_t * yy
            for weight, sigma in zip(weights, sigmas):
                model += weight * np.exp(-0.5 * ((xr / sigma) ** 2 + (yr / (q * sigma)) ** 2))
    model /= oversampling ** 2
    model /= np.sum(model, dtype=np.float64)
    return model


class SafePointSpreadFunction:
    """Pipeline entry points for safe, positive-kernel PSF matching."""

    @staticmethod
    def _model_tree(image_set):
        if not hasattr(image_set, "_safe_psf_models"):
            image_set._safe_psf_models = {}
        return image_set._safe_psf_models

    @staticmethod
    def _match_tree(image_set):
        if not hasattr(image_set, "_psf_match"):
            image_set._psf_match = {}
        return image_set._psf_match

    @staticmethod
    def _ensemble_tree(image_set):
        if not hasattr(image_set, "_psf_ensembles"):
            image_set._psf_ensembles = {}
        return image_set._psf_ensembles

    @staticmethod
    def _failure_tree(image_set):
        if not hasattr(image_set, "_safe_psf_failures"):
            image_set._safe_psf_failures = {}
        return image_set._safe_psf_failures

    @classmethod
    def _external_model(cls, observatory, band, config):
        config = SafePSFConfig.from_value(config)
        product = ImageProductMetadata(
            product_kind="exposure",
            facility=str(observatory),
            channel=str(band),
        )
        request = PSFRequest(
            product=product,
            galaxy="external",
            observatory=str(observatory),
            band=str(band),
            image_shape=(1, 1),
            header=fits.Header(),
        )
        provider = ExternalPSFProvider(validator=_validate_psf)
        if not provider.match(request, config):
            return None
        return provider.resolve(request, config).representative

    @classmethod
    def _packaged_model(cls, observatory, band, config):
        path = PointSpreadFunction.get_predefined_model(observatory, band)
        if path is None:
            return None
        with fits.open(path, memmap=False) as hdul:
            index = 1 if len(hdul) > 1 and getattr(hdul[1], "data", None) is not None else 0
            data = np.asarray(hdul[index].data, dtype=float)
            header = hdul[index].header
        scale = header.get("PSCALE") or header.get("PIXSCALE") or useful_functions.get_pixel_scale(header)
        return _validate_psf(
            data,
            float(scale),
            f"packaged:{Path(path).name}",
            edge_tolerance=config.psf_edge_mass_tolerance,
            negative_peak_tolerance=config.negative_peak_tolerance,
            negative_mass_tolerance=config.negative_mass_tolerance,
        )

    @staticmethod
    def _header_fwhm(header):
        value = PointSpreadFunction.header_fwhm(header)
        return float(value) if PointSpreadFunction._valid_fwhm(value) else None

    @classmethod
    def _analytic_model(cls, fwhm_arcsec, pixel_scale, config, source="header-gaussian"):
        sigma_native = float(fwhm_arcsec) / 2.355 / float(pixel_scale)
        scale = float(pixel_scale) / config.fit_oversampling
        sigma = sigma_native * config.fit_oversampling
        radius = max(3, int(np.ceil(6.0 * sigma)))
        y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        data = np.exp(-0.5 * (x * x + y * y) / sigma ** 2)
        return _validate_psf(
            data,
            scale,
            source,
            edge_tolerance=config.psf_edge_mass_tolerance,
            negative_peak_tolerance=config.negative_peak_tolerance,
            negative_mass_tolerance=config.negative_mass_tolerance,
            provenance={"psf_model_scope": "gaussian-core", "wing_light_modeled": False},
        )

    @classmethod
    def _empirical_model(cls, image, header, config):
        pixel_scale = float(useful_functions.get_pixel_scale(header))
        header_fwhm = cls._header_fwhm(header)
        if header_fwhm is not None and header_fwhm / pixel_scale < config.undersampled_fwhm_pixels:
            return None
        _, median, std = sigma_clipped_stats(image, sigma=5.0)
        if not np.isfinite(std) or std <= 0:
            return None
        sources = None
        for threshold in (50.0, 25.0, 15.0, 8.0):
            finder = DAOStarFinder(
                fwhm=max(2.0, (header_fwhm or 3 * pixel_scale) / pixel_scale),
                threshold=threshold * std,
            )
            sources = finder(image - median)
            if sources is not None and len(sources) >= config.min_stars:
                break
        if sources is None or len(sources) < config.min_stars:
            return None
        size = int(np.clip(np.ceil(10.0 / pixel_scale), 15, 41))
        size += 1 - size % 2
        half = size // 2
        saturation = header.get("SATURATE") or header.get("SATLEVEL")
        stamps = []
        peak_column = "flux" if "flux" in sources.colnames else "peak"
        order = np.argsort(np.asarray(sources[peak_column], dtype=float))[::-1]
        for row in sources[order]:
            x0, y0 = float(row["xcentroid"]), float(row["ycentroid"])
            ix, iy = int(round(x0)), int(round(y0))
            if iy - half < 0 or ix - half < 0 or iy + half >= image.shape[0] or ix + half >= image.shape[1]:
                continue
            stamp = np.asarray(image[iy - half:iy + half + 1, ix - half:ix + half + 1], dtype=float)
            if not np.all(np.isfinite(stamp)) or (saturation is not None and np.max(stamp) >= float(saturation)):
                continue
            border = np.concatenate((stamp[0], stamp[-1], stamp[1:-1, 0], stamp[1:-1, -1]))
            stamp = stamp - np.median(border)
            positive = np.maximum(stamp, 0.0)
            total = np.sum(positive)
            if total <= 0:
                continue
            yy, xx = _centered_coordinates(stamp.shape)
            cx = float(np.sum(xx * positive) / total)
            cy = float(np.sum(yy * positive) / total)
            aligned = shift(stamp, (-cy, -cx), order=3, mode="constant", cval=0.0)
            aligned = np.maximum(aligned, 0.0)
            aligned /= np.sum(aligned, dtype=np.float64)
            stamps.append(aligned)
            if len(stamps) >= 100:
                break
        if len(stamps) < config.min_stars:
            return None
        stack = np.nanmedian(np.stack(stamps), axis=0)
        stack = np.maximum(stack, 0.0)
        stack /= np.sum(stack, dtype=np.float64)
        y, x = _centered_coordinates(stack.shape)
        sigma_guess = np.sqrt(max(np.sum((x * x + y * y) * stack) / 2.0, 0.3))
        initial = np.array([
            np.log(max(0.6, sigma_guess * 0.5)),
            np.log(max(0.3, sigma_guess * 0.5)),
            np.log(max(0.3, sigma_guess)),
            1.5,
            0.0,
            -1.0,
            1.5,
            0.0,
        ])
        fit = least_squares(
            lambda p: (_integrated_gaussian_mixture(stack.shape, p, config.fit_oversampling) - stack).ravel(),
            initial,
            loss="soft_l1",
            f_scale=max(float(np.nanmedian(stack[stack > 0])), 1e-6),
            max_nfev=400,
        )
        if not fit.success:
            return None
        high_size = stack.shape[0] * config.fit_oversampling + 1
        y_h, x_h = _centered_coordinates((high_size, high_size))
        sigmas, weights, q, theta = _mixture_parameters(fit.x)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        xr = (cos_t * x_h + sin_t * y_h) / config.fit_oversampling
        yr = (-sin_t * x_h + cos_t * y_h) / config.fit_oversampling
        model = np.zeros_like(xr)
        for weight, sigma in zip(weights, sigmas):
            model += weight * np.exp(-0.5 * ((xr / sigma) ** 2 + (yr / (q * sigma)) ** 2))
        return _validate_psf(
            model,
            pixel_scale / config.fit_oversampling,
            "empirical-positive-mixture",
            edge_tolerance=config.psf_edge_mass_tolerance,
            negative_peak_tolerance=config.negative_peak_tolerance,
            negative_mass_tolerance=config.negative_mass_tolerance,
        )

    @classmethod
    def _stacked_model(cls, image, header, config):
        """Stacked empirical PSF (``empirical_method='stack'``); raises ProviderUnavailable."""
        from ..psf.stack import build_stacked_epsf

        pixel_scale = float(useful_functions.get_pixel_scale(header))
        header_fwhm = cls._header_fwhm(header)
        if header_fwhm is not None and header_fwhm / pixel_scale < config.undersampled_fwhm_pixels:
            raise ProviderUnavailable("undersampled image (header FWHM below undersampled_fwhm_pixels)")
        try:
            psf, info = build_stacked_epsf(
                image,
                pixel_scale,
                fwhm_arcsec=header_fwhm,
                saturation=header.get("SATURATE") or header.get("SATLEVEL"),
                radius_arcsec=config.stack_radius_arcsec,
                norm_radius_arcsec=config.ee_normalization_radius_arcsec,
                growth_tolerance=config.stack_growth_tolerance,
                min_stars=config.min_stars,
            )
        except ValueError as exc:
            raise ProviderUnavailable(f"stacked ePSF: {exc}") from exc
        model = _validate_psf(
            psf,
            pixel_scale,
            "empirical-stack",
            edge_tolerance=config.psf_edge_mass_tolerance,
            negative_peak_tolerance=config.negative_peak_tolerance,
            negative_mass_tolerance=config.negative_mass_tolerance,
            provenance={
                "stack_stars": info["stars"],
                "stack_extended": info["skipped"]["extended"],
                "stack_r50_arcsec": info["half_light_radius_arcsec"],
                "stack_size": info["stamp_size"],
                "ee_normalization_radius_arcsec": info["norm_radius_arcsec"],
                "growth_difference": info["growth_difference"],
            },
        )
        emit_detail(
            f"Stacked ePSF: {info['stars']} stars (r50={info['half_light_radius_arcsec']:.3g} arcsec, "
            f"{info['skipped']['extended']} of {info['candidates']} candidates off the stellar "
            f"locus), {info['stamp_size']} px stamps, "
            f"growth-curve difference "
            + ", ".join(
                f'{100 * d:+.2f} % at {r:g}"'
                for d, r in zip(info["growth_difference"], info["growth_radii_arcsec"])
            )
        )
        return model

    @classmethod
    def _provider_registry(cls, request, config, measurement_image, measurement_header):
        registry = PSFProviderRegistry.with_registered(validator=_validate_psf)
        registry.register(ExternalPSFProvider(validator=_validate_psf))

        def packaged(_request, _config):
            model = cls._packaged_model(_request.observatory, _request.band, _config)
            if model is None:
                raise ProviderUnavailable("no packaged full PSF")
            return ResolvedPSF(model, singleton_ensemble(model), "packaged-full-psf")

        registry.register(FunctionalPSFProvider(
            "packaged-full-psf",
            100,
            lambda candidate, _: not candidate.product.requires_output_effective_psf,
            packaged,
        ))

        def empirical(_request, _config):
            if measurement_image is None:
                raise ProviderUnavailable("measurement region is unavailable")
            model = cls._empirical_model(measurement_image, measurement_header, _config)
            if model is None:
                raise ProviderUnavailable("insufficient well-sampled isolated stars")
            return ResolvedPSF(model, singleton_ensemble(model), "empirical-positive-mixture")

        registry.register(FunctionalPSFProvider(
            "empirical-positive-mixture",
            50,
            lambda candidate, _: not candidate.product.requires_output_effective_psf,
            empirical,
        ))

        if config.empirical_method == "stack":
            def stacked(_request, _config):
                if measurement_image is None:
                    raise ProviderUnavailable("measurement region is unavailable")
                model = cls._stacked_model(measurement_image, measurement_header, _config)
                return ResolvedPSF(model, singleton_ensemble(model), "empirical-stack")

            # Tried before the mixture fit, which stays the fallback.
            registry.register(FunctionalPSFProvider(
                "empirical-stack",
                60,
                lambda candidate, _: not candidate.product.requires_output_effective_psf,
                stacked,
            ))

        def analytic(_request, _config):
            fwhm = cls._header_fwhm(measurement_header)
            scale = useful_functions.get_pixel_scale(measurement_header)
            if fwhm is None or not PointSpreadFunction._valid_fwhm(scale):
                raise ProviderUnavailable("header FWHM or angular sampling is unavailable")
            model = cls._analytic_model(fwhm, float(scale), _config)
            return ResolvedPSF(model, singleton_ensemble(model), "header-analytic-prf")

        registry.register(FunctionalPSFProvider(
            "header-analytic-prf",
            10,
            lambda candidate, _: not candidate.product.requires_output_effective_psf,
            analytic,
        ))
        return registry

    @classmethod
    def extract(
        cls,
        image_data,
        header,
        galaxy_name,
        observatory,
        band,
        image_set,
        safe_psf_config=None,
        metadata_resolver=None,
        **_,
    ):
        config = SafePSFConfig.from_value(safe_psf_config)
        target = f"{galaxy_name}/{observatory}/{band}"
        failures = []
        measurement_image = np.asarray(image_data)
        measurement_header = header
        if config.measurement_region == "pretrim" and config.pretrim_fov is not None:
            try:
                measurement_image, measurement_header, _ = PointSpreadFunction.measurement_data(
                    image_data,
                    header,
                    galaxy_name,
                    observatory,
                    band,
                    metadata_resolver=metadata_resolver,
                    psfconv_config=PSFConvolutionConfig(
                        pretrim_fov=config.pretrim_fov,
                        psf_measurement_region="pretrim",
                    ),
                )
            except Exception as exc:
                failures.append(f"measurement region: {exc}")
                measurement_image = None

        product = (
            getattr(image_set, "product_metadata", {})
            .get(galaxy_name, {})
            .get(observatory, {})
            .get(band)
        )
        if product is None:
            product = ImageProductMetadata(
                facility=str(observatory),
                channel=str(band),
                source_path=(
                    getattr(image_set, "files", {})
                    .get(galaxy_name, {})
                    .get(observatory, {})
                    .get(band)
                ),
            )
        else:
            product = ImageProductMetadata.from_value(product)
        shape = tuple(map(int, np.shape(image_data)))
        tile_bounds = (0.0, 0.0, float(shape[1] - 1), float(shape[0] - 1))
        synthesis = config.mosaic_synthesis
        configured_bounds = getattr(synthesis, "tile_bounds", None)
        if configured_bounds:
            group_id = getattr(product, "product_group_id", None)
            selected = (
                configured_bounds.get(str(group_id))
                if group_id is not None
                else None
            )
            if selected is None:
                selected = configured_bounds.get(str(product.product_id))
            if selected is not None:
                tile_bounds = tuple(map(float, selected))
        request = PSFRequest(
            product=product,
            galaxy=str(galaxy_name),
            observatory=str(observatory),
            band=str(band),
            image_shape=shape,
            header=header,
            image_data=np.asarray(image_data),
            tile_bounds=tile_bounds,
            phase_sampling=config.phase_sampling,
        )
        try:
            resolved = cls._provider_registry(
                request,
                config,
                measurement_image,
                measurement_header,
            ).resolve(request, config)
        except Exception as exc:
            failures.append(str(exc))
            resolved = None
        if resolved is None:
            reason = "; ".join(failures) or "no reliable PSF source"
            cls._failure_tree(image_set)[target] = reason
            emit_alert(
                f"No PSF model is available ({reason}). PSF matching will stop with "
                "PSFMatchError unless a PSF is supplied with SafePSFConfig(psf_manifest=...) "
                "or this band is removed.",
                context=target,
                dedupe_key=f"psf.unavailable.{target}",
            )
            image_set.psf = (galaxy_name, observatory, band, np.nan)
            return AnalysisProduct(
                kind="psf",
                data={"fwhm_arcsec": np.nan},
                metadata={"strategy": "safe", "source": "unavailable", "failure": reason},
            )

        model = resolved.representative
        if resolved.provider == "header-analytic-prf":
            cls._report_analytic_fallback(target, model, resolved.diagnostics, config)
        models = cls._model_tree(image_set)
        models.setdefault(galaxy_name, {}).setdefault(observatory, {})[band] = model
        cls._ensemble_tree(image_set).setdefault(galaxy_name, {}).setdefault(observatory, {})[
            band
        ] = resolved.ensemble
        cls._failure_tree(image_set).pop(target, None)
        image_set.psf = (galaxy_name, observatory, band, model.fwhm_arcsec)
        emit_detail(
            f"Safe PSF model {target}: source={model.source}, scale={model.pixel_scale_arcsec:.6g}, "
            f"fwhm={model.fwhm_arcsec:.6g}, r80={model.r80_arcsec:.6g} arcsec"
        )
        return AnalysisProduct(
            kind="psf",
            data={"fwhm_arcsec": model.fwhm_arcsec},
            metadata={
                "strategy": "safe",
                "source": model.source,
                "provider": resolved.provider,
                "diagnostics": resolved.diagnostics,
                **model.quality,
            },
        )

    @staticmethod
    def _report_analytic_fallback(target, model, diagnostics, config):
        reasons = "; ".join(str(item) for item in diagnostics) or "no other PSF source"
        message = (
            f"PSF model fell back to a Gaussian from the header FWHM "
            f"({model.fwhm_arcsec:.3g} arcsec, PSFSRC={model.source}); it has no wings, so "
            f"PSF matching and large-aperture fluxes can be biased. Rejected sources: {reasons}. "
            "Supply a PSF model with SafePSFConfig(psf_manifest=...)."
        )
        if config.analytic_fallback == "error":
            raise RuntimeError(f"{target}: {message}")
        if config.analytic_fallback == "alert":
            emit_alert(message, context=target, dedupe_key=f"psf.analytic_fallback.{target}")
        else:
            emit_detail(f"{target}: {message}")

    @classmethod
    def _match_one(cls, model, target_model, native_sampling, config):
        native_sampling = PixelSampling.from_value(native_sampling)
        source = _resample_model(model, native_sampling)
        source, scope_info = _align_source_wing_scope(
            source, model, target_model, native_sampling, config
        )
        target = _resample_model(target_model, native_sampling)
        source, target = _common_shape(source, target)
        source /= np.sum(source, dtype=np.float64)
        target /= np.sum(target, dtype=np.float64)
        if np.sum(np.abs(source - target)) < min(config.l1_tolerance, 1e-8):
            kernel = np.ones((1, 1), dtype=np.float32)
            matched = source.copy()
            metrics = _kernel_metrics(kernel, matched, target)
            if scope_info is not None:
                metrics.update(scope_info)
            return kernel, matched, target, metrics

        variance_source = np.sum(np.square(_centered_coordinates(source.shape)[0]) * source)
        variance_target = np.sum(np.square(_centered_coordinates(target.shape)[0]) * target)
        required_size = _required_kernel_size(
            variance_source,
            variance_target,
            core_sigma_source=_core_sigma_pixels(model, native_sampling),
            core_sigma_target=_core_sigma_pixels(target_model, native_sampling),
        )
        initial_size = required_size
        max_size = min(config.max_kernel_size, min(source.shape))
        if max_size % 2 == 0:
            max_size -= 1
        if required_size > max_size:
            kernel, matched, target_out, metrics = _binned_kernel_match(
                [source], [target], [1.0], required_size, max_size, config
            )
            if scope_info is not None:
                metrics.update(scope_info)
            return kernel, matched, target_out, metrics
        if _exceeds_nonnegative_ee_bound(source, target, max_size, config):
            raise RuntimeError(
                "positive kernel cannot match target encircled energy within tolerance "
                f"(source outer wing exceeds target within max_kernel_size={max_size})"
            )
        initial_size = min(initial_size, max_size)
        if initial_size % 2 == 0:
            initial_size += 1
        best = None
        sizes = [size + (1 - size % 2) for size in range(initial_size, max_size + 1, 4)]
        sizes = [size for index, size in enumerate(sizes) if size <= max_size and size not in sizes[:index]]
        if not sizes:
            sizes = [max_size]
        for size in sizes:
            at_max = size == sizes[-1]
            for regularization in config.kernel_regularization:
                kernel, matched = _solve_kernel(source, target, size, regularization)
                metrics = _kernel_metrics(kernel, matched, target)
                metrics["regularization"] = float(regularization)
                metrics["kernel_size"] = float(size)
                if scope_info is not None:
                    metrics.update(scope_info)
                if best is None or metrics["l1_error"] < best[3]["l1_error"]:
                    best = (kernel, matched, target, metrics)
                if _passes_qc(metrics, config):
                    return kernel, matched, target, metrics
                if not at_max and _fails_only_on_edge_mass(metrics, config):
                    break
        assert best is not None
        raise RuntimeError(
            "positive kernel did not pass QC: "
            + ", ".join(f"{key}={value:.4g}" for key, value in best[3].items())
        )

    @classmethod
    def _match_ensemble(
        cls,
        ensemble,
        target_model,
        native_sampling,
        config,
        target_samples=None,
    ):
        if len(ensemble.samples) == 1:
            return cls._match_one(
                ensemble.samples[0].model,
                target_model if target_samples is None else target_samples[0],
                native_sampling,
                config,
            )

        target_models = (
            [target_model for _ in ensemble.samples]
            if target_samples is None
            else list(target_samples)
        )
        if len(target_models) != len(ensemble.samples):
            raise ValueError("Target PSF ensemble does not match the source ensemble")
        source_arrays = []
        scope_infos = []
        for sample, target_item in zip(ensemble.samples, target_models):
            resampled = _resample_model(sample.model, native_sampling)
            aligned, scope_info = _align_source_wing_scope(
                resampled, sample.model, target_item, native_sampling, config
            )
            source_arrays.append(aligned)
            if scope_info is not None:
                scope_infos.append(scope_info)
        ensemble_scope_info = None
        if scope_infos:
            ensemble_scope_info = {
                "wing_scope_aligned": 1.0,
                "wing_scope_radius_arcsec": min(
                    item["wing_scope_radius_arcsec"] for item in scope_infos
                ),
                "unmodeled_wing_fraction": max(
                    item["unmodeled_wing_fraction"] for item in scope_infos
                ),
            }
        target_arrays = [
            _resample_model(model, native_sampling)
            for model in target_models
        ]
        original_ensemble_size = len(source_arrays)
        original_weights = np.asarray([sample.weight for sample in ensemble.samples], dtype=float)
        grouped = {}
        for array, target_array, weight in zip(source_arrays, target_arrays, original_weights):
            digest = sha256()
            digest.update(np.ascontiguousarray(array).view(np.uint8))
            digest.update(np.ascontiguousarray(target_array).view(np.uint8))
            key = digest.hexdigest()
            if key in grouped:
                grouped[key][2] += float(weight)
            else:
                grouped[key] = [array, target_array, float(weight)]
        source_arrays = [item[0] for item in grouped.values()]
        target_arrays = [item[1] for item in grouped.values()]
        grouped_weights = np.asarray([item[2] for item in grouped.values()], dtype=float)
        ny = max([*(item.shape[0] for item in target_arrays), *(item.shape[0] for item in source_arrays)])
        nx = max([*(item.shape[1] for item in target_arrays), *(item.shape[1] for item in source_arrays)])
        ny += 1 - ny % 2
        nx += 1 - nx % 2
        shape = (ny, nx)
        sources = [_pad_center(item, shape) for item in source_arrays]
        targets = [_pad_center(item, shape) for item in target_arrays]
        sources = [item / np.sum(item, dtype=np.float64) for item in sources]
        targets = [item / np.sum(item, dtype=np.float64) for item in targets]
        weights = grouped_weights
        weights /= np.sum(weights)

        initial_l1 = [float(np.sum(np.abs(source - target))) for source, target in zip(sources, targets)]
        if max(initial_l1) < min(config.l1_tolerance, 1e-8):
            kernel = np.ones((1, 1), dtype=np.float32)
            metrics = _kernel_metrics(kernel, sources[0], targets[0])
            metrics.update({
                "l1_error": max(initial_l1),
                "ee_max_error": max(
                    _encircled_energy_difference(source, target)
                    for source, target in zip(sources, targets)
                ),
                "ensemble_size": float(len(sources)),
                "ensemble_samples": float(original_ensemble_size),
            })
            if ensemble_scope_info is not None:
                metrics.update(ensemble_scope_info)
            matched_mean = sum(weight * item for weight, item in zip(weights, sources))
            target_mean = sum(weight * item for weight, item in zip(weights, targets))
            return kernel, matched_mean, target_mean, metrics

        source_mean = sum(weight * item for weight, item in zip(weights, sources))
        variance_source = np.sum(np.square(_centered_coordinates(shape)[0]) * source_mean)
        variance_target = np.sum(np.square(_centered_coordinates(shape)[0]) * targets[0])
        mean_core_source = float(np.sum([
            sample.weight * _core_sigma_pixels(sample.model, native_sampling)
            for sample in ensemble.samples
        ]))
        mean_core_target = float(np.mean([
            _core_sigma_pixels(model, native_sampling)
            for model in target_models
        ]))
        required_size = _required_kernel_size(
            variance_source,
            variance_target,
            core_sigma_source=mean_core_source,
            core_sigma_target=mean_core_target,
        )
        initial_size = required_size
        max_size = min(config.max_kernel_size, min(shape))
        if max_size % 2 == 0:
            max_size -= 1
        if required_size > max_size:
            kernel, matched_mean, target_mean, metrics = _binned_kernel_match(
                sources, targets, weights, required_size, max_size, config
            )
            metrics["ensemble_samples"] = float(original_ensemble_size)
            if ensemble_scope_info is not None:
                metrics.update(ensemble_scope_info)
            return kernel, matched_mean, target_mean, metrics
        if any(
            _exceeds_nonnegative_ee_bound(source, target, max_size, config)
            for source, target in zip(sources, targets)
        ):
            raise RuntimeError(
                "positive ensemble kernel cannot match target encircled energy within tolerance "
                f"(source outer wing exceeds target within max_kernel_size={max_size})"
            )
        initial_size = min(initial_size, max_size)
        if initial_size % 2 == 0:
            initial_size += 1
        best = None
        sizes = [size + (1 - size % 2) for size in range(initial_size, max_size + 1, 4)]
        sizes = [size for index, size in enumerate(sizes) if size <= max_size and size not in sizes[:index]]
        if not sizes:
            sizes = [max_size]
        for size in sizes:
            at_max = size == sizes[-1]
            for regularization in config.kernel_regularization:
                kernel, matched_items = _solve_kernel_ensemble(
                    sources,
                    targets,
                    weights,
                    size,
                    regularization,
                )
                per_sample = [
                    _kernel_metrics(kernel, matched, target)
                    for matched, target in zip(matched_items, targets)
                ]
                worst_l1_index = int(np.argmax([item["l1_error"] for item in per_sample]))
                metrics = dict(per_sample[worst_l1_index])
                metrics["l1_error"] = max(item["l1_error"] for item in per_sample)
                metrics["ee_max_error"] = max(item["ee_max_error"] for item in per_sample)
                metrics["kernel_min"] = min(item["kernel_min"] for item in per_sample)
                metrics["kernel_sum_error"] = max(item["kernel_sum_error"] for item in per_sample)
                metrics["kernel_centroid"] = max(item["kernel_centroid"] for item in per_sample)
                metrics["kernel_edge_mass"] = max(item["kernel_edge_mass"] for item in per_sample)
                metrics["regularization"] = float(regularization)
                metrics["kernel_size"] = float(size)
                metrics["ensemble_size"] = float(len(sources))
                metrics["ensemble_samples"] = float(original_ensemble_size)
                metrics["worst_sample"] = float(worst_l1_index)
                if ensemble_scope_info is not None:
                    metrics.update(ensemble_scope_info)
                matched_mean = sum(
                    weight * item for weight, item in zip(weights, matched_items)
                )
                target_mean = sum(weight * item for weight, item in zip(weights, targets))
                candidate = (kernel, matched_mean, target_mean, metrics)
                if best is None or metrics["l1_error"] < best[3]["l1_error"]:
                    best = candidate
                if _passes_qc(metrics, config):
                    return candidate
                if not at_max and _fails_only_on_edge_mass(metrics, config):
                    break
        assert best is not None
        raise RuntimeError(
            "positive ensemble kernel did not pass worst-case QC: "
            + ", ".join(
                f"{key}={value:.4g}"
                for key, value in best[3].items()
                if isinstance(value, (int, float, np.number))
            )
        )

    @staticmethod
    def _phase_key(phase):
        if phase is None:
            return None
        return tuple(round(float(value), 8) for value in phase)

    @classmethod
    def _target_samples(cls, source_ensemble, base_ensemble, sigma_arcsec, config, rendered=None):
        if rendered is None:
            rendered = cls._render_target_phases(base_ensemble, sigma_arcsec, config)
        fallback = rendered.get(None)
        if fallback is None:
            fallback = next(iter(rendered.values()))
        return [rendered.get(cls._phase_key(sample.phase), fallback) for sample in source_ensemble.samples]

    @classmethod
    def _render_target_phases(cls, base_ensemble, sigma_arcsec, config):
        """Target PSF per phase of the base ensemble (shared by every band of a trial)."""
        groups = {}
        for sample in base_ensemble.samples:
            groups.setdefault(cls._phase_key(sample.phase), []).append(sample)
        rendered = {}
        for phase, samples in groups.items():
            ny = max(sample.model.data.shape[0] for sample in samples)
            nx = max(sample.model.data.shape[1] for sample in samples)
            ny += 1 - ny % 2
            nx += 1 - nx % 2
            weights = np.asarray([sample.weight for sample in samples], dtype=float)
            weights /= np.sum(weights)
            data = sum(
                weight * _pad_center(sample.model.data, (ny, nx))
                for weight, sample in zip(weights, samples)
            )
            scale = samples[0].model.pixel_scale_arcsec
            if sigma_arcsec > 0:
                padding = int(np.ceil(6.0 * sigma_arcsec / scale))
                data = gaussian_filter(
                    np.pad(data, padding),
                    sigma_arcsec / scale,
                    mode="constant",
                    cval=0.0,
                    truncate=6.0,
                )
            data = np.maximum(data, 0.0)
            data /= np.sum(data, dtype=np.float64)
            rendered[phase] = _validate_psf(
                data,
                samples[0].model.sampling,
                f"target-phase:{phase}+gaussian({sigma_arcsec:.6g}arcsec)",
                edge_tolerance=max(config.psf_edge_mass_tolerance, 1e-3),
                negative_peak_tolerance=config.negative_peak_tolerance,
                negative_mass_tolerance=config.negative_mass_tolerance,
                frame=samples[0].model.frame,
                provenance=_target_scope_provenance(
                    [sample.model for sample in samples], sigma_arcsec
                ),
            )
        return rendered

    @staticmethod
    def _match_key(ensemble, target_samples, native_sampling, config=None):
        """Digest of every input of ``_match_ensemble`` (identical bands share one solve)."""
        digest = sha256()

        def add_model(model):
            data = np.ascontiguousarray(np.asarray(model.data, dtype=np.float64))
            digest.update(repr(data.shape).encode())
            digest.update(data.view(np.uint8))
            sampling = None if model.sampling is None else model.sampling.to_dict()
            prov = getattr(model, "provenance", None) or {}
            scope_tag = (
                prov.get("wing_light_modeled"),
                prov.get("target_core_scope_arcsec"),
                prov.get("validation_radius_pixel"),
                prov.get("oversample"),
            )
            digest.update(
                repr((float(model.pixel_scale_arcsec), model.frame, sampling, scope_tag)).encode()
            )

        for sample, target in zip(ensemble.samples, target_samples):
            add_model(sample.model)
            digest.update(repr((float(sample.weight), sample.phase)).encode())
            add_model(target)
        policy = None if config is None else getattr(config, "wing_scope_policy", None)
        digest.update(
            repr((PixelSampling.from_value(native_sampling).to_dict(), policy)).encode()
        )
        return digest.hexdigest()

    @classmethod
    def _attempt_target(
        cls,
        image_set,
        galaxy,
        models,
        base,
        base_ensemble,
        sigma_arcsec,
        config,
        *,
        first=(),
        stop_at_first_failure=False,
        executor=None,
    ):
        """Solve every band's kernel for one target width.

        Returns ``(results, failures, structural)``. Bands whose inputs are
        identical share one solve. ``first`` lists band keys to solve first and
        ``stop_at_first_failure`` skips the remaining bands once one fails
        (Spec7DT 0.18: the trial fails anyway); ``executor`` solves in parallel.
        A successful trial always holds every band, so the results do not depend
        on the order, the early stop or the parallelism.
        """
        if sigma_arcsec > 0:
            padding = int(np.ceil(6.0 * sigma_arcsec / base.pixel_scale_arcsec))
            base_data = np.pad(np.asarray(base.data, dtype=float), padding)
            target_data = gaussian_filter(
                base_data,
                sigma_arcsec / base.pixel_scale_arcsec,
                mode="constant",
                cval=0.0,
                truncate=6.0,
            )
        else:
            target_data = np.asarray(base.data, dtype=float).copy()
        target_data = np.maximum(target_data, 0.0)
        target_data /= np.sum(target_data, dtype=np.float64)
        target_model = _validate_psf(
            target_data,
            base.pixel_scale_arcsec,
            f"target:{base.source}+gaussian({sigma_arcsec:.6g}arcsec)",
            edge_tolerance=max(config.kernel_edge_tolerance, 1e-3),
            provenance=_target_scope_provenance([base], sigma_arcsec),
        )
        results = {}
        failures = {}
        structural = set()
        ensemble_tree = cls._ensemble_tree(image_set).get(galaxy, {})
        rendered = None
        items = [
            (observatory, band, model)
            for observatory, bands in models.items()
            for band, model in bands.items()
        ]
        if first:
            first = set(first)
            items.sort(key=lambda item: f"{galaxy}/{item[0]}/{item[1]}" not in first)

        # Cheap per-band inputs; bands with the same match key share one solve.
        prepared = []
        for observatory, band, model in items:
            key = f"{galaxy}/{observatory}/{band}"
            try:
                header = image_set.header[galaxy][observatory][band]
                native_scale = float(useful_functions.get_pixel_scale(header))
                product = (
                    getattr(image_set, "product_metadata", {})
                    .get(galaxy, {})
                    .get(observatory, {})
                    .get(band)
                )
                native_sampling = (
                    ImageProductMetadata.from_value(product).sampling
                    if product is not None
                    else None
                )
                if native_sampling is None:
                    native_sampling = PixelSampling.isotropic(native_scale)
                ensemble = ensemble_tree.get(observatory, {}).get(band)
                if ensemble is None:
                    ensemble = singleton_ensemble(model)
                if rendered is None:
                    rendered = cls._render_target_phases(base_ensemble, sigma_arcsec, config)
                target_samples = cls._target_samples(
                    ensemble, base_ensemble, sigma_arcsec, config, rendered=rendered
                )
                match_key = cls._match_key(ensemble, target_samples, native_sampling, config)
            except Exception as exc:
                failures[key] = str(exc)
                if stop_at_first_failure:
                    return results, failures, structural
                continue
            prepared.append(
                (key, observatory, band, model, native_scale, native_sampling, ensemble,
                 target_samples, match_key)
            )

        unique = {}
        for entry in prepared:
            unique.setdefault(entry[-1], entry)
        outcomes = {}

        def solve(entry):
            _, _, _, _, _, native_sampling, ensemble, target_samples, _ = entry
            try:
                return ("ok", cls._match_ensemble(
                    ensemble,
                    target_model,
                    native_sampling,
                    config,
                    target_samples=target_samples,
                ))
            except KernelSizeError as exc:
                return ("structural", str(exc))
            except Exception as exc:
                return ("fail", str(exc))

        queue = list(unique.items())
        while queue:
            match_key, entry = queue.pop(0)
            started = time.perf_counter()
            outcomes[match_key] = solve(entry)
            if stop_at_first_failure and outcomes[match_key][0] != "ok":
                queue = []
                break
            pool = (
                executor.get(len(queue))
                if executor is not None
                and len(queue) >= 2
                and time.perf_counter() - started >= _PARALLEL_MIN_SOLVE_SECONDS
                else None
            )
            if pool is not None:
                break
        if queue:
            from concurrent.futures import FIRST_COMPLETED, wait

            pending = {
                executor.submit(
                    _solve_match_job,
                    (entry[6], target_model, entry[5], config, entry[7]),
                ): match_key
                for match_key, entry in queue
            }
            stopped = False
            while pending:
                done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    match_key = pending.pop(future)
                    if future.cancelled():
                        continue
                    try:
                        outcomes[match_key] = future.result()
                    except Exception as exc:  # worker crashed: solve here instead
                        executor.broken(exc)
                        outcomes[match_key] = solve(unique[match_key])
                    if stop_at_first_failure and outcomes[match_key][0] != "ok" and not stopped:
                        stopped = True
                        for other in pending:
                            other.cancel()

        for key, observatory, band, model, native_scale, native_sampling, ensemble, _, match_key in prepared:
            outcome = outcomes.get(match_key)
            if outcome is None:
                continue
            status, value = outcome
            if status != "ok":
                failures[key] = value
                if status == "structural":
                    structural.add(key)
                continue
            kernel, matched, target_native, metrics = value
            target_native_model = EffectivePSF(
                np.asarray(target_native, dtype=np.float32),
                native_scale,
                target_model.fwhm_arcsec,
                target_model.r50_arcsec,
                target_model.r80_arcsec,
                target_model.source,
                frame="image",
                sampling=native_sampling,
                provenance={"ensemble_size": len(ensemble.samples)},
            )
            results.setdefault(observatory, {})[band] = PSFMatchResult(
                input_psf=model,
                target_psf=target_native_model,
                kernel=np.array(kernel, dtype=np.float32),
                matched_psf=np.array(matched, dtype=np.float32),
                metrics=dict(metrics),
            )
        return results, failures, structural

    @classmethod
    def prepare(cls, image_set, safe_psf_config=None, **_):
        config = SafePSFConfig.from_value(safe_psf_config)
        all_models = cls._model_tree(image_set)
        missing = dict(cls._failure_tree(image_set))
        for galaxy, observatories in image_set.data.items():
            for observatory, bands in observatories.items():
                for band in bands:
                    if band not in all_models.get(galaxy, {}).get(observatory, {}):
                        missing.setdefault(
                            f"{galaxy}/{observatory}/{band}", "PSF model was not extracted"
                        )
        if missing:
            raise PSFMatchError(missing)

        legacy_groups = {}
        for galaxy, observatories in all_models.items():
            for observatory, bands in observatories.items():
                for band, model in bands.items():
                    if not model.provenance.get("legacy_selector"):
                        continue
                    legacy_groups.setdefault(
                        (str(observatory).lower(), str(band).lower()), []
                    ).append((galaxy, observatory, band, model.provenance.get("resolved_product_id")))
        ambiguous_legacy = {}
        for entries in legacy_groups.values():
            if len({entry[3] for entry in entries}) <= 1:
                continue
            for galaxy, observatory, band, _ in entries:
                ambiguous_legacy[f"{galaxy}/{observatory}/{band}"] = (
                    "legacy PSF manifest selector is ambiguous across multiple image products; "
                    "use a schema-v2 product_id selector"
                )
        if ambiguous_legacy:
            raise PSFMatchError(ambiguous_legacy)

        prepared = {}
        summaries = {}
        failures = {}
        pool = _KernelPool(config.kernel_workers) if config.kernel_workers > 1 else None
        try:
            cls._prepare_galaxies(
                image_set, all_models, config, pool, prepared, summaries, failures
            )
        finally:
            if pool is not None:
                pool.shutdown()
        if failures:
            raise PSFMatchError(failures)
        image_set._psf_match = prepared
        for galaxy, observatories in prepared.items():
            for observatory, bands in observatories.items():
                for band, result in bands.items():
                    if result.metrics.get("wing_scope_aligned"):
                        wing_pct = 100.0 * float(result.metrics.get("unmodeled_wing_fraction", 0.0))
                        r_scope = float(result.metrics.get("wing_scope_radius_arcsec", 0.0))
                        target_id = f"{galaxy}/{observatory}/{band}"
                        emit_alert(
                            f"Target PSF models only the core (wing_light_modeled=False) while "
                            f"input PSF ({result.input_psf.source}) includes an extended outer "
                            f"wing ({wing_pct:.2f}% beyond core taper r={r_scope:.3g}\"); "
                            f"matched core-to-core within strict QC "
                            f"(EE={result.metrics['ee_max_error']:.4g}, "
                            f"L1={result.metrics['l1_error']:.4g}).",
                            context=target_id,
                            dedupe_key=f"psf.wing_scope_aligned.{target_id}",
                        )
                    binning = result.metrics.get("solve_binning")
                    emit_detail(
                        f"Safe PSF kernel {galaxy}/{observatory}/{band}: shape={result.kernel.shape}, "
                        + (f"solved on {int(binning)}x binned grid, " if binning else "")
                        + f"target={result.target_psf.fwhm_arcsec:.6g} arcsec, "
                        f"L1={result.metrics['l1_error']:.4g}, EE={result.metrics['ee_max_error']:.4g}"
                    )
        return AnalysisProduct(kind="psf_match", data=summaries, metadata={"strategy": "safe"})

    @classmethod
    def _prepare_galaxies(cls, image_set, all_models, config, pool, prepared, summaries, failures):
        """Target-width search per galaxy (trial ladder, then bisection).

        Since 0.18 every attempt solves the bands that failed last first and
        stops at the first failure; a failing galaxy reports only the bands
        that were evaluated.
        """
        for galaxy, models in all_models.items():
            flattened = [
                (observatory, band, model)
                for observatory, bands in models.items()
                for band, model in bands.items()
            ]
            base_observatory, base_band, base = max(
                flattened,
                key=lambda item: item[2].r80_arcsec,
            )
            base_ensemble = (
                cls._ensemble_tree(image_set)
                .get(galaxy, {})
                .get(base_observatory, {})
                .get(base_band, singleton_ensemble(base))
            )
            last_failure_sigma = 0.0
            success_sigma = None
            success_results = None
            trial_failures = None
            failed_first = ()

            def attempt(sigma):
                return cls._attempt_target(
                    image_set, galaxy, models, base, base_ensemble, sigma, config,
                    first=failed_first, stop_at_first_failure=True, executor=pool,
                )

            for trial in range(config.max_target_trials):
                sigma = 0.0 if trial == 0 else base.fwhm_arcsec * 0.05 * 1.5 ** (trial - 1)
                results, current_failures, structural = attempt(sigma)
                if not current_failures:
                    success_sigma = sigma
                    success_results = results
                    break
                last_failure_sigma = sigma
                trial_failures = current_failures
                failed_first = tuple(current_failures)
                if structural:
                    # A wider target needs an even larger kernel; retrying cannot help.
                    break
            if success_results is None:
                if trial_failures:
                    note = " (bands after the first failure were not evaluated)"
                    failures.update({key: f"{value}{note}" for key, value in trial_failures.items()})
                else:
                    failures[galaxy] = "target search failed"
                continue
            if success_sigma and config.target_bisection_steps:
                low, high = last_failure_sigma, success_sigma
                for _ in range(config.target_bisection_steps):
                    middle = 0.5 * (low + high)
                    results, current_failures, _ = attempt(middle)
                    if current_failures:
                        low = middle
                        failed_first = tuple(current_failures)
                    else:
                        high = middle
                        success_sigma = middle
                        success_results = results
            prepared[galaxy] = success_results
            summaries[galaxy] = {
                "base_source": base.source,
                "safety_sigma_arcsec": float(success_sigma or 0.0),
                "bands": sum(len(bands) for bands in success_results.values()),
            }

    @classmethod
    def pretrim(
        cls,
        image_data,
        header,
        error_data,
        galaxy_name,
        observatory,
        band,
        image_set,
        safe_psf_config=None,
        metadata_resolver=None,
    ):
        config = SafePSFConfig.from_value(safe_psf_config)
        if config.pretrim_fov is None:
            return
        result = cls._match_tree(image_set)[galaxy_name][observatory][band]
        pixel_scale = float(useful_functions.get_pixel_scale(header))
        halo = max(result.kernel.shape[0] // 2, result.kernel.shape[1] // 2) * pixel_scale * u.arcsec
        requested = tuple(value + 2 * halo for value in config.pretrim_fov)
        center = useful_functions.get_sky_loc(
            galaxy_name,
            header=header,
            metadata_resolver=metadata_resolver,
            required=True,
            image_shape=np.shape(image_data),
        )
        from .registration import Register
        try:
            trim_image, trim_header, trim_error, _ = Register._trim_sky_with_info(
                image=image_data,
                header=header,
                error=error_data,
                skycoord=center,
                size=requested,
                mode="partial",
                fill_value=np.nan,
                context=f"safe PSF pretrim for {galaxy_name}/{observatory}/{band}",
            )
        except NoOverlapError as exc:
            raise ValueError(f"Safe PSF trim does not overlap {galaxy_name}/{observatory}/{band}") from exc
        image_set.update_data(trim_image, galaxy_name, observatory, band)
        image_set.update_header(trim_header, galaxy_name, observatory, band)
        if error_data is not None:
            image_set.update_error(trim_error, galaxy_name, observatory, band)

    @staticmethod
    def _missing_weight(engine, valid, kernel):
        """Fraction of the |kernel| weight on invalid input or outside the image."""
        weights = np.abs(np.asarray(kernel, dtype=np.float64))
        weights = (weights / weights.sum()).astype(np.float32)
        return 1.0 - engine.convolve(np.asarray(valid, dtype=np.float32), weights)

    @classmethod
    def _strict_convolve(cls, engine, array, kernel, tolerance, valid=None):
        """Convolve the valid pixels; NaN where their |kernel| weight misses more than ``tolerance``."""
        array = np.asarray(array)
        if valid is None:
            valid = np.isfinite(array)
        clean = np.where(valid, array, 0.0).astype(np.float32, copy=False)
        result = engine.convolve(clean, kernel)
        result[cls._missing_weight(engine, valid, kernel) > tolerance] = np.nan
        return result

    @classmethod
    def convolution(
        cls,
        image_data,
        header,
        error_data,
        galaxy_name,
        observatory,
        band,
        image_set,
        convolution_engine=None,
        safe_psf_config=None,
        metadata_resolver=None,
        **_,
    ):
        config = SafePSFConfig.from_value(safe_psf_config)
        result = cls._match_tree(image_set)[galaxy_name][observatory][band]
        engine = convolution_engine or PSFConvolutionEngine(config.convolution_config())
        kernel = np.asarray(result.kernel, dtype=np.float32)
        image = np.asarray(image_data)
        valid = np.isfinite(image)
        error = None
        if error_data is not None:
            error = np.asarray(error_data)
            if error.shape != image.shape:
                raise ValueError("Science and STD error map shapes do not match")
            if np.any(np.isfinite(error) & (error < 0)):
                raise ValueError("STD error map contains finite negative values")
            # An error that is NaN or 0 marks an invalid pixel (e.g. PHANGS-7DT
            # ERRNAN='weight<=0', whose maskfilled flux is not used; coverage gaps
            # of an estimated map), like a NaN flux (0.18, P3).
            with np.errstate(invalid="ignore"):
                valid &= np.isfinite(error) & (error > 0)
        # One mask for flux and error: NaN where invalid input carries more than
        # support_tolerance of the |kernel| weight (0.18, form 2 item 4).
        invalid_output = cls._missing_weight(engine, valid, kernel) > config.support_tolerance
        science = engine.convolve(np.where(valid, image, 0.0).astype(np.float32), kernel)
        science[invalid_output] = np.nan
        uncertainty = None
        if error is not None:
            variance = np.where(valid, error.astype(float) ** 2, 0.0).astype(np.float32)
            convolved_variance = engine.convolve(variance, kernel ** 2)
            uncertainty = np.sqrt(np.maximum(convolved_variance, 0.0)).astype(np.float32)
            uncertainty[invalid_output] = np.nan
        n_invalid_input = int(valid.size - np.count_nonzero(valid))
        n_invalid_output = int(np.count_nonzero(invalid_output))
        if n_invalid_input or n_invalid_output:
            emit_detail(
                f"PSF convolution {galaxy_name}/{observatory}/{band}: {n_invalid_input} invalid "
                f"input pixels; {n_invalid_output} output pixels are NaN (invalid input or the "
                f"image edge above {100 * config.support_tolerance:g} % of the |kernel| weight)"
            )
        del valid, invalid_output
        updated_header = header.copy()
        if kernel.shape != (1, 1):
            from ..division.binning import convolve_noise_correlation

            # Propagate the pixel noise correlation and rewrite the NCORR cards.
            error_factor = convolve_noise_correlation(
                image_set,
                updated_header,
                kernel,
                galaxy_name,
                observatory,
                band,
                "the image was convolved with a non-delta PSF-matching kernel",
            )
            if uncertainty is not None and error_factor != 1.0:
                uncertainty *= np.float32(error_factor)
        updated_header["PSFMODE"] = ("SAFE", "Spec7DT PSF matching strategy")
        updated_header["PSFIN"] = (result.input_psf.fwhm_arcsec, "Input PSF FWHM [arcsec]")
        updated_header["PSFOUT"] = (result.target_psf.fwhm_arcsec, "Matched PSF FWHM [arcsec]")
        updated_header["PSFSRC"] = (result.input_psf.source[:68], "Input PSF model source")
        updated_header["PSFEE"] = (result.metrics["ee_max_error"], "PSF encircled-energy error")
        updated_header["PSFL1"] = (result.metrics["l1_error"], "Normalized PSF L1 error")
        if "unmodeled_wing_fraction" in result.metrics:
            updated_header["PSFWINGF"] = (
                float(result.metrics["unmodeled_wing_fraction"]),
                "Input PSF wing frac outside core target",
            )
        updated_header["PSFMATCH"] = (True, "Image was PSF matched")
        updated_header["PSFINVTL"] = (
            float(config.support_tolerance), "Max |kernel| weight on invalid input"
        )
        updated_header["NPSFINV"] = (n_invalid_output, "Output px NaN from invalid input/edge")
        if config.pretrim_fov is not None:
            center = useful_functions.get_sky_loc(
                galaxy_name,
                header=updated_header,
                metadata_resolver=metadata_resolver,
                required=True,
                image_shape=science.shape,
            )
            from .registration import Register

            science, updated_header, uncertainty, _ = Register._trim_sky_with_info(
                image=science,
                header=updated_header,
                error=uncertainty,
                skycoord=center,
                size=config.pretrim_fov,
                mode="partial",
                fill_value=np.nan,
                context=f"safe PSF valid crop for {galaxy_name}/{observatory}/{band}",
            )
        image_set.update_data(science, galaxy_name, observatory, band)
        image_set.update_header(updated_header, galaxy_name, observatory, band)
        if uncertainty is not None:
            image_set.update_error(uncertainty, galaxy_name, observatory, band)


# A trial goes parallel only after a serial solve took at least this long, so
# fast (e.g. Gaussian) kernels do not pay for starting worker processes.
_PARALLEL_MIN_SOLVE_SECONDS = 1.0


def _solve_match_job(payload):
    """Worker-process kernel solve (module level so that it can be pickled)."""
    ensemble, target_model, native_sampling, config, target_samples = payload
    try:
        return ("ok", SafePointSpreadFunction._match_ensemble(
            ensemble, target_model, native_sampling, config, target_samples=target_samples
        ))
    except KernelSizeError as exc:
        return ("structural", str(exc))
    except Exception as exc:
        return ("fail", str(exc))


class _KernelPool:
    """Process pool for kernel solves, started on first use (``kernel_workers`` > 1).

    Threads do not help: the solver holds the GIL. Workers are forked, so they
    share the parent's models and never re-run the user's script (``spawn`` and
    ``forkserver`` would re-import an unguarded ``__main__``). The workers only
    run numpy/scipy solves. Where ``fork`` is unavailable the solves stay serial
    (detail message).
    """

    def __init__(self, workers):
        self.workers = int(workers)
        self._pool = None
        self._failed = False

    def get(self, remaining):
        if self._failed or self.workers <= 1:
            return None
        if self._pool is None:
            try:
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor

                if "fork" not in multiprocessing.get_all_start_methods():
                    raise RuntimeError("the 'fork' start method is not available")
                self._pool = ProcessPoolExecutor(
                    max_workers=self.workers, mp_context=multiprocessing.get_context("fork")
                )
                emit_detail(f"Safe PSF kernels: solving in {self.workers} worker processes")
            except Exception as exc:
                self.broken(exc)
                return None
        return self._pool

    def submit(self, *args):
        # Workers are forked on submit. Python 3.12+ warns when a process with threads
        # (e.g. the progress display) forks; the workers use no lock of those threads.
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r".*multi-threaded.*fork", category=DeprecationWarning
            )
            return self._pool.submit(*args)

    def broken(self, exc):
        if not self._failed:
            emit_detail(f"Safe PSF kernels: parallel solving unavailable ({exc}); solving serially")
        self._failed = True
        self.shutdown()

    def shutdown(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None


def _write_sampling_header(header, model):
    matrix = np.asarray(model.sampling.matrix_arcsec, dtype=float)
    header["PSFM11"] = float(matrix[0, 0])
    header["PSFM12"] = float(matrix[0, 1])
    header["PSFM21"] = float(matrix[1, 0])
    header["PSFM22"] = float(matrix[1, 1])
    header["PSFFRAME"] = str(model.sampling.frame)


def _sampling_from_header(header):
    matrix_keys = ("PSFM11", "PSFM12", "PSFM21", "PSFM22")
    if all(key in header for key in matrix_keys):
        from ..psf.models import PixelSampling

        return PixelSampling(
            (
                (float(header["PSFM11"]), float(header["PSFM12"])),
                (float(header["PSFM21"]), float(header["PSFM22"])),
            ),
            frame=str(header.get("PSFFRAME", "image")),
        )
    return None


def write_psf_artifact(path, model, result=None, ensemble=None):
    """Persist one safe PSF model/match without placing arrays in JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = fits.Header()
    header["PIXSCALE"] = model.pixel_scale_arcsec
    header["FWHM"] = model.fwhm_arcsec
    header["R50"] = model.r50_arcsec
    header["R80"] = model.r80_arcsec
    header["PSFSRC"] = model.source[:68]
    _write_sampling_header(header, model)
    hdus = [fits.PrimaryHDU(np.asarray(model.data, dtype=np.float32), header=header)]
    if ensemble is not None:
        for index, sample in enumerate(ensemble.samples, start=1):
            sample_header = fits.Header()
            sample_header["EXTVER"] = int(index)
            sample_header["WEIGHT"] = float(sample.weight)
            if sample.position is not None:
                sample_header["POSX"] = float(sample.position[0])
                sample_header["POSY"] = float(sample.position[1])
            if sample.phase is not None:
                sample_header["PHASEX"] = float(sample.phase[1])
                sample_header["PHASEY"] = float(sample.phase[0])
            sample_header["PIXSCALE"] = sample.model.pixel_scale_arcsec
            sample_header["FWHM"] = sample.model.fwhm_arcsec
            sample_header["R50"] = sample.model.r50_arcsec
            sample_header["R80"] = sample.model.r80_arcsec
            sample_header["PSFSRC"] = sample.model.source[:68]
            _write_sampling_header(sample_header, sample.model)
            hdus.append(fits.ImageHDU(
                np.asarray(sample.model.data, dtype=np.float32),
                header=sample_header,
                name="SAMPLE",
            ))
    if result is not None:
        target_header = fits.Header()
        target_header["PIXSCALE"] = result.target_psf.pixel_scale_arcsec
        target_header["FWHM"] = result.target_psf.fwhm_arcsec
        target_header["R50"] = result.target_psf.r50_arcsec
        target_header["R80"] = result.target_psf.r80_arcsec
        target_header["PSFSRC"] = result.target_psf.source[:68]
        _write_sampling_header(target_header, result.target_psf)
        metric_header = fits.Header()
        for key, name in (
            ("l1_error", "QCL1"),
            ("ee_max_error", "QCEE"),
            ("kernel_edge_mass", "QCEDGE"),
            ("kernel_centroid", "QCCENT"),
            ("kernel_min", "QCMIN"),
            ("kernel_sum_error", "QCSUM"),
            ("regularization", "REGUL"),
            ("kernel_size", "KERNSIZE"),
            ("wing_scope_aligned", "WSCOPAL"),
            ("wing_scope_radius_arcsec", "WSCOPR"),
            ("unmodeled_wing_fraction", "UWINGF"),
        ):
            if key in result.metrics:
                metric_header[name] = float(result.metrics[key])
        hdus.extend([
            fits.ImageHDU(np.asarray(result.target_psf.data, dtype=np.float32), header=target_header, name="TARGET"),
            fits.ImageHDU(np.asarray(result.kernel, dtype=np.float32), header=metric_header, name="KERNEL"),
            fits.ImageHDU(np.asarray(result.matched_psf, dtype=np.float32), name="MATCHED"),
        ])
    fits.HDUList(hdus).writeto(path, overwrite=True, checksum=True)


def read_psf_artifact(path, *, include_ensemble=False):
    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        header = hdul[0].header
        model = EffectivePSF(
            np.asarray(hdul[0].data, dtype=np.float32),
            float(header["PIXSCALE"]),
            float(header["FWHM"]),
            float(header["R50"]),
            float(header["R80"]),
            str(header.get("PSFSRC", "checkpoint")),
            sampling=_sampling_from_header(header),
        )
        samples = []
        if include_ensemble:
            for hdu in hdul:
                if str(hdu.header.get("EXTNAME", "")).upper() != "SAMPLE":
                    continue
                sh = hdu.header
                sample_model = EffectivePSF(
                    np.asarray(hdu.data, dtype=np.float32),
                    float(sh["PIXSCALE"]),
                    float(sh["FWHM"]),
                    float(sh["R50"]),
                    float(sh["R80"]),
                    str(sh.get("PSFSRC", "checkpoint-sample")),
                    sampling=_sampling_from_header(sh),
                )
                position = (
                    (float(sh["POSX"]), float(sh["POSY"]))
                    if "POSX" in sh and "POSY" in sh else None
                )
                phase = (
                    (float(sh["PHASEY"]), float(sh["PHASEX"]))
                    if "PHASEX" in sh and "PHASEY" in sh else None
                )
                samples.append(PSFSample(
                    sample_model,
                    position=position,
                    phase=phase,
                    weight=float(sh.get("WEIGHT", 1.0)),
                ))
        ensemble = PSFEnsemble(samples) if samples else singleton_ensemble(model)
        if "TARGET" not in hdul or "KERNEL" not in hdul or "MATCHED" not in hdul:
            return (model, None, ensemble) if include_ensemble else (model, None)
        target_header = hdul["TARGET"].header
        target = EffectivePSF(
            np.asarray(hdul["TARGET"].data, dtype=np.float32),
            float(target_header["PIXSCALE"]),
            float(target_header["FWHM"]),
            float(target_header["R50"]),
            float(target_header["R80"]),
            str(target_header.get("PSFSRC", "checkpoint-target")),
            sampling=_sampling_from_header(target_header),
        )
        kh = hdul["KERNEL"].header
        metric_names = {
            "QCL1": "l1_error",
            "QCEE": "ee_max_error",
            "QCEDGE": "kernel_edge_mass",
            "QCCENT": "kernel_centroid",
            "QCMIN": "kernel_min",
            "QCSUM": "kernel_sum_error",
            "REGUL": "regularization",
            "KERNSIZE": "kernel_size",
            "WSCOPAL": "wing_scope_aligned",
            "WSCOPR": "wing_scope_radius_arcsec",
            "UWINGF": "unmodeled_wing_fraction",
        }
        metrics = {name: float(kh[key]) for key, name in metric_names.items() if key in kh}
        result = PSFMatchResult(
            model,
            target,
            np.asarray(hdul["KERNEL"].data, dtype=np.float32),
            np.asarray(hdul["MATCHED"].data, dtype=np.float32),
            metrics,
        )
    return (model, result, ensemble) if include_ensemble else (model, result)


__all__ = [
    "EffectivePSF",
    "PSFMatchError",
    "PSFMatchResult",
    "SafePSFConfig",
    "SafePointSpreadFunction",
    "read_psf_artifact",
    "write_psf_artifact",
]
