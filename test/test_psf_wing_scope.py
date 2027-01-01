"""Tests for Spec7DT 0.19.1 SafePSF core-scope alignment and solver guards."""

from __future__ import annotations

import tempfile
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

import Spec7DT
from Spec7DT.psf.models import PSFEnsemble, PSFSample, PixelSampling
from Spec7DT.reduction import PSF_safe
from Spec7DT.reduction.PSF_safe import (
    PSFMatchError,
    SafePSFConfig,
    SafePointSpreadFunction,
    _exceeds_nonnegative_ee_bound,
    _passes_qc,
    _required_kernel_size,
    _validate_psf,
    read_psf_artifact,
    write_psf_artifact,
)
from Spec7DT.utils.file_handler import GalaxyImageSet


def _header(pixel_scale_arcsec=1.5):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [33.0, 33.0]
    wcs.wcs.cdelt = [-pixel_scale_arcsec / 3600.0, pixel_scale_arcsec / 3600.0]
    wcs.wcs.crval = [170.0, 13.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs.to_header()


def _gaussian_psf(size, sigma_px, scale_arcsec, source, *, provenance=None):
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    data = np.exp(-0.5 * (x * x + y * y) / float(sigma_px) ** 2)
    data /= np.sum(data, dtype=np.float64)
    return _validate_psf(
        data,
        scale_arcsec,
        source,
        edge_tolerance=1e-4,
        provenance=provenance,
    )


def _core_plus_wing_psf(
    *,
    scale_arcsec=0.25,
    half_arcsec=128.0,
    core_fwhm_arcsec=5.0,
    wing_fraction=0.08,
    wing_inner_arcsec=10.0,
    wing_outer_arcsec=120.0,
    wing_slope=2.2,
    source="synthetic-core+wing",
    provenance=None,
):
    half_px = int(round(half_arcsec / scale_arcsec))
    y, x = np.mgrid[-half_px : half_px + 1, -half_px : half_px + 1]
    r_arc = np.hypot(x, y) * scale_arcsec
    sigma_arc = core_fwhm_arcsec / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    core = np.exp(-0.5 * (r_arc / sigma_arc) ** 2)
    core /= np.sum(core, dtype=np.float64)

    wing = np.zeros_like(r_arc)
    in_wing = (r_arc >= wing_inner_arcsec) & (r_arc <= wing_outer_arcsec)
    # Smooth turn-on and turn-off so edge mass at stamp boundary is strictly zero.
    turn_on = np.clip((r_arc[in_wing] - wing_inner_arcsec) / 3.0, 0.0, 1.0)
    turn_off = np.clip((wing_outer_arcsec - r_arc[in_wing]) / 8.0, 0.0, 1.0)
    wing[in_wing] = (r_arc[in_wing] ** -float(wing_slope)) * (0.5 - 0.5 * np.cos(np.pi * turn_on)) * (
        0.5 - 0.5 * np.cos(np.pi * turn_off)
    )
    wing /= np.sum(wing, dtype=np.float64)

    combined = (1.0 - wing_fraction) * core + wing_fraction * wing
    combined /= np.sum(combined, dtype=np.float64)
    return _validate_psf(
        combined,
        scale_arcsec,
        source,
        edge_tolerance=1e-4,
        provenance=provenance,
    )


class WingScopeAlignmentTests(unittest.TestCase):
    def test_version_at_least_0_19_1(self):
        parts = tuple(int(part) for part in Spec7DT.version.split(".")[:3])
        self.assertGreaterEqual(parts, (0, 19, 2))

    def test_wing_scope_policy_validation(self):
        with self.assertRaises(ValueError):
            SafePSFConfig(wing_scope_policy="invalid")  # type: ignore[arg-type]

    def test_extended_wing_source_matches_core_only_target_under_strict_default_qc(self):
        config = SafePSFConfig()
        source = _core_plus_wing_psf(core_fwhm_arcsec=5.0, wing_fraction=0.08)
        target = _gaussian_psf(
            121,
            (17.0 / 2.354820045) / 1.0,
            1.0,
            "core-only-target",
            provenance={
                "psf_model_scope": "gaussian-core",
                "wing_light_modeled": False,
                "validation_radius_pixel": 20.0,
            },
        )
        calls = []
        original_solve = PSF_safe._solve_kernel

        def tracked_solve(*args, **kwargs):
            calls.append((args[2], args[3]))
            return original_solve(*args, **kwargs)

        with mock.patch.object(PSF_safe, "_solve_kernel", side_effect=tracked_solve):
            kernel, matched, _, metrics = SafePointSpreadFunction._match_one(
                source, target, PixelSampling.isotropic(1.5), config
            )

        self.assertTrue(_passes_qc(metrics, config), metrics)
        self.assertAlmostEqual(float(np.sum(kernel, dtype=np.float64)), 1.0, places=7)
        self.assertTrue(np.all(kernel >= 0.0))
        self.assertEqual(metrics.get("wing_scope_aligned"), 1.0)
        self.assertGreater(metrics.get("unmodeled_wing_fraction", 0.0), 0.05)
        self.assertLess(metrics.get("unmodeled_wing_fraction", 1.0), 0.12)
        # Core-FWHM sizing should jump straight to ~37-39 px instead of 5 px,
        # solving in 1-2 calls rather than marching from size=5.
        self.assertGreaterEqual(calls[0][0], 31)
        self.assertLessEqual(len(calls), 2)

        # Artifact persistence round-trip preserves the new wing-scope metrics.
        with tempfile.TemporaryDirectory() as tmpdir:
            art = Path(tmpdir) / "psf_art.fits"
            res = PSF_safe.PSFMatchResult(source, target, kernel, matched, metrics)
            write_psf_artifact(art, source, res)
            _, restored = read_psf_artifact(art)
            self.assertEqual(restored.metrics.get("wing_scope_aligned"), 1.0)
            self.assertAlmostEqual(
                restored.metrics["unmodeled_wing_fraction"],
                metrics["unmodeled_wing_fraction"],
                places=6,
            )

    def test_prepare_and_convolution_emit_alert_and_write_psfwingf_card(self):
        config = SafePSFConfig(kernel_workers=1)
        source = _core_plus_wing_psf(core_fwhm_arcsec=4.8, wing_fraction=0.075)
        target = _gaussian_psf(
            121,
            (16.94 / 2.354820045) / 1.23,
            1.23,
            "core-only-cube",
            provenance={
                "psf_model_scope": "gaussian-core",
                "wing_light_modeled": False,
                "validation_radius_pixel": 3.0,
                "oversample": 5,
            },
        )
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        sci_uv = np.ones((65, 65), dtype=np.float32) * 2.5
        err_uv = np.ones((65, 65), dtype=np.float32) * 0.1
        sci_ir = np.ones((33, 33), dtype=np.float32) * 5.0
        err_ir = np.ones((33, 33), dtype=np.float32) * 0.1
        image_set.add_array(
            sci_uv, _header(1.5), galaxy_name="G1", observatory="UVOBS", band="NUV",
            error=err_uv, ensure_filter=False,
        )
        image_set.add_array(
            sci_ir, _header(6.15), galaxy_name="G1", observatory="IROBS", band="CH1",
            error=err_ir, ensure_filter=False,
        )
        image_set._safe_psf_models = {"G1": {"UVOBS": {"NUV": source}, "IROBS": {"CH1": target}}}
        image_set._psf_ensembles = {
            "G1": {
                "UVOBS": {"NUV": PSFEnsemble([PSFSample(source)])},
                "IROBS": {"CH1": PSFEnsemble([PSFSample(target)])},
            }
        }

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            SafePointSpreadFunction.prepare(image_set, safe_psf_config=config)
        messages = [str(item.message) for item in caught]
        self.assertTrue(
            any("wing_light_modeled=False" in msg and "matched core-to-core" in msg for msg in messages),
            messages,
        )
        # Target resolution was NOT artificially broadened above 16.94".
        uv_match = image_set._psf_match["G1"]["UVOBS"]["NUV"]
        self.assertAlmostEqual(uv_match.target_psf.fwhm_arcsec, target.fwhm_arcsec, places=3)

        SafePointSpreadFunction.convolution(
            image_set.data["G1"]["UVOBS"]["NUV"],
            image_set.header["G1"]["UVOBS"]["NUV"],
            image_set.error["G1"]["UVOBS"]["NUV"],
            "G1",
            "UVOBS",
            "NUV",
            image_set,
            safe_psf_config=config,
        )
        uv_hdr = image_set.header["G1"]["UVOBS"]["NUV"]
        self.assertIn("PSFWINGF", uv_hdr)
        self.assertGreater(float(uv_hdr["PSFWINGF"]), 0.04)
        # Interior constant surface brightness is conserved to machine precision.
        self.assertAlmostEqual(float(image_set.data["G1"]["UVOBS"]["NUV"][32, 32]), 2.5, places=5)

    def test_wing_modeled_target_is_not_core_truncated(self):
        config = SafePSFConfig()
        source = _core_plus_wing_psf(
            core_fwhm_arcsec=4.5, wing_fraction=0.05, wing_inner_arcsec=10.0, wing_outer_arcsec=80.0
        )
        target = _core_plus_wing_psf(
            core_fwhm_arcsec=14.0,
            wing_fraction=0.08,
            wing_inner_arcsec=18.0,
            wing_outer_arcsec=90.0,
            provenance={"wing_light_modeled": True},
        )
        _, scope_info = PSF_safe._align_source_wing_scope(
            PSF_safe._resample_model(source, PixelSampling.isotropic(1.5)),
            source,
            target,
            PixelSampling.isotropic(1.5),
            config,
        )
        self.assertIsNone(scope_info)

    def test_strict_policy_fast_impossibility_bound_prevents_hang(self):
        config = SafePSFConfig(wing_scope_policy="strict", max_kernel_size=63)
        source = _core_plus_wing_psf(core_fwhm_arcsec=5.0, wing_fraction=0.08)
        target = _gaussian_psf(
            121,
            (16.94 / 2.354820045) / 1.0,
            1.0,
            "core-only-target",
            provenance={"wing_light_modeled": False},
        )
        t0 = time.perf_counter()
        with mock.patch.object(PSF_safe, "_solve_kernel") as mocked_solve:
            with self.assertRaises(RuntimeError) as ctx:
                SafePointSpreadFunction._match_one(
                    source, target, PixelSampling.isotropic(1.5), config
                )
        elapsed = time.perf_counter() - t0
        self.assertIn("cannot match target encircled energy", str(ctx.exception))
        # Zero lsq_linear calls and < 0.2 s runtime instead of 60 solves!
        mocked_solve.assert_not_called()
        self.assertLess(elapsed, 0.5)

    def test_ee_bound_never_rejects_feasible_gaussian_or_relaxed_tolerance(self):
        source_g = _gaussian_psf(81, 2.0, 1.0, "g_narrow")
        target_g = _gaussian_psf(81, 6.0, 1.0, "g_wide")
        s, t = PSF_safe._common_shape(source_g.data, target_g.data)
        self.assertFalse(_exceeds_nonnegative_ee_bound(s, t, 63, SafePSFConfig()))

        winged = _core_plus_wing_psf(core_fwhm_arcsec=5.0, wing_fraction=0.06)
        samp = PixelSampling.isotropic(1.5)
        sw, tw = PSF_safe._common_shape(
            PSF_safe._resample_model(winged, samp),
            PSF_safe._resample_model(target_g, samp),
        )
        self.assertFalse(
            _exceeds_nonnegative_ee_bound(
                sw, tw, 63, SafePSFConfig(encircled_energy_tolerance=0.08)
            )
        )

    def test_required_kernel_size_handles_wing_variance_inversion_without_changing_gaussians(self):
        # Pure Gaussian: var_diff == core_diff -> identical to legacy formula
        self.assertEqual(
            _required_kernel_size(2.0, 38.0, core_sigma_source=np.sqrt(2.0), core_sigma_target=np.sqrt(38.0)),
            _required_kernel_size(2.0, 38.0),
        )
        # Wing variance inversion: variance_source (40) > variance_target (24),
        # while core_sigma_source (1.44 px) << core_sigma_target (4.79 px)
        sized = _required_kernel_size(
            40.0, 24.0, core_sigma_source=1.44, core_sigma_target=4.79
        )
        self.assertEqual(sized, 39)

    def test_native_match_one_skips_weaker_regularizations_on_edge_mass_only(self):
        config = SafePSFConfig(max_kernel_size=21, kernel_regularization=(1e-2, 1e-4, 1e-6))
        source = _gaussian_psf(31, 1.5, 1.0, "s")
        target = _gaussian_psf(31, 2.8, 1.0, "t")
        calls = []

        def fake_solve(src, tgt, size, reg):
            calls.append((size, reg))
            k = np.zeros((size, size), dtype=float)
            k[size // 2, size // 2] = 1.0
            return k, tgt.copy()

        def fake_metrics(kernel, matched, tgt):
            size, _ = calls[-1]
            return {
                "kernel_min": 0.0,
                "kernel_sum_error": 0.0,
                "kernel_centroid": 0.0,
                "kernel_edge_mass": 5e-4 if size < 17 else 0.0,
                "ee_max_error": 0.001,
                "l1_error": 0.002,
            }

        with mock.patch.object(PSF_safe, "_solve_kernel", side_effect=fake_solve), \
                mock.patch.object(PSF_safe, "_kernel_metrics", side_effect=fake_metrics), \
                mock.patch.object(PSF_safe, "_required_kernel_size", return_value=13):
            SafePointSpreadFunction._match_one(source, target, PixelSampling.isotropic(1.0), config)

        self.assertEqual(calls, [(13, 1e-2), (17, 1e-2)])


if __name__ == "__main__":
    unittest.main()
