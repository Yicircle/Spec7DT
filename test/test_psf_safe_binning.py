"""Safe PSF matching when the kernel exceeds max_kernel_size (binned solve, fail-fast)."""

import time
import unittest
import warnings
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from Spec7DT.psf.models import PixelSampling
from Spec7DT.reduction.PSF_safe import (
    KernelSizeError,
    PSFMatchError,
    SafePointSpreadFunction,
    SafePSFConfig,
    _bin_psf_centered,
    _passes_qc,
    _upsample_kernel,
    _validate_psf,
)
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils.spherex_cube import spherex_prf


FINE_SCALE = 0.505
SEEING = 1.7


def _wide_target():
    """SPHEREx-like target: ~16.7 arcsec FWHM, sampled at 6.15/5 arcsec."""
    return _validate_psf(spherex_prf(1.124, 5), PixelSampling.isotropic(6.15 / 5), "wide")


def _fine_source(config):
    return SafePointSpreadFunction._analytic_model(SEEING, FINE_SCALE, config)


def _header(scale_arcsec, size=31):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [(size + 1) / 2.0] * 2
    wcs.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    wcs.wcs.crval = [170.0, 13.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["NAXIS"] = 2
    header["NAXIS1"] = header["NAXIS2"] = size
    return header


class BinningHelperTests(unittest.TestCase):
    def test_binning_keeps_the_centre_and_flux(self):
        array = np.zeros((21, 21))
        array[10, 10] = 1.0
        binned = _bin_psf_centered(array, 3)
        self.assertEqual(binned.shape, (7, 7))
        self.assertEqual(binned[3, 3], 1.0)

    def test_upsampled_kernel_is_centred_positive_and_normalized(self):
        kernel = np.zeros((5, 5))
        kernel[2, 2] = 1.0
        upsampled = _upsample_kernel(kernel, 3)
        self.assertEqual(upsampled.shape, (15, 15))
        self.assertAlmostEqual(float(upsampled.sum()), 1.0)
        self.assertGreaterEqual(float(upsampled.min()), 0.0)
        y, x = np.indices(upsampled.shape) - 7
        self.assertAlmostEqual(float(np.sum(x * upsampled)), 0.0, places=12)
        self.assertAlmostEqual(float(np.sum(y * upsampled)), 0.0, places=12)


class OversizedKernelTests(unittest.TestCase):
    def test_fine_band_to_wide_target_is_solved_on_a_binned_grid(self):
        config = SafePSFConfig()
        start = time.perf_counter()
        kernel, _, _, metrics = SafePointSpreadFunction._match_one(
            _fine_source(config), _wide_target(), PixelSampling.isotropic(FINE_SCALE), config
        )
        elapsed = time.perf_counter() - start
        self.assertEqual(metrics["solve_binning"], 3.0)
        self.assertGreater(kernel.shape[0], config.max_kernel_size)
        self.assertTrue(_passes_qc(metrics, config), metrics)
        self.assertGreaterEqual(float(kernel.min()), 0.0)
        self.assertLess(elapsed, 60.0)

    def test_binning_off_fails_fast(self):
        config = SafePSFConfig(kernel_solve_binning="off")
        start = time.perf_counter()
        with self.assertRaises(KernelSizeError):
            SafePointSpreadFunction._match_one(
                _fine_source(config), _wide_target(), PixelSampling.isotropic(FINE_SCALE), config
            )
        self.assertLess(time.perf_counter() - start, 5.0)

    def test_invalid_binning_option_is_rejected(self):
        with self.assertRaises(ValueError):
            SafePSFConfig(kernel_solve_binning="always")

    def test_small_kernels_keep_the_native_solver(self):
        config = SafePSFConfig()
        source = SafePointSpreadFunction._analytic_model(2.0, 1.0, config)
        target = SafePointSpreadFunction._analytic_model(4.0, 1.0, config)
        _, _, _, metrics = SafePointSpreadFunction._match_one(
            source, target, PixelSampling.isotropic(1.0), config
        )
        self.assertNotIn("solve_binning", metrics)


class PrepareFailFastTests(unittest.TestCase):
    def test_structural_kernel_failure_stops_the_target_search(self):
        config = SafePSFConfig(kernel_solve_binning="off")
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        models = SafePointSpreadFunction._model_tree(image_set)
        for observatory, scale, model in (
            ("FINE", FINE_SCALE, _fine_source(config)),
            ("WIDE", 6.15, _wide_target()),
        ):
            image_set.add_array(
                np.ones((31, 31), dtype=np.float32),
                fits.Header(_header(scale)),
                galaxy_name="NGC9999",
                observatory=observatory,
                band="b",
                error=np.full((31, 31), 0.1, dtype=np.float32),
                ensure_filter=False,
            )
            models.setdefault("NGC9999", {}).setdefault(observatory, {})["b"] = model

        original = SafePointSpreadFunction._attempt_target.__func__
        calls = []

        def counting(cls, *args, **kwargs):
            calls.append(args[5])
            return original(cls, *args, **kwargs)

        with mock.patch.object(
            SafePointSpreadFunction, "_attempt_target", classmethod(counting)
        ), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaisesRegex(PSFMatchError, "kernel_solve_binning='off'"):
                SafePointSpreadFunction.prepare(image_set, safe_psf_config=config)
        self.assertEqual(calls, [0.0])


if __name__ == "__main__":
    unittest.main()
