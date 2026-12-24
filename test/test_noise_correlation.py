"""Noise-correlation propagation and calibration floors (Spec7DT 0.17, design sections 2 and 4).

Model predictions are checked against brute force sums, Monte Carlo Gaussian
random fields and the real SWarp binary.
"""

import os
import shutil
import subprocess
import tempfile
import time
import unittest
import warnings
from importlib import resources
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage, signal

from Spec7DT.noise import (
    DEFAULT_CALIBRATION_FLOOR,
    ErrorModelConfig,
    NoiseCorrelation,
    calibration_floor,
    empty_aperture_check,
    estimate_noise_correlation,
    region_variance,
    resample_jacobian,
)
from Spec7DT.noise import calibration as calibration_module

TEST_DATA = Path(os.environ.get("SPEC7DT_TEST_DATA", Path(__file__).resolve().parent))
REAL_DR1 = TEST_DATA / "NGC3627" / "NGC3627-DR1-SPHEREx-MOSAIC-PSFCOMMON.fits"
REAL_7DT_M400 = TEST_DATA / "NGC3627" / "NGC3627-7DT-m400.fits"
SWARP = shutil.which("swarp") or ("/usr/local/bin/swarp" if Path("/usr/local/bin/swarp").is_file() else None)


def gaussian_kernel(sigma_x, sigma_y=None, half=None):
    sigma_y = sigma_x if sigma_y is None else sigma_y
    half = int(np.ceil(4 * max(sigma_x, sigma_y))) if half is None else half
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    return np.exp(-(x ** 2 / (2 * sigma_x ** 2) + y ** 2 / (2 * sigma_y ** 2)))


_DR1_RHO = None


def correlated_rho():
    """DR1 NOISE_CORR plane 50 when available, else a comparable synthetic rho."""
    global _DR1_RHO
    if _DR1_RHO is None:
        if REAL_DR1.is_file():
            with fits.open(REAL_DR1, memmap=True) as hdul:
                plane = np.array(hdul["NOISE_CORR"].section[50], dtype=np.float64)
            _DR1_RHO = NoiseCorrelation.from_map(plane, "DR1 NOISE_CORR[50]")
        else:
            _DR1_RHO = NoiseCorrelation.white().convolve(gaussian_kernel(1.4, half=5))[0]
    return _DR1_RHO


def gaussian_random_field(rho, size, rng):
    """Zero-mean unit-variance field whose (circular) covariance is ``rho``."""
    rho = 0.5 * (rho + rho[::-1, ::-1])
    c = rho.shape[0] // 2
    wrapped = np.zeros((size, size))
    wrapped[: rho.shape[0], : rho.shape[1]] = rho
    wrapped = np.roll(wrapped, (-c, -c), axis=(0, 1))
    amplitude = np.sqrt(np.clip(np.fft.fft2(wrapped).real, 0.0, None))
    return np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * amplitude).real


def block_sums(field, n):
    ny, nx = (field.shape[0] // n) * n, (field.shape[1] // n) * n
    return field[:ny, :nx].reshape(ny // n, n, nx // n, n).sum(axis=(1, 3))


def mean_and_error(samples):
    samples = np.asarray(samples, dtype=np.float64)
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])


class NoiseCorrelationBasicsTest(unittest.TestCase):
    def test_white(self):
        white = NoiseCorrelation.white()
        self.assertTrue(white.is_white)
        self.assertEqual(white.total(), 1.0)
        for n in (1, 2, 7):
            self.assertEqual(white.block_factor(n), 1.0)

    def test_from_map_validates_and_normalises(self):
        nc = NoiseCorrelation.from_map(2.0 * np.array([[0.1, 0.2, 0.1], [0.3, 1.0, 0.3], [0.1, 0.2, 0.1]]), "x")
        self.assertEqual(nc.rho[1, 1], 1.0)
        self.assertAlmostEqual(nc.rho[0, 1], 0.2)
        self.assertEqual(nc.source, "x")
        for bad in (np.ones((2, 2)), np.ones((3, 5)), np.ones(3), np.full((3, 3), np.nan), np.zeros((3, 3))):
            with self.assertRaises(ValueError):
                NoiseCorrelation.from_map(bad, "bad")

    def test_block_factor_matches_brute_force_and_is_not_clipped(self):
        rng = np.random.default_rng(0)
        rho = rng.normal(0.0, 0.1, (7, 7))
        rho = 0.5 * (rho + rho[::-1, ::-1])
        rho[3, 3] = 1.0
        nc = NoiseCorrelation(rho)
        for n in (1, 2, 3, 5, 9):
            brute = sum(
                (n - abs(dx)) * (n - abs(dy)) * rho[3 + dy, 3 + dx]
                for dy in range(-3, 4)
                for dx in range(-3, 4)
                if abs(dx) < n and abs(dy) < n
            ) / n ** 2
            self.assertAlmostEqual(nc.block_factor(n), brute, places=12)
        anti = NoiseCorrelation(np.array([[0.0, 0.0, 0.0], [-0.25, 1.0, -0.25], [0.0, 0.0, 0.0]]))
        self.assertAlmostEqual(anti.block_factor(2), 0.75)
        with self.assertRaises(ValueError):
            anti.block_factor(0)

    def test_block_factor_agrees_with_legacy_header_function(self):
        from Spec7DT.utils.spherex_cube import block_correlation_factor

        nc = correlated_rho()
        for n in range(1, 9):
            self.assertAlmostEqual(nc.block_factor(n), block_correlation_factor(nc.rho, n), places=12)

    def test_crop(self):
        rho = np.zeros((9, 9))
        rho[3:6, 3:6] = 0.2
        rho[4, 4] = 1.0
        rho[0, 4] = rho[8, 4] = 5e-5
        cropped = NoiseCorrelation(rho, "s").crop()
        self.assertEqual(cropped.rho.shape, (3, 3))
        self.assertEqual(cropped.source, "s")
        self.assertEqual(NoiseCorrelation(rho).crop(threshold=1e-5).rho.shape, (9, 9))
        self.assertEqual(NoiseCorrelation(np.pad([[1.0]], 3)).crop(threshold=0.0).rho.shape, (1, 1))

    def test_write_header(self):
        nc = correlated_rho()
        header = fits.Header()
        header["NCORRF20"] = 99.0
        header["NCORRAP"] = 2.0
        nc.write_header(header, 6.15)
        self.assertNotIn("NCORRF20", header)
        self.assertEqual(header["NCORRAP"], 2.0)
        for n in range(2, 17):
            self.assertAlmostEqual(header[f"NCORRF{n}"], max(nc.block_factor(n), 1.0))
        self.assertEqual(header["NCORRSC"], 6.15)
        self.assertAlmostEqual(header["NCORRTOT"], nc.total())
        anti = NoiseCorrelation(np.array([[0.0, 0.0, 0.0], [-0.25, 1.0, -0.25], [0.0, 0.0, 0.0]]))
        header = anti.write_header(fits.Header(), None, sizes=(2,))
        self.assertEqual(header["NCORRF2"], 1.0)
        self.assertNotIn("NCORRSC", header)
        self.assertTrue(all(len(key) <= 8 for key in header))


class ConvolveTest(unittest.TestCase):
    def test_identity_and_normalisation(self):
        nc = correlated_rho()
        delta = np.zeros((9, 9))
        delta[4, 4] = 3.0
        same, vf0 = nc.convolve(delta)
        self.assertAlmostEqual(vf0, 1.0, places=10)
        np.testing.assert_allclose(same.rho, nc.crop().rho, atol=1e-12)
        kernel = gaussian_kernel(2.0)
        a, vf_a = nc.convolve(kernel)
        b, vf_b = nc.convolve(5.0 * kernel / kernel.sum())
        self.assertAlmostEqual(vf_a, vf_b, places=10)
        np.testing.assert_allclose(a.rho, b.rho, atol=1e-12)
        white, vf_white = NoiseCorrelation.white().convolve(kernel)
        self.assertAlmostEqual(vf_white, 1.0, places=10)
        self.assertEqual(white.rho[white.half_width, white.half_width], 1.0)

    def test_even_and_rectangular_kernels(self):
        kernel = gaussian_kernel(2.0, 1.0, half=6)[:, :12]
        out, vf0 = correlated_rho().convolve(kernel)
        self.assertEqual(out.rho.shape[0], out.rho.shape[1])
        self.assertEqual(out.rho.shape[0] % 2, 1)
        np.testing.assert_allclose(out.rho, out.rho[::-1, ::-1], atol=1e-3)
        self.assertGreater(vf0, 1.0)

    def test_large_kernel_is_fast(self):
        kernel = gaussian_kernel(15.0, half=64)
        self.assertEqual(kernel.shape, (129, 129))
        start = time.perf_counter()
        out, vf0 = correlated_rho().convolve(kernel)
        self.assertLess(time.perf_counter() - start, 2.0)
        self.assertTrue(np.isfinite(vf0))
        self.assertLessEqual(out.rho.shape[0], 129 * 2 + 15)

    def test_monte_carlo_variance_and_block_factor(self):
        kernel = gaussian_kernel(2.5, half=10)
        rng = np.random.default_rng(11)
        for nc in (NoiseCorrelation.white(), correlated_rho()):
            with self.subTest(source=nc.source):
                out, vf0 = nc.convolve(kernel)
                propagated = np.sum(kernel ** 2)  # conv(sigma^2, k^2) for sigma = 1
                ratios, factors = [], []
                for _ in range(8):
                    field = gaussian_random_field(nc.rho, 768, rng)
                    smoothed = signal.fftconvolve(field, kernel, mode="valid")
                    variance = np.mean(smoothed ** 2)
                    ratios.append(variance / propagated)
                    factors.append(np.mean(block_sums(smoothed, 3) ** 2) / (9.0 * variance))
                ratio, ratio_err = mean_and_error(ratios)
                factor, factor_err = mean_and_error(factors)
                self.assertLess(abs(ratio - vf0), 5 * ratio_err + 2e-3 * vf0, (ratio, vf0))
                self.assertLess(
                    abs(factor - out.block_factor(3)),
                    5 * factor_err + 2e-3 * factor,
                    (factor, out.block_factor(3)),
                )


class BlockFactorMonteCarloTest(unittest.TestCase):
    def test_block_factor_matches_block_sum_variance(self):
        nc = correlated_rho()
        rng = np.random.default_rng(7)
        sizes = (1, 3, 8, 12)
        samples = []
        for _ in range(8):
            field = gaussian_random_field(nc.rho, 1024, rng)
            samples.append([np.mean(block_sums(field, n) ** 2) / n ** 2 for n in sizes])
        means, errors = mean_and_error(samples)
        for n, mean, error in zip(sizes, means, errors):
            expected = nc.block_factor(n)
            with self.subTest(n=n):
                self.assertLess(abs(mean - expected), 5 * error + 1e-3 * expected, (mean, expected, error))


class BinTest(unittest.TestCase):
    def test_binned_block_factor_composes(self):
        nc = correlated_rho()
        for n in (2, 3, 4):
            binned = nc.bin(n)
            self.assertEqual(binned.rho.shape[0] % 2, 1)
            for m in (1, 2, 3, 5):
                with self.subTest(n=n, m=m):
                    self.assertAlmostEqual(
                        binned.block_factor(m) * nc.block_factor(n), nc.block_factor(n * m), places=10
                    )
        self.assertTrue(np.array_equal(nc.bin(1).rho, nc.rho))

    def test_binned_rho_matches_monte_carlo(self):
        nc = correlated_rho()
        binned = nc.bin(3)
        c = binned.half_width
        rng = np.random.default_rng(5)
        samples = []
        for _ in range(8):
            sums = block_sums(gaussian_random_field(nc.rho, 960, rng), 3)
            variance = np.mean(sums ** 2)
            samples.append([
                np.mean(sums[:, :-1] * sums[:, 1:]) / variance,
                np.mean(sums[:-1, :-1] * sums[1:, 1:]) / variance,
            ])
        means, errors = mean_and_error(samples)
        expected = (binned.rho[c, c + 1], binned.rho[c + 1, c + 1])
        for mean, error, value in zip(means, errors, expected):
            self.assertLess(abs(mean - value), 5 * error + 2e-3, (mean, value))


class ResampleBlockModelTest(unittest.TestCase):
    def test_same_grid_is_identity(self):
        nc = correlated_rho()
        same, factor = nc.resample_block(np.eye(2), 1.0)
        self.assertEqual(factor, 1.0)
        self.assertTrue(np.array_equal(same.rho, nc.rho))
        same, factor = nc.resample_block(np.eye(2) * 1.00005, 1.00005)
        self.assertEqual(factor, 1.0)

    def test_integer_block_equals_bin_and_design_factor(self):
        nc = correlated_rho()
        for n in (2, 5, 12):
            out, factor = nc.resample_block(n * np.eye(2), float(n))
            self.assertAlmostEqual(factor, np.sqrt(nc.block_factor(n)) / n, places=12)
            np.testing.assert_allclose(out.rho, nc.bin(n).crop().rho, atol=1e-12)

    def test_axis_swap_transposes(self):
        rho = NoiseCorrelation.white().convolve(gaussian_kernel(3.0, 1.0, half=12))[0]
        swapped, factor = rho.resample_block([[0.0, 1.0], [1.0, 0.0]], 1.0)
        self.assertEqual(factor, 1.0)
        np.testing.assert_allclose(swapped.rho, rho.rho.T, atol=1e-12)

    def test_upsampling_interpolates(self):
        rho = NoiseCorrelation(np.array([[0.0, 0.0, 0.0], [0.4, 1.0, 0.4], [0.0, 0.0, 0.0]]))
        out, factor = rho.resample_block(0.5 * np.eye(2), 0.5)
        self.assertEqual(factor, 1.0)
        c = out.half_width
        self.assertAlmostEqual(out.rho[c, c + 1], 0.7)  # nearest neighbour, phase averaged
        self.assertAlmostEqual(out.rho[c + 1, c], 0.5)  # y lag 0.5 px: half the pairs share a pixel

    def test_resample_jacobian(self):
        def wcs(scale, theta):
            w = WCS(naxis=2)
            w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            c, s = np.cos(np.radians(theta)), np.sin(np.radians(theta))
            w.wcs.cd = scale / 3600 * np.array([[-c, s], [s, c]])
            return w

        matrix = resample_jacobian(wcs(0.505, 0.0), wcs(6.15, 0.0))
        np.testing.assert_allclose(matrix, 6.15 / 0.505 * np.eye(2), rtol=1e-12)


class RegionVarianceTest(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(3)
        rho = NoiseCorrelation.white().convolve(gaussian_kernel(2.0, 0.8, half=6))[0].rho
        rho = rho + 0.01 * np.arange(rho.size).reshape(rho.shape) / rho.size  # not symmetric: checks orientation
        c = rho.shape[0] // 2
        sigma = rng.uniform(0.5, 2.0, (24, 30))
        sigma[10, 12] = np.nan
        mask = np.zeros(sigma.shape, bool)
        mask[5:11, 8:17] = True
        mask[14, 20] = mask[20, 3] = True
        valid = np.argwhere(mask & np.isfinite(sigma))
        brute = 0.0
        for yi, xi in valid:
            for yj, xj in valid:
                dy, dx = yi - yj, xi - xj
                if abs(dy) <= c and abs(dx) <= c:
                    brute += sigma[yi, xi] * sigma[yj, xj] * rho[c + dy, c + dx]
        self.assertAlmostEqual(region_variance(sigma, mask, rho), brute, places=9)
        self.assertAlmostEqual(region_variance(sigma, mask, NoiseCorrelation(rho)), brute, places=9)
        white = region_variance(sigma, mask, NoiseCorrelation.white())
        self.assertAlmostEqual(white, np.nansum(np.where(mask, sigma, np.nan) ** 2), places=10)
        self.assertEqual(region_variance(sigma, np.zeros_like(mask), rho), 0.0)
        single = np.zeros_like(mask)
        single[0, 0] = True
        self.assertAlmostEqual(region_variance(sigma, single, rho), sigma[0, 0] ** 2 * rho[c, c])


class MeasuredCorrelationTest(unittest.TestCase):
    """Sky-measured rho and the empty-aperture check (native correlation of resampled coadds)."""

    @classmethod
    def setUpClass(cls):
        cls.true = NoiseCorrelation.white().convolve(gaussian_kernel(0.9, half=4))[0]
        rng = np.random.default_rng(11)
        field = gaussian_random_field(cls.true.rho, 600, rng)
        cls.field = field / field.std()
        cls.mask = np.ones(cls.field.shape, bool)
        cls.mask[100:220, 300:420] = False  # a "source"
        cls.field[100:220, 300:420] += 1e3

    def test_estimate_recovers_rho_and_ignores_masked_pixels(self):
        measured = estimate_noise_correlation(self.field, self.mask, max_lag=4)
        self.assertEqual(measured.rho.shape, (9, 9))
        c = self.true.half_width
        self.assertGreaterEqual(c, 4)
        np.testing.assert_allclose(measured.rho, self.true.rho[c - 4: c + 5, c - 4: c + 5], atol=0.02)
        np.testing.assert_allclose(measured.rho, measured.rho[::-1, ::-1])
        self.assertAlmostEqual(measured.block_factor(5), self.true.block_factor(5), delta=0.05 * self.true.block_factor(5))

    def test_estimate_white_and_validation(self):
        rng = np.random.default_rng(5)
        measured = estimate_noise_correlation(rng.standard_normal((300, 300)), None, max_lag=2)
        self.assertLess(np.max(np.abs(np.delete(measured.rho.ravel(), 12))), 0.02)
        with self.assertRaises(ValueError):
            estimate_noise_correlation(np.ones((5, 5)), np.zeros((5, 5), bool))
        with self.assertRaises(ValueError):
            estimate_noise_correlation(np.ones((5, 5)), None, max_lag=-1)

    def test_empty_apertures_need_the_correlation(self):
        sigma = np.ones(self.field.shape)
        correlated = empty_aperture_check(self.field, sigma, self.mask, self.true, sizes=(7,), n_apertures=600)
        white = empty_aperture_check(self.field, sigma, self.mask, NoiseCorrelation.white(), sizes=(7,),
                                     n_apertures=600)
        self.assertEqual(correlated[0]["n"], 600)
        self.assertAlmostEqual(correlated[0]["ratio"], 1.0, delta=0.12)
        self.assertGreater(white[0]["ratio"], 1.5 * correlated[0]["ratio"])
        empty = empty_aperture_check(self.field, sigma, np.zeros_like(self.mask), self.true, sizes=(3,))
        self.assertEqual(empty[0]["n"], 0)
        self.assertTrue(np.isnan(empty[0]["ratio"]))


def _swarp_header(nx, ny, scale, theta=0.0):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [170.0, 13.0]
    wcs.wcs.crpix = [(nx + 1) / 2, (ny + 1) / 2]
    c, s = np.cos(np.radians(theta)), np.sin(np.radians(theta))
    wcs.wcs.cd = scale / 3600 * np.array([[-c, s], [s, c]])
    return wcs.to_header()


class _SwarpResampleCases:
    """Real SWarp with the package config (NEAREST, OVERSAMPLING 0), as Register stages it.

    Subclasses set ``FINE``/``COARSE``/``SIZE`` and ``CASES`` =
    ``{name: (kernel or None, input rotation in degrees)}``.
    """

    FINE, COARSE, SIZE = 0.505, 6.15, 2400
    CASES = {}

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2026)
        pad = 32
        white = NoiseCorrelation.white()
        cls.results = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            inputs = tmp / "inputs"
            resample_dir = tmp / "resamp"
            inputs.mkdir()
            resample_dir.mkdir()
            names = []
            for name, (kernel, theta) in cls.CASES.items():
                noise = rng.standard_normal((cls.SIZE + 2 * pad, cls.SIZE + 2 * pad))
                if kernel is not None:
                    nc, vf0 = white.convolve(kernel)
                    data = signal.fftconvolve(noise, kernel, mode="valid")[: cls.SIZE, : cls.SIZE]
                    sigma = np.sqrt(np.sum(kernel ** 2) * vf0)  # conv(sigma^2, k^2) * vf0
                else:
                    nc = white
                    data = noise[pad:-pad, pad:-pad]
                    sigma = 1.0
                header = _swarp_header(cls.SIZE, cls.SIZE, cls.FINE, theta)
                fits.writeto(inputs / f"{name}.fits", data.astype(np.float32), header)
                fits.writeto(inputs / f"{name}_err.fits", np.full(data.shape, sigma, np.float32), header)
                names += [f"inputs/{name}.fits", f"inputs/{name}_err.fits"]
                cls.results[name] = {"nc": nc, "input_header": header}
            ref_size = int(cls.SIZE * cls.FINE / cls.COARSE * 1.5)
            fits.writeto(inputs / "ref.fits", np.zeros((ref_size, ref_size), np.float32),
                         _swarp_header(ref_size, ref_size, cls.COARSE))
            names.append("inputs/ref.fits")
            manifest = tmp / "inputs.txt"
            manifest.write_text("\n".join(names) + "\n")
            config = resources.files("Spec7DT.reference.configs").joinpath("default.swarp")
            with resources.as_file(config) as config_path:
                command = [
                    SWARP, f"@{manifest}", "-c", str(config_path),
                    "-IMAGEOUT_NAME", str(tmp / "coadd.fits"), "-RESAMPLE_DIR", str(resample_dir),
                    "-NTHREADS", "2", "-VERBOSE_TYPE", "QUIET",
                ]
                subprocess.run(command, cwd=tmp, check=True, capture_output=True, timeout=300)
            for name, result in cls.results.items():
                result["data"] = fits.getdata(resample_dir / f"{name}.resamp.fits").astype(np.float64)
                result["error"] = fits.getdata(resample_dir / f"{name}_err.resamp.fits").astype(np.float64)
                result["output_header"] = fits.getheader(resample_dir / f"{name}.resamp.fits")

    def _check(self, name):
        result = self.results[name]
        error = result["error"]
        covered = np.isfinite(error) & (error > 0)
        typical_error = np.median(error[covered])
        interior = covered & (np.abs(error / typical_error - 1.0) < 1e-4)
        interior = ndimage.binary_erosion(interior, iterations=2)
        data = np.where(interior, result["data"], np.nan)
        mean = np.nanmean(data)
        variance = np.nanmean((data - mean) ** 2)
        npix = int(interior.sum())
        self.assertGreater(npix, 20000)

        matrix = resample_jacobian(WCS(result["input_header"]), WCS(result["output_header"]))
        rho_out, factor = result["nc"].resample_block(matrix, self.COARSE / self.FINE)
        c = rho_out.half_width

        def model(dx, dy):
            return rho_out.rho[c + dy, c + dx] if max(abs(dx), abs(dy)) <= c else 0.0

        def empirical(dx, dy):
            a = data[max(0, -dy): data.shape[0] - max(0, dy), max(0, -dx): data.shape[1] - max(0, dx)]
            b = data[max(0, dy):, max(0, dx):][: a.shape[0], : a.shape[1]]
            return np.nanmean((a - mean) * (b - mean)) / variance

        # Gaussian-field standard errors of the sample std and lag correlations.
        rho_sq = float(np.sum(rho_out.rho ** 2))
        factor_err = factor * np.sqrt(rho_sq / (2.0 * npix))
        rho_err = np.sqrt(rho_sq / npix)
        measured_factor = np.sqrt(variance) / np.median(error[interior])
        self.assertLess(abs(measured_factor - factor), 5 * factor_err + 0.005 * factor,
                        (name, measured_factor, factor))
        for lag in ((1, 0), (0, 1), (1, 1), (1, -1)):
            with self.subTest(case=name, lag=lag):
                self.assertLess(abs(empirical(*lag) - model(*lag)), 5 * rho_err + 0.01,
                                (name, lag, empirical(*lag), model(*lag)))
        return measured_factor, factor, rho_out


@unittest.skipUnless(SWARP, "SWarp executable is not installed")
class ResampleBlockSwarpTest(_SwarpResampleCases, unittest.TestCase):
    """0.505" -> 6.15" (block 12.18, sub-sample spacing >= 1)."""

    CASES = {
        "white": (None, 0.0),
        "broad": (gaussian_kernel(5.0, half=32), 0.0),
        "rotated": (gaussian_kernel(7.0, 2.0, half=32), 25.0),
    }

    def test_white_noise(self):
        measured, factor, rho_out = self._check("white")
        self.assertAlmostEqual(factor, 1.0 / 12.0, places=12)  # 12x12 distinct input pixels averaged
        self.assertTrue(rho_out.is_white)

    def test_broad_gaussian_correlated_noise(self):
        measured, factor, rho_out = self._check("broad")
        self.assertGreater(rho_out.rho[rho_out.half_width, rho_out.half_width + 1], 0.2)

    def test_rotated_anisotropic_noise_fixes_axis_convention(self):
        measured, factor, rho_out = self._check("rotated")
        c = rho_out.half_width
        self.assertGreater(abs(rho_out.rho[c, c + 1] - rho_out.rho[c + 1, c]), 0.1)


@unittest.skipUnless(SWARP, "SWarp executable is not installed")
class ResampleBlockSwarpFractionalTest(_SwarpResampleCases, unittest.TestCase):
    """Block 2.7 (N = 3 > block: sub-sample spacing 0.9 < 1) on white noise.

    Regression: the bilinear tent must decay to zero one pixel beyond the
    stored lags; a white [[1]] otherwise acts as a delta (factor 1/3, white).
    """

    FINE, COARSE, SIZE = 1.0, 2.7, 1500
    CASES = {"white": (None, 0.0), "white_rot30": (None, 30.0)}

    def test_white_noise_fractional_block(self):
        measured, factor, rho_out = self._check("white")
        self.assertGreater(factor, 0.37)  # 0.3333 before the fix; SWarp gives ~0.379
        self.assertFalse(rho_out.is_white)

    def test_white_noise_fractional_block_rotated(self):
        measured, factor, rho_out = self._check("white_rot30")
        self.assertGreater(factor, 0.37)


@unittest.skipUnless(SWARP, "SWarp executable is not installed")
class ResampleBlockSwarpSameScaleRotationTest(_SwarpResampleCases, unittest.TestCase):
    """Same pixel scale, grid rotated 45 deg (N = 1): neighbours share input pixels."""

    FINE, COARSE, SIZE = 1.0, 1.0, 1200
    CASES = {"white_rot45": (None, 45.0)}

    def test_white_noise_rotated_same_scale(self):
        measured, factor, rho_out = self._check("white_rot45")
        self.assertEqual(factor, 1.0)
        c = rho_out.half_width
        self.assertGreaterEqual(c, 1)
        self.assertGreater(rho_out.rho[c, c + 1], 0.05)
        self.assertGreater(rho_out.block_factor(4), 1.1)  # 1.0 before the fix


class CalibrationFloorTest(unittest.TestCase):
    def setUp(self):
        calibration_module._WARNED.clear()

    def test_default_table_case_insensitive(self):
        cases = [
            ("GALEX", "FUV", 0.045), ("galex", "nuv", 0.027),
            ("SDSS", "u", 0.013), ("sloan", "i", 0.007),
            ("2MASS", "J", 0.017), ("2mass", "K", 0.019), ("2MASS", "ks", 0.019),
            ("WISE", "W1", 0.029), ("wise", "w4", 0.056),
            ("Spitzer", "ch1", 0.03), ("IRAC", "ch4", 0.03), ("irac", "3.6um", 0.03),
            ("MIPS", "24mu", 0.05), ("Spitzer", "70mu", 0.10), ("mips", "160", 0.12), ("Spitzer", "24um", 0.05),
        ]
        for observatory, band, expected in cases:
            with self.subTest(observatory=observatory, band=band):
                fraction, source = calibration_floor(observatory, band)
                self.assertEqual(fraction, expected)
                self.assertEqual(source, "default:DustPedia")
        self.assertEqual(DEFAULT_CALIBRATION_FLOOR["WISE"]["w3"], 0.046)

    def test_7dt_ezp_rule(self):
        fraction, source = calibration_floor("7DT", "m625", {"EZP_AUTO": 0.024})
        self.assertAlmostEqual(fraction, 1 - 10 ** (-0.4 * 0.024))
        self.assertEqual(source, "7DT:EZP_AUTO")
        self.assertEqual(calibration_floor("7dt", "m800", {"EZP_AUTO": 0.010}), (0.01, "7DT:minimum"))
        self.assertEqual(calibration_floor("7DT", "m400", {"EZP_AUTO": 0.005}), (0.015, "7DT:minimum"))
        self.assertEqual(calibration_floor("7DT", "m425", {"EZP_AUTO": 0.005}), (0.01, "7DT:minimum"))
        self.assertEqual(calibration_floor("7DT", "u", {"EZP_AUTO": 0.005}), (0.015, "7DT:minimum"))
        fraction, source = calibration_floor("7DT", "m400", {"EZP_AUTO": 0.03})
        self.assertAlmostEqual(fraction, 1 - 10 ** (-0.4 * 0.03))

    def test_7dt_missing_ezp_warns_once(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(calibration_floor("7DT", "m500"), (0.01, "7DT:minimum"))
            self.assertEqual(calibration_floor("7DT", "m500", fits.Header()), (0.01, "7DT:minimum"))
        self.assertEqual(len([w for w in caught if "EZP_AUTO" in str(w.message)]), 1)

    @unittest.skipUnless(REAL_7DT_M400.is_file(), "real 7DT frame not available")
    def test_real_7dt_header(self):
        header = fits.getheader(REAL_7DT_M400)
        fraction, source = calibration_floor("7DT", header["FILTER"], header)
        self.assertAlmostEqual(fraction, max(1 - 10 ** (-0.4 * float(header["EZP_AUTO"])), 0.015))

    def test_overrides(self):
        overrides = {"wise": 0.05, "SDSS": {"G": 0.02}, "7DT": {"m400": 0.03}}
        self.assertEqual(calibration_floor("WISE", "w2", overrides=overrides), (0.05, "override"))
        self.assertEqual(calibration_floor("sdss", "g", overrides=overrides), (0.02, "override"))
        self.assertEqual(calibration_floor("SDSS", "r", overrides=overrides), (0.008, "default:DustPedia"))
        self.assertEqual(calibration_floor("7DT", "m400", {"EZP_AUTO": 0.1}, overrides), (0.03, "override"))
        config = ErrorModelConfig(calibration_floor={"MIPS": {"24": 0.07}}, use_default_calibration_floor=False)
        self.assertEqual(calibration_floor("Spitzer", "24mu", overrides=config), (0.07, "override"))
        self.assertEqual(calibration_floor("Spitzer", "ch1", overrides=config), (0.0, "disabled"))
        self.assertEqual(calibration_floor("GALEX", "FUV", use_defaults=False), (0.0, "disabled"))
        with self.assertRaises(ValueError):
            calibration_floor("WISE", "w1", overrides={"WISE": 1.5})

    def test_unknown_band_warns_once(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):
                self.assertEqual(calibration_floor("PS1", "g"), (0.0, "unknown"))
                self.assertEqual(calibration_floor("WISE", "w5"), (0.0, "unknown"))
        messages = [str(w.message) for w in caught]
        self.assertEqual(len(messages), 2, messages)


if __name__ == "__main__":
    unittest.main()
