"""Pixel noise correlation carried through convolution, registration, binning and checkpoints.

Design contract 0.17 section 2 ("Pipeline hooks" and storage).  The Monte-Carlo
tests draw Gaussian random fields with a known rho and compare the propagated
binned error with the measured scatter.  The SPHEREx rho is DR1 NOISE_CORR plane
50 when the real cube is available (SPEC7DT_TEST_DATA), else a comparable
synthetic correlation.
"""

import os
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from Spec7DT.division.binning import Bin, noise_correlation_keys
from Spec7DT.noise import NoiseCorrelation, resample_jacobian
from Spec7DT.reduction.PSF import PSFConvolutionConfig, PointSpreadFunction
from Spec7DT.reduction.PSF_safe import PSFMatchResult, SafePointSpreadFunction, _validate_psf
from Spec7DT.reduction.registration import Register, _ImageTarget, _RegisteredTarget
from Spec7DT.utils.checkpoint import CheckpointManager
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils.pipeline import ImageProcessingPipeline
from Spec7DT.utils.spherex_cube import NOISE_CORRELATION_BLOCK_SIZES, SpherexMosaicImporter

from test_spherex_cube_psfcommon import PLANES, _noise_corr, write_psfcommon_cube

TEST_DATA = Path(os.environ.get("SPEC7DT_TEST_DATA", Path(__file__).resolve().parent))
REAL_DR1 = TEST_DATA / "NGC3627" / "NGC3627-DR1-SPHEREx-MOSAIC-PSFCOMMON.fits"
GALAXY = "NGC9999"


def gaussian_kernel(sigma, half=None):
    half = int(np.ceil(4 * sigma)) if half is None else half
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return (kernel / kernel.sum()).astype(np.float32)


_DR1_RHO = None


def dr1_rho():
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


def tan_header(scale_arcsec, shape, *, crpix=None, rotation_deg=0.0):
    wcs = WCS(naxis=2)
    ny, nx = shape
    wcs.wcs.crpix = [(nx + 1) / 2.0, (ny + 1) / 2.0] if crpix is None else list(crpix)
    theta = np.deg2rad(rotation_deg)
    scale = scale_arcsec / 3600.0
    wcs.wcs.cd = scale * np.array(
        [[-np.cos(theta), np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    wcs.wcs.crval = [170.0, 13.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["NAXIS"] = 2
    header["NAXIS1"] = nx
    header["NAXIS2"] = ny
    return header


def new_image_set(data, header, error, *, observatory="TEST", band="b", rho=None):
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set.add_array(
        data, header, galaxy_name=GALAXY, observatory=observatory, band=band,
        error=error, ensure_filter=False,
    )
    if rho is not None:
        image_set.set_noise_correlation(GALAXY, observatory, band, rho)
        rho.write_header(image_set.header[GALAXY][observatory][band], None)
    return image_set


def band_state(image_set, observatory="TEST", band="b"):
    return (
        image_set.data[GALAXY][observatory][band],
        image_set.error[GALAXY][observatory][band],
        image_set.header[GALAXY][observatory][band],
    )


def ncorr_cards(header):
    return {key: header[key] for key in header if str(key).startswith("NCORR")}


def safe_convolve(image_set, kernel, scale, observatory="TEST", band="b", quiet=True):
    psf = _validate_psf(gaussian_kernel(1.5, half=10), scale, "test", edge_tolerance=1e-4)
    image_set._psf_match = {GALAXY: {observatory: {band: PSFMatchResult(
        psf, psf, kernel, psf, {"ee_max_error": 0.0, "l1_error": 0.0}
    )}}}
    data, error, header = band_state(image_set, observatory, band)
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore")
        SafePointSpreadFunction.convolution(
            data, header, error, GALAXY, observatory, band, image_set
        )


class ConvolveThenBinMonteCarloTests(unittest.TestCase):
    """(a), (b): propagated 3x3 binned errors match the Monte-Carlo scatter."""

    SIZE = 240
    REALISATIONS = 16
    SIGMA = 0.1

    def _run(self, rho, kernel, scale):
        rng = np.random.default_rng(20261125)
        header = tan_header(scale, (self.SIZE, self.SIZE))
        measured, predicted, uncorrelated = [], [], []
        for _ in range(self.REALISATIONS):
            field = gaussian_random_field(
                NoiseCorrelation.white().rho if rho is None else rho.rho, self.SIZE, rng
            )
            image_set = new_image_set(
                (self.SIGMA * field).astype(np.float32),
                header.copy(),
                np.full((self.SIZE, self.SIZE), self.SIGMA, dtype=np.float32),
                rho=rho,
            )
            safe_convolve(image_set, kernel, scale)
            convolved_rho = image_set.get_noise_correlation(GALAXY, "TEST", "b")
            data, error, _ = band_state(image_set)
            Bin.do_binning(3, data, error, GALAXY, "TEST", "b", image_set)
            binned, binned_error, binned_header = band_state(image_set)
            interior = np.isfinite(binned) & np.isfinite(binned_error)
            self.assertGreater(int(interior.sum()), 4000)
            measured.append(float(np.mean(binned[interior].astype(float) ** 2)))
            predicted.append(float(np.mean(binned_error[interior].astype(float) ** 2)))
            # What 0.16 would have reported: no vf0, no block factor.
            uncorrelated.append(
                9 * (self.SIGMA ** 2) * float(np.sum(kernel.astype(float) ** 2))
            )
        self.assertAlmostEqual(binned_header["NCORRAP"], convolved_rho.block_factor(3), places=6)
        mean = np.mean(measured)
        standard_error = np.std(measured, ddof=1) / np.sqrt(len(measured))
        model = np.mean(predicted)
        self.assertLess(abs(mean - model), 4 * standard_error + 0.005 * model, (mean, model, standard_error))
        self.assertGreater(abs(mean - np.mean(uncorrelated)), 10 * standard_error)
        return mean, model

    def test_a_spherex_homogenised_dr1_rho_convolved_and_binned(self):
        self._run(dr1_rho(), gaussian_kernel(1.0, half=4), 6.15)

    def test_b_white_band_convolved_with_gaussian_and_binned(self):
        self._run(None, gaussian_kernel(1.5), 1.0)


class ConvolutionHookTests(unittest.TestCase):
    def setUp(self):
        self.shape = (64, 64)
        self.header = tan_header(1.0, self.shape)
        self.data = np.zeros(self.shape, dtype=np.float32)
        self.error = np.full(self.shape, 0.1, dtype=np.float32)

    def test_safe_white_band_gets_rho_and_cards_and_unchanged_error(self):
        kernel = gaussian_kernel(1.5)
        image_set = new_image_set(self.data, self.header, self.error)
        self.assertFalse(image_set.has_noise_correlation(GALAXY, "TEST", "b"))
        safe_convolve(image_set, kernel, 1.0)
        expected, _ = NoiseCorrelation.white().convolve(kernel)
        stored = image_set.get_noise_correlation(GALAXY, "TEST", "b")
        np.testing.assert_allclose(stored.rho, expected.rho)
        _, error, header = band_state(image_set)
        # White input: the 0.16 propagated error is already exact.
        np.testing.assert_allclose(
            error[20:44, 20:44], 0.1 * np.sqrt(np.sum(kernel.astype(float) ** 2)), rtol=1e-5
        )
        for size in NOISE_CORRELATION_BLOCK_SIZES:
            self.assertAlmostEqual(header[f"NCORRF{size}"], max(expected.block_factor(size), 1.0))
        self.assertAlmostEqual(header["NCORRSC"], 1.0, places=6)
        self.assertAlmostEqual(header["NCORRTOT"], expected.total())

    def test_safe_delta_kernel_leaves_rho_cards_and_error_unchanged(self):
        rho = dr1_rho()
        image_set = new_image_set(self.data, self.header, self.error, rho=rho)
        before = ncorr_cards(image_set.header[GALAXY]["TEST"]["b"])
        safe_convolve(image_set, np.ones((1, 1), dtype=np.float32), 1.0)
        _, error, header = band_state(image_set)
        self.assertIs(image_set.get_noise_correlation(GALAXY, "TEST", "b"), rho)
        self.assertEqual(ncorr_cards(header), before)
        np.testing.assert_array_equal(error, self.error)

    def test_header_only_cards_are_stripped_as_in_016(self):
        header = self.header.copy()
        header["NCORRF3"] = 4.0
        header["NCORRSC"] = 1.0
        image_set = new_image_set(self.data, header, self.error)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            safe_convolve(image_set, gaussian_kernel(1.0), 1.0, quiet=False)
        _, _, new_header = band_state(image_set)
        self.assertEqual(ncorr_cards(new_header), {})
        self.assertFalse(image_set.has_noise_correlation(GALAXY, "TEST", "b"))
        self.assertTrue(any("noise-correlation factors removed" in str(w.message) for w in caught))

    def _legacy_convolve(self, image_set):
        image_set.psf[GALAXY]["TEST"]["b"] = 2.0
        image_set.psf[GALAXY]["TEST"]["ref"] = 4.0
        data, error, header = band_state(image_set)
        PointSpreadFunction.convolution(data, header, error, GALAXY, "TEST", "b", image_set)
        sigma = np.sqrt((4.0 / 2.355) ** 2 - (2.0 / 2.355) ** 2)
        return PointSpreadFunction.gaussian_matching_kernel(
            header, sigma, truncate=PSFConvolutionConfig().kernel_truncate
        )

    def test_legacy_convolution_white_and_correlated(self):
        image_set = new_image_set(self.data, self.header, self.error)
        kernel = self._legacy_convolve(image_set)
        expected, _ = NoiseCorrelation.white().convolve(kernel)
        np.testing.assert_allclose(
            image_set.get_noise_correlation(GALAXY, "TEST", "b").rho, expected.rho
        )
        _, error, header = band_state(image_set)
        k2 = np.sum(kernel.astype(float) ** 2)
        np.testing.assert_allclose(error[20:44, 20:44], 0.1 * np.sqrt(k2), rtol=1e-5)
        self.assertAlmostEqual(header["NCORRF3"], max(expected.block_factor(3), 1.0))

        rho = dr1_rho()
        image_set = new_image_set(self.data, self.header, self.error, rho=rho)
        kernel = self._legacy_convolve(image_set)
        expected, vf0 = rho.convolve(kernel)
        np.testing.assert_allclose(
            image_set.get_noise_correlation(GALAXY, "TEST", "b").rho, expected.rho
        )
        _, error, header = band_state(image_set)
        np.testing.assert_allclose(error[20:44, 20:44], 0.1 * np.sqrt(k2 * vf0), rtol=1e-5)
        self.assertAlmostEqual(header["NCORRTOT"], expected.total())


class RegistrationHookTests(unittest.TestCase):
    """(c): ``Register._apply_registered_targets`` with synthetic registered targets."""

    def setUp(self):
        self.shape = (60, 60)
        self.header = tan_header(1.0, self.shape)
        self.error = np.full(self.shape, 0.1, dtype=np.float32)
        self.rho = NoiseCorrelation.white().convolve(gaussian_kernel(2.0))[0]
        self.image_set = new_image_set(
            np.zeros(self.shape, dtype=np.float32), self.header, self.error, rho=self.rho
        )

    def _apply(self, registered_header, shape, image_set=None, header=None):
        image_set = self.image_set if image_set is None else image_set
        header = image_set.header[GALAXY]["TEST"]["b"] if header is None else header
        target = _ImageTarget(
            GALAXY, "TEST", "b", image_set.data[GALAXY]["TEST"]["b"], header,
            image_set.error[GALAXY]["TEST"]["b"], Path("in-memory.fits"),
        )
        registered = _RegisteredTarget(
            target,
            np.ones(shape, dtype=np.float32),
            registered_header,
            np.full(shape, 0.1, dtype=np.float32),
        )
        Register._apply_registered_targets(image_set, [registered])
        return registered

    def test_same_grid_integer_offset_is_unchanged(self):
        header = self.image_set.header[GALAXY]["TEST"]["b"]
        cards = ncorr_cards(header)
        registered_header = header.copy()
        registered_header["CRPIX1"] = header["CRPIX1"] - 2.0
        registered_header["CRPIX2"] = header["CRPIX2"] - 1.0
        registered = self._apply(registered_header, self.shape)
        self.assertIs(self.image_set.get_noise_correlation(GALAXY, "TEST", "b"), self.rho)
        _, error, new_header = band_state(self.image_set)
        self.assertIs(error, registered.error)
        np.testing.assert_array_equal(error, np.float32(0.1))
        self.assertEqual(ncorr_cards(new_header), cards)
        self.assertNotIn("NCORRRF", new_header)

    def test_integer_downsampling_matches_block_average(self):
        registered_header = tan_header(3.0, (20, 20))
        self._apply(registered_header, (20, 20))
        stored = self.image_set.get_noise_correlation(GALAXY, "TEST", "b")
        expected, factor = self.rho.resample_block(3.0 * np.eye(2), 3.0)
        np.testing.assert_allclose(stored.rho, expected.rho)
        # Integer ratio: exactly the 3x3 block mean of rho.
        binned = self.rho.bin(3)
        np.testing.assert_allclose(
            stored.rho, binned.crop().rho, atol=1e-10
        )
        self.assertAlmostEqual(factor, np.sqrt(self.rho.block_factor(3)) / 3.0)
        _, error, header = band_state(self.image_set)
        np.testing.assert_allclose(error, np.float32(0.1) * np.float32(factor), rtol=1e-6)
        self.assertAlmostEqual(header["NCORRRF"], factor)
        self.assertAlmostEqual(header["NCORRSC"], 3.0, places=6)
        self.assertAlmostEqual(header["NCORRF3"], max(expected.block_factor(3), 1.0))

    def test_rotated_non_integer_downsampling_uses_the_wcs_matrix(self):
        # 2.7 (not 2.5): N = round(ratio) is ill-defined at exactly x.5.
        registered_header = tan_header(2.7, (24, 24), rotation_deg=20.0)
        self._apply(registered_header, (24, 24))
        theta = np.deg2rad(20.0)
        flip = np.diag([-1.0, 1.0])
        rotation = np.array([[-np.cos(theta), np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        matrix = 2.7 * np.linalg.solve(flip, rotation)
        np.testing.assert_allclose(
            Register.output_step_matrix(self.header, registered_header), matrix, atol=1e-6
        )
        expected, factor = self.rho.resample_block(matrix, 2.7)
        np.testing.assert_allclose(
            self.image_set.get_noise_correlation(GALAXY, "TEST", "b").rho, expected.rho, atol=1e-6
        )
        np.testing.assert_allclose(self.image_set.error[GALAXY]["TEST"]["b"], 0.1 * factor, rtol=1e-5)

    def test_white_band_without_stored_rho_is_scaled_by_the_white_factor(self):
        image_set = new_image_set(np.zeros(self.shape, dtype=np.float32), self.header, self.error)
        self._apply(tan_header(3.0, (20, 20)), (20, 20), image_set=image_set)
        np.testing.assert_allclose(image_set.error[GALAXY]["TEST"]["b"], 0.1 / 3.0, rtol=1e-6)
        self.assertTrue(image_set.get_noise_correlation(GALAXY, "TEST", "b").is_white)
        self.assertNotIn("NCORRF3", image_set.header[GALAXY]["TEST"]["b"])

    def test_header_only_cards_get_the_white_factor_and_are_removed(self):
        # Review fix: a band known only from NCORR cards used to keep the raw
        # SWarp error map (N/sqrt(bf) too large vs. white bands of the same run).
        header = self.header.copy()
        header["NCORRF3"] = 4.0
        header["NCORRSC"] = 1.0
        image_set = new_image_set(np.zeros(self.shape, dtype=np.float32), header, self.error)
        registered_header = tan_header(3.0, (20, 20))
        registered_header["NCORRF3"] = 4.0
        registered_header["NCORRSC"] = 1.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._apply(registered_header, (20, 20), image_set=image_set)
        messages = " ".join(str(item.message) for item in caught)
        self.assertIn("white-noise factor", messages)
        self.assertIn("noise-correlation factors removed", messages)
        self.assertFalse(image_set.has_noise_correlation(GALAXY, "TEST", "b"))
        np.testing.assert_allclose(image_set.error[GALAXY]["TEST"]["b"], 0.1 / 3.0, rtol=1e-6)
        new_header = image_set.header[GALAXY]["TEST"]["b"]
        self.assertEqual(noise_correlation_keys(new_header), [])
        self.assertAlmostEqual(new_header["NCORRRF"], 1.0 / 3.0)

    def test_image_sets_without_the_tree_still_register(self):
        class Plain:
            def __init__(self, source):
                self.data, self.error, self.header = (
                    {GALAXY: {"TEST": {"b": tree}}} for tree in band_state(source)
                )

            def update_data(self, value, galaxy, observatory, band):
                self.data[galaxy][observatory][band] = value

            def update_error(self, value, galaxy, observatory, band):
                self.error[galaxy][observatory][band] = value

            def update_header(self, value, galaxy, observatory, band):
                self.header[galaxy][observatory][band] = value

        plain = Plain(new_image_set(np.zeros(self.shape, dtype=np.float32), self.header, self.error))
        self._apply(tan_header(3.0, (20, 20)), (20, 20), image_set=plain)
        np.testing.assert_allclose(plain.error[GALAXY]["TEST"]["b"], 0.1 / 3.0, rtol=1e-6)


class StorageAndCheckpointTests(unittest.TestCase):
    """(d) checkpoint round trip, accessors, append/merge."""

    def test_accessors_append_and_merge(self):
        header = tan_header(1.0, (8, 8))
        one = new_image_set(np.zeros((8, 8), np.float32), header, None, rho=dr1_rho())
        two = new_image_set(np.zeros((8, 8), np.float32), header, None, band="c")
        self.assertTrue(two.get_noise_correlation(GALAXY, "TEST", "c").is_white)
        self.assertFalse(two.has_noise_correlation(GALAXY, "TEST", "c"))
        merged = one.merge(two)
        self.assertIs(merged.get_noise_correlation(GALAXY, "TEST", "b"), dr1_rho())
        self.assertFalse(merged.has_noise_correlation(GALAXY, "TEST", "c"))
        two.append(one)
        self.assertTrue(two.has_noise_correlation(GALAXY, "TEST", "b"))
        two.set_noise_correlation(GALAXY, "TEST", "c", 2.0 * _noise_corr())
        self.assertEqual(two.get_noise_correlation(GALAXY, "TEST", "c").rho[7, 7], 1.0)
        with self.assertRaises(ValueError):
            two.set_noise_correlation(GALAXY, "TEST", "c", np.ones((2, 2)))
        legacy = GalaxyImageSet(auto_ensure_filters=False)
        del legacy._noise_correlation   # unpickled 0.16 instance
        self.assertFalse(legacy.has_noise_correlation(GALAXY, "TEST", "b"))

    def test_checkpoint_round_trip_restores_rho(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = tan_header(1.0, (8, 8))
            rho = NoiseCorrelation.white().convolve(gaussian_kernel(1.2))[0].bin(2)
            image_set = new_image_set(
                np.ones((8, 8), np.float32), header, np.full((8, 8), 0.5, np.float32), rho=rho
            )
            image_set.add_array(
                np.ones((8, 8), np.float32), header, galaxy_name=GALAXY, observatory="TEST",
                band="white", error=None, ensure_filter=False,
            )
            legacy_header = header.copy()
            legacy_header["NCORRF3"] = 3.0
            image_set.add_array(
                np.ones((8, 8), np.float32), legacy_header, galaxy_name=GALAXY,
                observatory="TEST", band="legacy", error=None, ensure_filter=False,
            )
            pipeline = ImageProcessingPipeline(image_set, metadata_resolver=object())

            def add_one(image_set, image_data, galaxy_name, observatory, band):
                image_set.update_data(image_data + 1, galaxy_name, observatory, band)

            pipeline.add_step(add_one, step_name="Add One", step_id="add", mutates=("data",))
            manager = CheckpointManager.create(
                image_set,
                settings={"cat_type": "goyangyi", "pipeline_config": {}},
                step_plan=CheckpointManager.step_plan(pipeline.pipeline_steps),
                checkpoint_dir=tmp,
            )
            pipeline.execute(output_config={"progress": False}, checkpoint_manager=manager)
            science = manager.output_dirs[GALAXY] / "checkpoints" / "01-add" / f"{GALAXY}-TEST-b.fits"
            with fits.open(science) as hdul:
                self.assertEqual([hdu.name for hdu in hdul], ["PRIMARY", "NOISECOR"])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                resumed = CheckpointManager.resume(manager.output_dirs[GALAXY])
            restored = resumed.image_set
            stored = restored.get_noise_correlation(GALAXY, "TEST", "b")
            np.testing.assert_array_equal(stored.rho, rho.rho)
            self.assertEqual(stored.source, rho.source)
            np.testing.assert_allclose(restored.data[GALAXY]["TEST"]["b"], 2.0)
            self.assertFalse(restored.has_noise_correlation(GALAXY, "TEST", "white"))
            self.assertFalse(restored.has_noise_correlation(GALAXY, "TEST", "legacy"))
            messages = [str(item.message) for item in caught]
            self.assertEqual(sum("no NOISECOR HDU" in message for message in messages), 1, messages)
            self.assertTrue(any("TEST/legacy" in message for message in messages))


class SpherexImportStorageTests(unittest.TestCase):
    """(e) homogenised bands store NOISE_CORR; native bands stay white and bit-identical."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def _load(self, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SpherexMosaicImporter().load(path, galaxy_name=GALAXY)

    def test_homogenised_bands_store_noise_corr_and_cards_from_it(self):
        cube = self.root / "NGC9999-SPHEREx-MOSAIC-PSFCOMMON.fits"
        write_psfcommon_cube(cube, dr1=True)
        image_set = self._load(cube)
        expected = NoiseCorrelation.from_map(_noise_corr(), "x")
        for band, header in image_set.header[GALAXY]["SPHEREx"].items():
            stored = image_set.get_noise_correlation(GALAXY, "SPHEREx", band)
            np.testing.assert_array_equal(stored.rho, expected.rho)
            self.assertIn("NOISE_CORR plane", stored.source)
            for size in NOISE_CORRELATION_BLOCK_SIZES:
                self.assertEqual(header[f"NCORRF{size}"], max(stored.block_factor(size), 1.0))
            self.assertEqual(header["NCORRTOT"], stored.total())
            self.assertAlmostEqual(header["NCORRSC"], 6.15, places=6)

    def test_native_bands_have_no_stored_rho_and_are_bit_identical(self):
        native = self.root / "native.fits"
        write_psfcommon_cube(native, mode=None, psfmatch=False, dr1=True)
        image_set = self._load(native)
        cube = fits.getdata(native, "IMAGE_MJYPIX")
        errors = fits.getdata(native, "ERROR_MJYPIX")
        self.assertEqual(len(image_set.data[GALAXY]["SPHEREx"]), PLANES)
        self.assertEqual(image_set._noise_correlation, {})
        for band, product in image_set.product_metadata[GALAXY]["SPHEREx"].items():
            self.assertTrue(image_set.get_noise_correlation(GALAXY, "SPHEREx", band).is_white)
            np.testing.assert_array_equal(image_set.data[GALAXY]["SPHEREx"][band], cube[product.plane])
            np.testing.assert_array_equal(image_set.error[GALAXY]["SPHEREx"][band], errors[product.plane])
            self.assertEqual(noise_correlation_keys(image_set.header[GALAXY]["SPHEREx"][band]), [])

    def test_unusable_noise_corr_plane_falls_back_to_white(self):
        corr = np.full((15, 15), np.nan, dtype=np.float32)
        cube = self.root / "nan.fits"
        write_psfcommon_cube(cube, noise_corr=corr)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            image_set = SpherexMosaicImporter().load(cube, galaxy_name=GALAXY, channels=[0])
        band = next(iter(image_set.data[GALAXY]["SPHEREx"]))
        self.assertTrue(image_set.get_noise_correlation(GALAXY, "SPHEREx", band).is_white)
        self.assertEqual(image_set.header[GALAXY]["SPHEREx"][band]["NCORRF3"], 1.0)
        self.assertTrue(any("treated as uncorrelated" in str(item.message) for item in caught))


if __name__ == "__main__":
    unittest.main()
