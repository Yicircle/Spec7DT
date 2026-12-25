"""Native pixel correlation measured from sky (Spec7DT 0.17, 7DT resampled coadds)."""

import os
import unittest
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.signal import fftconvolve

from Spec7DT.noise.config import ErrorModelConfig
from Spec7DT.noise.correlation import (
    NoiseCorrelation,
    empty_aperture_check,
    measure_sky_noise_correlation,
)
from Spec7DT.reduction.background import BackgroundConfig, backgroundSubtraction
from Spec7DT.utils.file_handler import GalaxyImageSet


TEST_DATA = Path(os.environ.get("SPEC7DT_TEST_DATA", Path(__file__).resolve().parent))
REAL_7DT = TEST_DATA / "NGC3627" / "NGC3627-7DT-m400.fits"

KERNEL = np.array([[0.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 0.0]])


def _correlated_field(shape=(1024, 1024), seed=3, sigma=2.0):
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, (shape[0] + 8, shape[1] + 8))
    field = fftconvolve(white, KERNEL, mode="same")[4:-4, 4:-4]
    return sigma * field / np.sqrt(np.sum(KERNEL**2))


def _expected():
    return NoiseCorrelation.white().convolve(KERNEL)[0]


def _galaxy(shape, amplitude=50.0, sigma=60.0):
    y, x = np.indices(shape)
    return amplitude * np.exp(
        -((x - shape[1] / 2) ** 2 + (y - shape[0] / 2) ** 2) / (2.0 * sigma**2)
    )


def _image_set(image, header, observatory="7DT"):
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set._data = {"G1": {observatory: {"B": np.asarray(image, dtype=np.float32).copy()}}}
    image_set._header = {"G1": {observatory: {"B": header}}}
    image_set._error = {"G1": {observatory: {"B": None}}}
    image_set._error_source = {"G1": {observatory: {"B": "missing"}}}
    image_set._files = {"G1": {observatory: {"B": f"/input/G1-{observatory}-B.fits"}}}
    return image_set


def _subtract(image_set, observatory="7DT", **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backgroundSubtraction(
            image_set,
            image_set.data["G1"][observatory]["B"],
            "G1",
            observatory,
            "B",
            header=image_set.header["G1"][observatory]["B"],
            error_data=image_set.error["G1"][observatory]["B"],
            background_config=BackgroundConfig(mode="constant"),
            **kwargs,
        )
    return image_set


def _header():
    header = fits.Header()
    header["EXPTIME"] = 600.0
    header["EGAIN"] = 0.78
    header["COMBINET"] = "MEDIAN"
    return header


class MeasureSkyCorrelationTests(unittest.TestCase):
    def test_recovers_known_correlation_around_a_galaxy_and_gaps(self):
        field = _correlated_field()
        image = field + _galaxy(field.shape)
        invalid = np.zeros(field.shape, dtype=bool)
        invalid[:, :100] = True
        image[invalid] = 0.0
        measured, info = measure_sky_noise_correlation(image, invalid, max_lag=3, tile=256)
        expected = _expected()
        self.assertGreaterEqual(info["tiles"], 4)
        self.assertEqual(measured.rho.shape, (7, 7))
        c = 3
        e = expected.rho.shape[0] // 2
        for dy, dx in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0)):
            self.assertAlmostEqual(measured.rho[c + dy, c + dx], expected.rho[e + dy, e + dx], delta=0.02)
        self.assertAlmostEqual(measured.total(), expected.total(), delta=0.1)

    def test_white_noise_stays_white(self):
        rng = np.random.default_rng(5)
        measured, _ = measure_sky_noise_correlation(rng.normal(0, 1, (512, 512)), max_lag=3)
        self.assertAlmostEqual(measured.total(), 1.0, delta=0.05)

    def test_no_sky_raises(self):
        invalid = np.ones((256, 256), dtype=bool)
        with self.assertRaises(ValueError):
            measure_sky_noise_correlation(np.zeros((256, 256)), invalid)

    def test_measured_rho_passes_empty_aperture_check(self):
        field = _correlated_field(seed=11)
        measured, _ = measure_sky_noise_correlation(field, max_lag=3)
        sigma = np.full(field.shape, np.std(field))
        mask = np.ones(field.shape, dtype=bool)
        white = empty_aperture_check(field, sigma, mask, NoiseCorrelation.white(), sizes=(5, 9))
        good = empty_aperture_check(field, sigma, mask, measured, sizes=(5, 9))
        for row in white:
            self.assertGreater(row["ratio"], 1.3)
        for row in good:
            self.assertAlmostEqual(row["ratio"], 1.0, delta=0.12)


class BackgroundStepCorrelationTests(unittest.TestCase):
    def _image(self, size=768):
        return 100.0 + _correlated_field((size, size), seed=7) + _galaxy((size, size))

    def test_7dt_band_gets_measured_rho_and_cards(self):
        # 0.18: max_lag 20 by default; 512-px tiles keep sum(rho) within a few %.
        image_set = _subtract(_image_set(self._image(1536), _header()))
        self.assertTrue(image_set.has_noise_correlation("G1", "7DT", "B"))
        rho = image_set.get_noise_correlation("G1", "7DT", "B")
        self.assertEqual(rho.rho.shape, (41, 41))
        self.assertAlmostEqual(rho.total(), _expected().total(), delta=0.3)
        header = image_set.header["G1"]["7DT"]["B"]
        self.assertEqual(header["RHOSRC"], "SKY-L20")
        self.assertAlmostEqual(header["NCORRF3"], max(rho.block_factor(3), 1.0))
        self.assertAlmostEqual(header["NCORRTOT"], rho.total())

    def test_max_lag_is_configurable(self):
        image_set = _subtract(
            _image_set(self._image(), _header()),
            error_model_config={"correlation_max_lag": 5},
        )
        self.assertEqual(image_set.get_noise_correlation("G1", "7DT", "B").rho.shape, (11, 11))
        self.assertEqual(image_set.header["G1"]["7DT"]["B"]["RHOSRC"], "SKY-L5")

    def test_disabled_and_other_observatories_stay_white(self):
        off = _subtract(
            _image_set(self._image(), _header()),
            error_model_config={"measure_correlation": False},
        )
        self.assertFalse(off.has_noise_correlation("G1", "7DT", "B"))
        self.assertNotIn("NCORRF3", off.header["G1"]["7DT"]["B"])
        other = _subtract(_image_set(self._image(), _header(), "WISE"), "WISE")
        self.assertFalse(other.has_noise_correlation("G1", "WISE", "B"))

    def test_existing_correlation_is_not_replaced(self):
        header = _header()
        header["NCORRF3"] = 5.0
        cards = _subtract(_image_set(self._image(), header))
        self.assertFalse(cards.has_noise_correlation("G1", "7DT", "B"))
        self.assertEqual(cards.header["G1"]["7DT"]["B"]["NCORRF3"], 5.0)

        stored = _image_set(self._image(), _header())
        product = NoiseCorrelation.from_map(np.array([[0, 0.2, 0], [0.2, 1, 0.2], [0, 0.2, 0]]), "product")
        stored.set_noise_correlation("G1", "7DT", "B", product)
        _subtract(stored)
        self.assertEqual(stored.get_noise_correlation("G1", "7DT", "B").source, "product")

    def test_config_round_trip(self):
        config = ErrorModelConfig(measure_correlation="7DT", correlation_max_lag=4)
        self.assertEqual(config.measure_correlation, ("7DT",))
        self.assertTrue(config.measure_correlation_enabled("7dt"))
        self.assertFalse(config.measure_correlation_enabled("WISE"))
        from dataclasses import asdict

        self.assertEqual(ErrorModelConfig.from_value(asdict(config)), config)
        with self.assertRaises(ValueError):
            ErrorModelConfig(correlation_max_lag=0)


@unittest.skipUnless(REAL_7DT.exists(), "real 7DT frame not available")
class Real7DTCorrelationTests(unittest.TestCase):
    def test_real_m400_is_correlated(self):
        data = fits.getdata(REAL_7DT).astype(np.float64)
        invalid = ~np.isfinite(data) | (data == 0)
        data = data - np.median(data[~invalid])
        measured, info = measure_sky_noise_correlation(data, invalid, max_lag=3)
        self.assertGreaterEqual(info["tiles"], 4)
        c = 3
        # LANCZOS3 signature: positive lag 1, negative lag 2.
        self.assertGreater(measured.rho[c, c + 1], 0.05)
        self.assertLess(measured.rho[c, c + 2], 0.0)
        self.assertGreater(measured.total(), 1.4)
        self.assertLess(measured.total(), 2.2)


if __name__ == "__main__":
    unittest.main()
