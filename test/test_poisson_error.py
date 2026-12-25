import math
import os
import unittest
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

from Spec7DT.noise.config import ErrorModelConfig
from Spec7DT.noise.poisson import (
    add_poisson_term,
    effective_gain,
    frame_exposure,
    poisson_variance,
)
from Spec7DT.reduction.background import (
    BackgroundConfig,
    backgroundSubtraction,
    estimateMissingError,
)
from Spec7DT.utils.file_handler import GalaxyImageSet


TEST_DATA = Path(os.environ.get("SPEC7DT_TEST_DATA", Path(__file__).resolve().parent))
REAL_7DT = TEST_DATA / "NGC3627" / "NGC3627-7DT-m400.fits"


def _header(exptime=3300.0, egain=0.78, combine="MEDIAN"):
    header = fits.Header()
    if exptime is not None:
        header["EXPTIME"] = exptime
    if egain is not None:
        header["EGAIN"] = egain
    if combine is not None:
        header["COMBINET"] = combine
    return header


def _image_set(image, header, observatory="7DT", error=None):
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set._data = {"G1": {observatory: {"B": np.asarray(image, dtype=np.float32).copy()}}}
    image_set._header = {"G1": {observatory: {"B": header}}}
    image_set._error = {"G1": {observatory: {"B": error}}}
    image_set._error_source = {
        "G1": {observatory: {"B": "missing" if error is None else "file"}}
    }
    image_set._files = {"G1": {observatory: {"B": f"/input/G1-{observatory}-B.fits"}}}
    return image_set


def _source_image(shape=(128, 128), sky=200.0, amplitude=400.0, sigma=6.0):
    y, x = np.indices(shape)
    source = amplitude * np.exp(
        -((x - shape[1] / 2) ** 2 + (y - shape[0] / 2) ** 2) / (2.0 * sigma**2)
    )
    return sky, source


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


class FrameRuleTests(unittest.TestCase):
    def test_frame_exposure_rule(self):
        self.assertEqual(frame_exposure(3300.0), (100.0, None))
        self.assertEqual(frame_exposure(1800.0), (100.0, None))
        self.assertEqual(frame_exposure(1860.0), (60.0, None))
        t_frame, warning = frame_exposure(1234.0)
        self.assertEqual(t_frame, 100.0)
        self.assertIn("not a multiple", warning)
        self.assertEqual(frame_exposure(1234.0, override=30.0), (30.0, None))

    def test_frame_counts_and_ambiguous_rule_warns(self):
        expected = {3300.0: (100.0, 33.0), 1800.0: (100.0, 18.0), 1860.0: (60.0, 31.0)}
        for exptime, (t_frame, n_frames) in expected.items():
            # 0.18: the EXPTIME rule always warns when it sets the gain.
            with self.assertWarnsRegex(RuntimeWarning, "EXPTIME rule"):
                gain, n, t, _ = effective_gain(_header(exptime=exptime), "7DT")
            self.assertEqual((t, n), (t_frame, n_frames))
            self.assertAlmostEqual(gain, 2.0 / math.pi * n_frames * 0.78)

        with self.assertWarnsRegex(RuntimeWarning, "not a multiple"):
            gain, n, t, notes = effective_gain(_header(exptime=1234.0), "7DT")
        self.assertEqual(t, 100.0)
        self.assertAlmostEqual(n, 12.34)
        self.assertTrue(any("not a multiple" in note for note in notes))


class EffectiveGainTests(unittest.TestCase):
    @unittest.skipUnless(REAL_7DT.exists(), "real 7DT frame not available")
    def test_real_7dt_header(self):
        header = fits.getheader(REAL_7DT)
        self.assertEqual(str(header["COMBINET"]).strip(), "MEDIAN")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gain, n_frames, t_frame, notes = effective_gain(header, "7DT")
        # NGC3627 m400: EXPTIME 3300 s from 55 FILEnnnn cards, i.e. 60 s frames.
        # The header count wins over the 100 s / 60 s rule (which would give 33).
        self.assertEqual((n_frames, t_frame), (55.0, 60.0))
        self.assertEqual(notes, ("frame count from header FILE cards",))
        self.assertAlmostEqual(gain, 2.0 / math.pi * 55 * float(header["EGAIN"]), places=10)

        stripped = header.copy()
        for key in [k for k in stripped.keys() if k.startswith("FILE") and k[4:].isdigit()]:
            del stripped[key]
        _, n_rule, t_rule, notes = effective_gain(stripped, "7DT")
        self.assertEqual((n_rule, t_rule), (33.0, 100.0))
        self.assertIn("EXPTIME rule", notes[0])

    def test_header_frame_count_precedence(self):
        header = _header(exptime=3300.0)
        for index in range(1, 56):
            header[f"FILE{index:04d}"] = f"frame_{index}_m400_60.fits"
        gain, n, t, _ = effective_gain(header, "7DT")
        self.assertEqual((n, t), (55.0, 60.0))
        self.assertAlmostEqual(gain, 2.0 / math.pi * 55 * 0.78)

        header["NCOMBINE"] = 33
        _, n, t, notes = effective_gain(header, "7DT")
        self.assertEqual((n, t), (33.0, 100.0))
        self.assertIn("NCOMBINE", notes[0])

        config = ErrorModelConfig(frame_exptime={"7DT": 300.0})
        _, n, t, notes = effective_gain(header, "7DT", config)
        self.assertEqual((n, t), (11.0, 300.0))
        self.assertIn("frame_exptime", notes[0])

        _, cards = add_poisson_term(
            np.ones((4, 4), np.float32), np.ones((4, 4), np.float32), header, "7DT"
        )
        self.assertEqual(cards["NFRAMES"][0], 33)
        self.assertIn("NCOMBINE", cards["NFRAMES"][1])

    def test_combine_types(self):
        mean, *_ = effective_gain(_header(combine="AVERAGE"), "7DT")
        weighted, *_ = effective_gain(_header(combine="weighted"), "7DT")
        summed, n_frames, _, _ = effective_gain(_header(combine="SUM"), "7DT")
        self.assertAlmostEqual(mean, 33 * 0.78)
        self.assertAlmostEqual(weighted, 33 * 0.78)
        self.assertEqual((summed, n_frames), (0.78, 33.0))
        with self.assertWarnsRegex(RuntimeWarning, "COMBINET"):
            unknown, *_ = effective_gain(_header(combine=None), "7DT")
        self.assertAlmostEqual(unknown, 2.0 / math.pi * 33 * 0.78)

    def test_missing_header_information(self):
        gain, _, _, notes = effective_gain(_header(egain=None), "7DT")
        self.assertIsNone(gain)
        self.assertIn("EGAIN", notes[-1])
        gain, n_frames, _, notes = effective_gain(_header(exptime=None), "7DT")
        self.assertIsNone(gain)
        self.assertIsNone(n_frames)
        self.assertIn("EXPTIME", notes[-1])

    def test_config_overrides(self):
        config = ErrorModelConfig(frame_exptime={"7dt": 300.0})
        gain, n_frames, t_frame, notes = effective_gain(_header(), "7DT", config)
        self.assertEqual((n_frames, t_frame), (11.0, 300.0))
        self.assertAlmostEqual(gain, 2.0 / math.pi * 11 * 0.78)
        self.assertTrue(any("frame_exptime" in note for note in notes))

        config = {"effective_gain": {"7DT": 12.5}}
        gain, n_frames, _, notes = effective_gain(_header(egain=None), "7DT", config)
        self.assertEqual((gain, n_frames), (12.5, 33.0))
        self.assertTrue(any("effective_gain" in note for note in notes))
        # Overrides are per observatory.
        gain, *_ = effective_gain(_header(egain=None), "WISE", config)
        self.assertIsNone(gain)


class PoissonTermTests(unittest.TestCase):
    def test_variance_formula_and_invalid_pixels(self):
        signal = np.array([[-5.0, 0.0, 10.0], [np.nan, 40.0, 8.0]], dtype=np.float32)
        invalid = np.zeros(signal.shape, dtype=bool)
        invalid[1, 2] = True
        variance = poisson_variance(signal, 4.0, invalid)
        np.testing.assert_allclose(variance, [[0.0, 0.0, 2.5], [0.0, 10.0, 0.0]])

    def test_add_poisson_term_cards_and_disabled_paths(self):
        error = np.full((2, 2), 3.0, dtype=np.float32)
        signal = np.full((2, 2), 16.0, dtype=np.float32)
        header = _header(combine="SUM", egain=1.0)
        combined, cards = add_poisson_term(error, signal, header, "7DT")
        np.testing.assert_allclose(combined, 5.0)
        self.assertEqual(cards["ERRPOIS"][0], True)
        self.assertEqual(cards["GAINEFF"][0], 1.0)
        self.assertEqual(cards["NFRAMES"][0], 33)
        self.assertTrue(all(len(key) <= 8 for key in cards))

        same, cards = add_poisson_term(error, signal, header, "WISE")
        self.assertIs(same, error)
        self.assertEqual(cards, {})
        same, cards = add_poisson_term(error, signal, header, "7DT", {"poisson": False})
        self.assertIs(same, error)
        with self.assertWarnsRegex(RuntimeWarning, "Poisson term skipped"):
            same, cards = add_poisson_term(error, signal, _header(egain=None), "7DT")
        self.assertIs(same, error)
        self.assertEqual(cards, {})
        _, cards = add_poisson_term(error, signal, _header(), "WISE", {"poisson": True})
        self.assertIn("GAINEFF", cards)


class PipelinePoissonTests(unittest.TestCase):
    def test_background_subtraction_adds_source_term_to_sky_variance(self):
        rng = np.random.default_rng(12)
        sky, source = _source_image()
        image = sky + source + rng.normal(0.0, 2.0, source.shape)
        header = _header()
        gain = 2.0 / math.pi * 33 * 0.78

        plain = _subtract(_image_set(image, header.copy()), error_model_config={"poisson": False})
        with_term = _subtract(_image_set(image, header.copy()))

        sky_error = plain.error["G1"]["7DT"]["B"]
        subtracted = with_term.data["G1"]["7DT"]["B"]
        error = with_term.error["G1"]["7DT"]["B"]
        np.testing.assert_array_equal(subtracted, plain.data["G1"]["7DT"]["B"])
        np.testing.assert_allclose(
            error**2,
            sky_error.astype(float) ** 2 + np.maximum(subtracted, 0.0) / gain,
            rtol=1e-5,
        )
        self.assertGreater(error[64, 64], 2.0 * sky_error[64, 64])
        out = with_term.header["G1"]["7DT"]["B"]
        self.assertIs(out["ERRPOIS"], True)
        self.assertAlmostEqual(out["GAINEFF"], gain, places=4)
        self.assertEqual(out["NFRAMES"], 33)
        self.assertEqual(out["BKGMODE"], "CONSTANT")
        self.assertNotIn("ERRPOIS", plain.header["G1"]["7DT"]["B"])

    def test_error_is_calibrated_for_poisson_source(self):
        rng = np.random.default_rng(3)
        gain, sky_rms = 5.0, 1.5
        sky, source = _source_image(sky=0.0, amplitude=2000.0, sigma=10.0)
        truth = sky + source
        image = rng.poisson(truth * gain) / gain + rng.normal(0.0, sky_rms, truth.shape)
        header = _header(combine="SUM", egain=gain)
        image_set = _subtract(_image_set(image, header))

        error = image_set.error["G1"]["7DT"]["B"]
        bright = truth > 200.0
        pull = (image_set.data["G1"]["7DT"]["B"] - truth)[bright] / error[bright]
        self.assertGreater(bright.sum(), 300)
        self.assertAlmostEqual(float(np.std(pull)), 1.0, delta=0.1)

    def test_estimate_missing_error_uses_background_subtracted_signal(self):
        rng = np.random.default_rng(5)
        sky, source = _source_image()
        image = (sky + source + rng.normal(0.0, 2.0, source.shape)).astype(np.float32)
        header = _header(combine="MEAN")
        gain = 33 * 0.78

        def run(**kwargs):
            image_set = _image_set(image, header.copy())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimateMissingError(
                    image_set,
                    image_set.data["G1"]["7DT"]["B"],
                    None,
                    "G1",
                    "7DT",
                    "B",
                    background_config={"mode": "constant", "error_mode": "global_rms"},
                    header=image_set.header["G1"]["7DT"]["B"],
                    **kwargs,
                )
            return image_set

        plain = run(error_model_config={"poisson": False})
        with_term = run()
        np.testing.assert_array_equal(with_term.data["G1"]["7DT"]["B"], image)
        sky_error = plain.error["G1"]["7DT"]["B"].astype(float)
        level = np.median(image[source < 1e-3])
        expected = sky_error**2 + np.maximum(image - level, 0.0) / gain
        np.testing.assert_allclose(
            with_term.error["G1"]["7DT"]["B"] ** 2, expected, rtol=2e-3, atol=0.05
        )
        self.assertEqual(with_term.header["G1"]["7DT"]["B"]["NFRAMES"], 33)

    def test_provided_errors_and_other_observatories_are_unchanged(self):
        sky, source = _source_image(shape=(64, 64))
        image = sky + source
        supplied = np.full(image.shape, 2.5, dtype=np.float32)
        provided = _subtract(_image_set(image, _header(), error=supplied.copy()))
        np.testing.assert_array_equal(provided.error["G1"]["7DT"]["B"], supplied)
        self.assertNotIn("ERRPOIS", provided.header["G1"]["7DT"]["B"])

        rng = np.random.default_rng(8)
        noisy = image + rng.normal(0.0, 2.0, image.shape)
        other = _subtract(_image_set(noisy, _header(), observatory="SDSS"), observatory="SDSS")
        reference = _subtract(
            _image_set(noisy, _header(), observatory="SDSS"),
            observatory="SDSS",
            error_model_config={"poisson": False},
        )
        np.testing.assert_array_equal(
            other.error["G1"]["SDSS"]["B"], reference.error["G1"]["SDSS"]["B"]
        )
        self.assertNotIn("ERRPOIS", other.header["G1"]["SDSS"]["B"])


if __name__ == "__main__":
    unittest.main()
