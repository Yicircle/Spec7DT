"""ErrorModelConfig.min_snr: resolution, catalogue S/N cut, Total rows and FITS round trip."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.wcs import WCS

from Spec7DT.core import CatalogFrame
from Spec7DT.noise import ErrorModelConfig, NoiseCorrelation, region_variance
from Spec7DT.noise.config import DEFAULT_MIN_SNR
from Spec7DT.utils.file_generator import (
    ERROR_MODEL_KEY,
    TOTAL_COMPLETENESS_KEY,
    add_total_flux_rows,
    catalog_error_model,
    inputGenerator,
    read_catalog_error_model,
)
from Spec7DT.utils.file_handler import GalaxyImageSet

SHAPE = (5, 6)
FUV_FLOOR = 0.045
# Flat indices of the special GALEX.FUV pixels.
PIXEL_A, PIXEL_B, PIXEL_C, PIXEL_D = 8, 9, 14, 15
LOW_SNR_M650 = 20
RHO = np.array([[0.02, 0.10, 0.02], [0.25, 1.0, 0.25], [0.02, 0.10, 0.02]])
OFFLINE = {"use_remote": False, "cache": False, "warn": False}
METADATA = {"G1": {"redshift": 0.001, "distance": 10.0}}


class StaticFilterManager:
    def ensure_filter(self, *args, **kwargs):
        return None

    def get_filter(self, name):
        raise KeyError(name)


def _header():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.crpix = [3.0, 3.0]
    wcs.wcs.cdelt = [-6.15 / 3600, 6.15 / 3600]
    return wcs.to_header()


def make_image_set(*, invalid=True):
    """GALEX.FUV with pixels A-D of the specification; the other bands are bright."""
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set.filter_inst = StaticFilterManager()
    fuv = np.full(SHAPE, 0.5, dtype=np.float32)
    fuv_error = np.full(SHAPE, 0.05, dtype=np.float32)
    fuv.flat[PIXEL_A] = -0.04
    fuv.flat[PIXEL_B] = 0.03
    if invalid:
        fuv.flat[PIXEL_C], fuv_error.flat[PIXEL_C] = 0.0, 999.0
        fuv.flat[PIXEL_D], fuv_error.flat[PIXEL_D] = 0.0, 0.0
    m650 = np.full(SHAPE, 4.0, dtype=np.float32)
    m650.flat[LOW_SNR_M650] = 0.15
    maps = {
        ("GALEX", "FUV"): (fuv, fuv_error),
        ("GALEX", "NUV"): (np.full(SHAPE, 1.0), np.full(SHAPE, 0.05)),
        ("7DT", "m650"): (m650, np.full(SHAPE, 0.1)),
        ("SPHEREx", "D2"): (np.full(SHAPE, 6.0), np.full(SHAPE, 0.2)),
    }
    for (observatory, band), (flux, error) in maps.items():
        image_set.add_array(
            np.asarray(flux, dtype=np.float32),
            _header(),
            galaxy_name="G1",
            observatory=observatory,
            band=band,
            error=np.asarray(error, dtype=np.float32),
            ensure_filter=False,
        )
    image_set.set_noise_correlation(
        "G1", "GALEX", "FUV", NoiseCorrelation.from_map(RHO, "test")
    )
    return image_set


class MinSnrKeyTests(unittest.TestCase):
    def test_malformed_keys(self):
        for key in ("", " ", "GALEX/", "/FUV", ".FUV", "GALEX.", "/", ".", "GALEX/ "):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "invalid key"):
                ErrorModelConfig(min_snr={key: 3})
        with self.assertRaisesRegex(ValueError, "invalid key"):
            ErrorModelConfig(min_snr={"GALEX": {"": 3}})

    def test_unmatched_keys(self):
        config = ErrorModelConfig(min_snr={
            "GALX": 1, "galex/fuv": 2, "GALEX.XUV": 3, "default": 4,
            "7DT": {"m650": 1, "m999": 2, "*": 3}, "SPHEREx/D2": None,
        })
        bands = [("GALEX", "FUV"), ("7DT", "m650"), ("SPHEREx", "D2_1500")]
        self.assertEqual(
            config.unmatched_min_snr_keys(bands), ["GALX", "GALEX.XUV", "7DT/m999", "SPHEREx/D2"]
        )
        self.assertEqual(ErrorModelConfig(min_snr=3).unmatched_min_snr_keys(bands), [])

    def test_unmatched_keys_are_reported_once(self):
        def alerts(setting):
            with mock.patch("Spec7DT.utils.file_generator.emit_alert") as emit:
                raw_catalog(make_image_set(), {"min_snr": setting})
            return [call for call in emit.call_args_list if call.kwargs.get("context") == "min_snr"]

        self.assertEqual(alerts({"GALEX/FUV": None, "default": 2}), [])
        calls = alerts({"GALX": None, "SPHEREx": 3})
        self.assertEqual(len(calls), 1)
        self.assertIn("GALX", calls[0].args[0])
        self.assertNotIn("SPHEREx.", calls[0].args[0].split("Bands:")[0])
        self.assertTrue(calls[0].kwargs["dedupe_key"])


def raw_catalog(image_set, config=None):
    return inputGenerator.dataframe_generator(image_set, "ppxf", error_model_config=config)


class MinSnrResolutionTests(unittest.TestCase):
    def resolve(self, value, observatory="7DT", band="m650"):
        return ErrorModelConfig(min_snr=value).min_snr_for(observatory, band)

    def test_default_is_two(self):
        self.assertEqual(DEFAULT_MIN_SNR, 2.0)
        self.assertEqual(ErrorModelConfig().min_snr, 2.0)
        self.assertEqual(ErrorModelConfig().min_snr_for("GALEX", "FUV"), 2.0)

    def test_scalars(self):
        for value, expected in (
            (2.0, 2.0), (5.0, 5.0), (3, 3.0), (np.float32(1.5), 1.5),
            (None, None), (0.0, None), (-1.0, None), (False, None),
        ):
            with self.subTest(value=value):
                self.assertEqual(self.resolve(value), expected)

    def test_flat_mappings(self):
        config = ErrorModelConfig(min_snr={"GALEX": None})
        self.assertIsNone(config.min_snr_for("GALEX", "FUV"))
        self.assertIsNone(config.min_snr_for("GALEX", "NUV"))
        self.assertEqual(config.min_snr_for("7DT", "m650"), 2.0)
        self.assertEqual(config.min_snr_for("SPHEREx", "D2"), 2.0)

        config = ErrorModelConfig(
            min_snr={"default": 3.0, "GALEX/FUV": None, "GALEX/NUV": 1.5}
        )
        self.assertIsNone(config.min_snr_for("GALEX", "FUV"))
        self.assertEqual(config.min_snr_for("GALEX", "NUV"), 1.5)
        self.assertEqual(config.min_snr_for("7DT", "m650"), 3.0)

        config = ErrorModelConfig(min_snr={"*": None, "7DT": 2.0})
        self.assertIsNone(config.min_snr_for("SPHEREx", "D2"))
        self.assertEqual(config.min_snr_for("7DT", "m650"), 2.0)

    def test_nested_mapping_and_priority(self):
        config = ErrorModelConfig(min_snr={"GALEX": {"FUV": None, "default": 1.0}})
        self.assertIsNone(config.min_snr_for("GALEX", "FUV"))
        self.assertEqual(config.min_snr_for("GALEX", "NUV"), 1.0)
        self.assertEqual(config.min_snr_for("7DT", "m650"), 2.0)
        # A flat band key wins over the nested entry; a nested mapping without a
        # default falls through to the mapping default.
        config = ErrorModelConfig(
            min_snr={"GALEX": {"FUV": 4.0}, "GALEX.FUV": 1.0, "Default": 7.0}
        )
        self.assertEqual(config.min_snr_for("GALEX", "FUV"), 1.0)
        self.assertEqual(config.min_snr_for("GALEX", "NUV"), 7.0)

    def test_names_are_case_insensitive_and_use_aliases(self):
        self.assertIsNone(self.resolve({"galex/fuv": None}, "GALEX", "FUV"))
        self.assertIsNone(self.resolve({"galex.fuv": None}, "GALEX", "FUV"))
        self.assertEqual(self.resolve({" Galex ": {"nuv": 1.5}}, "GALEX", "NUV"), 1.5)
        self.assertEqual(self.resolve({"2MASS/K": 4.0}, "2MASS", "Ks"), 4.0)
        self.assertEqual(self.resolve({"Spitzer/3.6": 4.0}, "Spitzer", "ch1"), 4.0)

    def test_invalid_settings(self):
        for value in (True, {"GALEX": True}, {"GALEX": {"FUV": {"x": 1}}},
                      {"default": {"FUV": 1}}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                ErrorModelConfig(min_snr=value)
        for value in (float("nan"), float("inf"), {"GALEX": math.nan},
                      {"default": 2.0, "*": 3.0}, {"GALEX": {"default": 1.0, "*": 2.0}}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ErrorModelConfig(min_snr=value)

    def test_mapping_is_copied_and_survives_json(self):
        source = {"GALEX": {"FUV": None}}
        config = ErrorModelConfig(min_snr=source)
        source["GALEX"]["FUV"] = 9.0
        self.assertIsNone(config.min_snr_for("GALEX", "FUV"))
        restored = ErrorModelConfig.from_value(
            {"min_snr": json.loads(json.dumps(config.min_snr))}
        )
        self.assertEqual(restored, config)


class MinSnrCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = ErrorModelConfig(min_snr={"GALEX": None})
        cls.frame = raw_catalog(make_image_set(), cls.config)

    def value(self, pixel, column, frame=None):
        frame = self.frame if frame is None else frame
        return float(frame.set_index("id").at[f"G1_{pixel}", column])

    def test_low_and_negative_fluxes_are_kept(self):
        for pixel, flux in ((PIXEL_A, -0.04), (PIXEL_B, 0.03)):
            self.assertAlmostEqual(self.value(pixel, "GALEX.FUV"), flux, places=7)
            np.testing.assert_allclose(
                self.value(pixel, "GALEX.FUV_err"),
                math.hypot(0.05, FUV_FLOOR * flux), rtol=1e-6,
            )

    def test_invalid_pixels_stay_nan(self):
        for pixel in (PIXEL_C, PIXEL_D):
            self.assertTrue(np.isnan(self.value(pixel, "GALEX.FUV")))
            self.assertTrue(np.isnan(self.value(pixel, "GALEX.FUV_err")))
            self.assertEqual(self.value(pixel, "GALEX.NUV"), 1.0)

    def test_other_bands_keep_the_cut(self):
        self.assertTrue(np.isnan(self.value(LOW_SNR_M650, "7DT.m650")))
        self.assertTrue(np.isnan(self.value(LOW_SNR_M650, "7DT.m650_err")))

    def test_default_cuts_galex(self):
        frame = raw_catalog(make_image_set())
        for pixel in (PIXEL_A, PIXEL_B, PIXEL_C, PIXEL_D):
            self.assertTrue(np.isnan(self.value(pixel, "GALEX.FUV", frame)))
        pd.testing.assert_frame_equal(
            frame, raw_catalog(make_image_set(), ErrorModelConfig(min_snr=2.0))
        )

    def test_custom_threshold(self):
        frame = raw_catalog(make_image_set(), ErrorModelConfig(min_snr={"7DT": 50.0}))
        self.assertTrue(frame["7DT.m650"].isna().all())
        self.assertTrue(frame["SPHEREx.D2"].notna().all())


class MinSnrTotalTests(unittest.TestCase):
    def setUp(self):
        self.config = ErrorModelConfig(min_snr={"GALEX": None})

    def test_total_includes_faint_pixels(self):
        image_set = make_image_set(invalid=False)
        frame = raw_catalog(image_set, self.config)
        total_frame = add_total_flux_rows(frame, METADATA, metadata_config=OFFLINE)
        total = total_frame.set_index("id").loc["G1_Total"]
        flux = image_set.data["G1"]["GALEX"]["FUV"].astype(float)
        error = image_set.error["G1"]["GALEX"]["FUV"].astype(float)
        np.testing.assert_allclose(total["GALEX.FUV"], flux.sum(), rtol=1e-6)
        expected = math.hypot(
            math.sqrt(region_variance(error, None, RHO)), FUV_FLOOR * flux.sum()
        )
        np.testing.assert_allclose(total["GALEX.FUV_err"], expected, rtol=1e-6)
        # No own invalid rows, hence no completeness record and no exclusion.
        records = total_frame.attrs.get(TOTAL_COMPLETENESS_KEY, {}).get("G1", {})
        record = records.get("GALEX.FUV", {})
        self.assertEqual(record.get("own_invalid_rows", 0), 0)
        self.assertFalse(record.get("excluded", False))

    def test_default_cut_counts_as_own_invalid_rows(self):
        frame = add_total_flux_rows(raw_catalog(make_image_set(invalid=False)), METADATA, metadata_config=OFFLINE)
        record = frame.attrs[TOTAL_COMPLETENESS_KEY]["G1"]["GALEX.FUV"]
        self.assertEqual(record["own_invalid_rows"], 2)

    def test_error_model_round_trip(self):
        image_set = make_image_set()
        frame = raw_catalog(image_set, self.config)
        model = catalog_error_model(frame)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.fits"
            image_set._set_last_catalog(CatalogFrame(
                data=frame,
                catalog_type="ppxf",
                filter_metadata={ERROR_MODEL_KEY: model},
                units={"flux": "mJy", "error": "mJy"},
            ))
            image_set.write_catalog(
                path, include_total=True, galaxy_metadata=METADATA, metadata_config=OFFLINE
            )
            restored = read_catalog_error_model(path)
            table = Table.read(path, hdu="G1_ERRMODEL")
        self.assertEqual(restored, model)
        bands = restored["galaxies"]["G1"]["bands"]
        self.assertIsNone(bands["GALEX.FUV"]["min_snr"])
        self.assertEqual(bands["7DT.m650"]["min_snr"], 2.0)
        values = {str(row["flux_column"]): float(row["min_snr"]) for row in table}
        self.assertTrue(np.isnan(values["GALEX.NUV"]))
        self.assertEqual(values["SPHEREx.D2"], 2.0)

    def test_model_is_attached_to_the_frame(self):
        frame = raw_catalog(make_image_set(), self.config)
        bands = frame.attrs[ERROR_MODEL_KEY]["galaxies"]["G1"]["bands"]
        self.assertEqual(
            {name: band["min_snr"] for name, band in bands.items()},
            {"GALEX.FUV": None, "GALEX.NUV": None, "7DT.m650": 2.0, "SPHEREx.D2": 2.0},
        )


if __name__ == "__main__":
    unittest.main()
