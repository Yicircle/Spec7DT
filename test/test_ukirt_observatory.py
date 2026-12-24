import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits

from Spec7DT.utils.file_handler import DuplicateImageError, GalaxyImageSet, Parsers
from Spec7DT.utils.unit import conversion
from Spec7DT.utils.utility import Observatories


class _ImageSet:
    def __init__(self, observatory, image, error):
        self.data = {"NGC1": {observatory: {"J": image}}}
        self.error = {"NGC1": {observatory: {"J": error}}}

    def update_data(self, image_data, galaxy_name, observatory, band):
        self.data[galaxy_name][observatory][band] = image_data

    def update_error(self, error_data, galaxy_name, observatory, band):
        self.error[galaxy_name][observatory][band] = error_data


class TestUkirtObservatoryNormalization(unittest.TestCase):
    def test_observatory_list_uses_only_canonical_name(self):
        observatories = Observatories.get_observatories()

        self.assertIn("UKIRT", observatories)
        self.assertNotIn("WFCAM", observatories)
        self.assertNotIn("UKIDSS", observatories)
        for value in ("UKIRT", "ukirt", "WFCAM", "wfcam", "UKIDSS", "ukidss"):
            self.assertEqual(Observatories.normalize_name(value), "UKIRT")

    def test_filename_aliases_are_parsed_as_ukirt(self):
        for alias in ("UKIRT", "WFCAM", "UKIDSS", "wfcam", "ukidss"):
            with self.subTest(alias=alias):
                result = Parsers._observatory_name_parser(f"NGC1-{alias}-J")
                self.assertEqual(result, "UKIRT")

    def test_all_ukirt_bands_are_parsed(self):
        filter_inst = GalaxyImageSet(auto_ensure_filters=False).filter_inst

        for band in ("Y", "J", "H", "K"):
            with self.subTest(band=band):
                result = Parsers._band_name_parser(
                    f"NGC1-WFCAM-{band}",
                    filter_inst,
                    observatory="UKIRT",
                )
                self.assertEqual(str(result).upper(), band)

    def test_header_aliases_are_parsed_as_ukirt(self):
        for key in Parsers._HEADER_OBSERVATORY_KEYS:
            for alias in ("WFCAM", "UKIDSS"):
                with self.subTest(key=key, alias=alias):
                    result = Parsers._observatory_name_parser(
                        "NGC1-unknown-J",
                        header={key: alias},
                    )
                    self.assertEqual(result, "UKIRT")

    def test_alias_file_is_stored_under_ukirt(self):
        with TemporaryDirectory() as directory:
            filepath = Path(directory) / "NGC1-WFCAM-J.fits"
            fits.PrimaryHDU(np.ones((2, 2), dtype=np.float32)).writeto(filepath)

            image_set = GalaxyImageSet(auto_ensure_filters=False)
            image_set.add_image(filepath)

            self.assertIn("UKIRT", image_set.data["NGC1"])
            self.assertNotIn("WFCAM", image_set.data["NGC1"])
            self.assertIn("J", image_set.data["NGC1"]["UKIRT"])

    def test_aliases_collide_on_the_canonical_key(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            first = directory / "NGC1-WFCAM-J.fits"
            second = directory / "NGC1-UKIDSS-J.fits"
            data = np.ones((2, 2), dtype=np.float32)
            fits.PrimaryHDU(data).writeto(first)
            fits.PrimaryHDU(data).writeto(second)

            image_set = GalaxyImageSet(auto_ensure_filters=False)
            image_set.add_image(first)
            with self.assertRaises(DuplicateImageError):
                image_set.add_image(second)

    def test_unit_converter_accepts_all_aliases(self):
        converter = conversion()
        header = {"MAGZPT": 22.5, "EXP_TIME": 10.0}
        image = np.array([1.0, 10.0, 100.0])
        error = np.array([0.1, 0.2, 0.3])
        magnitude = header["MAGZPT"] - 2.5 * np.log10(image / header["EXP_TIME"])
        expected = 1e3 * np.power(10, magnitude / -2.5) * 1570

        for alias in ("UKIRT", "WFCAM", "UKIDSS"):
            with self.subTest(alias=alias):
                image_set = _ImageSet(alias, image.copy(), error.copy())
                converter.unitConvertor(
                    image,
                    header,
                    error,
                    "NGC1",
                    alias,
                    "J",
                    image_set,
                )
                np.testing.assert_allclose(
                    image_set.data["NGC1"][alias]["J"],
                    expected,
                    rtol=1e-6,
                )

    def test_legacy_viewout_parser_returns_canonical_name(self):
        from viewOut.src.utility import Parsers as ViewOutParsers

        self.assertEqual(ViewOutParsers._observatory_name_parser("UKIRT.J"), "UKIRT")
        self.assertEqual(ViewOutParsers._observatory_name_parser("WFCAM.J"), "UKIRT")
        self.assertEqual(ViewOutParsers._observatory_name_parser("UKIDSS.J"), "UKIRT")


if __name__ == "__main__":
    unittest.main()
