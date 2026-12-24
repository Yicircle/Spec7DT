import gc
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from Spec7DT.handlers.filter_handler import Filters
from Spec7DT.utils.file_generator import inputGenerator
from Spec7DT.utils.file_handler import GalaxyImageSet, ImageQuery


def _cube_header(unit):
    wcs = WCS(naxis=3)
    wcs.wcs.crpix = [2.0, 2.0, 1.0]
    wcs.wcs.cdelt = [-0.001, 0.001, 1.0]
    wcs.wcs.crval = [10.0, 20.0, 1.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN", "WAVE"]
    wcs.wcs.cunit = ["deg", "deg", "um"]
    header = wcs.to_header()
    header["BUNIT"] = unit
    return header


def _write_test_cube(path, *, version="SSDC R7 202607 Table 2", error_shape=None):
    science = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    error_shape = science.shape if error_shape is None else error_shape
    error = np.full(error_shape, 0.25, dtype=np.float32)
    primary_header = fits.Header({"SPCVER": version, "CREATOR": "unit-test"})

    channels = fits.BinTableHDU.from_columns([
        fits.Column(name="DETECTOR", format="I", array=[1, 1]),
        fits.Column(name="SUBCHAN", format="I", array=[1, 2]),
        fits.Column(name="WAVELENGTH", format="E", unit="um", array=[0.753, 0.771]),
        fits.Column(name="WL_MIN", format="E", unit="um", array=[0.743, 0.761]),
        fits.Column(name="WL_MAX", format="E", unit="um", array=[0.762, 0.781]),
        fits.Column(name="R", format="E", array=[42.0, 42.0]),
        fits.Column(name="BANDWIDTH", format="E", unit="um", array=[0.018, 0.019]),
    ], name="SPECTRAL_CHANNELS")
    channels.header["SPCVER"] = version

    fits.HDUList([
        fits.PrimaryHDU(header=primary_header),
        fits.ImageHDU(science, header=_cube_header("MJy/sr"), name="IMAGE"),
        fits.ImageHDU(science, header=_cube_header("mJy/pixel"), name="IMAGE_MJYPIX"),
        fits.ImageHDU(error, header=_cube_header("mJy/pixel"), name="ERROR_MJYPIX"),
        fits.ImageHDU(np.ones(science.shape, dtype=np.int16), name="NHITS"),
        fits.ImageHDU(np.ones((3, 4), dtype=float), name="PIXEL_AREA"),
        channels,
    ]).writeto(path)
    return science


class TestSpherexMosaicImporter(unittest.TestCase):
    def test_imports_cube_as_two_dimensional_bands(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-SPHEREx-MOSAIC.fits"
            science = _write_test_cube(path)
            image_set = ImageQuery.querySpherexCube(path)

        bands = image_set.data["NGC1"]["SPHEREx"]
        self.assertEqual(list(bands), ["m753", "m771"])
        np.testing.assert_array_equal(bands["m753"], science[0])
        np.testing.assert_array_equal(
            image_set.error["NGC1"]["SPHEREx"]["m771"],
            np.full((3, 4), 0.25, dtype=np.float32),
        )
        header = image_set.header["NGC1"]["SPHEREx"]["m753"]
        self.assertEqual(header["NAXIS"], 2)
        self.assertNotIn("CTYPE3", header)
        self.assertNotIn("PS3_0", header)
        self.assertEqual(header["BUNIT"], "mJy")
        self.assertEqual(header["DETECTOR"], 1)
        self.assertEqual(header["SUBCHAN"], 1)
        self.assertEqual(image_set.get_error_source("NGC1", "SPHEREx", "m753"), "file")
        product = image_set.product_metadata["NGC1"]["SPHEREx"]["m753"]
        self.assertEqual(product.product_kind, "coadd")
        self.assertTrue(product.requires_output_effective_psf)
        self.assertEqual(product.plane, 0)
        self.assertEqual(product.provenance["nhits_hdu"], "NHITS")
        other_product = image_set.product_metadata["NGC1"]["SPHEREx"]["m771"]
        self.assertEqual(product.product_group_id, other_product.product_group_id)
        self.assertNotEqual(product.product_id, other_product.product_id)
        self.assertEqual(WCS(header).pixel_n_dim, 2)

        curve = image_set.filter_inst.get_filter(name="m753", facility="SPHEREx")
        self.assertEqual(curve.name, "SPHEREx.m753")
        self.assertGreater(curve.wavelength.min(), 6000.0)
        self.assertEqual(curve.response.min(), 0.0)
        self.assertGreater(curve.response.max(), 0.0)

    def test_imported_bands_feed_existing_catalog_generator(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-SPHEREx-MOSAIC.fits"
            _write_test_cube(path)
            image_set = ImageQuery.querySpherexCube(path)

        resolver = mock.Mock()
        resolver.get_redshift.return_value = 0.01
        catalog = inputGenerator.dataframe_generator(
            image_set,
            "ppxf",
            metadata_resolver=resolver,
        )

        self.assertEqual(len(catalog), 12)
        self.assertIn("SPHEREx.m753", catalog)
        self.assertIn("SPHEREx.m753_err", catalog)
        self.assertIn("SPHEREx.m771", catalog)
        self.assertTrue((catalog["redshift"] == 0.01).all())

    def test_channel_subset_uses_zero_based_indices(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-SPHEREx-MOSAIC.fits"
            science = _write_test_cube(path)
            image_set = ImageQuery.querySpherexCube(path, channels=[1])

        self.assertEqual(list(image_set.data["NGC1"]["SPHEREx"]), ["m771"])
        np.testing.assert_array_equal(
            image_set.data["NGC1"]["SPHEREx"]["m771"], science[1]
        )

    def test_glob_pattern_loads_multiple_cubes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for galaxy in ("NGC1", "NGC2"):
                directory = root / galaxy
                directory.mkdir()
                _write_test_cube(directory / f"{galaxy}-SPHEREx-MOSAIC.fits")

            image_set = ImageQuery.querySpherexCube(
                str(root / "*" / "*-SPHEREx-MOSAIC.fits"),
                channels=[0],
            )

        self.assertEqual(set(image_set.data), {"NGC1", "NGC2"})
        self.assertEqual(list(image_set.data["NGC1"]["SPHEREx"]), ["m753"])
        self.assertEqual(list(image_set.data["NGC2"]["SPHEREx"]), ["m753"])

    def test_glob_pattern_without_matches_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pattern = str(Path(tmpdir) / "*" / "*-SPHEREx-MOSAIC.fits")
            with self.assertRaisesRegex(FileNotFoundError, "matches input pattern"):
                ImageQuery.querySpherexCube(pattern)

    def test_regular_image_loader_rejects_cube_before_pixel_area_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-SPHEREx-MOSAIC.fits"
            _write_test_cube(path)
            image_set = GalaxyImageSet(auto_ensure_filters=False)

            with self.assertRaisesRegex(ValueError, "3-D image cube.*querySpherexCube"):
                image_set.add_image(path)

        self.assertEqual(image_set.data, {})

    def test_rejects_incompatible_calibration_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-SPHEREx-MOSAIC.fits"
            _write_test_cube(path, version="SSDC R8 202701")

            with self.assertRaisesRegex(ValueError, "incompatible.*202607"):
                ImageQuery.querySpherexCube(path)

    def test_rejects_science_error_shape_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-SPHEREx-MOSAIC.fits"
            _write_test_cube(path, error_shape=(2, 2, 4))

            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                ImageQuery.querySpherexCube(path)

    def test_packaged_filter_resolves_without_svo(self):
        Filters._filters.pop("SPHEREx.m790", None)
        with mock.patch.object(
            Filters,
            "_search_svo_filter",
            side_effect=AssertionError("SVO must not be called"),
        ):
            curve = Filters.ensure_filter(
                "m790",
                facility="SPHEREx",
                cache=False,
                allow_svo=True,
            )
        self.assertEqual(curve.name, "SPHEREx.m790")

    def test_real_mosaics_import_all_channels_when_available(self):
        root = Path(__file__).parent
        paths = [
            root / "NGC0628" / "NGC0628-SPHEREx-MOSAIC.fits",
            root / "NGC3627" / "NGC3627-SPHEREx-MOSAIC.fits",
        ]
        if not all(path.is_file() for path in paths):
            self.skipTest("large SPHEREx mosaic fixtures are not available")

        for path in paths:
            with self.subTest(path=path.name):
                image_set = ImageQuery.querySpherexCube(path)
                galaxy = path.name.split("-")[0]
                bands = image_set.data[galaxy]["SPHEREx"]
                self.assertEqual(len(bands), 102)
                self.assertEqual(next(iter(bands)), "m753")
                self.assertEqual(next(reversed(bands)), "m4988")
                self.assertTrue(all(image.shape == (293, 293) for image in bands.values()))
                with fits.open(path, memmap=True) as hdul:
                    np.testing.assert_array_equal(
                        bands["m753"],
                        np.asarray(hdul["IMAGE_MJYPIX"].data[0], dtype=np.float32),
                    )
                    np.testing.assert_array_equal(
                        image_set.error[galaxy]["SPHEREx"]["m4988"],
                        np.asarray(hdul["ERROR_MJYPIX"].data[-1], dtype=np.float32),
                    )
                del image_set
                gc.collect()


if __name__ == "__main__":
    unittest.main()
