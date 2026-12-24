import tempfile
import unittest
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from Spec7DT.core import CatalogFrame
from Spec7DT.handlers.filter_handler import Filters
from Spec7DT.sed_drill import SedDrillSession
from Spec7DT.utils.file_handler import GalaxyImageSet


def _header(offset=0.0):
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CRPIX1"] = 1.0
    header["CRPIX2"] = 1.0
    header["CRVAL1"] = 10.0 + offset
    header["CRVAL2"] = 20.0
    header["CDELT1"] = -1.0 / 3600.0
    header["CDELT2"] = 1.0 / 3600.0
    header["BUNIT"] = "mJy"
    return header


class TestSedDrillSession(unittest.TestCase):
    galaxy = "TESTGAL"

    @classmethod
    def setUpClass(cls):
        Filters.add_custom("TEST.blue", [3900, 4000, 4100], [0, 1, 0], announce=False)
        Filters.add_custom("TEST.red", [6900, 7000, 7100], [0, 1, 0], announce=False)

    def make_image_set(self, *, mismatch_wcs=False, mismatch_shape=False):
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        blue = np.array([[1.0, 2.0, -99.0], [4.0, 5.0, np.nan]], dtype=float)
        red = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=float)
        if mismatch_shape:
            red = red[:, :2]
        image_set.add_array(
            blue,
            _header(),
            galaxy_name=self.galaxy,
            observatory="TEST",
            band="blue",
            error=np.full(blue.shape, 0.1),
            ensure_filter=False,
        )
        image_set.add_array(
            red,
            _header(offset=0.01 if mismatch_wcs else 0.0),
            galaxy_name=self.galaxy,
            observatory="TEST",
            band="red",
            error=np.full(red.shape, 0.2),
            ensure_filter=False,
        )
        return image_set

    def test_orders_filters_and_extracts_pixel_values(self):
        session = self.make_image_set().sed_drill(self.galaxy)

        self.assertEqual([band.band for band in session.bands], ["blue", "red"])
        selection = session.select_pixel(1.2, 0.8)
        self.assertEqual((selection.x, selection.y, selection.flat_index), (1, 1, 4))
        self.assertIsNotNone(selection.ra_deg)

        spectrum = session.spectrum_for_selection(selection)
        np.testing.assert_allclose(spectrum.flux, [5.0, 50.0])
        np.testing.assert_allclose(spectrum.error, [0.1, 0.2])
        self.assertTrue(spectrum.valid_flux.all())
        self.assertTrue(spectrum.valid_error.all())

    def test_selection_modes_invalid_values_and_ratio(self):
        session = SedDrillSession.from_image_set(self.make_image_set(), self.galaxy)
        first = session.select_pixel(1, 0)
        duplicate = session.select_pixel(1, 0, mode="add")
        self.assertEqual(first, duplicate)
        second = session.select_pixel(0, 1, mode="add")
        self.assertEqual(len(session.selections), 2)

        ratio = session.comparison_spectrum(second, mode="ratio")
        np.testing.assert_allclose(ratio.flux, [2.0, 2.0])
        self.assertTrue(ratio.valid_error.all())
        reference_ratio = session.comparison_spectrum(first, mode="ratio")
        np.testing.assert_allclose(reference_ratio.flux, [1.0, 1.0])
        np.testing.assert_allclose(reference_ratio.error, [0.0, 0.0])

        sentinel = session.select_pixel(2, 0)
        sentinel_spectrum = session.spectrum_for_selection(sentinel)
        self.assertEqual(sentinel_spectrum.flux[0], -99.0)
        self.assertFalse(sentinel_spectrum.valid_flux[0])

        removed = session.remove_selection(sentinel)
        self.assertEqual(removed.selection_id, sentinel.selection_id)
        session.clear_selections()
        self.assertEqual(session.selections, ())

    def test_rejects_misaligned_or_mismatched_inputs(self):
        with self.assertRaisesRegex(ValueError, "WCS misalignment"):
            SedDrillSession.from_image_set(
                self.make_image_set(mismatch_wcs=True), self.galaxy
            )
        permissive = SedDrillSession.from_image_set(
            self.make_image_set(mismatch_wcs=True), self.galaxy, strict_wcs=False
        )
        self.assertEqual(permissive.shape, (2, 3))
        with self.assertRaisesRegex(ValueError, "Image shape mismatch"):
            SedDrillSession.from_image_set(
                self.make_image_set(mismatch_shape=True), self.galaxy
            )

        image_set = self.make_image_set()
        image_set.update_error(np.ones((1, 1)), self.galaxy, "TEST", "red")
        with self.assertRaisesRegex(ValueError, "Error-map shape mismatch"):
            SedDrillSession.from_image_set(image_set, self.galaxy)

    def test_unknown_filter_is_kept_after_known_wavelengths(self):
        image_set = self.make_image_set()
        image_set.add_array(
            np.ones((2, 3)),
            _header(),
            galaxy_name=self.galaxy,
            observatory="TEST",
            band="unknown",
            error=np.ones((2, 3)),
            ensure_filter=False,
        )
        with self.assertWarnsRegex(RuntimeWarning, "unknown wavelength"):
            session = SedDrillSession.from_image_set(image_set, self.galaxy)
        self.assertEqual(session.bands[-1].band, "unknown")
        self.assertIsNone(session.bands[-1].pivot_wavelength)

    def _catalogue_image_set(self):
        image_set = self.make_image_set()
        catalogue = pd.DataFrame({
            "id": [f"{self.galaxy}_0", f"{self.galaxy}_1", f"{self.galaxy}_3"],
            "TEST.blue": [1.0, 2.0, 4.0],
            "TEST.blue_err": [0.1, 0.1, 0.1],
            "TEST.red": [10.0, 20.0, 40.0],
            "TEST.red_err": [0.2, 0.2, 0.2],
            "redshift": [0.01, 0.01, 0.01],
        })
        image_set._set_last_catalog(CatalogFrame(
            data=catalogue,
            catalog_type="ppxf",
            units={"flux": "mJy", "error": "mJy"},
        ))
        return image_set

    def test_fits_catalog_metadata_reconstructs_sparse_maps(self):
        image_set = self._catalogue_image_set()
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "drill.fits"
            image_set.write_catalog(target, include_drill_metadata=True, overwrite=True)
            with fits.open(target) as hdul:
                self.assertIn("DRILLMETA", hdul)
                self.assertIn("DRILLFILTERS", hdul)
            session = SedDrillSession.from_catalog(target)

        self.assertEqual(session.source, "catalog")
        self.assertEqual(session.shape, (2, 3))
        image = session.image_for_band(0)
        self.assertEqual(image[0, 0], 1.0)
        self.assertTrue(np.isnan(image[0, 2]))
        selection = session.select_pixel(0, 1)
        np.testing.assert_allclose(session.spectrum_for_selection(selection).flux, [4.0, 40.0])

    def test_ascii_catalog_metadata_and_legacy_output(self):
        image_set = self._catalogue_image_set()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "drill.ecsv"
            outputs = image_set.write_catalog(
                root,
                include_drill_metadata=True,
                overwrite=True,
            )
            self.assertEqual(len(outputs), 1)
            self.assertTrue(Path(f"{outputs[0]}.spec7dt-drill.json").is_file())
            session = SedDrillSession.from_catalog(outputs[0])
            self.assertEqual(session.galaxy, self.galaxy)

            legacy = Path(tmpdir) / "legacy.fits"
            image_set.write_catalog(legacy, overwrite=True)
            with fits.open(legacy) as hdul:
                self.assertNotIn("DRILLMETA", hdul)
                self.assertNotIn("DRILLFILTERS", hdul)

    @unittest.skipUnless(
        importlib.util.find_spec("panel") is not None,
        "Panel is an optional sed-drill frontend dependency.",
    )
    def test_panel_frontend_builds_fast_dashboard(self):
        module_path = Path(__file__).with_name("sed_drill.py")
        spec = importlib.util.spec_from_file_location("spec7dt_test_sed_drill_panel", module_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            dashboard = module.SedDrillPanel(self.make_image_set(), galaxy=self.galaxy).panel()
        finally:
            sys.modules.pop(spec.name, None)

        self.assertEqual(type(dashboard).__name__, "FastListTemplate")
        self.assertIs(module.SedDrillNotebook, module.SedDrillPanel)


if __name__ == "__main__":
    unittest.main()
