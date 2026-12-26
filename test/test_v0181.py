"""Spec7DT 0.18.1: SPHEREx filter-name collisions and the Total completeness rule."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

from Spec7DT.handlers.filter_handler import Filters
from Spec7DT.handlers.spherex_response import (
    band_name_for_channel,
    load_spherex_response,
    register_spherex_filter,
)
from Spec7DT.utils.file_generator import (
    TOTAL_COMPLETENESS_KEY,
    _error_model_hdus,
    add_total_flux_rows,
)
from Spec7DT.utils.metadata import GalaxyMetadataConfig


OFFLINE = GalaxyMetadataConfig(use_remote=False, fallback_order=("manual",))


def _caught(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(*args, **kwargs)
    return result, "\n".join(str(item.message) for item in caught)


class _Curve:
    def __init__(self, name, wavelength, response, description="", source_path=None):
        self.name = name
        self.wavelength = np.asarray(wavelength, dtype=float)
        self.response = np.asarray(response, dtype=float)
        self.description = description
        self.source_path = source_path


class _Registry:
    """Minimal Filters-like registry (exact names only)."""

    _filters = {}

    @classmethod
    def get_filter(cls, name=None, facility=None, instrument=None):
        try:
            return cls._filters[name]
        except KeyError:
            raise KeyError(name) from None

    @classmethod
    def add_custom(cls, name, wavelength, response, unit_type="photon", description="", announce=True):
        cls._filters[name] = _Curve(name, wavelength, response, description)


class FilterNameCollisionTests(unittest.TestCase):
    """(a) A same-name curve must not replace a cube channel's IRSA response."""

    def setUp(self):
        _Registry._filters = {}
        self.detector, self.subchannel = 1, 13
        self.name = f"SPHEREx.{band_name_for_channel(self.detector, self.subchannel)}"
        self.wavelength, self.response, _ = load_spherex_response(self.detector, self.subchannel)

    def test_irsa_curve_is_registered_once_and_reused(self):
        first, message = _caught(
            register_spherex_filter, _Registry, detector=self.detector, subchannel=self.subchannel
        )
        second, message2 = _caught(
            register_spherex_filter, _Registry, detector=self.detector, subchannel=self.subchannel
        )
        self.assertIs(first, second)
        self.assertIn("IRSA SPHEREx", first.description)
        self.assertEqual(message + message2, "")

    def test_other_curve_is_replaced_with_an_alert(self):
        pivot = float(np.average(self.wavelength, weights=self.response))
        grid = np.linspace(pivot * 0.97, pivot * 1.03, 60)
        old = _Curve(self.name, grid, np.exp(-0.5 * ((grid - pivot * 1.01) / (pivot * 0.005)) ** 2),
                     "old mosaic curve", source_path="filters/NGC1365/SPHEREx.m1001.dat")
        _Registry._filters[self.name] = old
        replaced = {}
        curve, message = _caught(
            register_spherex_filter, _Registry, detector=self.detector, subchannel=self.subchannel,
            replaced=replaced,
        )
        self.assertIsNot(curve, old)
        self.assertIn("IRSA SPHEREx", curve.description)
        np.testing.assert_allclose(curve.response, self.response)
        self.assertEqual(replaced, {self.name: "filters/NGC1365/SPHEREx.m1001.dat"})
        self.assertIn("already registered with a different curve", message)
        self.assertIn("NGC1365/SPHEREx.m1001.dat", message)

    def test_saved_copy_of_the_irsa_curve_is_kept_silently(self):
        copy = _Curve(self.name, self.wavelength.copy(), self.response.astype(np.float32),
                      "loaded from cigale_spherex_filters")
        _Registry._filters[self.name] = copy
        replaced = {}
        curve, message = _caught(
            register_spherex_filter, _Registry, detector=self.detector, subchannel=self.subchannel,
            replaced=replaced,
        )
        self.assertIs(curve, copy)
        self.assertEqual((message, replaced), ("", {}))

    def test_cube_import_records_the_replaced_curve(self):
        from test_spherex_cube_psfcommon import write_psfcommon_cube
        from Spec7DT.utils.spherex_cube import SpherexMosaicImporter

        band = band_name_for_channel(1, 1)
        name = f"SPHEREx.{band}"
        previous = Filters._filters.get(name)
        wavelength, response, _ = load_spherex_response(1, 1)
        Filters.add_custom(name, wavelength * 1.01, response, description="old mosaic curve",
                           announce=False)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / "NGC9999-SPHEREx-MOSAIC-PSFCOMMON.fits"
                write_psfcommon_cube(path)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    image_set = SpherexMosaicImporter().load(path, galaxy_name="NGC9999", channels=[0])
            messages = "\n".join(str(item.message) for item in caught)
            self.assertIn(f"filter {name} was already registered", messages)
            provenance = image_set.product_metadata["NGC9999"]["SPHEREx"][band].provenance
            self.assertEqual(provenance["filter_curve_replaced"], "old mosaic curve")
            self.assertIn("IRSA SPHEREx", Filters.get_filter(name=name).description)
        finally:
            if previous is None:
                Filters._filters.pop(name, None)
            else:
                Filters._filters[name] = previous


def _completeness_frame(holes, common=(), shape=(12, 12), sigma=0.01):
    """Catalogue of three SPHEREx bands with a Gaussian galaxy; ``holes`` maps a band to NaN rows."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    profile = np.exp(-0.5 * (((yy - 5.5) / 2.0) ** 2 + ((xx - 5.5) / 2.0) ** 2)).ravel()
    bands = {"m1001": 1.0, "m1025": 1.1, "m1050": 1.2}
    data = {"id": [f"G1_{index}" for index in range(ny * nx)]}
    model_bands = {}
    for band, amplitude in bands.items():
        column = f"SPHEREx.{band}"
        flux = amplitude * profile
        flux[list(holes.get(band, ())) + list(common)] = np.nan
        data[column] = flux
        data[f"{column}_err"] = np.where(np.isfinite(flux), sigma, np.nan)
        model_bands[column] = {
            "observatory": "SPHEREx", "band": band, "error_column": f"{column}_err",
            "f_sys_plane": 0.0, "f_sys_group": 0.0, "group": "SPHEREx", "detector": 1,
            "rho": [[1.0]], "rho_total": 1.0, "fraction_source": "test",
        }
    frame = pd.DataFrame(data)
    frame.attrs["spec7dt_error_model"] = {
        "version": 1, "systematic_errors": True, "correlated_totals": True,
        "galaxies": {"G1": {"shape": [ny, nx], "bands": model_bands}},
    }
    return frame, profile


class TotalCompletenessTests(unittest.TestCase):
    """(b) Totals missing more than 1 sigma of light in their own invalid rows are excluded."""

    centre = [5 * 12 + 5, 5 * 12 + 6, 6 * 12 + 5, 6 * 12 + 6]
    corner = [0, 1, 12, 13]
    common = [143]

    def test_bright_hole_is_excluded_faint_hole_is_kept(self):
        frame, profile = _completeness_frame(
            {"m1025": self.centre, "m1050": self.corner}, common=self.common
        )
        result, message = _caught(add_total_flux_rows, frame, metadata_config=OFFLINE)
        total = result.loc[result["id"] == "G1_Total"].iloc[0]
        self.assertEqual(total["SPHEREx.m1025"], -99.0)
        self.assertEqual(total["SPHEREx.m1025_err"], -99.0)
        self.assertAlmostEqual(total["SPHEREx.m1050"], np.nansum(frame["SPHEREx.m1050"]))
        self.assertGreater(total["SPHEREx.m1001"], 0)
        self.assertIn("their Total flux and error are set invalid: SPHEREx.m1025", message)

        records = result.attrs[TOTAL_COMPLETENESS_KEY]["G1"]
        self.assertEqual(set(records), {"SPHEREx.m1025", "SPHEREx.m1050"})
        usable = np.ones(profile.size, bool)
        usable[self.common] = False
        without_corner = usable.copy()
        without_corner[self.corner] = False
        # Mean over the references m1001 (no own holes) and m1050 (corner holes).
        expected = 0.5 * (profile[self.centre].sum() / profile[usable].sum()
                          + profile[self.centre].sum() / profile[without_corner].sum())
        bright = records["SPHEREx.m1025"]
        self.assertTrue(bright["excluded"])
        self.assertAlmostEqual(bright["missing_fraction"], expected, places=6)
        self.assertEqual(bright["own_invalid_rows"], 4)
        self.assertEqual(bright["references"], ["SPHEREx.m1001", "SPHEREx.m1050"])
        faint = records["SPHEREx.m1050"]
        self.assertFalse(faint["excluded"])
        self.assertLess(faint["missing_sigma"], 1.0)

    def test_threshold_none_keeps_every_total(self):
        frame, _ = _completeness_frame({"m1025": self.centre})
        result, message = _caught(
            add_total_flux_rows, frame, metadata_config=OFFLINE, incomplete_total_sigma=None
        )
        total = result.loc[result["id"] == "G1_Total"].iloc[0]
        self.assertAlmostEqual(total["SPHEREx.m1025"], np.nansum(frame["SPHEREx.m1025"]))
        record = result.attrs[TOTAL_COMPLETENESS_KEY]["G1"]["SPHEREx.m1025"]
        self.assertFalse(record["excluded"])
        self.assertGreater(record["missing_sigma"], 1.0)
        self.assertNotIn("set invalid", message)
        with self.assertRaises(ValueError):
            add_total_flux_rows(frame, metadata_config=OFFLINE, incomplete_total_sigma=0)

    def test_common_rows_and_clean_catalogue_need_no_check(self):
        frame, _ = _completeness_frame({}, common=self.common)
        result, message = _caught(
            add_total_flux_rows, frame, {"G1": {"redshift": 0.01, "distance": 10.0}},
            metadata_config=OFFLINE,
        )
        self.assertEqual(result.attrs.get(TOTAL_COMPLETENESS_KEY), {"G1": {}})
        self.assertEqual(message, "")

    def test_no_valid_neighbour_is_reported_and_kept(self):
        # Each neighbour is invalid on one of m1001's own rows (25 % > 2 %).
        frame, _ = _completeness_frame(
            {"m1001": self.centre, "m1025": self.centre[2:3], "m1050": self.centre[3:4]}
        )
        result, message = _caught(add_total_flux_rows, frame, metadata_config=OFFLINE)
        record = result.attrs[TOTAL_COMPLETENESS_KEY]["G1"]["SPHEREx.m1001"]
        self.assertEqual(record["unchecked_reason"], "no valid neighbour")
        self.assertFalse(record["excluded"])
        self.assertIn("no neighbouring band valid there", message)

    def test_errmodel_table_has_the_total_columns(self):
        frame, _ = _completeness_frame({"m1025": self.centre})
        result, _ = _caught(add_total_flux_rows, frame, metadata_config=OFFLINE)
        completeness = result.attrs[TOTAL_COMPLETENESS_KEY]
        filters = {"G1": [("SPHEREx", band, f"SPHEREx.{band}", f"SPHEREx.{band}_err")
                          for band in ("m1001", "m1025", "m1050")]}
        hdus = _error_model_hdus(frame.attrs["spec7dt_error_model"], ["G1"], filters, completeness)
        table = Table(hdus[0].data)
        row = table[list(table["flux_column"]).index("SPHEREx.m1025")]
        self.assertTrue(bool(row["total_excluded"]))
        self.assertEqual(int(row["total_own_invalid"]), 4)
        self.assertEqual(str(row["total_references"]), "SPHEREx.m1001,SPHEREx.m1050")
        other = table[list(table["flux_column"]).index("SPHEREx.m1001")]
        self.assertFalse(bool(other["total_excluded"]))
        self.assertTrue(np.isnan(other["total_missing_sigma"]))
        self.assertEqual(hdus[0].header["EMTOTSIG"], 1.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cat.fits"
            fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path)
            from Spec7DT.utils.file_generator import read_catalog_error_model

            self.assertIn("SPHEREx.m1025", read_catalog_error_model(path)["galaxies"]["G1"]["bands"])


if __name__ == "__main__":
    unittest.main()
