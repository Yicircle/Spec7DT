"""Catalogue error model (Spec7DT 0.17 design section 3)."""

import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from pandas.testing import assert_frame_equal

from Spec7DT.core import CatalogFrame
from Spec7DT.handlers.filter_handler import Filters
from Spec7DT.noise import NoiseCorrelation, calibration
from Spec7DT.psf.models import ImageProductMetadata
from Spec7DT.sed_drill import SedDrillSession
from Spec7DT.utils import file_generator
from Spec7DT.utils.file_generator import (
    ERROR_MODEL_KEY,
    add_total_flux_rows,
    band_error_model,
    concat_catalogs,
    error_components,
    inputGenerator,
    prepare_galaxy_catalogs,
    read_catalog_error_model,
)
from Spec7DT.utils.file_handler import GalaxyImageSet


TEST_DIR = Path(os.environ.get("SPEC7DT_TEST_DATA", Path(__file__).resolve().parent))
REAL_DIR = TEST_DIR / "NGC3627"
REAL_DR1 = REAL_DIR / "NGC3627-DR1-SPHEREx-MOSAIC-PSFCOMMON.fits"
REAL_V4 = REAL_DIR / "NGC3627-SPHEREx-MOSAIC-PSFCOMMON.fits"
REAL_NATIVE = REAL_DIR / "NGC3627-SPHEREx-MOSAIC.fits"
REAL_7DT = REAL_DIR / "NGC3627-7DT-m400.fits"

OFFLINE = {"use_remote": False, "cache": False, "warn": False}
SHAPE = (6, 7)
# Symmetric, physically valid correlation (positive definite).
RHO = np.array([
    [0.02, 0.10, 0.02],
    [0.25, 1.00, 0.25],
    [0.02, 0.10, 0.02],
])
DR1_COMPONENTS = {"PLANE": 0.018, "DICHROIC": 0.0, "PSF": 0.015, "CAL": 0.01}
DR1_SCOPES = {"PLANE": "PLANE", "DICHROIC": "PLANE", "PSF": "DETECTOR", "CAL": "DETECTOR"}
EZP_AUTO = 0.02


class StaticResolver:
    @staticmethod
    def get_redshift(galaxy):
        return 0.01


class StaticFilterManager:
    def get_filter(self, name, facility=None):
        from types import SimpleNamespace

        wavelengths = {"m400": 4000.0, "w1": 34000.0, "A": 9000.0, "D4X": 25000.0, "D2X": 11000.0}
        return SimpleNamespace(pivot_wavelength=wavelengths[name])


def _wcs_header(**cards):
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 1.0
    header["CRPIX2"] = 1.0
    header["CRVAL1"] = 10.0
    header["CRVAL2"] = 20.0
    header["CDELT1"] = -1.0 / 3600.0
    header["CDELT2"] = 1.0 / 3600.0
    header["BUNIT"] = "mJy"
    for key, value in cards.items():
        header[key] = value
    return header


def _maps(seed, scale):
    rng = np.random.default_rng(seed)
    flux = (scale * rng.uniform(0.5, 3.0, SHAPE)).astype(np.float32)
    stat = (0.02 * scale + 0.05 * flux).astype(np.float32)
    return flux, stat


def make_image_set():
    """One galaxy, five bands with known fractions and one correlated band."""
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set.filter_inst = StaticFilterManager()
    specs = {
        ("7DT", "m400"): dict(seed=1, scale=1.0, header=_wcs_header(EZP_AUTO=EZP_AUTO)),
        ("WISE", "w1"): dict(seed=2, scale=2.0, header=_wcs_header()),
        ("OBS", "A"): dict(seed=3, scale=1.5, header=_wcs_header()),
        ("SPHEREx", "D4X"): dict(
            seed=4,
            scale=3.0,
            header=_wcs_header(SPXPSFH=True, DETECTOR=4),
            product=ImageProductMetadata(
                product_kind="coadd",
                facility="SPHEREx",
                detector=4,
                provenance={
                    "psf_homogenized": True,
                    "sys_components": dict(DR1_COMPONENTS),
                    "sys_correlation": dict(DR1_SCOPES),
                },
            ),
        ),
        ("SPHEREx", "D2X"): dict(seed=5, scale=2.5, header=_wcs_header(DETECTOR=2)),
    }
    for (observatory, band), spec in specs.items():
        flux, stat = _maps(spec["seed"], spec["scale"])
        image_set.add_array(
            flux,
            spec["header"],
            galaxy_name="G1",
            observatory=observatory,
            band=band,
            error=stat,
            ensure_filter=False,
            product_metadata=spec.get("product"),
        )
    # A row that fails the flux cut, and a pixel masked by the S/N cut.
    for observatory, band in specs:
        image_set.data["G1"][observatory][band][0, 0] = -1.0
        image_set.data["G1"][observatory][band][0, 1] = -1.0
    image_set.error["G1"]["OBS"]["A"][2, 3] = 10.0
    image_set.set_noise_correlation("G1", "SPHEREx", "D4X", NoiseCorrelation.from_map(RHO, "test"))
    return image_set


def expected_fractions():
    floor_7dt = 1.0 - 10.0 ** (-0.4 * EZP_AUTO)
    return {
        "7DT.m400": (0.0, floor_7dt, "7DT"),
        "WISE.w1": (0.0, 0.029, "WISE"),
        "OBS.A": (0.0, 0.0, "OBS"),
        "SPHEREx.D4X": (0.018, float(np.hypot(0.015, 0.01)), "SPHEREx:D4"),
        "SPHEREx.D2X": (0.0, 0.03, "SPHEREx:D2"),
    }


def legacy_016_dataframe(image_set):
    """The 0.16 pixel catalogue (one galaxy, native column names)."""
    data = {}
    for observatory, bands in image_set.data["G1"].items():
        for band, values in bands.items():
            data[f"{observatory}.{band}"] = np.asarray(values).flatten()
            data[f"{observatory}.{band}_err"] = np.asarray(
                image_set.error["G1"][observatory][band]
            ).flatten()
    frame = pd.DataFrame({"id": [f"G1_{i}" for i in range(SHAPE[0] * SHAPE[1])], **data})
    for column in data:
        frame[column] = frame[column].astype("float32")
    flux_columns = [column for column in data if not column.endswith("_err")]
    cut = (frame[flux_columns] > 0).sum(axis=1) >= len(flux_columns) / 2
    frame = frame.loc[cut].copy()
    for column in flux_columns:
        mask = frame[f"{column}_err"] > 0.5 * frame[column]
        frame.loc[mask, [column, f"{column}_err"]] = np.nan
    frame = frame.reset_index(drop=True).astype({"id": "str"})
    frame["redshift"] = 0.01
    return frame


def brute_force_variance(sigma, rows, rho):
    """sum_ij s_i s_j rho(i - j) over the listed (y, x) pixels."""
    centre = rho.shape[0] // 2
    total = 0.0
    for yi, xi in rows:
        for yj, xj in rows:
            dy, dx = yi - yj, xi - xj
            if abs(dy) <= centre and abs(dx) <= centre:
                total += sigma[yi, xi] * sigma[yj, xj] * rho[centre + dy, centre + dx]
    return total


class ErrorModelTestCase(unittest.TestCase):
    def setUp(self):
        calibration._WARNED.clear()
        self._warnings = warnings.catch_warnings()
        self._warnings.__enter__()
        warnings.simplefilter("ignore")

    def tearDown(self):
        self._warnings.__exit__(None, None, None)
        plt.close("all")

    def catalogue(self, cat_type="ppxf", config=None, image_set=None):
        image_set = image_set or make_image_set()
        frame = inputGenerator.dataframe_generator(
            image_set, cat_type, metadata_resolver=StaticResolver(), error_model_config=config
        )
        return image_set, frame


class BandFractionTests(ErrorModelTestCase):
    def test_band_fractions_groups_and_rho(self):
        image_set = make_image_set()
        for column, (f_plane, f_group, group) in expected_fractions().items():
            observatory, band = column.split(".")
            model = band_error_model(image_set, "G1", observatory, band)
            self.assertAlmostEqual(model["f_sys_plane"], f_plane, places=12, msg=column)
            self.assertAlmostEqual(model["f_sys_group"], f_group, places=12, msg=column)
            self.assertEqual(model["group"], group)
        spherex = band_error_model(image_set, "G1", "SPHEREx", "D4X")
        self.assertEqual(spherex["detector"], 4)
        self.assertEqual(spherex["fraction_source"], "SPHEREx:SYSCORR")
        np.testing.assert_array_equal(spherex["rho"], RHO)
        self.assertAlmostEqual(spherex["rho_total"], RHO.sum())
        native = band_error_model(image_set, "G1", "SPHEREx", "D2X")
        self.assertEqual(native["fraction_source"], "SPHEREx:native-ES-v2.1")
        self.assertEqual(native["rho"], [[1.0]])
        self.assertEqual(
            band_error_model(image_set, "G1", "7DT", "m400")["fraction_source"], "7DT:EZP_AUTO"
        )

    def test_spherex_header_fallbacks(self):
        """Without product metadata: SYSCORR from SPXSYSCR, v4 components, SYS_FRAC only."""
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        cards = {
            "dr1": dict(SPXPSFH=True, DETECTOR=3, SPXSYSPL=0.018, SPXSYSDI=0.02,
                        SPXSYSPS=0.01, SPXSYSCA=0.01,
                        SPXSYSCR="PLANE:PLANE,DICHROIC:PLANE,PSF:DETECTOR,CAL:PLANE"),
            "v4": dict(SPXPSFH=True, DETECTOR=1, SPXSYSDI=0.035, SPXSYSPS=0.02, SPXSYS=0.0403),
            "fraconly": dict(SPXPSFH=True, DETECTOR=5, SPXSYS=0.025),
        }
        for band, header_cards in cards.items():
            image_set.add_array(np.ones((2, 2)), _wcs_header(**header_cards), galaxy_name="G",
                                observatory="SPHEREx", band=band, error=np.ones((2, 2)),
                                ensure_filter=False)
        dr1 = band_error_model(image_set, "G", "SPHEREx", "dr1")
        self.assertAlmostEqual(dr1["f_sys_plane"], np.sqrt(0.018**2 + 0.02**2 + 0.01**2))
        self.assertAlmostEqual(dr1["f_sys_group"], 0.01)
        self.assertEqual((dr1["group"], dr1["fraction_source"]), ("SPHEREx:D3", "SPHEREx:SYSCORR"))
        v4 = band_error_model(image_set, "G", "SPHEREx", "v4")
        self.assertAlmostEqual(v4["f_sys_plane"], 0.035)
        self.assertAlmostEqual(v4["f_sys_group"], 0.02)
        self.assertEqual(v4["fraction_source"], "SPHEREx:v4-components")
        only = band_error_model(image_set, "G", "SPHEREx", "fraconly")
        self.assertEqual((only["f_sys_plane"], only["f_sys_group"]), (0.0, 0.025))
        self.assertEqual(only["fraction_source"], "SPHEREx:SYS_FRAC")

    def test_overrides_and_disabled_floor(self):
        image_set = make_image_set()
        config = {"calibration_floor": {"WISE": {"w1": 0.05}, "OBS": 0.2}}
        self.assertEqual(band_error_model(image_set, "G1", "WISE", "w1", config)["f_sys_group"], 0.05)
        self.assertEqual(band_error_model(image_set, "G1", "OBS", "A", config)["f_sys_group"], 0.2)
        no_floor = {"use_default_calibration_floor": False}
        self.assertEqual(band_error_model(image_set, "G1", "WISE", "w1", no_floor)["f_sys_group"], 0.0)
        # SPHEREx fractions come from the product, not from the floor table.
        self.assertEqual(
            band_error_model(image_set, "G1", "SPHEREx", "D2X", no_floor)["f_sys_group"], 0.03
        )
        disabled = band_error_model(image_set, "G1", "SPHEREx", "D4X", {"systematic_errors": False})
        self.assertEqual((disabled["f_sys_plane"], disabled["f_sys_group"]), (0.0, 0.0))
        self.assertEqual(disabled["fraction_source"], "disabled")


class PixelCatalogueTests(ErrorModelTestCase):
    def test_pixel_errors_are_stat_and_sys_in_quadrature(self):
        image_set, frame = self.catalogue()
        legacy = legacy_016_dataframe(image_set)
        self.assertEqual(frame["id"].tolist(), legacy["id"].tolist())
        for column, (f_plane, f_group, _) in expected_fractions().items():
            flux = legacy[column].to_numpy(dtype=np.float64)
            stat = legacy[f"{column}_err"].to_numpy(dtype=np.float64)
            expected = np.sqrt(stat**2 + (f_plane**2 + f_group**2) * flux**2).astype(np.float32)
            np.testing.assert_array_equal(frame[column].to_numpy(), legacy[column].to_numpy())
            np.testing.assert_array_equal(frame[f"{column}_err"].to_numpy(), expected)
            self.assertEqual(frame[f"{column}_err"].dtype, np.float32)

    def test_snr_mask_uses_statistical_error(self):
        image_set = make_image_set()
        # stat = 0.45 F passes the S/N cut, but err = hypot(0.45, 0.3) F would not.
        flux = image_set.data["G1"]["OBS"]["A"]
        image_set.error["G1"]["OBS"]["A"][3, 3] = 0.45 * flux[3, 3]
        _, frame = self.catalogue(config={"calibration_floor": {"OBS": 0.3}}, image_set=image_set)
        row = frame.loc[frame["id"] == f"G1_{3 * SHAPE[1] + 3}"].iloc[0]
        self.assertTrue(np.isfinite(row["OBS.A"]))
        self.assertGreater(row["OBS.A_err"], 0.5 * row["OBS.A"])
        masked = frame.loc[frame["id"] == f"G1_{2 * SHAPE[1] + 3}"].iloc[0]
        self.assertTrue(np.isnan(masked["OBS.A"]) and np.isnan(masked["OBS.A_err"]))
        self.assertNotIn("G1_0", frame["id"].tolist())

    def test_metadata_in_attrs(self):
        _, frame = self.catalogue()
        model = frame.attrs[ERROR_MODEL_KEY]
        self.assertEqual(model["version"], 1)
        self.assertTrue(model["systematic_errors"] and model["correlated_totals"])
        galaxy = model["galaxies"]["G1"]
        self.assertEqual(galaxy["shape"], list(SHAPE))
        self.assertEqual(set(galaxy["bands"]), set(expected_fractions()))
        band = galaxy["bands"]["SPHEREx.D4X"]
        self.assertEqual(band["error_column"], "SPHEREx.D4X_err")
        self.assertEqual((band["observatory"], band["band"]), ("SPHEREx", "D4X"))
        self.assertEqual(band["rho"], RHO.tolist())
        json.dumps(model)  # serialisable

    def test_disabled_model_reproduces_016_catalogue(self):
        image_set, frame = self.catalogue(
            config={"systematic_errors": False, "correlated_totals": False}
        )
        assert_frame_equal(frame, legacy_016_dataframe(image_set), check_exact=True)
        with_model = add_total_flux_rows(frame, metadata_config=OFFLINE)
        without = frame.copy()
        without.attrs = {}
        assert_frame_equal(with_model, add_total_flux_rows(without, metadata_config=OFFLINE),
                           check_exact=True)

    def test_catalogue_adapter_names(self):
        image_set = make_image_set()
        _, cigale = self.catalogue("cigale", image_set=image_set)
        bands = cigale.attrs[ERROR_MODEL_KEY]["galaxies"]["G1"]["bands"]
        self.assertIn("wise.W1", bands)
        self.assertEqual(bands["wise.W1"]["error_column"], "wise.W1_err")
        self.assertAlmostEqual(bands["wise.W1"]["f_sys_group"], 0.029)
        _, eazy = self.catalogue("eazy", image_set=make_image_set())
        bands = eazy.attrs[ERROR_MODEL_KEY]["galaxies"]["G1"]["bands"]
        self.assertEqual(bands["F_SPHEREx.D4X"]["error_column"], "E_SPHEREx.D4X")
        stat = legacy_016_dataframe(image_set)["SPHEREx.D4X_err"].to_numpy(dtype=np.float64)
        components = error_components(eazy)
        recovered = components.loc[components["column"] == "F_SPHEREx.D4X", "stat"].to_numpy()
        np.testing.assert_allclose(recovered, stat, rtol=2e-6, equal_nan=True)


class TotalTests(ErrorModelTestCase):
    def test_totals_match_brute_force_and_sys_on_total_flux(self):
        image_set, frame = self.catalogue()
        totals = add_total_flux_rows(frame, metadata_config=OFFLINE)
        total = totals.loc[totals["id"] == "G1_Total"].iloc[0]
        rows = [divmod(int(identifier.split("_")[1]), SHAPE[1]) for identifier in frame["id"]]
        for column, (f_plane, f_group, _) in expected_fractions().items():
            observatory, band = column.split(".")
            sigma = image_set.error["G1"][observatory][band].astype(np.float64)
            flux = frame[column].to_numpy(dtype=np.float64)
            surviving = [pixel for pixel, value in zip(rows, flux) if np.isfinite(value)]
            rho = RHO if column == "SPHEREx.D4X" else np.ones((1, 1))
            stat_total = np.sqrt(brute_force_variance(sigma, surviving, rho))
            flux_total = np.nansum(flux)
            expected = np.hypot(stat_total, np.hypot(f_plane, f_group) * abs(flux_total))
            self.assertAlmostEqual(total[column], flux_total, places=4)
            np.testing.assert_allclose(total[f"{column}_err"], expected, rtol=1e-6, err_msg=column)
        # The correlated band is far from the white quadrature sum.
        white = np.sqrt(np.nansum(
            error_components(frame).query("column == 'SPHEREx.D4X'")["stat"] ** 2
        ))
        self.assertGreater(total["SPHEREx.D4X_err"] ** 2 - (
            np.hypot(0.018, np.hypot(0.015, 0.01)) * total["SPHEREx.D4X"]) ** 2, 1.5 * white**2)

    def test_correlated_totals_flag(self):
        _, frame = self.catalogue(config={"correlated_totals": False})
        total = add_total_flux_rows(frame, metadata_config=OFFLINE).query("id == 'G1_Total'").iloc[0]
        components = error_components(frame).query("column == 'SPHEREx.D4X'")
        stat_total = np.sqrt(np.nansum(components["stat"] ** 2))
        f = np.hypot(0.018, np.hypot(0.015, 0.01))
        np.testing.assert_allclose(
            total["SPHEREx.D4X_err"], np.hypot(stat_total, f * total["SPHEREx.D4X"]), rtol=1e-9
        )

    def test_user_subset_and_pixel_id_validation(self):
        image_set, frame = self.catalogue()
        subset = frame.iloc[::3]
        total = add_total_flux_rows(subset, metadata_config=OFFLINE).query("id == 'G1_Total'").iloc[0]
        sigma = image_set.error["G1"]["SPHEREx"]["D4X"].astype(np.float64)
        flux = subset["SPHEREx.D4X"].to_numpy(dtype=np.float64)
        rows = [divmod(int(identifier.split("_")[1]), SHAPE[1])
                for identifier, value in zip(subset["id"], flux) if np.isfinite(value)]
        f = np.hypot(0.018, np.hypot(0.015, 0.01))
        expected = np.hypot(np.sqrt(brute_force_variance(sigma, rows, RHO)), f * abs(np.nansum(flux)))
        np.testing.assert_allclose(total["SPHEREx.D4X_err"], expected, rtol=1e-6)

        duplicated = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            add_total_flux_rows(duplicated, metadata_config=OFFLINE)
        outside = frame.copy()
        outside.loc[outside.index[0], "id"] = f"G1_{SHAPE[0] * SHAPE[1]}"
        with self.assertRaisesRegex(ValueError, "outside"):
            add_total_flux_rows(outside, metadata_config=OFFLINE)
        # Without correlated bands the IDs are not checked (0.16 behaviour).
        white = frame.copy()
        white.attrs = {ERROR_MODEL_KEY: {**frame.attrs[ERROR_MODEL_KEY], "correlated_totals": False}}
        white = pd.concat([white, white.iloc[:1]], ignore_index=True)
        white.attrs = {ERROR_MODEL_KEY: {**frame.attrs[ERROR_MODEL_KEY], "correlated_totals": False}}
        add_total_flux_rows(white, metadata_config=OFFLINE)

    def test_legacy_eazy_errors_are_summed_in_quadrature(self):
        legacy = pd.DataFrame({
            "id": ["G1_0", "G1_1"],
            "F_OBS.A": [1.0, 2.0],
            "E_OBS.A": [0.3, 0.4],
            "E_count": [1.0, 2.0],  # not an error: no F_count partner
            "redshift": [0.01, 0.01],
        })
        total = add_total_flux_rows(legacy, metadata_config=OFFLINE).query("id == 'G1_Total'").iloc[0]
        self.assertAlmostEqual(total["F_OBS.A"], 3.0)
        self.assertAlmostEqual(total["E_OBS.A"], 0.5)
        self.assertAlmostEqual(total["E_count"], 3.0)

    def test_plot_prepare_and_direct_totals_are_identical(self):
        image_set, frame = self.catalogue()
        model = frame.attrs[ERROR_MODEL_KEY]
        bare = frame.copy()
        bare.attrs = {}
        # The model reaches plot/prepare only through the CatalogFrame metadata.
        catalog = CatalogFrame(
            data=bare,
            catalog_type="ppxf",
            filter_metadata={ERROR_MODEL_KEY: model},
            units={"flux": "mJy", "error": "mJy"},
        )
        image_set._set_last_catalog(catalog)
        metadata = {"G1": {"redshift": 0.01, "distance": 10.0}}

        direct = add_total_flux_rows(frame, metadata, metadata_config=OFFLINE)
        prepared, _ = prepare_galaxy_catalogs(
            image_set, catalog, include_total=True, galaxy_metadata=metadata, metadata_config=OFFLINE
        )
        captured = []
        original = file_generator.add_total_flux_rows

        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            captured.append(result)
            return result

        with mock.patch("Spec7DT.plot.plot.add_total_flux_rows", side_effect=capture), \
                mock.patch("Spec7DT.plot.plot.plt.show"):
            image_set.plot_sed(galaxy="G1", row="total", galaxy_metadata=metadata,
                               metadata_config=OFFLINE)

        columns = [column for column in frame.columns if column not in {"id", "redshift"}]
        expected = direct.query("id == 'G1_Total'")[columns].reset_index(drop=True)
        assert_frame_equal(prepared["G1"].query("id == 'G1_Total'")[columns].reset_index(drop=True),
                           expected, check_exact=True)
        assert_frame_equal(captured[0].query("id == 'G1_Total'")[columns].reset_index(drop=True),
                           expected, check_exact=True)
        legacy_total = add_total_flux_rows(bare, metadata, metadata_config=OFFLINE)
        self.assertNotAlmostEqual(
            legacy_total.query("id == 'G1_Total'")["SPHEREx.D4X_err"].iloc[0],
            expected["SPHEREx.D4X_err"].iloc[0],
        )

    def test_error_components_cover_total_rows(self):
        _, frame = self.catalogue()
        totals = add_total_flux_rows(frame, metadata_config=OFFLINE)
        components = error_components(totals)
        self.assertEqual(
            list(components.columns),
            ["id", "column", "flux", "error", "stat", "sys_plane", "sys_group", "group", "detector"],
        )
        row = components.query("id == 'G1_Total' and column == 'SPHEREx.D4X'").iloc[0]
        np.testing.assert_allclose(
            row["error"] ** 2, row["stat"] ** 2 + row["sys_plane"] ** 2 + row["sys_group"] ** 2,
            rtol=1e-12,
        )
        self.assertAlmostEqual(row["sys_plane"], 0.018 * abs(row["flux"]))
        self.assertEqual((row["group"], row["detector"]), ("SPHEREx:D4", 4))
        with self.assertRaisesRegex(ValueError, "error-model"):
            bare = frame.copy()
            bare.attrs = {}
            error_components(bare)


def _caught(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(*args, **kwargs)
    return result, " | ".join(str(item.message) for item in caught)


class MetadataRobustnessTests(ErrorModelTestCase):
    """Review fixes: lost/mismatched metadata must not silently change totals."""

    def total_err(self, frame, column="SPHEREx.D4X_err", galaxy="G1", **kwargs):
        totals = add_total_flux_rows(frame, metadata_config=OFFLINE, **kwargs)
        return totals.loc[totals["id"] == f"{galaxy}_Total", column].iloc[0]

    def test_pickles_as_plain_dict(self):
        import pickle

        _, frame = self.catalogue()
        model = frame.attrs[ERROR_MODEL_KEY]
        restored = pickle.loads(pickle.dumps(model))
        self.assertIs(type(restored), dict)
        self.assertEqual(restored, dict(model))
        self.assertNotIn(b"ErrorModelMetadata", pickle.dumps(frame))
        unpickled = pickle.loads(pickle.dumps(frame))
        self.assertAlmostEqual(self.total_err(unpickled), self.total_err(frame))

    def test_concat_catalogs_merges_models(self):
        _, first = self.catalogue()
        second_set = make_image_set()
        second_set.data["G2"] = second_set.data.pop("G1")
        for tree in (second_set.header, second_set.error, second_set._noise_correlation,
                     second_set.product_metadata):
            tree["G2"] = tree.pop("G1")
        _, second = self.catalogue(image_set=second_set)
        self.assertEqual(pd.concat([first, second]).attrs, {})  # the pitfall
        merged = concat_catalogs([first, second], ignore_index=True)
        self.assertEqual(set(merged.attrs[ERROR_MODEL_KEY]["galaxies"]), {"G1", "G2"})
        self.assertAlmostEqual(self.total_err(merged), self.total_err(first))
        self.assertAlmostEqual(self.total_err(merged, galaxy="G2"), self.total_err(second, galaxy="G2"))
        _, disabled = self.catalogue(config={"systematic_errors": False})
        with self.assertRaisesRegex(ValueError, "systematic_errors"):
            concat_catalogs([first, disabled])
        changed = make_image_set()
        changed.set_noise_correlation("G1", "SPHEREx", "D4X", NoiseCorrelation.white())
        _, other = self.catalogue(image_set=changed)
        with self.assertRaisesRegex(ValueError, "G1"):
            concat_catalogs([first, other])
        bare = first.copy()
        bare.attrs = {}
        _, message = _caught(concat_catalogs, [first, bare])
        self.assertIn("no error model", message)

    def test_missing_or_mismatched_model_warns(self):
        _, frame = self.catalogue()
        bare = frame.copy()
        bare.attrs = {}
        _, message = _caught(add_total_flux_rows, bare, metadata_config=OFFLINE)
        self.assertIn("no Spec7DT error model", message)
        renamed = frame.rename(columns={"WISE.w1": "wise.W1", "WISE.w1_err": "wise.W1_err"})
        _, message = _caught(add_total_flux_rows, renamed, metadata_config=OFFLINE)
        self.assertIn("wise.W1_err (G1)", message)
        self.assertNotIn("SPHEREx.D4X_err", message)
        _, message = _caught(add_total_flux_rows, frame, metadata_config=OFFLINE)
        self.assertEqual(message, "")

    def test_spherex_floor_override_is_reported(self):
        image_set = make_image_set()
        config = {"calibration_floor": {"SPHEREx": 0.05}}
        model, message = _caught(band_error_model, image_set, "G1", "SPHEREx", "D2X", config)
        self.assertEqual(model["f_sys_group"], 0.03)
        self.assertIn("SPHEREx are ignored", message)
        _, message = _caught(band_error_model, image_set, "G1", "WISE", "w1", config)
        self.assertEqual(message, "")

    def test_header_only_correlation_warns_and_noisecor_hdu_is_restored(self):
        file_generator._WARNED_HEADER_ONLY_RHO.clear()
        rho = NoiseCorrelation.from_map(RHO, "test")
        header = _wcs_header(SPXPSFH=True, DETECTOR=4)
        rho.write_header(header, 6.15)
        flux, stat = _maps(4, 3.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "G1_SPHEREx_D4X.fits"
            fits.HDUList([
                fits.PrimaryHDU(flux, header),
                fits.ImageHDU(RHO, name="NOISECOR"),
            ]).writeto(path)
            fits.writeto(Path(tmp) / "G1_SPHEREx_D4X_err.fits", stat, header)
            loaded = GalaxyImageSet(auto_ensure_filters=False)
            loaded.add_array(flux, header, galaxy_name="G1", observatory="SPHEREx", band="D4X",
                             error=stat, ensure_filter=False)
            model, message = _caught(band_error_model, loaded, "G1", "SPHEREx", "D4X")
            self.assertEqual(model["rho"], [[1.0]])
            self.assertIn("NCORR cards but no noise correlation", message)

            restored = GalaxyImageSet(auto_ensure_filters=False)
            restored._restore_noise_correlation(path, "G1", "SPHEREx", "D4X")
            self.assertTrue(restored.has_noise_correlation("G1", "SPHEREx", "D4X"))
            np.testing.assert_allclose(restored.get_noise_correlation("G1", "SPHEREx", "D4X").rho, RHO)
            plain = Path(tmp) / "plain.fits"
            fits.writeto(plain, flux, header)
            restored._restore_noise_correlation(plain, "G1", "SPHEREx", "other")
            self.assertFalse(restored.has_noise_correlation("G1", "SPHEREx", "other"))


class CatalogueFileTests(ErrorModelTestCase):
    def setUp(self):
        super().setUp()
        self.image_set, frame = self.catalogue()
        self.model = frame.attrs[ERROR_MODEL_KEY]
        self.image_set._set_last_catalog(CatalogFrame(
            data=frame,
            catalog_type="ppxf",
            filter_metadata={ERROR_MODEL_KEY: self.model},
            units={"flux": "mJy", "error": "mJy"},
        ))
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()
        super().tearDown()

    def test_errmodel_hdu_round_trip(self):
        path = self.root / "catalog.fits"
        self.image_set.write_catalog(path, include_total=True, galaxy_metadata={"G1": {}},
                                     metadata_config=OFFLINE)
        with fits.open(path) as hdul:
            self.assertEqual([hdu.name for hdu in hdul[1:]], ["G1", "G1_ERRMODEL"])
            errmodel = hdul["G1_ERRMODEL"]
            self.assertNotIn("GALAXY", errmodel.header)
            self.assertEqual(errmodel.header["EMGAL"], "G1")
            self.assertTrue(all(len(key) <= 8 for key in errmodel.header))
            table = errmodel.data
            row = table[list(table["flux_column"]).index("SPHEREx.D4X")]
            self.assertAlmostEqual(row["NCORRF3"], NoiseCorrelation(RHO).block_factor(3))
            self.assertEqual(row["detector"], 4)
            catalogue = pd.DataFrame(np.asarray(hdul["G1"].data).byteswap().view(
                np.asarray(hdul["G1"].data).dtype.newbyteorder()))
        restored = read_catalog_error_model(path)
        self.assertEqual(restored, self.model)
        catalogue["id"] = catalogue["id"].astype(str)
        from_file = error_components(catalogue, error_model=restored)
        in_memory = error_components(self.image_set.last_catalog)
        pixels = from_file.loc[~from_file["id"].str.endswith("_Total")].reset_index(drop=True)
        assert_frame_equal(pixels, in_memory, check_dtype=False)

    def test_existing_hdus_and_columns_are_unchanged(self):
        new = self.root / "new.fits"
        legacy = self.root / "legacy.fits"
        self.image_set.write_catalog(new, include_drill_metadata=True)
        bare = self.image_set.last_catalog.data.copy()
        bare.attrs = {}
        self.image_set._set_last_catalog(CatalogFrame(data=bare, catalog_type="ppxf",
                                                      units={"flux": "mJy", "error": "mJy"}))
        self.image_set.write_catalog(legacy, include_drill_metadata=True)
        with fits.open(new) as new_hdul, fits.open(legacy) as legacy_hdul:
            self.assertEqual([hdu.name for hdu in new_hdul][:-1], [hdu.name for hdu in legacy_hdul])
            self.assertEqual(new_hdul[-1].name, "G1_ERRMODEL")
            for name in ("G1", "DRILLMETA", "DRILLFILTERS"):
                self.assertEqual(new_hdul[name].columns.names, legacy_hdul[name].columns.names)
        self.assertIsNone(read_catalog_error_model(legacy))


class SedDrillErrorTests(ErrorModelTestCase):
    @classmethod
    def setUpClass(cls):
        for name, wavelength in (("m400", 4000), ("w1", 34000), ("A", 9000), ("D4X", 25000),
                                 ("D2X", 11000)):
            for facility in ("7DT", "WISE", "OBS", "SPHEREx"):
                Filters.add_custom(f"{facility}.{name}", [wavelength - 100, wavelength,
                                                          wavelength + 100], [0, 1, 0],
                                   announce=False)

    def _catalogue_image_set(self, with_model=True):
        image_set, frame = self.catalogue()
        if not with_model:
            frame = frame.copy()
            frame.attrs = {}
        image_set._set_last_catalog(CatalogFrame(
            data=frame,
            catalog_type="ppxf",
            filter_metadata={ERROR_MODEL_KEY: frame.attrs[ERROR_MODEL_KEY]} if with_model else {},
            units={"flux": "mJy", "error": "mJy"},
        ))
        return image_set, frame

    def _check_session(self, session, image_set):
        first = session.select_pixel(3, 2)  # (y=2, x=3) is S/N-masked in OBS.A only
        second = session.select_pixel(4, 3, mode="add")
        absolute = session.comparison_spectrum(second, mode="absolute")
        ratio = session.comparison_spectrum(second, mode="ratio")
        fractions = {info.key: info.sys_fraction for info in session.bands}
        for index, info in enumerate(session.bands):
            f = fractions[info.key]
            stat = float(image_set.error["G1"][info.observatory][info.band][3, 4])
            stat_ref = float(image_set.error["G1"][info.observatory][info.band][2, 3])
            flux = float(image_set.data["G1"][info.observatory][info.band][3, 4])
            flux_ref = float(image_set.data["G1"][info.observatory][info.band][2, 3])
            np.testing.assert_allclose(absolute.error[index], np.hypot(stat, f * flux), rtol=2e-6)
            if not ratio.valid_error[index]:
                continue
            expected = np.hypot(stat / flux_ref, flux * stat_ref / flux_ref**2)
            np.testing.assert_allclose(ratio.error[index], expected, rtol=5e-5)
        return first

    def test_live_and_catalogue_sessions_agree(self):
        image_set, _ = self._catalogue_image_set()
        live = SedDrillSession.from_image_set(image_set, "G1", strict_wcs=False)
        self.assertGreater(max(info.sys_fraction for info in live.bands), 0.0)
        self._check_session(live, image_set)
        for suffix in (".fits", ".ecsv"):
            outputs = image_set.write_catalog(self.root_path() / f"drill{suffix}",
                                              include_drill_metadata=True)
            session = SedDrillSession.from_catalog(outputs[0])
            self.assertTrue(session.errors_include_systematic)
            self._check_session(session, image_set)

    def test_016_style_catalogue_still_loads(self):
        image_set, _ = self._catalogue_image_set(with_model=False)
        for suffix in (".fits", ".ecsv"):
            outputs = image_set.write_catalog(self.root_path() / f"old{suffix}",
                                              include_drill_metadata=True)
            if suffix == ".fits":
                with fits.open(outputs[0]) as hdul:
                    self.assertEqual([hdu.name for hdu in hdul[1:]],
                                     ["G1", "DRILLMETA", "DRILLFILTERS"])
            else:
                sidecar = json.loads(Path(f"{outputs[0]}.spec7dt-drill.json").read_text())
                self.assertNotIn("error_model", sidecar)
            session = SedDrillSession.from_catalog(outputs[0])
            self.assertFalse(session.errors_include_systematic)
            selection = session.select_pixel(4, 3)
            spectrum = session.spectrum_for_selection(selection)
            stat_spectrum = session.spectrum_for_selection(selection, error="stat")
            np.testing.assert_array_equal(spectrum.error, stat_spectrum.error)

    def root_path(self):
        if not hasattr(self, "_directory"):
            self._directory = tempfile.TemporaryDirectory()
            self.addCleanup(self._directory.cleanup)
        return Path(self._directory.name)


class PipelineTests(ErrorModelTestCase):
    def test_execute_pipeline_passes_error_model_config(self):
        from Spec7DT.utils.pipeline import execute_pipeline

        processes = {name: False for name in (
            "background", "psf", "psfconv", "register", "trim", "unit",
            "dered", "mask", "skyinter", "bin", "cutout",
        )}
        for config, expected in ((None, 0.029), ({"systematic_errors": False}, 0.0)):
            image_set = make_image_set()
            result = execute_pipeline(
                image_set,
                cat_type="ppxf",
                processes=processes,
                metadata_config=OFFLINE,
                error_model_config=config,
            )
            model = image_set.last_catalog.filter_metadata[ERROR_MODEL_KEY]
            self.assertIs(result.attrs[ERROR_MODEL_KEY], model)
            self.assertAlmostEqual(
                model["galaxies"]["G1"]["bands"]["WISE.w1"]["f_sys_group"], expected
            )


@unittest.skipUnless(REAL_DR1.is_file() and REAL_V4.is_file() and REAL_NATIVE.is_file(),
                     "real NGC 3627 SPHEREx cubes are not available")
class RealSpherexFractionTests(ErrorModelTestCase):
    def _load(self, path, channels):
        from Spec7DT.utils.spherex_cube import SpherexMosaicImporter

        return SpherexMosaicImporter().load(path, channels=channels)

    def test_component_split_matches_sys_frac(self):
        for path, source in ((REAL_DR1, "SPHEREx:SYSCORR"), (REAL_V4, "SPHEREx:v4-components")):
            image_set = self._load(path, [0, 50, 90])
            for band, header in image_set.header["NGC3627"]["SPHEREx"].items():
                model = band_error_model(image_set, "NGC3627", "SPHEREx", band)
                self.assertEqual(model["fraction_source"], source)
                self.assertEqual(model["group"], f"SPHEREx:D{header['DETECTOR']}")
                np.testing.assert_allclose(
                    np.hypot(model["f_sys_plane"], model["f_sys_group"]), header["SPXSYS"],
                    rtol=1e-6,
                )
                if path == REAL_DR1:
                    self.assertGreater(model["rho_total"], 5.0)
        native = self._load(REAL_NATIVE, [0])
        band = next(iter(native.data["NGC3627"]["SPHEREx"]))
        model = band_error_model(native, "NGC3627", "SPHEREx", band)
        self.assertEqual((model["f_sys_plane"], model["f_sys_group"]), (0.0, 0.03))
        self.assertEqual(model["rho"], [[1.0]])

    @unittest.skipUnless(REAL_7DT.is_file(), "real 7DT frame is not available")
    def test_real_7dt_header_floor(self):
        header = fits.getheader(REAL_7DT)
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image_set.add_array(np.ones((2, 2)), header, galaxy_name="NGC3627", observatory="7DT",
                            band="m400", error=np.ones((2, 2)), ensure_filter=False)
        model = band_error_model(image_set, "NGC3627", "7DT", "m400")
        expected = max(1.0 - 10.0 ** (-0.4 * float(header["EZP_AUTO"])), 0.015)
        self.assertAlmostEqual(model["f_sys_group"], expected)
        self.assertEqual(model["group"], "7DT")


if __name__ == "__main__":
    unittest.main()
