"""Spec7DT 0.17.1 hotfix: filter curves, Galactic extinction, SVO lookup, loaders and alerts."""
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
import zipfile
from importlib import resources
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from Spec7DT.handlers import filter_handler
from Spec7DT.handlers.filter_handler import Filters, SvoSourceNotFound
from Spec7DT.manipulation.reddening import SFD_EBV_SCALE, Reddening
from Spec7DT.reduction.PSF import PointSpreadFunction
from Spec7DT.reduction.PSF_safe import SafePSFConfig, SafePointSpreadFunction
from Spec7DT.reduction.registration import Register
from Spec7DT.utils.file_handler import _7DT_BANDS, GalaxyImageSet, ImageQuery, Parsers
from Spec7DT.utils.metadata import GalaxyMetadataConfig, GalaxyMetadataResolver
from Spec7DT.utils.unit import conversion

REPO = Path(__file__).resolve().parents[1]
OFFLINE = GalaxyMetadataConfig(use_remote=False, cache=False, warn=False)


def _wcs_header(shape=(20, 20), scale_deg=1.4e-4):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    wcs.wcs.cdelt = np.array([-scale_deg, scale_deg])
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, shape[1], shape[0]
    return header


def _image_set(observatory="7DT", band="m650", shape=(20, 20)):
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set.add_array(
        np.ones(shape, np.float32), _wcs_header(shape), galaxy_name="NGC1",
        observatory=observatory, band=band, error=np.full(shape, 0.1, np.float32),
        ensure_filter=False,
    )
    return image_set


def _runtime_messages(caught):
    return [str(item.message) for item in caught if issubclass(item.category, RuntimeWarning)]


class BundledFilterCurveTests(unittest.TestCase):
    def setUp(self):
        # Other tests register synthetic 7DT curves in the class-level registry.
        self._saved = (dict(Filters._filters), Filters._predefined_loaded)
        Filters._filters.clear()
        Filters._predefined_loaded = False

    def tearDown(self):
        Filters._filters.clear()
        Filters._filters.update(self._saved[0])
        Filters._predefined_loaded = self._saved[1]

    def test_all_7dt_curves_are_bundled_and_load(self):
        directory = resources.files("Spec7DT.reference.filter_curves")
        names = {entry.name[4:-4] for entry in directory.iterdir()
                 if entry.name.startswith("7DT.") and entry.name.endswith(".dat")}
        self.assertEqual(names, set(_7DT_BANDS))
        self.assertEqual(len(names), 42)
        for band in sorted(names):
            curve = Filters.ensure_filter(band, facility="7DT", allow_svo=False, cache=False)
            self.assertEqual(curve.source_type, "default", band)
            self.assertIn("final_transmission", curve.description, band)
            match = re.match(r"m(\d+)", band)
            if match:  # pivot close to the nominal centre (wide bands: blue edge cut by the system)
                tolerance = 120 if band.endswith("w") else 60
                self.assertLess(abs(curve.pivot_wavelength - 10 * int(match.group(1))), tolerance, band)

    def test_new_second_set_band_parses_from_file_name(self):
        band = Parsers._band_name_parser("NGC0628-7DT-m769w", Filters)
        self.assertEqual(band, "m769w")

    def test_7dt_band_table_parses_without_curves(self):
        empty_registry = types.SimpleNamespace(get_all_filters=lambda: [])
        band = Parsers._band_name_parser("NGC0628-7DT-m832w", empty_registry, observatory="7DT")
        self.assertEqual(band, "m832w")

    def test_setup_and_manifest_include_filter_curves(self):
        setup_text = (REPO / "setup.py").read_text()
        self.assertRegex(setup_text, re.compile(r'^\s*"reference/filter_curves/\*\.dat",', re.M))
        self.assertNotRegex(setup_text, r'#\s*"reference/filter_curves')
        self.assertIn("recursive-include src/Spec7DT/reference/filter_curves *.dat",
                      (REPO / "MANIFEST.in").read_text())

    @unittest.skipUnless(os.environ.get("SPEC7DT_PACKAGING_TEST") == "1",
                         "set SPEC7DT_PACKAGING_TEST=1 to build the wheel")
    def test_built_wheel_contains_curves_and_no_psfs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            subprocess.run(
                [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                 "-w", tmpdir, str(REPO)],
                check=True, capture_output=True,
            )
            wheel = next(Path(tmpdir).glob("*.whl"))
            names = zipfile.ZipFile(wheel).namelist()
        self.assertEqual(sum("reference/filter_curves/7DT." in name for name in names), 42)
        self.assertTrue(any(name.endswith("reference/configs/default.swarp") for name in names))
        self.assertFalse(any("reference/psfs/" in name for name in names))


class FakeSvo:
    """SVO stand-in: knows facility 'KNOWN' only; counts queries."""

    def __init__(self):
        self.calls = []

    def get_filter_list(self, facility, instrument=None):
        self.calls.append(("facility", facility, instrument))
        if facility != "KNOWN":
            raise IndexError("No filter found for requested Facilty (and Instrument)")
        return [{"filterID": "KNOWN/CAM.x1"}]

    def data_from_svo(self, query):
        self.calls.append(("instrument", query))
        raise IndexError("No filter found")


class SvoLookupTests(unittest.TestCase):
    def setUp(self):
        Filters._failed_remote_filters.clear()
        Filters._svo_missing_sources.clear()
        self.fake = FakeSvo()
        patcher = mock.patch.object(filter_handler, "_get_svo_fps", return_value=self.fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(Filters._failed_remote_filters.clear)
        self.addCleanup(Filters._svo_missing_sources.clear)

    def test_facility_none_uses_instrument_query_without_typeerror(self):
        with self.assertRaises(SvoSourceNotFound) as ctx:
            Filters._search_svo_filter(facility=None, instrument="NOCAM", filter_name="x1")
        self.assertEqual(ctx.exception.role, "instrument")
        self.assertEqual(self.fake.calls, [("instrument", {"Instrument": "NOCAM"})])

    def test_unknown_facility_gives_one_line_error_and_is_cached(self):
        for band in ("q1", "q2", "q3"):
            with self.assertRaises(KeyError) as ctx:
                Filters.ensure_filter(band, facility="NOSCOPE", cache=False)
            message = str(ctx.exception)
            self.assertIn("SVO has no filters", message)
            self.assertNotIn("positional argument", message)
            self.assertNotIn("\n", message)
        # one facility query and one instrument query in total, not per band
        self.assertEqual(len(self.fake.calls), 2)

    def test_grouped_missing_curve_alert(self):
        image_set = types.SimpleNamespace(data={"NGC1": {"NOSCOPE": {"q1": None, "q2": None}}})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            summary = Filters.ensure_filters_for_image_set(image_set, cache=False)
        self.assertEqual(summary["missing"], ["NOSCOPE.q1", "NOSCOPE.q2"])
        alerts = [m for m in _runtime_messages(caught) if "No filter curve for 2 band(s)" in m]
        self.assertEqual(len(alerts), 1)


def _dust_modules(sfd_value=None, planck_value=0.2):
    modules = {}
    if sfd_value is not None:
        sfd = types.ModuleType("dustmaps.sfd")
        sfd.SFDQuery = lambda: (lambda coords: sfd_value)
        modules["dustmaps.sfd"] = sfd
    else:
        modules["dustmaps.sfd"] = None  # import fails
    planck = types.ModuleType("dustmaps.planck")
    planck.PlanckQuery = lambda: (lambda coords: planck_value)
    modules["dustmaps.planck"] = planck
    return modules


class ExtinctionTests(unittest.TestCase):
    def _run(self, image_set, observatory, band, metadata=None, sfd_value=0.05):
        resolver = GalaxyMetadataResolver(
            metadata=metadata or {"NGC1": {"coord": (10.0, 20.0)}}, config=OFFLINE
        )
        with mock.patch.dict(sys.modules, _dust_modules(sfd_value=sfd_value)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("ignore", UserWarning)  # the notebook setting
                warnings.simplefilter("always", RuntimeWarning)
                Reddening().dered(
                    image_set.data["NGC1"][observatory][band],
                    image_set.header["NGC1"][observatory][band],
                    image_set.error["NGC1"][observatory][band],
                    "NGC1", observatory, band, image_set,
                    metadata_resolver=resolver,
                    filter_config={"allow_svo": False, "cache": False, "warn": False},
                )
        return image_set.header["NGC1"][observatory][band], _runtime_messages(caught)

    def test_sfd_scaled_ebv_is_used_and_recorded(self):
        image_set = _image_set("7DT", "m650")
        header, _ = self._run(image_set, "7DT", "m650", sfd_value=0.05)
        self.assertEqual(header["EXTCORR"], "CCM89 RV=3.1")
        self.assertEqual(header["EXTMAP"], "SFDx0.86")
        self.assertAlmostEqual(header["EXTEBV"], SFD_EBV_SCALE * 0.05, places=6)
        scale = 10 ** (0.4 * header["EXTAMAG"])
        self.assertTrue(np.allclose(image_set.data["NGC1"]["7DT"]["m650"], scale))
        self.assertTrue(np.allclose(image_set.error["NGC1"]["7DT"]["m650"], 0.1 * scale))
        self.assertTrue(0.05 < header["EXTAMAG"] < 0.15)

    def test_per_galaxy_ebv_override(self):
        image_set = _image_set("7DT", "m650")
        metadata = {"NGC1": {"coord": (10.0, 20.0), "ebv": 0.02}}
        header, _ = self._run(image_set, "7DT", "m650", metadata=metadata)
        self.assertEqual(header["EXTMAP"], "manual")
        self.assertAlmostEqual(header["EXTEBV"], 0.02)

    def test_planck_fallback_alerts(self):
        image_set = _image_set("7DT", "m650")
        header, messages = self._run(image_set, "7DT", "m650", sfd_value=None)
        self.assertEqual(header["EXTMAP"], "Planck")
        self.assertAlmostEqual(header["EXTEBV"], 0.2)
        self.assertTrue(any("SFD dust map unavailable" in m for m in messages))

    def test_7dt_band_without_curve_is_approximated(self):
        image_set = _image_set("7DT", "m999")
        header, messages = self._run(image_set, "7DT", "m999")
        self.assertTrue(header["EXTCORR"].startswith("approx: CCM89"))
        self.assertIn("9990 A", header["EXTCORR"])
        self.assertTrue(any("approximated" in m for m in messages))
        self.assertGreater(float(image_set.data["NGC1"]["7DT"]["m999"][0, 0]), 1.0)

    def test_other_band_without_curve_is_skipped_loudly(self):
        image_set = _image_set("NOSCOPE", "q1")
        header, messages = self._run(image_set, "NOSCOPE", "q1")
        self.assertEqual(header["EXTCORR"], "none: no filter curve")
        self.assertNotIn("EXTAMAG", header)
        self.assertTrue(np.all(image_set.data["NGC1"]["NOSCOPE"]["q1"] == 1.0))
        self.assertTrue(any("Galactic extinction NOT corrected" in m for m in messages))

    def test_dustmaps_configuration_is_not_reset(self):
        config_module = types.ModuleType("dustmaps.config")
        config_module.config = types.SimpleNamespace(reset=mock.Mock())
        with mock.patch.dict(sys.modules, {"dustmaps.config": config_module}):
            Reddening()
        config_module.config.reset.assert_not_called()

    def test_nominal_wavelength_only_for_7dt_names(self):
        self.assertEqual(Reddening.nominal_wavelength("7DT", "m769w"), 7690.0)
        self.assertIsNone(Reddening.nominal_wavelength("SDSS", "m650"))
        self.assertIsNone(Reddening.nominal_wavelength("7DT", "g"))


class MetadataEbvTests(unittest.TestCase):
    def test_ebv_is_read_and_validated(self):
        resolver = GalaxyMetadataResolver(
            metadata={"NGC1": {"coord": (10.0, 20.0), "ebv": 0.031}}, config=OFFLINE
        )
        self.assertAlmostEqual(resolver.get_ebv("NGC1"), 0.031)
        self.assertIsNone(resolver.get_ebv("NGC2"))
        with self.assertRaises(ValueError):
            GalaxyMetadataResolver(metadata={"NGC1": {"ebv": -1}}, config=OFFLINE)


class PredefinedPsfLibraryTests(unittest.TestCase):
    def test_missing_library_returns_none_with_a_note(self):
        with mock.patch("Spec7DT.reduction.PSF.resources.files",
                        side_effect=ModuleNotFoundError("No module named 'Spec7DT.reference.psfs'")):
            with warnings.catch_warnings(record=True) as caught, \
                    mock.patch("Spec7DT.reduction.PSF.emit_alert") as alert:
                warnings.simplefilter("always")
                self.assertIsNone(PointSpreadFunction.get_predefined_model("7DT", "m650"))
        # Information, not a warning, since 0.18.3: the library is never in the wheel.
        self.assertEqual(_runtime_messages(caught), [])
        self.assertIn("reference/psfs is not part of", alert.call_args.args[0])
        self.assertEqual(alert.call_args.kwargs["level"], "info")


class AnalyticPsfFallbackTests(unittest.TestCase):
    class _Model:
        fwhm_arcsec = 1.7
        source = "header-gaussian"

    def test_policy_values(self):
        with self.assertRaises(ValueError):
            SafePSFConfig(analytic_fallback="silent")
        self.assertEqual(SafePSFConfig().analytic_fallback, "alert")

    def test_alert_error_and_allow(self):
        diagnostics = ["empirical-positive-mixture: PSF stamp is truncated"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            SafePointSpreadFunction._report_analytic_fallback(
                "G/7DT/m650", self._Model(), diagnostics, SafePSFConfig())
        messages = _runtime_messages(caught)
        self.assertTrue(any("header FWHM" in m and "truncated" in m for m in messages))
        with self.assertRaises(RuntimeError):
            SafePointSpreadFunction._report_analytic_fallback(
                "G/7DT/m650", self._Model(), diagnostics, SafePSFConfig(analytic_fallback="error"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            SafePointSpreadFunction._report_analytic_fallback(
                "G/7DT/m650", self._Model(), diagnostics, SafePSFConfig(analytic_fallback="allow"))
        self.assertEqual(_runtime_messages(caught), [])

    def test_band_without_any_psf_source_alerts_at_extraction(self):
        image_set = _image_set("TEST", "g", shape=(24, 24))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            product = SafePointSpreadFunction.extract(
                image_set.data["NGC1"]["TEST"]["g"],
                image_set.header["NGC1"]["TEST"]["g"],
                "NGC1", "TEST", "g", image_set,
            )
        self.assertEqual(product.metadata["source"], "unavailable")
        messages = [m for m in _runtime_messages(caught) if "No PSF model is available" in m]
        self.assertEqual(len(messages), 1)
        self.assertIn("NGC1/TEST/g", messages[0])
        self.assertIn("PSFMatchError", messages[0])


class HeaderFwhmUnitTests(unittest.TestCase):
    def test_seeing_in_pixels_is_converted_with_the_pixel_scale(self):
        # UKIRT J (NGC3627): 4.188264 px at 0.2006 arcsec/px.
        header = fits.Header()
        header["CD1_1"] = 2.6035985e-07
        header["CD1_2"] = -5.572426e-05
        header["SEEING"] = (4.188264, "Average FWHM (pixels)")
        self.assertAlmostEqual(PointSpreadFunction.header_fwhm(header), 0.8402, places=3)

    def test_seeing_in_arcsec_or_without_unit_is_kept(self):
        header = fits.Header()
        header["CDELT1"] = -0.505 / 3600
        header["SEEING"] = (1.748898, "SEEING [arcsec]")
        header["PEEING"] = (3.463164, "SEEING [pixel]")
        self.assertAlmostEqual(PointSpreadFunction.header_fwhm(header), 1.748898)
        header["SEEING"] = (2.0, "")
        self.assertAlmostEqual(PointSpreadFunction.header_fwhm(header), 2.0)
        self.assertAlmostEqual(PointSpreadFunction.header_fwhm({"SEEING": 2.0}), 2.0)

    def test_peeing_fallback_is_unchanged(self):
        header = fits.Header()
        header["CDELT1"] = -0.505 / 3600
        header["PEEING"] = (3.463164, "SEEING [pixel]")
        self.assertAlmostEqual(PointSpreadFunction.header_fwhm(header), 3.463164 * 0.505, places=6)


class ZeroPointFallbackTests(unittest.TestCase):
    def _convert(self, **cards):
        image_set = _image_set("7DT", "m650")
        header = image_set.header["NGC1"]["7DT"]["m650"]
        for key, value in cards.items():
            header[key] = value
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            conversion().unitConvertor(
                image_set.data["NGC1"]["7DT"]["m650"], header,
                image_set.error["NGC1"]["7DT"]["m650"], "NGC1", "7DT", "m650", image_set,
            )
        return image_set.header["NGC1"]["7DT"]["m650"], _runtime_messages(caught)

    def test_zp_auto_fallback_alerts(self):
        header, messages = self._convert(ZP_AUTO=24.0)
        self.assertEqual(header["ZPKEY"], "ZP_AUTO")
        self.assertTrue(any("ZP_TOT is missing" in m for m in messages))

    def test_zp_tot_present_no_fallback_alert(self):
        header, messages = self._convert(ZP_AUTO=24.0, ZP_TOT=24.1, EZP_TOT=0.004)
        self.assertEqual(header["ZPKEY"], "ZP_TOT")
        self.assertFalse(any("is missing or not finite" in m for m in messages))


def _write(path, hdus):
    fits.HDUList(hdus).writeto(path)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.header = _wcs_header((12, 12))

    def _rho(self):
        rho = np.zeros((5, 5))
        rho[2, 2] = 1.0
        return fits.ImageHDU(rho, name="NOISECOR")

    def test_noisecor_hdu_is_never_the_image(self):
        image = np.full((12, 12), 3.0, np.float32)
        path = self.dir / "NGC1-SDSS-g.fits"
        _write(path, [fits.PrimaryHDU(), self._rho(), fits.ImageHDU(image, header=self.header)])
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image_set.add_image(path)
        self.assertEqual(image_set.data["NGC1"]["SDSS"]["g"].shape, (12, 12))
        self.assertTrue(np.all(image_set.data["NGC1"]["SDSS"]["g"] == 3.0))

    def test_error_shape_mismatch_is_ignored_with_alert(self):
        _write(self.dir / "NGC1-SDSS-g.fits", [fits.PrimaryHDU(np.ones((12, 12), np.float32), self.header)])
        _write(self.dir / "NGC1-SDSS-g_err.fits", [fits.PrimaryHDU(np.ones((6, 6), np.float32))])
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            image_set.add_image(self.dir / "NGC1-SDSS-g.fits")
        self.assertIsNone(image_set.error["NGC1"]["SDSS"]["g"])
        self.assertEqual(image_set.get_error_source("NGC1", "SDSS", "g"), "missing")
        self.assertTrue(any("has shape (6, 6)" in m for m in _runtime_messages(caught)))
        self.assertEqual(image_set.header["NGC1"]["SDSS"]["g"]["ERRIGNOR"], "shape mismatch")

    def test_all_zero_error_file_is_reestimated(self):
        _write(self.dir / "NGC1-WISE-w1.fits", [fits.PrimaryHDU(np.ones((12, 12), np.float32), self.header)])
        zeros = np.zeros((12, 12), np.float32)
        zeros[0, 0] = np.nan
        _write(self.dir / "NGC1-WISE-w1_err.fits", [fits.PrimaryHDU(zeros)])
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            image_set.add_image(self.dir / "NGC1-WISE-w1.fits")
        self.assertIsNone(image_set.error["NGC1"]["WISE"]["w1"])
        self.assertEqual(image_set.get_error_source("NGC1", "WISE", "w1"), "missing")
        self.assertTrue(image_set.has_missing_errors())
        self.assertEqual(image_set.header["NGC1"]["WISE"]["w1"]["ERRIGNOR"], "all zero")
        message = " ".join(_runtime_messages(caught))
        self.assertIn("no finite non-zero value", message)
        self.assertIn("Background2D", message)

    def test_partly_zero_error_file_is_kept(self):
        _write(self.dir / "NGC1-WISE-w1.fits", [fits.PrimaryHDU(np.ones((12, 12), np.float32), self.header)])
        error = np.zeros((12, 12), np.float32)
        error[5, 5] = 0.2
        _write(self.dir / "NGC1-WISE-w1_err.fits", [fits.PrimaryHDU(error)])
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image_set.add_image(self.dir / "NGC1-WISE-w1.fits")
        self.assertEqual(image_set.get_error_source("NGC1", "WISE", "w1"), "file")
        self.assertNotIn("ERRIGNOR", image_set.header["NGC1"]["WISE"]["w1"])

    def _write_band_files(self):
        for suffix in ("", "_err", "_flags"):
            _write(self.dir / f"NGC1-SDSS-g{suffix}.fits",
                   [fits.PrimaryHDU(np.ones((12, 12), np.float32), self.header)])
        cube = np.ones((3, 12, 12), np.float32)
        image_header = self.header.copy()
        image_header["EXTNAME"] = "IMAGE"
        _write(self.dir / "NGC1-SPHEREx-MOSAIC-PSFCOMMON.fits",
               [fits.PrimaryHDU(), fits.ImageHDU(cube, header=image_header, name="IMAGE")])

    def test_query_images_skips_companions_and_cubes(self):
        self._write_band_files()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with mock.patch.object(Filters, "ensure_filter", return_value=None):
                image_set = ImageQuery().queryImages(str(self.dir / "*.fits"))
        self.assertEqual(list(image_set.data["NGC1"]), ["SDSS"])
        self.assertEqual(list(image_set.data["NGC1"]["SDSS"]), ["g"])
        self.assertTrue(any("skipped 3-D cube" in m for m in _runtime_messages(caught)))

    def test_query_all_images_skips_companions_and_cubes(self):
        self._write_band_files()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with mock.patch.object(Filters, "ensure_filter", return_value=None):
                image_set = ImageQuery.queryAllImages(str(self.dir / "NGC1-*.fits"))
        self.assertEqual(list(image_set.data["NGC1"]["SDSS"]), ["g"])
        self.assertTrue(any("querySpherexCube" in m for m in _runtime_messages(caught)))


class _Process:
    def __init__(self, lines, returncode):
        self.stdout = iter(lines)
        self.returncode = returncode

    def wait(self):
        return self.returncode


class SwarpOperationTests(unittest.TestCase):
    def _run(self, run_dir, process):
        manifest = run_dir / "G.list"
        manifest.write_text("inputs/0000-7DT-m650.fits\n", encoding="utf-8")
        with mock.patch("Spec7DT.reduction.registration.subprocess.Popen",
                        return_value=process) as popen:
            Register.swarp(input_list=manifest, output=run_dir / "coadd.fits", dump_dir=run_dir,
                           resample_dir=run_dir / "resampled", log_file=run_dir / "swarp.log")
        return popen.call_args.args[0]

    def test_failure_message_contains_log_tail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lines = [f"line {i}\n" for i in range(30)] + ["*** buffer overflow detected ***\n"]
            with self.assertRaises(RuntimeError) as ctx:
                self._run(Path(tmpdir), _Process(lines, -6))
        message = str(ctx.exception)
        self.assertIn("buffer overflow detected", message)
        self.assertIn("line 29", message)
        self.assertNotIn("line 3\n", message)

    def test_short_paths_stay_absolute(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            command = self._run(Path(tmpdir), _Process([], 0))
            self.assertIn(str(Path(tmpdir) / "resampled"), command)

    def test_long_run_directory_switches_to_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / ("d" * 120) / ("e" * 100)
            run_dir.mkdir(parents=True)
            command = self._run(run_dir, _Process([], 0))
        self.assertIn("resampled", command)
        self.assertIn("coadd.fits", command)
        self.assertIn("@G.list", command)
        self.assertTrue(all(len(item) < 255 for item in command[1:]))

    def test_too_long_input_name_is_rejected_before_running(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            manifest = run_dir / "G.list"
            manifest.write_text("inputs/" + "x" * 260 + ".fits\n", encoding="utf-8")
            with mock.patch("Spec7DT.reduction.registration.subprocess.Popen") as popen:
                with self.assertRaisesRegex(ValueError, "shorter work directory"):
                    Register.swarp(input_list=manifest, dump_dir=run_dir)
            popen.assert_not_called()

    def test_staged_names_do_not_contain_the_source_stem(self):
        from Spec7DT.reduction.registration import _ImageTarget

        with tempfile.TemporaryDirectory() as tmpdir:
            target = _ImageTarget("G", "SPHEREx", "m955", np.ones((4, 4), np.float32),
                                  _wcs_header((4, 4)), None,
                                  Path("/data/NGC3627-DR1-SPHEREx-MOSAIC-PSFCOMMON-" + "y" * 60 + ".fits"))
            staged = Register._stage_targets([target], Path(tmpdir))
        self.assertEqual(staged[0].image_path.name, "0000-SPHEREx-m955.fits")


class GainOverrideTests(unittest.TestCase):
    def _header(self):
        header = fits.Header()
        header["EXPTIME"], header["EGAIN"] = 7140.0, 121.5
        return header

    def test_band_override_wins_over_observatory(self):
        from Spec7DT.noise import ErrorModelConfig
        from Spec7DT.noise.poisson import effective_gain

        config = ErrorModelConfig(effective_gain={"7DT/m650": 121.5, "7DT": 50.0})
        self.assertEqual(effective_gain(self._header(), "7DT", config, band="m650")[0], 121.5)
        self.assertEqual(effective_gain(self._header(), "7DT", config, band="m400")[0], 50.0)
        self.assertEqual(effective_gain(self._header(), "7DT", config)[0], 50.0)

    def test_missing_combinet_warning_names_the_fix(self):
        from Spec7DT.noise.poisson import effective_gain

        with self.assertWarnsRegex(RuntimeWarning, r"effective_gain.*7DT/m650"):
            effective_gain(self._header(), "7DT", band="m650")


class MeasuredCorrelationGuardTests(unittest.TestCase):
    def test_collapsed_measurement_is_rejected(self):
        from Spec7DT.noise import NoiseCorrelation
        from Spec7DT.reduction import background

        rho = np.full((5, 5), -0.1)
        rho[2, 2] = 1.0
        collapsed = NoiseCorrelation(rho, "SKY")
        image_set = _image_set("7DT", "m650")
        with mock.patch("Spec7DT.noise.correlation.measure_sky_noise_correlation",
                        return_value=(collapsed, {"tiles": 8, "max_lag": 2})):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = background._measure_native_correlation(
                    image_set, lambda: image_set.data["NGC1"]["7DT"]["m650"],
                    image_set.header["NGC1"]["7DT"]["m650"], "NGC1", "7DT", "m650",
                    np.zeros((20, 20), bool), None,
                )
        self.assertIsNone(result)
        self.assertFalse(image_set.has_noise_correlation("NGC1", "7DT", "m650"))
        self.assertTrue(any("rejected" in m for m in _runtime_messages(caught)))
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertEqual(header["RHOSRC"], "WHITE")
        self.assertTrue(header["RHOWHY"].startswith("rejected: sum="))

    def test_successful_measurement_records_sky_lag(self):
        from Spec7DT.noise import NoiseCorrelation
        from Spec7DT.reduction import background

        rho = np.zeros((7, 7))
        rho[3, 3], rho[3, 2], rho[3, 4] = 1.0, 0.3, 0.3
        image_set = _image_set("7DT", "m650")
        with mock.patch("Spec7DT.noise.correlation.measure_sky_noise_correlation",
                        return_value=(NoiseCorrelation(rho, "SKY"), {"tiles": 8, "max_lag": 3})):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                background._measure_native_correlation(
                    image_set, lambda: image_set.data["NGC1"]["7DT"]["m650"],
                    image_set.header["NGC1"]["7DT"]["m650"], "NGC1", "7DT", "m650",
                    np.zeros((20, 20), bool), None,
                )
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertEqual(header["RHOSRC"], "SKY-L3")
        self.assertNotIn("RHOWHY", header)

    def test_failed_measurement_records_reason(self):
        from Spec7DT.reduction import background

        image_set = _image_set("7DT", "m650")
        with mock.patch("Spec7DT.noise.correlation.measure_sky_noise_correlation",
                        side_effect=ValueError("too few sky tiles")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                background._measure_native_correlation(
                    image_set, lambda: image_set.data["NGC1"]["7DT"]["m650"],
                    image_set.header["NGC1"]["7DT"]["m650"], "NGC1", "7DT", "m650",
                    np.zeros((20, 20), bool), None,
                )
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertEqual((header["RHOSRC"], header["RHOWHY"]),
                         ("WHITE", "measure-failed: too few sky tiles"))


class ExtinctionAttrsTests(unittest.TestCase):
    def test_metadata_and_concat(self):
        import pandas as pd
        from Spec7DT.utils.file_generator import EXTINCTION_KEY, concat_catalogs, extinction_metadata

        image_set = _image_set("7DT", "m650")
        header = image_set.header["NGC1"]["7DT"]["m650"]
        header["EXTCORR"], header["EXTEBV"], header["EXTMAP"], header["EXTAMAG"] = (
            "CCM89 RV=3.1", 0.03, "SFDx0.86", 0.07)
        meta = extinction_metadata(image_set)
        self.assertEqual(meta, {"NGC1": {"7DT.m650": {
            "EXTCORR": "CCM89 RV=3.1", "EXTEBV": 0.03, "EXTMAP": "SFDx0.86", "EXTAMAG": 0.07}}})
        first, second = pd.DataFrame({"id": ["NGC1_0"]}), pd.DataFrame({"id": ["NGC2_0"]})
        first.attrs[EXTINCTION_KEY] = meta
        second.attrs[EXTINCTION_KEY] = {"NGC2": {"7DT.m650": {"EXTCORR": "none: no filter curve"}}}
        combined = concat_catalogs([first, second], ignore_index=True)
        self.assertEqual(set(combined.attrs[EXTINCTION_KEY]), {"NGC1", "NGC2"})


def _negative_rho():
    # Not positive definite: every block sum has a negative variance.
    rho = np.full((5, 5), -0.2)
    rho[2, 2] = 1.0
    return rho


class NonPositiveFactorTests(unittest.TestCase):
    def test_binning_uses_white_factor_with_alert(self):
        from Spec7DT.division.binning import Bin
        from Spec7DT.noise import NoiseCorrelation

        image_set = _image_set("7DT", "m650", shape=(12, 12))
        image_set.set_noise_correlation("NGC1", "7DT", "m650", NoiseCorrelation(_negative_rho(), "test"))
        self.assertLessEqual(NoiseCorrelation(_negative_rho(), "t").block_factor(3), 0)
        data = image_set.data["NGC1"]["7DT"]["m650"]
        error = image_set.error["NGC1"]["7DT"]["m650"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Bin.do_binning(3, data, error, "NGC1", "7DT", "m650", image_set)
        header = image_set.header["NGC1"]["7DT"]["m650"]
        binned_error = image_set.error["NGC1"]["7DT"]["m650"]
        self.assertEqual(header["NCORRAP"], 1.0)
        self.assertLessEqual(header["NCORRBAD"], 0)
        np.testing.assert_allclose(binned_error[np.isfinite(binned_error)], 0.3, rtol=1e-6)
        self.assertTrue(any("invalid 3x3 block factor" in m for m in _runtime_messages(caught)))

    def test_total_error_keeps_white_sum_with_alert(self):
        from Spec7DT.utils.file_generator import _modelled_total_error

        shape = (6, 6)
        flux = np.ones(36)
        error = np.full(36, 0.1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            total = _modelled_total_error(flux, error, np.arange(36), shape,
                                          {"rho": _negative_rho().tolist()}, True, label="G/b")
        self.assertAlmostEqual(total, 0.6, places=6)
        self.assertTrue(any("white quadrature sum" in m for m in _runtime_messages(caught)))


class SwarpWorkDirTests(unittest.TestCase):
    def test_run_directory_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "products" / "NGC1-7DT-m650.fits"
            system_tmp = Path(tmpdir) / "system-tmp"
            with mock.patch("Spec7DT.reduction.registration.tempfile.gettempdir",
                            return_value=str(system_tmp)):
                default = Register._create_run_directory(source, "run1", "NGC 1")
            chosen = Register._create_run_directory(source, "run1", "NGC 1",
                                                    work_dir=Path(tmpdir) / "work")
            self.assertFalse((Path(tmpdir) / "products").exists())
        # 0.18: the default root is the system temporary directory, not the input folder.
        self.assertEqual(default, system_tmp / "SWarp" / "runs" / "run1" / "NGC_1")
        self.assertEqual(chosen, Path(tmpdir) / "work" / "SWarp" / "runs" / "run1" / "NGC_1")

    def test_output_config_validates_and_reaches_step(self):
        from Spec7DT.utils.pipeline import PipelineOutputConfig

        self.assertIsNone(PipelineOutputConfig().swarp_work_dir)
        self.assertEqual(PipelineOutputConfig(swarp_work_dir="/x").swarp_work_dir, "/x")
        with self.assertRaises(TypeError):
            PipelineOutputConfig(swarp_work_dir=3)
        import inspect
        self.assertIn("work_dir", inspect.signature(Register.register_image_set).parameters)


class ProductV12RegressionTests(unittest.TestCase):
    """Layout of the PHANGS-7DT v1.2 products (flux + NOISECOR HDU, single-HDU _err)."""

    def test_flux_noisecor_and_error_companion(self):
        header = _wcs_header((12, 12))
        header.update({"BUNIT": "ADU", "EGAIN": (273.0, "effective gain"), "EXPTIME": 7200.0,
                       "ZP_TOT": 23.96, "ZP_AUTO": 23.90, "MJY_ADU": 0.000943,
                       "FILTER": "m500", "OBJECT": "NGC1", "TELESCOP": "7DT03"})
        rho = np.zeros((5, 5))
        rho[2, 2] = 1.0
        rho[2, 1] = rho[2, 3] = 0.3
        rho[1, 2] = rho[3, 2] = 0.25
        cor_header = fits.Header()
        cor_header.update({"NCSRC": "PHANGS-7DT pipeline-ACF", "NCLAGMAX": 2, "NCSUM": float(rho.sum())})
        error_header = header.copy()
        del error_header["EGAIN"], error_header["ZP_AUTO"]
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            _write(directory / "NGC1-7DT-m500.fits",
                   [fits.PrimaryHDU(np.ones((12, 12), np.float32), header),
                    fits.ImageHDU(rho, cor_header, name="NOISECOR")])
            _write(directory / "NGC1-7DT-m500_err.fits",
                   [fits.PrimaryHDU(np.full((12, 12), 0.1, np.float32), error_header)])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with mock.patch.object(Filters, "ensure_filter", return_value=None):
                    image_set = ImageQuery().queryImages(str(directory / "*.fits"))
        self.assertEqual(_runtime_messages(caught), [])
        self.assertEqual(list(image_set.data["NGC1"]["7DT"]), ["m500"])
        self.assertEqual(image_set.data["NGC1"]["7DT"]["m500"].shape, (12, 12))
        self.assertEqual(image_set.get_error_source("NGC1", "7DT", "m500"), "file")
        np.testing.assert_allclose(image_set.error["NGC1"]["7DT"]["m500"], 0.1, rtol=1e-6)
        correlation = image_set.get_noise_correlation("NGC1", "7DT", "m500")
        self.assertEqual(correlation.source, "PHANGS-7DT pipeline-ACF")
        np.testing.assert_allclose(correlation.rho, rho)
        loaded = image_set.header["NGC1"]["7DT"]["m500"]
        self.assertEqual((loaded["ZP_TOT"], loaded["EGAIN"]), (23.96, 273.0))


class RhoProvenanceTests(unittest.TestCase):
    """RHOSRC terminology (decision 6(c), spec7dt_v0171_decisions_2.md B)."""

    def _audit(self, image_set, **kwargs):
        from Spec7DT.noise.provenance import audit_noise_correlation_supply

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            summary = audit_noise_correlation_supply(image_set, None, **kwargs)
        return summary, _runtime_messages(caught)

    def _two_band_set(self):
        image_set = _image_set("7DT", "m650")
        image_set.add_array(
            np.ones((20, 20), np.float32), _wcs_header((20, 20)), galaxy_name="NGC1",
            observatory="SDSS", band="g", error=np.full((20, 20), 0.1, np.float32),
            ensure_filter=False,
        )
        return image_set

    def test_record_validates_terms_and_clears_stale_cards(self):
        from Spec7DT.noise.provenance import record_rho_source, rho_processing

        header = fits.Header()
        record_rho_source(header, "WHITE", reason="no-source")
        record_rho_source(header, "SKY-L20")
        self.assertEqual(header["RHOSRC"], "SKY-L20")
        self.assertNotIn("RHOWHY", header)
        record_rho_source(header, "NOISECOR", replace=False)
        self.assertEqual(header["RHOSRC"], "SKY-L20")
        with self.assertRaises(ValueError):
            record_rho_source(header, "white-assumed")
        self.assertEqual(rho_processing("PHANGS-7DT pipeline-ACF|conv|resample|bin3"),
                         "conv,resample,bin3")

    def test_audit_marks_white_bands_and_alerts_only_where_rho_is_expected(self):
        image_set = self._two_band_set()
        summary, messages = self._audit(image_set)
        self.assertEqual(summary["NGC1"], {"7DT/m650": "WHITE", "SDSS/g": "WHITE"})
        for observatory, band in (("7DT", "m650"), ("SDSS", "g")):
            header = image_set.header["NGC1"][observatory][band]
            self.assertEqual((header["RHOSRC"], header["RHOWHY"]), ("WHITE", "no-source"))
        alerts = [m for m in messages if "no noise correlation (rho)" in m]
        self.assertEqual(len(alerts), 1)
        self.assertIn("7DT/m650", alerts[0])
        self.assertNotIn("SDSS/g", alerts[0])
        # Idempotent: a second audit (resume) changes nothing and stays quiet.
        _, again = self._audit(image_set)
        self.assertEqual(image_set.header["NGC1"]["7DT"]["m650"]["RHOSRC"], "WHITE")

    def test_audit_leaves_planned_measurement_and_marks_user_rho(self):
        from Spec7DT.noise import NoiseCorrelation

        image_set = self._two_band_set()
        rho = np.zeros((3, 3))
        rho[1, 1], rho[1, 0], rho[1, 2] = 1.0, 0.2, 0.2
        image_set.set_noise_correlation("NGC1", "SDSS", "g", NoiseCorrelation(rho, "my-acf"))
        summary, messages = self._audit(image_set, background_planned=True)
        self.assertIsNone(summary["NGC1"]["7DT/m650"])
        self.assertNotIn("RHOSRC", image_set.header["NGC1"]["7DT"]["m650"])
        self.assertEqual(summary["NGC1"]["SDSS/g"], "USER")
        self.assertEqual(image_set.header["NGC1"]["SDSS"]["g"]["RHOPROV"], "my-acf")
        self.assertFalse(any("no noise correlation (rho)" in m for m in messages))

    def test_processing_chain_follows_stored_rho(self):
        from Spec7DT.division.binning import store_noise_correlation
        from Spec7DT.noise import NoiseCorrelation

        image_set = _image_set("7DT", "m650")
        header = image_set.header["NGC1"]["7DT"]["m650"]
        rho = np.zeros((3, 3))
        rho[1, 1], rho[1, 0], rho[1, 2] = 1.0, 0.2, 0.2
        correlation = NoiseCorrelation(rho, "PHANGS-7DT pipeline-ACF")
        store_noise_correlation(image_set, header, "NGC1", "7DT", "m650", correlation.bin(3))
        self.assertEqual(header["RHOPROC"], "bin3")

    def test_noisecor_product_and_catalogue_record_source(self):
        from Spec7DT.utils.file_generator import band_error_model

        header = _wcs_header((12, 12))
        header.update({"BUNIT": "ADU", "FILTER": "m500"})
        rho = np.zeros((5, 5))
        rho[2, 2], rho[2, 1], rho[2, 3] = 1.0, 0.3, 0.3
        cor_header = fits.Header()
        cor_header["NCSRC"] = "PHANGS-7DT pipeline-ACF"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-7DT-m500.fits"
            _write(path, [fits.PrimaryHDU(np.ones((12, 12), np.float32), header),
                          fits.ImageHDU(rho, cor_header, name="NOISECOR")])
            _write(Path(tmpdir) / "NGC1-7DT-m500_err.fits",
                   [fits.PrimaryHDU(np.full((12, 12), 0.1, np.float32))])
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            image_set.add_image(path)
        loaded = image_set.header["NGC1"]["7DT"]["m500"]
        self.assertEqual((loaded["RHOSRC"], loaded["RHOPROV"]),
                         ("NOISECOR", "PHANGS-7DT pipeline-ACF"))
        self.assertNotIn("RHOPROC", loaded)
        model = band_error_model(image_set, "NGC1", "7DT", "m500")
        self.assertEqual((model["rho_source"], model["rho_reason"]), ("NOISECOR", None))

    def test_spec7dt_output_keeps_its_rhosrc(self):
        header = _wcs_header((12, 12))
        header["RHOSRC"] = "SKY-L3"
        rho = np.zeros((3, 3))
        rho[1, 1], rho[1, 0], rho[1, 2] = 1.0, 0.2, 0.2
        cor_header = fits.Header()
        cor_header["NCSRC"] = "SKY|conv"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-7DT-m500.fits"
            _write(path, [fits.PrimaryHDU(np.ones((12, 12), np.float32), header),
                          fits.ImageHDU(rho, cor_header, name="NOISECOR")])
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_set.add_image(path)
        loaded = image_set.header["NGC1"]["7DT"]["m500"]
        self.assertEqual((loaded["RHOSRC"], loaded["RHOPROC"]), ("SKY-L3", "conv"))

    def test_errmodel_table_round_trip(self):
        from Spec7DT.utils.file_generator import _error_model_hdus, read_catalog_error_model

        def band(source, reason):
            return {"observatory": "7DT", "band": "m650", "f_sys_plane": 0.0,
                    "f_sys_group": 0.02, "group": "7DT", "detector": None,
                    "rho": [[1.0]], "rho_total": 1.0, "fraction_source": "default",
                    "rho_source": source, "rho_reason": reason}

        model = {"version": 1, "systematic_errors": True, "correlated_totals": True,
                 "galaxies": {"G1": {"shape": [2, 2], "bands": {
                     "7DT.m650": band("WHITE", "no-source"), "7DT.m675": band(None, None)}}}}
        columns = {"G1": [("7DT", "m650", "7DT.m650", "7DT.m650_err"),
                          ("7DT", "m675", "7DT.m675", "7DT.m675_err")]}
        hdus = _error_model_hdus(model, ["G1"], columns)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cat.fits"
            fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path)
            restored = read_catalog_error_model(path)
            # A 0.17.0 table has no rho_source/rho_reason columns.
            with fits.open(path) as hdul:
                table = hdul[1].data
                cols = [c for c in hdul[1].columns if c.name not in ("rho_source", "rho_reason")]
                old = fits.BinTableHDU.from_columns(cols, header=hdul[1].header)
            old_path = Path(tmpdir) / "old.fits"
            fits.HDUList([fits.PrimaryHDU(), old]).writeto(old_path)
            legacy = read_catalog_error_model(old_path)
        bands = restored["galaxies"]["G1"]["bands"]
        self.assertEqual((bands["7DT.m650"]["rho_source"], bands["7DT.m650"]["rho_reason"]),
                         ("WHITE", "no-source"))
        self.assertIsNone(bands["7DT.m675"]["rho_source"])
        self.assertIsNone(legacy["galaxies"]["G1"]["bands"]["7DT.m650"]["rho_source"])

    def test_pipeline_runs_the_audit_and_catalogue_keeps_source(self):
        from Spec7DT.utils.file_generator import ERROR_MODEL_KEY
        from Spec7DT.utils.pipeline import execute_pipeline

        processes = {name: False for name in (
            "background", "psf", "psfconv", "register", "trim", "unit",
            "dered", "mask", "skyinter", "bin", "cutout",
        )}
        image_set = _image_set("7DT", "m650")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = execute_pipeline(
                image_set, cat_type="ppxf", processes=processes,
                metadata_config=GalaxyMetadataConfig(use_remote=False),
                output_config={"progress": False, "show_alerts": False, "live_alerts": False},
            )
        band = result.attrs[ERROR_MODEL_KEY]["galaxies"]["NGC1"]["bands"]
        (model,) = band.values()
        self.assertEqual((model["rho_source"], model["rho_reason"]), ("WHITE", "no-source"))


REAL_PSFCOMMON = Path(__file__).resolve().parent / "NGC3627" / "NGC3627-DR1-SPHEREx-MOSAIC-PSFCOMMON.fits"


@unittest.skipUnless(REAL_PSFCOMMON.is_file(), "real NGC 3627 PSFCOMMON cube is not available")
class SpherexRhoSourceTests(unittest.TestCase):
    def test_cube_planes_record_spherex_cube(self):
        from Spec7DT.utils.spherex_cube import SpherexMosaicImporter

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image_set = SpherexMosaicImporter().load(REAL_PSFCOMMON, channels=[0, 50])
        headers = image_set.header["NGC3627"]["SPHEREx"]
        self.assertEqual(len(headers), 2)
        for header in headers.values():
            self.assertEqual(header["RHOSRC"], "SPHEREX-CUBE")
            self.assertTrue(header["RHOPROV"].startswith("SPHEREx NOISE_CORR plane"))


if __name__ == "__main__":
    unittest.main()
