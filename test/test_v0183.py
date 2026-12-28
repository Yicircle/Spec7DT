"""Spec7DT 0.18.3: sky term with little sky, m375w floor, CCM89 range, kernel solves, ext_* columns,
aperture source, stacked point sources."""

import contextlib
import io
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from Spec7DT.manipulation.reddening import Reddening
from Spec7DT.noise.calibration import calibration_floor
from Spec7DT.psf import stack
from Spec7DT.reduction import PSF_safe
from Spec7DT.reduction.PSF import PointSpreadFunction
from Spec7DT.reduction.PSF_safe import SafePSFConfig
from Spec7DT.utils import reporting
from Spec7DT.utils.utility import useful_functions
from test_v018 import _ELLIPSE, _DEC0, _RA0, _grid_header, _runtime_messages, _sky_region_set, _star_field

HEADER_CARDS = {"BLKB16": 1.1881, "NCORR16": 3.3798, "SIG_SKY": 0.143223, "PXSCLIN": 0.505,
                "ZPUSED": 23.9, "EXTAMAG": 0.1}


def _large_galaxy_resolver():
    """An R25 so large that no bin lies beyond r0 R25."""
    from Spec7DT.utils.metadata import GalaxyMetadataResolver

    record = {"ra": _RA0, "dec": _DEC0, **_ELLIPSE, "r25_arcsec": 5000.0}
    return GalaxyMetadataResolver(metadata={"NGC1": record}, config={"use_remote": False, "cache": False})


class LittleSkyTests(unittest.TestCase):
    """B1: fewer than 16 sky bins must not drop the header sigma_b and max(ERR_CHI, 1)."""

    def _run(self, image_set, terms, resolver=None):
        from Spec7DT.reduction.background import residualBackgroundSubtraction

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            product = residualBackgroundSubtraction(
                image_set,
                background_config={"residual_region": "r25"},
                error_model_config={"background_term": terms} if terms else {},
                metadata_resolver=resolver or _large_galaxy_resolver(),
            )
        return product, _runtime_messages(caught)

    def test_header_term_applies_without_sky_bins(self):
        image_set, _ = _sky_region_set(header_cards=HEADER_CARDS)
        before = np.array(image_set.data["NGC1"]["7DT"]["m500"])
        product, messages = self._run(image_set, ("7DT",))
        header = image_set.header["NGC1"]["7DT"]["m500"]
        native = np.sqrt(0.1881 * 3.3798 * 1.12**2 * 0.143223**2 / 256.0)
        expected = native * (18.45 / 0.505) ** 2 * 10 ** (-0.4 * (23.9 - 16.4)) * 10**0.04
        self.assertEqual(header["SKYNBIN"], 0)
        self.assertEqual(header["SIGBSRC"], "header")
        self.assertAlmostEqual(header["SIGBGRID"] / expected, 1.0, delta=1e-6)
        self.assertAlmostEqual(header["DELTA0"], header["SIGBGRID"])
        self.assertAlmostEqual(header["ERRCHIF"], 1.12)
        # No constant was measured or subtracted.
        self.assertNotIn("SKYCONST", header)
        self.assertNotIn("RBGALG", header)
        np.testing.assert_array_equal(image_set.data["NGC1"]["7DT"]["m500"], before)
        self.assertEqual(product.data["NGC1/7DT/m500"]["algorithm"], "none")
        self.assertTrue(any("no residual constant is subtracted" in m and "trim_size" in m
                            for m in messages), messages)
        # The band without the term is left alone.
        self.assertNotIn("SKYNBIN", image_set.header["NGC1"]["SPHEREx"]["D1_0750"])
        self.assertNotIn("NGC1/SPHEREx/D1_0750", product.data)

    def test_err_chi_applies_without_header_cards(self):
        image_set, _ = _sky_region_set()
        _, messages = self._run(image_set, ("7DT",))
        header = image_set.header["NGC1"]["7DT"]["m500"]
        self.assertAlmostEqual(header["ERRCHIF"], 1.12)
        self.assertNotIn("SIGBGRID", header)
        self.assertTrue(any("header fallback is not available" in m for m in messages), messages)

    def test_without_the_term_nothing_is_written(self):
        image_set, _ = _sky_region_set(header_cards=HEADER_CARDS)
        product, messages = self._run(image_set, None)
        self.assertEqual(product.data, {})
        self.assertNotIn("SKYNBIN", image_set.header["NGC1"]["7DT"]["m500"])
        self.assertTrue(any("sky bins beyond" in m for m in messages), messages)

    def test_few_bins_never_give_a_local_sigma(self):
        # 15 bins of 9x9 pixels are 1215 registered pixels, but still too few bins.
        image_set, _ = _sky_region_set(header_cards=HEADER_CARDS)
        for bands in image_set.header["NGC1"].values():
            for header in bands.values():
                header["BINSIZE"] = 9
        before = np.array(image_set.data["NGC1"]["7DT"]["m500"])
        keep = np.zeros((120, 120), dtype=bool)
        keep[0, :15] = True
        with mock.patch("Spec7DT.reduction.sky_region.elliptical_radius",
                        return_value=np.where(keep, 10.0, 0.0)), \
                mock.patch("Spec7DT.reduction.sky_region.common_source_mask", return_value=None):
            self._run(image_set, ("7DT",))
        header = image_set.header["NGC1"]["7DT"]["m500"]
        self.assertEqual((header["SKYNBIN"], header["SIGBSRC"]), (15, "header"))
        self.assertNotIn("SKYCONST", header)
        np.testing.assert_array_equal(image_set.data["NGC1"]["7DT"]["m500"], before)


class WideBandFloorTests(unittest.TestCase):
    """B2: 'w' (wide) 7DT names follow the same 400 nm rule as the medium bands."""

    def test_m375w_gets_the_blue_floor(self):
        header = {"EZP_AUTO": 0.003}
        for band, expected in (("m375w", 0.015), ("M375W", 0.015), ("m386", 0.015), ("m400", 0.015),
                               ("u", 0.015), ("m425w", 0.01), ("m466w", 0.01), ("m692w", 0.01),
                               ("m710w", 0.01), ("m769w", 0.01), ("m832w", 0.01), ("m425", 0.01),
                               ("g", 0.01)):
            with self.subTest(band=band):
                self.assertEqual(calibration_floor("7DT", band, header), (expected, "7DT:minimum"))


class Ccm89RangeTests(unittest.TestCase):
    """B4: a band is judged by its response, not by the end of its tabulated curve."""

    def _dered(self, wave, resp):
        image = np.ones((4, 4), dtype=np.float32)
        header = fits.Header()
        updates = {}
        image_set = SimpleNamespace(
            update_data=lambda data, *key: updates.__setitem__("data", data),
            update_error=lambda data, *key: updates.__setitem__("error", data),
            update_header=lambda new, *key: None,
        )
        reddening = Reddening()
        curve = (np.asarray(wave, float), np.asarray(resp, float))
        with mock.patch.object(Reddening, "galactic_ebv", return_value=(0.06, "manual")), \
                mock.patch.object(Reddening, "get_resp_curve", return_value=curve), \
                mock.patch("Spec7DT.manipulation.reddening.useful_functions.get_sky_loc",
                           return_value=(1.0, 2.0)), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reddening.dered(image, header, 0.1 * image, "NGC1", "SPHEREx", "m2445", image_set)
        return header, updates, _runtime_messages(caught)

    def test_out_of_band_leakage_does_not_exclude_a_band(self):
        wave = np.linspace(22000.0, 43000.0, 2101)
        resp = np.exp(-0.5 * ((wave - 24500.0) / 250.0) ** 2) + 1e-4
        header, updates, messages = self._dered(wave, resp)
        self.assertEqual(header["EXTCORR"], "CCM89 RV=3.1")
        x = 1e4 / 24500.0
        expected = 0.06 * 3.1 * (0.574 - 0.527 / 3.1) * x**1.61
        self.assertAlmostEqual(header["EXTAMAG"] / expected, 1.0, delta=0.02)
        np.testing.assert_allclose(updates["data"], 10 ** (0.4 * header["EXTAMAG"]), rtol=1e-6)
        self.assertEqual(messages, [])

    def test_response_beyond_the_limit_is_still_skipped(self):
        wave = np.linspace(22000.0, 43000.0, 2101)
        resp = np.exp(-0.5 * ((wave - 32900.0) / 300.0) ** 2) + 1e-4
        header, updates, messages = self._dered(wave, resp)
        self.assertEqual(header["EXTCORR"], "none: outside CCM89 range")
        self.assertNotIn("EXTAMAG", header)
        self.assertEqual(updates, {})
        self.assertTrue(any("CCM89 range" in m for m in messages), messages)

    def test_a_band_inside_the_range_is_unchanged(self):
        wave = np.linspace(6300.0, 6700.0, 81)
        resp = np.ones_like(wave)
        header, _, _ = self._dered(wave, resp)
        reddening = Reddening()
        reddening.ebv = 0.06
        self.assertEqual(header["EXTAMAG"], float(reddening._calculate_mean_extinction(wave, resp)))

    def test_spherex_channels(self):
        from Spec7DT.handlers.filter_handler import Filters
        from Spec7DT.handlers.spherex_response import register_spherex_filter

        inside = {}
        for detector, subchannel in ((3, 17), (4, 1), (4, 11), (4, 12), (4, 17), (5, 1)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                curve = register_spherex_filter(Filters, detector=detector, subchannel=subchannel)
            used = curve.response != 0
            samples, _ = Reddening._ccm89_samples(curve.wavelength[used], curve.response[used])
            inside[(detector, subchannel)] = samples is not None
        self.assertEqual(inside, {(3, 17): True, (4, 1): True, (4, 11): True,
                                  (4, 12): False, (4, 17): False, (5, 1): False})


class EdgeMassSkipTests(unittest.TestCase):
    """B3: an edge-mass-only failure goes to the next size; the largest size tries everything."""

    def _run(self, metrics_of, **config):
        config = SafePSFConfig(max_kernel_size=21, **config)
        calls = []
        delta = np.zeros((61, 61))
        delta[30, 30] = 1.0

        def solve(source, target, size, regularization):
            calls.append((size, regularization))
            kernel = np.zeros((size, size))
            kernel[size // 2, size // 2] = 1.0
            return kernel, np.asarray(source, dtype=float)

        def metrics(kernel, matched, target):
            base = {"kernel_min": 0.0, "kernel_sum_error": 0.0, "kernel_centroid": 0.0,
                    "kernel_edge_mass": 0.0, "ee_max_error": 0.0, "l1_error": 0.0}
            return {**base, **metrics_of(*calls[-1])}

        with mock.patch.object(PSF_safe, "_solve_kernel", side_effect=solve), \
                mock.patch.object(PSF_safe, "_kernel_metrics", side_effect=metrics):
            status, _, coarse_max, edge = PSF_safe._binned_kernel_attempt(
                [delta], [delta], [1.0], 3 * 13, 3, config
            )
        return status, calls, coarse_max, edge

    def test_edge_only_failure_skips_the_weaker_regularizations(self):
        status, calls, _, _ = self._run(
            lambda size, reg: {"kernel_edge_mass": 2e-4 if size < 17 else 0.0})
        self.assertEqual(status, "ok")
        self.assertEqual(calls, [(13, 1e-2), (17, 1e-2)])

    def test_other_failures_still_try_every_regularization(self):
        status, calls, _, _ = self._run(lambda size, reg: {"l1_error": 0.5 if reg > 1e-5 else 0.0})
        self.assertEqual(status, "ok")
        self.assertEqual(calls, [(13, 1e-2), (13, 1e-4), (13, 1e-6)])

    def test_edge_and_other_failure_is_not_skipped(self):
        _, calls, _, _ = self._run(lambda size, reg: {"kernel_edge_mass": 2e-4, "l1_error": 0.5})
        self.assertEqual([size for size, _ in calls], [13] * 3 + [17] * 3 + [21] * 3)

    def test_largest_size_tries_every_regularization(self):
        status, calls, coarse_max, edge = self._run(
            lambda size, reg: {"kernel_edge_mass": 3e-4 if reg > 1e-5 else 2e-4})
        self.assertEqual((status, coarse_max), ("failed", 21))
        self.assertEqual(calls, [(13, 1e-2), (17, 1e-2), (21, 1e-2), (21, 1e-4), (21, 1e-6)])
        self.assertAlmostEqual(edge, 2e-4)

    def test_real_7dt_kernel_needs_two_solves(self):
        # 2.4" 7DT Gaussian -> SPHEREx target (NGC1087): 41 px fails on the edge mass only.
        from Spec7DT.psf.models import PixelSampling
        from Spec7DT.reduction.PSF_safe import SafePointSpreadFunction, _validate_psf
        from Spec7DT.utils.spherex_cube import spherex_prf

        config = SafePSFConfig()
        source = SafePointSpreadFunction._analytic_model(2.4, 0.505, config)
        target = _validate_psf(spherex_prf(1.187, 5), PixelSampling.isotropic(6.15 / 5), "wide")
        sizes = []
        original = PSF_safe._solve_kernel

        def solve(source_, target_, size, regularization):
            sizes.append((size, regularization))
            return original(source_, target_, size, regularization)

        with mock.patch.object(PSF_safe, "_solve_kernel", side_effect=solve):
            _, _, _, metrics = SafePointSpreadFunction._match_one(
                source, target, PixelSampling.isotropic(0.505), config
            )
        self.assertTrue(PSF_safe._passes_qc(metrics, config))
        self.assertEqual({reg for _, reg in sizes}, {1e-2})
        self.assertLessEqual(len(sizes), 3)


class ExtinctionColumnTests(unittest.TestCase):
    """B5: Galactic extinction per band in the ERRMODEL table."""

    def test_round_trip(self):
        from Spec7DT.utils.file_generator import (
            ERROR_MODEL_KEY, _error_model_hdus, inputGenerator, read_catalog_error_model,
        )
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        data = np.full((3, 4), 5.0, dtype=np.float32)
        cards = {
            "A": {"EXTCORR": "CCM89 RV=3.1", "EXTEBV": 0.03, "EXTMAP": "SFDx0.86", "EXTAMAG": 0.07},
            "B": {"EXTCORR": "none: outside CCM89 range"},
            "C": {},
        }
        for band, values in cards.items():
            header = fits.Header(_grid_header(data.shape, 1.0))
            header.update(values)
            image_set.add_array(data, header, galaxy_name="G", observatory="OBS", band=band,
                                error=0.1 * data, ensure_filter=False)
        resolver = mock.Mock()
        resolver.get_redshift.return_value = 0.01
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = inputGenerator.dataframe_generator(image_set, "cigale", metadata_resolver=resolver)
        model = df.attrs[ERROR_MODEL_KEY]
        columns = {entry["band"]: name for name, entry in model["galaxies"]["G"]["bands"].items()}
        hdus = _error_model_hdus(
            model, ["G"], {"G": [("OBS", b, columns[b], columns[b] + "_err") for b in "ABC"]})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cat.fits"
            fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path)
            restored = read_catalog_error_model(path)["galaxies"]["G"]["bands"]
            # A catalogue written before 0.18.3 has no ext_* columns.
            with fits.open(path) as hdul:
                old = fits.BinTableHDU.from_columns(
                    [c for c in hdul[1].columns if not c.name.startswith("ext_")], header=None,
                    name=hdul[1].name)
                for key in ("EMGAL", "EMVER", "EMNY", "EMNX", "EMSYSERR", "EMCORTOT"):
                    old.header[key] = hdul[1].header[key]
                older = Path(tmpdir) / "old.fits"
                fits.HDUList([fits.PrimaryHDU(), old]).writeto(older)
            before = read_catalog_error_model(older)["galaxies"]["G"]["bands"]
        fields = ("ext_status", "ext_ebv", "ext_map", "ext_amag")
        self.assertEqual([restored[columns["A"]][f] for f in fields], ["CCM89 RV=3.1", 0.03, "SFDx0.86", 0.07])
        self.assertEqual([restored[columns["B"]][f] for f in fields],
                         ["none: outside CCM89 range", None, None, None])
        self.assertEqual([restored[columns["C"]][f] for f in fields], [None] * 4)
        for band in "ABC":
            self.assertEqual({f: model["galaxies"]["G"]["bands"][columns[band]][f] for f in fields},
                             {f: restored[columns[band]][f] for f in fields})
        self.assertFalse(any(f in before[columns["A"]] for f in fields))


class MissingPsfLibraryTests(unittest.TestCase):
    """C4: the missing PSF library is a note, not a warning."""

    def setUp(self):
        patcher = mock.patch("Spec7DT.reduction.PSF.resources.files",
                             side_effect=ModuleNotFoundError("No module named 'psfs'"))
        patcher.start()
        self.addCleanup(patcher.stop)
        notes = mock.patch.object(reporting, "_PRINTED_NOTES", set())
        notes.start()
        self.addCleanup(notes.stop)

    def test_note_is_printed_once_outside_a_pipeline(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for band in ("m400", "m425", "m450"):
                self.assertIsNone(PointSpreadFunction.get_predefined_model("7DT", band))
        self.assertEqual(out.getvalue().count("The optional PSF library"), 1)
        self.assertEqual(_runtime_messages(caught), [])


class ApertureSourceTests(unittest.TestCase):
    """The aperture is measured on the source at the galaxy's position, not on the largest one."""

    def _image(self, galaxy=True):
        y, x = np.indices((80, 80))
        image = np.random.default_rng(3).normal(0.0, 0.01, (80, 80))
        image += 50.0 * np.exp(-0.5 * ((x - 14) ** 2 + (y - 64) ** 2) / 5.0**2)      # bright star
        if galaxy:
            image += 3.0 * np.exp(-0.5 * (((x - 40) / 4.0) ** 2 + ((y - 40) / 2.5) ** 2))
        return image

    def _run(self, function, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = function(*args, **kwargs)
        return result, _runtime_messages(caught), out.getvalue()

    def test_source_at_the_position_is_used(self):
        radius = useful_functions.get_galaxy_radius
        (x, y, *_), messages, _ = self._run(radius, self._image())
        self.assertAlmostEqual(np.hypot(x - 14, y - 64), 0.0, delta=0.5)       # the largest source
        (x, y, a, b, _), messages, text = self._run(radius, self._image(), position=(40.0, 40.0))
        self.assertAlmostEqual(np.hypot(x - 40, y - 40), 0.0, delta=0.5)
        self.assertGreater(a, b)
        self.assertEqual(messages, [])
        self.assertIn("a larger source", text)

    def test_no_source_at_the_position_alerts(self):
        (x, y, *_), messages, _ = self._run(
            useful_functions.get_galaxy_radius, self._image(galaxy=False), position=(40.0, 40.0))
        self.assertAlmostEqual(np.hypot(x - 14, y - 64), 0.0, delta=0.5)
        self.assertTrue(any("No source is detected at the galaxy's position" in m for m in messages))

    def test_nearest_segment_within_three_pixels(self):
        labels = np.zeros((20, 20), dtype=int)
        labels[10, 13:16] = 4
        labels[2, 2] = 7
        self.assertEqual(useful_functions._segment_at(labels, (10.5, 10.0)), 4)
        self.assertIsNone(useful_functions._segment_at(labels, (9.5, 10.0)))

    def test_get_shape_uses_the_coordinate_of_the_galaxy(self):
        from Spec7DT.division.cutout import CutRegion
        from Spec7DT.utils.metadata import GalaxyMetadataResolver

        header = _grid_header((80, 80), 18.45)
        coord = WCS(header).celestial.pixel_to_world(40, 40)
        resolver = GalaxyMetadataResolver(
            metadata={"NGC1": {"ra": coord.ra.deg, "dec": coord.dec.deg}}, config={"use_remote": False, "cache": False, "warn": False})
        for kwargs, centre, alert in (
            ({"header": header, "metadata_resolver": resolver}, (40, 40), False),
            ({}, (14, 64), True),
        ):
            image_set = SimpleNamespace(cutout_shape=None)
            product, messages, _ = self._run(
                CutRegion.get_shape, None, self._image(), "NGC1", "7DT", "m500", image_set, 2, **kwargs)
            offset = np.hypot(product.data["x"] - centre[0], product.data["y"] - centre[1])
            self.assertLess(offset, 0.5)
            self.assertEqual(any("position in the image is not known" in m for m in messages), alert)


class StackPointSourceTests(unittest.TestCase):
    """Extended sources do not enter the stacked ePSF."""

    def test_locus_ignores_a_tail_of_extended_sources(self):
        rng = np.random.default_rng(5)
        stars = 1.4 * np.exp(rng.normal(0.0, 0.03, 60))
        galaxies = 1.4 * np.exp(rng.uniform(0.35, 1.2, 40))
        keep, centre = stack._point_source_locus(np.concatenate([galaxies, stars]))
        self.assertAlmostEqual(centre / 1.4, 1.0, delta=0.05)
        self.assertFalse(keep[:40].any())
        self.assertGreaterEqual(keep[40:].sum(), 58)

    def test_bright_extended_sources_are_rejected(self):
        image, _, _ = _star_field(n_stars=60, seed=8)
        y, x = np.indices((61, 61)) - 30
        blob = np.exp(-0.5 * (x**2 + y**2) / 4.0**2)
        rng = np.random.default_rng(8)                       # _star_field's own positions
        rng.normal(0.0, 1.0, image.shape)
        taken = []
        while len(taken) < 60:
            cy, cx = rng.integers(80, 820), rng.integers(80, 820)
            if all(abs(cy - ty) > 70 or abs(cx - tx) > 70 for ty, tx in taken):
                taken.append((cy, cx))
                rng.uniform(2e4, 6e4)
        for cy, cx in taken[:15]:                            # 15 of 60 become bright and extended
            image[cy - 30:cy + 31, cx - 30:cx + 31] += 2.0e4 * blob
        keywords = dict(fwhm_arcsec=1.7, radius_arcsec=14.0, norm_radius_arcsec=11.0,
                        growth_radii_arcsec=(4.0, 6.0), min_stars=20)
        clean, _ = stack.build_stacked_epsf(_star_field(n_stars=60, seed=8)[0], 0.5, **keywords)
        psf, info = stack.build_stacked_epsf(image, 0.5, **keywords)
        self.assertEqual(info["skipped"]["extended"], 15)
        self.assertEqual(info["stars"], info["candidates"] - 15)
        self.assertLess(np.abs(psf - clean).sum(), 0.02)


if __name__ == "__main__":
    unittest.main()
