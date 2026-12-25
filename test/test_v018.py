"""Spec7DT 0.18: operational changes (P6), effective gain, and later 0.18 items."""
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from Spec7DT.noise.poisson import add_poisson_term, effective_gain, effective_gain_marker
from Spec7DT.reduction.registration import Register


def _wcs_header(shape=(20, 20), scale_deg=1.4e-4, crval=(10.0, 20.0)):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    wcs.wcs.cdelt = np.array([-scale_deg, scale_deg])
    wcs.wcs.crval = list(crval)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, shape[1], shape[0]
    return header


def _runtime_messages(caught):
    return [str(item.message) for item in caught if issubclass(item.category, RuntimeWarning)]


class _Process:
    def __init__(self, returncode=0):
        self.stdout = iter(())
        self.returncode = returncode

    def wait(self):
        return self.returncode


class SwarpThreadTests(unittest.TestCase):
    def _command(self, env, **kwargs):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            manifest = run_dir / "G.list"
            manifest.write_text("inputs/0000-7DT-m650.fits\n", encoding="utf-8")
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch("Spec7DT.reduction.registration.subprocess.Popen",
                               return_value=_Process()) as popen:
                for name in ("OMP_NUM_THREADS", Register.SWARP_THREADS_ENV):
                    if name not in env:
                        os.environ.pop(name, None)
                Register.swarp(input_list=manifest, dump_dir=run_dir, **kwargs)
            return popen.call_args.args[0]

    def test_nthreads_follows_omp_num_threads(self):
        command = self._command({"OMP_NUM_THREADS": "3"})
        index = command.index("-NTHREADS")
        self.assertEqual(command[index + 1], "3")

    def test_nested_omp_value_uses_the_first_level(self):
        command = self._command({"OMP_NUM_THREADS": "4,2"})
        self.assertEqual(command[command.index("-NTHREADS") + 1], "4")

    def test_unset_or_invalid_keeps_the_config_value(self):
        self.assertNotIn("-NTHREADS", self._command({}))
        self.assertNotIn("-NTHREADS", self._command({"OMP_NUM_THREADS": "many"}))

    def test_explicit_nthreads_wins_and_is_validated(self):
        command = self._command({"OMP_NUM_THREADS": "1"}, nthreads=8)
        self.assertEqual(command[command.index("-NTHREADS") + 1], "8")
        with self.assertRaises(ValueError):
            self._command({}, nthreads=0)

    def test_spec7dt_swarp_threads_comes_before_omp_num_threads(self):
        command = self._command({"OMP_NUM_THREADS": "1", "SPEC7DT_SWARP_THREADS": "12"})
        self.assertEqual(command[command.index("-NTHREADS") + 1], "12")
        command = self._command({"SPEC7DT_SWARP_THREADS": "6"}, nthreads=2)
        self.assertEqual(command[command.index("-NTHREADS") + 1], "2")

    def test_invalid_spec7dt_swarp_threads_alerts_and_falls_back(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            command = self._command({"OMP_NUM_THREADS": "3", "SPEC7DT_SWARP_THREADS": "0"})
        self.assertEqual(command[command.index("-NTHREADS") + 1], "3")
        self.assertTrue(any("SPEC7DT_SWARP_THREADS" in m for m in _runtime_messages(caught)))


class FrameCountTests(unittest.TestCase):
    """Form 2, item 6: IMGnnnnn cards count frames after NCOMBINE; the EXPTIME rule warns."""

    REAL_M500 = Path(__file__).resolve().parent / "NGC3627_ZPtot" / "NGC3627-7DT-m500.fits"

    @staticmethod
    def _header(n_img=0, n_file=0, ncombine=None, effective=False):
        header = fits.Header()
        header["EXPTIME"] = 7200.0
        header["EGAIN"] = (273.0, "Effective EGAIN for coadded image" if effective else "e-/ADU")
        header["COMBINET"] = "MEDIAN"
        for index in range(n_img):
            header[f"IMG{index:05d}"] = f"frame_{index}_60s.fits"
        for index in range(1, n_file + 1):
            header[f"FILE{index:04d}"] = f"frame_{index}.fits"
        if ncombine is not None:
            header["NCOMBINE"] = ncombine
        return header

    def test_img_cards_come_after_ncombine_and_before_file_cards(self):
        from Spec7DT.noise.poisson import effective_gain, header_frame_count

        self.assertEqual(header_frame_count(self._header(n_img=120, n_file=55)), (120.0, "IMG cards"))
        self.assertEqual(header_frame_count(self._header(n_img=120, ncombine=90)), (90.0, "NCOMBINE"))
        self.assertEqual(header_frame_count(self._header(n_file=55)), (55.0, "FILE cards"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gain, n_frames, t_frame, notes = effective_gain(self._header(n_img=120), "7DT")
        self.assertEqual((n_frames, t_frame), (120.0, 60.0))
        self.assertIn("frame count from header IMG cards", notes)
        self.assertAlmostEqual(gain, 2.0 / np.pi * 120 * 273.0)

    def test_rule_warns_only_when_it_sets_the_gain(self):
        from Spec7DT.noise.poisson import add_poisson_term, effective_gain

        with self.assertWarnsRegex(RuntimeWarning, r"7DT/m500: .*EXPTIME rule \(7200 s = 72 x 100 s\)"):
            _, n_frames, _, _ = effective_gain(self._header(), "7DT", band="m500")
        self.assertEqual(n_frames, 72.0)
        # An effective EGAIN does not use the frame count: no warning, NFRAMES says "EXPTIME rule".
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gain, *_ = effective_gain(self._header(effective=True), "7DT", band="m500")
            _, cards = add_poisson_term(np.ones((4, 4), np.float32), np.ones((4, 4), np.float32),
                                        self._header(effective=True), "7DT", band="m500")
        self.assertEqual(gain, 273.0)
        self.assertIn("EXPTIME rule", cards["NFRAMES"][1])

    @unittest.skipUnless(REAL_M500.exists(), "PHANGS-7DT NGC3627 m500 not available")
    def test_real_phangs_7dt_header(self):
        from Spec7DT.noise.poisson import header_frame_count

        header = fits.getheader(self.REAL_M500)
        # 120 frames of 60 s; the EXPTIME rule would give 72 x 100 s.
        self.assertEqual(header_frame_count(header), (120.0, "IMG cards"))


class MissingErrorTextTests(unittest.TestCase):
    def test_missing_err_warning_names_the_missing_weight_term(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "NGC1-7DT-m500.fits"
            fits.writeto(path, np.ones((8, 8), np.float32), _wcs_header())
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                image_set.add_image(path)
        messages = [str(item.message) for item in caught]
        self.assertTrue(any("not found" in m and "1/weight" in m for m in messages), messages)


class RegisteredHeaderTests(unittest.TestCase):
    def test_swarp_metadata_cards_do_not_overwrite_the_product_header(self):
        original = _wcs_header()
        original["EXPTIME"] = 7200.0
        original["EGAIN"] = (273.0, "Effective EGAIN for coadded image (e-/ADU)")
        original["ZP_TOT"] = 23.1
        registered = _wcs_header(shape=(24, 24), scale_deg=1.7e-3)
        registered["EXPTIME"] = 1.0
        registered["GAIN"] = 0.0
        registered["SATURATE"] = 5.0e4
        registered["SOFTNAME"] = "SWarp"
        merged = Register._merge_registered_header(
            original, registered, shape=(24, 24), context="test")
        self.assertEqual(merged["EXPTIME"], 7200.0)
        self.assertEqual(merged["EGAIN"], 273.0)
        self.assertEqual(merged["ZP_TOT"], 23.1)
        for key in ("GAIN", "SATURATE", "SOFTNAME"):
            self.assertNotIn(key, merged)
        self.assertAlmostEqual(abs(merged["CDELT1"]), 1.7e-3)
        self.assertEqual((merged["NAXIS2"], merged["NAXIS1"]), (24, 24))


class EffectiveGainTests(unittest.TestCase):
    def _header(self, **cards):
        header = fits.Header()
        header["EXPTIME"] = 7200.0
        for key, value in cards.items():
            header[key] = value
        return header

    def test_phangs_egain_comment_is_taken_as_effective(self):
        header = self._header(EGAIN=(273.03, "Effective EGAIN for coadded image (e-/ADU)"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g_eff, _, _, notes = effective_gain(header, "7DT", band="m500")
        self.assertAlmostEqual(g_eff, 273.03)
        self.assertEqual(effective_gain_marker(header), "EGAIN comment")
        self.assertFalse(any("COMBINET" in m for m in _runtime_messages(caught)))
        self.assertTrue(any("effective gain" in note for note in notes))

    def test_producer_flags_and_gaineff_card(self):
        for cards, expected in (
            ({"EGAIN": 100.0, "GAINTYPE": "EFFECTIVE"}, 100.0),
            ({"EGAIN": 100.0, "EGAINEFF": True}, 100.0),
            ({"EGAIN": 100.0, "GAINEFF": 250.0}, 250.0),
        ):
            g_eff = effective_gain(self._header(**cards), "7DT")[0]
            self.assertAlmostEqual(g_eff, expected, msg=str(cards))

    def test_gain_mismatch_warns_and_keeps_egain(self):
        header = self._header(EGAIN=(273.0, "Effective EGAIN for coadded image"), GAIN=1.2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g_eff = effective_gain(header, "7DT", band="m500")[0]
        self.assertAlmostEqual(g_eff, 273.0)
        self.assertTrue(any("GAIN=1.2" in m and "EGAIN is used" in m
                            for m in _runtime_messages(caught)))

    def test_without_marker_the_frame_rule_is_unchanged(self):
        header = self._header(EGAIN=(2.0, "Gain"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g_eff, n_frames, _, _ = effective_gain(header, "7DT")
        self.assertAlmostEqual(n_frames, 72.0)
        self.assertAlmostEqual(g_eff, 2.0 / np.pi * 72.0 * 2.0)
        self.assertTrue(any("COMBINET" in m for m in _runtime_messages(caught)))

    def test_config_override_wins_and_gainsrc_is_recorded(self):
        header = self._header(EGAIN=(273.0, "Effective EGAIN for coadded image"))
        signal = np.full((3, 3), 100.0, np.float32)
        error = np.ones((3, 3), np.float32)
        _, cards = add_poisson_term(error, signal, header, "7DT")
        self.assertEqual(cards["GAINSRC"][0], "EGAIN comment")
        self.assertAlmostEqual(cards["GAINEFF"][0], 273.0)
        _, cards = add_poisson_term(error, signal, header, "7DT",
                                    config={"effective_gain": {"7DT": 50.0}})
        self.assertEqual(cards["GAINSRC"][0], "config")
        self.assertAlmostEqual(cards["GAINEFF"][0], 50.0)


def _write_product(folder, name="NGC1-7DT-m650", shape=(120, 160), scale_arcsec=1.0, err=True,
                   err_shape=None, noisecor=False):
    header = _wcs_header(shape, scale_deg=scale_arcsec / 3600.0)
    header["FILTER"] = "m650"
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    data = (1000.0 * yy + xx).astype(np.float32)
    hdus = [fits.PrimaryHDU(data, header)]
    if noisecor:
        rho = np.zeros((3, 3))
        rho[1, 1] = 1.0
        rho[1, 0] = rho[1, 2] = 0.3
        hdus.append(fits.ImageHDU(rho, name="NOISECOR"))
    path = Path(folder) / f"{name}.fits"
    fits.HDUList(hdus).writeto(path)
    if err:
        err_data = np.full(err_shape or shape, 0.5, np.float32)
        if err_shape is None:
            err_data = (data * 0.001).astype(np.float32) + 0.5
        fits.writeto(Path(folder) / f"{name}_err.fits", err_data, header)
    return path, data, header


class WindowLoadingTests(unittest.TestCase):
    def setUp(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet, ImageQuery
        from Spec7DT.utils.window import ImageWindow

        self.GalaxyImageSet, self.ImageQuery, self.ImageWindow = GalaxyImageSet, ImageQuery, ImageWindow

    def test_box_window_cuts_flux_and_error_with_consistent_wcs(self):
        from astropy import units as u

        with tempfile.TemporaryDirectory() as tmpdir:
            path, data, header = _write_product(tmpdir, noisecor=True)
            center = WCS(header).pixel_to_world(100, 50)
            window = self.ImageWindow.box(center, 40 * u.arcsec, margin=10 * u.arcsec)
            image_set = self.ImageQuery.queryAllImages(str(Path(tmpdir) / "*.fits"), window=window)
        cut = image_set.data["NGC1"]["7DT"]["m650"]
        cut_header = image_set.header["NGC1"]["7DT"]["m650"]
        error = image_set.error["NGC1"]["7DT"]["m650"]
        y0, y1, x0, x1 = (int(v) for v in cut_header["WINDOW"].strip("[]").replace(":", ",").split(","))
        self.assertEqual(cut.shape, (y1 - y0, x1 - x0))
        self.assertLess(cut.size, data.size)
        np.testing.assert_array_equal(cut, data[y0:y1, x0:x1])
        np.testing.assert_allclose(error, data[y0:y1, x0:x1] * 0.001 + 0.5, rtol=1e-6)
        self.assertEqual(cut_header["WINORIG"], "120x160")
        sky = WCS(cut_header).pixel_to_world(5, 7)
        self.assertLess(sky.separation(WCS(header).pixel_to_world(x0 + 5, y0 + 7)).arcsec, 1e-6)
        self.assertLess(WCS(cut_header).world_to_pixel(center)[0] - (100 - x0), 1e-6)
        self.assertTrue(image_set.has_noise_correlation("NGC1", "7DT", "m650"))
        # 20" half-width + 10" margin at 1"/px, rounded outwards.
        self.assertTrue(59 <= cut.shape[1] <= 63)

    def test_window_from_an_image_set_and_mapping(self):
        from astropy import units as u

        with tempfile.TemporaryDirectory() as tmpdir:
            path, data, header = _write_product(tmpdir, shape=(400, 500))
            reference = self.GalaxyImageSet(auto_ensure_filters=False)
            ref_header = _wcs_header((10, 10), scale_deg=3.0 / 3600.0,
                                     crval=tuple(WCS(header).pixel_to_world_values(250, 200)))
            reference.add_array(np.ones((10, 10), np.float32), ref_header, galaxy_name="NGC1",
                                observatory="SPHEREx", band="m955", ensure_filter=False)
            from_set = self.ImageQuery.queryAllImages(str(path), window=reference)
            mapped = self.ImageQuery.queryAllImages(
                str(path), window={"NGC2": self.ImageWindow.box(WCS(header).pixel_to_world(1, 1), 5)})
        cut = from_set.data["NGC1"]["7DT"]["m650"]
        # 30" field + 2' default margin on each side = about 270" at 1"/px.
        self.assertIn("WINDOW", from_set.header["NGC1"]["7DT"]["m650"])
        self.assertTrue(265 <= cut.shape[0] <= 275 and 265 <= cut.shape[1] <= 275, cut.shape)
        self.assertNotIn("WINDOW", mapped.header["NGC1"]["7DT"]["m650"])
        self.assertEqual(mapped.data["NGC1"]["7DT"]["m650"].shape, (400, 500))

    def test_no_overlap_alerts_and_reads_whole_image(self):
        from astropy.coordinates import SkyCoord

        with tempfile.TemporaryDirectory() as tmpdir:
            path, data, header = _write_product(tmpdir)
            far = self.ImageWindow.box(SkyCoord(200.0, -40.0, unit="deg"), 1.0, margin=0.0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                image_set = self.ImageQuery.queryAllImages(str(path), window=far)
        self.assertEqual(image_set.data["NGC1"]["7DT"]["m650"].shape, (120, 160))
        self.assertTrue(any("does not overlap" in m for m in _runtime_messages(caught)))

    def test_error_file_of_another_shape_is_still_reported(self):
        from astropy import units as u

        with tempfile.TemporaryDirectory() as tmpdir:
            path, data, header = _write_product(tmpdir, err_shape=(60, 80))
            window = self.ImageWindow.box(WCS(header).pixel_to_world(80, 60), 30 * u.arcsec,
                                          margin=0 * u.arcsec)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                image_set = self.ImageQuery.queryAllImages(str(path), window=window)
        self.assertIsNone(image_set.error["NGC1"]["7DT"]["m650"])
        self.assertTrue(any("shape" in m for m in _runtime_messages(caught)))



def _write_noise_product(folder, *, err=True):
    """7DT-like product whose _err header and NOISECOR HDU carry the PHANGS-7DT cards."""
    path, data, header = _write_product(folder, err=False)
    with fits.open(path, mode="update") as hdul:
        rho = np.zeros((3, 3))
        rho[1, 1] = 1.0
        rho[1, 0] = rho[1, 2] = 0.3
        noisecor = fits.ImageHDU(rho, name="NOISECOR")
        noisecor.header["NCSRC"] = ("PHANGS-7DT pipeline-ACF", "noise-correlation provenance")
        noisecor.header["NCDEF"] = ("C(dx,dy)/C(0,0) at [c+dy,c+dx]", "c=(NAXIS1-1)/2")
        noisecor.header["NCLAGMAX"] = (1, "[px] largest |lag| stored")
        noisecor.header["NCSUM"] = (1.6, "sum(rho)")
        noisecor.header["NCORR2"] = (1.3, "of this rho")
        noisecor.header["ACF_FILE"] = ("NGC1_m650_7DT03_20240210_024727_7200s_coadd_acf.fits", "")
        noisecor.header["ACF_C00"] = (0.026, "[ADU^2] C(0,0) of the ACF")
        noisecor.header["NCCODE"] = ("ed89c971c91b", "code sha that wrote this HDU")
        noisecor.header["HISTORY"] = "PHANGS-7DT 1.2 (2026-12-23), make_phangs_7dt.py sha ed89c971c91b"
        hdul.append(noisecor)
    if err:
        err_header = header.copy()
        err_header["ERRTYPE"] = ("SIGMA", "1-sigma per pixel (not variance)")
        err_header["ERR_CHI"] = (1.117, "4sig-clipped std(flux/err), blank sky")
        err_header["SIG_SKY"] = (0.143223, "[ADU] median error on blank sky")
        err_header["ACF_FILE"] = ("NGC1_m650_7DT03_20240210_024727_7200s_coadd_acf.fits", "")
        for n, value in ((2, 1.4932), (4, 1.9423), (8, 2.6591), (16, 3.3798)):
            err_header[f"NCORR{n}"] = (value, f"var({n}x{n} sum)/({n * n}*C00): correlation")
        for n, value in ((2, 0.9985), (16, 0.9867)):
            err_header[f"BLKR{n}"] = (value, "meas/pred var, local bkg removed")
        for n, value in ((2, 1.0067), (16, 1.1881)):
            err_header[f"BLKB{n}"] = (value, "meas/pred var, with bkg residual")
        err_header["FLUXMAP"] = ("NGC1-7DT-m650.fits", "flux map of this error map")
        err_header["EXPTIME"] = (7200.0, "not a noise card")
        err_header["HISTORY"] = "PHANGS-7DT 1.1 (2026-12-23), make_phangs_7dt.py sha e389ae76"
        err_data = (data * 0.001).astype(np.float32) + 0.5
        fits.writeto(Path(folder) / "NGC1-7DT-m650_err.fits", err_data, err_header)
    return path


class ProductNoiseCardTests(unittest.TestCase):
    """Design item 17: _err and NOISECOR cards reach the band header and the error model."""

    def _load(self, folder, **kwargs):
        from Spec7DT.utils.file_handler import ImageQuery

        _write_noise_product(folder, **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ImageQuery.queryAllImages(str(Path(folder) / "*.fits"))

    def test_cards_are_copied_onto_the_band_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image_set = self._load(tmpdir)
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertAlmostEqual(header["ERR_CHI"], 1.117)
        self.assertTrue(header.comments["ERR_CHI"].startswith("[_err]"))
        self.assertEqual([header[f"NCORR{n}"] for n in (2, 4, 8, 16)], [1.4932, 1.9423, 2.6591, 3.3798])
        self.assertAlmostEqual(header["BLKB16"], 1.1881)
        self.assertAlmostEqual(header["BLKR2"], 0.9985)
        self.assertEqual(header["ERRFILE"], "NGC1-7DT-m650_err.fits")
        self.assertTrue(header["ERRHIST"].startswith("PHANGS-7DT 1.1"))
        self.assertNotIn("EXPTIME", header)
        # NOISECOR provenance under NC* keys; NCSRC stays the RHOPROV card.
        self.assertEqual(header["NCDEF"], "C(dx,dy)/C(0,0) at [c+dy,c+dx]")
        self.assertEqual(header["NCCODE"], "ed89c971c91b")
        self.assertAlmostEqual(header["NCSUM"], 1.6)
        self.assertEqual(header["NCACFFIL"], "NGC1_m650_7DT03_20240210_024727_7200s_coadd_acf.fits")
        self.assertTrue(header["NCHIST"].startswith("PHANGS-7DT 1.2"))
        self.assertEqual(header["RHOSRC"], "NOISECOR")
        self.assertEqual(header["RHOPROV"], "PHANGS-7DT pipeline-ACF")
        # Every card still fits in 80 columns (no astropy verification warning).
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            header.tostring()

    def test_ignored_or_missing_error_file_copies_nothing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image_set = self._load(tmpdir, err=False)
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertNotIn("ERR_CHI", header)
        self.assertNotIn("ERRFILE", header)
        self.assertIn("NCCODE", header)

    def test_error_model_and_errmodel_table_keep_the_cards(self):
        from Spec7DT.utils.file_generator import (
            _error_model_hdus,
            band_error_model,
            read_catalog_error_model,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            image_set = self._load(tmpdir)
            model = band_error_model(image_set, "NGC1", "7DT", "m650")
            noise = model["product_noise"]
            self.assertAlmostEqual(noise["ERR_CHI"], 1.117)
            self.assertAlmostEqual(noise["BLKB16"], 1.1881)
            self.assertEqual(noise["NCCODE"], "ed89c971c91b")
            self.assertEqual(noise["ERRFILE"], "NGC1-7DT-m650_err.fits")
            error_model = {"version": 1, "galaxies": {"NGC1": {"shape": [120, 160],
                                                              "bands": {"m650": model}}}}
            hdus = _error_model_hdus(error_model, ["NGC1"], {"NGC1": [("7DT", "m650", "m650", "m650_err")]})
            path = Path(tmpdir) / "cat.fits"
            fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path)
            restored = read_catalog_error_model(path)
        self.assertEqual(restored["galaxies"]["NGC1"]["bands"]["m650"]["product_noise"], noise)

    def test_checkpoint_keeps_the_cards(self):
        from Spec7DT.utils.checkpoint import CheckpointManager
        from Spec7DT.utils.pipeline import ImageProcessingPipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            image_set = self._load(tmpdir)
            pipeline = ImageProcessingPipeline(image_set, metadata_resolver=object())

            def add_one(image_set, image_data, galaxy_name, observatory, band):
                image_set.update_data(image_data + 1, galaxy_name, observatory, band)

            pipeline.add_step(add_one, step_name="Add One", step_id="add", mutates=("data",))
            manager = CheckpointManager.create(
                image_set,
                settings={"cat_type": "goyangyi", "pipeline_config": {}},
                step_plan=CheckpointManager.step_plan(pipeline.pipeline_steps),
                checkpoint_dir=Path(tmpdir) / "runs",
            )
            pipeline.execute(output_config={"progress": False}, checkpoint_manager=manager)
            resumed = CheckpointManager.resume(manager.output_dirs["NGC1"])
            header = resumed.image_set.header["NGC1"]["7DT"]["m650"]
        self.assertAlmostEqual(header["ERR_CHI"], 1.117)
        self.assertEqual(header["NCCODE"], "ed89c971c91b")
        self.assertAlmostEqual(header["NCORR16"], 3.3798)



def _rho_map(a1=0.3, a2=0.1, half=2):
    rho = np.zeros((2 * half + 1, 2 * half + 1))
    c = half
    rho[c, c] = 1.0
    rho[c, c - 1] = rho[c, c + 1] = rho[c - 1, c] = rho[c + 1, c] = a1
    rho[c - 1, c - 1] = rho[c - 1, c + 1] = rho[c + 1, c - 1] = rho[c + 1, c + 1] = a2
    return rho


def _write_supply_product(folder, *, main_rho=None, err_rho=None, err_cards=None, name="NGC1-7DT-m650",
                          flux_cards=None, err_extra=None, main_cards=None):
    """Product whose rho may sit in the flux file, the _err file or only in NCORRn cards."""
    header = _wcs_header((60, 80), scale_deg=1.0 / 3600.0)
    header["FILTER"] = "m650"
    data = np.random.default_rng(1).normal(0.0, 1.0, (60, 80)).astype(np.float32)
    err_header = header.copy()
    for key, value in (flux_cards or {}).items():
        header[key] = value
    hdus = [fits.PrimaryHDU(data, header)]
    if main_rho is not None:
        noisecor = fits.ImageHDU(main_rho, name="NOISECOR")
        for key, value in (main_cards or {}).items():
            noisecor.header[key] = value
        hdus.append(noisecor)
    path = Path(folder) / f"{name}.fits"
    fits.HDUList(hdus).writeto(path)
    for size, value in (err_cards or {}).items():
        err_header[f"NCORR{size}"] = value
    for key, value in (err_extra or {}).items():
        err_header[key] = value
    err_hdus = [fits.PrimaryHDU(np.full((60, 80), 0.5, np.float32), err_header)]
    if err_rho is not None:
        noisecor = fits.ImageHDU(err_rho, name="NOISECOR")
        noisecor.header["NCSRC"] = "err-provider"
        noisecor.header["NCCODE"] = "abc123"
        err_hdus.append(noisecor)
    fits.HDUList(err_hdus).writeto(Path(folder) / f"{name}_err.fits")
    return path


def _query(pattern, **kwargs):
    from Spec7DT.utils.file_handler import ImageQuery

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        image_set = ImageQuery.queryAllImages(str(pattern), **kwargs)
    return image_set, _runtime_messages(caught)


class FitBlockFactorTests(unittest.TestCase):
    def test_fit_reproduces_block_factors_of_a_smooth_rho(self):
        from Spec7DT.noise.correlation import NoiseCorrelation, fit_block_factors

        y, x = np.mgrid[-20:21, -20:21]
        truth = NoiseCorrelation.from_map(
            0.5 * (x == 0) * (y == 0) + 0.3 * np.exp(-(x**2 + y**2) / 2.0)
            + 0.2 * np.exp(-(x**2 + y**2) / 18.0), "truth")
        cards = {n: truth.block_factor(n) for n in (2, 4, 8, 16)}
        fitted, info = fit_block_factors(cards)
        self.assertEqual(fitted.rho.shape, (41, 41))
        self.assertLess(info["max_residual"], 0.03)
        for n in (3, 5, 12):
            self.assertAlmostEqual(fitted.block_factor(n) / truth.block_factor(n), 1.0, delta=0.05)
        # Isotropic and symmetric.
        np.testing.assert_allclose(fitted.rho, fitted.rho.T)
        np.testing.assert_allclose(fitted.rho, fitted.rho[::-1, ::-1])

    def test_fit_needs_two_sizes(self):
        from Spec7DT.noise.correlation import fit_block_factors

        with self.assertRaises(ValueError):
            fit_block_factors({2: 1.4})
        with self.assertRaises(ValueError):
            fit_block_factors({2: 1.4, 4: float("nan"), 1: 2.0})


class MeasureSkyTests(unittest.TestCase):
    def test_reports_galaxy_mask_and_refuses_too_little_sky(self):
        from Spec7DT.noise.correlation import measure_sky_noise_correlation

        rng = np.random.default_rng(4)
        image = rng.normal(0.0, 1.0, (900, 900))
        y, x = np.indices(image.shape)
        image += 40.0 * np.exp(-((x - 450) ** 2 + (y - 450) ** 2) / (2 * 80.0**2))
        rho, info = measure_sky_noise_correlation(image, max_lag=5)
        self.assertGreater(info["galaxy_mask_fraction"], 0.05)
        self.assertEqual(info["tile_size"], 300)
        self.assertAlmostEqual(rho.total(), 1.0, delta=0.1)
        with self.assertRaisesRegex(ValueError, "not enough source-free sky"):
            measure_sky_noise_correlation(image[:200, :200], max_lag=20)


class RhoSupplyTests(unittest.TestCase):
    """P1: NOISECOR > _err NOISECOR > ACF file > _err NCORRn fit > sky > white."""

    def test_error_file_noisecor_is_used_when_the_flux_file_has_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_supply_product(tmpdir, err_rho=_rho_map())
            image_set, messages = _query(Path(tmpdir) / "NGC1-7DT-m650.fits")
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertEqual(header["RHOSRC"], "NOISECOR-ERR")
        self.assertEqual(header["RHOPROV"], "err-provider")
        self.assertEqual(header["NCCODE"], "abc123")
        np.testing.assert_allclose(image_set.get_noise_correlation("NGC1", "7DT", "m650").rho, _rho_map())

    def test_flux_file_noisecor_wins_and_a_different_error_copy_alerts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_supply_product(tmpdir, main_rho=_rho_map(), err_rho=_rho_map(a1=0.2))
            image_set, messages = _query(Path(tmpdir) / "NGC1-7DT-m650.fits")
        self.assertEqual(image_set.header["NGC1"]["7DT"]["m650"]["RHOSRC"], "NOISECOR")
        np.testing.assert_allclose(image_set.get_noise_correlation("NGC1", "7DT", "m650").rho, _rho_map())
        self.assertTrue(any("differ" in m for m in messages), messages)

    def test_identical_copies_do_not_alert(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_supply_product(tmpdir, main_rho=_rho_map(), err_rho=_rho_map())
            _, messages = _query(Path(tmpdir) / "NGC1-7DT-m650.fits")
        self.assertFalse(any("differ" in m for m in messages), messages)

    def test_acf_file_from_the_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_supply_product(tmpdir, err_cards={2: 1.5, 4: 2.0, 8: 2.5, 16: 3.0})
            acf = Path(tmpdir) / "acf" / "m650_acf.fits"
            acf.parent.mkdir()
            fits.writeto(acf, 0.026 * _rho_map(0.25, 0.05))
            image_set, messages = _query(
                path, noise_correlation_files={"NGC1-7DT-m650": acf, "NGC9/7DT/m400": acf})
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertEqual((header["RHOSRC"], header["RHOPROV"]), ("ACF-FILE", "m650_acf.fits"))
        np.testing.assert_allclose(image_set.get_noise_correlation("NGC1", "7DT", "m650").rho,
                                   _rho_map(0.25, 0.05))
        # The key for another galaxy matched nothing.
        self.assertTrue(any("matched no loaded image" in m and "NGC9/7DT/m400" in m for m in messages))

    def test_acf_file_does_not_replace_a_noisecor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_supply_product(tmpdir, main_rho=_rho_map())
            acf = Path(tmpdir) / "acf.fits"
            fits.writeto(acf, _rho_map(0.25, 0.05))
            image_set, messages = _query(path, noise_correlation_files={("ngc1", "7dt", "M650"): acf})
        self.assertEqual(image_set.header["NGC1"]["7DT"]["m650"]["RHOSRC"], "NOISECOR")
        self.assertTrue(any("acf.fits is not used" in m for m in messages), messages)

    def test_ncorr_cards_are_fitted_when_nothing_else_is_given(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cards = {2: 1.4932, 4: 1.9423, 8: 2.6591, 16: 3.3798}
            path = _write_supply_product(tmpdir, err_cards=cards)
            image_set, _ = _query(path)
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertEqual(header["RHOSRC"], "NCORR-FIT")
        self.assertIn("NGC1-7DT-m650_err.fits", header["RHOPROV"])
        rho = image_set.get_noise_correlation("NGC1", "7DT", "m650")
        for n, value in cards.items():
            self.assertAlmostEqual(rho.block_factor(n) / value, 1.0, delta=0.04)

    def test_unfittable_cards_alert_and_leave_the_band_without_rho(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_supply_product(tmpdir, err_cards={2: 0.6, 4: 0.4, 8: 0.3, 16: 0.2})
            image_set, messages = _query(path)
        self.assertFalse(image_set.has_noise_correlation("NGC1", "7DT", "m650"))
        self.assertNotIn("RHOSRC", image_set.header["NGC1"]["7DT"]["m650"])
        self.assertTrue(any("not used" in m and "NCORR" in m for m in messages), messages)

    def test_spec7dt_checkpoint_files_are_left_alone(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_supply_product(tmpdir, err_cards={2: 1.5, 4: 2.0, 8: 2.5, 16: 3.0})
            with fits.open(path, mode="update") as hdul:
                hdul[0].header["S7STEP"] = "psf_convolve"
            image_set, _ = _query(path)
        self.assertFalse(image_set.has_noise_correlation("NGC1", "7DT", "m650"))
        self.assertNotIn("ERRFILE", image_set.header["NGC1"]["7DT"]["m650"])



def _block_cards(rho_map, scale=1.0):
    from Spec7DT.noise.correlation import NoiseCorrelation

    rho = NoiseCorrelation.from_map(rho_map, "x")
    return {n: scale * rho.block_factor(n) for n in (2, 4, 8, 16)}


class RhoSupplyCheckTests(unittest.TestCase):
    """Form 2, item 5: sidecar NOISECOR, _err pair check, ACF C(0,0) check; item 8: version."""

    def test_sidecar_is_used_and_is_not_loaded_as_an_image(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_supply_product(tmpdir, err_cards=_block_cards(_rho_map()))
            sidecar = fits.ImageHDU(_rho_map(), name="NOISECOR")
            sidecar.header["NCSRC"] = "PHANGS-7DT pipeline-ACF"
            sidecar.header["NCCODE"] = "ed89c971c91b"
            fits.HDUList([fits.PrimaryHDU(), sidecar]).writeto(Path(tmpdir) / "NGC1-7DT-m650_noisecor.fits")
            image_set, messages = _query(Path(tmpdir) / "*.fits")
        self.assertEqual(list(image_set.header["NGC1"]["7DT"]), ["m650"])
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertEqual((header["RHOSRC"], header["RHOPROV"]), ("NOISECOR-SIDECAR", "PHANGS-7DT pipeline-ACF"))
        self.assertEqual(header["RHOPAIR"], "OK")
        self.assertEqual((header["S7PRDVER"], header["S7PRDSRC"]), ("PHANGS-7DT v1.2", "NCCODE ed89c971c91b"))
        np.testing.assert_allclose(image_set.get_noise_correlation("NGC1", "7DT", "m650").rho, _rho_map())

    def test_sidecar_differing_from_the_flux_noisecor_alerts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_supply_product(tmpdir, main_rho=_rho_map())
            fits.writeto(Path(tmpdir) / "NGC1-7DT-m650_noisecor.fits", _rho_map(a1=0.2))
            image_set, messages = _query(path)
        self.assertEqual(image_set.header["NGC1"]["7DT"]["m650"]["RHOSRC"], "NOISECOR")
        self.assertTrue(any("sidecar" in m and "differs" in m for m in messages), messages)

    def test_acf_zero_lag_must_match_backsig(self):
        cards = {2: 1.5, 4: 2.0, 8: 2.5, 16: 3.0}
        for zero_lag, expected in ((0.026, "ACF-FILE"), (0.05, "NCORR-FIT")):
            with tempfile.TemporaryDirectory() as tmpdir:
                path = _write_supply_product(tmpdir, err_cards=cards, flux_cards={"BACKSIG": 0.161456})
                acf = Path(tmpdir) / "m650_acf.fits"
                fits.writeto(acf, zero_lag * _rho_map(0.25, 0.05))
                image_set, messages = _query(path, noise_correlation_files={"NGC1-7DT-m650": acf})
            self.assertEqual(image_set.header["NGC1"]["7DT"]["m650"]["RHOSRC"], expected)
            alerted = any("C(0,0)" in m and "BACKSIG" in m for m in messages)
            self.assertEqual(alerted, expected == "NCORR-FIT", messages)

    def test_pair_check_and_fluxmap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_supply_product(tmpdir, main_rho=_rho_map(), err_cards=_block_cards(_rho_map()),
                                         err_extra={"FLUXMAP": "NGC1-7DT-m650.fits"})
            image_set, messages = _query(path)
        self.assertEqual(image_set.header["NGC1"]["7DT"]["m650"]["RHOPAIR"], "OK")
        self.assertFalse(any("FLUXMAP" in m or "does not match" in m for m in messages), messages)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = _write_supply_product(tmpdir, main_rho=_rho_map(), err_cards=_block_cards(_rho_map(), 1.05),
                                         err_extra={"FLUXMAP": "NGC1-7DT-m650_old.fits"})
            image_set, messages = _query(path)
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertEqual((header["RHOSRC"], header["RHOPAIR"]), ("NOISECOR", "NCORR-OFF"))
        self.assertTrue(any("does not match" in m and "NCORR" in m for m in messages), messages)
        self.assertTrue(any("FLUXMAP='NGC1-7DT-m650_old.fits'" in m for m in messages), messages)

    def test_product_version_order(self):
        from Spec7DT.noise.product_cards import product_noise_cards

        cases = (
            ({"flux_cards": {"PRODVER": "1.3"}, "err_extra": {"PRODVER": "1.3"}}, ("1.3", "PRODVER")),
            ({"err_extra": {"PRODVER": "1.4"}}, ("1.4", "_err PRODVER")),
            ({"main_rho": _rho_map(), "main_cards": {"NCCODE": "ed89c971c91b"}},
             ("PHANGS-7DT v1.2", "NCCODE ed89c971c91b")),
        )
        for kwargs, expected in cases:
            with tempfile.TemporaryDirectory() as tmpdir:
                image_set, _ = _query(_write_supply_product(tmpdir, **kwargs))
            header = image_set.header["NGC1"]["7DT"]["m650"]
            self.assertEqual((header["S7PRDVER"], header["S7PRDSRC"]), expected)
            self.assertEqual(product_noise_cards(header)["S7PRDVER"], expected[0])
        with tempfile.TemporaryDirectory() as tmpdir:
            image_set, _ = _query(_write_supply_product(tmpdir, main_rho=_rho_map(),
                                                        main_cards={"NCCODE": "unknown"}))
        self.assertNotIn("S7PRDVER", image_set.header["NGC1"]["7DT"]["m650"])


def _grid_header(shape, scale_arcsec, crval=(170.06, 12.99), crpix=None):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = list(crval)
    wcs.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    wcs.wcs.crpix = crpix or [shape[1] / 2 + 0.5, shape[0] / 2 + 0.5]
    header = wcs.to_header()
    header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, shape[1], shape[0]
    return header


@unittest.skipUnless(__import__("shutil").which("swarp"), "SWarp is not installed")
class OutputGridTests(unittest.TestCase):
    """P4: the SWarp output grid is the SPHEREx cube's native grid."""

    CUBE = {"provenance": {"registration_check": "unresampled"}}

    def _set(self, extra=()):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        rng = np.random.default_rng(2)
        self.cube_header = _grid_header((49, 51), 6.15, crpix=[25.3, 24.7])
        self.cube_data = {}
        for band in ("D1_0750", "D2_1500"):
            data = rng.normal(1.0, 0.1, (49, 51)).astype(np.float32)
            self.cube_data[band] = data
            image_set.add_array(data, self.cube_header.copy(), galaxy_name="NGC1", observatory="SPHEREx",
                                band=band, error=np.full_like(data, 0.1), product_metadata=self.CUBE,
                                ensure_filter=False)
        fine = np.ones((700, 720), np.float32)
        image_set.add_array(fine, _grid_header((700, 720), 0.505, crval=(170.0605, 12.9902)),
                            galaxy_name="NGC1", observatory="7DT", band="m650", error=fine * 0.01,
                            ensure_filter=False)
        for observatory, band, data, header, metadata in extra:
            image_set.add_array(data, header, galaxy_name="NGC1", observatory=observatory, band=band,
                                error=np.full_like(data, 0.1), product_metadata=metadata,
                                ensure_filter=False)
        return image_set

    def _register(self, image_set):
        with tempfile.TemporaryDirectory() as tmpdir:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                run_dirs = Register.register_image_set(image_set, work_dir=tmpdir)
            kept = sorted(path.name for path in run_dirs["NGC1"].iterdir())
        return _runtime_messages(caught), kept

    def test_cube_planes_are_copied_unchanged(self):
        image_set = self._set()
        messages, kept = self._register(image_set)
        self.assertIn("coadd.head", kept)
        for band, data in self.cube_data.items():
            registered = image_set.data["NGC1"]["SPHEREx"][band]
            header = image_set.header["NGC1"]["SPHEREx"][band]
            np.testing.assert_array_equal(registered, data)
            self.assertEqual((header["NAXIS1"], header["NAXIS2"]), (51, 49))
            self.assertAlmostEqual(header["CRPIX1"], 25.3)
            self.assertAlmostEqual(header["CRPIX2"], 24.7)
        fine = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertAlmostEqual(WCS(fine).celestial.proj_plane_pixel_scales()[0].to_value("arcsec"), 6.15, places=6)
        self.assertFalse(any("native grid" in m or "coarser" in m for m in messages), messages)

    def test_a_coarser_image_sets_the_grid(self):
        herschel = np.ones((20, 22), np.float32)
        image_set = self._set([("Herschel", "PACS160", herschel,
                                _grid_header((20, 22), 15.0, crval=(170.0601, 12.9899)), None)])
        messages, _ = self._register(image_set)
        header = image_set.header["NGC1"]["SPHEREx"]["D1_0750"]
        self.assertAlmostEqual(WCS(header).celestial.proj_plane_pixel_scales()[0].to_value("arcsec"), 15.0, places=6)
        np.testing.assert_array_equal(image_set.data["NGC1"]["Herschel"]["PACS160"], herschel)
        coarse = [m for m in messages if "coarser than the SPHEREx cube" in m]
        self.assertEqual(len(coarse), 1, messages)
        # Planned resampling is not reported again for every plane.
        self.assertFalse(any("must keep its native grid" in m for m in messages), messages)

    def test_second_cube_on_another_grid_follows_the_first(self):
        other = np.ones((49, 51), np.float32)
        shifted = _grid_header((49, 51), 6.15, crpix=[25.8, 24.2])
        image_set = self._set([("SPHEREx", "D3_2500", other, shifted, self.CUBE)])
        messages, _ = self._register(image_set)
        np.testing.assert_array_equal(image_set.data["NGC1"]["SPHEREx"]["D1_0750"], self.cube_data["D1_0750"])
        self.assertTrue(any("on another grid" in m and "D3_2500" in m for m in messages), messages)

    def test_without_a_cube_swarp_chooses_the_grid(self):
        from Spec7DT.reduction.registration import _ImageTarget

        target = _ImageTarget("NGC1", "7DT", "m650", np.ones((10, 10)), _grid_header((10, 10), 0.5),
                              None, Path("x.fits"))
        from Spec7DT.utils.file_handler import GalaxyImageSet

        self.assertIsNone(Register._output_grid(GalaxyImageSet(auto_ensure_filters=False), [target]))



class TrimFitTests(unittest.TestCase):
    """9(d): an oversized final trim is fitted, with one common size per galaxy."""

    def _set(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        center = (170.06, 12.99)
        for band, shape in (("a", (41, 41)), ("b", (35, 39))):
            header = _grid_header(shape, 6.15, crval=center)
            image_set.add_array(np.ones(shape, np.float32), header, galaxy_name="NGC1",
                                observatory="SPHEREx", band=band, error=np.ones(shape, np.float32),
                                ensure_filter=False)
        return image_set

    def _trim(self, image_set, size):
        from astropy.coordinates import SkyCoord

        resolver = mock.Mock()
        resolver.get_skycoord.return_value = SkyCoord(170.06, 12.99, unit="deg")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for band in ("a", "b"):
                Register.trim(image_set.data["NGC1"]["SPHEREx"][band], image_set.header["NGC1"]["SPHEREx"][band],
                              image_set.error["NGC1"]["SPHEREx"][band], "NGC1", "SPHEREx", band, image_set,
                              trim_size=size, metadata_resolver=resolver)
        return _runtime_messages(caught)

    def test_all_bands_get_the_largest_common_size(self):
        image_set = self._set()
        messages = self._trim(image_set, (61, 61))
        shapes = {image_set.data["NGC1"]["SPHEREx"][b].shape for b in ("a", "b")}
        self.assertEqual(len(shapes), 1, shapes)
        (shape,) = shapes
        self.assertLessEqual(shape[0], 35)
        self.assertLessEqual(shape[1], 39)
        self.assertEqual(sum("larger than the registered field" in m for m in messages), 1, messages)

    def test_a_fitting_trim_is_unchanged(self):
        image_set = self._set()
        messages = self._trim(image_set, (21, 25))
        for band in ("a", "b"):
            self.assertEqual(image_set.data["NGC1"]["SPHEREx"][band].shape, (21, 25))
        self.assertFalse(any("registered field" in m for m in messages))

    def test_angular_trim_sizes_are_converted(self):
        from astropy import units as u

        image_set = self._set()
        self._trim(image_set, 10 * u.arcmin)
        self.assertEqual(image_set.data["NGC1"]["SPHEREx"]["a"].shape,
                         image_set.data["NGC1"]["SPHEREx"]["b"].shape)



def _ladder_set(config, n_fine=3, n_identical=4):
    """Image set for SafePointSpreadFunction.prepare: fine 7DT-like bands plus identical cube planes."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_psf_safe_binning import FINE_SCALE, _header, _wide_target
    from Spec7DT.reduction.PSF_safe import SafePointSpreadFunction
    from Spec7DT.utils.file_handler import GalaxyImageSet

    image_set = GalaxyImageSet(auto_ensure_filters=False)
    models = SafePointSpreadFunction._model_tree(image_set)
    entries = [("FINE", f"b{i}", FINE_SCALE,
                SafePointSpreadFunction._analytic_model(1.5 + 0.1 * i, FINE_SCALE, config))
               for i in range(n_fine)]
    entries += [("WIDE", f"p{i}", 6.15, _wide_target()) for i in range(n_identical)]
    for observatory, band, scale, model in entries:
        image_set.add_array(np.ones((31, 31), np.float32), fits.Header(_header(scale)),
                            galaxy_name="NGC9999", observatory=observatory, band=band,
                            error=np.full((31, 31), 0.1, np.float32), ensure_filter=False)
        models.setdefault("NGC9999", {}).setdefault(observatory, {})[band] = model
    return image_set


class KernelLadderTests(unittest.TestCase):
    """C + P5(d): identical bands share a solve, failed bands first, early stop, process pool."""

    def setUp(self):
        from Spec7DT.reduction.PSF_safe import SafePointSpreadFunction, SafePSFConfig

        self.S, self.Config = SafePointSpreadFunction, SafePSFConfig

    def _prepare(self, config, image_set):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.S.prepare(image_set, safe_psf_config=config)
        return image_set._psf_match["NGC9999"]

    def test_identical_bands_are_solved_once(self):
        config = self.Config(kernel_workers=1)
        image_set = _ladder_set(config, n_fine=2, n_identical=5)
        original = self.S._match_ensemble.__func__
        calls = []

        def counting(cls, *args, **kwargs):
            calls.append(1)
            return original(cls, *args, **kwargs)

        with mock.patch.object(self.S, "_match_ensemble", classmethod(counting)):
            results = self._prepare(config, image_set)
        # 2 distinct fine bands + 1 solve for the 5 identical planes.
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(results["WIDE"]), 5)
        kernels = [results["WIDE"][f"p{i}"].kernel for i in range(5)]
        self.assertTrue(all(np.array_equal(kernels[0], k) for k in kernels))
        # Each band owns its arrays and metrics.
        self.assertIsNot(results["WIDE"]["p0"].kernel, results["WIDE"]["p1"].kernel)
        self.assertIsNot(results["WIDE"]["p0"].metrics, results["WIDE"]["p1"].metrics)

    def test_failed_band_is_tried_first_and_the_trial_stops(self):
        config = self.Config(kernel_workers=1)
        image_set = _ladder_set(config, n_fine=3, n_identical=0)
        models = self.S._model_tree(image_set)["NGC9999"]
        original = self.S._match_ensemble.__func__
        order = []

        def failing(cls, ensemble, *args, **kwargs):
            band = next(b for b, m in models["FINE"].items() if ensemble.samples[0].model is m)
            order.append(band)
            if band == "b2":
                raise RuntimeError("forced QC failure")
            return original(cls, ensemble, *args, **kwargs)

        with mock.patch.object(self.S, "_match_ensemble", classmethod(failing)), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from Spec7DT.reduction.PSF_safe import PSFMatchError

            with self.assertRaises(PSFMatchError) as caught:
                self.S.prepare(image_set, safe_psf_config=config)
        # Trial 0 meets b2 last; every later trial starts with b2 and stops there.
        self.assertEqual(order[:3], ["b0", "b1", "b2"])
        self.assertTrue(all(band == "b2" for band in order[3:]), order)
        self.assertEqual(len(order), 3 + config.max_target_trials - 1)
        self.assertIn("not evaluated", str(caught.exception))

    def test_process_pool_gives_identical_kernels(self):
        import Spec7DT.reduction.PSF_safe as PS

        serial = self._prepare(self.Config(kernel_workers=1), _ladder_set(self.Config()))
        with mock.patch.object(PS, "_PARALLEL_MIN_SOLVE_SECONDS", 0.0):
            parallel = self._prepare(self.Config(kernel_workers=3), _ladder_set(self.Config()))
        for observatory, bands in serial.items():
            for band, result in bands.items():
                np.testing.assert_array_equal(result.kernel, parallel[observatory][band].kernel)
                self.assertEqual(result.metrics, parallel[observatory][band].metrics)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            self.Config(kernel_workers=0)
        with self.assertRaises(ValueError):
            self.Config(empirical_method="epsf")
        with self.assertRaises(ValueError):
            self.Config(empirical_method="stack", stack_radius_arcsec=20.0)
        self.assertEqual(self.Config().kernel_workers, 4)
        self.assertEqual(self.Config().empirical_method, "mixture")
        self.assertEqual(self.Config().ee_normalization_radius_arcsec, 25.0)


def _star_field(n_stars=60, shape=(900, 900), fwhm_px=3.4, seed=8):
    """Moffat stars (beta 3) with faint neighbours on white noise; returns (image, alpha, beta)."""
    rng = np.random.default_rng(seed)
    beta = 3.0
    alpha = fwhm_px / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    image = rng.normal(0.0, 1.0, shape)
    y, x = np.indices((61, 61)) - 30
    profile = (beta - 1.0) / (np.pi * alpha**2) * (1.0 + (x**2 + y**2) / alpha**2) ** (-beta)
    taken = []
    while len(taken) < n_stars:
        cy, cx = rng.integers(80, shape[0] - 80), rng.integers(80, shape[1] - 80)
        if all(abs(cy - ty) > 70 or abs(cx - tx) > 70 for ty, tx in taken):
            taken.append((cy, cx))
            image[cy - 30:cy + 31, cx - 30:cx + 31] += rng.uniform(2e4, 6e4) * profile
    return image, alpha, beta


class StackedEPSFTests(unittest.TestCase):
    """P5(a, c): opt-in stacked ePSF, normalized at 25", growth-curve checked."""

    def test_recovers_the_core_and_passes_the_growth_check(self):
        from Spec7DT.psf.render import psf_statistics
        from Spec7DT.psf.stack import build_stacked_epsf

        image, _, _ = _star_field()
        psf, info = build_stacked_epsf(image, 0.5, fwhm_arcsec=1.7, radius_arcsec=14.0,
                                       norm_radius_arcsec=11.0, growth_radii_arcsec=(4.0, 6.0),
                                       min_stars=20)
        self.assertEqual(psf.shape, (57, 57))
        self.assertGreaterEqual(info["stars"], 20)
        fwhm, _, _ = psf_statistics(psf / psf.sum(), 0.5)
        self.assertAlmostEqual(fwhm, 1.7, delta=0.15)
        self.assertLess(max(abs(d) for d in info["growth_difference"]), 0.003)
        self.assertGreaterEqual(psf.min(), 0.0)

    def test_too_few_stars_raise_with_the_reason(self):
        from Spec7DT.psf.stack import build_stacked_epsf

        image, _, _ = _star_field(n_stars=5)
        with self.assertRaisesRegex(ValueError, "star"):
            build_stacked_epsf(image, 0.5, fwhm_arcsec=1.7, radius_arcsec=14.0,
                               norm_radius_arcsec=11.0, min_stars=20)

    def test_stack_provider_is_opt_in_and_preferred(self):
        from Spec7DT.reduction.PSF_safe import SafePointSpreadFunction, SafePSFConfig

        image, _, _ = _star_field()
        header = _grid_header(image.shape, 0.5)
        header["SEEING"] = (1.7, "[arcsec]")
        config = SafePSFConfig(empirical_method="stack", stack_radius_arcsec=14.0,
                               ee_normalization_radius_arcsec=11.0)
        model = SafePointSpreadFunction._stacked_model(image, header, config)
        self.assertEqual(model.source, "empirical-stack")
        self.assertGreaterEqual(model.provenance["stack_stars"], 20)
        from Spec7DT.psf.models import ImageProductMetadata
        from Spec7DT.psf.providers import PSFRequest

        request = PSFRequest(product=ImageProductMetadata(facility="7DT", channel="m650"), galaxy="NGC1",
                             observatory="7DT", band="m650", image_shape=image.shape, header=header)
        names = [provider.name for provider in SafePointSpreadFunction._provider_registry(
            request, config, image, header).providers]
        default_names = [provider.name for provider in SafePointSpreadFunction._provider_registry(
            request, SafePSFConfig(), image, header).providers]
        self.assertIn("empirical-stack", names)
        self.assertNotIn("empirical-stack", default_names)



def _curved_galaxy(shape, amplitude, scale_px, seed=31):
    """Curved sky (a mesh is needed) plus an exponential galaxy at the centre."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(shape)
    xn = 2.0 * x / (shape[1] - 1.0) - 1.0
    yn = 2.0 * y / (shape[0] - 1.0) - 1.0
    r = np.hypot(y - shape[0] // 2, x - shape[1] // 2)
    galaxy = amplitude * np.exp(-r / scale_px)
    sky = 100.0 + 8.0 * xn**2 + 6.0 * yn**2
    return (sky + galaxy + rng.normal(0.0, 1.0, shape)).astype(np.float32), galaxy


class MeshLimitTests(unittest.TestCase):
    """7 (P1.5): no mesh box smaller than the galaxy; a selected mesh reports the light it removes."""

    def _model(self, image):
        from Spec7DT.reduction import background as bg

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = bg._make_background_model(
                image, bg._coverage_mask(image), "G/OBS/B", bg.BackgroundConfig()
            )
        return model, [str(w.message) for w in caught]

    def test_mesh_smaller_than_the_galaxy_is_not_selected(self):
        image, _ = _curved_galaxy((256, 256), 200.0, 15.0)
        model, messages = self._model(image)
        diagnostics = model.diagnostics
        self.assertNotEqual(diagnostics["algorithm"], "mesh")
        mesh = [c for c in diagnostics["candidate_summary"] if c["algorithm"] == "mesh"]
        self.assertTrue(mesh)
        self.assertTrue(all("smaller than the galaxy" in c["rejection_reason"] for c in mesh))
        self.assertFalse(any("mesh background selected" in m for m in messages))

    def test_curved_sky_without_a_galaxy_still_gets_a_mesh_with_an_alert(self):
        image, _ = _curved_galaxy((256, 256), 0.0, 1.0)
        model, messages = self._model(image)
        self.assertEqual(model.diagnostics["algorithm"], "mesh")
        self.assertIsNone(model.diagnostics["galaxy_extent_px"])
        self.assertTrue(any("mesh background selected" in m and "not estimated" in m
                            for m in messages))

    def test_mesh_larger_than_the_galaxy_reports_the_removed_light(self):
        from Spec7DT.reduction.background import BackgroundConfig, backgroundSubtraction
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image, galaxy = _curved_galaxy((2048, 2048), 300.0, 15.0)
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image_set.add_array(image.copy(), fits.Header(), galaxy_name="G", observatory="OBS",
                            band="B", error=np.ones_like(image), ensure_filter=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            product = backgroundSubtraction(
                image_set, image_set.data["G"]["OBS"]["B"], "G", "OBS", "B",
                header=image_set.header["G"]["OBS"]["B"], error_data=np.ones_like(image),
                background_config=BackgroundConfig(),
                error_model_config={"measure_correlation": False},
            )
        self.assertEqual(product.data["algorithm"], "mesh")
        alert = [str(w.message) for w in caught if "mesh background selected" in str(w.message)]
        self.assertEqual(len(alert), 1)
        self.assertIn("% of the galaxy light inside its 2-sigma isophote", alert[0])
        header = image_set.header["G"]["OBS"]["B"]
        ny, nx = (int(v) for v in header["BKGEXT"].split("x"))
        self.assertTrue(60 < ny < 256 and 60 < nx < 256)
        loss = header["BKGLOS"]
        self.assertTrue(np.isfinite(loss) and -0.2 < loss < 0.5)
        # The number agrees with the light actually removed inside the 2-sigma isophote.
        self.assertAlmostEqual(product.data["galaxy_light_removed"], loss)



def _brute_inside(input_header, input_shape, output_header, output_shape, tol=1e-3):
    """Every output pixel corner mapped into the input array (independent check)."""
    ny, nx = output_shape
    yy, xx = np.mgrid[-0.5:ny, -0.5:nx]
    world = WCS(output_header).celestial.pixel_to_world_values(xx.ravel(), yy.ravel())
    ix, iy = WCS(input_header).celestial.world_to_pixel_values(*world)
    ok = ((ix >= -0.5 - tol) & (ix <= input_shape[1] - 0.5 + tol)
          & (iy >= -0.5 - tol) & (iy <= input_shape[0] - 0.5 + tol)).reshape(ny + 1, nx + 1)
    return ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]


class FootprintTests(unittest.TestCase):
    """8 (P3): output pixels not wholly inside the input array are invalid."""

    def test_same_grid_is_all_inside(self):
        header = _grid_header((49, 51), 6.15, crpix=[25.3, 24.7])
        inside = Register._footprint_inside(header, (49, 51), header, (49, 51))
        self.assertTrue(inside.all())

    def test_shifted_and_rotated_inputs_match_a_brute_force_corner_check(self):
        output = _grid_header((60, 64), 6.15)
        cases = []
        shifted = _grid_header((45, 50), 6.15, crval=(170.0603, 12.9904))
        cases.append((shifted, (45, 50)))
        fine = _grid_header((500, 520), 0.505, crval=(170.0599, 12.9898))
        cases.append((fine, (500, 520)))
        rotated = _grid_header((400, 380), 0.6, crval=(170.0601, 12.9902))
        angle = np.deg2rad(23.0)
        cdelt = 0.6 / 3600.0
        rotated["PC1_1"], rotated["PC1_2"] = np.cos(angle), -np.sin(angle)
        rotated["PC2_1"], rotated["PC2_2"] = np.sin(angle), np.cos(angle)
        rotated["CDELT1"], rotated["CDELT2"] = -cdelt, cdelt
        cases.append((rotated, (400, 380)))
        for input_header, input_shape in cases:
            expected = _brute_inside(input_header, input_shape, output, (60, 64))
            inside = Register._footprint_inside(input_header, input_shape, output, (60, 64))
            np.testing.assert_array_equal(inside, expected)
            self.assertTrue(0 < inside.sum() < inside.size)


@unittest.skipUnless(__import__("shutil").which("swarp"), "SWarp is not installed")
class RegistrationValidityTests(unittest.TestCase):
    """8 (P3): SWarp never turns invalid input into 0 +- 0 or a filled value."""

    CUBE = {"provenance": {"registration_check": "unresampled"}}

    def _register(self, fine_shape=(700, 720)):
        """7DT first, as in the notebook: SWarp takes its oversampling from the first image."""
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        rng = np.random.default_rng(3)
        fine = rng.normal(1.0, 0.01, fine_shape).astype(np.float32)
        fine_error = np.full_like(fine, 0.01)
        fine[300:330, 350:380] = np.nan
        fine_error[100:104, 100:104] = 0.0
        image_set.add_array(fine, _grid_header(fine_shape, 0.505, crval=(170.0605, 12.9902)),
                            galaxy_name="NGC1", observatory="7DT", band="m650", error=fine_error,
                            ensure_filter=False)
        clean = rng.normal(1.0, 0.01, (700, 720)).astype(np.float32)
        image_set.add_array(clean, _grid_header((700, 720), 0.505, crval=(170.0605, 12.9902)),
                            galaxy_name="NGC1", observatory="7DT", band="m500",
                            error=np.full_like(clean, 0.01), ensure_filter=False)
        cube_header = _grid_header((49, 51), 6.15, crpix=[25.3, 24.7])
        cube = rng.normal(1.0, 0.1, (49, 51)).astype(np.float32)
        cube_error = np.full_like(cube, 0.1)
        cube[10:14, 10:14] = np.nan
        cube[30, 40] = np.nan
        cube_error[20:22, 5:7] = np.nan
        image_set.add_array(cube.copy(), cube_header.copy(), galaxy_name="NGC1", observatory="SPHEREx",
                            band="D1_0750", error=cube_error.copy(), product_metadata=self.CUBE,
                            ensure_filter=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_dirs = Register.register_image_set(image_set, work_dir=tmpdir)
            manifest = (run_dirs["NGC1"] / "NGC1.list").read_text().splitlines()
        return image_set, cube, cube_error, manifest

    def test_invalid_input_comes_out_nan(self):
        image_set, cube, cube_error, manifest = self._register()
        # Validity maps only for the two bands with invalid pixels, after all images.
        valid_entries = [i for i, line in enumerate(manifest) if line.endswith("_valid.fits")]
        self.assertEqual(len(valid_entries), 2)
        self.assertEqual(valid_entries, [len(manifest) - 2, len(manifest) - 1])

        data = image_set.data["NGC1"]["SPHEREx"]["D1_0750"]
        error = image_set.error["NGC1"]["SPHEREx"]["D1_0750"]
        invalid = ~np.isfinite(cube) | ~np.isfinite(cube_error)
        np.testing.assert_array_equal(np.isnan(data), invalid)
        np.testing.assert_array_equal(np.isnan(error), invalid)
        np.testing.assert_array_equal(data[~invalid], cube[~invalid])
        header = image_set.header["NGC1"]["SPHEREx"]["D1_0750"]
        self.assertIn("validity-map", header["REGVALID"])
        self.assertEqual(header["NREGINV"], int(invalid.sum()))

        for band in ("m650", "m500"):
            data = image_set.data["NGC1"]["7DT"][band]
            error = image_set.error["NGC1"]["7DT"][band]
            self.assertFalse(np.any((data == 0) & (error == 0)))
            np.testing.assert_array_equal(np.isnan(data), np.isnan(error))
        m650 = image_set.data["NGC1"]["7DT"]["m650"]
        header = image_set.header["NGC1"]["7DT"]["m650"]
        # The 30x30 fine NaN block (2.5 output px, so 3x3 or 4x4 touched) and the
        # 4x4 zero-error block (one or two output px).
        self.assertGreaterEqual(header["NREGINV"], 9 + 1)
        self.assertLessEqual(header["NREGINV"], 16 + 4)
        self.assertTrue(np.isnan(m650[3, 3]) or np.isnan(m650[3, 2]) or np.isnan(m650[4, 3]))
        self.assertTrue(np.isfinite(image_set.data["NGC1"]["7DT"]["m500"]).all())
        self.assertEqual(image_set.header["NGC1"]["7DT"]["m500"]["NREGINV"], 0)
        self.assertNotIn("validity-map", image_set.header["NGC1"]["7DT"]["m500"]["REGVALID"])
        self.assertIn("footprint", image_set.header["NGC1"]["7DT"]["m500"]["REGVALID"])
        # Values away from the holes are the plain resampled sums (148.3 fine px each).
        finite = m650[np.isfinite(m650)]
        self.assertLess(np.max(np.abs(finite / np.median(finite) - 1.0)), 0.006)

    def test_cube_loaded_first_still_averages_the_fine_image(self):
        """Form 3, item 1: the manifest starts with the finest image whatever the loading order."""
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        rng = np.random.default_rng(5)
        cube_header = _grid_header((49, 51), 6.15, crpix=[25.3, 24.7])
        cube = rng.normal(1.0, 0.1, (49, 51)).astype(np.float32)
        image_set.add_array(cube.copy(), cube_header.copy(), galaxy_name="NGC1", observatory="SPHEREx",
                            band="D1_0750", error=np.full_like(cube, 0.1), product_metadata=self.CUBE,
                            ensure_filter=False)
        fine = rng.normal(1.0, 0.01, (700, 720)).astype(np.float32)
        image_set.add_array(fine, _grid_header((700, 720), 0.505, crval=(170.0605, 12.9902)),
                            galaxy_name="NGC1", observatory="7DT", band="m650",
                            error=np.full_like(fine, 0.01), ensure_filter=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_dirs = Register.register_image_set(image_set, work_dir=tmpdir)
            manifest = (run_dirs["NGC1"] / "NGC1.list").read_text().splitlines()
        self.assertIn("-7DT-m650", manifest[0])
        np.testing.assert_array_equal(image_set.data["NGC1"]["SPHEREx"]["D1_0750"], cube)
        m650 = image_set.data["NGC1"]["7DT"]["m650"]
        finite = m650[np.isfinite(m650)]
        # Averaging ~148 fine pixels: 0.01 / sqrt(148) ~ 0.0008; decimation would give 0.01.
        self.assertLess(np.std(finite / np.median(finite)), 0.003)

    def test_partly_covered_edge_pixels_are_nan(self):
        image_set, _, _, _ = self._register(fine_shape=(400, 420))
        data = image_set.data["NGC1"]["7DT"]["m650"]
        error = image_set.error["NGC1"]["7DT"]["m650"]
        header = image_set.header["NGC1"]["7DT"]["m650"]
        self.assertFalse(np.any((data == 0) & (error == 0)))
        # The registered image is cropped to the fine footprint; its edge pixels
        # are only partly covered, so the outermost rows and columns are NaN.
        self.assertTrue(np.isnan(data[0]).all() or np.isnan(data[-1]).all())
        self.assertTrue(np.isnan(data[:, 0]).all() or np.isnan(data[:, -1]).all())
        self.assertGreater(np.isfinite(data[2:-2, 2:-2]).mean(), 0.9)
        self.assertIn("footprint", header["REGVALID"])


class InvalidPixelDownstreamTests(unittest.TestCase):
    """8 (P3): unit conversion, binning, catalogue and Total rows."""

    def _set(self, data, error, header=None):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        header = header or _grid_header(data.shape, 1.0)
        image_set.add_array(data.astype(np.float32), fits.Header(header), galaxy_name="G",
                            observatory="OBS", band="B", error=error.astype(np.float32),
                            ensure_filter=False)
        return image_set

    def test_unit_conversion_treats_nonpositive_errors_as_invalid(self):
        from Spec7DT.utils.unit import INVALID_ERROR_FILL, conversion

        data = np.full((4, 4), 5.0)
        error = np.full((4, 4), 0.5)
        data[0, 0] = np.nan
        error[1, 1] = 0.0
        error[2, 2] = -1.0
        error[3, 3] = np.nan
        image_set = self._set(data, error)
        convertor = conversion()
        with warnings.catch_warnings(record=True) as caught, \
                mock.patch.object(convertor, "_unsupported_band", return_value=False), \
                mock.patch.dict(convertor.obs_match, {"OBS": lambda array, header, band: np.asarray(array, float)}):
            warnings.simplefilter("always")
            convertor.unitConvertor(image_set.data["G"]["OBS"]["B"], image_set.header["G"]["OBS"]["B"],
                                    image_set.error["G"]["OBS"]["B"], "G", "OBS", "B", image_set)
        flux = image_set.data["G"]["OBS"]["B"]
        err = image_set.error["G"]["OBS"]["B"]
        bad = np.zeros((4, 4), bool)
        bad[0, 0] = bad[1, 1] = bad[2, 2] = bad[3, 3] = True
        np.testing.assert_array_equal(flux[bad], 0.0)
        np.testing.assert_array_equal(err[bad], INVALID_ERROR_FILL)
        np.testing.assert_array_equal(flux[~bad], 5.0)
        np.testing.assert_array_equal(err[~bad], 0.5)
        header = image_set.header["G"]["OBS"]["B"]
        self.assertEqual((header["NINVALID"], header["NERRLE0"]), (4, 2))
        self.assertTrue(any("error <= 0" in str(w.message) for w in caught))

    def test_a_bin_with_an_invalid_native_pixel_is_invalid(self):
        from Spec7DT.division.binning import Bin
        from Spec7DT.utils.unit import INVALID_ERROR_FILL

        rng = np.random.default_rng(1)
        data = rng.normal(10.0, 1.0, (8, 8))
        error = np.full((8, 8), 0.5)
        reference = self._set(data.copy(), error.copy())
        Bin.do_binning(2, reference.data["G"]["OBS"]["B"], reference.error["G"]["OBS"]["B"],
                       "G", "OBS", "B", reference)
        data[0, 0] = 0.0
        error[0, 0] = INVALID_ERROR_FILL   # unit-converted invalid pixel
        error[3, 5] = 0.0
        data[6, 6] = np.nan
        image_set = self._set(data, error)
        Bin.do_binning(2, image_set.data["G"]["OBS"]["B"], image_set.error["G"]["OBS"]["B"],
                       "G", "OBS", "B", image_set)
        binned = image_set.data["G"]["OBS"]["B"]
        binned_err = image_set.error["G"]["OBS"]["B"]
        invalid = np.zeros((4, 4), bool)
        invalid[0, 0] = invalid[1, 2] = invalid[3, 3] = True
        self.assertTrue(np.all((binned_err[invalid] >= INVALID_ERROR_FILL) | np.isnan(binned_err[invalid])))
        np.testing.assert_array_equal(binned_err[~invalid], reference.error["G"]["OBS"]["B"][~invalid])
        np.testing.assert_array_equal(binned[~invalid], reference.data["G"]["OBS"]["B"][~invalid])
        # The flux of a partly invalid bin is the sum of its valid pixels.
        self.assertAlmostEqual(float(binned[0, 0]), float(data[0:2, 0:2].sum()), places=4)
        self.assertEqual(image_set.header["G"]["OBS"]["B"]["NBININV"], 3)

    def test_catalogue_invalidates_before_the_floor_and_total_rows_alert(self):
        from Spec7DT.utils.file_generator import INVALID_PIXELS_KEY, add_total_flux_rows, inputGenerator
        from Spec7DT.utils.unit import INVALID_ERROR_FILL

        data = np.full((3, 4), 5.0)
        error = np.full((3, 4), 0.5)
        data[0, 0], error[0, 0] = 0.0, 0.0           # 0 +- 0
        error[0, 1] = 0.0                            # flux > 0, err = 0
        data[0, 2], error[0, 2] = 5000.0, INVALID_ERROR_FILL
        image_set = self._set(data, error)
        resolver = mock.Mock()
        resolver.get_redshift.return_value = 0.01
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            df = inputGenerator.dataframe_generator(
                image_set, "cigale", metadata_resolver=resolver,
                error_model_config={"calibration_floor": {"OBS": 0.05}},
            )
        flux_column = [c for c in df.columns if c.endswith("B") and not c.endswith("_err")][0]
        error_column = f"{flux_column}_err"
        # The 0 +- 0 pixel (G_0) is dropped by the flux cut as before; the others
        # are NaN instead of err = f_sys |F| (G_1) or a 5000 +- 999 entry (G_2).
        self.assertNotIn("G_0", set(df["id"]))
        bad = df["id"].isin(["G_1", "G_2"])
        self.assertTrue(df.loc[bad, [flux_column, error_column]].isna().all().all())
        expected = np.sqrt(0.5 ** 2 + (0.05 * 5.0) ** 2)
        np.testing.assert_allclose(df.loc[~bad, error_column].to_numpy(), expected, rtol=1e-6)
        record = df.attrs[INVALID_PIXELS_KEY]["G"][flux_column]
        self.assertEqual(record, {"invalid": 2, "rows": 11})
        self.assertTrue(any("invalid pixels" in str(w.message) for w in caught))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            totals = add_total_flux_rows(df, {"G": {"redshift": 0.01, "distance": 10.0}},
                                         metadata_config={"use_remote": False})
        total = totals.loc[totals["id"] == "G_Total", flux_column].iloc[0]
        self.assertAlmostEqual(total, 9 * 5.0, places=3)
        self.assertTrue(any("Total row sums 1 bands without their invalid pixels" in str(w.message)
                            for w in caught))

    def test_convolution_treats_zero_error_as_missing_support(self):
        from Spec7DT.reduction.PSF_safe import SafePointSpreadFunction

        error = np.full((21, 21), 0.1, np.float32)
        error[10, 10] = 0.0
        image = np.ones((21, 21), np.float32)
        image_set = self._set(image, error)
        kernel = np.zeros((3, 3), np.float32)
        kernel[1, :] = 1.0 / 3.0
        result = SimpleNamespace(kernel=kernel, input_psf=SimpleNamespace(fwhm_arcsec=1.0, source="x"),
                                 target_psf=SimpleNamespace(fwhm_arcsec=2.0),
                                 metrics={"ee_max_error": 0.0, "l1_error": 0.0})
        tree = {"G": {"OBS": {"B": result}}}
        with mock.patch.object(SafePointSpreadFunction, "_match_tree", return_value=tree), \
                mock.patch("Spec7DT.division.binning.convolve_noise_correlation", return_value=1.0):
            SafePointSpreadFunction.convolution(
                image_set.data["G"]["OBS"]["B"], image_set.header["G"]["OBS"]["B"],
                image_set.error["G"]["OBS"]["B"], "G", "OBS", "B", image_set,
            )
        convolved = image_set.error["G"]["OBS"]["B"]
        self.assertTrue(np.isnan(convolved[10, 9:12]).all())
        self.assertTrue(np.isfinite(convolved[9, 1:-1]).all())
        self.assertTrue(np.isfinite(convolved[10, 1:8]).all())

    def _convolve(self, image, error, kernel, config=None):
        from Spec7DT.reduction.PSF_safe import SafePointSpreadFunction

        image_set = self._set(image, error)
        result = SimpleNamespace(kernel=kernel, input_psf=SimpleNamespace(fwhm_arcsec=1.0, source="x"),
                                 target_psf=SimpleNamespace(fwhm_arcsec=2.0),
                                 metrics={"ee_max_error": 0.0, "l1_error": 0.0})
        tree = {"G": {"OBS": {"B": result}}}
        with mock.patch.object(SafePointSpreadFunction, "_match_tree", return_value=tree), \
                mock.patch("Spec7DT.division.binning.convolve_noise_correlation", return_value=1.0):
            SafePointSpreadFunction.convolution(
                image_set.data["G"]["OBS"]["B"], image_set.header["G"]["OBS"]["B"],
                image_set.error["G"]["OBS"]["B"], "G", "OBS", "B", image_set,
                safe_psf_config=config,
            )
        return (image_set.data["G"]["OBS"]["B"], image_set.error["G"]["OBS"]["B"],
                image_set.header["G"]["OBS"]["B"])

    def test_invalid_kernel_weight_above_one_percent_is_nan(self):
        """Form 2, item 4: a hole spreads only where it carries > 1 % of the |kernel| weight."""
        from scipy.signal import oaconvolve

        image = np.ones((81, 81), np.float32)
        error = np.full_like(image, 0.1)
        image[38:44, 38:44] = 1000.0     # maskfilled flux of an _err NaN hole
        error[38:44, 38:44] = np.nan
        y, x = np.mgrid[-15:16, -15:16]
        kernel = np.exp(-(x**2 + y**2) / (2 * 4.0**2)).astype(np.float32)
        kernel /= kernel.sum()
        data, err, header = self._convolve(image, error, kernel)

        valid = np.isfinite(error).astype(float)
        missing = 1.0 - oaconvolve(valid, kernel, mode="same")
        np.testing.assert_array_equal(np.isnan(data), missing > 0.01 + 1e-5)
        np.testing.assert_array_equal(np.isnan(data), np.isnan(err))
        self.assertEqual(header["NPSFINV"], int(np.isnan(data).sum()))
        self.assertEqual(header["PSFINVTL"], 0.01)
        # The hole is NaN, the field 2 sigma away is not, and the maskfill never leaks in.
        self.assertTrue(np.isnan(data[40, 40]))
        self.assertTrue(np.isfinite(data[40, 40 + 3 + 9]))
        finite = data[np.isfinite(data)]
        self.assertGreater(finite.min(), 0.99 - 1e-5)
        self.assertLess(finite.max(), 1.0 + 1e-5)
        # The image edge counts as missing support too, but only above 1 %.
        self.assertTrue(np.isnan(data[0, 40]))
        self.assertTrue(np.isfinite(data[12, 40]))

        loose, _, header = self._convolve(image, error, kernel, config={"support_tolerance": 0.5})
        self.assertLess(int(np.isnan(loose).sum()), int(np.isnan(data).sum()))
        self.assertEqual(header["PSFINVTL"], 0.5)


_RA0, _DEC0 = 170.0625, 12.9917
_ELLIPSE = {"r25_arcsec": 273.0, "pa_deg": 173.0, "axis_ratio": 0.46, "sky_r0": 3.0}


def _sky_region_set(shape=(120, 120), sigma_b=0.0015, seed=11, chi=1.12, header_cards=None):
    """Binned grid (18.45"/bin, bin 3) with a galaxy, per-band offsets, sources and a user mask."""
    from Spec7DT.utils.file_handler import GalaxyImageSet

    rng = np.random.default_rng(seed)
    header = _grid_header(shape, 18.45, crval=(_RA0, _DEC0),
                          crpix=[shape[1] / 2 + 0.5, shape[0] / 2 + 0.5])
    header["BINSIZE"] = 3
    yy, xx = np.indices(shape)
    radius = np.hypot(yy - shape[0] / 2, xx - shape[1] / 2)
    galaxy = 0.05 * np.exp(-radius / 6.0)
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    truth = {}
    for observatory, band, offset, extra in (("7DT", "m500", -0.002, sigma_b), ("SPHEREx", "D1_0750", 0.003, 0.0)):
        error = np.full(shape, 0.001)
        noise_chi = chi if observatory == "7DT" else 1.0
        flux = galaxy + offset + rng.normal(0.0, np.sqrt((noise_chi * 0.001) ** 2 + extra**2), shape)
        for y, x in ((10, 12), (100, 20), (15, 95), (105, 100)):   # sky sources, 2x2 bins
            flux[y:y + 2, x:x + 2] += 0.05
        flux[50:54, 5:9] = 0.0                                    # user-masked bins
        error[50:54, 5:9] = 999.0
        band_header = fits.Header(header)
        if observatory == "7DT":
            band_header["ERR_CHI"] = chi
            for key, value in (header_cards or {}).items():
                band_header[key] = value
        image_set.add_array(flux.astype(np.float32), band_header, galaxy_name="NGC1",
                            observatory=observatory, band=band, error=error.astype(np.float32),
                            ensure_filter=False)
        truth[observatory] = offset
    return image_set, truth


def _resolver(ellipse=True):
    from Spec7DT.utils.metadata import GalaxyMetadataResolver

    record = {"ra": _RA0, "dec": _DEC0, **(_ELLIPSE if ellipse else {})}
    return GalaxyMetadataResolver(metadata={"NGC1": record},
                                  config={"use_remote": False, "cache": False})


class SkyRegionTests(unittest.TestCase):
    """Form 2, items 1-2: residual constant and sigma_b from the sky beyond r0 R25."""

    def _run(self, image_set, resolver=None, terms=("7DT",)):
        from Spec7DT.reduction.background import residualBackgroundSubtraction

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            product = residualBackgroundSubtraction(
                image_set,
                background_config={"residual_region": "r25"},
                error_model_config={"background_term": terms},
                metadata_resolver=resolver or _resolver(),
            )
        return product, _runtime_messages(caught)

    def test_elliptical_radius_follows_the_position_angle(self):
        from Spec7DT.reduction.sky_region import SkyEllipse, elliptical_radius

        header = _grid_header((101, 101), 10.0, crval=(_RA0, _DEC0), crpix=[51, 51])
        ellipse = SkyEllipse(_RA0, _DEC0, 100.0, 90.0, 0.5, 2.0)   # major axis east-west
        r_ell = elliptical_radius(header, (101, 101), ellipse)
        self.assertAlmostEqual(r_ell[50, 50], 0.0, places=6)
        # 10 px = 100" east (x decreases with RA) is 1 R25; 10 px north is 2 R25.
        self.assertAlmostEqual(r_ell[50, 40], 1.0, delta=0.01)
        self.assertAlmostEqual(r_ell[60, 50], 2.0, delta=0.01)

    def test_constant_and_local_sigma_b(self):
        image_set, truth = _sky_region_set()
        original = {o: np.array(image_set.data["NGC1"][o][b]) for o, b in (("7DT", "m500"), ("SPHEREx", "D1_0750"))}
        product, messages = self._run(image_set)
        for observatory, band in (("7DT", "m500"), ("SPHEREx", "D1_0750")):
            header = image_set.header["NGC1"][observatory][band]
            self.assertAlmostEqual(header["SKYCONST"], truth[observatory], delta=1e-4)
            self.assertIn("r_ell>3 R25", header["SKYREG"])
            self.assertGreater(header["SKYNBIN"], 5000)
            np.testing.assert_allclose(image_set.data["NGC1"][observatory][band],
                                       original[observatory] - np.float32(header["SKYCONST"]), atol=1e-7)
            self.assertEqual(header["RBGALG"], "CONSTANT")
        header = image_set.header["NGC1"]["7DT"]["m500"]
        self.assertEqual(header["SIGBSRC"], "local")
        self.assertAlmostEqual(header["SIGBGRID"], 0.0015, delta=0.00015)
        self.assertAlmostEqual(header["ERRCHIF"], 1.12)
        self.assertGreaterEqual(header["DELTA0"], header["SIGBGRID"])
        # The term is opt-in per observatory.
        self.assertNotIn("SIGBGRID", image_set.header["NGC1"]["SPHEREx"]["D1_0750"])
        self.assertIn("NGC1/7DT/m500", product.data)

    def test_header_fallback_when_the_sky_is_small(self):
        cards = {"BLKB16": 1.1881, "NCORR16": 3.3798, "SIG_SKY": 0.143223, "PXSCLIN": 0.505,
                 "ZPUSED": 23.9, "EXTAMAG": 0.1}
        image_set, _ = _sky_region_set(header_cards=cards)
        with mock.patch("Spec7DT.reduction.sky_region.MIN_LOCAL_SKY_PIXELS", 10**9):
            product, messages = self._run(image_set)
        header = image_set.header["NGC1"]["7DT"]["m500"]
        self.assertEqual(header["SIGBSRC"], "header")
        native = np.sqrt(0.1881 * 3.3798 * 1.12**2 * 0.143223**2 / 256.0)
        expected = native * (18.45 / 0.505) ** 2 * 10 ** (-0.4 * (23.9 - 16.4)) * 10 ** 0.04
        self.assertAlmostEqual(header["SIGBGRID"] / expected, 1.0, delta=1e-6)
        self.assertTrue(any("frame values of the product header" in m for m in messages), messages)

    def test_missing_ellipse_alerts_and_uses_the_cutout_region(self):
        image_set, _ = _sky_region_set()
        _, messages = self._run(image_set, resolver=_resolver(ellipse=False))
        self.assertTrue(any("needs the galaxy's R25 ellipse" in m for m in messages), messages)
        self.assertNotIn("SKYCONST", image_set.header["NGC1"]["7DT"]["m500"])

    def test_metadata_and_pipeline_validation(self):
        from Spec7DT.utils.metadata import GalaxyMetadataResolver
        from Spec7DT.utils.pipeline import execute_pipeline

        with self.assertRaisesRegex(ValueError, "axis_ratio"):
            GalaxyMetadataResolver(metadata={"NGC1": {"r25_arcsec": 273.0, "pa_deg": 173.0}},
                                   config={"use_remote": False, "cache": False})
        with self.assertRaisesRegex(ValueError, "residual_region='r25'"):
            execute_pipeline(galaxy_image_set=mock.Mock(), cat_type="cigale",
                             error_model_config={"background_term": True})


class BackgroundTermCatalogueTests(unittest.TestCase):
    """Form 2, item 1: sigma_b on bin rows, (N delta0) on Total rows, ERRMODEL round trip."""

    def _catalogue(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet
        from Spec7DT.utils.file_generator import inputGenerator

        data = np.full((3, 4), 5.0)
        error = np.full((3, 4), 0.5)
        header = fits.Header(_grid_header(data.shape, 1.0))
        header["SIGBGRID"], header["SIGBSRC"], header["DELTA0"], header["ERRCHIF"] = 0.3, "local", 0.4, 1.2
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image_set.add_array(data.astype(np.float32), header, galaxy_name="G", observatory="OBS", band="B",
                            error=error.astype(np.float32), ensure_filter=False)
        resolver = mock.Mock()
        resolver.get_redshift.return_value = 0.01
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = inputGenerator.dataframe_generator(
                image_set, "cigale", metadata_resolver=resolver,
                error_model_config={"calibration_floor": {"OBS": 0.05}},
            )
        flux_column = [c for c in df.columns if c.endswith("B") and not c.endswith("_err")][0]
        return df, flux_column, f"{flux_column}_err"

    def test_bin_and_total_errors(self):
        from Spec7DT.utils.file_generator import add_total_flux_rows, error_components

        df, flux_column, error_column = self._catalogue()
        stat = np.sqrt((1.2 * 0.5) ** 2 + 0.3**2)
        np.testing.assert_allclose(df[error_column].to_numpy(), np.hypot(stat, 0.05 * 5.0), rtol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            totals = add_total_flux_rows(df, {"G": {"redshift": 0.01, "distance": 10.0}},
                                         metadata_config={"use_remote": False})
        total = totals.loc[totals["id"] == "G_Total"]
        # 12 white bins: s_T = 0.5 sqrt(12); sigma_b is replaced by N delta0 = 12 x 0.4.
        expected_stat = np.hypot(1.2 * 0.5 * np.sqrt(12), 12 * 0.4)
        self.assertAlmostEqual(total[error_column].iloc[0],
                               np.hypot(expected_stat, 0.05 * 60.0), places=4)
        parts = error_components(totals)
        bins = parts[(parts["column"] == flux_column) & (parts["id"] != "G_Total")]
        np.testing.assert_allclose(bins["background"], 0.3)
        np.testing.assert_allclose(bins["stat"], 1.2 * 0.5, rtol=1e-5)
        total_part = parts[parts["id"] == "G_Total"].iloc[0]
        self.assertAlmostEqual(total_part["background"], 12 * 0.4)
        self.assertAlmostEqual(total_part["stat"], 1.2 * 0.5 * np.sqrt(12), places=4)

    def test_errmodel_table_round_trip(self):
        from Spec7DT.utils.file_generator import (
            ERROR_MODEL_KEY, _error_model_hdus, read_catalog_error_model,
        )

        df, flux_column, error_column = self._catalogue()
        model = df.attrs[ERROR_MODEL_KEY]
        hdus = _error_model_hdus(model, ["G"], {"G": [("OBS", "B", flux_column, error_column)]})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cat.fits"
            fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path)
            restored = read_catalog_error_model(path)
        band = restored["galaxies"]["G"]["bands"][flux_column]
        self.assertEqual((band["sigma_b"], band["sigma_b_source"], band["delta0"], band["err_chi_factor"]),
                         (0.3, "local", 0.4, 1.2))



def _lameff_cube(root):
    """Synthetic CUBE-COMMON cube with WAVELENGTH_EFF = base + 1e-3 x and constant BANDWIDTH/STD."""
    from test_spherex_cube_psfcommon import _cube_header, write_psfcommon_cube

    path = Path(root) / "NGC9999-SPHEREx-MOSAIC-PSFCOMMON.fits"
    write_psfcommon_cube(path)
    with fits.open(path, mode="update") as hdul:
        planes, ny, nx = hdul["IMAGE_MJYPIX"].data.shape
        base = np.asarray(hdul["WAVELENGTH_EFF"].data[:, 0, 0], dtype=np.float32)
        x = np.arange(nx, dtype=np.float32)
        lam = base[:, None, None] + 1e-3 * x[None, None, :] + np.zeros((planes, ny, nx), np.float32)
        hdul["WAVELENGTH_EFF"].data = lam
        hdul.append(fits.ImageHDU(
            np.full((planes, ny, nx), 0.05, np.float32), header=_cube_header("um"), name="BANDWIDTH_EFF"
        ))
        hdul.append(fits.ImageHDU(
            np.full((planes, ny, nx), 0.002, np.float32), header=_cube_header("um"), name="WAVELENGTH_STD"
        ))
    return path


class EffectiveWavelengthTests(unittest.TestCase):
    """Item 14(a): flux-weighted effective wavelength of each bin (0.18)."""

    def setUp(self):
        from test_spherex_cube_psfcommon import _quiet_load

        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.cube = _lameff_cube(self.root)
        self.image_set = _quiet_load(self.cube)
        self.galaxy = "NGC9999"
        self.bands = list(self.image_set.data[self.galaxy]["SPHEREx"])

    def tearDown(self):
        self.directory.cleanup()

    def _bin(self, band, flux=None, bin_size=3):
        from Spec7DT.division.binning import Bin

        image_set, galaxy = self.image_set, self.galaxy
        if flux is not None:
            image_set.update_data(flux.astype(np.float32), galaxy, "SPHEREx", band)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Bin.do_binning(
                bin_size,
                np.asarray(image_set.data[galaxy]["SPHEREx"][band]),
                np.asarray(image_set.error[galaxy]["SPHEREx"][band]),
                galaxy, "SPHEREx", band, image_set,
            )
        return image_set.get_wavelength_maps(galaxy, "SPHEREx", band)

    def test_importer_records_the_maps(self):
        from Spec7DT.utils.effective_wavelength import band_record

        record = band_record(self.image_set, self.galaxy, "SPHEREx", self.bands[0])
        self.assertEqual(set(record["hdus"]), {"lam_eff", "bw_eff", "lam_std"})
        self.assertEqual(Path(record["path"]), self.cube.resolve())

    def test_bin_gets_the_max_flux_weighted_mean(self):
        band = self.bands[0]
        plane = self.image_set.product_metadata[self.galaxy]["SPHEREx"][band].plane
        flux = np.ones((41, 41))
        flux[3:6, 3:6] = [[1.0, 2.0, 3.0], [1.0, 2.0, -5.0], [1.0, 2.0, 3.0]]
        maps = self._bin(band, flux)
        self.assertEqual(maps.grid, "native")
        lam = fits.getdata(self.cube, "WAVELENGTH_EFF")[plane, 3:6, 3:6].astype(float)
        weight = np.maximum(flux[3:6, 3:6], 0.0)
        expected = (weight * lam).sum() / weight.sum()
        self.assertAlmostEqual(float(maps.lam_eff[1, 1]), expected, places=5)
        self.assertAlmostEqual(float(maps.weight[1, 1]), weight.sum(), places=4)
        self.assertEqual(float(maps.flag[1, 1]), 0.0)
        self.assertAlmostEqual(float(maps.bw_eff[1, 1]), 0.05, places=6)
        variance = (weight * (0.002 ** 2 + lam ** 2)).sum() / weight.sum() - expected ** 2
        self.assertAlmostEqual(float(maps.lam_std[1, 1]), np.sqrt(variance), places=5)

    def test_bin_without_positive_flux_uses_the_unweighted_mean(self):
        band = self.bands[0]
        plane = self.image_set.product_metadata[self.galaxy]["SPHEREx"][band].plane
        flux = np.ones((41, 41))
        flux[3:6, 3:6] = -1.0
        maps = self._bin(band, flux)
        lam = fits.getdata(self.cube, "WAVELENGTH_EFF")[plane, 3:6, 3:6].astype(float)
        self.assertEqual(float(maps.flag[1, 1]), 1.0)
        self.assertAlmostEqual(float(maps.lam_eff[1, 1]), lam.mean(), places=5)

    def test_coarser_grid_is_interpolated(self):
        from Spec7DT.utils.effective_wavelength import band_record, sample_native_maps

        band = self.bands[0]
        record = band_record(self.image_set, self.galaxy, "SPHEREx", band)
        header = self.image_set.header[self.galaxy]["SPHEREx"][band].copy()
        header["CDELT1"] *= 2.0
        header["CDELT2"] *= 2.0
        header["CRPIX1"] = (header["CRPIX1"] + 0.5) / 2.0
        header["CRPIX2"] = (header["CRPIX2"] + 0.5) / 2.0
        maps, grid = sample_native_maps(record, header, (20, 20))
        self.assertEqual(grid, "interpolated")
        plane = record["plane"]
        lam = fits.getdata(self.cube, "WAVELENGTH_EFF")[plane]
        # Coarse pixel i is centred on native pixel 2 i + 0.5: the mean of two columns.
        self.assertAlmostEqual(float(maps["lam_eff"][5, 5]), float(lam[11, 10:12].mean()), places=5)

    def test_missing_cube_gives_an_alert_and_no_maps(self):
        band = self.bands[0]
        product = self.image_set.product_metadata[self.galaxy]["SPHEREx"][band]
        product.provenance["wavelength_maps"]["path"] = str(self.root / "gone.fits")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from Spec7DT.division.binning import Bin

            Bin.do_binning(
                3,
                np.asarray(self.image_set.data[self.galaxy]["SPHEREx"][band]),
                np.asarray(self.image_set.error[self.galaxy]["SPHEREx"][band]),
                self.galaxy, "SPHEREx", band, self.image_set,
            )
        self.assertIsNone(self.image_set.get_wavelength_maps(self.galaxy, "SPHEREx", band))
        self.assertTrue(any("effective-wavelength maps" in m for m in _runtime_messages(caught)))

    def test_checkpoint_hdu_round_trip(self):
        from Spec7DT.utils.effective_wavelength import read_checkpoint_maps

        maps = self._bin(self.bands[0])
        path = self.root / "checkpoint.fits"
        fits.HDUList([fits.PrimaryHDU(np.zeros((2, 2), np.float32)), maps.to_hdu()]).writeto(path)
        restored = read_checkpoint_maps(path)
        for name in ("lam_eff", "bw_eff", "lam_std", "weight", "flag"):
            np.testing.assert_array_equal(restored.plane(name), maps.plane(name))
        self.assertEqual(restored.grid, maps.grid)

    def test_catalogue_table_fits_hdu_and_total_row(self):
        import copy
        import pickle

        import pandas as pd
        from Spec7DT.core import CatalogFrame
        from Spec7DT.utils.effective_wavelength import (
            EFFECTIVE_WAVELENGTH_KEY,
            catalog_effective_wavelength,
            read_catalog_effective_wavelength,
        )
        from Spec7DT.utils.file_generator import (
            concat_catalogs,
            inputGenerator,
            write_image_set_catalog,
        )

        for band in self.bands:
            self._bin(band)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = inputGenerator.dataframe_generator(self.image_set, "cigale")
        table = df.attrs[EFFECTIVE_WAVELENGTH_KEY]
        frame = table.frame(self.galaxy)
        self.assertEqual(frame["id"].tolist(), df["id"].tolist())
        self.assertFalse([column for column in df.columns if "_lam_" in column])
        self.assertIs(copy.deepcopy(df.attrs)[EFFECTIVE_WAVELENGTH_KEY], table)
        self.assertEqual(catalog_effective_wavelength(pickle.loads(pickle.dumps(df))), table)
        self.assertIn(EFFECTIVE_WAVELENGTH_KEY, pd.concat([df, df.copy()]).attrs)
        self.assertEqual(concat_catalogs([df]).attrs[EFFECTIVE_WAVELENGTH_KEY], table)

        output = self.root / "catalog.fits"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            write_image_set_catalog(
                self.image_set,
                CatalogFrame(data=df, catalog_type="cigale"),
                output,
                include_total=True,
                galaxy_metadata={self.galaxy: {"redshift": 0.001, "distance": 10.0}},
            )
        with fits.open(output) as hdul:
            self.assertIn("NGC9999_LAMEFF", hdul)
            data = hdul["NGC9999_LAMEFF"].data
            self.assertEqual(hdul["NGC9999_LAMEFF"].header["LAMGRID"], "native")
            self.assertFalse([name for name in hdul["NGC9999"].columns.names if "_lam_" in name])
        flux_column = table.bands(self.galaxy)[0]
        total = data[data["id"] == "NGC9999_Total"][0]
        rows = frame.loc[np.isfinite(df[flux_column].to_numpy(float))]
        weight = rows[f"{flux_column}_lam_wgt"].to_numpy(float)
        lam = rows[f"{flux_column}_lam_eff"].to_numpy(float)
        self.assertAlmostEqual(
            float(total[f"{flux_column}_lam_eff"]), (weight * lam).sum() / weight.sum(), places=5
        )
        self.assertEqual(int(total[f"{flux_column}_lam_flag"]), 0)
        self.assertEqual(read_catalog_effective_wavelength(output), table)



def _add_wing_cards(path, fractions=(1.9, 1.4, 1.5, 4.1, 4.7, 7.5), radius=12):
    with fits.open(path, mode="update") as hdul:
        header = hdul[0].header
        header["WINGR"] = radius
        header["EPSFSTMP"] = "33x33@5x"
        for index, value in enumerate(fractions, start=1):
            header[f"WINGF{index}"] = value


class WingModelTests(unittest.TestCase):
    """Item 14(b), option A: opt-in SPHEREx wing model and a common wing target (0.18)."""

    def setUp(self):
        from test_spherex_cube_psfcommon import write_psfcommon_cube

        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.cube = self.root / "NGC9999-SPHEREx-MOSAIC-PSFCOMMON.fits"
        write_psfcommon_cube(self.cube)

    def tearDown(self):
        self.directory.cleanup()

    def _load(self, **kwargs):
        from Spec7DT.utils.spherex_cube import SpherexMosaicImporter

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SpherexMosaicImporter().load(self.cube, galaxy_name="NGC9999", channels=[0], **kwargs)

    def test_inner_radius_comes_from_the_epsf_stamp(self):
        from Spec7DT.handlers.spherex_psfcommon import wing_inner_radius

        self.assertAlmostEqual(wing_inner_radius("33x33@5x"), 3.3)
        self.assertAlmostEqual(wing_inner_radius("41x41@5x"), 4.1)
        self.assertAlmostEqual(wing_inner_radius(None), 3.3)

    def test_wing_prf_holds_the_wing_fraction_inside_the_wing_radius(self):
        from Spec7DT.handlers.spherex_psfcommon import spherex_wing_prf
        from Spec7DT.utils.spherex_cube import spherex_prf

        model = spherex_wing_prf(1.124, 0.075, 3.3, 12.0, 5)
        core = spherex_prf(1.124, 5)
        self.assertAlmostEqual(float(model.sum()), 1.0, places=12)
        self.assertEqual(model.shape[0] % 2, 1)
        pad = (model.shape[0] - core.shape[0]) // 2
        wing = model * 1.075 - np.pad(core, pad)
        self.assertAlmostEqual(float(wing.sum()), 0.075, places=10)
        self.assertGreaterEqual(float(wing.min()), -1e-15)
        y, x = np.indices(model.shape) - (model.shape[0] - 1) / 2.0
        radius = np.hypot(x, y) / 5.0
        self.assertLess(float(model[radius > 12.0 + 0.75].sum()), 1e-12)
        self.assertLess(float(wing[radius < 3.3 - 0.75].sum()), 1e-12)
        np.testing.assert_allclose(model, model.T, atol=1e-15)

    def test_wing_model_needs_the_wing_cards(self):
        with self.assertRaisesRegex(ValueError, "WINGR"):
            self._load(psf_wing_model=True)

    def test_wing_model_is_recorded_and_off_by_default(self):
        _add_wing_cards(self.cube)
        image_set = self._load()
        band = next(iter(image_set.data["NGC9999"]["SPHEREx"]))
        self.assertFalse(image_set.product_metadata["NGC9999"]["SPHEREx"][band].provenance["psf_wing_model"])
        self.assertIs(image_set.header["NGC9999"]["SPHEREx"][band]["SPXWINGM"], False)
        image_set = self._load(psf_wing_model=True)
        self.assertTrue(image_set.product_metadata["NGC9999"]["SPHEREx"][band].provenance["psf_wing_model"])
        self.assertIs(image_set.header["NGC9999"]["SPHEREx"][band]["SPXWINGM"], True)

    def test_provider_model_has_the_detector_wing(self):
        from Spec7DT.handlers.spherex_psfcommon import SpherexPSFCommonProvider, spherex_wing_prf
        from Spec7DT.psf.models import PSFRequest
        from Spec7DT.reduction.PSF_safe import SafePSFConfig, _validate_psf

        _add_wing_cards(self.cube)
        image_set = self._load(psf_wing_model=True)
        band = next(iter(image_set.data["NGC9999"]["SPHEREx"]))
        product = image_set.product_metadata["NGC9999"]["SPHEREx"][band]
        SpherexPSFCommonProvider._grid_cache.clear()
        SpherexPSFCommonProvider._resolved_cache.clear()
        provider = SpherexPSFCommonProvider(validator=_validate_psf)
        header = image_set.header["NGC9999"]["SPHEREx"][band]
        request = PSFRequest(product, "NGC9999", "SPHEREx", band, (41, 41), header)
        resolved = provider.resolve(request, SafePSFConfig())
        sigma = product.provenance["target_sigma_pixel"]
        np.testing.assert_allclose(
            resolved.representative.data, spherex_wing_prf(sigma, 0.019, 3.3, 12.0, 5),
            rtol=0, atol=1e-7,
        )
        provenance = resolved.representative.provenance
        self.assertTrue(provenance["wing_light_modeled"])
        self.assertEqual(provenance["psf_model_scope"], "gaussian-core+r3-wing")
        self.assertAlmostEqual(provenance["wing_fraction"], 0.019)
        self.assertFalse(provenance["wing_beyond_modeled"])

    def test_binned_solve_retries_with_the_target_support(self):
        from Spec7DT.reduction import PSF_safe
        from Spec7DT.reduction.PSF_safe import SafePSFConfig, _binned_kernel_match

        config = SafePSFConfig(max_kernel_size=21)
        y, x = np.indices((161, 161)) - 80.0
        radius = np.hypot(x, y)
        source = np.exp(-0.5 * (radius / 2.0) ** 2)
        target = np.where(radius < 50.0, np.exp(-radius / 20.0), 0.0)
        source, target = source / source.sum(), target / target.sum()
        calls = []
        good = (np.ones((3, 3), np.float32), None, None, {"l1_error": 0.001})

        def attempt(sources, targets, weights, required, factor, cfg, **kwargs):
            calls.append((required, factor, kwargs))
            if len(calls) == 1:
                return "failed", (None, None, None, {"l1_error": 0.5}), 21, 1e-3
            return "ok", good, 99, 0.0

        messages = []
        with mock.patch.object(PSF_safe, "_binned_kernel_attempt", side_effect=attempt), \
                mock.patch.object(PSF_safe, "emit_detail", side_effect=messages.append):
            result = _binned_kernel_match([source], [target], [1.0], 49, 21, config)
        self.assertIs(result, good)
        self.assertEqual(len(calls), 2)
        support = PSF_safe._support_radius(target)
        self.assertGreater(support, 48.0)
        required, factor, kwargs = calls[1]
        self.assertEqual(required, 2 * int(np.ceil(1.1 * support)) + 1)
        self.assertEqual(factor, 3)
        self.assertEqual(kwargs, {"size_limit": 43, "floor_fallback": True})
        self.assertTrue(any("target support" in message for message in messages), messages)

    def test_binned_solve_without_edge_failure_is_not_retried(self):
        from Spec7DT.reduction import PSF_safe
        from Spec7DT.reduction.PSF_safe import SafePSFConfig, _binned_kernel_match

        calls = []

        def attempt(*args, **kwargs):
            calls.append(kwargs)
            return "failed", (None, None, None, {"l1_error": 0.5}), 21, 1e-6

        with mock.patch.object(PSF_safe, "_binned_kernel_attempt", side_effect=attempt):
            with self.assertRaises(RuntimeError):
                _binned_kernel_match([np.ones((61, 61))], [np.ones((61, 61))], [1.0], 49, 21,
                                     SafePSFConfig(max_kernel_size=21))
        self.assertEqual(calls, [{}])

    def test_support_radius_and_floor_removal(self):
        from Spec7DT.reduction.PSF_safe import _remove_kernel_floor, _support_radius

        array = np.zeros((41, 41))
        array[20, 20] = 1.0
        array[20, 35] = 1e-3
        self.assertAlmostEqual(_support_radius(array), 15.0)
        kernel = np.full((11, 11), 1e-6)
        kernel[5, 5] = 1.0
        cleaned, floor = _remove_kernel_floor(kernel)
        self.assertAlmostEqual(floor, 1e-6)
        self.assertEqual(float(cleaned[0, 0]), 0.0)
        self.assertAlmostEqual(float(cleaned.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
