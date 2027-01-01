"""StarMaskConfig: foreground confirmation, contamination radii and the common mask."""

import json
import math
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_fill_holes, gaussian_filter, label

from Spec7DT import StarMaskConfig as ExportedConfig
from Spec7DT.manipulation.mask import Masking, StarMaskConfig
from Spec7DT.utils.checkpoint import from_jsonable, to_jsonable
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils.metadata import GalaxyMetadataConfig, GalaxyMetadataResolver

PIXEL_SCALE = 6.15
GALAXY = "G1"


def make_header(size, scale=PIXEL_SCALE, crpix=None):
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = header["NAXIS2"] = size
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = 150.0, 2.0
    header["CRPIX1"] = header["CRPIX2"] = (size + 1) / 2 if crpix is None else crpix
    header["CD1_1"], header["CD2_2"] = -scale / 3600, scale / 3600
    header["CD1_2"] = header["CD2_1"] = 0.0
    header["CUNIT1"] = header["CUNIT2"] = "deg"
    return header


def resolver():
    return GalaxyMetadataResolver(
        metadata={GALAXY: {"coord": (150.0, 2.0)}},
        config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False),
    )


def moffat(shape, x, y, fwhm, peak, beta=3.0):
    yy, xx = np.indices(shape)
    gamma = fwhm / (2 * math.sqrt(2 ** (1 / beta) - 1))
    return peak * (1 + ((xx - x) ** 2 + (yy - y) ** 2) / gamma ** 2) ** -beta


def disk(size, peak=200.0, scale_length=18.0, axis_ratio=0.6, seeing=2.5):
    """Inclined exponential disk, smoothed like the images."""
    yy, xx = np.indices((size, size))
    center = (size - 1) / 2
    image = peak * np.exp(-np.hypot(xx - center, (yy - center) / axis_ratio) / scale_length)
    return gaussian_filter(image, seeing / 2.355)


def star_rows(header, stars):
    """Gaia table of ``[(x, y, overrides), ...]``; confirmed foreground stars by default."""
    rows = []
    for x, y, overrides in stars:
        ra, dec = WCS(header).all_pix2world(x, y, 0)
        rows.append({
            "RA_ICRS": float(ra), "DE_ICRS": float(dec), "Gmag": 15.0, "Plx": 5.0, "e_Plx": 0.1,
            "PM": 20.0, "e_PM": 0.1, "QSO": 0, "Gal": 0, **overrides,
        })
    return pd.DataFrame(rows)


def make_image_set(images, header, errors):
    """``{(observatory, band): image}`` on one header (or a header per band)."""
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set.filter_inst = SimpleNamespace(get_filter=mock.Mock(side_effect=KeyError))
    for key, image in images.items():
        image_set.add_array(
            image.astype(np.float32),
            (header[key] if isinstance(header, dict) and key in header else header).copy(),
            galaxy_name=GALAXY, observatory=key[0], band=key[1],
            error=np.full(image.shape, errors[key], dtype=np.float32), ensure_filter=False,
        )
    return image_set


def run_mask(image_set, config, manual=None):
    """Mask every band like the pipeline does; returns ``{(observatory, band): mask}``."""
    masks = {}
    for observatory, bands in image_set.data[GALAXY].items():
        for band in list(bands):
            Masking.adapt_mask(
                image_data=image_set.data[GALAXY][observatory][band],
                header=image_set.header[GALAXY][observatory][band],
                error_data=image_set.error[GALAXY][observatory][band],
                galaxy_name=GALAXY, observatory=observatory, band=band, image_set=image_set,
                manual=manual, gaia_mask=config, metadata_resolver=resolver(),
            )
            masks[observatory, band] = np.isnan(image_set.data[GALAXY][observatory][band])
    return masks


class QuietTestCase(unittest.TestCase):
    def setUp(self):
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter("ignore")


class ConfigTests(QuietTestCase):
    def test_exported(self):
        self.assertIs(ExportedConfig, StarMaskConfig)

    def test_validation(self):
        for settings in (
            {"radius_policy": "other"}, {"contamination_tolerance": -0.1},
            {"contamination_tolerance": math.nan}, {"stat_sigma": 0.0}, {"detect_sigma": -1.0},
            {"parallax_sigma": -1.0}, {"pm_sigma": -1.0}, {"no_astrometry_gmag_max": math.inf},
            {"gmag_max": math.nan}, {"psf_moffat_beta": 1.0}, {"segmentation_npixels": 0},
            {"segmentation_npixels": "many"}, {"segmentation_npixels_psf_scale": 0.0},
            {"segmentation_psf_margin_fwhm": -0.1}, {"ruwe_max": 0.0},
            {"nucleus_protection_fwhm": -1.0}, {"saturation_level": 0.0},
            {"saturation_level": {"7DT": -1.0}}, {"saturation_level": {"": 1.0}},
            {"saturation_level": {"7DT": True}}, {"saturation_level": True},
            {"stat_sigma": True}, {"min_radius_fwhm": False}, {"gmag_max": np.True_},
            {"max_radius_arcsec": True}, {"error_fill": True}, {"gaia_row_limit": True},
            {"query_radius_margin": True}, {"segmentation_npixels": True},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                StarMaskConfig(**settings)
        StarMaskConfig(no_astrometry_gmag_max=None, gmag_max=18.0, segmentation_npixels=7,
                       ruwe_max=1.4, saturation_level={"7DT": 6e4, "GALEX/NUV": None})

    def test_saturation_level_of_a_band(self):
        config = Masking._gaia_config(StarMaskConfig(
            saturation_level={"7DT": 10.0, "7dt/M650": 20.0, "GALEX.NUV": 30.0}
        ))
        for band, expected in (
            (("7DT", "m500"), 10.0), (("7DT", "m650"), 20.0), (("GALEX", "NUV"), 30.0),
            (("GALEX", "FUV"), None), (("SPHEREx", "D2"), None),
        ):
            self.assertEqual(Masking._saturation_level(config, *band), expected, band)
        single = Masking._gaia_config(StarMaskConfig(saturation_level=5.0))
        self.assertEqual(Masking._saturation_level(single, "7DT", "m650"), 5.0)

    def test_contamination_settings(self):
        expected = Masking._gaia_config(StarMaskConfig())
        self.assertEqual(expected["radius_policy"], "contamination")
        self.assertTrue(expected["band_consistent"])
        self.assertEqual(expected["unmatched_gaia_policy"], "foreground")
        self.assertEqual(expected["segmentation_npixels"], "auto")
        for value in ("auto", "Contamination", {"radius_policy": "contamination"}, expected):
            with self.subTest(value=value):
                self.assertEqual(Masking._gaia_config(value), expected)
        custom = Masking._gaia_config(
            {"radius_policy": "contamination", "band_consistent": False, "min_radius_fwhm": 1.0}
        )
        self.assertFalse(custom["band_consistent"])
        self.assertEqual(custom["min_radius_fwhm"], 1.0)

    def test_legacy_settings_are_unchanged(self):
        self.assertIsNone(Masking._gaia_config(None))
        self.assertIsNone(Masking._gaia_config(False))
        for value in (True, {}, "stars.csv"):
            config = Masking._gaia_config(value)
            self.assertEqual(config["radius_policy"], "legacy")
            self.assertFalse(config["band_consistent"])
            self.assertEqual(config["unmatched_gaia_policy"], "significant_or_bright")
            self.assertEqual(config["segmentation_npixels"], 30)
            self.assertEqual(config["min_radius_fwhm"], 1.0)

    def test_checkpoint_round_trip(self):
        config = StarMaskConfig(query=False, catalog=star_rows(make_header(21), [(3, 4, {})]),
                                contamination_tolerance=0.05, ruwe_max=1.4,
                                saturation_level={"7DT": 100.0})
        stored = from_jsonable(json.loads(json.dumps(to_jsonable(config))))
        restored, original = Masking._gaia_config(stored), Masking._gaia_config(config)
        # A run that goes on from a checkpoint finds its own masks again.
        self.assertEqual(Masking._config_signature(restored), Masking._config_signature(original))
        pd.testing.assert_frame_equal(restored.pop("catalog"), original.pop("catalog"))
        self.assertEqual(restored, original)

    def test_reference_is_deferred(self):
        image_set = SimpleNamespace()
        arguments = dict(image_data=None, header=None, error_data=None, galaxy_name=GALAXY,
                         observatory="7DT", band="m650", image_set=image_set)
        result = Masking.prepare_gaia_reference(**arguments, gaia_mask=StarMaskConfig())
        self.assertEqual(result["status"], "deferred_band_consistent")
        self.assertIsNone(result["mask_sources"])
        self.assertIs(image_set._gaia_mask_reference_cache[GALAXY], result)
        again = Masking.prepare_gaia_reference(
            **arguments, gaia_mask=StarMaskConfig(debug=True)      # not a mask setting
        )
        self.assertIs(again, result)
        changed = Masking.prepare_gaia_reference(
            **arguments, gaia_mask=StarMaskConfig(gmag_max=17.0)
        )
        self.assertIsNot(changed, result)
        legacy = Masking.prepare_gaia_reference(
            **arguments, gaia_mask={"query": False, "reference_detection_mode": "off"}
        )
        self.assertEqual(legacy["status"], "legacy")


class ForegroundTests(QuietTestCase):
    HII = {"Plx": 0.05, "e_Plx": 0.1, "PM": 0.1, "e_PM": 0.1, "Gmag": 14.0}
    FAINT = {"Plx": np.nan, "e_Plx": np.nan, "PM": np.nan, "e_PM": np.nan, "Gmag": 19.2}
    SATURATED = {**FAINT, "Gmag": 10.5}

    def setUp(self):
        super().setUp()
        self.header = make_header(51)

    def source(self, **overrides):
        table = star_rows(self.header, [(20, 20, overrides)])
        return Masking.normalize_gaia_catalog(Masking, table)[0]

    def accepted(self, overrides, config):
        return Masking.is_gaia_foreground_candidate(
            Masking, self.source(**overrides), Masking._gaia_config(config)
        )

    def test_candidates_in_both_policies(self):
        for config in (StarMaskConfig(), True):
            with self.subTest(config=config):
                self.assertTrue(self.accepted({}, config))
                self.assertFalse(self.accepted(self.HII, config))
                self.assertFalse(self.accepted(self.FAINT, config))
                self.assertTrue(self.accepted(self.SATURATED, config))
                self.assertFalse(self.accepted({"QSO": 1}, config))
                self.assertFalse(self.accepted({"Gal": 1}, config))

    def test_magnitude_limits(self):
        self.assertFalse(self.accepted({"Gmag": 19.0}, {"gmag_max": 18.0}))
        self.assertTrue(self.accepted({"Gmag": 17.0}, {"gmag_max": 18.0}))
        self.assertFalse(self.accepted(self.SATURATED, {"no_astrometry_gmag_max": None}))
        self.assertTrue(self.accepted(self.HII, {"require_astrometric_foreground": False}))

    def test_negative_parallax_is_not_a_star(self):
        spurious = {"Plx": -1.0, "e_Plx": 0.2, "PM": 0.1, "e_PM": 0.1}
        for config in (StarMaskConfig(), True):
            self.assertFalse(self.accepted(spurious, config))
            self.assertTrue(self.accepted({**spurious, "Plx": 1.0}, config))
            self.assertTrue(self.accepted({**spurious, "PM": 5.0}, config))

    def test_ruwe_limit(self):
        limited = StarMaskConfig(ruwe_max=1.4)
        self.assertTrue(self.accepted({"RUWE": 5.0}, StarMaskConfig()))
        self.assertFalse(self.accepted({"RUWE": 5.0}, limited))
        self.assertTrue(self.accepted({"RUWE": 1.1}, limited))
        self.assertTrue(self.accepted({"RUWE": np.nan}, limited))
        self.assertTrue(self.accepted({"RUWE": 5.0, "Gmag": 10.0}, limited))

    def test_proper_motion_alone_confirms(self):
        self.assertTrue(self.accepted({"Plx": np.nan, "e_Plx": np.nan}, StarMaskConfig()))

    def test_reference_matching(self):
        config = Masking._gaia_config(True)
        table = star_rows(self.header, [
            (10, 10, {}), (30, 30, self.HII), (40, 10, self.FAINT), (10, 40, self.SATURATED),
        ])
        sources = Masking.normalize_gaia_catalog(Masking, table)
        detections = [
            {"x": 0.0, "y": 0.0, "ra": item["ra"], "dec": item["dec"], "snr": 50.0}
            for item in sources
        ]
        matches, _ = Masking.match_reference_sources(
            detections, sources, self.header, 6.0, config
        )
        self.assertEqual(sorted(record["gaia_index"] for record in matches), [0, 3])
        # Unmatched records: 'foreground' applies the same test.
        records = Masking.unmatched_gaia_records(
            sources, set(), self.header, Masking._gaia_config(StarMaskConfig())
        )
        self.assertEqual([record["gaia_index"] for record in records], [0, 3])
        with self.assertRaises(ValueError):
            Masking.unmatched_gaia_records(
                sources, set(), self.header, {"unmatched_gaia_policy": "other"}
            )

    def test_build_gaia_reference_rejects_hii_region(self):
        rng = np.random.default_rng(3)
        size, positions = 101, [(20, 25), (75, 30), (60, 80), (30, 70)]
        header = make_header(size)
        image = rng.normal(0, 0.5, (size, size))
        for x, y in positions:
            image += moffat(image.shape, x, y, 2.5, 100.0)
        image_set = make_image_set({("7DT", "m650"): image}, header, {("7DT", "m650"): 0.5})
        image_set.filter_inst = SimpleNamespace(
            get_filter=lambda **kwargs: SimpleNamespace(pivot_wavelength=6500.0)
        )
        image_set.psf = (GALAXY, "7DT", "m650", 2.5 * PIXEL_SCALE)
        table = star_rows(header, [(*positions[0], {}), (*positions[1], {}),
                                   (*positions[2], {}), (*positions[3], self.HII)])
        settings = {"query": False, "catalog": table}

        def used(key, **extra):
            reference = Masking.build_gaia_reference(
                image_set, GALAXY, Masking._gaia_config({**settings, **extra})
            )
            self.assertEqual(reference["status"], "ready")
            return {record["source"]["catalog_index"] for record in reference[key]}

        self.assertEqual(used("mask_sources", radius_policy="contamination"), {0, 1, 2})
        # The 0.18 policy never matches it to a detection either; as an unmatched source
        # it still passes the 'bright' rule (G <= 15).
        self.assertEqual(used("matched_sources"), {0, 1, 2})

    def test_stored_reference_is_checked_again(self):
        image = moffat((51, 51), 20, 20, 2.5, 100.0)
        source = self.source(**self.HII)
        record = {"kind": "matched", "source": source, "ra": source["ra"], "dec": source["dec"],
                  "reference_radius_arcsec": 20.0}
        debug = {}
        for config in (Masking._gaia_config(True), Masking._gaia_config(StarMaskConfig())):
            mask = Masking.gaia_source_mask(
                Masking, image, self.header, 2.5, config, debug_sources=debug,
                reference_sources=[record],
            )
            self.assertFalse(mask.any())
        self.assertEqual(len(debug["rejected"]), 2)


class ContaminationRadiusTests(QuietTestCase):
    SIZE, FWHM, SIGMA = 121, 2.5, 0.5

    def mask(self, stars, extra=0.0, noise=0.0, **settings):
        """Mask of stars ``(x, y, peak)`` on the inclined disk, without segmentation."""
        header = make_header(self.SIZE)
        image = disk(self.SIZE) + extra
        for x, y, peak in stars:
            image = image + moffat(image.shape, x, y, self.FWHM, peak)
        if noise:
            image = image + np.random.default_rng(11).normal(0, noise, image.shape)
        key = ("7DT", "m650")
        image_set = make_image_set({key: image}, header, {key: self.SIGMA})
        config = StarMaskConfig(
            query=False, catalog=star_rows(header, [(x, y, {}) for x, y, _ in stars]),
            segmentation_mask=False, fallback_fwhm_arcsec=self.FWHM * PIXEL_SCALE, **settings,
        )
        mask = run_mask(image_set, config)[key]
        return mask, image_set._galaxy_mask_cache[GALAXY]["stars"], image_set

    def threshold_radius(self, x, y, peak):
        """Radius where the true star crosses the threshold for the true galaxy light there."""
        galaxy = disk(self.SIZE)[y, x]
        threshold = math.hypot(2 * self.SIGMA, 0.03 * galaxy)
        gamma = self.FWHM / (2 * math.sqrt(2 ** (1 / 3) - 1))
        return gamma * math.sqrt((peak / threshold) ** (1 / 3) - 1)

    def test_faint_star_on_bright_disk_is_not_masked(self):
        # Peak 2 on galaxy light of 80 to 115, steep and curved: below 3 %.
        for x, y in ((70, 60), (52, 64), (76, 60)):
            self.assertGreater(0.03 * disk(self.SIZE)[y, x], 2.4)
            for noise in (0.0, self.SIGMA):
                with self.subTest(x=x, noise=noise):
                    mask, stars, _ = self.mask([(x, y, 2.0)], noise=noise)
                    self.assertEqual(stars[0]["radius"], 0.0)
                    self.assertEqual(int(mask.sum()), 0)

    def test_disk_curvature_is_not_a_star(self):
        for x, y in ((70, 60), (60, 68), (80, 66), (90, 70)):
            with self.subTest(x=x, y=y):
                mask, _, _ = self.mask([(x, y, 0.0)], noise=self.SIGMA)
                self.assertFalse(mask.any())

    def test_bright_star_is_masked_to_the_threshold(self):
        for x, y, peak in ((80, 66, 400.0), (100, 70, 1500.0)):
            with self.subTest(peak=peak):
                mask, stars, _ = self.mask([(x, y, peak)], noise=self.SIGMA)
                self.assertLess(abs(stars[0]["radius"] - self.threshold_radius(x, y, peak)), 1.0)
                _, components = label(mask)
                self.assertEqual(components, 1)
                np.testing.assert_array_equal(binary_fill_holes(mask), mask)
                yy, xx = np.indices(mask.shape)
                np.testing.assert_array_equal(
                    mask, np.hypot(xx - x, yy - y) < stars[0]["radius"]
                )

    def test_radius_ignores_a_neighbouring_knot(self):
        x, y, peak = 84, 64, 40.0
        _, plain, _ = self.mask([(x, y, peak)], noise=self.SIGMA)
        knot = moffat((self.SIZE, self.SIZE), x + 5, y + 1, 2.0, 60.0)
        mask, stars, _ = self.mask([(x, y, peak)], extra=knot, noise=self.SIGMA)
        self.assertGreater(stars[0]["radius"], 0.0)
        self.assertLess(abs(stars[0]["radius"] - plain[0]["radius"]), 1.2)
        self.assertFalse(mask[y + 1, x + 5])
        _, components = label(mask)
        self.assertEqual(components, 1)

    def test_noise_comes_from_the_error_map(self):
        # The disk gradient around the star must not raise the threshold.
        x, y = 76, 60
        peak = 30.0
        _, stars, _ = self.mask([(x, y, peak)])
        self.assertLess(abs(stars[0]["radius"] - self.threshold_radius(x, y, peak)), 1.0)

    def test_undetected_and_close_stars(self):
        mask, stars, _ = self.mask([(15, 15, 0.0)], noise=self.SIGMA)
        self.assertFalse(mask.any())
        # Both halos of a close pair are masked (no cap from the neighbour distance).
        mask, stars, _ = self.mask([(20, 100, 500.0), (24, 100, 500.0)], noise=self.SIGMA)
        self.assertTrue(all(star["radius"] > 3.0 for star in stars))
        self.assertTrue(mask[100, 16:29].all())

    def test_radius_limits(self):
        _, stars, _ = self.mask([(80, 66, 5000.0)], max_radius_arcsec=4 * PIXEL_SCALE)
        self.assertLessEqual(stars[0]["radius"], 4.0 + 1e-9)
        _, stars, _ = self.mask([(15, 15, 1.6)], min_radius_fwhm=1.5, stat_sigma=1.0)
        self.assertAlmostEqual(stars[0]["radius"], 1.5 * self.FWHM)

    def record(self, image, error=None, **settings):
        config = Masking._gaia_config(StarMaskConfig(**settings))
        error = np.full(image.shape, self.SIGMA) if error is None else error
        return Masking._band_record("7DT/m650", image, error, config, None), config

    def radius(self, record, config, x, y, maximum=30.0):
        return Masking.contamination_radius(
            [record], float(x), float(y), np.empty((0, 2)), self.FWHM, maximum,
            Masking.moffat_profile(self.FWHM), config,
        )[0]

    def sky_radius(self, peak):
        gamma = self.FWHM / (2 * math.sqrt(2 ** (1 / 3) - 1))
        return gamma * math.sqrt((peak / (2 * self.SIGMA)) ** (1 / 3) - 1)

    def noise(self, seed=4):
        return np.random.default_rng(seed).normal(0, self.SIGMA, (81, 81))

    def test_star_outside_the_image(self):
        for x, peak in ((-2.0, 2000.0), (-4.0, 20000.0), (-1.0, 300.0)):
            image = self.noise() + moffat((81, 81), x, 40, self.FWHM, peak)
            radius = self.radius(*self.record(image), x, 40)
            self.assertLess(abs(radius - self.sky_radius(peak)), 1.5, x)
        # Nothing is masked when the star has no light in the image.
        for seed in range(10):
            self.assertEqual(self.radius(*self.record(self.noise(seed)), -3.0, 40), 0.0)

    def test_star_with_a_masked_core(self):
        x, y, peak = 40, 40, 5000.0
        rr = np.hypot(*(np.indices((81, 81)) - 40))
        star = self.noise() + moffat((81, 81), x, y, self.FWHM, peak)
        for kind in ("error", "nan", "zero"):
            image, error = star.copy(), np.full(star.shape, self.SIGMA)
            if kind == "error":                     # flagged, with a wrong flux
                image[rr < 3], error[rr < 3] = -50.0, 999.0
            else:
                image[rr < 3] = np.nan if kind == "nan" else 0.0
            radius = self.radius(*self.record(image, error), x, y)
            self.assertLess(abs(radius - self.sky_radius(peak)), 1.5, kind)
        # Only the hole: no light around it.
        image = self.noise()
        image[rr < 3] = np.nan
        self.assertEqual(self.radius(*self.record(image), x, y), 0.0)

    def test_masked_core_on_the_disk(self):
        size, x, y = self.SIZE, 80, 66
        yy, xx = np.indices((size, size))
        hole = np.hypot(xx - x, yy - y) < 2.5
        noise = np.random.default_rng(7).normal(0, self.SIGMA, hole.shape)
        for peak in (0.0, 1500.0):
            image = disk(size) + noise + moffat(hole.shape, x, y, self.FWHM, peak)
            image[hole] = np.nan
            radius = self.radius(*self.record(image), x, y)
            if peak:
                self.assertLess(abs(radius - self.threshold_radius(x, y, peak)), 1.5)
            else:
                self.assertEqual(radius, 0.0)

    def test_star_outside_beside_the_disk(self):
        """The disk, brighter inwards, does not widen the mask of a star off the image."""
        size, peak = self.SIZE, 3000.0
        for seed in range(4):
            noise = np.random.default_rng(seed).normal(0, self.SIGMA, (size, size))
            for x, y in ((-1.5, 60), (-2.5, 60)):
                image = disk(size) + noise + moffat((size, size), x, y, self.FWHM, peak)
                radius = self.radius(*self.record(image), x, y)
                self.assertLess(abs(radius - self.threshold_radius(0, y, peak)), 2.0)

    def test_saturated_core(self):
        peak = 20000.0
        rr = np.hypot(*(np.indices((81, 81)) - 40))
        image = np.minimum(self.noise() + moffat((81, 81), 40, 40, self.FWHM, peak), 1000.0)
        record, config = self.record(image, saturation_level=1000.0)
        self.assertGreater(rr[record["saturated"]].max(), self.FWHM)
        radius = self.radius(record, config, 40, 40)
        self.assertLess(abs(radius - self.sky_radius(peak)), 1.0)
        # Taken for a normal star, the flat top gives a smaller mask.
        self.assertLess(self.radius(*self.record(image), 40, 40), radius)

    def test_star_with_saturated_pixels_only(self):
        rr = np.hypot(*(np.indices((81, 81)) - 40))
        image = self.noise()
        image[rr <= 9] = 1000.0
        record, config = self.record(image, saturation_level=1000.0)
        # Its light ends at the saturated area: that area is masked at least.
        self.assertGreaterEqual(self.radius(record, config, 40, 40), 9.0)
        # Nothing else is valid in the window.
        image[rr > 9] = np.nan
        record, config = self.record(image, saturation_level=1000.0)
        radius = self.radius(record, config, 40, 40)
        self.assertGreaterEqual(radius, 1.5 * 9.0 + self.FWHM)
        self.assertLessEqual(radius, 1.5 * 9.5 + self.FWHM)
        self.assertEqual(self.radius(record, config, 40, 40, maximum=12.0), 12.0)
        # A bleed trail does not widen the mask.
        trail = self.noise()
        trail[rr <= 4] = 1000.0
        trail[40, :] = 1000.0
        record, config = self.record(trail, saturation_level=1000.0)
        self.assertLess(self.radius(record, config, 40, 40), 10.0)

    def test_halo_beyond_the_fit_window(self):
        """A halo wider than the PSF is not taken for background."""
        rr = np.hypot(*(np.indices((81, 81)) - 40))
        peak = 8000.0
        image = self.noise() + moffat(rr.shape, 40, 40, self.FWHM, peak)
        plain = self.radius(*self.record(image), 40, 40)
        self.assertLess(abs(plain - self.sky_radius(peak)), 0.5)
        record, config = self.record(image + 0.01 * peak * np.exp(-rr / 5.0))
        with mock.patch("Spec7DT.manipulation.mask._BRIGHT_PASSES", 0):
            single = self.radius(record, config, 40, 40)
        self.assertGreater(self.radius(record, config, 40, 40), single + 3.0)

    def test_background_outside_the_window_is_not_below_the_sky(self):
        image = disk(self.SIZE) + moffat((self.SIZE,) * 2, 90, 66, self.FWHM, 60.0) + 2.0
        record, config = self.record(image)
        record["sky"] = 2.0
        seen = []
        original = Masking._crossing_radius.__func__

        def spy(cls, excess, background, *args):
            seen.append(background)
            return original(cls, excess, background, *args)

        with mock.patch.object(Masking, "_crossing_radius", classmethod(spy)):
            self.radius(record, config, 90, 66)
        yy, xx = np.indices(image.shape)
        rr = np.hypot(xx - 90, yy - 66)[36:97, 60:121]
        self.assertEqual(seen[0].shape, rr.shape)
        self.assertGreaterEqual(seen[0][rr > 8.1].min(), 2.0)

    def test_flagged_pixels_do_not_enter_a_coadd(self):
        header = make_header(61)
        keys = [("7DT", f"m{400 + 25 * index}") for index in range(8)]
        images = {key: np.random.default_rng(3).normal(0, 1, (61, 61)) for key in keys}
        errors = {key: np.ones((61, 61)) for key in keys}
        images[keys[0]][20, 20], errors[keys[0]][20, 20] = 500.0, 999.0
        image_set = make_image_set(images, header, errors)
        config = Masking._gaia_config(StarMaskConfig())
        group = Masking.representative_bands(
            image_set, GALAXY, keys, config, np.zeros((61, 61), dtype=bool)
        )[0]
        self.assertLess(abs(group["flux"][20, 20]), 5.0)
        flux, sigma, valid = Masking._usable_band(
            np.ones((2, 3)), np.array([[1.0, 999.0, 0.0], [np.nan, -1.0, 2.0]]), config
        )
        np.testing.assert_array_equal(valid, [[True, False, False], [False, False, True]])
        # An error map without any positive value says nothing.
        _, _, valid = Masking._usable_band(np.ones((2, 2)), np.zeros((2, 2)), config)
        self.assertTrue(valid.all())

    def test_errors_are_filled(self):
        mask, _, image_set = self.mask([(80, 66, 400.0)])
        error = image_set.error[GALAXY]["7DT"]["m650"]
        self.assertTrue(np.all(error[mask] == 999.0))
        self.assertTrue(np.all(error[~mask] == self.SIGMA))

    def test_psf_stamp_profile(self):
        size = 31
        stamp = moffat((size, size), 15, 15, 5.0, 1.0)
        image_set = SimpleNamespace(psf_match={GALAXY: {"7DT": {"m650": SimpleNamespace(
            target_psf=SimpleNamespace(data=stamp, pixel_scale_arcsec=0.5)
        )}}})
        config = Masking._gaia_config(StarMaskConfig())
        # A stamp padded with zeros, or cut off, continues with the Moffat wing.
        reference = Masking.moffat_profile(2.5)
        padded = np.where(np.hypot(*(np.indices(stamp.shape) - 15)) <= 8, stamp, 0.0)
        image_set.psf_match[GALAXY]["7DT"]["m650"].target_psf.data = padded
        wing = Masking.target_psf_profile(image_set, GALAXY, 1.0, 2.5, config)
        radius = np.array([6.0, 10.0, 20.0])
        ratio = wing(radius) / reference(radius)
        self.assertTrue(np.all((ratio > 0.25) & (ratio < 1.2)), ratio)
        image_set.psf_match[GALAXY]["7DT"]["m650"].target_psf.data = stamp
        # Stamp pixels are half an image pixel: FWHM 2.5 image pixels.
        profile = Masking.target_psf_profile(image_set, GALAXY, 1.0, 2.5, config)
        radius = np.arange(0, 20, 0.25)
        np.testing.assert_allclose(profile(radius), Masking.moffat_profile(2.5)(radius), atol=0.03)
        self.assertEqual(float(profile(0.0)), 1.0)
        self.assertTrue(np.all(np.diff(profile(radius)) <= 1e-12))


class BandConsistencyTests(QuietTestCase):
    SIZE, FWHM = 101, 2.0
    BLUE, RED = (20, 75), (78, 24)

    def setUp(self):
        super().setUp()
        self.header = make_header(self.SIZE)
        rng = np.random.default_rng(5)
        shape = (self.SIZE, self.SIZE)
        galaxy = disk(self.SIZE, peak=30.0, scale_length=8.0)
        self.errors = {("GALEX", "NUV"): 0.2, ("7DT", "m500"): 0.3, ("SPHEREx", "D2"): 0.5}
        peaks = {("GALEX", "NUV"): (40.0, 0.0), ("7DT", "m500"): (60.0, 0.0),
                 ("SPHEREx", "D2"): (0.0, 90.0)}
        self.images = {
            key: galaxy + rng.normal(0, self.errors[key], shape)
            + moffat(shape, *self.BLUE, self.FWHM, blue) + moffat(shape, *self.RED, self.FWHM, red)
            for key, (blue, red) in peaks.items()
        }
        self.config = StarMaskConfig(
            query=False, catalog=star_rows(self.header, [(*self.BLUE, {}), (*self.RED, {})]),
            fallback_fwhm_arcsec=self.FWHM * PIXEL_SCALE,
        )

    def test_all_bands_get_one_mask(self):
        for segmentation in (True, False):
            config = StarMaskConfig(
                **{**self.config.to_dict(), "segmentation_mask": segmentation}
            )
            image_set = make_image_set(self.images, self.header, self.errors)
            with mock.patch.object(
                Masking, "build_galaxy_unified_mask",
                side_effect=Masking.build_galaxy_unified_mask,
            ) as build:
                masks = list(run_mask(image_set, config).values())
            self.assertEqual(build.call_count, 1)
            for mask in masks:
                np.testing.assert_array_equal(mask, masks[0])
                self.assertTrue(mask[self.BLUE[1], self.BLUE[0]])
                self.assertTrue(mask[self.RED[1], self.RED[0]])
                self.assertFalse(mask[self.SIZE // 2, self.SIZE // 2])
            bands = [s["band"] for s in image_set._galaxy_mask_cache[GALAXY]["stars"]]
            self.assertIn(bands[0], {"GALEX/NUV", "7DT/m500"})
            self.assertEqual(bands[1], "SPHEREx/D2")

    def test_masking_again_rebuilds_the_mask(self):
        image_set = make_image_set(self.images, self.header, self.errors)
        run_mask(image_set, self.config)
        first = image_set._galaxy_mask_cache[GALAXY]
        run_mask(image_set, self.config)
        self.assertIsNot(image_set._galaxy_mask_cache[GALAXY], first)

    def test_manual_mask_is_included(self):
        ra, dec = WCS(self.header).all_pix2world(50, 90, 0)
        manual = pd.DataFrame({"_RAJ2000": [float(ra)], "_DEJ2000": [float(dec)],
                               "radius": [3 * PIXEL_SCALE], "matched_galaxy": [GALAXY]})
        masks = list(run_mask(
            make_image_set(self.images, self.header, self.errors), self.config, manual
        ).values())
        for mask in masks:
            self.assertTrue(mask[90, 50])
            np.testing.assert_array_equal(mask, masks[0])

    def test_bands_without_common_grid_are_masked_one_by_one(self):
        shifted = {key: self.header for key in self.images}
        shifted["SPHEREx", "D2"] = make_header(self.SIZE, crpix=(self.SIZE + 1) / 2 + 1.0)
        image_set = make_image_set(self.images, shifted, self.errors)
        masks = run_mask(image_set, self.config)
        self.assertIsNone(image_set._galaxy_mask_cache[GALAXY]["mask"])
        self.assertTrue(masks["GALEX", "NUV"][self.BLUE[1], self.BLUE[0]])
        self.assertFalse(masks["GALEX", "NUV"][self.RED[1], self.RED[0]])
        self.assertFalse(masks["SPHEREx", "D2"][self.BLUE[1], self.BLUE[0]])

    def test_maximum_wavelength_limits_the_deciding_bands(self):
        config = StarMaskConfig(**{**self.config.to_dict(), "segmentation_mask": False,
                                   "mask_max_wavelength_angstrom": 10000.0})
        image_set = make_image_set(self.images, self.header, self.errors)
        wavelengths = {"NUV": 2300.0, "m500": 5000.0, "D2": 14000.0}
        image_set.filter_inst = SimpleNamespace(get_filter=lambda name, facility: SimpleNamespace(
            pivot_wavelength=wavelengths[name]
        ))
        mask = run_mask(image_set, config)["SPHEREx", "D2"]
        self.assertTrue(mask[self.BLUE[1], self.BLUE[0]])
        self.assertFalse(mask[self.RED[1], self.RED[0]])

    def test_many_bands_are_coadded(self):
        rng = np.random.default_rng(8)
        shape = (61, 61)
        header = make_header(61)
        star = moffat(shape, 15, 15, self.FWHM, 1.0)
        # Zero points differ between the bands; the star has S/N 2 in each of them.
        gains = {("7DT", f"m{400 + 25 * index}"): 1.0 + 0.2 * index for index in range(20)}
        images = {key: gain * (2.0 * star + rng.normal(0, 1, shape)) for key, gain in gains.items()}
        image_set = make_image_set(images, header, gains)
        config = Masking._gaia_config(StarMaskConfig())
        bands = [(observatory, band) for observatory, band in images]
        groups = Masking.representative_bands(
            image_set, GALAXY, bands, config, np.zeros(shape, dtype=bool)
        )
        self.assertEqual([item["label"] for item in groups],
                         ["7DT/m400-m550", "7DT/m575-m725", "7DT/m750-m875"])
        for item in groups:
            self.assertLess(abs(item["rms"] / np.median(item["sigma"]) - 1), 0.1)
            self.assertGreater(item["flux"][15, 15] / item["sigma"][15, 15], 3.0)


class NucleusAndCacheTests(QuietTestCase):
    SIZE, FWHM = 101, 2.5
    KEY = ("7DT", "m650")

    def run_star(self, overrides, offset=(0, 0), per_band=False, **settings):
        header = make_header(self.SIZE)
        center = self.SIZE // 2
        x, y = center + offset[0], center + offset[1]
        image = disk(self.SIZE, peak=30.0, scale_length=8.0) + moffat(
            (self.SIZE, self.SIZE), x, y, self.FWHM, 300.0
        )
        image_set = make_image_set({self.KEY: image}, header, {self.KEY: 0.3})
        config = StarMaskConfig(
            query=False, catalog=star_rows(header, [(x, y, overrides)]), segmentation_mask=False,
            fallback_fwhm_arcsec=self.FWHM * PIXEL_SCALE, band_consistent=not per_band, **settings,
        )
        with mock.patch("Spec7DT.manipulation.mask.emit_alert") as alert:
            mask = run_mask(image_set, config)[self.KEY]
        nucleus = [c.args[0] for c in alert.call_args_list if "nucleus" in c.args[0]]
        return bool(mask[y, x]), nucleus

    def test_nucleus_is_protected(self):
        weak = {"Plx": 0.4, "e_Plx": 0.1, "PM": 0.3, "e_PM": 0.1}
        bright = {"Plx": np.nan, "e_Plx": np.nan, "PM": np.nan, "e_PM": np.nan, "Gmag": 12.0}
        for per_band in (False, True):
            for overrides, offset, settings, masked, alerts in (
                (weak, (1, 1), {}, False, 1),                         # 4 sigma
                (weak, (12, 0), {}, True, 0),                         # not on the nucleus
                (weak, (1, 1), {"nucleus_protection_fwhm": 0.0}, True, 0),
                ({}, (1, 1), {}, True, 1),                            # a clear star
                ({"RUWE": 1.5}, (1, 1), {}, True, 1),
                ({"RUWE": 3.0}, (1, 1), {}, False, 1),
                (bright, (1, 1), {}, False, 1),
            ):
                with self.subTest(overrides=overrides, offset=offset, per_band=per_band):
                    result, messages = self.run_star(
                        overrides, offset, per_band=per_band, **settings
                    )
                    self.assertEqual((result, len(messages)), (masked, alerts), messages)
                    if alerts:
                        self.assertIn("is not masked" if not masked else "confirmed star",
                                      messages[0])

    def test_new_settings_start_a_new_mask(self):
        header = make_header(self.SIZE)
        image = disk(self.SIZE, peak=30.0, scale_length=8.0) + moffat(
            (self.SIZE, self.SIZE), 20, 75, self.FWHM, 300.0
        )
        other = ("GALEX", "NUV")
        image_set = make_image_set({self.KEY: image, other: image}, header,
                                   {self.KEY: 0.3, other: 0.3})
        base = dict(query=False, segmentation_mask=False, fallback_fwhm_arcsec=15.0)
        stars = star_rows(header, [(20, 75, {})])

        def unified(key, config):
            return Masking.unified_mask_for_band(
                image_set, GALAXY, *key, Masking._gaia_config(config), 15.0,
                metadata_resolver=resolver(),
            )

        first = unified(self.KEY, StarMaskConfig(catalog=stars, **base))
        self.assertTrue(first["mask"][75, 20])
        self.assertIs(unified(other, StarMaskConfig(catalog=stars.copy(), **base)), first)
        # The same bands with other settings: not the stored mask.
        first["applied"].clear()
        second = unified(self.KEY, StarMaskConfig(catalog=stars, gmag_max=14.0, **base))
        self.assertIsNot(second, first)
        self.assertFalse(second["mask"].any())
        second["applied"].clear()
        third = unified(self.KEY, StarMaskConfig(catalog=stars.assign(Gmag=13.0), gmag_max=14.0,
                                                 **base))
        self.assertTrue(third["mask"][75, 20])

    def test_galaxy_position_selects_the_galaxy(self):
        """A larger source elsewhere is not taken for the galaxy."""
        header = make_header(self.SIZE)
        rng = np.random.default_rng(6)
        yy, xx = np.indices((self.SIZE, self.SIZE))
        image = rng.normal(0, 0.1, xx.shape) + 20.0 * np.exp(-np.hypot(xx - 50, yy - 50) / 3)
        image[8:36, 8:36] += 15.0                      # larger than the galaxy
        config = Masking._gaia_config({
            "query": False, "catalog": star_rows(header, [(70, 70, {})]),
            "segmentation_threshold_sigma": 1.0,
        })
        calls = []
        original = Masking.galaxy_disk_geometry

        def spy(*args, position=None):
            calls.append((position, original(*args, position=position)))
            return calls[-1][1]

        with mock.patch.object(Masking, "galaxy_disk_geometry", spy):
            Masking.make_mask(Masking, image, header, GALAXY, self.FWHM, None, gaia_mask=config,
                              metadata_resolver=resolver())
        self.assertEqual(len(calls), 2)                # segmentation and Gaia stars
        for position, geometry in calls:
            np.testing.assert_allclose(position, (50, 50), atol=1e-6)
            self.assertLess(math.hypot(geometry["x0"] - 50, geometry["y0"] - 50), 1.0)


class SegmentationTests(QuietTestCase):
    """A 6-pixel source (PSF FWHM 1.5 px) beside a disk galaxy."""

    SIZE, FWHM = 81, 1.5
    SOURCE = (slice(12, 14), slice(60, 63))

    def setUp(self):
        super().setUp()
        self.header = make_header(self.SIZE)
        self.image = disk(self.SIZE, peak=40.0, scale_length=5.0) + np.random.default_rng(
            2).normal(0, 0.2, (self.SIZE, self.SIZE))
        self.image[self.SOURCE] += 40.0

    def test_auto_npixels(self):
        config = {"segmentation_npixels": "auto"}
        self.assertEqual(Masking.segmentation_npixels(config, 1.5), 4)
        self.assertEqual(Masking.segmentation_npixels(config, 6.0), 28)
        self.assertEqual(
            Masking.segmentation_npixels({**config, "segmentation_npixels_psf_scale": 2.0}, 6.0), 57
        )
        self.assertEqual(Masking.segmentation_npixels({}, 6.0), 30)

    def test_compact_source_is_found(self):
        def segmentation(config):
            return np.asarray(Masking.py2dmask(
                Masking, self.image, self.header, GALAXY, self.FWHM, mask_config=config,
                metadata_resolver=resolver(),
            )[0], dtype=bool)

        self.assertFalse(segmentation(Masking._gaia_config(True)).any())
        mask = segmentation(Masking._gaia_config(StarMaskConfig()))
        self.assertTrue(mask[self.SOURCE].all())
        self.assertFalse(mask[self.SIZE // 2, self.SIZE // 2])
        self.assertFalse(segmentation(StarMaskConfig(segmentation_mask=False)).any())

    def test_margin_widens_the_circle(self):
        labels = np.zeros((41, 41), dtype=int)
        labels[20, 20] = 1
        plain = Masking.circular_segmentation_mask(labels, 3.0)
        wide = Masking.circular_segmentation_mask(labels, 3.0, margin_fwhm=1.0)
        self.assertEqual(int(plain[20].sum()), 5)
        self.assertEqual(int(wide[20].sum()), 11)

    def test_unified_mask_finds_the_source_and_keeps_the_galaxy(self):
        keys = {("7DT", "m650"): 0.2, ("SPHEREx", "D2"): 0.2}
        image_set = make_image_set({key: self.image for key in keys}, self.header, keys)
        # A star-forming knot of the galaxy must not be masked either.
        with mock.patch.object(Masking, "load_gaia_catalog", return_value=None):
            masks = run_mask(image_set, StarMaskConfig(
                query=False, fallback_fwhm_arcsec=self.FWHM * PIXEL_SCALE
            ))
        for mask in masks.values():
            self.assertTrue(mask[self.SOURCE].all())
            yy, xx = np.indices(mask.shape)
            center = (self.SIZE - 1) / 2
            self.assertFalse(mask[np.hypot(xx - center, yy - center) < 12].any())

    def test_outer_spiral_arm_connected_at_two_sigma_is_protected_from_segmentation(self):
        shape = (self.SIZE, self.SIZE)
        rng = np.random.default_rng(19)
        yy, xx = np.indices(shape)
        center = (self.SIZE - 1) / 2
        # Compact bright bulge + faint 3-sigma bridge to an outer 25-sigma HII complex.
        galaxy = 80.0 * np.exp(-np.hypot(xx - center, yy - center) / 3.0)
        bridge = (np.abs(xx - center) <= 2) & (yy >= center) & (yy <= center + 26)
        galaxy[bridge] = np.maximum(galaxy[bridge], 0.8)
        galaxy += moffat(shape, center, center + 26, self.FWHM, 8.0)
        # Detached background source far from the 2-sigma galaxy bridge.
        image = galaxy + rng.normal(0, 0.2, shape)
        image[10:12, 10:13] += 20.0
        keys = {("7DT", "m650"): 0.2}
        image_set = make_image_set({key: image for key in keys}, self.header, keys)
        with mock.patch.object(Masking, "load_gaia_catalog", return_value=None):
            mask = run_mask(image_set, StarMaskConfig(
                query=False, fallback_fwhm_arcsec=self.FWHM * PIXEL_SCALE
            ))["7DT", "m650"]
        self.assertFalse(mask[int(center + 26), int(center)])
        self.assertTrue(mask[10:12, 10:13].all())


class RealGalaxyRegressionTests(QuietTestCase):
    """Regressions uncovered on extended spiral galaxies (NGC3627, NGC0628) in 0.19.2."""

    SIZE, FWHM, SIGMA = 121, 2.75, 0.5

    def test_close_binary_pair_on_disk_does_not_blow_up(self):
        header = make_header(self.SIZE)
        image = (
            disk(self.SIZE, peak=250.0, scale_length=18.0)
            + moffat((self.SIZE, self.SIZE), 72.0, 62.0, self.FWHM, 120.0)
            + moffat((self.SIZE, self.SIZE), 72.6, 62.2, self.FWHM, 40.0)
            + np.random.default_rng(21).normal(0, self.SIGMA, (self.SIZE, self.SIZE))
        )
        key = ("7DT", "m650")
        image_set = make_image_set({key: image}, header, {key: self.SIGMA})
        catalog = star_rows(header, [(72.0, 62.0, {}), (72.6, 62.2, {})])
        config = StarMaskConfig(
            query=False, catalog=catalog, segmentation_mask=False,
            fallback_fwhm_arcsec=self.FWHM * PIXEL_SCALE,
        )
        run_mask(image_set, config)
        stars = image_set._galaxy_mask_cache[GALAXY]["stars"]
        self.assertEqual(len(stars), 2)
        for star in stars:
            self.assertGreater(star["radius"], 0.0)
            self.assertLess(star["radius"], 7.0)

    def test_distant_off_image_star_ignores_border_feature(self):
        rng = np.random.default_rng(23)
        image = rng.normal(0, self.SIGMA, (81, 81))
        # Unrelated positive source near the left edge, 15 px from an invisible off-image star.
        image += moffat((81, 81), 2.0, 40.0, self.FWHM, 12.0)
        config = Masking._gaia_config(StarMaskConfig())
        record = Masking._band_record(
            "7DT/m650", image, np.full(image.shape, self.SIGMA), config, None,
            psf_fwhm=self.FWHM,
        )
        radius, _ = Masking.contamination_radius(
            [record], -15.0, 40.0, np.empty((0, 2)), self.FWHM, 19.5,
            Masking.moffat_profile(self.FWHM), config,
        )
        self.assertEqual(radius, 0.0)

    def test_one_sided_galaxy_arm_does_not_inflate_bright_star_halo(self):
        rng = np.random.default_rng(29)
        shape = (101, 101)
        yy, xx = np.indices(shape)
        # Bright star at (50, 50) next to an extended bright galaxy disk occupying x < 42.
        star_img = moffat(shape, 50.0, 50.0, self.FWHM, 4000.0)
        galaxy_arm = 150.0 * np.exp(-np.hypot(np.maximum(44.0 - xx, 0.0), (yy - 50.0) * 0.5) / 14.0)
        galaxy_arm = np.where(xx < 47, galaxy_arm, 0.0)
        config = Masking._gaia_config(StarMaskConfig())
        rec_iso = Masking._band_record(
            "7DT/m650", star_img + rng.normal(0, self.SIGMA, shape),
            np.full(shape, self.SIGMA), config, None, psf_fwhm=self.FWHM,
        )
        rec_arm = Masking._band_record(
            "7DT/m650", star_img + galaxy_arm + rng.normal(0, self.SIGMA, shape),
            np.full(shape, self.SIGMA), config, None, psf_fwhm=self.FWHM,
        )
        r_iso, _ = Masking.contamination_radius(
            [rec_iso], 50.0, 50.0, np.empty((0, 2)), self.FWHM, 19.5,
            Masking.moffat_profile(self.FWHM), config,
        )
        r_arm, _ = Masking.contamination_radius(
            [rec_arm], 50.0, 50.0, np.empty((0, 2)), self.FWHM, 19.5,
            Masking.moffat_profile(self.FWHM), config,
        )
        self.assertLess(abs(r_arm - r_iso), 2.0)
        self.assertLess(r_arm, 12.0)

    def test_correlated_coadd_noise_calibrates_sigma(self):
        rng = np.random.default_rng(31)
        shape = (81, 81)
        header = make_header(81)
        shared_sky = rng.normal(0, 2.0, shape)
        keys = [("7DT", f"m{400 + 25 * i}") for i in range(12)]
        images = {key: shared_sky + rng.normal(0, 0.3, shape) for key in keys}
        errors = {key: 1.0 for key in keys}
        image_set = make_image_set(images, header, errors)
        config = Masking._gaia_config(StarMaskConfig())
        groups = Masking.representative_bands(
            image_set, GALAXY, keys, config, np.zeros(shape, dtype=bool), psf_fwhm=self.FWHM
        )
        for group in groups:
            # Without calibration 6 correlated bands would report sigma ~ 1/sqrt(6) = 0.41
            # while actual sky noise is ~2.0.
            self.assertGreater(float(np.nanmedian(group["sigma"])), 1.6)

    def test_calibrated_faint_red_star_on_uv_hii_knot_is_not_masked(self):
        shape = (81, 81)
        rng = np.random.default_rng(37)
        hdr_fuv = make_header(81)
        hdr_fuv["BUNIT"] = "mJy"
        hdr_opt = make_header(81)
        hdr_opt["BUNIT"] = "mJy"
        # Galaxy disk + compact HII knot (bright in FUV and optical) under a projected
        # G = 20.1, BP-RP = 1.8 Milky Way M-dwarf whose true flux is <0.5% of the knot.
        gal_opt = disk(81, peak=1.5, scale_length=14.0) + moffat(shape, 46.0, 40.0, self.FWHM, 0.30)
        gal_fuv = disk(81, peak=0.04, scale_length=14.0) + moffat(shape, 46.0, 40.0, self.FWHM, 0.025)
        images = {
            ("GALEX", "FUV"): gal_fuv + rng.normal(0, 0.0005, shape),
            ("7DT", "m650"): gal_opt + rng.normal(0, 0.003, shape),
        }
        headers = {("GALEX", "FUV"): hdr_fuv, ("7DT", "m650"): hdr_opt}
        errors = {("GALEX", "FUV"): 0.0005, ("7DT", "m650"): 0.003}
        image_set = make_image_set(images, headers, errors)
        wavelengths = {"FUV": 1535.08, "m650": 6500.0}
        image_set.filter_inst = SimpleNamespace(
            get_filter=lambda name, facility: SimpleNamespace(pivot_wavelength=wavelengths[name])
        )
        catalog = star_rows(hdr_opt, [(46.0, 40.0, {"Gmag": 20.1, "bp_rp": 1.8})])
        config = StarMaskConfig(
            query=False, catalog=catalog, segmentation_mask=False,
            fallback_fwhm_arcsec=self.FWHM * PIXEL_SCALE,
        )
        masks = run_mask(image_set, config)
        self.assertEqual(image_set._galaxy_mask_cache[GALAXY]["stars"][0]["radius"], 0.0)
        for mask in masks.values():
            self.assertFalse(mask.any())


if __name__ == "__main__":
    unittest.main()
