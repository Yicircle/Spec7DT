"""Voronoi binning with correlated noise: variances, topology and the whole pipeline."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage, signal

from Spec7DT import VoronoiBinConfig as ExportedConfig
from Spec7DT.core import CatalogFrame
from Spec7DT.division import (
    BINMAP_EXTNAME_SUFFIX,
    VORBIN_EXTNAME_SUFFIX,
    CutRegion,
    VoronoiBinConfig,
    VoronoiBinning,
    read_catalog_voronoi,
)
from Spec7DT.division.voronoi import (
    _BinAccumulator,
    _Channel,
    correlated_bin_variances,
    merge_faint_bins,
    reassign_stranded,
    strand_fragments,
    unit_sigma_map,
)
from Spec7DT.manipulation.mask import StarMaskConfig
from Spec7DT.noise.correlation import NoiseCorrelation, region_variance
from Spec7DT.plot.plot import DrawGalaxy
from Spec7DT.psf.models import ImageProductMetadata
from Spec7DT.reduction import sky_region
from Spec7DT.reduction.background import residualBackgroundSubtraction
from Spec7DT.sed_drill import SedDrillSession
from Spec7DT.utils.effective_wavelength import (
    FLAG_WEIGHTED,
    PROVENANCE_KEY,
    catalogue_maps,
    voronoi_bin_maps,
)
from Spec7DT.utils.file_generator import (
    ERROR_MODEL_KEY,
    ErrorModelMetadata,
    add_total_flux_rows,
    concat_catalogs,
    error_components,
    inputGenerator,
    read_catalog_error_model,
)
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils.metadata import GalaxyMetadataConfig, GalaxyMetadataResolver
from Spec7DT.utils.pipeline import execute_pipeline
from Spec7DT.utils.unit import INVALID_ERROR_FILL

GALAXY = "G1"
PIXEL_SCALE = 6.15
M650, NUV, D2 = ("7DT", "m650"), ("GALEX", "NUV"), ("SPHEREx", "D2_1500")
BANDS = (M650, NUV, D2)
OFFLINE = {"use_remote": False, "cache": False, "warn": False}


def make_header(shape, **cards):
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"], header["NAXIS2"] = shape[1], shape[0]
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = 150.0, 2.0
    header["CRPIX1"], header["CRPIX2"] = (shape[1] + 1) / 2, (shape[0] + 1) / 2
    header["CD1_1"], header["CD2_2"] = -PIXEL_SCALE / 3600, PIXEL_SCALE / 3600
    header["CD1_2"] = header["CD2_1"] = 0.0
    header["CUNIT1"] = header["CUNIT2"] = "deg"
    header["BUNIT"] = "mJy"
    for key, value in cards.items():
        header[key] = value
    return header


def smoothing_kernel(widths=(1.3, 0.8), angle=0.6, half=2):
    """5 x 5 kernel; noise smoothed with it has an anisotropic 9 x 9 correlation."""
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    kernel = np.exp(-0.5 * ((u / widths[0]) ** 2 + (v / widths[1]) ** 2))
    return kernel / np.sqrt(np.sum(kernel ** 2))


def correlation_of(kernel):
    return NoiseCorrelation.from_map(signal.correlate2d(kernel, kernel), "test")


KERNEL = smoothing_kernel()
RHO = correlation_of(KERNEL)


def brute_variance(sigma, member, rho):
    """sum_{p,q} s_p s_q rho(p - q), pair by pair."""
    half = rho.shape[0] // 2
    pixels = np.argwhere(member)
    s = sigma[member]
    lag = pixels[:, None, :] - pixels[None, :, :]
    near = np.all(np.abs(lag) <= half, axis=-1)
    values = np.zeros(near.shape)
    values[near] = rho[lag[near][:, 0] + half, lag[near][:, 1] + half]
    return float(s @ values @ s)


def radius_map(shape, center=None):
    y, x = np.indices(shape)
    cy, cx = ((shape[0] - 1) / 2, (shape[1] - 1) / 2) if center is None else center
    return np.hypot(y - cy, x - cx)


def disk(shape, peak, scale_length):
    return peak * np.exp(-radius_map(shape) / scale_length)


def make_image_set(images, errors, header=None, rhos=None):
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set.filter_inst = SimpleNamespace(get_filter=mock.Mock(side_effect=KeyError))
    for key, image in images.items():
        image_set.add_array(
            image.astype(np.float32), (header or make_header(image.shape)).copy(),
            galaxy_name=GALAXY, observatory=key[0], band=key[1],
            error=errors[key].astype(np.float32), ensure_filter=False,
        )
        rho = (rhos or {}).get(key)
        if rho is not None:
            image_set.set_noise_correlation(GALAXY, *key, rho)
    return image_set


def quiet(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(*args, **kwargs)
    return result, [str(item.message) for item in caught]


def bin_set(image_set, **config):
    quiet(VoronoiBinning.bin_image_set, image_set, VoronoiBinConfig(**config))
    return image_set.get_voronoi_binning(GALAXY)


def components(bin_map, bin_id, connectivity=4):
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    return ndimage.label(bin_map == bin_id, structure=structure)[1]


class ConfigTests(unittest.TestCase):
    def test_reference_and_combine(self):
        self.assertIs(ExportedConfig, VoronoiBinConfig)
        default = VoronoiBinConfig()
        self.assertEqual((default.reference, default.combine), ("white", "ivar"))
        self.assertEqual(VoronoiBinConfig(reference="WHITE").reference, "white")
        single = VoronoiBinConfig(reference=["7DT", "m650"])
        self.assertEqual((single.reference, single.combine), ((M650,), "min"))
        double = VoronoiBinConfig(reference=[list(M650), NUV], combine="ivar")
        self.assertEqual((double.reference, double.combine), ((M650, NUV), "ivar"))
        self.assertEqual(double.reference_summary, "7DT/m650,GALEX/NUV")

    def test_invalid_settings(self):
        for settings in (
            {"target_snr": 0}, {"target_snr": np.nan}, {"reference": "m650"}, {"reference": []},
            {"reference": 5}, {"reference": [("7DT",)]}, {"reference": ("7DT", "")},
            {"combine": "max"}, {"combine": "min"}, {"connectivity": 6}, {"roundness_max": 0},
            {"max_cvt_iter": -1}, {"cvt_tol": 0}, {"min_valid_band_fraction": 0},
            {"min_valid_band_fraction": 1.5}, {"max_bin_pixels": 0}, {"min_pixel_snr": np.inf},
            {"min_bin_coverage": 0}, {"min_bin_coverage": 1.1}, {"target_snr": True},
            {"max_cvt_iter": True}, {"max_bin_pixels": np.True_}, {"min_pixel_snr": False},
            {"min_bin_coverage": True}, {"connectivity": True}, {"roundness_max": True},
        ):
            with self.subTest(settings), self.assertRaises((TypeError, ValueError)):
                VoronoiBinConfig(**settings)

    def test_package_lists_its_exports(self):
        import Spec7DT

        self.assertLessEqual(
            {"execute_pipeline", "ErrorModelConfig", "VoronoiBinConfig", "version"},
            set(dir(Spec7DT)),
        )

    def test_from_value(self):
        config = VoronoiBinConfig(target_snr=7, reference=[M650, NUV])
        self.assertIsNone(VoronoiBinConfig.from_value(None))
        self.assertIs(VoronoiBinConfig.from_value(config), config)
        # Checkpoints store the settings as JSON.
        stored = json.loads(json.dumps({"target_snr": 7, "reference": [M650, NUV]}))
        self.assertEqual(VoronoiBinConfig.from_value(stored), config)
        with self.assertRaises(TypeError):
            VoronoiBinConfig.from_value(3)
        with self.assertRaises(TypeError):
            VoronoiBinConfig.from_value({"snr": 3})

    def test_pipeline_arguments(self):
        for arguments, message in (
            ({"bin": VoronoiBinConfig(), "voronoi_config": {}}, "not both"),
            ({"bin": {"target_snr": 5}, "voronoi_config": VoronoiBinConfig()}, "not both"),
            ({"bin": 3, "voronoi_config": VoronoiBinConfig()}, "bin must be 1"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                execute_pipeline(mock.Mock(), "ppxf", processes={"bin": True}, **arguments)
        with self.assertRaisesRegex(ValueError, "voronoi_config"):
            execute_pipeline(resume_from="run", voronoi_config={"target_snr": 5})


class CorrelatedVarianceTests(unittest.TestCase):
    """Accretion, final bins and brute force give the same variance."""

    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.assertEqual(RHO.rho.shape, (9, 9))
        self.assertFalse(np.allclose(RHO.rho, RHO.rho.T))   # anisotropic

    def test_accretion_matches_brute_force(self):
        shape = (24, 26)
        channels = [
            _Channel(self.rng.normal(5, 1, shape), self.rng.uniform(0.5, 2.0, shape), rho)
            for rho in (RHO.rho, correlation_of(smoothing_kernel((0.7, 1.4), 0.2)).rho)
        ]
        accumulator = _BinAccumulator(channels)
        for start in ((0, 0), (12, 13), (23, 25)):      # the same arrays for every bin
            accumulator.reset()
            member = np.zeros(shape, dtype=bool)
            y, x = start
            for _ in range(40):
                if member.any():
                    around = ndimage.binary_dilation(member) & ~member
                    candidates = np.argwhere(around)
                    predicted = accumulator.snr_with(candidates[:, 0], candidates[:, 1])
                    pick = self.rng.integers(len(candidates))
                    y, x = candidates[pick]
                member[y, x] = True
                accumulator.add(y, x)
                if member.sum() > 1:
                    np.testing.assert_allclose(accumulator.snr(), predicted[pick], rtol=1e-12)
            for index, channel in enumerate(channels):
                expected = brute_variance(channel.sigma, member, channel.rho)
                np.testing.assert_allclose(accumulator.variance[index], expected, rtol=1e-12)
                np.testing.assert_allclose(
                    region_variance(channel.sigma, member, channel.rho), expected, rtol=1e-12
                )

    def test_rho_centre_other_than_one(self):
        shape = (8, 8)
        channel = _Channel(np.ones(shape), self.rng.uniform(0.5, 2, shape), 1.7 * RHO.rho)
        accumulator = _BinAccumulator([channel])
        accumulator.add(3, 3)
        predicted = accumulator.snr_with(np.array([3]), np.array([4]))
        accumulator.add(3, 4)
        np.testing.assert_allclose(accumulator.snr(), predicted[0], rtol=1e-12)

    def test_all_bins_at_once(self):
        shape = (30, 34)
        bin_map = self.rng.integers(0, 12, (5, 6)).repeat(6, 0).repeat(6, 1)[:30, :34] - 1
        sigmas = [self.rng.uniform(0.5, 2.0, shape) for _ in range(2)]
        sigmas[1][3:6, 4:9] = np.nan
        rhos = [RHO.rho, np.ones((1, 1))]
        variances = correlated_bin_variances(bin_map, 11, sigmas, rhos)
        for sigma, rho, row in zip(sigmas, rhos, variances):
            for bin_id, variance in enumerate(row):
                member = (bin_map == bin_id) & np.isfinite(sigma)
                expected = brute_variance(sigma, member, rho) if member.any() else 0.0
                np.testing.assert_allclose(variance, expected, rtol=1e-12)
        # An error that is the same over each bin gives the bin errors back.
        present = np.unique(bin_map[bin_map >= 0])
        errors = 1.0 + present
        sigma = unit_sigma_map(bin_map, shape, present, errors, RHO.rho)
        np.testing.assert_allclose(
            np.sqrt(correlated_bin_variances(bin_map, 11, [sigma], [RHO.rho])[0][present]),
            errors, rtol=1e-12,
        )

    def test_bin_errors_and_monte_carlo(self):
        shape = (40, 40)
        sigma = 1.0 + 0.5 * np.hypot(*np.indices(shape)) / 56
        signal_image = disk(shape, 12.0, 9.0)
        image_set = make_image_set({M650: signal_image}, {M650: sigma}, rhos={M650: RHO})
        result = bin_set(image_set, target_snr=12, reference=M650)
        bin_map = result.bin_map
        error = image_set.error[GALAXY]["7DT"]["m650"]
        self.assertEqual(error.shape, (1, result.n_bins))
        sigma32 = sigma.astype(np.float32).astype(float)
        exact = np.sqrt([
            brute_variance(sigma32, bin_map == bin_id, RHO.rho) for bin_id in range(result.n_bins)
        ])
        np.testing.assert_allclose(error[0], exact, rtol=1e-7)
        np.testing.assert_allclose(
            correlated_bin_variances(bin_map, result.n_bins, [sigma32], [RHO.rho])[0], exact ** 2,
            rtol=1e-12,
        )
        flux = ndimage.sum_labels(signal_image.astype(np.float32), bin_map, range(result.n_bins))
        np.testing.assert_allclose(image_set.data[GALAXY]["7DT"]["m650"][0], flux, rtol=1e-5)

        draws = 3000
        labels = bin_map.ravel()
        sums = np.empty((draws, result.n_bins))
        for index in range(draws):
            white = self.rng.normal(size=(shape[0] + 4, shape[1] + 4))
            noise = sigma * signal.fftconvolve(white, KERNEL, mode="valid")
            sums[index] = np.bincount(labels, noise.ravel(), minlength=result.n_bins)
        scatter = sums.std(axis=0)
        # Each sample deviation is good to 1 / sqrt(2 N); allow 5 sigma.
        np.testing.assert_allclose(scatter, exact, rtol=5 / np.sqrt(2 * draws))
        large = result.n_pixels >= 9
        self.assertGreater(np.count_nonzero(large), 5)
        white_error = np.sqrt(ndimage.sum_labels(sigma ** 2, bin_map, range(result.n_bins)))
        self.assertTrue(np.all(white_error[large] < 0.75 * scatter[large]))


class ReferenceTests(unittest.TestCase):
    shape = (48, 48)

    def image_set(self):
        rng = np.random.default_rng(8)
        errors = {key: rng.uniform(0.9, 1.1, self.shape) for key in BANDS}
        images = {
            M650: disk(self.shape, 60, 7), NUV: disk(self.shape, 25, 10), D2: disk(self.shape, 30, 8)
        }
        white = NoiseCorrelation.white()
        return make_image_set(images, errors, rhos={M650: RHO, NUV: white, D2: RHO})

    def snr(self, image_set, key):
        return (
            image_set.data[GALAXY][key[0]][key[1]] / image_set.error[GALAXY][key[0]][key[1]]
        )[0]

    def test_single_band(self):
        image_set = self.image_set()
        result = bin_set(image_set, target_snr=20, reference=M650)
        np.testing.assert_allclose(self.snr(image_set, M650), result.ref_snr, rtol=1e-5)
        self.assertEqual((result.reference_summary, result.combine), ("7DT/m650", "min"))
        multiple = result.n_pixels > 1
        self.assertGreater(np.count_nonzero(multiple), 10)
        self.assertGreaterEqual(result.ref_snr[multiple].min(), 0.8 * 20)
        self.assertLess(np.median(result.ref_snr[multiple]), 1.2 * 20)

    def interior(self, result):
        """Bins of several pixels that do not touch the image edge."""
        edge = np.ones(self.shape, dtype=bool)
        edge[1:-1, 1:-1] = False
        return (result.n_pixels > 1) & ~np.isin(np.arange(result.n_bins), result.bin_map[edge])

    def test_minimum_of_two_bands(self):
        for relax in (False, True):
            with self.subTest(cvt=relax):
                image_set = self.image_set()
                result = bin_set(image_set, target_snr=20, reference=[M650, NUV], cvt=relax)
                snr = np.array([self.snr(image_set, key) for key in (M650, NUV)])
                np.testing.assert_allclose(snr.min(axis=0), result.ref_snr, rtol=1e-5)
                interior = self.interior(result)
                self.assertGreater(np.count_nonzero(interior), 50)
                self.assertGreaterEqual(snr.min() / 20, 0.8)

    def test_white_reference(self):
        image_set = self.image_set()
        bands = {key: image_set.data[GALAXY][key[0]][key[1]].astype(float) for key in BANDS}
        errors = {key: image_set.error[GALAXY][key[0]][key[1]].astype(float) for key in BANDS}
        result = bin_set(image_set, target_snr=30)
        weight = {key: errors[key] ** -2 for key in BANDS}
        total = sum(weight.values())
        flux = sum(weight[key] * bands[key] for key in BANDS) / total
        # Each band adds its own correlated noise: exact, not with an average rho.
        rhos = {M650: RHO.rho, NUV: np.ones((1, 1)), D2: RHO.rho}
        for bin_id in range(0, result.n_bins, 7):
            member = result.bin_map == bin_id
            variance = sum(
                brute_variance(weight[key] * errors[key] / total, member, rhos[key])
                for key in BANDS
            )
            np.testing.assert_allclose(
                result.ref_snr[bin_id], flux[member].sum() / np.sqrt(variance), rtol=1e-6
            )
        self.assertEqual(result.combine, "ivar")
        explicit = bin_set(self.image_set(), target_snr=30, reference=list(BANDS), combine="ivar")
        np.testing.assert_array_equal(explicit.bin_map, result.bin_map)

    def test_varying_band_shares(self):
        """ref_snr is exact when the noisier band changes across the image."""
        image_set = self.image_set()
        ramp = np.linspace(0.3, 3.0, self.shape[1]) * np.ones(self.shape)
        errors = {M650: ramp.astype(np.float32), NUV: ramp[:, ::-1].astype(np.float32)}
        images = {key: disk(self.shape, 40, 9).astype(np.float32) for key in errors}
        image_set = make_image_set(images, errors, rhos={M650: RHO, NUV: NoiseCorrelation.white()})
        result = bin_set(image_set, target_snr=30)
        weight = {key: errors[key].astype(float) ** -2 for key in errors}
        total = sum(weight.values())
        for bin_id in np.argsort(result.n_pixels)[-5:]:
            member = result.bin_map == bin_id
            variance = brute_variance(np.sqrt(weight[M650]) / total, member, RHO.rho) + np.sum(
                weight[NUV][member] / total[member] ** 2
            )
            np.testing.assert_allclose(
                result.ref_snr[bin_id], images[M650][member].sum() / np.sqrt(variance), rtol=1e-6
            )

    def test_reference_errors_include_err_chi(self):
        plain = bin_set(self.image_set(), target_snr=20, reference=M650)
        for settings in ({"reference": M650}, {"reference": [M650, D2], "combine": "ivar"}):
            image_set = self.image_set()
            image_set.header[GALAXY]["7DT"]["m650"]["ERRCHIF"] = 1.5
            image_set.header[GALAXY]["SPHEREx"]["D2_1500"]["ERRCHIF"] = 1.5
            result = bin_set(image_set, target_snr=20, **settings)
            if len(settings) == 1:
                self.assertLess(result.n_bins, plain.n_bins)
                np.testing.assert_allclose(
                    self.snr(image_set, M650) / 1.5, result.ref_snr, rtol=1e-5
                )
                continue
            scaled = self.image_set()
            for key in (M650, D2):
                scaled.error[GALAXY][key[0]][key[1]] *= 1.5
            same = bin_set(scaled, target_snr=20, **settings)
            np.testing.assert_array_equal(result.bin_map, same.bin_map)
            np.testing.assert_allclose(result.ref_snr, same.ref_snr, rtol=1e-5)

    def test_grid_and_unit_checks(self):
        shifted = self.image_set()
        shifted.header[GALAXY]["GALEX"]["NUV"]["CRPIX1"] += 0.5
        with self.assertRaisesRegex(ValueError, "GALEX/NUV.*WCS differs"):
            bin_set(shifted, target_snr=20)
        none = self.image_set()
        for card in ("CTYPE1", "CTYPE2"):
            del none.header[GALAXY]["GALEX"]["NUV"][card]
        with self.assertRaisesRegex(ValueError, "GALEX/NUV.*celestial WCS"):
            bin_set(none, target_snr=20)
        units = self.image_set()
        units.header[GALAXY]["GALEX"]["NUV"]["BUNIT"] = "count/s"
        with self.assertRaisesRegex(ValueError, "different flux units.*count/s"):
            bin_set(units, target_snr=20)
        # One reference band, or the minimum of several, needs no common unit.
        self.assertGreater(bin_set(units, target_snr=20, reference=[M650, NUV]).n_bins, 1)

    def test_dominant_white_band(self):
        def messages(noisy):
            keys = [("7DT", f"m{400 + 50 * index}") for index in range(5)]
            errors = {key: np.full(self.shape, noisy) for key in keys}
            errors[keys[2]] = np.ones(self.shape)
            image_set = make_image_set(
                {key: disk(self.shape, 60, 7) for key in keys}, errors,
                rhos={key: NoiseCorrelation.white() for key in keys},
            )
            return quiet(
                VoronoiBinning.bin_image_set, image_set, VoronoiBinConfig(target_snr=20)
            )[1]

        self.assertTrue(any("7DT/m500 has 94 %" in text for text in messages(8.0)))
        self.assertFalse(any("of the weight" in text for text in messages(1.2)))

    def test_deterministic_order_and_geometry(self):
        result = bin_set(self.image_set(), target_snr=20, reference=M650)
        again = bin_set(self.image_set(), target_snr=20, reference=M650)
        np.testing.assert_array_equal(result.bin_map, again.bin_map)
        keys = list(zip(np.round(result.y_cen, 6), np.round(result.x_cen, 6)))
        self.assertEqual(keys, sorted(keys))
        np.testing.assert_allclose(result.area_arcsec2, result.n_pixels * PIXEL_SCALE ** 2, rtol=1e-6)
        x, y = WCS(make_header(self.shape)).all_world2pix(result.ra, result.dec, 0)
        np.testing.assert_allclose(x, result.x_cen, atol=1e-5)
        np.testing.assert_allclose(y, result.y_cen, atol=1e-5)

    def test_limits_and_errors(self):
        limited = bin_set(
            self.image_set(), target_snr=20, reference=M650, max_bin_pixels=12, cvt=False,
            min_pixel_snr=2.0,
        )
        snr = disk(self.shape, 60, 7) / self.image_set().error[GALAXY]["7DT"]["m650"]
        np.testing.assert_array_equal(limited.bin_map >= 0, snr >= 2.0)
        with self.assertRaisesRegex(ValueError, "not available.*Available: 7DT/m650"):
            bin_set(self.image_set(), reference=("7DT", "m999"))
        with self.assertRaisesRegex(ValueError, "No valid pixels remain"):
            bin_set(self.image_set(), min_pixel_snr=1e6)
        image_set = self.image_set()
        bin_set(image_set, target_snr=20)
        with self.assertRaisesRegex(ValueError, "already Voronoi binned"):
            bin_set(image_set, target_snr=20)

    def test_unreachable_target_gives_one_bin_per_area(self):
        image = np.full((20, 30), 0.1)
        error = np.ones(image.shape)
        error[:, 14] = 0.0
        image_set = make_image_set({M650: image}, {M650: error})
        _, messages = quiet(
            VoronoiBinning.bin_image_set, image_set,
            VoronoiBinConfig(target_snr=50, reference=M650),
        )
        result = image_set.get_voronoi_binning(GALAXY)
        self.assertEqual(result.n_bins, 2)
        self.assertTrue(any("no Voronoi bin reaches" in text for text in messages), messages)


class TopologyTests(unittest.TestCase):
    """Every bin is connected, also around star masks."""

    shape = (64, 64)

    def image_set(self):
        image = disk(self.shape, 80, 8) + np.random.default_rng(2).normal(0, 0.3, self.shape)
        error = np.ones(self.shape)
        circle = radius_map(self.shape, (30, 44)) < 5
        ring = np.abs(radius_map(self.shape, (42, 22)) - 6) < 1.5
        error[circle | ring] = INVALID_ERROR_FILL
        image[circle | ring] = 0.0
        outside = radius_map(self.shape) > 30
        image[outside], error[outside] = 0.0, 0.0
        self.valid = (error > 0) & (error < INVALID_ERROR_FILL)
        self.snr = np.where(self.valid, image / np.where(error > 0, error, 1), 0).astype(np.float32)
        return make_image_set({M650: image, NUV: image * 0.8}, {M650: error, NUV: error},
                              rhos={M650: RHO, NUV: RHO})

    def test_bins_are_connected_around_holes(self):
        for settings in (
            {"connectivity": 4}, {"connectivity": 8}, {"connectivity": 4, "cvt": False},
            {"connectivity": 4, "wvt": False},
        ):
            with self.subTest(settings):
                result = bin_set(self.image_set(), target_snr=15, reference=M650, **settings)
                np.testing.assert_array_equal(result.bin_map >= 0, self.valid)
                self.assertEqual(
                    sorted(np.unique(result.bin_map[self.valid])), list(range(result.n_bins))
                )
                for bin_id in range(result.n_bins):
                    self.assertEqual(
                        components(result.bin_map, bin_id, settings["connectivity"]), 1, bin_id
                    )
                # Pixels that reach the target alone as single bins.
                bright = self.valid & (self.snr >= 15)
                self.assertGreater(np.count_nonzero(bright), 50)
                np.testing.assert_array_equal(result.n_pixels[result.bin_map[bright]], 1)

    def test_bright_pixels_leave_a_single_faint_bin(self):
        image = np.full((16, 20), 1.0)
        error = np.where(np.arange(20) < 6, 0.02, 3.0) * np.ones(image.shape)
        image_set = make_image_set({M650: image}, {M650: error})
        result = bin_set(image_set, target_snr=5, reference=M650)
        self.assertEqual(result.n_bins, 16 * 6 + 1)
        np.testing.assert_array_equal(result.n_pixels[result.bin_map[:, :6]], 1)

    def test_fragments_and_islands(self):
        bin_map = np.array([
            [0, 0, 0, -1, 1, 1],
            [0, 0, 0, -1, 1, 1],
            [-1, -1, -1, -1, -1, -1],
            [1, 1, -1, -2, -1, 2],
        ], dtype=np.int32)
        strand_fragments(bin_map, np.ones(bin_map.shape), 4)
        np.testing.assert_array_equal(bin_map[3], [-2, -2, -1, -2, -1, 2])
        n_bins = reassign_stranded(bin_map, 3, 4)
        self.assertEqual(n_bins, 5)
        self.assertEqual(bin_map[3, 0], bin_map[3, 1])
        self.assertEqual({bin_map[3, 0], bin_map[3, 3]}, {3, 4})

    def test_locked_pixels_take_no_others(self):
        bin_map = np.array([[0, -2, 1, 1]], dtype=np.int32)
        self.assertEqual(reassign_stranded(bin_map, 2, 4, np.array([[1, 0, 0, 0]], bool)), 2)
        np.testing.assert_array_equal(bin_map, [[0, 1, 1, 1]])


    def test_faint_bins_are_merged(self):
        bin_map = np.array([[0, 0, 1, 1, 2, 2, 3]] * 2, dtype=np.int32)
        flux = np.array([[9, 9, 2, 2, 5, 5, 50]] * 2, dtype=float)
        channels = [_Channel(flux, np.ones(bin_map.shape), np.ones((1, 1)))]
        locked = np.zeros(bin_map.shape, dtype=bool)
        locked[:, 6] = True
        # S/N 18, 4, 10: bin 1 joins bin 2 (9.9) and not bin 0 (15.6), farther from 12.
        config = VoronoiBinConfig(target_snr=12, reference=M650)
        merged = bin_map.copy()
        self.assertEqual(merge_faint_bins(merged, 4, locked, channels, config), 3)
        np.testing.assert_array_equal(merged[0], [0, 0, 1, 1, 1, 1, 2])
        # A merger must raise the lower S/N, and keep the largest size.
        limited = VoronoiBinConfig(target_snr=12, reference=M650, max_bin_pixels=7)
        same = bin_map.copy()
        self.assertEqual(merge_faint_bins(same, 4, locked, channels, limited), 4)
        np.testing.assert_array_equal(same, bin_map)
        flux[:, 2:4] = -20.0
        worse = bin_map.copy()
        merge_faint_bins(worse, 4, locked, channels, config)
        self.assertEqual(worse[0, 6], worse.max())
        for bin_id in range(worse.max() + 1):
            self.assertEqual(components(worse, bin_id), 1)

    def test_signal_to_noise_floor_after_relaxation(self):
        """Two bands with different gradients: no bin ends below 0.8 of the target."""
        shape = (60, 60)
        for seed in range(3):
            rng = np.random.default_rng(seed)
            errors = {key: rng.uniform(0.9, 1.1, shape) for key in (M650, NUV)}
            images = {M650: disk(shape, 60, 7), NUV: disk(shape, 25, 10)}
            for key in images:
                white = rng.normal(size=(shape[0] + 4, shape[1] + 4))
                images[key] = images[key] + errors[key] * signal.fftconvolve(
                    white, KERNEL, mode="valid"
                )
            image_set = make_image_set(images, errors, rhos={M650: RHO, NUV: RHO})
            result = bin_set(image_set, target_snr=20, reference=[M650, NUV])
            self.assertGreaterEqual(result.ref_snr.min(), 0.8 * 20)

    def test_remaining_faint_bins_are_reported(self):
        image, error = np.full((20, 30), 3.0), np.ones((20, 30))
        error[:, 20:25] = 0.0                       # an area of its own, too faint
        image[:, 25:] = 0.05
        image_set = make_image_set({M650: image}, {M650: error})
        _, messages = quiet(
            VoronoiBinning.bin_image_set, image_set,
            VoronoiBinConfig(target_snr=12, reference=M650),
        )
        faint = np.count_nonzero(image_set.get_voronoi_binning(GALAXY).ref_snr < 0.8 * 12)
        self.assertEqual(faint, 1)
        self.assertTrue(any("1 of" in text and "stay below 0.8" in text for text in messages))


class BandValidityTests(unittest.TestCase):
    def image_set(self):
        shape = (30, 30)
        images = {key: disk(shape, 20, 6) for key in BANDS}
        errors = {key: np.ones(shape) for key in BANDS}
        errors[NUV][10:13, 20:23] = INVALID_ERROR_FILL
        images[NUV][10:13, 20:23] = 0.0
        return make_image_set(images, errors)

    def test_strict_and_partial_bins(self):
        image_set = self.image_set()
        result = bin_set(image_set, target_snr=15, reference=M650)
        hole = np.unique(result.bin_map[10:13, 20:23])
        error = image_set.error[GALAXY]["GALEX"]["NUV"][0]
        np.testing.assert_array_equal(np.flatnonzero(error >= INVALID_ERROR_FILL), hole)
        self.assertEqual(image_set.header[GALAXY]["GALEX"]["NUV"]["NBININV"], hole.size)
        self.assertEqual(image_set.header[GALAXY]["7DT"]["m650"]["NBININV"], 0)

    def test_partial_bins_are_scaled(self):
        """Uniform colours stay uniform; bins below the coverage limit are invalid."""
        shape = (30, 30)
        errors = {key: np.ones(shape) for key in (M650, NUV)}
        errors[NUV][10:13, 20:23] = INVALID_ERROR_FILL
        seen = set()
        for limit in (0.98, 0.5):
            images = {M650: np.full(shape, 2.0), NUV: np.full(shape, 1.0)}
            images[NUV][10:13, 20:23] = 0.0
            image_set = make_image_set(images, errors, rhos={key: RHO for key in images})
            result = bin_set(image_set, target_snr=6, reference=M650, strict_validity=False,
                             min_bin_coverage=limit)
            valid = errors[NUV] < INVALID_ERROR_FILL
            count = np.bincount(result.bin_map.ravel(), valid.ravel())
            coverage = count / result.n_pixels
            flux = image_set.data[GALAXY]["GALEX"]["NUV"][0]
            error = image_set.error[GALAXY]["GALEX"]["NUV"][0]
            np.testing.assert_array_equal(error >= INVALID_ERROR_FILL, coverage < limit)
            partial = (coverage < 1) & (coverage >= limit)
            seen.add((limit, bool(partial.any()), bool((coverage < limit).any())))
            good = coverage >= limit
            np.testing.assert_allclose(
                (flux / image_set.data[GALAXY]["7DT"]["m650"][0])[good], 0.5, rtol=1e-6
            )
            for bin_id in np.flatnonzero(partial):
                member = (result.bin_map == bin_id) & valid
                expected = brute_variance(np.ones(shape), member, RHO.rho) ** 0.5 / coverage[bin_id]
                np.testing.assert_allclose(error[bin_id], expected, rtol=1e-6)
            # The pixel errors used for the Total are scaled too.
            sigma = image_set.get_voronoi_pixel_error(GALAXY, *NUV)
            total = region_variance(
                np.where(good[result.bin_map], sigma, np.nan), None, RHO.rho, clip=False
            )
            np.testing.assert_allclose(
                image_set.header[GALAXY]["GALEX"]["NUV"]["VBTOTERR"], np.sqrt(total), rtol=1e-6
            )
        self.assertTrue(any(partial for _, partial, _ in seen))
        self.assertTrue(any(invalid for _, _, invalid in seen))

    def test_wavelengths_ignore_invalid_pixels(self):
        image_set = self.image_set()
        image_set.data[GALAXY]["GALEX"]["NUV"][10:13, 20:23] = 7.0     # flagged, not zero
        with mock.patch("Spec7DT.division.voronoi.voronoi_bin_wavelength_maps") as maps:
            bin_set(image_set, target_snr=15, reference=M650)
        flux = {call.args[3]: call.args[4] for call in maps.call_args_list}
        self.assertTrue(np.isnan(flux["NUV"][10:13, 20:23]).all())
        self.assertEqual(np.isnan(flux["NUV"]).sum(), 9)
        self.assertFalse(np.isnan(flux["m650"]).any())

    def test_invalid_bins_are_empty_in_drill_and_plot(self):
        image_set = self.image_set()
        result = bin_set(image_set, target_snr=15, reference=M650)
        hole = np.unique(result.bin_map[10:13, 20:23])
        # The bins next to the hole still have the light of their good pixels.
        self.assertTrue(np.any(image_set.data[GALAXY]["GALEX"]["NUV"][0][hole] > 0))
        session, _ = quiet(SedDrillSession.from_image_set, image_set, GALAXY)
        image, _ = DrawGalaxy._display_image(image_set, GALAXY, *NUV)
        expected = np.isin(result.bin_map, hole)
        np.testing.assert_array_equal(np.isnan(image), expected)
        for values in (session._images, session._errors):
            np.testing.assert_array_equal(np.isnan(values[NUV]), expected)
        for values in (session._bin_fluxes, session._bin_errors):
            np.testing.assert_array_equal(np.flatnonzero(np.isnan(values[NUV])), hole)

    def test_header_cards(self):
        image_set = self.image_set()
        image_set.header[GALAXY]["7DT"]["m650"]["NCORRF3"] = 1.5
        image_set.header[GALAXY]["7DT"]["m650"]["ZPUSED"] = 23.9
        _, messages = quiet(
            VoronoiBinning.bin_image_set, image_set, {"target_snr": 15, "reference": M650}
        )
        header = image_set.header[GALAXY]["7DT"]["m650"]
        n_bins = image_set.get_voronoi_binning(GALAXY).n_bins
        self.assertEqual(
            (header["BINMODE"], header["NBINS"], header["NAXIS1"], header["NAXIS2"]),
            ("VORONOI", n_bins, n_bins, 1),
        )
        self.assertNotIn("NCORRF3", header)
        self.assertNotIn("CRVAL1", header)
        self.assertEqual((header["ZPUSED"], header["BUNIT"]), (23.9, "mJy"))
        self.assertTrue(any("white noise is assumed" in text for text in messages), messages)


class CutoutTests(unittest.TestCase):
    def test_center_keeps_whole_pixels(self):
        image, error = np.ones((21, 21)), np.full((21, 21), 0.5)
        error[10, 3:7] = INVALID_ERROR_FILL
        size = (10.0, 10.0, 6.3, 4.1, 0.4)
        exact, exact_error = CutRegion.get_cutout_image(image, error, size, "ellipse")
        whole, whole_error = CutRegion.get_cutout_image(
            image, error, size, "ellipse", mask_method="center"
        )
        self.assertTrue(np.any((exact > 0) & (exact < 1)))
        self.assertEqual(set(np.unique(whole)), {0.0, 1.0})
        self.assertEqual(set(np.unique(whole_error)), {0.0, 0.5, INVALID_ERROR_FILL})
        # A partly covered invalid pixel must not get an error below the flag.
        touched = (exact > 0) & (error >= INVALID_ERROR_FILL)
        self.assertTrue(np.any(exact[touched] < 1))
        np.testing.assert_array_equal(exact_error[touched], INVALID_ERROR_FILL)


class SurfaceBrightnessTests(unittest.TestCase):
    """Uniform light is uniform again after binning, whatever the bin sizes."""

    def test_white_image_and_plots(self):
        shape = (24, 28)
        error = np.where(np.arange(28) < 8, 0.1, 1.5) * np.ones(shape)
        error[:2] = 0.0
        images = {M650: np.full(shape, 3.0), NUV: np.full(shape, 3.0)}
        image_set = make_image_set(images, {M650: error, NUV: 2 * error}, rhos={M650: RHO})
        result = bin_set(image_set, target_snr=15, reference=M650)
        self.assertEqual(result.n_pixels.min(), 1)
        self.assertGreater(result.n_pixels.max(), 10)
        image_set._set_last_catalog(CatalogFrame(
            data=pd.DataFrame({"id": [f"{GALAXY}_0"]}), catalog_type="ppxf",
            units={"flux": "mJy", "error": "mJy"},
        ))
        with tempfile.TemporaryDirectory() as folder:
            path = image_set.write_white_image(Path(folder) / "white.fits", galaxy=GALAXY)
            with fits.open(path) as hdul:
                inside = result.bin_map >= 0
                self.assertEqual(hdul[0].data.shape, shape)
                np.testing.assert_allclose(hdul[0].data[inside], 3.0, rtol=1e-5)
                self.assertTrue(np.all(np.isnan(hdul[0].data[~inside])))
                self.assertEqual(
                    (hdul[0].header["BINMODE"], hdul[0].header["NBINS"], hdul[0].header["BUNIT"]),
                    ("VORONOI", result.n_bins, "mJy"),
                )
                np.testing.assert_array_equal(hdul["NCONTRIB"].data, np.where(inside, 2, 0))
                per_pixel = [
                    result.paint_2d(image_set.error[GALAXY][o][b], per_pixel=True)
                    for o, b in (M650, NUV)
                ]
                expected = np.where(inside, sum(error ** -2.0 for error in per_pixel), 0.0)
                np.testing.assert_allclose(hdul["IVAR"].data, expected, rtol=1e-5)
                self.assertIn("one measurement", str(hdul["IVAR"].header["COMMENT"]))
                self.assertTrue(hdul["IVAR"].header["BINCORR"])
                np.testing.assert_array_equal(hdul["BINMAP"].data, result.bin_map)
                self.assertTrue(WCS(hdul[0].header).has_celestial)
            # The bin map is not taken for an image.
            data, _ = GalaxyImageSet._read_fits_image(path)
            np.testing.assert_allclose(data[inside], 3.0, rtol=1e-5)
        figure, axes = DrawGalaxy.plot_step(image_set, galaxy=GALAXY, show=False)
        self.assertEqual(axes[0].images[0].get_array().shape, shape)
        figure, axis = DrawGalaxy.single_galaxy(image_set, GALAXY, *M650, show=False)
        self.assertEqual(axis.images[0].get_array().shape, shape)
        matplotlib.pyplot.close("all")


class WavelengthTests(unittest.TestCase):
    def test_bins_are_weighted_with_positive_flux(self):
        bin_map = np.array([[0, 0, 1], [0, 2, -1]])
        flux = np.array([[1.0, 3.0, -2.0], [-5.0, 4.0, 9.0]])
        lam = np.array([[1.0, 2.0, 1.5], [7.0, np.nan, 3.0]])
        maps = {"lam_eff": lam, "bw_eff": 0.1 * lam, "lam_std": np.zeros((2, 3))}
        binned = voronoi_bin_maps(maps, flux, bin_map, 3)
        self.assertEqual(binned.shape, (1, 3))
        np.testing.assert_allclose(binned.lam_eff, [[1.75, 1.5, np.nan]])
        np.testing.assert_allclose(binned.bw_eff, [[0.175, 0.15, np.nan]])
        self.assertEqual(binned.flag[0, 0], FLAG_WEIGHTED)
        self.assertNotEqual(binned.flag[0, 1], FLAG_WEIGHTED)   # no positive flux
        self.assertTrue(np.isnan(binned.flag[0, 2]))

    def test_no_maps_from_a_bin_header(self):
        header = fits.Header({"BINMODE": "VORONOI"})
        image_set = SimpleNamespace(product_metadata={GALAXY: {"SPHEREx": {"D2": SimpleNamespace(
            provenance={PROVENANCE_KEY: {"path": "missing.fits", "plane": 0, "hdus": {}}})}}})
        self.assertIsNone(catalogue_maps(image_set, GALAXY, "SPHEREx", "D2", header, (1, 4)))


class SkyTermTests(unittest.TestCase):
    """The additive sky error of Voronoi bins from unbinned sky."""

    shape = (150, 150)
    settings = {"background_term": ("7DT",), "min_snr": None, "systematic_errors": False}

    def measure(self, low=0.0, offset=None, rho=None, **cards):
        """Sky step on noise around a flat disk of S/N 2 per pixel; true sigma is 1."""
        rng = np.random.default_rng(12)
        if rho is None:
            noise = rng.normal(size=self.shape)
        else:
            noise = signal.fftconvolve(
                rng.normal(size=(self.shape[0] + 4, self.shape[1] + 4)), KERNEL, mode="valid"
            )
        if offset is not None:
            noise = noise + offset
        self.source = radius_map(self.shape) < 28
        image = np.where(self.source, 2.0, noise)
        image_set = make_image_set(
            {M650: image}, {M650: np.full(self.shape, 1.0 - low)},
            make_header(self.shape, **cards), rhos={M650: rho or NoiseCorrelation.white()},
        )
        resolver = GalaxyMetadataResolver(
            metadata={GALAXY: {"coord": (150.0, 2.0), "r25_arcsec": 30 * PIXEL_SCALE,
                               "axis_ratio": 1.0, "pa_deg": 0.0}},
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False),
        )
        _, messages = quiet(
            residualBackgroundSubtraction, image_set, {"residual_region": "r25"}, self.settings,
            resolver,
        )
        return image_set, image_set.header[GALAXY]["7DT"]["m650"], messages

    def catalogue(self, image_set):
        """Bins of about 100 pixels on the disk, their catalogue and the Total row."""
        image_set.error[GALAXY]["7DT"]["m650"][~self.source] = 0.0
        result = bin_set(image_set, target_snr=20, reference=M650)
        df, _ = quiet(
            inputGenerator.dataframe_generator, image_set, "ppxf",
            error_model_config=self.settings,
        )
        totals, _ = quiet(add_total_flux_rows, df, metadata_config=OFFLINE)
        return result, df["7DT.m650_err"].to_numpy(), totals["7DT.m650_err"].iloc[-1]

    def test_pure_noise_has_no_sky_term(self):
        image_set, header, _ = self.measure()
        self.assertLess(header["SIGBUC"], 0.05)
        self.assertLess(header["SIGBCOH"], 0.04)
        self.assertEqual(header["SIGBCSRC"], "blocks")
        result, error, _ = self.catalogue(image_set)
        self.assertGreater(np.median(result.n_pixels), 80)
        np.testing.assert_allclose(error / np.sqrt(result.n_pixels), 1.0, atol=0.08)

    def test_error_map_that_is_too_low(self):
        image_set, header, _ = self.measure(low=0.1)
        self.assertAlmostEqual(header["SIGBUC"], 0.19, delta=0.05)
        self.assertLess(header["SIGBCOH"], 0.04)
        sigma_b = header["SIGBGRID"]
        self.assertAlmostEqual(sigma_b, 0.19 ** 0.5, delta=0.05)     # as for square bins
        result, error, total = self.catalogue(image_set)
        np.testing.assert_allclose(error / np.sqrt(result.n_pixels), 1.0, atol=0.08)
        # One pixel's scatter taken as common to the bin gave 46 instead of 10 sigma.
        self.assertGreater(np.median(result.n_pixels * sigma_b / error), 3.5)
        count = result.n_pixels.sum()
        zero_level = max(header["SIGBCOH"], header["DELTA0C"])
        np.testing.assert_allclose(
            total, np.sqrt(0.81 * count + header["SIGBUC"] * count + (zero_level * count) ** 2),
            rtol=1e-5,
        )
        self.assertLess(total, 0.35 * count * sigma_b)

    def test_coherent_offset(self):
        y, x = np.indices(self.shape)
        offset = 0.25 * np.sin(2 * np.pi * x / 70) * np.sin(2 * np.pi * y / 70) * 2
        _, header, _ = self.measure(offset=offset)
        rms = offset[radius_map(self.shape) > 60].std()     # the sky beyond 2 R25
        self.assertAlmostEqual(header["SIGBCOH"], rms, delta=0.05)
        self.assertLess(header["SIGBUC"], 0.08)
        self.assertGreaterEqual(header["DELTA0C"], header["SIGBCOH"])

    def test_correlated_noise_is_propagated(self):
        _, header, _ = self.measure(rho=RHO)
        self.assertLess(header["SIGBUC"], 0.1)
        self.assertLess(header["SIGBCOH"], 0.08)

    def test_block_fit(self):
        rng = np.random.default_rng(4)
        shape, sky = (64, 64), np.ones((64, 64), dtype=bool)
        sky[::25, ::25] = False
        noise = rng.normal(size=shape) * 1e-8       # mJy-like small numbers
        white = np.ones((1, 1))
        c1, c2, excess = sky_region.multiscale_sky_excess(
            noise, np.full(shape, 0.9e-8), sky, None, white
        )
        self.assertEqual(sorted(excess), [1, 2, 4, 8])
        self.assertAlmostEqual(c1 / 1e-16, 0.19, delta=0.08)
        self.assertGreaterEqual(c2, 0.0)
        # ERR_CHI = 1/0.9 explains the scatter.
        c1, _, _ = sky_region.multiscale_sky_excess(
            noise, np.full(shape, 0.9e-8), sky, 1 / 0.9, white
        )
        self.assertLess(c1 / 1e-16, 0.08)
        # No complete 2 x 2 block: only the scatter of single pixels is known.
        sky = np.zeros(shape, dtype=bool)
        sky[::2] = True
        c1, c2, excess = sky_region.multiscale_sky_excess(
            noise, np.full(shape, 0.9e-8), sky, None, white
        )
        self.assertIsNone(c2)
        self.assertEqual(sorted(excess), [1])

    def test_header_fallback_without_blocks(self):
        cards = dict(BLKB16=1.5, NCORR16=2.0, ERR_CHI=1.0, SIG_SKY=1.0, PXSCLIN=PIXEL_SCALE,
                     ZPUSED=16.4)
        few = mock.patch.object(sky_region, "MIN_SKY_BLOCKS", 7000)
        with few:
            _, header, messages = self.measure(low=0.1, **cards)
        expected = sky_region.header_sigma_b(header)[0]
        self.assertGreater(expected, 0)
        self.assertEqual(header["SIGBCSRC"], "header")
        np.testing.assert_allclose(header["SIGBCOH"], expected, rtol=1e-6)
        np.testing.assert_allclose(
            header["SIGBUC"], header["SIGBGRID"] ** 2 - expected ** 2, rtol=1e-5
        )
        self.assertTrue(any("sky blocks" in text for text in messages), messages)
        with few:
            _, header, messages = self.measure(low=0.1)
        self.assertEqual((header["SIGBCSRC"], header["SIGBCOH"]), ("none", 0.0))

    def test_images_with_an_old_sky_step(self):
        image_set, header, _ = self.measure(low=0.1)
        for card in ("SIGBUC", "SIGBCOH", "SIGBCSRC", "DELTA0C"):
            del header[card]
        result, error, _ = self.catalogue(image_set)
        np.testing.assert_allclose(error / np.sqrt(result.n_pixels), 1.0, atol=0.08)

    def test_metadata_instances_do_not_share_pixel_errors(self):
        first, second = ErrorModelMetadata(version=1), ErrorModelMetadata(version=1)
        first.pixel_errors["a"] = 1
        self.assertEqual(second.pixel_errors, {})
        self.assertEqual(first, second)


class PipelineTests(unittest.TestCase):
    """execute_pipeline with sky background, cutout and Voronoi bins, and its products."""

    shape = (90, 90)
    config = VoronoiBinConfig(target_snr=15, reference=M650)
    error_model = {"min_snr": None, "background_term": ("7DT",)}

    @classmethod
    def make_inputs(cls, folder):
        rng = np.random.default_rng(5)
        header = make_header(cls.shape)
        peaks = {M650: 60.0, NUV: 30.0, D2: 40.0}
        sigmas = {M650: 1.0, NUV: 1.2, D2: 0.8}
        images, errors = {}, {}
        for key in BANDS:
            noise = signal.fftconvolve(
                rng.normal(size=(cls.shape[0] + 4, cls.shape[1] + 4)), KERNEL, mode="valid"
            )
            errors[key] = sigmas[key] * rng.uniform(0.9, 1.1, cls.shape)
            images[key] = disk(cls.shape, peaks[key], 7) + 0.3 + errors[key] * noise
        hole = radius_map(cls.shape, (52, 50)) < 3
        for key in BANDS:
            images[key][hole], errors[key][hole] = 0.0, INVALID_ERROR_FILL
        rhos = {key: RHO for key in BANDS}
        image_set = make_image_set(images, errors, header, rhos)

        lam = 1.5 + 0.001 * np.indices(cls.shape)[1]
        cls.lam = lam
        cube = Path(folder) / "cube.fits"
        hdus = [fits.PrimaryHDU()]
        for name, values in (("LAM", lam), ("BW", 0.04 * lam), ("STD", np.full(cls.shape, 0.01))):
            hdus.append(fits.ImageHDU(values[None].astype(np.float32), header, name=name))
        fits.HDUList(hdus).writeto(cube)
        record = {"path": str(cube), "plane": 0, "wcs_hdu": "LAM",
                  "hdus": {"lam_eff": "LAM", "bw_eff": "BW", "lam_std": "STD"}}
        image_set._product_metadata.setdefault(GALAXY, {}).setdefault(D2[0], {})[D2[1]] = (
            ImageProductMetadata.from_value(
                {"provenance": {PROVENANCE_KEY: record}}, facility=D2[0], channel=D2[1]
            )
        )
        return image_set

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.folder = Path(cls.temporary.name)
        cls.image_set = cls.make_inputs(cls.folder)
        processes = {name: False for name in (
            "background", "psf", "psfconv", "register", "trim", "unit", "dered", "mask", "skyinter",
        )}
        cls.arguments = dict(
            cat_type="ppxf",
            processes={**processes, "bin": True, "cutout": True},
            background_config={"residual_region": "r25"},
            error_model_config=cls.error_model,
            galaxy_metadata={GALAXY: {
                "coord": (150.0, 2.0), "redshift": 0.01, "distance": 10.0,
                "r25_arcsec": 80.0, "axis_ratio": 1.0, "pa_deg": 0.0,
            }},
            metadata_config=OFFLINE,
        )
        original = VoronoiBinning.bin_image_set.__func__
        cls.before = {}

        def spy(binning, image_set, voronoi_config=None):
            for key in BANDS:
                cls.before[key] = (
                    np.array(image_set.data[GALAXY][key[0]][key[1]], dtype=float),
                    np.array(image_set.error[GALAXY][key[0]][key[1]], dtype=float),
                )
            return original(binning, image_set, voronoi_config)

        with mock.patch.object(VoronoiBinning, "bin_image_set", classmethod(spy)):
            cls.df, cls.messages = quiet(
                execute_pipeline, cls.image_set, bin=cls.config,
                output_config={"progress": False, "save_checkpoints": True,
                               "checkpoint_dir": cls.folder / "runs"},
                **cls.arguments,
            )
        cls.result = cls.image_set.get_voronoi_binning(GALAXY)
        cls.catalogue = cls.folder / "catalogue.fits"
        quiet(
            cls.image_set.write_catalog, cls.catalogue, include_total=True,
            include_drill_metadata=True, metadata_config=OFFLINE,
        )

    def total_row(self, df, **kwargs):
        totals, _ = quiet(add_total_flux_rows, df, metadata_config=OFFLINE, **kwargs)
        return totals[totals["id"] == f"{GALAXY}_Total"].iloc[0]

    def manifest(self):
        root = Path(self.df.attrs["spec7dt_checkpoint_dirs"][GALAXY])
        return root, json.loads((root / "manifest.json").read_text())

    def expected_total_error(self, key, bin_ids):
        """Total error from the 2-D pixels of the bins, with the other error terms."""
        flux, error = self.before[key]
        band = self.df.attrs[ERROR_MODEL_KEY]["galaxies"][GALAXY]["bands"][".".join(key)]
        member = np.isin(self.result.bin_map, bin_ids)
        variance = region_variance(np.where(member, error, np.nan), None, RHO.rho, clip=False)
        variance *= band["err_chi_factor"] ** 2
        count = np.count_nonzero(member)
        variance += (band["sky_pixel_variance"] or 0.0) * count
        variance += (count * (band["sky_zero_level"] or 0.0)) ** 2
        fraction = np.hypot(band["f_sys_plane"], band["f_sys_group"])
        return np.sqrt(variance + (fraction * flux[member].sum()) ** 2)

    def test_step_order(self):
        _, manifest = self.manifest()
        steps = [step["id"] for step in manifest["step_plan"]]
        self.assertEqual(
            steps, ["cutout_measure", "residual_background", "cutout_apply", "voronoi_bin"]
        )
        names = [step["name"] for step in manifest["step_plan"]]
        self.assertEqual(
            names, ["Get Cutout Region", "Residual Background", "Cutout Image", "Voronoi Binning"]
        )
        # The cutout before the binning keeps whole pixels.
        error = self.before[M650][1]
        self.assertGreater(error[(error > 0) & (error < INVALID_ERROR_FILL)].min(), 0.85)

    def test_integer_binning_keeps_its_order(self):
        image_set = self.make_inputs(tempfile.mkdtemp(dir=self.folder))
        df, _ = quiet(
            execute_pipeline, image_set, bin=3,
            output_config={"progress": False, "save_checkpoints": True,
                           "checkpoint_dir": self.folder / "runs3"},
            **self.arguments,
        )
        root = Path(df.attrs["spec7dt_checkpoint_dirs"][GALAXY])
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertEqual(
            [step["id"] for step in manifest["step_plan"]],
            ["bin", "cutout_measure", "residual_background", "cutout_apply"],
        )
        self.assertFalse(image_set.has_voronoi_binning(GALAXY))
        self.assertNotIn("bin_mode", df.attrs[ERROR_MODEL_KEY]["galaxies"][GALAXY])

    def test_star_mask_min_snr_and_voronoi_together(self):
        folder = Path(tempfile.mkdtemp(dir=self.folder))
        image_set = self.make_inputs(folder)
        header = make_header(self.shape)
        y, x = np.indices(self.shape)
        star = 400.0 * np.exp(-((x - 57) ** 2 + (y - 40) ** 2) / (2 * 0.8 ** 2))
        for observatory, band in BANDS:
            image_set.data[GALAXY][observatory][band] += star.astype(np.float32)
            image_set.psf = (GALAXY, observatory, band, 1.9 * PIXEL_SCALE)
        ra, dec = WCS(header).all_pix2world(57, 40, 0)
        catalog = pd.DataFrame([{
            "RA_ICRS": float(ra), "DE_ICRS": float(dec), "Gmag": 14.0, "Plx": 5.0, "e_Plx": 0.1,
            "PM": 20.0, "e_PM": 0.1, "QSO": 0, "Gal": 0,
        }])
        arguments = {**self.arguments, "processes": {**self.arguments["processes"], "mask": True}}
        df, _ = quiet(
            execute_pipeline, image_set, voronoi_config=self.config,
            gaia_mask=StarMaskConfig(query=False, catalog=catalog),
            filter_config={"allow_svo": False, "cache": False},
            output_config={"progress": False, "save_checkpoints": True,
                           "checkpoint_dir": folder / "runs"},
            **arguments,
        )
        bin_map = image_set.get_voronoi_binning(GALAXY).bin_map
        self.assertTrue(np.all(bin_map[39:42, 56:59] == -1))
        self.assertGreater(bin_map[40, 50], -1)
        for bin_id in range(bin_map.max() + 1):
            self.assertEqual(components(bin_map, bin_id), 1)
        # min_snr=None: the faint and negative bins stay in the catalogue.
        self.assertTrue(np.all(np.isfinite(df["GALEX.NUV"])))

        root = Path(df.attrs["spec7dt_checkpoint_dirs"][GALAXY])
        resumed, _ = quiet(execute_pipeline, resume_from=root, output_config={"progress": False})
        pd.testing.assert_frame_equal(resumed, df)

        # Another galaxy's images can be added; the bins and pixel errors come along.
        target = GalaxyImageSet(auto_ensure_filters=False)
        # append() does not take the scalar that a processed set has beside its PSF bands.
        image_set._psf[GALAXY] = {
            name: value for name, value in image_set._psf[GALAXY].items() if isinstance(value, dict)
        }
        target.append(image_set)
        np.testing.assert_array_equal(target.get_voronoi_binning(GALAXY).bin_map, bin_map)
        for key in BANDS:
            self.assertEqual(target.get_voronoi_pixel_error(GALAXY, *key).shape, self.shape)

    def test_disabled_bin_step(self):
        image_set = self.make_inputs(tempfile.mkdtemp(dir=self.folder))
        arguments = {**self.arguments, "processes": {**self.arguments["processes"], "bin": False}}
        _, messages = quiet(
            execute_pipeline, image_set, voronoi_config=self.config,
            output_config={"progress": False}, **arguments,
        )
        self.assertFalse(image_set.has_voronoi_binning(GALAXY))
        self.assertTrue(any("Voronoi binning is not done" in text for text in messages), messages)

    def test_rows_and_background_term(self):
        n_bins = self.result.n_bins
        self.assertGreater(n_bins, 30)
        self.assertEqual(self.df["id"].tolist(), [f"{GALAXY}_{index}" for index in range(n_bins)])
        band = self.df.attrs[ERROR_MODEL_KEY]["galaxies"][GALAXY]["bands"]["7DT.m650"]
        independent, coherent = band["sky_pixel_variance"], band["sky_coherent"]
        self.assertGreater(independent + coherent, 0)
        self.assertGreaterEqual(band["sky_zero_level"], coherent)
        flux, error = self.before[M650]
        for bin_id in range(0, n_bins, 11):
            member = self.result.bin_map == bin_id
            stat = brute_variance(error, member, RHO.rho) * band["err_chi_factor"] ** 2
            background = independent * member.sum() + (coherent * member.sum()) ** 2
            fraction = np.hypot(band["f_sys_plane"], band["f_sys_group"])
            expected = np.sqrt(stat + background + (fraction * flux[member].sum()) ** 2)
            np.testing.assert_allclose(self.df["7DT.m650_err"][bin_id], expected, rtol=1e-5)
            np.testing.assert_allclose(self.df["7DT.m650"][bin_id], flux[member].sum(), rtol=1e-5)

        totals, _ = quiet(add_total_flux_rows, self.df, metadata_config=OFFLINE)
        parts = error_components(totals)
        parts = parts[parts["column"] == "7DT.m650"]
        np.testing.assert_allclose(
            parts["background"].to_numpy(),
            np.sqrt(np.append(
                independent * self.result.n_pixels + (coherent * self.result.n_pixels) ** 2,
                independent * self.result.n_pixels.sum()
                + (band["sky_zero_level"] * self.result.n_pixels.sum()) ** 2,
            )),
            rtol=1e-6,
        )

    def test_total_error_in_memory(self):
        everything = np.arange(self.result.n_bins)
        joined = concat_catalogs([self.df])
        for df, bin_ids in (
            (self.df, everything), (self.df.iloc[::2], everything[::2]), (joined, everything),
            (joined.iloc[1::3], everything[1::3]),
        ):
            total = self.total_row(df)
            for key in BANDS:
                column = ".".join(key)
                np.testing.assert_allclose(
                    total[f"{column}_err"], self.expected_total_error(key, bin_ids), rtol=1e-6
                )
        # White noise would give a much smaller error.
        member = self.result.bin_map >= 0
        white = np.sqrt(np.sum(self.before[NUV][1][member] ** 2))
        correlated = np.sqrt(region_variance(
            np.where(member, self.before[NUV][1], np.nan), None, RHO.rho, clip=False
        ))
        self.assertLess(white, 0.5 * correlated)

    def test_total_error_from_file(self):
        model = read_catalog_error_model(self.catalogue)
        self.assertEqual(dict(model), dict(self.df.attrs[ERROR_MODEL_KEY]))
        self.assertEqual(model["galaxies"][GALAXY]["bin_mode"], "voronoi")
        df = self.df.copy()
        df.attrs = {}
        total = self.total_row(df, error_model=model)
        half = self.total_row(df.iloc[::2], error_model=model)
        everything = np.arange(self.result.n_bins)
        for key in BANDS:
            column = ".".join(key) + "_err"
            np.testing.assert_allclose(
                total[column], self.expected_total_error(key, everything), rtol=1e-6
            )
            # Only the error of each bin is known here: one pixel error per bin (the
            # pixel errors of this test scatter by 10 %).
            np.testing.assert_allclose(
                half[column], self.expected_total_error(key, everything[::2]), rtol=0.01
            )
        with fits.open(self.catalogue) as hdul:
            table = pd.DataFrame({
                name: np.array(hdul[GALAXY].data[name]).tolist() for name in ("id", "GALEX.NUV_err")
            })
        written = table.loc[table["id"] == f"{GALAXY}_Total", "GALEX.NUV_err"].iloc[0]
        np.testing.assert_allclose(written, total["GALEX.NUV_err"], rtol=1e-6)

    def test_uniform_errors_are_exact_for_subsets_from_file(self):
        shape = (40, 40)
        error = np.full(shape, 0.7)
        image_set = make_image_set({M650: disk(shape, 20, 7)}, {M650: error}, rhos={M650: RHO})
        result = bin_set(image_set, target_snr=15, reference=M650)
        resolver = mock.Mock()
        resolver.get_redshift.return_value = 0.01
        df, _ = quiet(
            inputGenerator.dataframe_generator, image_set, "ppxf", metadata_resolver=resolver,
            error_model_config={"systematic_errors": False, "min_snr": None},
        )
        model = json.loads(json.dumps(df.attrs[ERROR_MODEL_KEY]))   # without pixel errors
        bin_ids = np.arange(result.n_bins)[::2]
        part = df.iloc[::2].copy()
        part.attrs = {}
        member = np.isin(result.bin_map, bin_ids)
        expected = np.sqrt(region_variance(
            np.where(member, error.astype(np.float32).astype(float), np.nan), None, RHO.rho, clip=False
        ))
        np.testing.assert_allclose(
            self.total_row(part, error_model=model)["7DT.m650_err"], expected, rtol=1e-6
        )

    def test_fits_extensions(self):
        with fits.open(self.catalogue) as hdul:
            names = [hdu.name for hdu in hdul]
            self.assertIn(f"{GALAXY}_LAMEFF", names)
            for suffix in (VORBIN_EXTNAME_SUFFIX, BINMAP_EXTNAME_SUFFIX, "_ERRMODEL"):
                self.assertIn(f"{GALAXY}{suffix}", names)
                self.assertNotIn("GALAXY", hdul[f"{GALAXY}{suffix}"].header)
            bin_map = hdul[f"{GALAXY}_BINMAP"]
            self.assertEqual(bin_map.data.shape, self.result.shape_2d)
            x, y = WCS(bin_map.header).all_world2pix(self.result.ra, self.result.dec, 0)
            np.testing.assert_allclose(x, self.result.x_cen, atol=1e-4)
            np.testing.assert_allclose(y, self.result.y_cen, atol=1e-4)
            header = hdul[f"{GALAXY}_ERRMODEL"].header
            self.assertEqual(
                (header["EMBINMOD"], header["EMNY2D"], header["EMNX2D"]),
                ("VORONOI", *self.result.shape_2d),
            )
            # Flux rows and bins correspond.
            self.assertEqual(len(hdul[GALAXY].data), self.result.n_bins + 1)
        stored = read_catalog_voronoi(self.catalogue)[GALAXY]
        pd.testing.assert_frame_equal(stored.to_dataframe(), self.result.to_dataframe())
        np.testing.assert_array_equal(stored.bin_map, self.result.bin_map)
        for name in ("n_bins", "target_snr", "reference_summary", "combine", "connectivity",
                     "cvt", "wvt", "pixel_area_arcsec2"):
            self.assertEqual(getattr(stored, name), getattr(self.result, name), name)
        painted = stored.paint_2d(self.df["7DT.m650"], per_pixel=True)
        member = self.result.bin_map == 3
        np.testing.assert_allclose(painted[member], self.df["7DT.m650"][3] / member.sum(), rtol=1e-6)
        self.assertTrue(np.all(np.isnan(painted[self.result.bin_map < 0])))
        with self.assertRaisesRegex(KeyError, "Available: G1"):
            read_catalog_voronoi(self.catalogue, "G2")
        with self.assertRaisesRegex(ValueError, "one value per bin"):
            stored.paint_2d([1.0, 2.0])

    def test_effective_wavelengths(self):
        flux = self.before[D2][0]
        with fits.open(self.catalogue) as hdul:
            table = hdul[f"{GALAXY}_LAMEFF"].data
            rows = [str(name).strip() for name in table["id"]]
            self.assertEqual(rows[: self.result.n_bins], self.df["id"].tolist())
            column = next(name for name in table.names if "lam" in name.lower())
            values = np.array(table[column], dtype=float)
        for bin_id in range(0, self.result.n_bins, 9):
            member = self.result.bin_map == bin_id
            weight = np.maximum(flux[member], 0)
            if weight.sum() > 0:
                np.testing.assert_allclose(
                    values[bin_id], np.sum(weight * self.lam[member]) / weight.sum(), rtol=1e-5
                )

    def check_session(self, session, rtol):
        self.assertTrue(session.is_voronoi)
        self.assertEqual((session.shape, session.n_bins), (self.result.shape_2d, self.result.n_bins))
        bin_id = int(np.argmax(self.result.n_pixels))
        y, x = np.argwhere(self.result.bin_map == bin_id)[0]
        selection = session.select_pixel(x, y)
        self.assertEqual(
            (selection.bin_id, selection.flat_index, selection.n_pixels),
            (bin_id, bin_id, self.result.n_pixels[bin_id]),
        )
        self.assertIsNotNone(selection.ra_deg)
        spectrum = session.spectrum_for_selection(selection)
        row = self.df.iloc[bin_id]
        for info, flux in zip(spectrum.bands, spectrum.flux):
            column = f"{info.observatory}.{info.band}"
            np.testing.assert_allclose(flux, row[column], rtol=rtol)
            np.testing.assert_allclose(
                session.image_for_band(info)[y, x], row[column] / selection.n_pixels, rtol=rtol
            )
        other_y, other_x = np.argwhere(self.result.bin_map == bin_id)[-1]
        self.assertIs(session.select_pixel(other_x, other_y, mode="add"), selection)
        with self.assertRaisesRegex(ValueError, "outside Voronoi bins"):
            session.select_pixel(0, 0)
        self.assertEqual(session.selections, (selection,))   # kept after the failed click
        return spectrum, row

    def test_drill_session(self):
        session, _ = quiet(SedDrillSession.from_image_set, self.image_set, GALAXY)
        self.check_session(session, 1e-6)

        session, _ = quiet(SedDrillSession.from_catalog, self.catalogue)
        spectrum, row = self.check_session(session, 1e-6)
        for info, error in zip(spectrum.bands, spectrum.error):
            np.testing.assert_allclose(error, row[f"{info.observatory}.{info.band}_err"], rtol=1e-6)

        paths, _ = quiet(
            self.image_set.write_catalog, self.folder / "table.ecsv", include_drill_metadata=True
        )
        path = paths[0] if isinstance(paths, (list, tuple)) else paths
        session, _ = quiet(SedDrillSession.from_catalog, path)
        self.check_session(session, 1e-6)

    def test_checkpoint_resume(self):
        root, manifest = self.manifest()
        self.assertEqual(
            VoronoiBinConfig.from_value(manifest["settings"]["voronoi_config"]), self.config
        )
        self.assertTrue((root / manifest["state"]["voronoi_artifact"]).is_file())
        captured = {}
        original = inputGenerator.dataframe_generator.__func__

        def spy(generator, image_set, *args, **kwargs):
            captured["image_set"] = image_set
            return original(generator, image_set, *args, **kwargs)

        with mock.patch.object(inputGenerator, "dataframe_generator", classmethod(spy)):
            resumed, _ = quiet(
                execute_pipeline, resume_from=root, output_config={"progress": False}
            )
        pd.testing.assert_frame_equal(resumed, self.df)
        self.assertEqual(
            dict(resumed.attrs[ERROR_MODEL_KEY]), dict(self.df.attrs[ERROR_MODEL_KEY])
        )
        image_set = captured["image_set"]
        restored = image_set.get_voronoi_binning(GALAXY)
        np.testing.assert_array_equal(restored.bin_map, self.result.bin_map)
        pd.testing.assert_frame_equal(restored.to_dataframe(), self.result.to_dataframe())
        half = (self.total_row(df.iloc[::2]) for df in (resumed, self.df))
        pd.testing.assert_series_equal(*half)

        image_set.filter_inst = self.image_set.filter_inst
        path = self.folder / "resumed.fits"
        quiet(image_set.write_catalog, path, include_total=True, include_drill_metadata=True,
              metadata_config=OFFLINE)
        with fits.open(path) as again, fits.open(self.catalogue) as first:
            self.assertEqual([hdu.name for hdu in again], [hdu.name for hdu in first])
            difference = fits.FITSDiff(again, first, ignore_keywords=["CHECKSUM", "DATASUM"])
            self.assertTrue(difference.identical, difference.report())


if __name__ == "__main__":
    unittest.main()
