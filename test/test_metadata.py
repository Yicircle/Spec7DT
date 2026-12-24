import sys
import types
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS

from Spec7DT.handlers.filter_handler import FilterCurve, Filters
from Spec7DT.utils.metadata import (
    GalaxyMetadataConfig,
    GalaxyMetadataError,
    GalaxyMetadataResolver,
)


class FailingNedClient:
    @staticmethod
    def query_object(_):
        raise AssertionError("NED should not be called")


class RuntimeFailingNedClient:
    @staticmethod
    def query_object(_):
        raise RuntimeError("remote down")


class SuccessfulNedClient:
    @staticmethod
    def query_object(_):
        return {"RA": [5.0], "DEC": [6.0], "Redshift": [0.789]}


class SuccessfulSimbadClient:
    @staticmethod
    def query_object(_):
        return {"RA": ["00 20 00"], "DEC": ["+10 00 00"], "RVZ_REDSHIFT": [0.456]}

    @staticmethod
    def add_votable_fields(*_):
        return None


class RedshiftlessSimbadClient:
    @staticmethod
    def query_object(_):
        return {"RA": ["00 20 00"], "DEC": ["+10 00 00"]}

    @staticmethod
    def add_votable_fields(*_):
        return None


class ModernSimbadClient:
    @staticmethod
    def query_object(_):
        table = Table()
        table["ra"] = [170.0626] * u.deg
        table["dec"] = [12.9915] * u.deg
        table["rvz_redshift"] = [0.0024179]
        return table

    @staticmethod
    def add_votable_fields(*_):
        return None


class DistanceNedClient:
    @staticmethod
    def query_object(_):
        return {
            "RA": [5.0],
            "DEC": [6.0],
            "Redshift": [0.789],
            "Mean Distance": [8.5],
        }


class SimpleImageSet:
    def __init__(self, header):
        image = np.ones((5, 5), dtype=np.float32)
        error = np.zeros_like(image)
        self.data = {"NGC1": {"OBS": {"B": image}}}
        self.header = {"NGC1": {"OBS": {"B": header}}}
        self.error = {"NGC1": {"OBS": {"B": error}}}

    def update_data(self, image_data, galaxy_name, observatory, band):
        self.data[galaxy_name][observatory][band] = image_data

    def update_header(self, header, galaxy_name, observatory, band):
        self.header[galaxy_name][observatory][band] = header

    def update_error(self, error_data, galaxy_name, observatory, band):
        self.error[galaxy_name][observatory][band] = error_data


class FilterOnlyImageSet:
    def __init__(self):
        self.data = {"NGC1": {"SPIRE": {"PMW": np.ones((2, 2), dtype=np.float32)}}}


class SimpleSpireImageSet:
    def __init__(self, header):
        image = np.ones((5, 5), dtype=np.float32)
        error = np.zeros_like(image)
        self.data = {"NGC1": {"SPIRE": {"PMW": image}}}
        self.header = {"NGC1": {"SPIRE": {"PMW": header}}}
        self.error = {"NGC1": {"SPIRE": {"PMW": error}}}

    def update_data(self, image_data, galaxy_name, observatory, band):
        self.data[galaxy_name][observatory][band] = image_data

    def update_error(self, error_data, galaxy_name, observatory, band):
        self.error[galaxy_name][observatory][band] = error_data


class SimpleBinningImageSet:
    def __init__(self, image, error, header):
        self.data = {"NGC1": {"OBS": {"B": image}}}
        self.header = {"NGC1": {"OBS": {"B": header}}}
        self.error = {"NGC1": {"OBS": {"B": error}}}

    def update_data(self, image_data, galaxy_name, observatory, band):
        self.data[galaxy_name][observatory][band] = image_data

    def update_header(self, header, galaxy_name, observatory, band):
        self.header[galaxy_name][observatory][band] = header

    def update_error(self, error_data, galaxy_name, observatory, band):
        self.error[galaxy_name][observatory][band] = error_data


class StepOrderImageSet:
    def __init__(self, header):
        image = np.ones((5, 5), dtype=np.float32)
        error = np.zeros_like(image)
        self.data = {"NGC1": {"OBS": {"B": image}}}
        self.header = {"NGC1": {"OBS": {"B": header}}}
        self.error = {"NGC1": {"OBS": {"B": error}}}
        self.psf = {"NGC1": {"OBS": {"B": 2.0}}}


class ReferenceMaskImageSet:
    def __init__(self, data, errors, header, psf=2.0):
        self.data = {"NGC1": {"7DT": data}}
        self.header = {"NGC1": {"7DT": {band: header for band in data}}}
        self.error = {"NGC1": {"7DT": errors}}
        self.psf = {"NGC1": {"7DT": {band: psf for band in data}}}
        self.filter_inst = Filters()


def make_reference_mask_inputs(bands=("m500", "m700"), errors=(5.0, 1.0)):
    size = 101
    header = make_large_wcs_header(size=size)
    header["DATE-OBS"] = "2024-01-01"
    yy, xx = np.indices((size, size))
    positions = [(20, 20), (35, 70), (70, 30), (80, 80)]
    data = {}
    error_maps = {}
    for band, noise in zip(bands, errors):
        rng = np.random.default_rng(2)
        image = rng.normal(10.0, max(float(noise), 1.0), (size, size))
        for x, y in positions:
            image += 120.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * 1.2 ** 2))
        data[band] = image
        error_maps[band] = np.full_like(image, float(noise))

    catalog_rows = []
    wcs = WCS(header)
    for index, (x, y) in enumerate(positions):
        ra, dec = wcs.all_pix2world(x, y, 0)
        catalog_rows.append({
            "source_id": index,
            "RA": float(ra),
            "DEC": float(dec),
            "Plx": 1.0,
            "e_Plx": 0.1,
            "PM": 10.0,
            "e_PM": 1.0,
            "Gmag": 13.0,
            "QSO": 0,
            "Gal": 0,
        })
    return ReferenceMaskImageSet(data, error_maps, header), pd.DataFrame(catalog_rows)


def make_wcs_header(include_object_coord=True):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [3, 3]
    wcs.wcs.cdelt = np.array([-0.001, 0.001])
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["NAXIS"] = 2
    header["NAXIS1"] = 5
    header["NAXIS2"] = 5
    if include_object_coord:
        header["RA"] = 10.0
        header["DEC"] = 20.0
    return header


def make_mask_test_image(amplitude=100.0):
    header = make_wcs_header()
    image = np.zeros((5, 5), dtype=np.float32)
    image[2, 2] = amplitude
    image[2, 3] = amplitude * 0.3
    image[3, 2] = amplitude * 0.3
    return image, header


def make_gaia_catalog(**overrides):
    row = {
        "RA": 10.0,
        "DEC": 20.0,
        "Plx": 1.0,
        "e_Plx": 0.1,
        "PM": 10.0,
        "e_PM": 1.0,
        "QSO": 0,
        "Gal": 0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def make_large_wcs_header(size=51):
    wcs = WCS(naxis=2)
    center = (size + 1) / 2
    wcs.wcs.crpix = [center, center]
    wcs.wcs.cdelt = np.array([-0.001, 0.001])
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["NAXIS"] = 2
    header["NAXIS1"] = size
    header["NAXIS2"] = size
    header["RA"] = 10.0
    header["DEC"] = 20.0
    return header


def make_disk_mask_test_image(size=51, star_xy=(25, 25), amplitude=30.0):
    header = make_large_wcs_header(size=size)
    yy, xx = np.indices((size, size))
    cx = cy = (size - 1) / 2
    disk = 60.0 * np.exp(-(((xx - cx) / 11.0) ** 2 + ((yy - cy) / 8.0) ** 2) / 2.0)
    noise = np.random.default_rng(7).normal(0.0, 1.0, size=(size, size))
    image = disk + noise
    x, y = star_xy
    image[y, x] += amplitude
    return image.astype(np.float32), header


def make_fragmented_bulge_image(size=51):
    header = make_large_wcs_header(size=size)
    image = np.zeros((size, size), dtype=np.float32)
    image[21:28, 16:23] = 120.0
    image[23:30, 29:36] = 110.0
    image[4:12, 4:12] = 95.0
    return image, header


def make_gaia_catalog_for_pixel(header, x, y, **overrides):
    ra, dec = WCS(header).all_pix2world(x, y, 0)
    return make_gaia_catalog(RA=float(ra), DEC=float(dec), **overrides)


def write_test_fits(filepath, header=None):
    fits.PrimaryHDU(
        data=np.ones((3, 3), dtype=np.float32),
        header=header,
    ).writeto(filepath)


def write_multi_hdu_fits(filepath, primary_data=None, primary_header=None, image_data=None, image_header=None):
    hdus = [fits.PrimaryHDU(data=primary_data, header=primary_header)]
    if image_data is not None:
        hdus.append(fits.ImageHDU(data=image_data, header=image_header))
    fits.HDUList(hdus).writeto(filepath)


def install_optional_dependency_stubs():
    if "dustmaps.planck" not in sys.modules:
        dustmaps_mod = sys.modules.setdefault("dustmaps", types.ModuleType("dustmaps"))
        planck_mod = types.ModuleType("dustmaps.planck")

        class PlanckQuery:
            def __call__(self, _):
                return 0.0

        planck_mod.PlanckQuery = PlanckQuery
        config_mod = types.ModuleType("dustmaps.config")
        config_mod.config = SimpleNamespace(reset=lambda: None)
        sys.modules["dustmaps.planck"] = planck_mod
        sys.modules["dustmaps.config"] = config_mod
        dustmaps_mod.planck = planck_mod

    if "reproject.mosaicking" not in sys.modules:
        reproject_mod = sys.modules.setdefault("reproject", types.ModuleType("reproject"))
        mosaicking_mod = types.ModuleType("reproject.mosaicking")
        mosaicking_mod.find_optimal_celestial_wcs = lambda *_, **__: (None, None)
        sys.modules["reproject.mosaicking"] = mosaicking_mod
        reproject_mod.mosaicking = mosaicking_mod


class TestGalaxyMetadataResolver(unittest.TestCase):
    def test_ned_success_precedes_manual_header_and_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            cache_path.write_text('{"NGC1": {"coord": [3.0, 4.0], "redshift": 0.333}}')
            resolver = GalaxyMetadataResolver(
                metadata={"NGC1": {"coord": (1.0, 2.0), "redshift": 0.123}},
                config=GalaxyMetadataConfig(cache=True, cache_path=cache_path),
                ned_client=SuccessfulNedClient,
                simbad_client=FailingNedClient,
            )
            self.assertEqual(resolver.get_coord("NGC1", header=make_wcs_header()), (5.0, 6.0))
            self.assertEqual(resolver.get_redshift("NGC1"), 0.789)

    def test_ned_failure_simbad_success(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(cache=False, retries=0, warn=False),
            ned_client=RuntimeFailingNedClient,
            simbad_client=SuccessfulSimbadClient,
        )
        coord = resolver.get_coord("NGC1")
        self.assertAlmostEqual(coord[0], 5.0)
        self.assertAlmostEqual(coord[1], 10.0)
        self.assertEqual(resolver.get_redshift("NGC1"), 0.456)

    def test_ned_failure_modern_simbad_degree_coord_is_not_hourangle(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(cache=False, retries=0, warn=False),
            ned_client=RuntimeFailingNedClient,
            simbad_client=ModernSimbadClient,
        )

        header = make_wcs_header()
        header["CRVAL1"] = 170.0626
        header["CRVAL2"] = 12.9915
        coord = resolver.get_coord("NGC3627", header=header, image_shape=(5, 5))

        self.assertAlmostEqual(coord[0], 170.0626)
        self.assertAlmostEqual(coord[1], 12.9915)
        self.assertNotAlmostEqual(coord[0], 30.939)
        self.assertEqual(resolver.get_redshift("NGC3627"), 0.0024179)

    def test_remote_failure_falls_back_to_manual_before_header_and_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            cache_path.write_text('{"NGC1": {"coord": [3.0, 4.0], "redshift": 0.456}}')
            resolver = GalaxyMetadataResolver(
                metadata={"NGC1": {"coord": (1.0, 2.0), "redshift": 0.123}},
                config=GalaxyMetadataConfig(cache=True, cache_path=cache_path, warn=False),
                ned_client=RuntimeFailingNedClient,
                simbad_client=RuntimeFailingNedClient,
            )
            self.assertEqual(resolver.get_coord("NGC1", header=make_wcs_header()), (1.0, 2.0))
            self.assertEqual(resolver.get_redshift("NGC1"), 0.123)

    def test_ned_and_simbad_failure_returns_none_for_redshift(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=True, retries=0, cache=False, warn=False),
            ned_client=RuntimeFailingNedClient,
            simbad_client=RuntimeFailingNedClient,
        )
        self.assertIsNone(resolver.get_redshift("NGC1"))

    def test_successful_remote_result_is_cached(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            resolver = GalaxyMetadataResolver(
                config=GalaxyMetadataConfig(use_remote=True, retries=0, cache=True, cache_path=cache_path),
                ned_client=SuccessfulNedClient,
                simbad_client=FailingNedClient,
            )
            self.assertEqual(resolver.get_coord("NGC1"), (5.0, 6.0))
            self.assertIn('"redshift": 0.789', cache_path.read_text())

    def test_rejected_remote_coord_does_not_overwrite_valid_cached_coord(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            cache_path.write_text(
                '{"__schema_version__": 3, "NGC1": {"coord": [10.0, 20.0], "redshift": 0.1}}'
            )
            resolver = GalaxyMetadataResolver(
                config=GalaxyMetadataConfig(
                    remote_sources=("ned",),
                    cache=True,
                    cache_path=cache_path,
                    retries=0,
                    warn=False,
                ),
                ned_client=SuccessfulNedClient,
            )

            coord = resolver.get_coord(
                "NGC1",
                header=make_wcs_header(),
                image_shape=(5, 5),
            )
            cached = resolver._load_cache()["NGC1"]

        self.assertEqual(coord, (10.0, 20.0))
        self.assertEqual(cached["coord"], [10.0, 20.0])
        self.assertEqual(cached["redshift"], 0.789)

    def test_scalar_remote_lookup_does_not_overwrite_cached_coord(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            cache_path.write_text(
                '{"__schema_version__": 3, "NGC3627": {"coord": [170.0625, 12.9915]}}'
            )
            resolver = GalaxyMetadataResolver(
                config=GalaxyMetadataConfig(
                    remote_sources=("simbad",),
                    cache=True,
                    cache_path=cache_path,
                    retries=0,
                    warn=False,
                ),
                simbad_client=ModernSimbadClient,
            )

            self.assertEqual(resolver.get_redshift("NGC3627"), 0.0024179)
            cached = resolver._load_cache()["NGC3627"]

        self.assertEqual(cached["coord"], [170.0625, 12.9915])
        self.assertEqual(cached["redshift"], 0.0024179)

    def test_distance_lookup_does_not_overwrite_cached_coord(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            cache_path.write_text(
                '{"__schema_version__": 3, "NGC1": {"coord": [10.0, 20.0]}}'
            )
            resolver = GalaxyMetadataResolver(
                config=GalaxyMetadataConfig(
                    remote_sources=("ned",),
                    cache=True,
                    cache_path=cache_path,
                    retries=0,
                    warn=False,
                ),
                ned_client=DistanceNedClient,
            )

            self.assertEqual(resolver.get_distance("NGC1"), 8.5)
            cached = resolver._load_cache()["NGC1"]

        self.assertEqual(cached["coord"], [10.0, 20.0])
        self.assertEqual(cached["distance"], 8.5)

    def test_explicit_header_coord_fallback(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=False, cache=False),
            ned_client=FailingNedClient,
            simbad_client=FailingNedClient,
        )
        self.assertEqual(resolver.get_coord("NGC1", header=make_wcs_header()), (10.0, 20.0))

    def test_wcs_center_header_is_not_target_coord_and_cache_is_last(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            cache_path.write_text(
                '{"__schema_version__": 3, "NGC1": {"coord": [3.0, 4.0]}}'
            )
            resolver = GalaxyMetadataResolver(
                config=GalaxyMetadataConfig(use_remote=False, cache=True, cache_path=cache_path),
                ned_client=FailingNedClient,
                simbad_client=FailingNedClient,
            )
            self.assertEqual(resolver.get_coord("NGC1", header=make_wcs_header(include_object_coord=False)), (3.0, 4.0))

    def test_image_bounds_reject_remote_coord_and_use_header(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(
                remote_sources=("ned",), cache=False, retries=0, warn=False
            ),
            ned_client=SuccessfulNedClient,
        )

        coord = resolver.get_coord(
            "NGC1",
            header=make_wcs_header(),
            image_shape=(5, 5),
        )

        self.assertEqual(coord, (10.0, 20.0))
        self.assertEqual(resolver.get_coord_source("NGC1"), "header")

    def test_image_bounds_keep_valid_remote_coord_first(self):
        class CenteredNedClient:
            @staticmethod
            def query_object(_):
                return {"RA": [10.0], "DEC": [20.0]}

        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(
                remote_sources=("ned",), cache=False, retries=0, warn=False
            ),
            ned_client=CenteredNedClient,
        )

        coord = resolver.get_coord(
            "NGC1",
            header=make_wcs_header(),
            image_shape=(5, 5),
        )

        self.assertEqual(coord, (10.0, 20.0))
        self.assertEqual(resolver.get_coord_source("NGC1"), "NED")

    def test_same_galaxy_is_validated_independently_for_each_band_wcs(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(
                remote_sources=("ned",), cache=False, retries=0, warn=False
            ),
            ned_client=SuccessfulNedClient,
        )
        first_header = make_wcs_header()
        second_header = make_wcs_header()
        second_header["CRVAL1"] = 30.0
        second_header["RA"] = 30.0

        first = resolver.get_coord("NGC1", header=first_header, image_shape=(5, 5))
        second = resolver.get_coord("NGC1", header=second_header, image_shape=(5, 5))

        self.assertEqual(first, (10.0, 20.0))
        self.assertEqual(second, (30.0, 20.0))

    def test_ned_prefers_numeric_degree_columns_over_sexagesimal(self):
        table = Table()
        table["Lon (Equatorial J2000) in sexagesimal"] = ["01 00 00"]
        table["Lat (Equatorial J2000) in sexagesimal"] = ["+01 00 00"]
        table["Lon (Equatorial J2000)"] = [170.0625] * u.deg
        table["Lat (Equatorial J2000)"] = [12.9905] * u.deg

        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False)
        )
        result = resolver._metadata_from_ned_table(table)

        self.assertEqual(result["coord"], [170.0625, 12.9905])

    def test_simbad_numeric_degree_columns_preserve_ngc3627_coord(self):
        table = Table()
        table["ra"] = [170.0626] * u.deg
        table["dec"] = [12.9915] * u.deg

        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False)
        )
        result = resolver._metadata_from_simbad_table(table)

        self.assertEqual(result["coord"], [170.0626, 12.9915])

    def test_simbad_unitless_numeric_columns_default_to_degrees(self):
        table = Table()
        table["ra"] = [170.0626]
        table["dec"] = [12.9915]

        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False)
        )
        result = resolver._metadata_from_simbad_table(table)

        self.assertEqual(result["coord"], [170.0626, 12.9915])

    def test_simbad_legacy_sexagesimal_columns_remain_supported(self):
        table = Table()
        table["RA"] = ["11 20 15.0"]
        table["DEC"] = ["+12 59 29"]

        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False)
        )
        result = resolver._metadata_from_simbad_table(table)

        self.assertAlmostEqual(result["coord"][0], 170.0625)
        self.assertAlmostEqual(result["coord"][1], 12.991388888888888)

    def test_legacy_cache_drops_only_coord(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            cache_path.write_text(
                '{"NGC1": {"coord": [3.0, 4.0], "redshift": 0.1, "distance": 8.0}}'
            )
            resolver = GalaxyMetadataResolver(
                config=GalaxyMetadataConfig(
                    use_remote=False,
                    cache=True,
                    cache_path=cache_path,
                    warn=False,
                )
            )

        self.assertNotIn("coord", resolver._cache["NGC1"])
        self.assertEqual(resolver.get_redshift("NGC1"), 0.1)
        self.assertEqual(resolver.get_distance("NGC1"), 8.0)

    def test_v2_cache_drops_coord_and_is_saved_as_v3(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "metadata.json"
            cache_path.write_text(
                '{"__schema_version__": 2, "NGC1": '
                '{"coord": [30.939, 12.9915], "redshift": 0.1, "distance": 8.0}}'
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                resolver = GalaxyMetadataResolver(
                    config=GalaxyMetadataConfig(
                        use_remote=False,
                        cache=True,
                        cache_path=cache_path,
                        warn=True,
                    )
                )
            resolver._save_cache()
            saved = cache_path.read_text()

        self.assertNotIn("coord", resolver._cache["NGC1"])
        self.assertEqual(resolver._cache["NGC1"]["redshift"], 0.1)
        self.assertEqual(resolver._cache["NGC1"]["distance"], 8.0)
        self.assertIn('"__schema_version__": 3', saved)
        self.assertNotIn('"coord"', saved)
        self.assertTrue(any("pre-v3 metadata cache" in str(item.message) for item in caught))

    def test_simbad_without_redshift_returns_none(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(remote_sources=("simbad",), cache=False, warn=False),
            simbad_client=RedshiftlessSimbadClient,
        )
        self.assertIsNone(resolver.get_redshift("NGC1"))

    def test_required_coord_raises_when_unavailable(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=False, cache=False),
            ned_client=FailingNedClient,
            simbad_client=FailingNedClient,
        )
        with self.assertRaises(GalaxyMetadataError):
            resolver.get_coord("NGC1", header=make_wcs_header(include_object_coord=False), required=True)


class TestPipelineMetadataSafety(unittest.TestCase):
    def test_catalog_redshift_is_nan_when_remote_fails(self):
        install_optional_dependency_stubs()
        from Spec7DT.utils.pipeline import execute_pipeline

        image_set = SimpleImageSet(make_wcs_header())
        processes = {key: False for key in [
            "background", "psf", "psfconv", "register", "trim", "unit",
            "dered", "mask", "skyinter", "bin", "cutout",
        ]}
        with mock.patch("Spec7DT.utils.metadata.GalaxyMetadataResolver._query_remote_source", return_value={}):
            df = execute_pipeline(
                image_set,
                cat_type="goyangyi",
                processes=processes,
                metadata_config={"use_remote": True, "retries": 0, "cache": False, "warn": False},
            )
        self.assertTrue(df["redshift"].isna().all())

    def test_trim_uses_header_fallback_without_ned(self):
        install_optional_dependency_stubs()
        from Spec7DT.utils.pipeline import execute_pipeline

        image_set = SimpleImageSet(make_wcs_header())
        processes = {key: False for key in [
            "background", "psf", "psfconv", "register", "trim", "unit",
            "dered", "mask", "skyinter", "bin", "cutout",
        ]}
        processes["trim"] = True
        df = execute_pipeline(
            image_set,
            cat_type="goyangyi",
            processes=processes,
            trim_size=(3, 3),
            metadata_config={"use_remote": False, "cache": False, "warn": False},
        )
        self.assertEqual(image_set.data["NGC1"]["OBS"]["B"].shape, (3, 3))
        self.assertTrue(df["redshift"].isna().all())

    def test_unknown_unit_conversion_is_noop_in_best_effort(self):
        install_optional_dependency_stubs()
        from Spec7DT.utils.pipeline import execute_pipeline

        image_set = SimpleImageSet(make_wcs_header())
        processes = {key: False for key in [
            "background", "psf", "psfconv", "register", "trim", "unit",
            "dered", "mask", "skyinter", "bin", "cutout",
        ]}
        processes["unit"] = True
        original = image_set.data["NGC1"]["OBS"]["B"].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            execute_pipeline(
                image_set,
                cat_type="goyangyi",
                processes=processes,
                metadata_config={"use_remote": False, "cache": False, "warn": False},
                filter_config={"unknown_policy": "best_effort"},
            )
        np.testing.assert_array_equal(image_set.data["NGC1"]["OBS"]["B"], original)


class TestPsfFallbackSafety(unittest.TestCase):
    def test_spire_pmw_uses_predefined_psf_without_filter_curve(self):
        from Spec7DT.reduction.PSF import PointSpreadFunction

        stars = PointSpreadFunction.detect_star(
            image=np.ones((5, 5), dtype=np.float32),
            header={},
            threshold_sigma=200,
            galaxy="NGC1",
            observatory="SPIRE",
            band="PMW",
        )
        self.assertIsNotNone(stars)
        self.assertIn("SPIRE_PMW", str(stars))

    def test_invalid_coordinate_skips_detection(self):
        import Spec7DT.reduction.PSF as psf_module
        from Spec7DT.reduction.PSF import PointSpreadFunction

        resolver = GalaxyMetadataResolver(
            metadata={"NGC1": {"coord": (200.0, 20.0)}},
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False),
        )
        with mock.patch.object(PointSpreadFunction.filt_inst, "ensure_filter", side_effect=KeyError), \
                mock.patch.object(PointSpreadFunction, "get_predefined_model", return_value=None), \
                mock.patch.object(psf_module, "DAOStarFinder") as finder:
            stars = PointSpreadFunction.detect_star(
                image=np.ones((5, 5), dtype=np.float32),
                header=make_wcs_header(include_object_coord=False),
                threshold_sigma=200,
                galaxy="NGC1",
                observatory="7DT",
                band="m600",
                metadata_resolver=resolver,
            )

        self.assertIsNone(stars)
        finder.assert_not_called()

    def test_detection_attempts_are_bounded(self):
        import Spec7DT.reduction.PSF as psf_module
        from Spec7DT.reduction.PSF import PointSpreadFunction

        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False)
        )
        image = np.random.default_rng(1).normal(size=(51, 51)).astype(np.float32)
        with mock.patch.object(PointSpreadFunction.filt_inst, "ensure_filter", side_effect=KeyError), \
                mock.patch.object(PointSpreadFunction, "get_predefined_model", return_value=None), \
                mock.patch.object(psf_module, "DAOStarFinder") as finder:
            finder.return_value.return_value = None
            stars = PointSpreadFunction.detect_star(
                image=image,
                header=make_large_wcs_header(),
                threshold_sigma=200,
                galaxy="NGC1",
                observatory="7DT",
                band="m600",
                metadata_resolver=resolver,
            )

        self.assertIsNone(stars)
        self.assertEqual(finder.call_count, 5)

    def test_header_fwhm_prefers_seeing_and_converts_peeing(self):
        from Spec7DT.reduction.PSF import PointSpreadFunction

        header = make_wcs_header()
        header["SEEING"] = 1.7
        header["PEEING"] = 3.0
        self.assertEqual(PointSpreadFunction.header_fwhm(header), 1.7)

        del header["SEEING"]
        self.assertAlmostEqual(
            PointSpreadFunction.header_fwhm(header),
            3.0 * 3.6,
        )

    def test_extract_uses_header_before_direct_measurement(self):
        from Spec7DT.reduction.PSF import PointSpreadFunction
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image_set._psf = {"NGC1": {"7DT": {"m600": ""}}}
        header = make_wcs_header()
        header["SEEING"] = 1.7
        with mock.patch.object(PointSpreadFunction, "get_epsf", return_value=None), \
                mock.patch.object(PointSpreadFunction, "measure_psf_fwhm") as measure:
            PointSpreadFunction.extract(
                np.ones((5, 5), dtype=np.float32),
                header,
                "NGC1",
                "7DT",
                "m600",
                image_set,
            )

        self.assertEqual(image_set.psf["NGC1"]["7DT"]["m600"], 1.7)
        measure.assert_not_called()

    def test_direct_measurement_caps_sources_and_fit_box(self):
        import Spec7DT.reduction.PSF as psf_module
        from Spec7DT.reduction.PSF import PointSpreadFunction

        sources = Table()
        sources["xcentroid"] = np.linspace(20, 80, 100)
        sources["ycentroid"] = np.linspace(20, 80, 100)
        sources["flux"] = np.arange(100, dtype=float)
        with mock.patch.object(psf_module, "sigma_clipped_stats", return_value=(0, 0, 1)), \
                mock.patch.object(psf_module, "DAOStarFinder") as finder, \
                mock.patch.object(PointSpreadFunction, "measure_fwhm_gaussian", return_value=2.0) as fit:
            finder.return_value.return_value = sources
            result = PointSpreadFunction.measure_psf_fwhm(
                np.ones((101, 101), dtype=np.float32),
                make_large_wcs_header(size=101),
            )

        self.assertAlmostEqual(result, 7.2)
        self.assertEqual(fit.call_count, 50)
        self.assertTrue(all(call.kwargs["box_size"] == 15 for call in fit.call_args_list))

    def test_invalid_psf_skips_convolution_without_mutation(self):
        from Spec7DT.reduction.PSF import PointSpreadFunction

        image = np.ones((5, 5), dtype=np.float32)
        error = np.full((5, 5), 0.1, dtype=np.float32)
        image_set = SimpleNamespace(
            psf={"NGC1": {"7DT": {"m600": np.nan}}},
            update_data=mock.Mock(),
            update_error=mock.Mock(),
        )
        PointSpreadFunction.convolution(
            image,
            make_wcs_header(),
            error,
            "NGC1",
            "7DT",
            "m600",
            image_set,
        )

        image_set.update_data.assert_not_called()
        image_set.update_error.assert_not_called()

    def test_one_psf_failure_does_not_block_next_band(self):
        from Spec7DT.reduction.PSF import PointSpreadFunction
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image_set._psf = {"NGC1": {"7DT": {"m600": "", "m650": ""}}}
        no_header_fwhm = make_wcs_header()
        valid_header_fwhm = make_wcs_header()
        valid_header_fwhm["SEEING"] = 2.1

        with mock.patch.object(PointSpreadFunction, "get_epsf", side_effect=RuntimeError("bad stars")), \
                mock.patch.object(PointSpreadFunction, "measure_psf_fwhm", return_value=None):
            PointSpreadFunction.extract(
                np.ones((5, 5)), no_header_fwhm, "NGC1", "7DT", "m600", image_set
            )
            PointSpreadFunction.extract(
                np.ones((5, 5)), valid_header_fwhm, "NGC1", "7DT", "m650", image_set
            )

        self.assertTrue(np.isnan(image_set.psf["NGC1"]["7DT"]["m600"]))
        self.assertEqual(image_set.psf["NGC1"]["7DT"]["m650"], 2.1)

    def test_masking_skips_image_when_no_valid_psf_exists(self):
        from Spec7DT.manipulation.mask import Masking

        image_set = SimpleNamespace(
            psf={"NGC1": {"7DT": {"m600": np.nan}}},
            update_data=mock.Mock(),
            update_error=mock.Mock(),
        )
        with mock.patch.object(Masking, "make_mask") as make_mask:
            Masking.adapt_mask(
                image_data=np.ones((5, 5), dtype=np.float32),
                header=make_wcs_header(),
                error_data=np.ones((5, 5), dtype=np.float32),
                galaxy_name="NGC1",
                observatory="7DT",
                band="m600",
                image_set=image_set,
                manual=None,
                gaia_mask=None,
            )

        make_mask.assert_not_called()
        image_set.update_data.assert_not_called()
        image_set.update_error.assert_not_called()


class TestDuplicateImageSafety(unittest.TestCase):
    def test_add_image_reports_both_paths_for_same_key(self):
        from Spec7DT.utils.file_handler import DuplicateImageError, GalaxyImageSet

        with tempfile.TemporaryDirectory() as tmpdir:
            first = Path(tmpdir) / "first" / "NGC1-SDSS-g.fits"
            second = Path(tmpdir) / "second" / "NGC1-SDSS-g.fits"
            first.parent.mkdir()
            second.parent.mkdir()
            write_test_fits(first)
            write_test_fits(second)
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_set.add_image(first)
                with self.assertRaises(DuplicateImageError) as caught:
                    image_set.add_image(second)

        message = str(caught.exception)
        self.assertIn(str(first), message)
        self.assertIn(str(second), message)
        self.assertIn("NGC1/SDSS/g", message)

    def test_query_all_reports_every_duplicate_key(self):
        from Spec7DT.utils.file_handler import DuplicateImageError, GalaxyImageSet, ImageQuery

        with tempfile.TemporaryDirectory() as tmpdir:
            for dirname in ("first", "second"):
                directory = Path(tmpdir) / dirname
                directory.mkdir()
                write_test_fits(directory / "NGC1-SDSS-g.fits")
                write_test_fits(directory / "NGC2-SDSS-r.fits")

            pattern = str(Path(tmpdir) / "*" / "*.fits")
            with mock.patch.object(GalaxyImageSet, "_ensure_filter_for_image"), \
                    warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with self.assertRaises(DuplicateImageError) as caught:
                    ImageQuery.queryAllImages(pattern)

        self.assertEqual(
            set(caught.exception.collisions),
            {("NGC1", "SDSS", "g"), ("NGC2", "SDSS", "r")},
        )
        self.assertEqual(len(caught.exception.collisions[("NGC1", "SDSS", "g")]), 2)
        self.assertEqual(len(caught.exception.collisions[("NGC2", "SDSS", "r")]), 2)

    def test_append_and_merge_reject_duplicates_before_mutation(self):
        from Spec7DT.utils.file_handler import DuplicateImageError, GalaxyImageSet

        with tempfile.TemporaryDirectory() as tmpdir:
            first = Path(tmpdir) / "first" / "NGC1-SDSS-g.fits"
            second = Path(tmpdir) / "second" / "NGC1-SDSS-g.fits"
            first.parent.mkdir()
            second.parent.mkdir()
            write_test_fits(first)
            write_test_fits(second)
            left = GalaxyImageSet(auto_ensure_filters=False)
            right = GalaxyImageSet(auto_ensure_filters=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                left.add_image(first)
                right.add_image(second)

            with self.assertRaises(DuplicateImageError):
                left.append(right)
            self.assertEqual(left.files["NGC1"]["SDSS"]["g"], str(first))
            with self.assertRaises(DuplicateImageError):
                left.merge(right)

    def test_distinct_galaxy_observatory_band_keys_merge(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = [
                Path(tmpdir) / "NGC1-SDSS-g.fits",
                Path(tmpdir) / "NGC1-SDSS-r.fits",
                Path(tmpdir) / "NGC2-SDSS-g.fits",
            ]
            for path in paths:
                write_test_fits(path)
            left = GalaxyImageSet(auto_ensure_filters=False)
            right = GalaxyImageSet(auto_ensure_filters=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                left.add_image(paths[0])
                right.add_image(paths[1])
                right.add_image(paths[2])

            merged = left.merge(right)

        self.assertEqual(set(merged.data["NGC1"]["SDSS"]), {"g", "r"})
        self.assertIn("g", merged.data["NGC2"]["SDSS"])


class TestManualMaskDataFrame(unittest.TestCase):
    @staticmethod
    def catalog_row(header, x, y, galaxy="NGC1", radius=3.6, **extra):
        ra, dec = WCS(header).all_pix2world(x, y, 0)
        row = {
            "_RAJ2000": float(ra),
            "_DEJ2000": float(dec),
            "radius": radius,
            "matched_galaxy": galaxy,
        }
        row.update(extra)
        return row

    def test_prepare_rejects_legacy_dict_and_missing_columns(self):
        from Spec7DT.manipulation.mask import Masking

        with self.assertRaisesRegex(TypeError, "pandas.DataFrame"):
            Masking.prepare_manual_mask({"coord": [(10.0, 20.0)], "radius": [3.6]})

        with self.assertRaisesRegex(ValueError, "matched_galaxy"):
            Masking.prepare_manual_mask(pd.DataFrame({
                "_RAJ2000": [10.0],
                "_DEJ2000": [20.0],
                "radius": [3.6],
            }))

    def test_pipeline_rejects_legacy_dict_before_expensive_setup(self):
        from Spec7DT.utils import pipeline as pipeline_module

        image_set = StepOrderImageSet(make_wcs_header())
        with mock.patch.object(pipeline_module.Filters, "ensure_filters_for_image_set") as ensure:
            with self.assertRaisesRegex(TypeError, "legacy"):
                pipeline_module.execute_pipeline(
                    image_set,
                    cat_type="goyangyi",
                    manual_mask={"coord": [(10.0, 20.0)], "radius": [3.6]},
                )
        ensure.assert_not_called()

    def test_prepare_skips_invalid_rows_without_mutating_caller(self):
        from Spec7DT.manipulation.mask import Masking

        catalog = pd.DataFrame([
            {"_RAJ2000": 10.0, "_DEJ2000": 20.0, "radius": 3.6,
             "matched_galaxy": " NGC1 ", "PM": 1.0, "Gmag": 5.0},
            {"_RAJ2000": np.nan, "_DEJ2000": 20.0, "radius": 3.6,
             "matched_galaxy": "NGC1", "PM": 2.0},
            {"_RAJ2000": 400.0, "_DEJ2000": 20.0, "radius": 3.6,
             "matched_galaxy": "NGC1", "PM": 3.0},
            {"_RAJ2000": 10.0, "_DEJ2000": 20.0, "radius": 0.0,
             "matched_galaxy": "NGC1", "PM": 4.0},
            {"_RAJ2000": 10.0, "_DEJ2000": 20.0, "radius": 3.6,
             "matched_galaxy": " ", "PM": 5.0},
            {"_RAJ2000": 10.0, "_DEJ2000": 20.0, "radius": np.inf,
             "matched_galaxy": "NGC1", "PM": 6.0},
            {"_RAJ2000": 10.0, "_DEJ2000": 20.0, "radius": -1.0,
             "matched_galaxy": "NGC1", "PM": 7.0},
        ], index=[10, 20, 30, 40, 50, 60, 70])
        original = catalog.copy(deep=True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prepared = Masking.prepare_manual_mask(catalog)

        pd.testing.assert_frame_equal(catalog, original)
        self.assertEqual(prepared.index.tolist(), [10])
        self.assertEqual(prepared.iloc[0]["matched_galaxy"], "NGC1")
        self.assertEqual(prepared.iloc[0]["PM"], 1.0)
        self.assertEqual(prepared.iloc[0]["radius"], 3.6)
        self.assertEqual(len(caught), 1)
        message = str(caught[0].message)
        self.assertIn("skipped 6 invalid row", message)
        self.assertIn("nonfinite_coordinates=1", message)
        self.assertIn("out_of_range_coordinates=1", message)
        self.assertIn("invalid_radius=3", message)
        self.assertIn("invalid_galaxy=1", message)

    def test_ic5332_whitespace_and_case_are_normalized_for_matching(self):
        from Spec7DT.manipulation.mask import Masking

        header = make_wcs_header()
        catalog = pd.DataFrame([
            self.catalog_row(header, 2, 2, galaxy="IC5332 "),
            self.catalog_row(header, 4, 4, galaxy="NGC2"),
        ])

        mask = Masking.manual_mask(
            Masking,
            np.zeros((5, 5), dtype=float),
            header,
            2.0,
            catalog,
            "ic5332",
            observatory="OBS",
            band="B",
        )

        self.assertTrue(mask.dtype == bool)
        self.assertTrue(mask[2, 2])
        self.assertFalse(mask[4, 4])

    def test_projection_failures_and_nonoverlapping_sources_warn_once(self):
        from Spec7DT.manipulation.mask import Masking

        class FakeWCS:
            def all_world2pix(self, ra, dec, origin):
                del dec, origin
                return {
                    1.0: (2.0, 2.0),
                    2.0: (np.nan, np.nan),
                    3.0: (20.0, 20.0),
                    4.0: (-0.25, 2.0),
                }[float(ra)]

        catalog = pd.DataFrame({
            "_RAJ2000": [1.0, 2.0, 3.0, 4.0],
            "_DEJ2000": [20.0] * 4,
            "radius": [3.6] * 4,
            "matched_galaxy": ["NGC1"] * 4,
        })
        with mock.patch("Spec7DT.manipulation.mask.WCS", return_value=FakeWCS()):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                mask = Masking.manual_mask(
                    Masking,
                    np.zeros((5, 5), dtype=float),
                    make_wcs_header(),
                    2.0,
                    catalog,
                    "NGC1",
                    observatory="OBS",
                    band="B",
                )

        self.assertTrue(mask[2, 2])
        self.assertTrue(mask[2, 0])
        self.assertEqual(len(caught), 1)
        message = str(caught[0].message)
        self.assertIn("NGC1/OBS/B", message)
        self.assertIn("selected=4", message)
        self.assertIn("applied=2", message)
        self.assertIn("invalid_projection=1", message)
        self.assertIn("outside_image=1", message)

    def test_missing_galaxy_returns_empty_mask_without_constructing_wcs(self):
        from Spec7DT.manipulation.mask import Masking

        catalog = pd.DataFrame({
            "_RAJ2000": [10.0],
            "_DEJ2000": [20.0],
            "radius": [3.6],
            "matched_galaxy": ["NGC2"],
        })
        with mock.patch("Spec7DT.manipulation.mask.WCS") as wcs:
            mask = Masking.manual_mask(
                Masking,
                np.zeros((5, 5), dtype=float),
                {},
                2.0,
                catalog,
                "NGC1",
            )

        self.assertFalse(mask.any())
        wcs.assert_not_called()

    def test_similar_but_distinct_galaxy_names_are_not_fuzzy_matched(self):
        from Spec7DT.manipulation.mask import Masking

        catalog = pd.DataFrame({
            "_RAJ2000": [10.0],
            "_DEJ2000": [20.0],
            "radius": [3.6],
            "matched_galaxy": ["NGC0628"],
        })
        selected = Masking.manual_sources_for_galaxy(catalog, "NGC628")
        self.assertTrue(selected.empty)

    def test_invalid_wcs_and_pixel_scale_report_target(self):
        from Spec7DT.manipulation.mask import Masking

        catalog = pd.DataFrame({
            "_RAJ2000": [10.0],
            "_DEJ2000": [20.0],
            "radius": [3.6],
            "matched_galaxy": ["NGC1"],
        })
        with mock.patch("Spec7DT.manipulation.mask.WCS", side_effect=RuntimeError("bad WCS")):
            with self.assertRaisesRegex(ValueError, "NGC1/OBS/B"):
                Masking.manual_mask(
                    Masking, np.zeros((5, 5)), make_wcs_header(), 2.0, catalog,
                    "NGC1", observatory="OBS", band="B",
                )

        zero_scale_header = make_wcs_header()
        zero_scale_header["CDELT1"] = 0.0
        with self.assertRaisesRegex(ValueError, "NGC1/OBS/B"):
            Masking.manual_mask(
                Masking, np.zeros((5, 5)), zero_scale_header, 2.0, catalog,
                "NGC1", observatory="OBS", band="B",
            )

    def test_same_catalog_uses_each_band_wcs_independently(self):
        from Spec7DT.manipulation.mask import Masking

        first_header = make_wcs_header()
        second_header = make_wcs_header()
        second_header["CRVAL1"] = 11.0
        catalog = pd.DataFrame([self.catalog_row(first_header, 2, 2)])

        first = Masking.manual_mask(
            Masking, np.zeros((5, 5)), first_header, 2.0, catalog, "NGC1", band="B1"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            second = Masking.manual_mask(
                Masking, np.zeros((5, 5)), second_header, 2.0, catalog, "NGC1", band="B2"
            )

        self.assertTrue(first[2, 2])
        self.assertFalse(second.any())


class TestGaiaSourceMasking(unittest.TestCase):
    def setUp(self):
        self.resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False)
        )

    def test_local_gaia_catalog_masks_detected_foreground_source(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_mask_test_image()
        mask, masked, _ = Masking.make_mask(
            Masking,
            image,
            header,
            "NGC1",
            2.0,
            manual=None,
            gaia_mask={"query": False, "catalog": make_gaia_catalog(), "protect_galaxy_disk": False},
            metadata_resolver=self.resolver,
        )

        self.assertTrue(mask[2, 2])
        self.assertTrue(np.isnan(masked[2, 2]))

    def test_debug_plot_receives_masked_radius_and_foreground_rejection(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_mask_test_image()
        catalog = pd.concat(
            [
                make_gaia_catalog(),
                make_gaia_catalog_for_pixel(header, 1, 1, QSO=1),
            ],
            ignore_index=True,
        )
        image_set = SimpleImageSet(header)
        image_set.psf = {"NGC1": {"max": 7.2}}

        with mock.patch.object(Masking, "plot_mask_debug") as debug_plot:
            Masking.adapt_mask(
                image,
                header,
                np.zeros_like(image),
                "NGC1",
                "OBS",
                "B",
                image_set,
                manual=None,
                gaia_mask={
                    "query": False,
                    "catalog": catalog,
                    "protect_galaxy_disk": False,
                    "debug_plot": True,
                },
                metadata_resolver=self.resolver,
            )

        debug_plot.assert_called_once()
        debug_sources = debug_plot.call_args.args[2]
        self.assertEqual(len(debug_sources["masked"]), 1)
        self.assertEqual(len(debug_sources["rejected"]), 1)
        self.assertTrue(np.allclose(debug_sources["masked"][0][:2], (2.0, 2.0)))
        self.assertGreater(debug_sources["masked"][0][2], 0.0)
        self.assertTrue(np.allclose(debug_sources["rejected"][0], (1.0, 1.0)))

    def test_debug_plot_draws_markers_on_both_images(self):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        from Spec7DT.manipulation.mask import Masking

        debug_sources = {
            "masked": [(2.0, 2.0, 1.5)],
            "rejected": [(1.0, 3.0)],
        }
        plt.close("all")
        try:
            with mock.patch.object(plt, "show") as show:
                Masking.plot_mask_debug(
                    np.zeros((5, 5), dtype=bool),
                    np.ones((5, 5), dtype=float),
                    debug_sources,
                )

            self.assertEqual(show.call_count, 2)
            figures = [plt.figure(number) for number in plt.get_fignums()]
            self.assertEqual(len(figures), 2)
            for figure in figures:
                ax = figure.axes[0]
                self.assertEqual(ax.images[0].origin, "lower")
                circles = [patch for patch in ax.patches if isinstance(patch, Circle)]
                self.assertEqual(len(circles), 1)
                self.assertTrue(np.allclose(circles[0].center, (2.0, 2.0)))
                self.assertAlmostEqual(circles[0].radius, 1.5)
                offsets = [np.asarray(collection.get_offsets()) for collection in ax.collections]
                self.assertTrue(any(np.allclose(offset, [[2.0, 2.0]]) for offset in offsets))
                self.assertTrue(any(np.allclose(offset, [[1.0, 3.0]]) for offset in offsets))
                self.assertIsNotNone(ax.get_legend())
        finally:
            plt.close("all")

    def test_reference_selection_uses_highest_matched_star_snr(self):
        from Spec7DT.manipulation.mask import Masking

        image_set, catalog = make_reference_mask_inputs()
        config = Masking._gaia_config({
            "query": False,
            "catalog": catalog,
            "protect_galaxy_disk": False,
            "reference_min_matches": 3,
            "warn": False,
        })

        reference = Masking.build_gaia_reference(image_set, "NGC1", config)

        self.assertEqual(reference["status"], "ready")
        self.assertEqual(reference["band"], "m700")
        self.assertEqual(len(reference["matched_sources"]), 4)
        scores = {item["band"]: item["snr_score"] for item in reference["candidate_summaries"]}
        self.assertGreater(scores["m700"], scores["m500"])

    def test_reference_selection_uses_600nm_when_errors_are_unavailable(self):
        from Spec7DT.manipulation.mask import Masking

        image_set, catalog = make_reference_mask_inputs(
            bands=("m500", "m600", "m700"),
            errors=(0.0, 0.0, 0.0),
        )
        config = Masking._gaia_config({
            "query": False,
            "catalog": catalog,
            "protect_galaxy_disk": False,
            "warn": False,
        })

        reference = Masking.build_gaia_reference(image_set, "NGC1", config)

        self.assertEqual(reference["status"], "ready")
        self.assertEqual(reference["band"], "m600")
        self.assertEqual(reference["reason"], "closest wavelength fallback")

    def test_reference_error_validation_rejects_zero_shape_and_sparse_maps(self):
        from Spec7DT.manipulation.mask import Masking

        image = np.ones((10, 10), dtype=float)
        config = Masking._gaia_config({"reference_min_error_fraction": 0.5})
        self.assertFalse(Masking.valid_reference_error(image, np.zeros_like(image), config)[0])
        self.assertFalse(Masking.valid_reference_error(image, np.ones((5, 5)), config)[0])
        sparse = np.zeros_like(image)
        sparse[:4] = 1.0
        self.assertFalse(Masking.valid_reference_error(image, sparse, config)[0])
        sparse[:5] = 1.0
        self.assertTrue(Masking.valid_reference_error(image, sparse, config)[0])

    def test_reference_matching_is_one_to_one(self):
        from Spec7DT.manipulation.mask import Masking

        header = make_large_wcs_header(size=51)
        source = Masking.normalize_gaia_catalog(Masking, make_gaia_catalog())[0]
        detections = [
            {"x": 25.0, "y": 25.0, "ra": 10.0, "dec": 20.0, "snr": 20.0},
            {"x": 25.1, "y": 25.0, "ra": 10.00001, "dec": 20.0, "snr": 15.0},
        ]
        matches, radius = Masking.match_reference_sources(
            detections,
            [source],
            header,
            psf_arcsec=2.0,
            gaia_config=Masking._gaia_config({}),
        )

        self.assertEqual(radius, 1.0)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["x"], 25.0)

    def test_hybrid_unmatched_gaia_keeps_significant_or_bright_sources(self):
        from Spec7DT.manipulation.mask import Masking

        header = make_large_wcs_header(size=51)
        catalogs = pd.concat([
            make_gaia_catalog_for_pixel(header, 10, 10, Plx=1.0, e_Plx=0.1, Gmag=19.0),
            make_gaia_catalog_for_pixel(header, 20, 20, Plx=0.0, e_Plx=1.0, PM=0.0, e_PM=1.0, Gmag=14.0),
            make_gaia_catalog_for_pixel(header, 30, 30, Plx=0.0, e_Plx=1.0, PM=0.0, e_PM=1.0, Gmag=19.0),
            make_gaia_catalog_for_pixel(header, 40, 40, QSO=1, Gmag=10.0),
        ], ignore_index=True)
        sources = Masking.normalize_gaia_catalog(Masking, catalogs)

        records = Masking.unmatched_gaia_records(
            sources,
            matched_indices=set(),
            header=header,
            gaia_config=Masking._gaia_config({}),
        )

        self.assertEqual(len(records), 2)
        self.assertEqual({record["gaia_index"] for record in records}, {0, 1})

    def test_reference_sources_respect_optional_maximum_wavelength(self):
        from Spec7DT.manipulation.mask import Masking

        image_set, _ = make_reference_mask_inputs()
        reference = {"status": "ready", "mask_sources": [{"kind": "matched"}]}
        config = Masking._gaia_config({"mask_max_wavelength_angstrom": 6000.0})

        short_sources = Masking.reference_sources_for_target(
            image_set, "NGC1", "7DT", "m500", config, reference,
        )
        long_sources = Masking.reference_sources_for_target(
            image_set, "NGC1", "7DT", "m700", config, reference,
        )

        self.assertEqual(len(short_sources), 1)
        self.assertEqual(long_sources, [])

    def test_prepare_reference_is_cached_once_per_galaxy(self):
        from Spec7DT.manipulation.mask import Masking

        image_set, _ = make_reference_mask_inputs()
        config = Masking._gaia_config({"query": False, "warn": False})
        prepared = {"status": "ready", "mask_sources": []}
        with mock.patch.object(Masking, "build_gaia_reference", return_value=prepared) as build:
            for band in ("m500", "m700"):
                Masking.prepare_gaia_reference(
                    image_data=image_set.data["NGC1"]["7DT"][band],
                    header=image_set.header["NGC1"]["7DT"][band],
                    error_data=image_set.error["NGC1"]["7DT"][band],
                    galaxy_name="NGC1",
                    observatory="7DT",
                    band=band,
                    image_set=image_set,
                    gaia_mask=config,
                    metadata_resolver=self.resolver,
                )

        build.assert_called_once()

    def test_auto_reference_mode_falls_back_to_legacy_without_optical_image(self):
        from Spec7DT.manipulation.mask import Masking

        image_set, _ = make_reference_mask_inputs()
        config = Masking._gaia_config({"query": False, "warn": False})
        with mock.patch.object(Masking, "reference_candidates", return_value=[]):
            result = Masking.prepare_gaia_reference(
                image_data=image_set.data["NGC1"]["7DT"]["m500"],
                header=image_set.header["NGC1"]["7DT"]["m500"],
                error_data=image_set.error["NGC1"]["7DT"]["m500"],
                galaxy_name="NGC1",
                observatory="7DT",
                band="m500",
                image_set=image_set,
                gaia_mask=config,
                metadata_resolver=self.resolver,
            )

        self.assertEqual(result["status"], "legacy")
        self.assertIn("no optical", result["reason"])

    def test_gaia_position_is_propagated_to_observation_epoch(self):
        from Spec7DT.manipulation.mask import Masking

        header = make_large_wcs_header(size=51)
        header["DATE-OBS"] = "2026-01-01"
        source = {
            "ra": 10.0,
            "dec": 20.0,
            "ref_epoch": 2016.0,
            "pmra": 1000.0,
            "pmdec": 0.0,
        }
        original = SkyCoord(10.0, 20.0, unit="deg")

        propagated = Masking.source_skycoord(source, header=header)

        self.assertGreater(propagated.separation(original).arcsec, 9.0)
        self.assertLess(propagated.separation(original).arcsec, 11.0)

    def test_reference_radius_is_transferred_in_angular_units(self):
        from Spec7DT.manipulation.mask import Masking

        size = 31
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [16, 16]
        wcs.wcs.cdelt = np.array([-2.0 / 3600.0, 2.0 / 3600.0])
        wcs.wcs.crval = [10.0, 20.0]
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        header = wcs.to_header()
        image = np.zeros((size, size), dtype=float)
        source = Masking.normalize_gaia_catalog(Masking, make_gaia_catalog())[0]
        records = [{
            "kind": "matched",
            "gaia_index": 0,
            "source": source,
            "ra": 10.0,
            "dec": 20.0,
            "reference_radius_arcsec": 6.0,
        }]
        debug_sources = {"masked": [], "rejected": []}

        mask = Masking.gaia_source_mask(
            Masking,
            image,
            header,
            2.0,
            Masking._gaia_config({"query": False, "protect_galaxy_disk": False}),
            debug_sources=debug_sources,
            reference_sources=records,
        )

        self.assertTrue(mask[15, 15])
        self.assertEqual(len(debug_sources["masked"]), 1)
        self.assertAlmostEqual(debug_sources["masked"][0][2], 3.0)

    def test_wavelength_limit_skips_only_gaia_component(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_mask_test_image(amplitude=0.0)
        zero_mask = np.zeros_like(image, dtype=bool)
        manual = pd.DataFrame({
            "_RAJ2000": [10.0],
            "_DEJ2000": [20.0],
            "radius": [3.6],
            "matched_galaxy": ["NGC1"],
        })
        with mock.patch.object(
            Masking,
            "py2dmask",
            return_value=(zero_mask, image.copy(), np.zeros_like(image)),
        ), mock.patch.object(Masking, "gaia_source_mask", wraps=Masking.gaia_source_mask) as gaia_mask:
            mask, _, _ = Masking.make_mask(
                Masking,
                image,
                header,
                "NGC1",
                2.0,
                manual=manual,
                gaia_mask=Masking._gaia_config({"query": False}),
                metadata_resolver=self.resolver,
                reference_sources=[],
            )

        self.assertTrue(mask[2, 2])
        self.assertEqual(gaia_mask.call_args.kwargs["reference_sources"], [])

    def test_gaia_query_failure_falls_back_to_local_catalog(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_mask_test_image()
        with mock.patch.object(Masking, "query_gaia_catalog", side_effect=RuntimeError("remote down")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mask, masked, _ = Masking.make_mask(
                    Masking,
                    image,
                    header,
                    "NGC1",
                    2.0,
                    manual=None,
                    gaia_mask={"local_catalog": make_gaia_catalog(), "protect_galaxy_disk": False},
                    metadata_resolver=self.resolver,
                )

        self.assertTrue(mask[2, 2])
        self.assertTrue(np.isnan(masked[2, 2]))

    def test_qso_and_galaxy_flags_are_excluded(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_mask_test_image()
        for catalog in [make_gaia_catalog(QSO=1), make_gaia_catalog(Gal=1)]:
            mask, masked, _ = Masking.make_mask(
                Masking,
                image,
                header,
                "NGC1",
                2.0,
                manual=None,
                gaia_mask={"query": False, "catalog": catalog, "protect_galaxy_disk": False},
                metadata_resolver=self.resolver,
            )
            self.assertFalse(mask[2, 2])
            self.assertFalse(np.isnan(masked[2, 2]))

    def test_undetected_gaia_source_is_not_masked(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_mask_test_image(amplitude=0.0)
        mask, masked, _ = Masking.make_mask(
            Masking,
            image,
            header,
            "NGC1",
            2.0,
            manual=None,
            gaia_mask={
                "query": False,
                "catalog": make_gaia_catalog(),
                "protect_galaxy_disk": False,
                "mask_all_gaia_outside_disk": False,
            },
            metadata_resolver=self.resolver,
        )

        self.assertEqual(int(mask.sum()), 0)
        self.assertFalse(np.isnan(masked).any())

    def test_bright_sources_get_at_least_as_large_a_mask(self):
        from Spec7DT.manipulation.mask import Masking

        faint_image, header = make_mask_test_image(amplitude=10.0)
        bright_image, _ = make_mask_test_image(amplitude=1000.0)
        catalog = make_gaia_catalog()

        faint_mask, _, _ = Masking.make_mask(
            Masking,
            faint_image,
            header,
            "NGC1",
            2.0,
            manual=None,
            gaia_mask={"query": False, "catalog": catalog, "protect_galaxy_disk": False},
            metadata_resolver=self.resolver,
        )
        bright_mask, _, _ = Masking.make_mask(
            Masking,
            bright_image,
            header,
            "NGC1",
            2.0,
            manual=None,
            gaia_mask={"query": False, "catalog": catalog, "protect_galaxy_disk": False},
            metadata_resolver=self.resolver,
        )

        self.assertGreaterEqual(int(bright_mask.sum()), int(faint_mask.sum()))

    def test_edge_gaia_source_is_masked_across_full_image(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image(star_xy=(1, 1), amplitude=120.0)
        catalog = make_gaia_catalog_for_pixel(header, 1, 1)
        mask = Masking.gaia_source_mask(
            Masking,
            image,
            header,
            2.0,
            Masking._gaia_config({"query": False, "catalog": catalog}),
        )

        self.assertTrue(mask[1, 1])

    def test_segmentation_protects_fragmented_bulge_labels(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_fragmented_bulge_image()
        geometry = {"x0": 25.0, "y0": 25.0, "a": 13.0, "b": 6.0, "theta": 0.0}
        with mock.patch.object(Masking, "galaxy_segmentation_geometry", return_value=geometry):
            mask, _, _ = Masking.py2dmask(
                Masking,
                image,
                header,
                "NGC1",
                2.0,
                mask_config=Masking._gaia_config({"query": False}),
                metadata_resolver=self.resolver,
            )

        self.assertFalse(mask[24, 20])
        self.assertFalse(mask[26, 32])
        self.assertTrue(mask[8, 8])

    def test_segmentation_protection_can_be_disabled(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_fragmented_bulge_image()
        mask, _, _ = Masking.py2dmask(
            Masking,
            image,
            header,
            "NGC1",
            2.0,
            mask_config=Masking._gaia_config({
                "query": False,
                "protect_galaxy_segmentation": False,
            }),
            metadata_resolver=self.resolver,
        )

        self.assertTrue(mask[24, 20])

    def test_outside_disk_fallback_masks_undetected_edge_source(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image(star_xy=(1, 1), amplitude=0.0)
        catalog = make_gaia_catalog_for_pixel(header, 1, 1)
        mask = Masking.gaia_source_mask(
            Masking,
            image,
            header,
            2.0,
            Masking._gaia_config({"query": False, "catalog": catalog}),
        )

        self.assertTrue(mask[1, 1])

    def test_outside_disk_radius_failure_uses_fallback(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image(star_xy=(5, 25), amplitude=0.0)
        catalog = make_gaia_catalog_for_pixel(header, 5, 25)
        with mock.patch.object(Masking, "estimate_gaia_mask_radius", return_value=None):
            mask = Masking.gaia_source_mask(
                Masking,
                image,
                header,
                2.0,
                Masking._gaia_config({"query": False, "catalog": catalog}),
            )

        self.assertTrue(mask[25, 5])

    def test_mask_all_gaia_outside_disk_false_skips_radius_failure(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image(star_xy=(5, 25), amplitude=0.0)
        catalog = make_gaia_catalog_for_pixel(header, 5, 25)
        debug_sources = {"masked": [], "rejected": []}
        with mock.patch.object(Masking, "estimate_gaia_mask_radius", return_value=None):
            mask = Masking.gaia_source_mask(
                Masking,
                image,
                header,
                2.0,
                Masking._gaia_config({
                    "query": False,
                    "catalog": catalog,
                    "mask_all_gaia_outside_disk": False,
                }),
                debug_sources=debug_sources,
            )

        self.assertFalse(mask[25, 5])
        self.assertEqual(debug_sources["masked"], [])
        self.assertEqual(len(debug_sources["rejected"]), 1)
        self.assertTrue(np.allclose(debug_sources["rejected"][0], (5.0, 25.0)))

    def test_disk_gaia_source_is_protected_by_default(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image(star_xy=(25, 25), amplitude=15.0)
        catalog = make_gaia_catalog_for_pixel(header, 25, 25)
        debug_sources = {"masked": [], "rejected": []}
        mask = Masking.gaia_source_mask(
            Masking,
            image,
            header,
            2.0,
            Masking._gaia_config({"query": False, "catalog": catalog}),
            debug_sources=debug_sources,
        )

        self.assertFalse(mask[25, 25])
        self.assertEqual(debug_sources["masked"], [])
        self.assertEqual(len(debug_sources["rejected"]), 1)
        self.assertTrue(np.allclose(debug_sources["rejected"][0], (25.0, 25.0)))

    def test_disk_bright_gaia_source_uses_capped_mask(self):
        from Spec7DT.manipulation.mask import Masking

        disk_image, header = make_disk_mask_test_image(star_xy=(25, 25), amplitude=1000.0)
        edge_image, _ = make_disk_mask_test_image(star_xy=(5, 25), amplitude=1000.0)
        disk_catalog = make_gaia_catalog_for_pixel(header, 25, 25)
        edge_catalog = make_gaia_catalog_for_pixel(header, 5, 25)

        disk_mask = Masking.gaia_source_mask(
            Masking,
            disk_image,
            header,
            2.0,
            Masking._gaia_config({"query": False, "catalog": disk_catalog}),
        )
        edge_mask = Masking.gaia_source_mask(
            Masking,
            edge_image,
            header,
            2.0,
            Masking._gaia_config({"query": False, "catalog": edge_catalog}),
        )

        self.assertTrue(disk_mask[25, 25])
        self.assertTrue(edge_mask[25, 5])
        self.assertLessEqual(int(disk_mask.sum()), 120)

    def test_disk_bright_gaia_source_radius_is_wider_than_old_minimal_cap(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image(star_xy=(25, 25), amplitude=1000.0)
        catalog = make_gaia_catalog_for_pixel(header, 25, 25)
        conservative_mask = Masking.gaia_source_mask(
            Masking,
            image,
            header,
            2.0,
            Masking._gaia_config({
                "query": False,
                "catalog": catalog,
                "on_disk_max_radius_fwhm": 1.5,
                "on_disk_bright_radius_boost": 1.0,
                "on_disk_floor_consecutive": 1,
            }),
        )
        wider_mask = Masking.gaia_source_mask(
            Masking,
            image,
            header,
            2.0,
            Masking._gaia_config({"query": False, "catalog": catalog}),
        )

        self.assertGreater(int(wider_mask.sum()), int(conservative_mask.sum()))

    def test_protect_galaxy_disk_false_masks_disk_source(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image(star_xy=(25, 25), amplitude=30.0)
        catalog = make_gaia_catalog_for_pixel(header, 25, 25)
        mask = Masking.gaia_source_mask(
            Masking,
            image,
            header,
            2.0,
            Masking._gaia_config({
                "query": False,
                "catalog": catalog,
                "protect_galaxy_disk": False,
            }),
        )

        self.assertTrue(mask[25, 25])

    def test_disk_segmentation_failure_falls_back_to_gaia_mask(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image(star_xy=(25, 25), amplitude=100.0)
        catalog = make_gaia_catalog_for_pixel(header, 25, 25)
        with mock.patch(
            "Spec7DT.manipulation.mask.useful_functions.get_galaxy_radius",
            side_effect=RuntimeError("no disk"),
        ), mock.patch.object(
            Masking,
            "segmented_galaxy_disk_geometry",
            side_effect=RuntimeError("no fallback disk"),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                mask = Masking.gaia_source_mask(
                    Masking,
                    image,
                    header,
                    2.0,
                    Masking._gaia_config({"query": False, "catalog": catalog}),
                )

        self.assertTrue(mask[25, 25])
        self.assertTrue(any("disk protection skipped" in str(item.message) for item in caught))

    def test_query_radius_margin_changes_image_sky_region(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_disk_mask_test_image()
        _, base_radius = Masking.image_sky_region(
            Masking,
            image,
            header,
            {"query_radius_margin": 1.0},
        )
        _, wide_radius = Masking.image_sky_region(
            Masking,
            image,
            header,
            {"query_radius_margin": 2.0},
        )

        self.assertAlmostEqual(wide_radius.to_value("deg") / base_radius.to_value("deg"), 2.0)

    def test_gaia_query_temporarily_removes_row_limit(self):
        from Spec7DT.manipulation.mask import Masking

        try:
            from astroquery.gaia import Gaia
        except Exception as exc:
            self.skipTest(f"astroquery.gaia unavailable: {exc}")

        image, header = make_disk_mask_test_image()
        original_row_limit = getattr(Gaia, "ROW_LIMIT", None)
        observed_limits = []

        class FakeJob:
            @staticmethod
            def get_results():
                return make_gaia_catalog()

        def fake_cone_search_async(*_, **__):
            observed_limits.append(Gaia.ROW_LIMIT)
            return FakeJob()

        try:
            Gaia.ROW_LIMIT = 50
            with mock.patch.object(Gaia, "cone_search_async", side_effect=fake_cone_search_async):
                result = Masking.query_gaia_catalog(
                    Masking,
                    image,
                    header,
                    Masking._gaia_config({"gaia_row_limit": -1}),
                )
        finally:
            Gaia.ROW_LIMIT = original_row_limit

        self.assertEqual(observed_limits, [-1])
        self.assertEqual(Gaia.ROW_LIMIT, original_row_limit)
        self.assertEqual(len(result), 1)

    def test_debug_reports_mask_component_counts(self):
        from Spec7DT.manipulation.mask import Masking

        image, header = make_fragmented_bulge_image()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Masking.make_mask(
                Masking,
                image,
                header,
                "NGC1",
                2.0,
                manual=None,
                gaia_mask={"query": False, "catalog": make_gaia_catalog_for_pixel(header, 8, 8), "debug": True},
                metadata_resolver=self.resolver,
            )

        self.assertTrue(any("Mask component debug" in str(item.message) for item in caught))

    def test_pipeline_keeps_masking_before_sky_interpolation(self):
        from Spec7DT.utils import pipeline as pipeline_module

        image_set = StepOrderImageSet(make_wcs_header())
        processes = {key: False for key in [
            "background", "psf", "psfconv", "register", "trim", "unit",
            "dered", "mask", "skyinter", "bin", "cutout",
        ]}
        processes["background"] = True
        processes["psf"] = True
        processes["psfconv"] = True
        processes["mask"] = True
        processes["skyinter"] = True
        steps = []

        def fake_execute(self, *_, **__):
            steps.extend(step["name"] for step in self.pipeline_steps)
            return self.galaxy_image_set

        with mock.patch.object(pipeline_module.Filters, "ensure_filters_for_image_set", return_value={}), \
                mock.patch.object(pipeline_module.ImageProcessingPipeline, "execute", fake_execute), \
                mock.patch.object(pipeline_module.inputGenerator, "dataframe_generator", return_value=None):
            pipeline_module.execute_pipeline(
                image_set,
                cat_type="goyangyi",
                processes=processes,
                gaia_mask={"query": False},
            )

        self.assertLess(steps.index("Extract PSF"), steps.index("Masking"))
        self.assertLess(steps.index("Extract PSF"), steps.index("Prepare GAIA Mask Reference"))
        self.assertLess(steps.index("Prepare GAIA Mask Reference"), steps.index("Convolve with PSF"))
        self.assertLess(steps.index("Convolve with PSF"), steps.index("Masking"))
        self.assertLess(steps.index("Masking"), steps.index("Interpolate Masked Region"))


class TestFilterPreloading(unittest.TestCase):
    def setUp(self):
        self._filters = Filters._filters.copy()
        self._predefined_loaded = Filters._predefined_loaded
        self._failed_remote_filters = Filters._failed_remote_filters.copy()
        Filters._filters = {}
        Filters._predefined_loaded = True
        Filters._failed_remote_filters = set()

    def tearDown(self):
        Filters._filters = self._filters
        Filters._predefined_loaded = self._predefined_loaded
        Filters._failed_remote_filters = self._failed_remote_filters

    def test_image_set_filter_preload_uses_svo_alias(self):
        def fake_search(facility=None, instrument=None, filter_name=None):
            if facility == "Herschel" and instrument == "SPIRE" and filter_name == "PMW":
                return "Herschel/SPIRE.PMW"
            raise ValueError("not found")

        def fake_load(filter_id, name=None):
            Filters._filters[name] = FilterCurve(
                name=name,
                wavelength=np.array([250000.0, 300000.0, 350000.0]),
                response=np.array([0.0, 1.0, 0.0]),
                source_type="svo",
                source_path=filter_id,
            )

        with mock.patch.object(Filters, "_search_svo_filter", side_effect=fake_search), \
                mock.patch.object(Filters, "_load_from_svo", side_effect=fake_load):
            summary = Filters.ensure_filters_for_image_set(FilterOnlyImageSet(), cache=False, warn=False)

        self.assertEqual(summary["missing"], [])
        self.assertEqual(Filters.get_filter("PMW", facility="SPIRE").name, "SPIRE.PMW")

    def test_image_set_filter_preload_uses_cache_before_svo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "SPIRE.PMW.dat"
            cache_file.write_text(
                "# SPIRE.PMW\n"
                "# photon\n"
                "# cached filter\n"
                "250000 0\n"
                "300000 1\n"
                "350000 0\n"
            )

            with mock.patch.object(Filters, "_search_svo_filter", side_effect=AssertionError("SVO should not be called")):
                summary = Filters.ensure_filters_for_image_set(
                    FilterOnlyImageSet(),
                    cache=True,
                    cache_dir=tmpdir,
                    warn=False,
                )

        self.assertEqual(summary["missing"], [])
        self.assertEqual(Filters.get_filter("PMW", facility="SPIRE").source_type, "cache")

    def test_dered_skips_missing_filter_when_svo_disabled(self):
        install_optional_dependency_stubs()
        from Spec7DT.manipulation.reddening import Reddening

        image_set = SimpleSpireImageSet(make_wcs_header())
        resolver = GalaxyMetadataResolver(
            metadata={"NGC1": {"coord": (10.0, 20.0)}},
            config=GalaxyMetadataConfig(use_remote=False, cache=False, warn=False),
        )

        with mock.patch.object(Filters, "_search_svo_filter", side_effect=AssertionError("SVO should not be called")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Reddening().dered(
                    image_set.data["NGC1"]["SPIRE"]["PMW"],
                    image_set.header["NGC1"]["SPIRE"]["PMW"],
                    image_set.error["NGC1"]["SPIRE"]["PMW"],
                    "NGC1",
                    "SPIRE",
                    "PMW",
                    image_set,
                    metadata_resolver=resolver,
                    filter_config={"allow_svo": False, "cache": False, "warn": False},
                )

        self.assertTrue(np.all(image_set.data["NGC1"]["SPIRE"]["PMW"] == 1.0))

    def test_add_image_loads_primary_hdu_by_default(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-SDSS-g.fits"
            write_test_fits(filepath)
            image_set = GalaxyImageSet(auto_ensure_filters=False)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_set.add_image(filepath)

        np.testing.assert_array_equal(
            image_set.data["NGC1"]["SDSS"]["g"],
            np.ones((3, 3), dtype=np.float32),
        )

    def test_add_image_prefers_marked_image_extension_and_merges_headers(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        primary_header = fits.Header()
        primary_header["INSTRUME"] = "NEWCAM"
        primary_header["FILTER"] = "F999"
        primary_header["PRIONLY"] = "kept"
        primary_header["CONFLICT"] = "primary"
        image_header = fits.Header()
        image_header["EXTNAME"] = "IMAGE"
        image_header["IMGONLY"] = "kept"
        image_header["CONFLICT"] = "image"
        image_data = np.full((2, 4), 7.0, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-custom.fits"
            write_multi_hdu_fits(
                filepath,
                primary_header=primary_header,
                image_data=image_data,
                image_header=image_header,
            )
            image_set = GalaxyImageSet(auto_ensure_filters=False)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_set.add_image(filepath)

        np.testing.assert_array_equal(image_set.data["NGC1"]["NEWCAM"]["F999"], image_data)
        header = image_set.header["NGC1"]["NEWCAM"]["F999"]
        self.assertEqual(header["PRIONLY"], "kept")
        self.assertEqual(header["IMGONLY"], "kept")
        self.assertEqual(header["CONFLICT"], "image")
        self.assertNotIn("XTENSION", header)
        self.assertNotIn("PCOUNT", header)
        self.assertNotIn("GCOUNT", header)

    def test_add_image_marked_extension_overrides_primary_data(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        primary_data = np.ones((3, 3), dtype=np.float32)
        image_data = np.full((2, 2), 5.0, dtype=np.float32)
        image_header = fits.Header()
        image_header["EXTNAME"] = "image"

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-SDSS-g.fits"
            write_multi_hdu_fits(
                filepath,
                primary_data=primary_data,
                image_data=image_data,
                image_header=image_header,
            )
            image_set = GalaxyImageSet(auto_ensure_filters=False)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_set.add_image(filepath)

        np.testing.assert_array_equal(image_set.data["NGC1"]["SDSS"]["g"], image_data)

    def test_add_image_falls_back_to_first_unmarked_2d_image_hdu(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_data = np.full((2, 3), 9.0, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-SDSS-g.fits"
            write_multi_hdu_fits(filepath, image_data=image_data)
            image_set = GalaxyImageSet(auto_ensure_filters=False)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_set.add_image(filepath)

        np.testing.assert_array_equal(image_set.data["NGC1"]["SDSS"]["g"], image_data)

    def test_add_image_reads_error_map_from_marked_extension(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_data = np.ones((3, 3), dtype=np.float32)
        error_data = np.full((3, 3), 0.25, dtype=np.float32)
        image_header = fits.Header()
        image_header["EXTNAME"] = "IMAGE"

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-SDSS-g.fits"
            errpath = Path(tmpdir) / "NGC1-SDSS-g_err.fits"
            write_test_fits(filepath)
            write_multi_hdu_fits(errpath, image_data=error_data, image_header=image_header)
            image_set = GalaxyImageSet(auto_ensure_filters=False)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_set.add_image(filepath)

        np.testing.assert_array_equal(image_set.error["NGC1"]["SDSS"]["g"], error_data)
        np.testing.assert_array_equal(image_set.data["NGC1"]["SDSS"]["g"], image_data)

    def test_add_image_raises_when_no_2d_image_hdu_exists(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-SDSS-g.fits"
            fits.PrimaryHDU().writeto(filepath)
            image_set = GalaxyImageSet(auto_ensure_filters=False)

            with self.assertRaisesRegex(ValueError, "No 2D image HDU found"):
                image_set.add_image(filepath)

    def test_add_image_auto_ensures_known_filter(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        curve = FilterCurve(
            name="SDSS.g",
            wavelength=np.array([4000.0, 5000.0]),
            response=np.array([0.0, 1.0]),
            source_type="array",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-SDSS-g.fits"
            write_test_fits(filepath)
            image_set = GalaxyImageSet(filter_config={"allow_svo": False, "cache": False, "warn": False})

            with mock.patch.object(Filters, "ensure_filter", return_value=curve) as ensure_filter:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    image_set.add_image(filepath)

        ensure_filter.assert_called_once_with(
            name="g",
            facility="SDSS",
            unknown_policy="best_effort",
            allow_svo=False,
            cache=False,
            warn=False,
        )
        self.assertIn("g", image_set.data["NGC1"]["SDSS"])

    def test_add_image_uses_header_unknown_observatory_and_filter_with_svo_success(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        header = fits.Header()
        header["INSTRUME"] = "NEWCAM"
        header["FILTER"] = "F999"

        def fake_load(filter_id, name=None):
            Filters._filters[name] = FilterCurve(
                name=name,
                wavelength=np.array([9000.0, 9990.0]),
                response=np.array([0.0, 1.0]),
                source_type="svo",
                source_path=filter_id,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-custom.fits"
            write_test_fits(filepath, header=header)
            image_set = GalaxyImageSet(filter_config={"cache": True, "cache_dir": tmpdir, "warn": False})

            with mock.patch.object(Filters, "_search_svo_filter", return_value="NEWCAM/F999"), \
                    mock.patch.object(Filters, "_load_from_svo", side_effect=fake_load), \
                    mock.patch.object(Filters, "_save_to_cache") as save_to_cache:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    image_set.add_image(filepath)

        self.assertIn("F999", image_set.data["NGC1"]["NEWCAM"])
        save_to_cache.assert_called_once()

    def test_add_image_keeps_unknown_filter_when_svo_fails_in_best_effort(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        header = fits.Header()
        header["INSTRUME"] = "NEWCAM"
        header["FILTER"] = "F999"

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-custom.fits"
            write_test_fits(filepath, header=header)
            image_set = GalaxyImageSet(filter_config={"cache": False, "warn": False})

            with mock.patch.object(Filters, "ensure_filter", side_effect=KeyError("remote down")):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    image_set.add_image(filepath)

        self.assertIn("F999", image_set.data["NGC1"]["NEWCAM"])

    def test_add_image_raises_on_filter_failure_in_strict_policy(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "NGC1-SPIRE-PMW.fits"
            write_test_fits(filepath)
            image_set = GalaxyImageSet(
                unknown_policy="strict",
                filter_config={"allow_svo": False, "cache": False, "warn": False},
            )

            with mock.patch.object(Filters, "ensure_filter", side_effect=KeyError("missing")):
                with self.assertRaises(KeyError):
                    image_set.add_image(filepath)


class TestBinningWcsConservation(unittest.TestCase):
    def test_binned_wcs_matches_original_block_centers(self):
        from Spec7DT.division.binning import Bin

        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [3.5, 2.5]
        wcs.wcs.cdelt = np.array([-0.001, 0.001])
        wcs.wcs.crval = [10.0, 20.0]
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        header = wcs.to_header()
        header["NAXIS"] = 2
        header["NAXIS1"] = 6
        header["NAXIS2"] = 4

        image = np.arange(24, dtype=np.float32).reshape(4, 6)
        error = np.ones_like(image)
        image_set = SimpleBinningImageSet(image, error, header)

        Bin.do_binning(2, image, error, "NGC1", "OBS", "B", image_set)

        binned = image_set.data["NGC1"]["OBS"]["B"]
        new_header = image_set.header["NGC1"]["OBS"]["B"]
        new_wcs = WCS(new_header)

        self.assertEqual(binned.shape, (2, 3))
        self.assertEqual(new_header["NAXIS1"], 3)
        self.assertEqual(new_header["NAXIS2"], 2)
        np.testing.assert_array_equal(
            binned,
            np.array([[14.0, 22.0, 30.0], [62.0, 70.0, 78.0]], dtype=np.float32),
        )

        for y, x in [(0, 0), (0, 2), (1, 1)]:
            original_world = wcs.pixel_to_world(x * 2 + 0.5, y * 2 + 0.5)
            binned_world = new_wcs.pixel_to_world(x, y)
            self.assertLess(original_world.separation(binned_world).arcsec, 1e-8)


if __name__ == "__main__":
    unittest.main()
