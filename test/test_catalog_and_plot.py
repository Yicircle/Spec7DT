import unittest
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from pandas.testing import assert_frame_equal

from Spec7DT.core import CatalogFrame
from Spec7DT.plot.plot import DrawGalaxy
from Spec7DT.utils.file_generator import add_total_flux_rows, inputGenerator
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils.metadata import GalaxyMetadataConfig, GalaxyMetadataResolver
from Spec7DT.utils.pipeline import ImageProcessingPipeline


class StaticMetadataResolver:
    def __init__(self, redshifts):
        self.redshifts = redshifts

    def get_redshift(self, galaxy):
        return self.redshifts.get(galaxy)


class MultiGalaxyImageSet:
    def __init__(self):
        self.data = {
            "G1": {
                "OBS": {
                    "A": np.array([[1.0, 2.0]], dtype=np.float32),
                    "B": np.array([[3.0, 4.0]], dtype=np.float32),
                },
            },
            "G2": {
                "OBS": {
                    "A": np.array([[5.0, 6.0, 7.0]], dtype=np.float32),
                },
            },
        }
        self.error = {
            galaxy: {
                observatory: {
                    band: np.full_like(image, 0.1)
                    for band, image in bands.items()
                }
                for observatory, bands in observatories.items()
            }
            for galaxy, observatories in self.data.items()
        }


class PlotImageSet:
    def __init__(self):
        image = np.arange(9, dtype=float).reshape(3, 3) + 1
        self.data = {
            "G2": {"O2": {"B": image}},
            "G1": {
                "O2": {"B3": image},
                "O1": {"B2": image, "B1": image},
            },
        }
        self.header = {
            galaxy: {
                observatory: {band: {} for band in bands}
                for observatory, bands in observatories.items()
            }
            for galaxy, observatories in self.data.items()
        }
        self.error = {
            galaxy: {
                observatory: {
                    band: np.zeros_like(image_data)
                    for band, image_data in bands.items()
                }
                for observatory, bands in observatories.items()
            }
            for galaxy, observatories in self.data.items()
        }


class StaticFilterManager:
    def __init__(self, wavelengths=None):
        self.wavelengths = wavelengths or {"A": 5000.0, "B": 10000.0}

    def get_filter(self, name, facility=None):
        del facility
        return SimpleNamespace(pivot_wavelength=self.wavelengths[name])


def make_catalog_image_set():
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set._data = {
        "G1": {
            "OBS": {
                "A": np.array([[1.0, 2.0]], dtype=np.float32),
                "B": np.array([[3.0, 4.0]], dtype=np.float32),
            },
        },
        "G2": {
            "OBS": {
                "A": np.array([[5.0]], dtype=np.float32),
            },
        },
    }
    image_set._error = {
        galaxy: {
            observatory: {
                band: np.full_like(image, 0.1)
                for band, image in bands.items()
            }
            for observatory, bands in observatories.items()
        }
        for galaxy, observatories in image_set.data.items()
    }
    image_set._header = {
        galaxy: {
            observatory: {band: {} for band in bands}
            for observatory, bands in observatories.items()
        }
        for galaxy, observatories in image_set.data.items()
    }
    image_set.filter_inst = StaticFilterManager()
    return image_set


def make_stored_catalog():
    return pd.DataFrame({
        "id": ["G1_0", "G1_1", "G2_0"],
        "OBS.A": [1.0, 2.0, 5.0],
        "OBS.A_err": [0.1, 0.2, 0.3],
        "OBS.B": [3.0, 4.0, -99.0],
        "OBS.B_err": [0.3, 0.4, -99.0],
        "redshift": [0.01, 0.01, 0.02],
    })


class MeanDistanceNedClient:
    @staticmethod
    def query_object(_):
        return {
            "RA": [10.0],
            "DEC": [20.0],
            "Redshift": [0.01],
            "Mean Distance": [9.3],
            "D (3K CMB)": [11.0],
        }


class CmbDistanceNedClient:
    @staticmethod
    def query_object(_):
        return {
            "Redshift": [0.02],
            "Mean Distance": [np.nan],
            "D (3K CMB)": [17.5],
        }


class TestMultiGalaxyDataframeGenerator(unittest.TestCase):
    def test_concatenates_galaxies_with_union_of_band_columns(self):
        image_set = MultiGalaxyImageSet()
        df = inputGenerator.dataframe_generator(
            image_set,
            "goyangyi",
            metadata_resolver=StaticMetadataResolver({"G1": 0.1, "G2": 0.2}),
        )

        self.assertEqual(df["id"].tolist(), ["G1_0", "G1_1", "G2_0", "G2_1", "G2_2"])
        self.assertEqual(
            df.columns.tolist(),
            ["id", "OBS.A", "OBS.A_err", "OBS.B", "OBS.B_err", "redshift"],
        )
        self.assertTrue(df.loc[df["id"].str.startswith("G2_"), "OBS.B"].isna().all())
        self.assertTrue((df.loc[df["id"].str.startswith("G1_"), "redshift"] == 0.1).all())
        self.assertTrue((df.loc[df["id"].str.startswith("G2_"), "redshift"] == 0.2).all())

    def test_rejects_mismatched_image_sizes_within_galaxy(self):
        image_set = MultiGalaxyImageSet()
        image_set.data["G1"]["OBS"]["B"] = np.ones((1, 3), dtype=np.float32)
        image_set.error["G1"]["OBS"]["B"] = np.ones((1, 3), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "G1/OBS/B has 3 pixels; expected 2"):
            inputGenerator.dataframe_generator(
                image_set,
                "goyangyi",
                metadata_resolver=StaticMetadataResolver({}),
            )


class TestTotalFluxRows(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "id": ["G1_0", "G1_1", "G2_0"],
            "OBS.A": [1.0, 2.0, 4.0],
            "OBS.A_err": [0.3, 0.4, 0.5],
            "OBS.B": [99.0, 3.0, -99.0],
            "OBS.B_err": [99.0, 0.5, -99.0],
            "redshift": [8.0, 8.0, 8.0],
        })
        self.metadata = {
            "G1": {"redshift": 0.01, "distance": 10.0},
            "G2": {"redshift": 0.02, "distance": 20.0},
        }
        self.offline_config = {"use_remote": False, "cache": False, "warn": False}

    def test_adds_per_galaxy_totals_without_mutating_input(self):
        original = self.df.copy(deep=True)
        result = add_total_flux_rows(
            self.df,
            self.metadata,
            metadata_config=self.offline_config,
        )

        assert_frame_equal(self.df, original)
        g1_total = result.loc[result["id"] == "G1_Total"].iloc[0]
        g2_total = result.loc[result["id"] == "G2_Total"].iloc[0]
        self.assertAlmostEqual(g1_total["OBS.A"], 3.0)
        self.assertAlmostEqual(g1_total["OBS.A_err"], 0.5)
        self.assertAlmostEqual(g1_total["OBS.B"], 3.0)
        self.assertAlmostEqual(g1_total["OBS.B_err"], 0.5)
        self.assertAlmostEqual(g2_total["OBS.B"], 0.0)
        self.assertTrue((result.loc[result["id"].str.startswith("G1_"), "distance"] == 10.0).all())
        self.assertTrue((result.loc[result["id"].str.startswith("G2_"), "redshift"] == 0.02).all())

    def test_repeated_call_replaces_existing_total_rows(self):
        first = add_total_flux_rows(
            self.df,
            self.metadata,
            metadata_config=self.offline_config,
        )
        second = add_total_flux_rows(
            first,
            self.metadata,
            metadata_config=self.offline_config,
        )
        self.assertEqual(second["id"].str.endswith("_Total").sum(), 2)
        self.assertEqual(len(second), len(first))

    def test_manual_value_precedes_ned_for_only_that_field(self):
        with mock.patch.object(
            GalaxyMetadataResolver,
            "_query_ned",
            return_value={"redshift": 0.5, "distance": 15.0},
        ) as query:
            result = add_total_flux_rows(
                self.df.loc[self.df["id"].str.startswith("G1_")],
                {"G1": {"redshift": 0.01}},
                metadata_config={"cache": False, "retries": 0, "warn": False},
            )

        query.assert_called_once_with("G1")
        self.assertTrue((result["redshift"] == 0.01).all())
        self.assertTrue((result["distance"] == 15.0).all())


class TestNedDistanceMetadata(unittest.TestCase):
    def test_mean_distance_is_preferred(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(cache=False, retries=0, warn=False),
            ned_client=MeanDistanceNedClient,
        )
        self.assertEqual(resolver.get_distance("G1"), 9.3)
        self.assertEqual(resolver.get_redshift("G1"), 0.01)

    def test_cmb_distance_is_fallback(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(cache=False, retries=0, warn=False),
            ned_client=CmbDistanceNedClient,
        )
        self.assertEqual(resolver.get_distance("G1"), 17.5)

    def test_remote_failure_returns_none_with_warning(self):
        resolver = GalaxyMetadataResolver(
            config=GalaxyMetadataConfig(
                remote_sources=("ned",), cache=False, retries=0, warn=True
            ),
        )
        with mock.patch.object(resolver, "_query_ned", side_effect=RuntimeError("offline")), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(resolver.get_distance("G1"))
        self.assertTrue(any("NED query failed" in str(item.message) for item in caught))


class TestPlotStepSelectors(unittest.TestCase):
    def setUp(self):
        self.image_set = PlotImageSet()

    def tearDown(self):
        plt.close("all")

    def test_galaxy_wildcard_with_lower_wildcard_selects_all(self):
        selected = DrawGalaxy.select_images(
            self.image_set, galaxy="*", obs="*", band="missing"
        )
        self.assertEqual(
            selected,
            [("G1", "O1", "B1"), ("G1", "O1", "B2"),
             ("G1", "O2", "B3"), ("G2", "O2", "B")],
        )

    def test_galaxy_wildcard_filters_exact_observatory_and_band(self):
        image = np.ones((3, 3), dtype=float)
        image_set = SimpleNamespace(data={
            "G3": {"O2": {"B3": image}},
            "G1": {"O2": {"B3": image}},
            "G2": {"O2": {"B": image}},
            "G4": {"O1": {"B3": image}},
        })

        selected = DrawGalaxy.select_images(
            image_set, galaxy=None, obs="O2", band="B3"
        )

        self.assertEqual(selected, [("G1", "O2", "B3"), ("G3", "O2", "B3")])

    def test_cross_galaxy_band_filter_plots_only_matches(self):
        image = np.ones((3, 3), dtype=float)
        image_set = SimpleNamespace(data={
            "G3": {"O2": {"B3": image}},
            "G1": {"O2": {"B3": image}},
            "G2": {"O2": {"B": image}},
        })

        with mock.patch("Spec7DT.plot.plot.plt.show") as show:
            fig, axes = DrawGalaxy.plot_step(
                image_set, galaxy="*", obs="O2", band="B3", step="Masking"
            )

        show.assert_called_once_with()
        self.assertEqual(len(axes), 2)
        self.assertEqual(
            [axis.get_title() for axis in axes],
            ["G1 / O2 / B3", "G3 / O2 / B3"],
        )
        self.assertEqual(fig._suptitle.get_text(), "Step Name: Masking")

    def test_cross_galaxy_band_filter_raises_when_nothing_matches(self):
        with self.assertRaisesRegex(ValueError, "No images match"):
            DrawGalaxy.select_images(
                self.image_set, galaxy="*", obs="missing", band="missing"
            )

    def test_observatory_and_band_wildcards_are_hierarchical(self):
        self.assertEqual(
            DrawGalaxy.select_images(self.image_set, galaxy="G1", obs=None, band="missing"),
            [("G1", "O1", "B1"), ("G1", "O1", "B2"), ("G1", "O2", "B3")],
        )
        self.assertEqual(
            DrawGalaxy.select_images(self.image_set, galaxy="G1", obs="O1", band="*"),
            [("G1", "O1", "B1"), ("G1", "O1", "B2")],
        )

    def test_wildcard_plot_uses_one_figure_with_labeled_axes(self):
        with mock.patch("Spec7DT.plot.plot.plt.show") as show:
            fig, axes = DrawGalaxy.plot_step(
                self.image_set, galaxy="G1", obs="O1", band=None, step="Masking"
            )

        show.assert_called_once_with()
        self.assertEqual(len(axes), 2)
        self.assertEqual(
            [axis.get_title() for axis in axes],
            ["G1 / O1 / B1", "G1 / O1 / B2"],
        )
        self.assertEqual(fig._suptitle.get_text(), "Step Name: Masking")
        np.testing.assert_allclose(fig.get_size_inches(), [7.2, 3.0])
        self.assertTrue(all(axis.title.get_fontsize() == 11 for axis in axes))
        self.assertEqual(fig._suptitle.get_fontsize(), 15)

    def test_single_result_wildcard_handles_scalar_axes(self):
        with mock.patch("Spec7DT.plot.plot.plt.show"):
            _, axes = DrawGalaxy.plot_step(
                self.image_set, galaxy="G2", obs=None, band=None, step="Unit"
            )
        self.assertEqual(len(axes), 1)

    def test_invalid_specific_selector_lists_available_values(self):
        with self.assertRaisesRegex(ValueError, "Available observatories: O1, O2"):
            DrawGalaxy.select_images(self.image_set, galaxy="G1", obs="bad", band=None)

    def test_pipeline_calls_plotter_once_per_step(self):
        pipeline = ImageProcessingPipeline(self.image_set)

        def no_op(image_data):
            return image_data

        pipeline.add_step(no_op, step_name="No Op")
        with mock.patch.object(DrawGalaxy, "plot_step") as plot:
            pipeline.execute(plot_step={})

        plot.assert_called_once_with(
            self.image_set,
            galaxy=None,
            obs=None,
            band=None,
            step="No Op",
        )

    def test_plot_step_show_false_does_not_display_inline(self):
        with mock.patch("Spec7DT.plot.plot.plt.show") as show:
            fig, _ = DrawGalaxy.plot_step(
                self.image_set,
                galaxy="G1",
                obs="O1",
                band=None,
                step="Masking",
                show=False,
            )

        show.assert_not_called()
        self.assertIn(fig.number, plt.get_fignums())

    def test_pipeline_saves_one_closed_pdf_figure_per_step_at_300_dpi(self):
        from Spec7DT.utils import pipeline as pipeline_module

        pipeline = ImageProcessingPipeline(self.image_set)
        pipeline.add_step(lambda image_data: None, step_name="First")
        pipeline.add_step(lambda image_data: None, step_name="Second")
        fake_pdf = mock.Mock()

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            pipeline_module,
            "PdfPages",
            return_value=fake_pdf,
        ), mock.patch("Spec7DT.plot.plot.plt.show") as show:
            output_path = Path(tmpdir) / "nested" / "steps.pdf"
            pipeline.execute(
                plot_step={"galaxy": "G1", "obs": "O1", "band": None},
                output_config={
                    "progress": False,
                    "pdf_path": output_path,
                },
            )

            self.assertTrue(output_path.parent.is_dir())

        self.assertEqual(fake_pdf.savefig.call_count, 2)
        self.assertEqual(
            [call.args[0]._suptitle.get_text() for call in fake_pdf.savefig.call_args_list],
            ["Step Name: First", "Step Name: Second"],
        )
        self.assertTrue(all(call.kwargs["dpi"] == 300 for call in fake_pdf.savefig.call_args_list))
        fake_pdf.close.assert_called_once_with()
        show.assert_not_called()
        self.assertEqual(plt.get_fignums(), [])

    def test_pdf_existing_path_requires_overwrite(self):
        pipeline = ImageProcessingPipeline(self.image_set)
        pipeline.add_step(lambda image_data: None, step_name="No Op")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "steps.pdf"
            output_path.write_bytes(b"existing")
            with self.assertRaisesRegex(FileExistsError, "overwrite=True"):
                pipeline.execute(
                    plot_step={},
                    output_config={"pdf_path": output_path, "progress": False},
                )

    def test_pdf_requires_plot_selector_dictionary(self):
        pipeline = ImageProcessingPipeline(self.image_set)
        pipeline.add_step(lambda image_data: None, step_name="No Op")

        with self.assertRaisesRegex(ValueError, "pdf_path requires plot_step"):
            pipeline.execute(
                plot_step=False,
                output_config={"pdf_path": "steps.pdf", "progress": False},
            )

    def test_pdf_overwrite_allows_existing_path(self):
        from Spec7DT.utils import pipeline as pipeline_module

        pipeline = ImageProcessingPipeline(self.image_set)
        pipeline.add_step(lambda image_data: None, step_name="No Op")
        fake_pdf = mock.Mock()
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            pipeline_module,
            "PdfPages",
            return_value=fake_pdf,
        ):
            output_path = Path(tmpdir) / "steps.pdf"
            output_path.write_bytes(b"existing")
            pipeline.execute(
                plot_step={"galaxy": "G1", "obs": "O1", "band": None},
                output_config={
                    "pdf_path": output_path,
                    "progress": False,
                    "overwrite": True,
                },
            )

        fake_pdf.savefig.assert_called_once()
        fake_pdf.close.assert_called_once_with()

    def test_pdf_is_closed_and_partial_pages_remain_on_step_failure(self):
        from Spec7DT.utils import pipeline as pipeline_module

        pipeline = ImageProcessingPipeline(self.image_set)
        pipeline.add_step(lambda image_data: None, step_name="First")

        def fail(image_data):
            raise RuntimeError("intentional failure")

        pipeline.add_step(fail, step_name="Second")
        fake_pdf = mock.Mock()
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            pipeline_module,
            "PdfPages",
            return_value=fake_pdf,
        ):
            with self.assertRaisesRegex(RuntimeError, "intentional failure"):
                pipeline.execute(
                    plot_step={"galaxy": "G1", "obs": "O1", "band": None},
                    output_config={
                        "progress": False,
                        "pdf_path": Path(tmpdir) / "steps.pdf",
                    },
                )

        self.assertEqual(fake_pdf.savefig.call_count, 1)
        fake_pdf.close.assert_called_once_with()


class TestStoredCatalogAndSed(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_pipeline_stores_catalog_and_image_update_invalidates_it(self):
        from Spec7DT.utils.pipeline import execute_pipeline

        image_set = make_catalog_image_set()
        processes = {name: False for name in (
            "background", "psf", "psfconv", "register", "trim", "unit",
            "dered", "mask", "skyinter", "bin", "cutout",
        )}
        result = execute_pipeline(
            image_set,
            cat_type="goyangyi",
            processes=processes,
            metadata_config={"use_remote": False, "cache": False, "warn": False},
        )

        self.assertIs(image_set.last_catalog.data, result)
        self.assertEqual(image_set.last_catalog.catalog_type, "goyangyi")
        self.assertEqual(image_set.last_catalog.units["flux"], "native")

        image_set.update_data(
            np.array([[2.0, 3.0]], dtype=np.float32),
            "G1", "OBS", "A",
        )
        self.assertIsNone(image_set.last_catalog)
        with self.assertRaisesRegex(RuntimeError, "execute_pipeline"):
            image_set.plot_sed(galaxy="G1")

    def test_total_and_pixel_sed_use_sorted_filter_wavelengths(self):
        image_set = make_catalog_image_set()
        original = make_stored_catalog()
        image_set._set_last_catalog(CatalogFrame(
            data=original,
            catalog_type="goyangyi",
            units={"flux": "mJy", "error": "mJy"},
        ))
        metadata = {
            "G1": {"redshift": 0.01, "distance": 10.0},
            "G2": {"redshift": 0.02, "distance": 20.0},
        }
        offline = {"use_remote": False, "cache": False, "warn": False}

        with mock.patch("Spec7DT.plot.plot.plt.show"):
            _, total_axes = image_set.plot_sed(
                galaxy="G1",
                row="total",
                galaxy_metadata=metadata,
                metadata_config=offline,
            )
            _, pixel_axes = image_set.plot_sed(galaxy="G1", row="G1_0")
            _, wildcard_axes = image_set.plot_sed(
                galaxy="*",
                row="total",
                galaxy_metadata=metadata,
                metadata_config=offline,
            )

        total_line = total_axes[0].lines[0]
        pixel_line = pixel_axes[0].lines[0]
        np.testing.assert_allclose(total_line.get_xdata(), [0.5, 1.0])
        np.testing.assert_allclose(total_line.get_ydata(), [3.0, 7.0])
        np.testing.assert_allclose(pixel_line.get_ydata(), [1.0, 3.0])
        self.assertEqual(total_axes[0].get_xscale(), "log")
        self.assertEqual(total_axes[0].get_yscale(), "log")
        self.assertEqual(
            [axis.get_title() for axis in wildcard_axes],
            ["G1", "G2"],
        )
        assert_frame_equal(image_set.last_catalog.data, original)


class TestGalaxyCatalogWriter(unittest.TestCase):
    def setUp(self):
        self.image_set = make_catalog_image_set()
        self.image_set._set_last_catalog(CatalogFrame(
            data=make_stored_catalog(),
            catalog_type="goyangyi",
            units={"flux": "mJy", "error": "mJy"},
        ))
        self.metadata = {
            "G1": {"redshift": 0.01, "distance": 10.0},
            "G2": {"redshift": 0.02, "distance": 20.0},
        }
        self.offline = {"use_remote": False, "cache": False, "warn": False}

    def test_fits_extensions_use_only_each_galaxys_filters(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "catalog.fits"
            paths = self.image_set.write_catalog(
                output,
                include_total=True,
                galaxy_metadata=self.metadata,
                metadata_config=self.offline,
            )

            self.assertEqual(paths, [output])
            with fits.open(output) as hdul:
                self.assertEqual([hdu.name for hdu in hdul[1:]], ["G1", "G2"])
                self.assertIn("OBS.B", hdul["G1"].columns.names)
                self.assertNotIn("OBS.B", hdul["G2"].columns.names)
                self.assertEqual(hdul["G1"].header["NPART"], 1)
                self.assertIn("G1_Total", hdul["G1"].data["id"])
                self.assertIn("G2_Total", hdul["G2"].data["id"])

    def test_ascii_writes_one_filtered_file_per_galaxy(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "catalog.ecsv"
            paths = self.image_set.write_catalog(output)

            self.assertEqual(
                [path.name for path in paths],
                ["catalog_G1.ecsv", "catalog_G2.ecsv"],
            )
            g2_text = paths[1].read_text(encoding="utf-8")
            self.assertIn("OBS.A", g2_text)
            self.assertNotIn("OBS.B", g2_text)
            with self.assertRaises(OSError):
                self.image_set.write_catalog(output)

    def test_fits_splits_large_galaxy_without_separating_error_pairs(self):
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        bands = {f"B{index:03d}": np.ones((1, 1), dtype=np.float32)
                 for index in range(500)}
        image_set._data = {"G1": {"OBS": bands}}
        image_set._error = {
            "G1": {"OBS": {band: np.ones((1, 1), dtype=np.float32)
                             for band in bands}}
        }
        columns = {"id": ["G1_0"]}
        for band in bands:
            columns[f"OBS.{band}"] = [1.0]
            columns[f"OBS.{band}_err"] = [0.1]
        columns["redshift"] = [0.01]
        image_set._set_last_catalog(CatalogFrame(
            data=pd.DataFrame(columns),
            catalog_type="goyangyi",
        ))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "wide.fits"
            image_set.write_catalog(output)
            with fits.open(output) as hdul:
                self.assertEqual(len(hdul), 3)
                self.assertEqual([hdu.header["PART"] for hdu in hdul[1:]], [1, 2])
                self.assertTrue(all(hdu.header["NPART"] == 2 for hdu in hdul[1:]))
                self.assertTrue(all(len(hdu.columns) <= 999 for hdu in hdul[1:]))
                for hdu in hdul[1:]:
                    names = set(hdu.columns.names)
                    for name in names:
                        if name.endswith("_err"):
                            self.assertIn(name.removesuffix("_err"), names)

    def test_catalog_adapter_names_are_used_for_filter_selection(self):
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image_set._data = {
            "G1": {"WISE": {"w1": np.ones((1, 1), dtype=np.float32)}}
        }
        image_set._error = {
            "G1": {"WISE": {"w1": np.ones((1, 1), dtype=np.float32)}}
        }
        image_set._set_last_catalog(CatalogFrame(
            data=pd.DataFrame({
                "id": ["G1_0"],
                "wise.W1": [1.0],
                "wise.W1_err": [0.1],
                "redshift": [0.01],
            }),
            catalog_type="goyangyi",
        ))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "adapted.fits"
            image_set.write_catalog(output)
            with fits.open(output) as hdul:
                self.assertIn("wise.W1", hdul["G1"].columns.names)
                self.assertIn("wise.W1_err", hdul["G1"].columns.names)


def make_white_image_set():
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CRPIX1"] = 1.5
    header["CRPIX2"] = 1.5
    header["CRVAL1"] = 10.0
    header["CRVAL2"] = 20.0
    header["CDELT1"] = -1.0 / 3600.0
    header["CDELT2"] = 1.0 / 3600.0

    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set._data = {
        "G1": {"OBS": {
            "A": np.array([[1.0, 2.0], [np.nan, 4.0]], dtype=np.float32),
            "B": np.array([[3.0, 4.0], [5.0, 8.0]], dtype=np.float32),
        }}
    }
    image_set._error = {
        "G1": {"OBS": {
            "A": np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32),
            "B": np.array([[2.0, 2.0], [2.0, 0.0]], dtype=np.float32),
        }}
    }
    image_set._header = {
        "G1": {"OBS": {"A": header.copy(), "B": header.copy()}}
    }
    image_set._error_source = {
        "G1": {"OBS": {"A": "file", "B": "estimated"}}
    }
    image_set._set_last_catalog(CatalogFrame(
        data=pd.DataFrame({"id": ["G1_0"]}),
        catalog_type="goyangyi",
        units={"flux": "mJy", "error": "mJy"},
    ))
    return image_set


class TestWhiteImageWriter(unittest.TestCase):
    def test_writes_inverse_variance_product_and_provenance(self):
        image_set = make_white_image_set()
        original = {
            band: data.copy()
            for band, data in image_set.data["G1"]["OBS"].items()
        }

        with tempfile.TemporaryDirectory() as directory:
            requested = Path(directory) / "G1_white"
            output = image_set.write_white_image(requested, galaxy="G1")

            self.assertEqual(output, requested.with_suffix(".fits"))
            with fits.open(output) as hdul:
                self.assertEqual(
                    [hdu.name for hdu in hdul],
                    ["PRIMARY", "IVAR", "NCONTRIB", "BANDS"],
                )
                expected_white = np.array([[1.4, 2.4], [5.0, np.nan]])
                expected_ivar = np.array([[1.25, 1.25], [0.25, 0.0]])
                expected_count = np.array([[2, 2], [1, 0]])
                np.testing.assert_allclose(hdul[0].data, expected_white, equal_nan=True)
                np.testing.assert_allclose(hdul["IVAR"].data, expected_ivar)
                np.testing.assert_array_equal(hdul["NCONTRIB"].data, expected_count)
                self.assertEqual(hdul[0].header["OBJECT"], "G1")
                self.assertEqual(hdul[0].header["BUNIT"], "mJy")
                self.assertEqual(hdul[0].header["NBANDS"], 2)
                self.assertEqual(hdul[0].header["NVALID"], 3)
                self.assertAlmostEqual(hdul[0].header["COVFRAC"], 0.75)
                self.assertAlmostEqual(hdul[0].header["CRVAL1"], 10.0)
                self.assertEqual(hdul[0].data.shape, (2, 2))
                self.assertEqual(hdul["BANDS"].data["band"].tolist(), ["A", "B"])
                self.assertEqual(
                    hdul["BANDS"].data["error_source"].tolist(),
                    ["file", "estimated"],
                )
                self.assertEqual(hdul["BANDS"].data["valid_pixels"].tolist(), [2, 3])

        for band, data in original.items():
            np.testing.assert_array_equal(
                image_set.data["G1"]["OBS"][band],
                data,
            )

    def test_accepts_explicit_band_selection_and_protects_existing_output(self):
        image_set = make_white_image_set()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selected.fits"
            image_set.write_white_image(
                output,
                galaxy="G1",
                bands=[("OBS", "B")],
            )
            with fits.open(output) as hdul:
                np.testing.assert_allclose(
                    hdul[0].data,
                    np.array([[3.0, 4.0], [5.0, np.nan]]),
                    equal_nan=True,
                )
                self.assertEqual(hdul[0].header["NBANDS"], 1)
            with self.assertRaises(OSError):
                image_set.write_white_image(output, galaxy="G1")

    def test_rejects_misaligned_wcs_and_unknown_units(self):
        image_set = make_white_image_set()
        image_set.header["G1"]["OBS"]["B"]["CRVAL1"] += 1.0
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "WCS differs"):
                image_set.write_white_image(
                    Path(directory) / "bad-wcs.fits",
                    galaxy="G1",
                )

        image_set = make_white_image_set()
        image_set._data["G1"]["OBS"]["B"] = np.ones((3, 2), dtype=np.float32)
        image_set._error["G1"]["OBS"]["B"] = np.ones((3, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "share one final shape"):
                image_set.write_white_image(
                    Path(directory) / "bad-shape.fits",
                    galaxy="G1",
                )

        image_set = make_white_image_set()
        image_set._set_last_catalog(CatalogFrame(
            data=pd.DataFrame({"id": ["G1_0"]}),
            catalog_type="goyangyi",
            units={"flux": "native", "error": "native"},
        ))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "known common flux unit"):
                image_set.write_white_image(
                    Path(directory) / "bad-unit.fits",
                    galaxy="G1",
                )

    def test_requires_a_completed_pipeline_catalog(self):
        image_set = make_white_image_set()
        image_set._last_catalog = None
        with self.assertRaisesRegex(RuntimeError, "execute_pipeline"):
            image_set.write_white_image("unused.fits", galaxy="G1")


if __name__ == "__main__":
    unittest.main()
