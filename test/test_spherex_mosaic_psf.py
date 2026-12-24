import json
from hashlib import sha256
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock
from urllib.error import URLError

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy import units as u
from astropy.wcs import WCS

from Spec7DT.handlers.spherex_mosaic_psf import (
    SpherexMosaicPSFBuildError,
    SpherexMosaicPSFSynthesisConfig,
    _download_to_cache,
    _materialize_exposures,
    _wavelength_interpolator,
    build_spherex_mosaic_psf_manifest,
    merge_psf_manifests,
)
from Spec7DT.psf.models import ImageProductMetadata
from Spec7DT.reduction.PSF_safe import SafePSFConfig, SafePointSpreadFunction
from Spec7DT.utils.checkpoint import CheckpointManager
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils import pipeline as pipeline_module


def _header(size=21, pixel_scale_arcsec=1.0):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [(size + 1) / 2.0, (size + 1) / 2.0]
    wcs.wcs.cdelt = [-pixel_scale_arcsec / 3600.0, pixel_scale_arcsec / 3600.0]
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs.to_header()


def _gaussian(size=33, sigma=3.0):
    y, x = np.mgrid[-size // 2 + 1:size // 2 + 1, -size // 2 + 1:size // 2 + 1]
    result = np.exp(-0.5 * (x * x + y * y) / sigma ** 2)
    return result / result.sum()


def _write_level2(path, *, wavelength=0.753, angle=0.0, detector=1):
    header = _header()
    if angle:
        theta = np.deg2rad(angle)
        scale = 1.0 / 3600.0
        header.pop("CDELT1", None)
        header.pop("CDELT2", None)
        header["CD1_1"] = -scale * np.cos(theta)
        header["CD1_2"] = scale * np.sin(theta)
        header["CD2_1"] = scale * np.sin(theta)
        header["CD2_2"] = scale * np.cos(theta)
    header["DETECTOR"] = detector
    primary = fits.Header({
        "TELESCOP": "SPHEREx",
        "VERSION": "7.0",
        "DETECTOR": detector,
    })
    epsf = _gaussian()
    epsf_hdu = fits.BinTableHDU.from_columns([
        fits.Column(name="BINX", format="J", array=[0]),
        fits.Column(name="BINY", format="J", array=[0]),
        fits.Column(name="XCENTER", format="E", array=[10.0]),
        fits.Column(name="YCENTER", format="E", array=[10.0]),
        fits.Column(name="EPSF", format="1089D", dim="(33,33)", array=[epsf]),
    ], name="EPSF")
    epsf_hdu.header["OVSMPX"] = 5
    epsf_hdu.header["OVSMPY"] = 5
    epsf_hdu.header["DETCOORD"] = "sky"
    wave_values = np.empty((2, 2, 2), dtype=float)
    wave_values[..., 0] = wavelength
    wave_values[..., 1] = 0.02
    wave_hdu = fits.BinTableHDU.from_columns([
        fits.Column(name="X", format="2D", array=[[1.0, 21.0]]),
        fits.Column(name="Y", format="2D", array=[[1.0, 21.0]]),
        fits.Column(
            name="VALUES",
            format="8D",
            dim="(2,2,2)",
            unit="um",
            array=[wave_values],
        ),
    ], name="WCS-WAVE")
    fits.HDUList([
        fits.PrimaryHDU(header=primary),
        fits.ImageHDU(np.ones((21, 21), dtype=np.float32), header=header, name="IMAGE"),
        fits.ImageHDU(np.zeros((21, 21), dtype=np.int32), name="FLAGS"),
        wave_hdu,
        epsf_hdu,
    ]).writeto(path)


def _image_set(source_path):
    header = _header()
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set.add_array(
        np.ones((21, 21), dtype=np.float32),
        header,
        galaxy_name="G",
        observatory="SPHEREx",
        band="m753",
        error=np.ones((21, 21), dtype=np.float32),
        source_path=source_path,
        ensure_filter=False,
        product_metadata=ImageProductMetadata(
            product_kind="coadd",
            facility="SPHEREx",
            channel="m753",
            source_path=str(source_path),
            hdu="IMAGE_MJYPIX",
            plane=0,
            product_id="mosaic-m753",
            product_group_id="mosaic-group",
            sampling={"pixel_scale_arcsec": 1.0},
            requires_output_effective_psf=True,
            provenance={"wl_min_um": 0.74, "wl_max_um": 0.76},
        ),
    )
    return image_set


def _write_mosaic_with_inputs(path, rows):
    width = max(1, *(len(str(row.get("LOCAL_PATH", ""))) for row in rows))
    url_width = max(1, *(len(str(row.get("ACCESS_URL", ""))) for row in rows))
    table = fits.BinTableHDU.from_columns([
        fits.Column(
            name="OBS_ID",
            format="64A",
            array=[row["OBS_ID"] for row in rows],
        ),
        fits.Column(
            name="DETECTOR",
            format="J",
            array=[row["DETECTOR"] for row in rows],
        ),
        fits.Column(
            name="LOCAL_PATH",
            format=f"{width}A",
            array=[row.get("LOCAL_PATH", "") for row in rows],
        ),
        fits.Column(
            name="ACCESS_URL",
            format=f"{url_width}A",
            array=[row.get("ACCESS_URL", "") for row in rows],
        ),
        fits.Column(
            name="SHA256",
            format="64A",
            array=[row.get("SHA256", "") for row in rows],
        ),
    ], name="INPUTS")
    fits.HDUList([
        fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()),
        table,
    ]).writeto(path)


class TestSpherexMosaicPSFSynthesis(unittest.TestCase):
    @staticmethod
    def _psf_only_processes():
        return {
            name: name == "psf"
            for name in (
                "background", "psf", "psfconv", "register", "trim", "unit",
                "dered", "mask", "skyinter", "bin", "cutout",
            )
        }

    def test_wcs_wave_uses_fits_one_based_control_points(self):
        values = np.empty((2, 2, 2), dtype=float)
        values[..., 0] = [[0.75, 0.80], [0.85, 0.90]]
        values[..., 1] = 0.02
        wave_hdu = fits.BinTableHDU.from_columns([
            fits.Column(name="X", format="2D", array=[[1.0, 21.0]]),
            fits.Column(name="Y", format="2D", array=[[1.0, 21.0]]),
            fits.Column(
                name="VALUES",
                format="8D",
                dim="(2,2,2)",
                unit="um",
                array=[values],
            ),
        ], name="WCS-WAVE")
        with fits.HDUList([fits.PrimaryHDU(), wave_hdu]) as hdul:
            wavelength = _wavelength_interpolator(hdul)
            self.assertAlmostEqual(wavelength(0.0, 0.0), 0.75)
            self.assertAlmostEqual(wavelength(20.0, 20.0), 0.90)

    def test_mosaic_inputs_hdu_is_used_as_exact_list_before_query(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure = root / "l2.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure)
            _write_mosaic_with_inputs(mosaic, [{
                "OBS_ID": "obs-1",
                "DETECTOR": 1,
                "LOCAL_PATH": str(exposure),
                "SHA256": sha256(exposure.read_bytes()).hexdigest(),
            }])
            image_set = _image_set(mosaic)
            config = SpherexMosaicPSFSynthesisConfig(
                query_if_missing=True,
                network_policy="cache",
                artifact_dir=root / "artifacts",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
                progress=False,
            )
            with mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf._query_irsa_exposures",
                side_effect=AssertionError("local exact INPUTS must not query SIA"),
            ):
                result = build_spherex_mosaic_psf_manifest(image_set, config)

            snapshot = json.loads(
                result.exposure_snapshot_path.read_text(encoding="utf-8")
            )["groups"][0]
            self.assertEqual(snapshot["selection"], "exact")
            self.assertEqual(snapshot["source"], "mosaic_inputs")
            self.assertEqual(snapshot["source_hdu"], "INPUTS")
            self.assertEqual(snapshot["exposures"][0]["exposure_id"], "obs-1:D1")

    def test_embedded_remote_inputs_aggregate_all_sample_cutouts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure = root / "source.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure)
            payload = exposure.read_bytes()
            access_url = (
                "https://irsa.ipac.caltech.edu/ibe/data/spherex/qr3/"
                "level2/test/1/l2.fits"
            )
            _write_mosaic_with_inputs(mosaic, [{
                "OBS_ID": "obs-remote",
                "DETECTOR": 1,
                "ACCESS_URL": access_url,
                "SHA256": sha256(payload).hexdigest(),
            }])
            image_set = _image_set(mosaic)
            config = SpherexMosaicPSFSynthesisConfig(
                network_policy="cache",
                artifact_dir=root / "artifacts",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
                progress=False,
            )
            query_record = {
                "exposure_id": "query-id",
                "path": None,
                "access_url": access_url,
                "detector": 1,
                "release": "spherex_qr3",
                "sha256": None,
                "_query_sample_indices": [0, 1, 2, 3, 4],
            }
            with mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf._query_irsa_exposures",
                return_value=[query_record],
            ), mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf._iter_download_chunks",
                side_effect=lambda *args, **kwargs: iter([payload]),
            ) as downloader:
                result = build_spherex_mosaic_psf_manifest(image_set, config)

            self.assertEqual(downloader.call_count, 1)
            snapshot = json.loads(
                result.exposure_snapshot_path.read_text(encoding="utf-8")
            )["groups"][0]
            self.assertEqual(snapshot["coverage_mapping"], "sia2-exact-intersection")
            cutouts = snapshot["exposures"][0]["cutouts"]
            self.assertEqual(len(cutouts), 1)
            self.assertEqual(cutouts[0]["sample_indices"], [0, 1, 2, 3, 4])

    def test_download_retries_transient_error_with_backoff(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = b"SIMPLE  =                    T" + b" " * 3000
            config = SpherexMosaicPSFSynthesisConfig(
                network_policy="cache",
                cache_dir=directory,
                progress=False,
                download_retries=1,
                retry_backoff_seconds=0,
            )
            with mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf._iter_download_chunks",
                side_effect=[URLError("temporary"), iter([payload])],
            ) as downloader:
                path, digest = _download_to_cache(
                    "https://irsa.ipac.caltech.edu/ibe/data/spherex/qr3/l2.fits",
                    config,
                )
            self.assertEqual(downloader.call_count, 2)
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(digest, sha256(payload).hexdigest())

    def test_materialization_stops_submitting_after_first_failure(self):
        records = [
            {"exposure_id": f"e{index}"}
            for index in range(5)
        ]
        skies = SkyCoord(
            ra=np.linspace(10.0, 10.1, 5) * u.deg,
            dec=np.linspace(20.0, 20.1, 5) * u.deg,
        )
        config = SpherexMosaicPSFSynthesisConfig(
            max_workers=1,
            progress=False,
        )
        with mock.patch(
            "Spec7DT.handlers.spherex_mosaic_psf._materialize_one",
            side_effect=RuntimeError("fatal download"),
        ) as materialize, self.assertRaisesRegex(RuntimeError, "fatal download"):
            _materialize_exposures(records, config, skies)
        self.assertEqual(materialize.call_count, 1)

    def test_materialization_reports_progress(self):
        records = [
            {"exposure_id": "e1"},
            {"exposure_id": "e2"},
        ]
        config = SpherexMosaicPSFSynthesisConfig(
            max_workers=1,
            progress=True,
        )
        progress = mock.MagicMock()
        progress.add_task.return_value = 7
        with mock.patch(
            "Spec7DT.handlers.spherex_mosaic_psf.Progress",
            return_value=progress,
        ), mock.patch(
            "Spec7DT.handlers.spherex_mosaic_psf._materialize_one",
            side_effect=lambda record, *_: dict(record),
        ):
            result = _materialize_exposures(records, config, None)
        self.assertEqual(len(result), 2)
        progress.add_task.assert_called_once_with(
            "SPHEREx PSF Level-2 downloads",
            total=2,
        )
        self.assertEqual(progress.update.call_count, 2)
        progress.stop.assert_called_once()

    def test_explicit_level2_list_builds_provider_ready_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure1 = root / "l2-a.fits"
            exposure2 = root / "l2-b.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure1)
            _write_level2(exposure2)
            fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()).writeto(mosaic)
            image_set = _image_set(mosaic)
            config = SpherexMosaicPSFSynthesisConfig(
                exposure_list={
                    "schema_version": 1,
                    "product_group_id": "mosaic-group",
                    "selection": "exact",
                    "data_collection": "spherex_qr3",
                    "exposures": [
                        {"exposure_id": "a", "path": str(exposure1), "detector": 1},
                        {"exposure_id": "b", "path": str(exposure2), "detector": 1},
                    ],
                },
                artifact_dir=root / "artifacts",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            result = build_spherex_mosaic_psf_manifest(image_set, config)

            self.assertTrue(result.manifest_path.is_file())
            self.assertTrue(result.exposure_snapshot_path.is_file())
            self.assertEqual(len(result.artifact_paths), 1)
            model = result.manifest["models"][0]
            self.assertEqual(model["selector"]["product_id"], "mosaic-m753")
            self.assertEqual(len(model["spatial_validation"]["samples"]), 5)
            with fits.open(result.artifact_paths[0]) as hdul:
                self.assertEqual(len(hdul), 6)
                self.assertAlmostEqual(float(np.sum(hdul[0].data)), 1.0, places=6)
                self.assertGreaterEqual(float(np.min(hdul[0].data)), 0.0)

            safe = SafePSFConfig(
                psf_manifest=result.manifest_path,
                mosaic_synthesis=config,
            )
            product = SafePointSpreadFunction.extract(
                image_set.data["G"]["SPHEREx"]["m753"],
                image_set.header["G"]["SPHEREx"]["m753"],
                "G",
                "SPHEREx",
                "m753",
                image_set,
                safe_psf_config=safe,
            )
            self.assertEqual(product.metadata["provider"], "external-manifest")
            ensemble = image_set._psf_ensembles["G"]["SPHEREx"]["m753"]
            self.assertEqual(len(ensemble.samples), 5)

    def test_wavelength_mismatch_is_aggregated_and_publishes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure = root / "l2.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure, wavelength=1.1)
            fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()).writeto(mosaic)
            image_set = _image_set(mosaic)
            config = SpherexMosaicPSFSynthesisConfig(
                exposure_list=[{"exposure_id": "bad-wave", "path": str(exposure)}],
                artifact_dir=root / "artifacts",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            with self.assertRaisesRegex(SpherexMosaicPSFBuildError, "no Level-2 exposure"):
                build_spherex_mosaic_psf_manifest(image_set, config)
            self.assertEqual(list((root / "artifacts").glob("*/psf_manifest.json")), [])

    def test_candidate_exposure_list_requires_matching_nhits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure = root / "l2.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure)
            fits.HDUList([
                fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()),
                fits.ImageHDU(np.full((21, 21), 2, dtype=np.int16), name="NHITS"),
            ]).writeto(mosaic)
            image_set = _image_set(mosaic)
            product = image_set.product_metadata["G"]["SPHEREx"]["m753"]
            product.provenance["nhits_hdu"] = "NHITS"
            config = SpherexMosaicPSFSynthesisConfig(
                exposure_list={
                    "selection": "candidate",
                    "product_group_id": "mosaic-group",
                    "exposures": [{"exposure_id": "a", "path": str(exposure)}],
                },
                artifact_dir=root / "artifacts",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            with self.assertRaisesRegex(SpherexMosaicPSFBuildError, "NHITS mismatch") as raised:
                build_spherex_mosaic_psf_manifest(image_set, config)
            self.assertEqual(len(raised.exception.failures), 5)
            self.assertTrue(all("sample-" in key for key in raised.exception.failures))

    def test_explicit_list_never_queries_and_offline_rejects_query_mode(self):
        with self.assertRaisesRegex(ValueError, "network_policy='cache'"):
            SpherexMosaicPSFSynthesisConfig(query_if_missing=True)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure = root / "l2.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure)
            fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()).writeto(mosaic)
            image_set = _image_set(mosaic)
            config = SpherexMosaicPSFSynthesisConfig(
                exposure_list=[{"exposure_id": "explicit", "path": str(exposure)}],
                query_if_missing=True,
                network_policy="cache",
                artifact_dir=root / "artifacts",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            with mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf._query_irsa_exposures",
                side_effect=AssertionError("query must not run"),
            ):
                build_spherex_mosaic_psf_manifest(image_set, config)

    def test_existing_manifest_takes_precedence_without_synthesis(self):
        existing = {
            "schema_version": 2,
            "models": [{
                "selector": {
                    "product_id": "mosaic-m753",
                    "facility": "SPHEREx",
                    "channel": "m753",
                },
                "representation": {"path": "/tmp/user-psf.fits", "hdu": 0},
                "applicability": "output_product",
            }],
        }
        generated = {
            "schema_version": 2,
            "models": [{
                "selector": {
                    "product_id": "mosaic-m753",
                    "facility": "SPHEREx",
                    "channel": "m753",
                },
                "representation": {"path": "/tmp/generated.fits", "hdu": 0},
            }],
        }
        merged = merge_psf_manifests(existing, generated)
        self.assertEqual(len(merged["models"]), 1)
        self.assertEqual(merged["models"][0]["representation"]["path"], "/tmp/user-psf.fits")

    def test_checkpoint_copies_generated_snapshot_manifest_and_psf(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure = root / "l2.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure)
            fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()).writeto(mosaic)
            image_set = _image_set(mosaic)
            synthesis = SpherexMosaicPSFSynthesisConfig(
                exposure_list=[{"exposure_id": "a", "path": str(exposure)}],
                artifact_dir=root / "generated",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            result = build_spherex_mosaic_psf_manifest(image_set, synthesis)
            image_set._spherex_psf_builds = [result]
            safe = SafePSFConfig(
                psf_manifest=merge_psf_manifests(None, result.manifest_path),
                mosaic_synthesis=synthesis,
            )
            manager = CheckpointManager.create(
                image_set,
                settings={"safe_psf_config": asdict(safe)},
                step_plan=[],
                checkpoint_dir=root / "checkpoints",
            )
            manifest_path = next(iter(manager.output_dirs.values())) / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], 3)
            record = manifest["psf_synthesis"][0]
            checkpoint_root = manifest_path.parent
            self.assertTrue((checkpoint_root / record["manifest"]).is_file())
            self.assertTrue((checkpoint_root / record["exposure_snapshot"]).is_file())
            self.assertTrue(all((checkpoint_root / path).is_file() for path in record["artifacts"]))
            restored_settings = CheckpointManager.resume(manifest_path).settings
            representation = restored_settings["safe_psf_config"]["psf_manifest"]["models"][0]["representation"]
            self.assertTrue(str(representation["path"]).startswith(str(checkpoint_root)))

    def test_pipeline_preflight_reuses_the_public_builder_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure = root / "l2.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure)
            fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()).writeto(mosaic)
            image_set = _image_set(mosaic)
            synthesis = SpherexMosaicPSFSynthesisConfig(
                exposure_list=[{"exposure_id": "a", "path": str(exposure)}],
                artifact_dir=root / "generated",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            standalone = build_spherex_mosaic_psf_manifest(image_set, synthesis)
            captured = {}

            def fake_execute(pipeline, *args, **kwargs):
                captured["config"] = pipeline.pipeline_steps[0]["config"]["safe_psf_config"]
                return pipeline.galaxy_image_set

            with mock.patch.object(
                pipeline_module.Filters,
                "ensure_filters_for_image_set",
            ), mock.patch.object(
                pipeline_module.ImageProcessingPipeline,
                "execute",
                fake_execute,
            ), mock.patch.object(
                pipeline_module.inputGenerator,
                "dataframe_generator",
                return_value=None,
            ):
                pipeline_module.execute_pipeline(
                    image_set,
                    "goyangyi",
                    processes=self._psf_only_processes(),
                    psf_strategy="safe",
                    safe_psf_config=SafePSFConfig(mosaic_synthesis=synthesis),
                )

            automatic = image_set._spherex_psf_builds[-1]
            self.assertEqual(
                automatic.manifest["build_digest"],
                standalone.manifest["build_digest"],
            )
            representation = captured["config"].psf_manifest["models"][0]["representation"]
            np.testing.assert_array_equal(
                fits.getdata(representation["path"], representation["hdu"]),
                fits.getdata(standalone.artifact_paths[0], 0),
            )

    def test_pipeline_does_not_synthesize_a_band_covered_by_user_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mosaic = root / "mosaic.fits"
            psf = root / "user-psf.fits"
            fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()).writeto(mosaic)
            fits.PrimaryHDU(_gaussian(21, 2.0).astype(np.float32)).writeto(psf)
            image_set = _image_set(mosaic)
            manifest = {
                "schema_version": 2,
                "models": [{
                    "selector": {
                        "product_id": "mosaic-m753",
                        "facility": "SPHEREx",
                        "channel": "m753",
                        "valid_region": [6.0, 6.0, 14.0, 14.0],
                    },
                    "representation": {
                        "path": str(psf),
                        "hdu": 0,
                        "pixel_scale_arcsec": 1.0,
                    },
                    "applicability": "output_product",
                    "spatial_validation": {
                        "metrics": {
                            "spatial_r80_spread": 0.0,
                            "spatial_ee_max": 0.0,
                            "spatial_l1_max": 0.0,
                            "spatial_centroid_max": 0.0,
                        },
                    },
                }],
            }
            synthesis = SpherexMosaicPSFSynthesisConfig(
                exposure_list=None,
                artifact_dir=root / "generated",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )

            def fake_execute(pipeline, *args, **kwargs):
                return pipeline.galaxy_image_set

            with mock.patch.object(
                pipeline_module.Filters,
                "ensure_filters_for_image_set",
            ), mock.patch.object(
                pipeline_module.ImageProcessingPipeline,
                "execute",
                fake_execute,
            ), mock.patch.object(
                pipeline_module.inputGenerator,
                "dataframe_generator",
                return_value=None,
            ), mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf.build_spherex_mosaic_psf_manifest",
                side_effect=AssertionError("covered band must not be synthesized"),
            ):
                pipeline_module.execute_pipeline(
                    image_set,
                    "goyangyi",
                    processes=self._psf_only_processes(),
                    psf_strategy="safe",
                    safe_psf_config=SafePSFConfig(
                        psf_manifest=manifest,
                        mosaic_synthesis=synthesis,
                    ),
                )

    def test_remote_cutouts_use_content_cache_and_replay_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exposure = root / "source.fits"
            mosaic = root / "mosaic.fits"
            _write_level2(exposure)
            payload = exposure.read_bytes()
            fits.PrimaryHDU(np.ones((21, 21), dtype=np.float32), header=_header()).writeto(mosaic)
            image_set = _image_set(mosaic)
            exposure_list = [{
                "exposure_id": "remote-a",
                "access_url": "https://irsa.ipac.caltech.edu/ibe/data/spherex/l2-a.fits",
            }]
            first_config = SpherexMosaicPSFSynthesisConfig(
                exposure_list=exposure_list,
                network_policy="cache",
                artifact_dir=root / "generated",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            with mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf._iter_download_chunks",
                side_effect=lambda *args, **kwargs: iter([payload]),
            ) as downloader:
                first = build_spherex_mosaic_psf_manifest(image_set, first_config)
            self.assertEqual(downloader.call_count, 1)
            snapshot = json.loads(first.exposure_snapshot_path.read_text(encoding="utf-8"))
            cutouts = snapshot["groups"][0]["exposures"][0]["cutouts"]
            self.assertEqual(len(cutouts), 1)
            self.assertEqual(cutouts[0]["sample_indices"], [0, 1, 2, 3, 4])
            self.assertIn("/downloads/sha256/", cutouts[0]["path"])

            offline_config = SpherexMosaicPSFSynthesisConfig(
                exposure_list=exposure_list,
                network_policy="offline",
                artifact_dir=root / "generated",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            with mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf._iter_download_chunks",
                side_effect=AssertionError("offline replay must not use HTTP"),
            ):
                second = build_spherex_mosaic_psf_manifest(image_set, offline_config)
            self.assertEqual(first.manifest["build_digest"], second.manifest["build_digest"])
            np.testing.assert_array_equal(
                fits.getdata(first.artifact_paths[0]),
                fits.getdata(second.artifact_paths[0]),
            )

            changed = SpherexMosaicPSFSynthesisConfig(
                exposure_list=[{
                    "exposure_id": "remote-a",
                    "access_url": "https://irsa.ipac.caltech.edu/ibe/data/spherex/changed.fits",
                }],
                network_policy="offline",
                artifact_dir=root / "changed-artifacts",
                cache_dir=root / "cache",
                tile_bounds={"mosaic-group": (6.0, 6.0, 14.0, 14.0)},
            )
            with mock.patch(
                "Spec7DT.handlers.spherex_mosaic_psf._iter_download_chunks",
                side_effect=AssertionError("URL pin failure must occur before HTTP"),
            ), self.assertRaisesRegex(SpherexMosaicPSFBuildError, "access_url changed"):
                build_spherex_mosaic_psf_manifest(image_set, changed)


if __name__ == "__main__":
    unittest.main()
