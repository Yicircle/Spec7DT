import json
from hashlib import sha256
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.signal import fftconvolve

from Spec7DT.psf.models import (
    ImageProductMetadata,
    PSFEnsemble,
    PSFRequest,
    PSFSample,
    ResolvedPSF,
)
from Spec7DT.psf.providers import PSFProviderRegistry
from Spec7DT.handlers.spherex_psf import SpherexEPSFProvider
from Spec7DT.reduction.PSF import PointSpreadFunction
from Spec7DT.reduction.PSF_safe import (
    PSFMatchError,
    PSFMatchResult,
    SafePSFConfig,
    SafePointSpreadFunction,
    _psf_statistics,
    _validate_psf,
    read_psf_artifact,
    write_psf_artifact,
)
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils.checkpoint import CheckpointManager
from Spec7DT.utils import pipeline as pipeline_module


def _gaussian(size, sigma, ellipticity=1.0):
    y, x = np.mgrid[-size // 2 + 1:size // 2 + 1, -size // 2 + 1:size // 2 + 1]
    result = np.exp(-0.5 * ((x / sigma) ** 2 + (y / (sigma * ellipticity)) ** 2))
    return result / result.sum()


def _header(pixel_scale_arcsec=1.0):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [17.0, 17.0]
    wcs.wcs.cdelt = [-pixel_scale_arcsec / 3600.0, pixel_scale_arcsec / 3600.0]
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs.to_header()


def _write_spherex_level2(
    path,
    *,
    version="7.0",
    include_epsf=True,
    cutout=False,
    epsf_rows=None,
):
    image_header = _header(6.15)
    image_header["FILTER"] = "m753"
    image_header["DETECTOR"] = 1
    image_header["SEEING"] = 12.0
    if cutout:
        image_header["CRPIX1A"] = -89.0
        image_header["CRPIX2A"] = -89.0
    primary = fits.Header({"TELESCOP": "SPHEREx", "VERSION": version, "DETECTOR": 1})
    hdus = [
        fits.PrimaryHDU(header=primary),
        fits.ImageHDU(np.zeros((21, 21), dtype=np.float32), header=image_header, name="IMAGE"),
    ]
    if include_epsf:
        if epsf_rows is None:
            epsf_rows = [(0, 0, 10.0, 10.0, _gaussian(33, 3.0))]
        table = fits.BinTableHDU.from_columns([
            fits.Column(name="BINX", format="J", array=[row[0] for row in epsf_rows]),
            fits.Column(name="BINY", format="J", array=[row[1] for row in epsf_rows]),
            fits.Column(name="XCENTER", format="E", array=[row[2] for row in epsf_rows]),
            fits.Column(name="YCENTER", format="E", array=[row[3] for row in epsf_rows]),
            fits.Column(
                name="EPSF",
                format="1089D",
                dim="(33,33)",
                array=[row[4] for row in epsf_rows],
            ),
        ], name="EPSF")
        table.header["OVSMPX"] = 5
        table.header["OVSMPY"] = 5
        table.header["DETCOORD"] = "sky"
        hdus.append(table)
    else:
        hdus.append(fits.ImageHDU(np.ones((101, 101, 1)), name="PSF"))
    fits.HDUList(hdus).writeto(path)


class TestSafePSF(unittest.TestCase):
    def test_generic_core_contains_no_mission_product_conditions(self):
        source_root = Path(__file__).parents[1] / "src" / "Spec7DT"
        paths = [
            source_root / "reduction" / "PSF_safe.py",
            source_root / "psf" / "models.py",
            source_root / "psf" / "providers.py",
            source_root / "psf" / "render.py",
        ]
        for path in paths:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("SPHEREx", text, path)
            self.assertNotIn("SRCEXT", text, path)

    def test_generic_table_probe_and_provider_protocol_are_mission_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generic.fits"
            epsf = _gaussian(9, 1.0).astype(np.float32)
            epsf_hdu = fits.BinTableHDU.from_columns([
                fits.Column(
                    name="PROFILE",
                    format=f"{epsf.size}E",
                    dim=f"({epsf.shape[1]},{epsf.shape[0]})",
                    array=[epsf],
                )
            ], name="EPSF")
            fits.HDUList([
                fits.PrimaryHDU(header=fits.Header({
                    "TELESCOP": "GENERIC",
                    "DETECTOR": 1,
                })),
                fits.ImageHDU(np.zeros((9, 9), dtype=np.float32), header=_header(), name="IMAGE"),
                epsf_hdu,
            ]).writeto(path)
            _, header, metadata = GalaxyImageSet._read_fits_image(
                path,
                return_product_metadata=True,
            )
            self.assertEqual(metadata.embedded_psf["type"], "embedded_candidates")
            self.assertEqual(
                metadata.embedded_psf["candidates"][0]["representation"],
                "binary_table",
            )
            self.assertIsNotNone(metadata.output_wcs)

            class GenericProvider:
                name = "generic-test-provider"

                @staticmethod
                def match(request, config):
                    return 100

                @staticmethod
                def resolve(request, config):
                    sigma = 1.0 if request.product.product_kind == "exposure" else 1.5
                    model = _validate_psf(
                        _gaussian(15, sigma),
                        1.0,
                        f"generic-{request.product.product_kind}",
                        edge_tolerance=1e-4,
                    )
                    return ResolvedPSF(
                        model,
                        PSFEnsemble([PSFSample(model)]),
                        "generic-test-provider",
                    )

            registry = PSFProviderRegistry([GenericProvider()])
            for kind in ("exposure", "coadd"):
                product = ImageProductMetadata(
                    product_kind=kind,
                    facility="GENERIC",
                    channel="g",
                    source_path=str(path),
                    embedded_psf=metadata.embedded_psf if kind == "exposure" else None,
                    requires_output_effective_psf=kind == "coadd",
                )
                resolved = registry.resolve(
                    PSFRequest(
                        product=product,
                        galaxy="G",
                        observatory="GENERIC",
                        band="g",
                        image_shape=(9, 9),
                        header=header,
                    ),
                    object(),
                )
                self.assertEqual(resolved.provider, "generic-test-provider")

    @staticmethod
    def _pipeline_step_ids(*, psf_strategy=None, psfconv_config=None):
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image_set.add_array(
            np.zeros((9, 9), dtype=np.float32),
            _header(),
            galaxy_name="NGC1",
            observatory="TEST",
            band="g",
            error=np.ones((9, 9), dtype=np.float32),
            ensure_filter=False,
        )
        disabled = {
            name: False
            for name in (
                "background", "psf", "psfconv", "register", "trim", "unit",
                "dered", "mask", "skyinter", "bin", "cutout",
            )
        }
        disabled.update(psf=True, psfconv=True)
        captured = []

        def fake_execute(pipeline, *args, **kwargs):
            captured.extend(step["id"] for step in pipeline.pipeline_steps)
            return pipeline.galaxy_image_set

        with mock.patch.object(
            pipeline_module.Filters, "ensure_filters_for_image_set"
        ), mock.patch.object(
            pipeline_module.ImageProcessingPipeline, "execute", fake_execute
        ), mock.patch.object(
            pipeline_module.inputGenerator, "dataframe_generator", return_value=None
        ):
            pipeline_module.execute_pipeline(
                image_set,
                "goyangyi",
                processes=disabled,
                psf_strategy=psf_strategy,
                psfconv_config=psfconv_config,
            )
        return captured

    def test_pipeline_defaults_to_safe_and_keeps_legacy_compatibility(self):
        self.assertEqual(
            self._pipeline_step_ids(),
            ["psf_extract", "psf_prepare", "psf_convolve"],
        )
        self.assertEqual(
            self._pipeline_step_ids(psf_strategy="legacy"),
            ["psf_extract", "psf_convolve"],
        )
        self.assertEqual(
            self._pipeline_step_ids(psfconv_config={}),
            ["psf_extract", "psf_convolve"],
        )

    def test_legacy_public_class_is_unchanged_and_available(self):
        kernel = PointSpreadFunction.gaussian_matching_kernel(
            _header(), sigma_arcsec=1.0, truncate=4.0
        )
        self.assertGreaterEqual(kernel.min(), 0.0)
        self.assertAlmostEqual(float(kernel.sum()), 1.0, places=6)

    def test_positive_kernel_matches_broader_gaussian(self):
        config = SafePSFConfig(
            kernel_regularization=(1e-2,),
            max_kernel_size=31,
            kernel_edge_tolerance=5e-3,
            encircled_energy_tolerance=0.02,
            l1_tolerance=0.04,
        )
        source = _validate_psf(_gaussian(31, 1.5), 1.0, "source", edge_tolerance=1e-6)
        target = _validate_psf(_gaussian(31, 3.0), 1.0, "target", edge_tolerance=5e-6)
        kernel, _, _, metrics = SafePointSpreadFunction._match_one(
            source, target, 1.0, config
        )
        self.assertGreaterEqual(float(kernel.min()), -1e-8)
        self.assertAlmostEqual(float(kernel.sum()), 1.0, places=6)
        self.assertLess(metrics["ee_max_error"], config.encircled_energy_tolerance)
        self.assertLess(metrics["l1_error"], config.l1_tolerance)

    def test_strict_convolution_has_no_ringing_and_invalidates_edges(self):
        config = SafePSFConfig()
        engine = __import__(
            "Spec7DT.reduction.PSF", fromlist=["PSFConvolutionEngine"]
        ).PSFConvolutionEngine(config.convolution_config())
        image = np.zeros((33, 33), dtype=np.float32)
        image[16, 16] = 1.0
        kernel = _gaussian(9, 1.5).astype(np.float32)
        result = SafePointSpreadFunction._strict_convolve(
            engine, image, kernel, config.support_tolerance
        )
        self.assertGreaterEqual(float(np.nanmin(result)), -1e-8)
        self.assertTrue(np.isnan(result[0, 0]))
        self.assertAlmostEqual(float(np.nansum(result)), 1.0, places=5)

    def test_safe_convolution_propagates_variance_and_writes_provenance(self):
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        image = np.zeros((25, 25), dtype=np.float32)
        image[12, 12] = 1.0
        error = np.full_like(image, 2.0)
        header = _header()
        image_set.add_array(
            image,
            header,
            galaxy_name="NGC1",
            observatory="TEST",
            band="g",
            error=error,
            ensure_filter=False,
        )
        model = _validate_psf(_gaussian(21, 1.0), 1.0, "input", edge_tolerance=1e-5)
        target = _validate_psf(_gaussian(21, 1.5), 1.0, "target", edge_tolerance=1e-5)
        kernel = _gaussian(5, 0.8).astype(np.float32)
        matched = np.asarray(fftconvolve(model.data, kernel, mode="same"), dtype=np.float32)
        result = PSFMatchResult(
            model,
            target,
            kernel,
            matched,
            {"l1_error": 0.01, "ee_max_error": 0.005},
        )
        image_set._psf_match = {"NGC1": {"TEST": {"g": result}}}
        SafePointSpreadFunction.convolution(
            image,
            header,
            error,
            "NGC1",
            "TEST",
            "g",
            image_set,
        )
        expected_center = 2.0 * np.sqrt(np.sum(kernel.astype(float) ** 2))
        self.assertAlmostEqual(
            float(image_set.error["NGC1"]["TEST"]["g"][12, 12]),
            expected_center,
            places=5,
        )
        output_header = image_set.header["NGC1"]["TEST"]["g"]
        self.assertEqual(output_header["PSFMODE"], "SAFE")
        self.assertTrue(output_header["PSFMATCH"])

    def test_spherex_mosaic_requires_effective_manifest_model(self):
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        header = _header(6.15)
        image_set.add_array(
            np.zeros((33, 33), dtype=np.float32),
            header,
            galaxy_name="NGC1",
            observatory="SPHEREx",
            band="m753",
            ensure_filter=False,
            product_metadata=ImageProductMetadata(
                product_kind="coadd",
                facility="SPHEREx",
                channel="m753",
                requires_output_effective_psf=True,
            ),
        )
        SafePointSpreadFunction.extract(
            image_set.data["NGC1"]["SPHEREx"]["m753"],
            header,
            "NGC1",
            "SPHEREx",
            "m753",
            image_set,
            safe_psf_config=SafePSFConfig(),
        )
        with self.assertRaises(PSFMatchError):
            SafePointSpreadFunction.prepare(image_set, SafePSFConfig())

    def test_qr3_embedded_epsf_builds_all_phase_and_tile_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "NGC1-SPHEREx-m753.fits"
            _write_spherex_level2(path)
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            image_set.add_image(path)
            metadata = image_set.product_metadata["NGC1"]["SPHEREx"]["m753"]
            self.assertEqual(metadata.product_kind, "exposure")
            self.assertEqual(metadata.embedded_psf["type"], "oversampled_table")
            image = image_set.data["NGC1"]["SPHEREx"]["m753"]
            header = image_set.header["NGC1"]["SPHEREx"]["m753"]
            product = SafePointSpreadFunction.extract(
                image,
                header,
                "NGC1",
                "SPHEREx",
                "m753",
                image_set,
                safe_psf_config=SafePSFConfig(),
            )
            self.assertEqual(product.metadata["provider"], "spherex-level2-epsf")
            ensemble = image_set._psf_ensembles["NGC1"]["SPHEREx"]["m753"]
            self.assertEqual(len(ensemble.samples), 125)
            self.assertEqual(len({sample.phase for sample in ensemble.samples}), 25)
            SafePointSpreadFunction.prepare(image_set, SafePSFConfig())
            result = image_set.psf_match["NGC1"]["SPHEREx"]["m753"]
            self.assertEqual(result.kernel.shape, (1, 1))
            self.assertEqual(result.metrics["ensemble_samples"], 125.0)

    def test_level2_calibration_table_and_phase_ensemble_are_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epsf_D1.fits"
            _write_spherex_level2(path)
            product = ImageProductMetadata(
                product_kind="exposure",
                facility="SPHEREx",
                version="7.0",
                detector=1,
                channel="m753",
                source_path=str(path),
                sampling=6.15,
                embedded_psf={"type": "oversampled_table", "hdu": "EPSF"},
            )
            request = PSFRequest(
                product=product,
                galaxy="G",
                observatory="SPHEREx",
                band="m753",
                image_shape=(21, 21),
                header=_header(6.15),
            )
            provider = SpherexEPSFProvider(validator=_validate_psf)
            SpherexEPSFProvider._table_cache.clear()
            SpherexEPSFProvider._ensemble_cache.clear()
            original_open = fits.open
            with mock.patch(
                "Spec7DT.handlers.spherex_psf.fits.open",
                wraps=original_open,
            ) as open_mock:
                first = provider.resolve(request, SafePSFConfig())
                second = provider.resolve(request, SafePSFConfig())
            self.assertEqual(open_mock.call_count, 1)
            self.assertIs(first.representative, second.representative)
            self.assertIs(first.ensemble, second.ensemble)

    def test_qr2_requires_local_qr3_calibration_and_never_uses_old_psf(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            science_path = root / "NGC1-SPHEREx-m753.fits"
            calibration_path = root / "epsf_D1.fits"
            _write_spherex_level2(science_path, version="6.4", include_epsf=False)
            _write_spherex_level2(calibration_path, version="7.0", include_epsf=True)
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            image_set.add_image(science_path)
            image = image_set.data["NGC1"]["SPHEREx"]["m753"]
            header = image_set.header["NGC1"]["SPHEREx"]["m753"]

            missing = SafePointSpreadFunction.extract(
                image,
                header,
                "NGC1",
                "SPHEREx",
                "m753",
                image_set,
                safe_psf_config=SafePSFConfig(),
            )
            self.assertEqual(missing.metadata["source"], "unavailable")
            self.assertIn("local QR3 ePSF calibration", missing.metadata["failure"])

            registry = {
                "schema_version": 1,
                "calibrations": [{
                    "adapter": "spherex_l2_epsf",
                    "release": "qr3",
                    "detector": 1,
                    "path": str(calibration_path),
                    "hdu": "EPSF",
                    "checksum": sha256(calibration_path.read_bytes()).hexdigest(),
                }],
            }
            resolved = SafePointSpreadFunction.extract(
                image,
                header,
                "NGC1",
                "SPHEREx",
                "m753",
                image_set,
                safe_psf_config=SafePSFConfig(calibration_registry=registry),
            )
            self.assertEqual(resolved.metadata["provider"], "spherex-level2-epsf")

    def test_cutout_parent_coordinates_select_non_square_grid_zone(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "NGC1-SPHEREx-m753.fits"
            profile = _gaussian(33, 3.0)
            _write_spherex_level2(
                path,
                cutout=True,
                epsf_rows=[
                    (2, 20, 100.0, 100.0, profile),
                    (10, 40, 190.0, 190.0, profile),
                ],
            )
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            image_set.add_image(path)
            metadata = image_set.product_metadata["NGC1"]["SPHEREx"]["m753"]
            self.assertEqual(metadata.product_kind, "cutout")
            image = image_set.data["NGC1"]["SPHEREx"]["m753"]
            header = image_set.header["NGC1"]["SPHEREx"]["m753"]
            SafePointSpreadFunction.extract(
                image,
                header,
                "NGC1",
                "SPHEREx",
                "m753",
                image_set,
                safe_psf_config=SafePSFConfig(),
            )
            ensemble = image_set._psf_ensembles["NGC1"]["SPHEREx"]["m753"]
            self.assertEqual({sample.metadata["row"] for sample in ensemble.samples}, {0})
            self.assertEqual(ensemble.samples[0].model.provenance["binx"], 2)
            self.assertEqual(ensemble.samples[0].model.provenance["biny"], 20)

    def test_v2_manifest_validates_stationary_coadd_tile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            psf_path = root / "psf.fits"
            fits.PrimaryHDU(
                _gaussian(31, 2.0).astype(np.float32),
                header=fits.Header({"PSCALE": 1.0}),
            ).writeto(psf_path)
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            metadata = ImageProductMetadata(
                product_kind="coadd",
                facility="TEST",
                channel="g",
                source_path=str(root / "mosaic.fits"),
                requires_output_effective_psf=True,
            )
            image_set.add_array(
                np.zeros((33, 33), dtype=np.float32),
                _header(),
                galaxy_name="NGC1",
                observatory="TEST",
                band="g",
                product_metadata=metadata,
                ensure_filter=False,
            )
            positions = [(16, 16), (1, 1), (31, 1), (1, 31), (31, 31)]
            manifest = {
                "schema_version": 2,
                "models": [{
                    "selector": {"product_id": metadata.product_id, "channel": "g"},
                    "representation": {"path": str(psf_path), "hdu": 0},
                    "applicability": "output_product",
                    "spatial_validation": {
                        "samples": [
                            {"path": str(psf_path), "hdu": 0, "position": position}
                            for position in positions
                        ],
                    },
                }],
            }
            image = image_set.data["NGC1"]["TEST"]["g"]
            header = image_set.header["NGC1"]["TEST"]["g"]
            product = SafePointSpreadFunction.extract(
                image,
                header,
                "NGC1",
                "TEST",
                "g",
                image_set,
                safe_psf_config=SafePSFConfig(psf_manifest=manifest),
            )
            self.assertEqual(product.metadata["provider"], "external-manifest")
            self.assertEqual(product.metadata["spatial_r80_spread"], 0.0)

    def test_v2_manifest_rejects_spatially_variable_coadd_tile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            narrow = root / "narrow.fits"
            broad = root / "broad.fits"
            fits.PrimaryHDU(
                _gaussian(51, 1.5).astype(np.float32),
                header=fits.Header({"PSCALE": 1.0}),
            ).writeto(narrow)
            fits.PrimaryHDU(
                _gaussian(51, 4.0).astype(np.float32),
                header=fits.Header({"PSCALE": 1.0}),
            ).writeto(broad)
            metadata = ImageProductMetadata(
                product_kind="coadd",
                facility="TEST",
                channel="g",
                source_path=str(root / "mosaic.fits"),
                requires_output_effective_psf=True,
            )
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            image_set.add_array(
                np.zeros((33, 33), dtype=np.float32),
                _header(),
                galaxy_name="NGC1",
                observatory="TEST",
                band="g",
                product_metadata=metadata,
                ensure_filter=False,
            )
            manifest = {
                "schema_version": 2,
                "models": [{
                    "selector": {"product_id": metadata.product_id},
                    "representation": {"path": str(narrow)},
                    "applicability": "output_product",
                    "spatial_validation": {"samples": [
                        {"path": str(narrow), "position": [16, 16]},
                        {"path": str(narrow), "position": [1, 1]},
                        {"path": str(narrow), "position": [31, 1]},
                        {"path": str(narrow), "position": [1, 31]},
                        {"path": str(broad), "position": [31, 31]},
                    ]},
                }],
            }
            product = SafePointSpreadFunction.extract(
                image_set.data["NGC1"]["TEST"]["g"],
                image_set.header["NGC1"]["TEST"]["g"],
                "NGC1",
                "TEST",
                "g",
                image_set,
                safe_psf_config=SafePSFConfig(psf_manifest=manifest),
            )
            self.assertEqual(product.metadata["source"], "unavailable")
            self.assertIn("not stationary", product.metadata["failure"])

    def test_external_manifest_and_artifact_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            psf_path = root / "m753.fits"
            fits.PrimaryHDU(
                _gaussian(31, 2.0).astype(np.float32),
                header=fits.Header({"PSCALE": 1.0}),
            ).writeto(psf_path)
            manifest = root / "psf.json"
            manifest.write_text(json.dumps({
                "models": [{
                    "observatory": "SPHEREx",
                    "band": "m753",
                    "path": psf_path.name,
                    "kind": "effective_mosaic",
                }]
            }))
            config = SafePSFConfig(psf_manifest=manifest, kernel_edge_tolerance=1e-5)
            model = SafePointSpreadFunction._external_model("SPHEREx", "m753", config)
            fwhm, r50, r80 = _psf_statistics(model.data, model.pixel_scale_arcsec)
            target = type(model)(model.data.copy(), 1.0, fwhm, r50, r80, "target")
            result = PSFMatchResult(
                model,
                target,
                np.ones((1, 1), dtype=np.float32),
                model.data.copy(),
                {
                    "l1_error": 0.0,
                    "ee_max_error": 0.0,
                    "kernel_edge_mass": 0.0,
                    "kernel_centroid": 0.0,
                    "kernel_min": 1.0,
                    "kernel_sum_error": 0.0,
                },
            )
            artifact = root / "artifact.fits"
            write_psf_artifact(artifact, model, result)
            restored_model, restored_result = read_psf_artifact(artifact)
            np.testing.assert_allclose(restored_model.data, model.data)
            np.testing.assert_allclose(restored_result.kernel, result.kernel)
            self.assertEqual(restored_model.source, model.source)

    def test_checkpoint_restores_safe_model_and_kernel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "NGC1-TEST-g.fits"
            header = _header()
            data = np.zeros((17, 17), dtype=np.float32)
            fits.PrimaryHDU(data, header=header).writeto(source_path)
            image_set = GalaxyImageSet(auto_ensure_filters=False)
            image_set.add_array(
                data,
                header,
                galaxy_name="NGC1",
                observatory="TEST",
                band="g",
                error=np.ones_like(data),
                source_path=source_path,
                ensure_filter=False,
            )
            model = _validate_psf(
                _gaussian(21, 2.0), 1.0, "checkpoint-model", edge_tolerance=1e-5
            )
            model.provenance["provider"] = "checkpoint-test"
            result = PSFMatchResult(
                model,
                model,
                np.ones((1, 1), dtype=np.float32),
                model.data.copy(),
                {
                    "l1_error": 0.0,
                    "ee_max_error": 0.0,
                    "kernel_edge_mass": 0.0,
                    "kernel_centroid": 0.0,
                    "kernel_min": 1.0,
                    "kernel_sum_error": 0.0,
                },
            )
            image_set._safe_psf_models = {"NGC1": {"TEST": {"g": model}}}
            image_set._psf_match = {"NGC1": {"TEST": {"g": result}}}
            ensemble = PSFEnsemble([
                    PSFSample(model, position=(8.0, 8.0), phase=(0.0, 0.0), weight=0.6),
                    PSFSample(model, position=(2.0, 2.0), phase=(0.2, -0.2), weight=0.4),
                ], spatial_metrics={"spatial_l1_max": 0.012})
            image_set._psf_ensembles = {"NGC1": {"TEST": {"g": ensemble}}}
            image_set.psf = ("NGC1", "TEST", "g", model.fwhm_arcsec)
            step = {
                "id": "psf_prepare",
                "name": "Prepare Safe PSF Kernels",
                "scope": "image_set",
                "mutates": (),
            }
            manager = CheckpointManager.create(
                image_set,
                settings={"cat_type": "goyangyi"},
                step_plan=CheckpointManager.step_plan([step]),
                checkpoint_dir=root / "runs",
            )
            manager.complete_step(1, step)
            resumed = CheckpointManager.resume(manager.output_dirs["NGC1"])
            restored = resumed.image_set.psf_match["NGC1"]["TEST"]["g"]
            np.testing.assert_allclose(restored.kernel, result.kernel)
            np.testing.assert_allclose(restored.input_psf.data, model.data)
            restored_ensemble = resumed.image_set._psf_ensembles["NGC1"]["TEST"]["g"]
            self.assertEqual(len(restored_ensemble.samples), 2)
            self.assertEqual(restored_ensemble.samples[1].phase, (0.2, -0.2))
            self.assertEqual(restored.input_psf.provenance["provider"], "checkpoint-test")
            self.assertEqual(restored_ensemble.spatial_metrics["spatial_l1_max"], 0.012)
            restored_product = resumed.image_set.product_metadata["NGC1"]["TEST"]["g"]
            self.assertEqual(restored_product.product_id, image_set.product_metadata["NGC1"]["TEST"]["g"].product_id)


if __name__ == "__main__":
    unittest.main()
