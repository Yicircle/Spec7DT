import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import warnings
from unittest import mock

import numpy as np
from astropy.io import fits

from Spec7DT.reduction import background as background_module
from Spec7DT.reduction.background import (
    BackgroundConfig,
    backgroundSubtraction,
    residualBackgroundSubtraction,
)
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils import pipeline as pipeline_module
from Spec7DT.utils.checkpoint import CheckpointManager


def _model(image, config=None):
    image = np.asarray(image, dtype=np.float32)
    return background_module._make_background_model(
        image,
        background_module._coverage_mask(image),
        "synthetic",
        config or BackgroundConfig(),
    )


def _coordinates(shape=(256, 256)):
    y, x = np.indices(shape)
    x_norm = 2.0 * x / (shape[1] - 1.0) - 1.0
    y_norm = 2.0 * y / (shape[0] - 1.0) - 1.0
    return y, x, y_norm, x_norm


def _image_set(image, error=None):
    image = np.asarray(image, dtype=np.float32)
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set._data = {"G1": {"OBS": {"B": image.copy()}}}
    image_set._header = {"G1": {"OBS": {"B": fits.Header()}}}
    image_set._error = {"G1": {"OBS": {"B": error}}}
    image_set._error_source = {
        "G1": {"OBS": {"B": "missing" if error is None else "file"}}
    }
    image_set._files = {"G1": {"OBS": {"B": "/input/G1-OBS-B.fits"}}}
    image_set._cutout_shape = {"G1": {"OBS": {"B": set()}}}
    image_set._psf = {"G1": {"OBS": {"B": 1.0}}}
    return image_set


def test_background_config_has_automatic_zero_config_defaults():
    config = BackgroundConfig()
    assert config.mode == "auto"
    assert config.post_residual is True
    assert config.error_mode == "local_rms"
    assert config.fallback == "global_rms"


def test_auto_selects_minimum_complexity_for_constant_plane_and_curvature():
    rng = np.random.default_rng(31)
    _, _, y_norm, x_norm = _coordinates()
    noise = rng.normal(0.0, 1.0, x_norm.shape)

    constant = _model(100.0 + noise)
    plane = _model(100.0 + 4.0 * x_norm + 3.0 * y_norm + noise)
    curved = _model(100.0 + 8.0 * x_norm**2 + 6.0 * y_norm**2 + noise)

    assert constant.diagnostics["algorithm"] == "constant"
    assert plane.diagnostics["algorithm"] == "plane"
    assert curved.diagnostics["algorithm"] == "mesh"
    assert curved.diagnostics["box_size"] == (32, 32)


def test_source_mask_preserves_extended_source_aperture_flux_within_two_percent():
    rng = np.random.default_rng(4)
    y, x, _, _ = _coordinates()
    source = 50.0 * np.exp(-((x - 128) ** 2 + (y - 128) ** 2) / (2.0 * 18.0**2))
    source[45, 200] += 200.0
    noise = rng.normal(0.0, 0.5, source.shape)
    image = 100.0 + source + noise
    model = _model(image)
    corrected = image - np.asarray(model.background)
    aperture = (x - 128) ** 2 + (y - 128) ** 2 <= 45**2
    measured = np.sum(corrected[aperture])
    expected = np.sum((source + noise)[aperture])

    assert abs(measured - expected) / np.sum(source[aperture]) < 0.02


def test_low_sky_fraction_falls_back_to_finite_coverage_median():
    image = np.arange(1, 129 * 129 + 1, dtype=np.float32).reshape(129, 129)
    with mock.patch.object(
        background_module,
        "_source_mask",
        return_value=np.ones(image.shape, dtype=bool),
    ), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _model(image)

    assert model.diagnostics["algorithm"] == "constant"
    assert model.diagnostics["fallback_reason"] == "no unmasked sky"
    assert np.isclose(np.asarray(model.background)[0, 0], np.median(image))
    assert any("no unmasked sky" in str(item.message) for item in caught)


def test_zero_nan_coverage_is_preserved_and_provided_error_is_unchanged():
    rng = np.random.default_rng(7)
    image = (20.0 + rng.normal(0.0, 0.5, (128, 128))).astype(np.float32)
    image[0, :] = 0.0
    image[1, 3] = np.nan
    supplied_error = np.full(image.shape, 2.5, dtype=np.float32)
    image_set = _image_set(image, supplied_error.copy())

    backgroundSubtraction(
        image_set,
        image_set.data["G1"]["OBS"]["B"],
        "G1",
        "OBS",
        "B",
        header=image_set.header["G1"]["OBS"]["B"],
        error_data=image_set.error["G1"]["OBS"]["B"],
    )

    result = image_set.data["G1"]["OBS"]["B"]
    assert np.all(result[0, :] == 0.0)
    assert np.isnan(result[1, 3])
    np.testing.assert_array_equal(image_set.error["G1"]["OBS"]["B"], supplied_error)
    assert "BKGALG" in image_set.header["G1"]["OBS"]["B"]


def test_background2d_failure_keeps_automatic_processing_operational():
    rng = np.random.default_rng(9)
    _, _, y_norm, x_norm = _coordinates((128, 128))
    image = 50.0 + 5.0 * x_norm**2 + 4.0 * y_norm**2
    image += rng.normal(0.0, 1.0, image.shape)

    with mock.patch.object(
        background_module,
        "Background2D",
        side_effect=ValueError("synthetic mesh failure"),
    ):
        model = _model(image)

    assert model.diagnostics["algorithm"] in {"constant", "plane"}
    assert np.isfinite(np.asarray(model.background)).all()
    assert np.isfinite(np.asarray(model.background_rms)).all()


def test_post_registration_residual_selects_plane_and_records_coefficients():
    y, x, y_norm, x_norm = _coordinates((128, 128))
    galaxy = 30.0 * np.exp(-((x - 64) ** 2 + (y - 64) ** 2) / (2.0 * 8.0**2))
    image = 7.0 + 2.0 * x_norm - 1.5 * y_norm + galaxy
    image_set = _image_set(image, np.ones_like(image, dtype=np.float32))
    image_set._cutout_shape["G1"]["OBS"]["B"] = (64, 64, 20, 15, 0)

    product = residualBackgroundSubtraction(image_set)
    diagnostics = product.data["G1/OBS/B"]

    assert diagnostics["algorithm"] == "plane"
    np.testing.assert_allclose(diagnostics["coefficients"], (7.0, 2.0, -1.5), atol=0.01)
    header = image_set.header["G1"]["OBS"]["B"]
    assert header["RBGALG"] == "PLANE"
    assert all(f"RBGC{index}" in header for index in range(3))


def test_constant_mode_disables_plane_in_both_background_stages():
    _, _, y_norm, x_norm = _coordinates((128, 128))
    image = 20.0 + 3.0 * x_norm - 2.0 * y_norm
    assert _model(image, BackgroundConfig(mode="constant")).diagnostics[
        "algorithm"
    ] == "constant"

    image_set = _image_set(image, np.ones_like(image, dtype=np.float32))
    image_set._cutout_shape["G1"]["OBS"]["B"] = (64, 64, 15, 10, 0)
    product = residualBackgroundSubtraction(
        image_set,
        background_config=BackgroundConfig(mode="constant"),
    )
    assert product.data["G1/OBS/B"]["algorithm"] == "constant"


def test_pipeline_places_residual_between_measurement_and_cutout_only_when_enabled():
    image = np.ones((16, 16), dtype=np.float32)
    image_set = _image_set(image, np.ones_like(image))
    disabled = {
        name: False
        for name in (
            "background",
            "psf",
            "psfconv",
            "register",
            "trim",
            "unit",
            "dered",
            "mask",
            "skyinter",
            "bin",
            "cutout",
        )
    }

    def run_and_capture(processes, background_config=None):
        captured = []

        def fake_execute(pipeline, *args, **kwargs):
            captured.extend(step["id"] for step in pipeline.pipeline_steps)
            return pipeline.galaxy_image_set

        with mock.patch.object(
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
                processes=processes,
                background_config=background_config,
            )
        return captured

    automatic = dict(disabled, background=True, cutout=True)
    assert run_and_capture(automatic) == [
        "background",
        "cutout_measure",
        "residual_background",
        "cutout_apply",
    ]
    assert run_and_capture(dict(automatic, cutout=False)) == ["background"]
    assert run_and_capture(
        automatic,
        BackgroundConfig(mode="legacy"),
    ) == ["background", "cutout_measure", "cutout_apply"]


def test_background_diagnostics_are_written_to_header_and_checkpoint_product():
    rng = np.random.default_rng(21)
    image = (30.0 + rng.normal(0.0, 0.5, (128, 128))).astype(np.float32)
    image_set = _image_set(image, np.ones_like(image))

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "G1-OBS-B.fits"
        fits.writeto(source, image, overwrite=True)
        image_set._files["G1"]["OBS"]["B"] = str(source)
        pipeline = pipeline_module.ImageProcessingPipeline(
            image_set,
            metadata_resolver=object(),
        )
        pipeline.add_step(
            backgroundSubtraction,
            config={"background_config": BackgroundConfig()},
            step_id="background",
            mutates=("data", "error", "header"),
        )
        manager = CheckpointManager.create(
            image_set,
            settings={"cat_type": "goyangyi", "pipeline_config": {}},
            step_plan=CheckpointManager.step_plan(pipeline.pipeline_steps),
            checkpoint_dir=root / "outputs",
        )
        pipeline.execute(
            output_config={"progress": False},
            checkpoint_manager=manager,
        )

        run_root = manager.output_dirs["G1"]
        manifest = json.loads((run_root / "manifest.json").read_text())
        assert manifest["products"][0]["kind"] == "background"
        assert manifest["products"][0]["data"]["algorithm"] == "constant"
        checkpoint = run_root / "checkpoints" / "01-background" / "G1-OBS-B.fits"
        assert fits.getheader(checkpoint)["BKGALG"] == "CONSTANT"


def test_checkpoint_without_background_mode_rebuilds_legacy_step_plan():
    image = np.ones((16, 16), dtype=np.float32)
    image_set = _image_set(image, np.ones_like(image))
    disabled = {
        name: False
        for name in (
            "background",
            "psf",
            "psfconv",
            "register",
            "trim",
            "unit",
            "dered",
            "mask",
            "skyinter",
            "bin",
            "cutout",
        )
    }
    disabled.update(background=True, cutout=True)
    captured = {}

    class FakeManager:
        def validate_step_plan(self, steps):
            captured["ids"] = [step["id"] for step in steps]
            captured["background_config"] = steps[0]["config"]["background_config"]

    resume = SimpleNamespace(
        image_set=image_set,
        manager=FakeManager(),
        completed_step_ids=(),
        settings={
            "cat_type": "goyangyi",
            "pipeline_config": {**disabled, "extras": {}},
            "psfconv_config": {},
            "background_config": {
                "error_mode": "local_rms",
                "fallback": "global_rms",
            },
        },
    )

    with mock.patch.object(
        pipeline_module.CheckpointManager,
        "resume",
        return_value=resume,
    ), mock.patch.object(
        pipeline_module.ImageProcessingPipeline,
        "execute",
        lambda pipeline, *args, **kwargs: pipeline.galaxy_image_set,
    ), mock.patch.object(
        pipeline_module.inputGenerator,
        "dataframe_generator",
        return_value=None,
    ):
        pipeline_module.execute_pipeline(
            resume_from="old-run",
            output_config={"progress": False},
        )

    assert captured["ids"] == ["background", "cutout_measure", "cutout_apply"]
    assert captured["background_config"].mode == "legacy"
    assert captured["background_config"].post_residual is False


# --- 0.17: PSF-homogenised SPHEREx background default (design section 6) ---

from Spec7DT.psf.models import ImageProductMetadata


def _spherex_set(image, *, homogenized=True, header=None, metadata=True):
    image = np.asarray(image, dtype=np.float32)
    image_set = _image_set(image, np.ones_like(image))
    for tree in ("_data", "_header", "_error", "_error_source", "_files", "_cutout_shape", "_psf"):
        getattr(image_set, tree)["G1"] = {"SPHEREx": getattr(image_set, tree)["G1"].pop("OBS")}
    image_set._header["G1"]["SPHEREx"]["B"] = header if header is not None else fits.Header()
    if metadata:
        image_set._product_metadata = {"G1": {"SPHEREx": {"B": ImageProductMetadata(
            product_kind="coadd",
            facility="SPHEREx",
            channel="B",
            provenance={"psf_homogenized": True} if homogenized else {},
        )}}}
    return image_set


def _subtract_spherex(image_set, background_config=None):
    return backgroundSubtraction(
        image_set,
        image_set.data["G1"]["SPHEREx"]["B"],
        "G1",
        "SPHEREx",
        "B",
        header=image_set.header["G1"]["SPHEREx"]["B"],
        error_data=image_set.error["G1"]["SPHEREx"]["B"],
        background_config=background_config,
    ).data


def _plane_image(shape=(128, 128)):
    rng = np.random.default_rng(17)
    _, _, y_norm, x_norm = _coordinates(shape)
    return 100.0 + 4.0 * x_norm + 3.0 * y_norm + rng.normal(0.0, 1.0, shape)


def test_psf_homogenized_spherex_mode_precedence():
    config = BackgroundConfig()
    assert config.psf_homogenized_spherex_mode == "constant"
    assert config.mode_for("SPHEREx", psf_homogenized_spherex=True) == "constant"
    assert config.mode_for("SPHEREx") == "auto"
    assert config.mode_for("7DT", psf_homogenized_spherex=False) == "auto"
    explicit = BackgroundConfig(mode_by_observatory={"spherex": "auto"})
    assert explicit.mode_for("SPHEREx", psf_homogenized_spherex=True) == "auto"
    legacy = BackgroundConfig(mode="legacy")
    assert legacy.mode_for("SPHEREx", psf_homogenized_spherex=True) == "legacy"
    assert legacy.legacy_only is True
    assert BackgroundConfig(mode="constant", psf_homogenized_spherex_mode="auto").mode_for(
        "SPHEREx", psf_homogenized_spherex=True
    ) == "constant"
    disabled = BackgroundConfig(psf_homogenized_spherex_mode=None)
    assert disabled.mode_for("SPHEREx", psf_homogenized_spherex=True) == "auto"
    opt_in = BackgroundConfig(psf_homogenized_spherex_mode="auto")
    assert opt_in.for_observatory("SPHEREx", psf_homogenized_spherex=True) is opt_in
    try:
        BackgroundConfig(psf_homogenized_spherex_mode="legacy")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid psf_homogenized_spherex_mode accepted")


def test_homogenized_spherex_coadd_defaults_to_constant_and_records_mode():
    image = _plane_image()
    homogenized = _spherex_set(image)
    assert background_module.is_psf_homogenized_spherex(homogenized, "G1", "SPHEREx", "B")
    diagnostics = _subtract_spherex(homogenized)
    assert diagnostics["mode"] == "constant"
    assert diagnostics["algorithm"] == "constant"
    header = homogenized.header["G1"]["SPHEREx"]["B"]
    assert header["BKGMODE"] == "CONSTANT"
    assert header["BKGALG"] == "CONSTANT"

    overridden = _spherex_set(image)
    diagnostics = _subtract_spherex(
        overridden, BackgroundConfig(mode_by_observatory={"SPHEREx": "auto"})
    )
    assert diagnostics["mode"] == "auto"
    assert diagnostics["algorithm"] == "plane"


def test_header_flag_is_fallback_and_native_spherex_stays_auto():
    image = _plane_image()
    flagged = _spherex_set(image, header=fits.Header({"SPXPSFH": True}), metadata=False)
    assert background_module.is_psf_homogenized_spherex(flagged, "G1", "SPHEREx", "B")
    assert _subtract_spherex(flagged)["mode"] == "constant"

    native = _spherex_set(image, homogenized=False)
    assert not background_module.is_psf_homogenized_spherex(native, "G1", "SPHEREx", "B")
    diagnostics = _subtract_spherex(native)
    assert diagnostics["mode"] == "auto"
    assert diagnostics["algorithm"] == "plane"
    assert native.header["G1"]["SPHEREx"]["B"]["BKGMODE"] == "AUTO"

    legacy = _spherex_set(image)
    diagnostics = _subtract_spherex(legacy, BackgroundConfig(mode="legacy"))
    assert diagnostics["algorithm"] == "legacy"
    assert "BKGMODE" not in legacy.header["G1"]["SPHEREx"]["B"]


def test_residual_stage_uses_resolved_homogenized_mode():
    y, x, y_norm, x_norm = _coordinates((128, 128))
    galaxy = 30.0 * np.exp(-((x - 64) ** 2 + (y - 64) ** 2) / (2.0 * 8.0**2))
    image = 7.0 + 2.0 * x_norm - 1.5 * y_norm + galaxy

    homogenized = _spherex_set(image)
    homogenized._cutout_shape["G1"]["SPHEREx"]["B"] = (64, 64, 20, 15, 0)
    diagnostics = residualBackgroundSubtraction(homogenized).data["G1/SPHEREx/B"]
    assert diagnostics["algorithm"] == "constant"
    assert homogenized.header["G1"]["SPHEREx"]["B"]["RBGMODE"] == "CONSTANT"

    native = _spherex_set(image, homogenized=False)
    native._cutout_shape["G1"]["SPHEREx"]["B"] = (64, 64, 20, 15, 0)
    assert residualBackgroundSubtraction(native).data["G1/SPHEREx/B"]["algorithm"] == "plane"


def _plan_for(processes, background_config=None, image_set=None, error_model_config=None):
    image = np.ones((16, 16), dtype=np.float32)
    image_set = image_set or _image_set(image, np.ones_like(image))
    captured = {}

    def fake_execute(pipeline, *args, **kwargs):
        captured["plan"] = CheckpointManager.step_plan(pipeline.pipeline_steps)
        captured["configs"] = [step["config"] for step in pipeline.pipeline_steps]
        return pipeline.galaxy_image_set

    with mock.patch.object(
        pipeline_module.ImageProcessingPipeline, "execute", fake_execute
    ), mock.patch.object(
        pipeline_module.inputGenerator, "dataframe_generator", return_value=None
    ):
        pipeline_module.execute_pipeline(
            image_set,
            "goyangyi",
            processes=processes,
            background_config=background_config,
            error_model_config=error_model_config,
        )
    return captured


_NO_STEPS = {
    name: False
    for name in (
        "background", "psf", "psfconv", "register", "trim", "unit",
        "dered", "mask", "skyinter", "bin", "cutout",
    )
}


def test_step_plan_is_unchanged_for_016_style_configs():
    automatic = _plan_for(dict(_NO_STEPS, background=True, cutout=True))
    assert automatic["plan"] == [
        {"index": 1, "id": "background", "name": "backgroundSubtraction",
         "scope": "image", "mutates": ["data", "error", "header"]},
        {"index": 2, "id": "cutout_measure", "name": "Get Cutout Region",
         "scope": "image", "mutates": []},
        {"index": 3, "id": "residual_background", "name": "Residual Background",
         "scope": "image_set", "mutates": ["data", "header"]},
        {"index": 4, "id": "cutout_apply", "name": "Cutout Image",
         "scope": "image", "mutates": ["data", "error"]},
    ]
    legacy = _plan_for(
        dict(_NO_STEPS, background=True, cutout=True), {"mode": "legacy"}
    )
    assert [item["id"] for item in legacy["plan"]] == [
        "background", "cutout_measure", "cutout_apply"
    ]
    assert legacy["plan"][0]["mutates"] == ["data", "error"]

    image = np.ones((16, 16), dtype=np.float32)
    estimate = _plan_for(
        dict(_NO_STEPS, cutout=True), image_set=_image_set(image, None)
    )
    assert estimate["plan"][0] == {
        "index": 1, "id": "estimate_error", "name": "Estimate Missing Error",
        "scope": "image", "mutates": ["error"],
    }
    config = estimate["configs"][0]["error_model_config"]
    assert config.poisson_enabled("7DT") and not config.poisson_enabled("SDSS")


def test_error_model_config_is_passed_and_stored_in_science_settings():
    image = np.ones((16, 16), dtype=np.float32)
    captured = _plan_for(
        dict(_NO_STEPS, background=True),
        error_model_config={"poisson": False, "frame_exptime": {"7DT": 60.0}},
    )
    config = captured["configs"][0]["error_model_config"]
    assert config.poisson is False and config.frame_exptime == {"7DT": 60.0}

    stored = {}

    def fake_create(image_set, *, settings, step_plan, checkpoint_dir):
        stored.update(settings)
        return None

    with mock.patch.object(
        pipeline_module.CheckpointManager, "create", side_effect=fake_create
    ), mock.patch.object(
        pipeline_module.ImageProcessingPipeline,
        "execute",
        lambda pipeline, *args, **kwargs: pipeline.galaxy_image_set,
    ), mock.patch.object(
        pipeline_module.inputGenerator, "dataframe_generator", return_value=None
    ):
        pipeline_module.execute_pipeline(
            _image_set(image, np.ones_like(image)),
            "goyangyi",
            processes=dict(_NO_STEPS, background=True),
            output_config={"save_checkpoints": True, "progress": False},
            error_model_config={"effective_gain": {"7DT": 10.0}},
        )
    assert stored["error_model_config"]["effective_gain"] == {"7DT": 10.0}
    assert tuple(stored["error_model_config"]["poisson"]) == ("7DT",)
    assert stored["background_config"]["psf_homogenized_spherex_mode"] == "constant"
    json.dumps(stored["error_model_config"])


def _resume_background_config(stored_background, stored_error_model=None):
    image = np.ones((16, 16), dtype=np.float32)
    captured = {}

    class FakeManager:
        def validate_step_plan(self, steps):
            captured["background_config"] = steps[0]["config"]["background_config"]
            captured["error_model_config"] = steps[0]["config"]["error_model_config"]

    settings = {
        "cat_type": "goyangyi",
        "pipeline_config": {**dict(_NO_STEPS, background=True), "extras": {}},
        "psfconv_config": {},
        "background_config": stored_background,
    }
    if stored_error_model is not None:
        settings["error_model_config"] = stored_error_model
    resume = SimpleNamespace(
        image_set=_image_set(image, np.ones_like(image)),
        manager=FakeManager(),
        completed_step_ids=(),
        settings=settings,
    )
    with mock.patch.object(
        pipeline_module.CheckpointManager, "resume", return_value=resume
    ), mock.patch.object(
        pipeline_module.ImageProcessingPipeline,
        "execute",
        lambda pipeline, *args, **kwargs: pipeline.galaxy_image_set,
    ), mock.patch.object(
        pipeline_module.inputGenerator, "dataframe_generator", return_value=None
    ):
        pipeline_module.execute_pipeline(
            resume_from="old-run", output_config={"progress": False}
        )
    return captured


def test_resume_shim_keeps_016_background_behaviour():
    old = _resume_background_config({"mode": "auto", "post_residual": True})
    assert old["background_config"].mode == "auto"
    assert old["background_config"].psf_homogenized_spherex_mode is None
    assert old["error_model_config"].poisson == ("7DT",)

    new = _resume_background_config(
        {"mode": "auto", "psf_homogenized_spherex_mode": "constant"},
        {"poisson": ["7DT", "KMTNet"], "effective_gain": {"7DT": 9.0}},
    )
    assert new["background_config"].psf_homogenized_spherex_mode == "constant"
    assert new["error_model_config"].poisson == ("7DT", "KMTNet")
    assert new["error_model_config"].effective_gain == {"7DT": 9.0}

    pre_auto = _resume_background_config({"error_mode": "local_rms"})
    assert pre_auto["background_config"].mode == "legacy"
    assert pre_auto["background_config"].psf_homogenized_spherex_mode is None


def load_tests(loader, tests, pattern):
    """Expose the module-level test functions to ``python -m unittest``."""
    import unittest

    suite = unittest.TestSuite(tests)
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            suite.addTest(unittest.FunctionTestCase(function, description=name))
    return suite
