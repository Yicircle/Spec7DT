import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from Spec7DT.core import AnalysisProduct
from Spec7DT.utils.checkpoint import CheckpointManager
from Spec7DT.utils.file_handler import GalaxyImageSet
from Spec7DT.utils.pipeline import ImageProcessingPipeline, execute_pipeline
from Spec7DT.utils.unit import conversion


@pytest.fixture(autouse=True)
def _cwd_in_tmp(tmp_path, monkeypatch):
    # The default checkpoint root is ./Spec7DT/runs under the working directory.
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)


def make_image_set(tmp_path, galaxies=("NGC1",)):
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    for index, galaxy in enumerate(galaxies):
        source_dir = tmp_path / galaxy
        source_dir.mkdir()
        source = source_dir / f"{galaxy}-OBS-B.fits"
        error_path = source_dir / f"{galaxy}-OBS-B_err.fits"
        header = fits.Header({"OBJECT": galaxy, "OBSERVAT": "OBS", "FILTER": "B"})
        data = np.full((4, 5), index + 1.0, dtype=np.float32)
        error = np.full_like(data, 0.5)
        fits.writeto(source, data, header)
        fits.writeto(error_path, error, header)

        for tree in (
            image_set._data,
            image_set._header,
            image_set._error,
            image_set._error_source,
            image_set._psf,
            image_set._cutout_shape,
            image_set._files,
        ):
            tree.setdefault(galaxy, {}).setdefault("OBS", {})
        image_set._data[galaxy]["OBS"]["B"] = data.copy()
        image_set._header[galaxy]["OBS"]["B"] = header.copy()
        image_set._error[galaxy]["OBS"]["B"] = error.copy()
        image_set._error_source[galaxy]["OBS"]["B"] = "file"
        image_set._psf[galaxy]["OBS"]["B"] = 2.0
        image_set._cutout_shape[galaxy]["OBS"]["B"] = set()
        image_set._files[galaxy]["OBS"]["B"] = str(source)
    return image_set


def make_manager(image_set, pipeline, checkpoint_dir=None):
    return CheckpointManager.create(
        image_set,
        settings={"cat_type": "goyangyi", "pipeline_config": {}},
        step_plan=CheckpointManager.step_plan(pipeline.pipeline_steps),
        checkpoint_dir=checkpoint_dir,
    )


def test_mutating_step_writes_reloadable_science_error_and_provenance(tmp_path):
    image_set = make_image_set(tmp_path)
    pipeline = ImageProcessingPipeline(image_set, metadata_resolver=object())

    def add_one(image_set, image_data, galaxy_name, observatory, band):
        image_set.update_data(image_data + 1, galaxy_name, observatory, band)

    pipeline.add_step(add_one, step_name="Add One", step_id="add", mutates=("data",))
    manager = make_manager(image_set, pipeline)
    pipeline.execute(
        output_config={"progress": False},
        checkpoint_manager=manager,
    )

    root = manager.output_dirs["NGC1"]
    science = root / "checkpoints" / "01-add" / "NGC1-OBS-B.fits"
    error = science.with_name("NGC1-OBS-B_err.fits")
    assert science.is_file()
    assert error.is_file()
    np.testing.assert_allclose(fits.getdata(science), 2.0)
    np.testing.assert_allclose(fits.getdata(error), 0.5)
    header = fits.getheader(science)
    assert header["S7STEP"] == "add"
    assert header["S7STPN"] == 1
    assert header["ERRSRC"] == "file"
    assert image_set.pipeline_output_dirs["NGC1"] == root


def test_psf_checkpoint_skips_cached_scalar_target_fwhm(tmp_path):
    image_set = make_image_set(tmp_path)
    image_set._psf["NGC1"]["max"] = 2.0
    pipeline = ImageProcessingPipeline(image_set, metadata_resolver=object())

    pipeline.add_step(
        lambda: None,
        step_name="Convolve with PSF",
        step_id="psf_convolve",
        mutates=("data", "error"),
    )
    manager = make_manager(image_set, pipeline)
    pipeline.execute(
        output_config={"progress": False},
        checkpoint_manager=manager,
    )

    science = (
        manager.output_dirs["NGC1"]
        / "checkpoints"
        / "01-psf_convolve"
        / "NGC1-OBS-B.fits"
    )
    assert fits.getheader(science)["PSFOUT"] == 2.0


def test_extraction_step_records_state_without_duplicate_fits(tmp_path):
    image_set = make_image_set(tmp_path)
    pipeline = ImageProcessingPipeline(image_set, metadata_resolver=object())

    def extract():
        return AnalysisProduct(
            kind="measurement",
            data={"value": 3.0},
            metadata={"unit": "arcsec"},
        )

    pipeline.add_step(extract, step_name="Measure", step_id="measure")
    manager = make_manager(image_set, pipeline)
    pipeline.execute(
        output_config={"progress": False},
        checkpoint_manager=manager,
    )

    root = manager.output_dirs["NGC1"]
    assert list((root / "checkpoints").iterdir()) == []
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["completed_step_ids"] == ["measure"]
    assert manifest["latest_checkpoint"] is None
    assert manifest["products"][0]["kind"] == "measurement"


def test_resume_reloads_last_complete_step_and_skips_it(tmp_path):
    image_set = make_image_set(tmp_path)
    first = ImageProcessingPipeline(image_set, metadata_resolver=object())

    def step_one(image_set, image_data, galaxy_name, observatory, band):
        image_set.update_data(image_data + 1, galaxy_name, observatory, band)

    def fail_step_two():
        raise RuntimeError("stop here")

    first.add_step(step_one, step_name="One", step_id="one", mutates=("data",))
    first.add_step(fail_step_two, step_name="Two", step_id="two", mutates=("data",))
    manager = make_manager(image_set, first)
    with pytest.raises(RuntimeError, match="stop here"):
        first.execute(
            output_config={"progress": False},
            checkpoint_manager=manager,
        )

    resumed = CheckpointManager.resume(manager.output_dirs["NGC1"])
    second = ImageProcessingPipeline(resumed.image_set, metadata_resolver=object())

    def must_not_run():
        raise AssertionError("completed step was executed again")

    def step_two(image_set, image_data, galaxy_name, observatory, band):
        image_set.update_data(image_data * 2, galaxy_name, observatory, band)

    second.add_step(must_not_run, step_name="One", step_id="one", mutates=("data",))
    second.add_step(step_two, step_name="Two", step_id="two", mutates=("data",))
    resumed.manager.validate_step_plan(second.pipeline_steps)
    second.execute(
        output_config={"progress": False},
        checkpoint_manager=resumed.manager,
        completed_step_ids=resumed.completed_step_ids,
    )

    np.testing.assert_allclose(resumed.image_set.data["NGC1"]["OBS"]["B"], 4.0)
    assert (
        resumed.manager.output_dirs["NGC1"]
        / "checkpoints"
        / "02-two"
        / "NGC1-OBS-B.fits"
    ).is_file()


def test_multi_galaxy_manifests_link_and_restore_all_members(tmp_path):
    image_set = make_image_set(tmp_path, galaxies=("NGC1", "NGC2"))
    pipeline = ImageProcessingPipeline(image_set, metadata_resolver=object())
    manager = make_manager(image_set, pipeline)

    assert manager.output_dirs["NGC1"] != manager.output_dirs["NGC2"]
    resumed = CheckpointManager.resume(manager.output_dirs["NGC2"])
    assert set(resumed.image_set.data) == {"NGC1", "NGC2"}
    assert resumed.manager.output_dirs == manager.output_dirs


def test_resume_rejects_unsupported_manifest_schema(tmp_path):
    image_set = make_image_set(tmp_path)
    pipeline = ImageProcessingPipeline(image_set, metadata_resolver=object())
    manager = make_manager(image_set, pipeline)
    path = manager.output_dirs["NGC1"] / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["schema_version"] = 999
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="Unsupported checkpoint schema"):
        CheckpointManager.resume(path.parent)


def test_unit_conversion_updates_real_image_set_bunit():
    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set._data = {"NGC1": {"SDSS": {"g": np.ones((2, 2), dtype=np.float32)}}}
    image_set._error = {"NGC1": {"SDSS": {"g": np.ones((2, 2), dtype=np.float32)}}}
    image_set._error_source = {"NGC1": {"SDSS": {"g": "file"}}}
    image_set._header = {"NGC1": {"SDSS": {"g": fits.Header({"BUNIT": "nanomaggy"})}}}

    conversion().unitConvertor(
        image_set.data["NGC1"]["SDSS"]["g"],
        image_set.header["NGC1"]["SDSS"]["g"],
        image_set.error["NGC1"]["SDSS"]["g"],
        "NGC1",
        "SDSS",
        "g",
        image_set,
    )

    assert image_set.header["NGC1"]["SDSS"]["g"]["BUNIT"] == "mJy"


def test_execute_pipeline_can_resume_from_checkpoint_without_image_set(tmp_path):
    image_set = make_image_set(tmp_path)
    image_set._data["NGC1"]["OBS"]["B"][0, 0] = np.nan
    processes = {
        name: False
        for name in (
            "background", "psf", "psfconv", "register", "trim", "unit",
            "dered", "mask", "skyinter", "bin", "cutout",
        )
    }
    processes["skyinter"] = True
    generated = pd.DataFrame({"id": ["NGC1_0"]})

    with mock.patch(
        "Spec7DT.utils.pipeline.inputGenerator.dataframe_generator",
        return_value=generated.copy(),
    ):
        result = execute_pipeline(
            image_set,
            "goyangyi",
            processes=processes,
            output_config={
                "progress": False,
                "save_checkpoints": True,
                "checkpoint_dir": tmp_path / "outputs",
            },
        )

    run_dir = Path(result.attrs["spec7dt_checkpoint_dirs"]["NGC1"])
    captured = {}

    def generate(restored, *_args, **_kwargs):
        captured["image_set"] = restored
        return generated.copy()

    with mock.patch(
        "Spec7DT.utils.pipeline.inputGenerator.dataframe_generator",
        side_effect=generate,
    ):
        resumed_result = execute_pipeline(
            resume_from=run_dir,
            output_config={"progress": False},
        )

    assert np.isfinite(captured["image_set"].data["NGC1"]["OBS"]["B"]).all()
    assert resumed_result.attrs["spec7dt_checkpoint_dirs"]["NGC1"] == str(run_dir)


def test_default_checkpoint_root_is_under_the_working_directory(tmp_path):
    image_set = make_image_set(tmp_path, galaxies=("NGC1", "NGC2"))
    pipeline = ImageProcessingPipeline(image_set, metadata_resolver=object())
    manager = make_manager(image_set, pipeline)
    cwd_root = (tmp_path / "cwd" / "Spec7DT" / "runs").resolve()
    for galaxy in ("NGC1", "NGC2"):
        root = Path(manager.output_dirs[galaxy])
        assert cwd_root in root.parents
        assert root.name == galaxy
    assert not (tmp_path / "NGC1" / "Spec7DT").exists()
