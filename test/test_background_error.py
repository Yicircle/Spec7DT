import tempfile
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from photutils.aperture import CircularAperture

from Spec7DT.manipulation.mask import Masking
from Spec7DT.reduction import background as background_module
from Spec7DT.reduction.background import (
    BackgroundConfig,
    backgroundSubtraction,
    estimateMissingError,
)
from Spec7DT.utils.file_handler import GalaxyImageSet


class SyntheticImageSet:
    def __init__(self, image, error=None, source="missing"):
        self.data = {"G1": {"OBS": {"B": image}}}
        self.error = {"G1": {"OBS": {"B": error}}}
        self.files = {"G1": {"OBS": {"B": "/input/G1-OBS-B.fits"}}}
        self.source = source

    def get_error_source(self, *_):
        return self.source

    def update_data(self, value, galaxy, observatory, band):
        self.data[galaxy][observatory][band] = value

    def update_error(self, value, galaxy, observatory, band, source=None):
        self.error[galaxy][observatory][band] = value
        if source is not None:
            self.source = source


class FakeBackground:
    def __init__(self, shape):
        self.shape = shape
        self.rms_accesses = 0

    @property
    def background(self):
        return np.full(self.shape, 2.0, dtype=np.float32)

    @property
    def background_rms(self):
        self.rms_accesses += 1
        result = np.arange(np.prod(self.shape), dtype=np.float32).reshape(self.shape) + 1.0
        result[0, 1] = np.nan
        return result

    @property
    def background_rms_median(self):
        return 3.0


def test_background_reuses_one_model_for_subtraction_and_missing_error():
    image = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    image_set = SyntheticImageSet(image.copy())
    model = FakeBackground(image.shape)

    with mock.patch.object(background_module, "Background2D", return_value=model) as constructor:
        backgroundSubtraction(
            image_set,
            image_set.data["G1"]["OBS"]["B"],
            "G1",
            "OBS",
            "B",
            error_data=None,
            background_config=BackgroundConfig(mode="legacy"),
        )

    constructor.assert_called_once()
    np.testing.assert_allclose(image_set.data["G1"]["OBS"]["B"], image - 2.0)
    assert model.rms_accesses == 1
    assert image_set.source == "local_rms"
    assert image_set.error["G1"]["OBS"]["B"].shape == image.shape
    assert np.isfinite(image_set.error["G1"]["OBS"]["B"]).all()


def test_existing_all_zero_error_is_not_reestimated():
    image = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    image_set = SyntheticImageSet(image.copy(), np.zeros_like(image), source="file")
    model = FakeBackground(image.shape)

    with mock.patch.object(background_module, "Background2D", return_value=model):
        backgroundSubtraction(
            image_set,
            image_set.data["G1"]["OBS"]["B"],
            "G1",
            "OBS",
            "B",
            error_data=image_set.error["G1"]["OBS"]["B"],
            background_config=BackgroundConfig(mode="legacy"),
        )

    assert model.rms_accesses == 0
    np.testing.assert_array_equal(
        image_set.error["G1"]["OBS"]["B"],
        np.zeros_like(image),
    )
    assert image_set.source == "file"


def test_missing_error_without_subtraction_uses_one_local_model():
    image = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    image_set = SyntheticImageSet(image.copy())
    model = FakeBackground(image.shape)

    with mock.patch.object(background_module, "Background2D", return_value=model) as constructor:
        estimateMissingError(
            image_set,
            image,
            None,
            "G1",
            "OBS",
            "B",
            background_config=BackgroundConfig(mode="legacy"),
        )

    constructor.assert_called_once()
    np.testing.assert_array_equal(image_set.data["G1"]["OBS"]["B"], image)
    assert image_set.source == "local_rms"


def test_local_model_failure_falls_back_to_global_rms_once():
    image = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    image_set = SyntheticImageSet(image.copy())

    with mock.patch.object(
        background_module,
        "Background2D",
        side_effect=ValueError("bad mesh"),
    ) as constructor:
        estimateMissingError(
            image_set,
            image,
            None,
            "G1",
            "OBS",
            "B",
            background_config=BackgroundConfig(mode="legacy"),
        )

    constructor.assert_called_once()
    assert image_set.source == "global_rms"
    error = image_set.error["G1"]["OBS"]["B"]
    assert np.isfinite(error).all()
    assert np.all(error > 0)


def test_real_local_rms_tracks_spatial_noise_variation():
    rng = np.random.default_rng(7)
    image = np.empty((128, 128), dtype=np.float32)
    image[:, :64] = 100.0 + rng.normal(0.0, 1.0, size=(128, 64))
    image[:, 64:] = 100.0 + rng.normal(0.0, 4.0, size=(128, 64))
    image_set = SyntheticImageSet(image.copy())

    estimateMissingError(image_set, image, None, "G1", "OBS", "B")

    error = image_set.error["G1"]["OBS"]["B"]
    assert np.nanmedian(error[:, 80:]) > 2.0 * np.nanmedian(error[:, :48])
    assert image_set.source == "local_rms"


def test_missing_error_file_records_provenance_and_zero_file_is_reestimated():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        missing_path = root / "NGC1-SDSS-g.fits"
        fits.writeto(missing_path, np.ones((4, 4), dtype=np.float32))
        missing_set = GalaxyImageSet(auto_ensure_filters=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            missing_set.add_image(missing_path)

        assert missing_set.error["NGC1"]["SDSS"]["g"] is None
        assert missing_set.get_error_source("NGC1", "SDSS", "g") == "missing"
        missing_set.error["NGC1"]["SDSS"]["g"] = np.zeros((4, 4), dtype=np.float32)
        assert missing_set.get_error_source("NGC1", "SDSS", "g") == "provided"

        supplied_path = root / "NGC2-SDSS-g.fits"
        supplied_error = root / "NGC2-SDSS-g_err.fits"
        fits.writeto(supplied_path, np.ones((4, 4), dtype=np.float32))
        fits.writeto(supplied_error, np.zeros((4, 4), dtype=np.float32))
        supplied_set = GalaxyImageSet(auto_ensure_filters=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            supplied_set.add_image(supplied_path)

        # 0.17.1: an all-zero _err file carries no information; it is ignored
        # (alert, ERRIGNOR) and the error is re-estimated like a missing file.
        assert supplied_set.error["NGC2"]["SDSS"]["g"] is None
        assert supplied_set.get_error_source("NGC2", "SDSS", "g") == "missing"
        assert supplied_set.header["NGC2"]["SDSS"]["g"]["ERRIGNOR"] == "all zero"
        assert any("no finite non-zero value" in str(item.message) for item in caught)


def test_segmentation_components_are_replaced_by_equal_area_circles():
    labels = np.zeros((15, 15), dtype=int)
    labels[5:8, 5] = 1
    labels[7, 5:10] = 1
    area = np.count_nonzero(labels == 1)
    radius = max(2.0, np.sqrt(area / np.pi))
    center_y, center_x = np.mean(np.nonzero(labels == 1), axis=1)

    actual = Masking.circular_segmentation_mask(labels, psf_fwhm=2.0)
    expected = CircularAperture(
        (center_x, center_y),
        r=radius,
    ).to_mask(method="center").to_image(labels.shape) > 0

    assert actual.dtype == bool
    assert actual[round(center_y), round(center_x)]
    np.testing.assert_array_equal(actual, expected)


def test_background_config_rejects_unknown_modes():
    try:
        BackgroundConfig(error_mode="poisson")
    except ValueError as exc:
        assert "error_mode" in str(exc)
    else:
        raise AssertionError("invalid background error mode was accepted")


def test_pipeline_uses_one_combined_or_one_estimation_step():
    from Spec7DT.utils import pipeline as pipeline_module

    image_set = GalaxyImageSet(auto_ensure_filters=False)
    image_set._data = {"G1": {"OBS": {"B": np.ones((4, 4), dtype=np.float32)}}}
    image_set._header = {"G1": {"OBS": {"B": fits.Header()}}}
    image_set._error = {"G1": {"OBS": {"B": None}}}
    image_set._error_source = {"G1": {"OBS": {"B": "missing"}}}
    image_set._files = {"G1": {"OBS": {"B": "/input/G1-OBS-B.fits"}}}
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

    def capture_steps(expected):
        def fake_execute(pipeline, *_, **__):
            assert [step["name"] for step in pipeline.pipeline_steps] == expected
            return pipeline.galaxy_image_set

        return fake_execute

    with mock.patch.object(
        pipeline_module.ImageProcessingPipeline,
        "execute",
        capture_steps(["Estimate Missing Error"]),
    ), mock.patch.object(
        pipeline_module.inputGenerator,
        "dataframe_generator",
        return_value=None,
    ):
        pipeline_module.execute_pipeline(image_set, "goyangyi", processes=disabled)

    enabled = dict(disabled, background=True)
    with mock.patch.object(
        pipeline_module.ImageProcessingPipeline,
        "execute",
        capture_steps(["backgroundSubtraction"]),
    ), mock.patch.object(
        pipeline_module.inputGenerator,
        "dataframe_generator",
        return_value=None,
    ):
        pipeline_module.execute_pipeline(image_set, "goyangyi", processes=enabled)
