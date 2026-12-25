import builtins
import sys
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.signal import oaconvolve

from Spec7DT.reduction.PSF import (
    PSFConvolutionConfig,
    PSFConvolutionEngine,
    PointSpreadFunction,
)
from Spec7DT.reduction.registration import Register


def make_wcs_header(size=201, scale_x=1.0, scale_y=None):
    scale_y = scale_x if scale_y is None else scale_y
    header = fits.Header()
    header["OBJECT"] = "G1"
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CRPIX1"] = (size + 1) / 2
    header["CRPIX2"] = (size + 1) / 2
    header["CRVAL1"] = 10.0
    header["CRVAL2"] = 20.0
    header["CDELT1"] = -scale_x / 3600.0
    header["CDELT2"] = scale_y / 3600.0
    return header


class FixedResolver:
    def get_skycoord(self, *_args, **_kwargs):
        return SkyCoord(10.0 * u.deg, 20.0 * u.deg)


class OffImageResolver:
    def get_skycoord(self, *_args, **_kwargs):
        return SkyCoord(20.0 * u.deg, 30.0 * u.deg)


class SyntheticImageSet:
    def __init__(self):
        self.data = {}
        self.error = {}
        self.header = {}
        self.psf = {}

    def add(self, observatory, band, scale, psf, size=201, error=None):
        image = np.ones((size, size), dtype=np.float32)
        if error is None:
            error = np.full_like(image, 0.1)
        header = make_wcs_header(size=size, scale_x=scale)
        for tree in (self.data, self.error, self.header, self.psf):
            tree.setdefault("G1", {}).setdefault(observatory, {})
        self.data["G1"][observatory][band] = image
        self.error["G1"][observatory][band] = error
        self.header["G1"][observatory][band] = header
        self.psf["G1"][observatory][band] = psf

    def update_data(self, value, galaxy, observatory, band):
        self.data[galaxy][observatory][band] = value

    def update_error(self, value, galaxy, observatory, band):
        self.error[galaxy][observatory][band] = value

    def update_header(self, value, galaxy, observatory, band):
        self.header[galaxy][observatory][band] = value


def test_config_requires_explicit_angular_fov():
    config = PSFConvolutionConfig(pretrim_fov=(2 * u.arcmin, 1 * u.arcmin))
    assert config.pretrim_fov == (120 * u.arcsec, 60 * u.arcsec)
    assert config.psf_measurement_region == "pretrim"
    assert config.min_epsf_stars == 20
    assert config.use_gpu is False

    with pytest.raises(TypeError, match="angular Quantity"):
        PSFConvolutionConfig(pretrim_fov=(100, 100))
    with pytest.raises(ValueError, match="gpu_fallback"):
        PSFConvolutionConfig(gpu_fallback="sometimes")
    with pytest.raises(ValueError, match="psf_measurement_region"):
        PSFConvolutionConfig(psf_measurement_region="sometimes")
    with pytest.raises(ValueError, match="min_epsf_stars"):
        PSFConvolutionConfig(min_epsf_stars=0)

    assert PSFConvolutionConfig(min_epsf_stars=np.int64(5)).min_epsf_stars == 5


@pytest.mark.parametrize("scale, expected_shape", [(0.5, 40), (1.0, 20), (2.0, 10)])
def test_psf_measurement_cutout_uses_native_scale_without_mutation(scale, expected_shape):
    image = np.arange(201 * 201, dtype=np.float32).reshape(201, 201)
    header = make_wcs_header(size=201, scale_x=scale)
    original = image.copy()
    original_header = header.copy()

    cutout, cutout_header, info = PointSpreadFunction.measurement_data(
        image,
        header,
        "G1",
        "OBS",
        "band",
        metadata_resolver=FixedResolver(),
        psfconv_config=PSFConvolutionConfig(pretrim_fov=20 * u.arcsec),
    )

    assert cutout.shape == (expected_shape, expected_shape)
    assert info["region"] == "pretrim"
    assert info["original_shape"] == image.shape
    np.testing.assert_array_equal(image, original)
    assert header == original_header
    np.testing.assert_allclose(
        proj_plane_pixel_scales(WCS(cutout_header).celestial),
        proj_plane_pixel_scales(WCS(header).celestial),
    )


@pytest.mark.parametrize(
    "config",
    [
        PSFConvolutionConfig(pretrim_fov=None),
        PSFConvolutionConfig(
            pretrim_fov=20 * u.arcsec,
            psf_measurement_region="full",
        ),
    ],
)
def test_full_psf_measurement_returns_original_objects(config):
    image = np.ones((31, 31), dtype=np.float32)
    header = make_wcs_header(size=31)

    measurement_image, measurement_header, info = PointSpreadFunction.measurement_data(
        image,
        header,
        "G1",
        "OBS",
        "band",
        metadata_resolver=FixedResolver(),
        psfconv_config=config,
    )

    assert measurement_image is image
    assert measurement_header is header
    assert info["region"] == "full"


def test_psf_measurement_cutout_uses_partial_overlap_without_padding():
    image = np.ones((21, 21), dtype=np.float32)
    header = make_wcs_header(size=21)
    original = image.copy()
    original_header = header.copy()

    with pytest.warns(RuntimeWarning, match="partially covered.*G1/OBS/band"):
        cutout, cutout_header, info = PointSpreadFunction.measurement_data(
            image,
            header,
            "G1",
            "OBS",
            "band",
            metadata_resolver=FixedResolver(),
            psfconv_config=PSFConvolutionConfig(pretrim_fov=30 * u.arcsec),
        )

    assert cutout.shape == (21, 21)
    assert info["coverage"] == "partial"
    assert info["requested_shape"] == (30, 30)
    assert info["overlap_shape"] == (21, 21)
    assert info["coverage_fraction"] == pytest.approx(21 * 21 / (30 * 30))
    assert np.all(np.isfinite(cutout))
    np.testing.assert_array_equal(image, original)
    assert header == original_header
    np.testing.assert_allclose(
        proj_plane_pixel_scales(WCS(cutout_header).celestial),
        proj_plane_pixel_scales(WCS(header).celestial),
    )


def test_psf_measurement_cutout_rejects_no_overlap():
    image = np.ones((21, 21), dtype=np.float32)
    header = make_wcs_header(size=21)

    with pytest.raises(ValueError, match="does not overlap.*G1/OBS/band"):
        PointSpreadFunction.measurement_data(
            image,
            header,
            "G1",
            "OBS",
            "band",
            metadata_resolver=OffImageResolver(),
            psfconv_config=PSFConvolutionConfig(pretrim_fov=30 * u.arcsec),
        )


def test_extract_uses_temporary_cutout_without_mutating_image_set_arrays():
    image_set = SyntheticImageSet()
    image_set.add("OBS", "band", scale=1.0, psf=np.nan, size=101)
    image = image_set.data["G1"]["OBS"]["band"]
    error = image_set.error["G1"]["OBS"]["band"]
    header = image_set.header["G1"]["OBS"]["band"]
    original_image = image.copy()
    original_error = error.copy()
    original_header = header.copy()

    with mock.patch.object(
        PointSpreadFunction,
        "get_epsf",
        return_value=(2.0, "empirical"),
    ) as get_epsf:
        PointSpreadFunction.extract(
            image,
            header,
            "G1",
            "OBS",
            "band",
            image_set,
            metadata_resolver=FixedResolver(),
            psfconv_config=PSFConvolutionConfig(pretrim_fov=20 * u.arcsec),
        )

    assert get_epsf.call_args.args[0].shape == (20, 20)
    assert get_epsf.call_args.kwargs["min_epsf_stars"] == 20
    np.testing.assert_array_equal(image_set.data["G1"]["OBS"]["band"], original_image)
    np.testing.assert_array_equal(image_set.error["G1"]["OBS"]["band"], original_error)
    assert image_set.header["G1"]["OBS"]["band"] == original_header


def test_local_measurement_failure_never_retries_full_image():
    image = np.ones((101, 101), dtype=np.float32)
    header = make_wcs_header(size=101)
    image_set = SimpleNamespace(psf={"G1": {"OBS": {"band": np.nan}}})

    with mock.patch.object(
        PointSpreadFunction,
        "get_epsf",
        return_value=(None, None),
    ) as get_epsf, mock.patch.object(
        PointSpreadFunction,
        "measure_psf_fwhm",
        return_value=None,
    ) as direct_measurement, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        PointSpreadFunction.extract(
            image,
            header,
            "G1",
            "OBS",
            "band",
            image_set,
            metadata_resolver=FixedResolver(),
            psfconv_config=PSFConvolutionConfig(pretrim_fov=20 * u.arcsec),
        )

    get_epsf.assert_called_once()
    direct_measurement.assert_called_once()
    assert get_epsf.call_args.args[0].shape == (20, 20)
    assert direct_measurement.call_args.args[0].shape == (20, 20)


def test_native_cutout_preserves_uniform_synthetic_psf_width():
    size = 201
    center = (size - 1) / 2
    y, x = np.mgrid[:size, :size]
    image = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * 2.0 ** 2))
    header = make_wcs_header(size=size)
    cutout, _, _ = PointSpreadFunction.measurement_data(
        image,
        header,
        "G1",
        "OBS",
        "band",
        metadata_resolver=FixedResolver(),
        psfconv_config=PSFConvolutionConfig(pretrim_fov=101 * u.arcsec),
    )

    full_fwhm = PointSpreadFunction.measure_fwhm_gaussian(image, center, center, box_size=21)
    local_center = (cutout.shape[0] - 1) / 2
    local_fwhm = PointSpreadFunction.measure_fwhm_gaussian(
        cutout,
        local_center,
        local_center,
        box_size=21,
    )

    np.testing.assert_allclose(local_fwhm, full_fwhm, rtol=0.05)


def test_local_cutout_excludes_spatially_distant_psf_component():
    size = 201
    center = (size - 1) / 2
    y, x = np.mgrid[:size, :size]
    local = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * 2.0 ** 2))
    distant = np.exp(-((x - 175) ** 2 + (y - center) ** 2) / (2 * 6.0 ** 2))
    image = local + distant

    cutout, _, _ = PointSpreadFunction.measurement_data(
        image,
        make_wcs_header(size=size),
        "G1",
        "OBS",
        "band",
        metadata_resolver=FixedResolver(),
        psfconv_config=PSFConvolutionConfig(pretrim_fov=101 * u.arcsec),
    )

    assert cutout.shape == (101, 101)
    assert np.unravel_index(np.argmax(cutout), cutout.shape) == (50, 50)
    assert np.max(cutout[:, -5:]) < 1e-3


def test_target_psf_is_exact_per_galaxy_maximum():
    image_set = SimpleNamespace(psf={
        "G1": {"A": {"a": 1.0}, "B": {"b": 20.0}, "max": 2.0},
        "G2": {"A": {"a": 99.0}},
    })

    assert PointSpreadFunction.target_fwhm(image_set, "G1") == 20.0
    assert image_set.psf["G1"]["max"] == 20.0


def test_matching_kernel_uses_both_wcs_axis_scales():
    kernel = PointSpreadFunction.gaussian_matching_kernel(
        make_wcs_header(scale_x=0.5, scale_y=2.0),
        sigma_arcsec=2.0,
        truncate=4.0,
    )

    assert kernel.shape[1] > kernel.shape[0]
    assert kernel.shape[0] % 2 == 1
    assert kernel.shape[1] % 2 == 1
    np.testing.assert_allclose(kernel.sum(), 1.0, rtol=1e-6)


@pytest.mark.parametrize("scale, expected_shape", [(0.5, 40), (1.0, 20), (2.0, 10)])
def test_pretrim_uses_same_angular_core_at_native_pixel_scales(scale, expected_shape):
    image_set = SyntheticImageSet()
    image_set.add("OBS", "band", scale=scale, psf=3.0)
    original_header = image_set.header["G1"]["OBS"]["band"]
    original_scales = proj_plane_pixel_scales(WCS(original_header).celestial)

    Register.pretrim_for_convolution(
        image_set.data["G1"]["OBS"]["band"],
        original_header,
        image_set.error["G1"]["OBS"]["band"],
        "G1",
        "OBS",
        "band",
        image_set,
        pretrim_fov=(20 * u.arcsec, 20 * u.arcsec),
        metadata_resolver=FixedResolver(),
    )

    assert image_set.data["G1"]["OBS"]["band"].shape == (expected_shape, expected_shape)
    new_header = image_set.header["G1"]["OBS"]["band"]
    np.testing.assert_allclose(
        proj_plane_pixel_scales(WCS(new_header).celestial),
        original_scales,
    )
    center = WCS(new_header).celestial.pixel_to_world(
        (expected_shape - 1) / 2,
        (expected_shape - 1) / 2,
    )
    # Even-sized cutouts can place the requested coordinate between four pixels.
    assert center.separation(SkyCoord(10 * u.deg, 20 * u.deg)) < 0.8 * scale * u.arcsec


def test_pretrim_adds_band_specific_psf_halo():
    image_set = SyntheticImageSet()
    image_set.add("A", "sharp", scale=1.0, psf=1.0)
    image_set.add("B", "target", scale=1.0, psf=3.0)

    Register.pretrim_for_convolution(
        image_set.data["G1"]["A"]["sharp"],
        image_set.header["G1"]["A"]["sharp"],
        image_set.error["G1"]["A"]["sharp"],
        "G1",
        "A",
        "sharp",
        image_set,
        pretrim_fov=(20 * u.arcsec, 20 * u.arcsec),
        kernel_truncate=4.0,
        metadata_resolver=FixedResolver(),
    )

    sigma = PointSpreadFunction.extra_sigma_arcsec(image_set, "G1", "A", "sharp")
    expected = int(np.round(20 + 2 * 4 * sigma))
    assert image_set.data["G1"]["A"]["sharp"].shape == (expected, expected)


def test_pretrim_pads_incomplete_coverage_with_nan():
    image_set = SyntheticImageSet()
    image_set.add("OBS", "band", scale=1.0, psf=3.0, size=21)

    with pytest.warns(RuntimeWarning, match="partially covered.*G1/OBS/band"):
        Register.pretrim_for_convolution(
            image_set.data["G1"]["OBS"]["band"],
            image_set.header["G1"]["OBS"]["band"],
            image_set.error["G1"]["OBS"]["band"],
            "G1",
            "OBS",
            "band",
            image_set,
            pretrim_fov=(30 * u.arcsec, 30 * u.arcsec),
            metadata_resolver=FixedResolver(),
        )

    trimmed = image_set.data["G1"]["OBS"]["band"]
    trimmed_error = image_set.error["G1"]["OBS"]["band"]
    assert trimmed.shape == (30, 30)
    assert trimmed_error.shape == trimmed.shape
    assert np.count_nonzero(np.isfinite(trimmed)) == 21 * 21
    np.testing.assert_array_equal(np.isnan(trimmed), np.isnan(trimmed_error))
    np.testing.assert_allclose(trimmed[np.isfinite(trimmed)], 1.0)
    np.testing.assert_allclose(trimmed_error[np.isfinite(trimmed_error)], 0.1)


def test_pretrim_rejects_no_overlap():
    image_set = SyntheticImageSet()
    image_set.add("OBS", "band", scale=1.0, psf=3.0, size=21)

    with pytest.raises(ValueError, match="does not overlap.*G1/OBS/band"):
        Register.pretrim_for_convolution(
            image_set.data["G1"]["OBS"]["band"],
            image_set.header["G1"]["OBS"]["band"],
            image_set.error["G1"]["OBS"]["band"],
            "G1",
            "OBS",
            "band",
            image_set,
            pretrim_fov=(30 * u.arcsec, 30 * u.arcsec),
            metadata_resolver=OffImageResolver(),
        )


def test_partial_pretrim_nan_padding_survives_convolution():
    image_set = SyntheticImageSet()
    image_set.add("A", "sharp", scale=1.0, psf=1.0, size=21)
    image_set.add("B", "target", scale=1.0, psf=3.0, size=41)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Register.pretrim_for_convolution(
            image_set.data["G1"]["A"]["sharp"],
            image_set.header["G1"]["A"]["sharp"],
            image_set.error["G1"]["A"]["sharp"],
            "G1",
            "A",
            "sharp",
            image_set,
            pretrim_fov=(40 * u.arcsec, 40 * u.arcsec),
            metadata_resolver=FixedResolver(),
        )

    PointSpreadFunction.convolution(
        image_set.data["G1"]["A"]["sharp"],
        image_set.header["G1"]["A"]["sharp"],
        image_set.error["G1"]["A"]["sharp"],
        "G1",
        "A",
        "sharp",
        image_set,
    )

    convolved = image_set.data["G1"]["A"]["sharp"]
    convolved_error = image_set.error["G1"]["A"]["sharp"]
    assert np.any(np.isfinite(convolved))
    assert np.any(np.isnan(convolved))
    np.testing.assert_allclose(convolved[np.isfinite(convolved)], 1.0, rtol=1e-5)
    np.testing.assert_array_equal(np.isnan(convolved), np.isnan(convolved_error))


def test_std_map_uses_kernel_squared_variance_propagation():
    image_set = SyntheticImageSet()
    error = np.zeros((41, 41), dtype=np.float32)
    error[20, 20] = 2.0
    image_set.add("A", "sharp", scale=1.0, psf=1.0, size=41, error=error)
    image_set.add("B", "target", scale=1.0, psf=3.0, size=41)
    image = image_set.data["G1"]["A"]["sharp"].copy()
    header = image_set.header["G1"]["A"]["sharp"]

    config = PSFConvolutionConfig(kernel_truncate=3.0)
    PointSpreadFunction.convolution(
        image,
        header,
        error,
        "G1",
        "A",
        "sharp",
        image_set,
        convolution_engine=PSFConvolutionEngine(config),
        psfconv_config=config,
    )

    sigma = PointSpreadFunction.extra_sigma_arcsec(image_set, "G1", "A", "sharp")
    kernel = PointSpreadFunction.gaussian_matching_kernel(header, sigma, truncate=3.0)
    expected = np.sqrt(np.maximum(oaconvolve(error ** 2, kernel ** 2, mode="same"), 0.0))
    np.testing.assert_allclose(
        image_set.error["G1"]["A"]["sharp"],
        expected,
        rtol=2e-5,
        atol=1e-7,
    )


def test_zero_std_map_is_not_convolved_or_updated():
    image = np.ones((31, 31), dtype=np.float32)
    error = np.zeros_like(image)
    image_set = SimpleNamespace(
        psf={"G1": {"A": {"sharp": 1.0}, "B": {"target": 3.0}}},
        update_data=mock.Mock(),
        update_error=mock.Mock(),
    )
    engine = mock.Mock(wraps=PSFConvolutionEngine())

    PointSpreadFunction.convolution(
        image,
        make_wcs_header(size=31),
        error,
        "G1",
        "A",
        "sharp",
        image_set,
        convolution_engine=engine,
    )

    image_set.update_data.assert_called_once()
    image_set.update_error.assert_not_called()
    assert engine.convolve.call_count == 1


def test_nan_padded_zero_std_map_keeps_zero_skip_behavior():
    image = np.ones((31, 31), dtype=np.float32)
    error = np.zeros_like(image)
    image[:8] = np.nan
    error[:8] = np.nan
    image_set = SimpleNamespace(
        psf={"G1": {"A": {"sharp": 1.0}, "B": {"target": 3.0}}},
        update_data=mock.Mock(),
        update_error=mock.Mock(),
    )

    PointSpreadFunction.convolution(
        image,
        make_wcs_header(size=31),
        error,
        "G1",
        "A",
        "sharp",
        image_set,
    )

    image_set.update_data.assert_called_once()
    image_set.update_error.assert_not_called()
    assert np.any(np.isnan(image_set.update_data.call_args.args[0]))


def test_negative_std_reports_target():
    image = np.ones((31, 31), dtype=np.float32)
    error = np.ones_like(image)
    error[10, 10] = -1.0
    image_set = SimpleNamespace(
        psf={"G1": {"A": {"sharp": 1.0}, "B": {"target": 3.0}}},
        update_data=mock.Mock(),
        update_error=mock.Mock(),
    )

    with pytest.raises(ValueError, match="negative.*G1/A/sharp"):
        PointSpreadFunction.convolution(
            image,
            make_wcs_header(size=31),
            error,
            "G1",
            "A",
            "sharp",
            image_set,
        )
    image_set.update_data.assert_not_called()
    image_set.update_error.assert_not_called()


def test_cpu_default_does_not_import_cupy():
    original_import = builtins.__import__
    imported = []

    def recording_import(name, *args, **kwargs):
        imported.append(name)
        return original_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=recording_import):
        engine = PSFConvolutionEngine()

    assert engine.backend == "cpu"
    assert not any(name == "cupy" or name.startswith("cupyx") for name in imported)


def test_unavailable_gpu_warns_once_and_falls_back_to_cpu():
    config = PSFConvolutionConfig(use_gpu=True, gpu_fallback="cpu")
    with mock.patch.dict(sys.modules, {"cupy": None}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            engine = PSFConvolutionEngine(config)

    assert engine.backend == "cpu"
    assert len(caught) == 1
    assert "all remaining images" in str(caught[0].message)


def test_gpu_branch_matches_cpu_with_equivalent_overlap_add():
    class FakeCupy:
        @staticmethod
        def asarray(value):
            return np.asarray(value)

        @staticmethod
        def asnumpy(value):
            return np.asarray(value)

    array = np.arange(81, dtype=np.float32).reshape(9, 9)
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16
    expected = PSFConvolutionEngine().convolve(array, kernel)
    engine = PSFConvolutionEngine()
    engine.backend = "gpu"
    engine._cupy = FakeCupy()
    engine._gpu_oaconvolve = oaconvolve

    np.testing.assert_allclose(engine.convolve(array, kernel), expected, rtol=1e-6, atol=1e-6)


def test_runtime_gpu_failure_downgrades_all_remaining_calls_once():
    class FakeCupy:
        @staticmethod
        def asarray(value):
            return np.asarray(value)

        @staticmethod
        def asnumpy(value):
            return np.asarray(value)

    engine = PSFConvolutionEngine(PSFConvolutionConfig(use_gpu=False))
    engine.backend = "gpu"
    engine._cupy = FakeCupy()
    engine._gpu_oaconvolve = mock.Mock(side_effect=RuntimeError("out of memory"))
    array = np.ones((9, 9), dtype=np.float32)
    kernel = np.ones((3, 3), dtype=np.float32) / 9

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = engine.convolve(array, kernel)
        second = engine.convolve(array, kernel)

    assert engine.backend == "cpu"
    assert len(caught) == 1
    np.testing.assert_allclose(first, second)


def test_final_trim_larger_than_the_field_is_fitted_with_an_alert():
    # 0.18 (design 9(d)): a trim larger than the registered field is reduced to
    # the largest size that fits, with an alert, instead of failing.
    image_set = SyntheticImageSet()
    image_set.add("OBS", "band", scale=1.0, psf=3.0, size=21)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Register.trim(
            image_set.data["G1"]["OBS"]["band"],
            image_set.header["G1"]["OBS"]["band"],
            image_set.error["G1"]["OBS"]["band"],
            "G1",
            "OBS",
            "band",
            image_set,
            trim_size=(30, 30),
            metadata_resolver=FixedResolver(),
        )

    shape = image_set.data["G1"]["OBS"]["band"].shape
    assert shape[0] <= 21 and shape[1] <= 21 and min(shape) >= 19
    assert image_set.header["G1"]["OBS"]["band"]["TRIMREQ"] == "(30, 30)"
    messages = [str(item.message) for item in caught]
    assert any("larger than the registered field" in message for message in messages)


def test_pipeline_inserts_pretrim_before_convolution_and_registration():
    from Spec7DT.utils import pipeline as pipeline_module

    processes = {name: False for name in (
        "background", "psf", "psfconv", "register", "trim", "unit",
        "dered", "mask", "skyinter", "bin", "cutout",
    )}
    processes.update(psfconv=True, register=True, trim=True)
    steps = []

    def fake_execute(self, *args, **kwargs):
        del args, kwargs
        steps.extend(step["name"] for step in self.pipeline_steps)
        return self.galaxy_image_set

    with mock.patch.object(pipeline_module.ImageProcessingPipeline, "execute", fake_execute), \
            mock.patch.object(pipeline_module.inputGenerator, "dataframe_generator", return_value=None):
        pipeline_module.execute_pipeline(
            SimpleNamespace(),
            cat_type="goyangyi",
            processes=processes,
            trim_size=(10, 10),
            psfconv_config={"pretrim_fov": 20 * u.arcsec},
        )

    assert steps == [
        "Pre-convolution Trim",
        "Convolve with PSF",
        "SWarp Registration",
        "Trimming",
    ]


def test_pipeline_passes_local_measurement_config_before_actual_pretrim():
    from Spec7DT.utils import pipeline as pipeline_module

    processes = {name: False for name in (
        "background", "psf", "psfconv", "register", "trim", "unit",
        "dered", "mask", "skyinter", "bin", "cutout",
    )}
    processes.update(psf=True, psfconv=True)
    captured_steps = []

    def fake_execute(self, *args, **kwargs):
        del args, kwargs
        captured_steps.extend(self.pipeline_steps)
        return self.galaxy_image_set

    with mock.patch.object(
        pipeline_module.Filters,
        "ensure_filters_for_image_set",
        return_value={},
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
            SimpleNamespace(),
            cat_type="goyangyi",
            processes=processes,
            psfconv_config={
                "pretrim_fov": 20 * u.arcsec,
                "psf_measurement_region": "pretrim",
            },
        )

    assert [step["name"] for step in captured_steps] == [
        "Extract PSF",
        "Pre-convolution Trim",
        "Convolve with PSF",
    ]
    extract_config = captured_steps[0]["config"]["psfconv_config"]
    assert isinstance(extract_config, PSFConvolutionConfig)
    assert extract_config.pretrim_fov == (20 * u.arcsec, 20 * u.arcsec)
    assert extract_config.psf_measurement_region == "pretrim"


def test_pipeline_reports_per_target_and_step_elapsed_time(capsys):
    from Spec7DT.utils import pipeline as pipeline_module

    image_set = SimpleNamespace(
        data={"G1": {"OBS": {"B": np.ones((3, 3), dtype=np.float32)}}},
        header={"G1": {"OBS": {"B": make_wcs_header(size=3)}}},
        error={"G1": {"OBS": {"B": np.zeros((3, 3), dtype=np.float32)}}},
    )
    pipeline = pipeline_module.ImageProcessingPipeline(image_set, metadata_resolver=object())
    pipeline.add_step(lambda band: None, step_name="Timed Step")

    with mock.patch.object(
        pipeline_module,
        "perf_counter",
        side_effect=[100.0, 101.0, 102.25, 104.0],
    ):
        pipeline.execute()

    output = capsys.readouterr().out
    assert "completed for G1/OBS/B" not in output
    assert "Timed Step" in output
    assert "4.000s" in output

    pipeline.execute(verbose=True, output_config={"progress": False})
    verbose_output = capsys.readouterr().out
    assert "completed for G1/OBS/B" in verbose_output


def test_pretrim_configuration_requires_enabled_convolution():
    from Spec7DT.utils import pipeline as pipeline_module

    with pytest.raises(ValueError, match="requires the psfconv"):
        pipeline_module.execute_pipeline(
            SimpleNamespace(),
            cat_type="goyangyi",
            processes={"psfconv": False},
            psfconv_config={"pretrim_fov": 20 * u.arcsec},
        )
