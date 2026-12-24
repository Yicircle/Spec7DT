"""PSF-homogenized (PSFMODE='CUBE-COMMON') SPHEREx mosaic cube support.

Synthetic cubes cover every code path.  Tests marked "real" use the producer's
cubes when they are present and are skipped otherwise.
"""

import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from Spec7DT.division.binning import Bin
from Spec7DT.handlers.spherex_mosaic_psf import (
    SpherexMosaicPSFSynthesisConfig,
    _group_products,
    spherex_mosaic_synthesis_required,
)
from Spec7DT.handlers.spherex_psfcommon import SpherexPSFCommonProvider, broadened_sigma
from Spec7DT.handlers.spherex_response import band_name_for_channel
from Spec7DT.manipulation.sky_interpolate import interpolate_sky
from Spec7DT.noise import NoiseCorrelation
from Spec7DT.psf.models import PSFRequest
from Spec7DT.reduction.background import BackgroundConfig, backgroundSubtraction
from Spec7DT.reduction.PSF_safe import (
    SafePointSpreadFunction,
    SafePSFConfig,
    _resample_model,
    _validate_psf,
)
from Spec7DT.reduction.registration import Register, _ImageTarget, _RegisteredTarget
from Spec7DT.utils import pipeline as pipeline_module
from Spec7DT.utils.file_handler import GalaxyImageSet, ImageQuery
import Spec7DT
from Spec7DT.handlers import spherex_psfcommon
from Spec7DT.utils.checkpoint import _package_version
from Spec7DT.utils.spherex_cube import (
    NOISE_CORRELATION_BLOCK_SIZES,
    SYS_COMPONENT_KEYS,
    SpherexMosaicImporter,
    block_correlation_factor,
    negative_hole_mask,
    parse_extbias,
    parse_syscorr,
    parse_version_int,
    parse_version_tuple,
    resolve_error_scale,
    spherex_prf,
    syscorr_problems,
)
from Spec7DT.utils.unit import INVALID_ERROR_FILL, conversion


TEST_DIR = Path(os.environ.get("SPEC7DT_TEST_DATA", Path(__file__).resolve().parent))
REAL_NGC3627 = Path(os.environ.get(
    "SPEC7DT_PSFCOMMON_NGC3627",
    TEST_DIR / "NGC3627" / "NGC3627-SPHEREx-MOSAIC-PSFCOMMON.fits",
))
REAL_NGC3627_DR1 = Path(os.environ.get(
    "SPEC7DT_PSFCOMMON_NGC3627_DR1",
    TEST_DIR / "NGC3627" / "NGC3627-DR1-SPHEREx-MOSAIC-PSFCOMMON.fits",
))
REAL_NGC0628_QR3 = Path(os.environ.get(
    "SPEC7DT_PSFCOMMON_NGC0628_QR3",
    "/data9/wohylee/4_Python_codes/SPHEREx_Query/spherex_output/NGC_0628_qr3/psf_v1/"
    "NGC0628-SPHEREx-MOSAIC-MOSAIC-AREA-PSFCOMMON.fits",
))
REAL_NATIVE = [
    TEST_DIR / "NGC3627" / "NGC3627-SPHEREx-MOSAIC.fits",
    TEST_DIR / "NGC0628" / "NGC0628-SPHEREx-MOSAIC.fits",
]

SIGMA = 1.124
SCALE_DEG = 6.15 / 3600.0
SIZE = 41
PLANES = 6
HE_PLANE = 2
EMPTY_PLANE = 4
MISMATCH_PLANE = 5
LOW_COVERAGE = (5, 5)
REJECTED = (6, 6)
NON_REJECTED_FLAG = (7, 7)
# Synthetic DR1-style metadata (PLQVER 6.1, PROJVER 7, OS-COVARIANCE NOISE_CORR).
SYSCORR = "PLANE:PLANE,DICHROIC:PLANE,PSF:DETECTOR,CAL:DETECTOR"
EXTBIAS = "1.9,1.4,1.5,4.1,4.7,7.5"
SYS_COMPONENTS = {"PLANE": 0.018, "DICHROIC": 0.035, "PSF": 0.015, "CAL": 0.01}
PARTIAL_BIT = 5          # deliberately not bit 8: the bit is found by its BITn name
OTHER_BIT = 8
PARTIAL_ROWS = slice(10, 15)
# PLQVER 6.2 wing keys (percent per detector) of the producer's products.
WING_F = (1.9, 1.4, 1.5, 4.1, 4.7, 7.5)
WING_E = (0.5, 0.6, 0.6, 0.6, 0.75, 1.9)
WING_X = (2.3, 1.5, 2.2, 2.9, 3.5, 6.6)
# Producer Q22, NGC 3627 psf_v5: ((bx, by), plane) -> (flux, stat, total [mJy], sky [MJy/sr]).
PRODUCER_REFERENCE = {
    ((48, 48), 3): (108.414, 0.1899, 2.7684, 0.0168),
    ((48, 48), 30): (232.023, 0.2845, 5.3189, 0.0262),
    ((48, 48), 60): (121.508, 0.22083, 3.49490, 0.0195),
    ((48, 48), 95): (62.433, 0.24665, 2.81956, 0.0447),
    ((57, 42), 3): (0.3116, 0.03048, 0.03150, 0.0168),
    ((57, 42), 30): (0.4751, 0.03063, 0.03250, 0.0262),
    ((57, 42), 60): (0.2345, 0.02942, 0.03018, 0.0195),
}


def _edit_cube(path, edit):
    """Apply ``edit(hdul)`` to a written synthetic cube in place."""

    with fits.open(path, mode="update") as hdul:
        edit(hdul)


def _cube_header(unit):
    wcs = WCS(naxis=3)
    wcs.wcs.crpix = [21.0, 21.0, 1.0]
    wcs.wcs.cdelt = [-SCALE_DEG, SCALE_DEG, 1.0]
    wcs.wcs.crval = [170.0, 13.0, 1.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN", "WAVE"]
    wcs.wcs.cunit = ["deg", "deg", "um"]
    header = wcs.to_header()
    header["BUNIT"] = unit
    return header


def _noise_corr():
    corr = np.zeros((15, 15), dtype=np.float32)
    corr[7, 7] = 1.0
    corr[7, 6] = corr[7, 8] = corr[6, 7] = corr[8, 7] = 0.5
    corr[6, 6] = corr[6, 8] = corr[8, 6] = corr[8, 8] = 0.25
    return corr


def _psf_tiles(sigma=SIGMA, tiles=4):
    native = spherex_prf(sigma, 1)
    start = (native.shape[0] - 11) // 2
    tile = native[start:start + 11, start:start + 11]
    return np.repeat((tile / tile.sum())[None], tiles, axis=0).astype(np.float32)


def write_psfcommon_cube(
    path,
    *,
    mode="CUBE-COMMON",
    psfmatch=True,
    rejmask=True,
    version="SSDC R7 202607 Table 2",
    dr1=False,
    noise_corr=None,
):
    """Write a small CUBE-COMMON cube; ``dr1=True`` adds the DR1 metadata."""

    rng = np.random.default_rng(1)
    shape = (PLANES, SIZE, SIZE)
    science = (1.0 + 0.01 * rng.standard_normal(shape)).astype(np.float32)
    science[EMPTY_PLANE] = np.nan
    science[0, 0, 0] = np.nan
    error = np.full(shape, 0.1, dtype=np.float32)
    coverage = np.ones(shape, dtype=np.float32)
    coverage[:, LOW_COVERAGE[0], LOW_COVERAGE[1]] = 0.5
    flags = np.zeros(shape, dtype=np.uint32)
    flags[:, REJECTED[0], REJECTED[1]] = 1
    flags[:, NON_REJECTED_FLAG[0], NON_REJECTED_FLAG[1]] = 2

    bands = [band_name_for_channel(1, subchannel) for subchannel in range(1, PLANES + 1)]
    wavelengths = np.array([int(band[1:]) / 1000.0 for band in bands], dtype=np.float32)
    primary = fits.Header({"SPCVER": version, "CREATOR": "unit-test", "PSFCOVTH": 0.999})
    if psfmatch is not None:
        primary["PSFMATCH"] = bool(psfmatch)
    if mode is not None:
        primary["PSFMODE"] = mode

    channels = fits.BinTableHDU.from_columns([
        fits.Column(name="DETECTOR", format="I", array=np.ones(PLANES)),
        fits.Column(name="SUBCHAN", format="I", array=np.arange(1, PLANES + 1)),
        fits.Column(name="WAVELENGTH", format="E", array=wavelengths),
        fits.Column(name="WL_MIN", format="E", array=wavelengths - 0.01),
        fits.Column(name="WL_MAX", format="E", array=wavelengths + 0.01),
        fits.Column(name="R", format="E", array=np.full(PLANES, 42.0)),
        fits.Column(name="BANDWIDTH", format="E", array=np.full(PLANES, 0.02)),
    ], name="SPECTRAL_CHANNELS")
    planeq = ["OK"] * PLANES
    planeq[HE_PLANE] = "HE1083"
    planeq[1] = "HE1083_WING"
    psfq = ["UNTESTED"] * PLANES
    psfq[MISMATCH_PLANE] = "MISMATCH"
    r80_excess = np.full(PLANES, np.nan, dtype=np.float32)
    r80_excess[MISMATCH_PLANE] = 0.02
    sys_frac = np.full(PLANES, 0.01)
    component_columns = []
    if dr1:
        components = {name: np.full(PLANES, value) for name, value in SYS_COMPONENTS.items()}
        components["DICHROIC"][::2] = 0.0
        sys_frac = np.sqrt(sum(values ** 2 for values in components.values()))
        component_columns = [
            fits.Column(name=f"SYS_{name}", format="E", array=values)
            for name, values in components.items()
        ]
    quality = fits.BinTableHDU.from_columns([
        fits.Column(name="PLANE", format="J", array=np.arange(PLANES)),
        fits.Column(name="PLANEQ", format="12A", array=planeq),
        fits.Column(name="QFLAGS", format="J", array=np.arange(PLANES)),
        fits.Column(name="ERRSCALE", format="E", array=np.full(PLANES, 1.3)),
        fits.Column(name="PSFQ", format="8A", array=psfq),
        fits.Column(name="PSF_R80_EXCESS", format="E", array=r80_excess),
        *component_columns,
        fits.Column(name="SYS_FRAC", format="E", array=sys_frac),
    ], name="PLANE_QUALITY")
    quality.header["PLQVER"] = "6.1" if dr1 else "4"
    noise_corr_hdu = fits.ImageHDU(
        np.repeat((_noise_corr() if noise_corr is None else noise_corr)[None], PLANES, axis=0),
        name="NOISE_CORR",
    )
    extra_hdus = []
    if dr1:
        primary["PROJVER"] = "7"
        primary["NCORRVER"] = 2
        primary["EXTBIAS"] = EXTBIAS
        primary["EPSFSTMP"] = "33x33@5x"
        quality.header["SYSCORR"] = SYSCORR
        noise_corr_hdu.header["NCORRMTH"] = "OS-COVARIANCE"
        psf_mask = np.zeros(shape, dtype=np.uint16)
        psf_mask[:, PARTIAL_ROWS, :] |= 1 << PARTIAL_BIT
        psf_mask[:, REJECTED[0], REJECTED[1]] |= 1 << PARTIAL_BIT   # invalid: not counted
        psf_mask[:, 20:25, :] |= 1 << OTHER_BIT
        mask_hdu = fits.ImageHDU(psf_mask, name="PSF_MASK")
        mask_hdu.header[f"BIT{PARTIAL_BIT}"] = "PARTIAL_REJECTION"
        mask_hdu.header[f"BIT{OTHER_BIT}"] = "SINGLE_EXPOSURE"
        extra_hdus.append(mask_hdu)
    psf_inputs = fits.BinTableHDU.from_columns([
        fits.Column(name="MODE", format="11A", array=[mode or ""] * PLANES),
        fits.Column(name="PLANE", format="J", array=np.arange(PLANES)),
        fits.Column(name="TARGET_SIGMA", format="E", array=np.full(PLANES, SIGMA)),
    ], name="PSF_INPUTS")
    flags_hdu = fits.ImageHDU(flags, name="FLAGS")
    if rejmask:
        flags_hdu.header["REJMASK"] = 1
        flags_hdu.header["REJBITS"] = "0"
    wavelength_eff = np.broadcast_to(wavelengths[:, None, None], shape).astype(np.float32)

    fits.HDUList([
        fits.PrimaryHDU(header=primary),
        fits.ImageHDU(science, header=_cube_header("mJy/pixel"), name="IMAGE_MJYPIX"),
        fits.ImageHDU(error, header=_cube_header("mJy/pixel"), name="ERROR_MJYPIX"),
        flags_hdu,
        fits.ImageHDU(coverage, name="PSF_COVERAGE"),
        noise_corr_hdu,
        fits.ImageHDU(wavelength_eff, name="WAVELENGTH_EFF"),
        fits.ImageHDU(
            np.repeat(_psf_tiles()[None], PLANES, axis=0),
            name="PSF_GRID",
        ),
        channels,
        quality,
        psf_inputs,
        *extra_hdus,
    ]).writeto(path)
    return bands


def _band_for_plane(image_set, galaxy, plane):
    for band, product in image_set.product_metadata[galaxy]["SPHEREx"].items():
        if product.plane == plane:
            return band
    raise KeyError(plane)


def _quiet_load(path, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SpherexMosaicImporter().load(path, galaxy_name="NGC9999", **kwargs)


def _recorded_load(path, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        image_set = SpherexMosaicImporter().load(path, **kwargs)
    return image_set, [str(item.message) for item in caught], caught


NATIVE_PROVENANCE_KEYS = {
    "adapter", "spectral_channel_hdu", "subchannel", "source_plane",
    "nhits_hdu", "inputs_hdu", "wl_min_um", "wl_max_um",
}
NEW_HEADER_KEYS = (*SYS_COMPONENT_KEYS.values(), "SPXSYSCR", "SPXNCMTH", "SPXEXTB", "SPXPRJF")


class PsfCommonImportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.cube = self.root / "NGC9999-SPHEREx-MOSAIC-PSFCOMMON.fits"
        self.bands = write_psfcommon_cube(self.cube)

    def tearDown(self):
        self.directory.cleanup()

    def test_t3_planes_are_screened_and_reported(self):
        image_set = _quiet_load(self.cube)
        imported = sorted(p.plane for p in image_set.product_metadata["NGC9999"]["SPHEREx"].values())
        self.assertEqual(imported, [0, 1, 3, 5])
        dropped = image_set._spherex_dropped_planes["NGC9999"]
        self.assertEqual(
            [(item["plane"], item["reasons"]) for item in dropped],
            [(HE_PLANE, ["HE1083"]), (EMPTY_PLANE, ["empty"])],
        )
        self.assertEqual(dropped[0]["band"], self.bands[HE_PLANE])

    def test_t3_query_merges_dropped_planes(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image_set = ImageQuery.querySpherexCube(self.cube, galaxy_name="NGC9999")
        self.assertEqual(len(image_set._spherex_dropped_planes["NGC9999"]), 2)

    def test_explicit_channels_are_kept_with_a_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            image_set = SpherexMosaicImporter().load(
                self.cube, galaxy_name="NGC9999", channels=[0, HE_PLANE]
            )
        self.assertEqual(len(image_set.data["NGC9999"]["SPHEREx"]), 2)
        self.assertEqual(image_set._spherex_dropped_planes["NGC9999"], [])
        self.assertTrue(any("would have been dropped" in str(item.message) for item in caught))

    def test_drop_flagged_planes_false_keeps_he_and_empty_planes(self):
        image_set = _quiet_load(self.cube, drop_flagged_planes=False)
        self.assertEqual(len(image_set.data["NGC9999"]["SPHEREx"]), PLANES)

    def test_mismatch_policy_drop_and_validation(self):
        image_set = _quiet_load(self.cube, psf_mismatch_policy="drop")
        reasons = {item["plane"]: item["reasons"] for item in image_set._spherex_dropped_planes["NGC9999"]}
        self.assertEqual(reasons[MISMATCH_PLANE], ["PSF_MISMATCH"])
        with self.assertRaises(ValueError):
            _quiet_load(self.cube, psf_mismatch_policy="widen")

    def test_r3_invalid_pixels_are_nan_in_data_and_error(self):
        image_set = _quiet_load(self.cube)
        band = _band_for_plane(image_set, "NGC9999", 0)
        data = image_set.data["NGC9999"]["SPHEREx"][band]
        error = image_set.error["NGC9999"]["SPHEREx"][band]
        for pixel in ((0, 0), LOW_COVERAGE, REJECTED):
            self.assertTrue(np.isnan(data[pixel]) and np.isnan(error[pixel]), pixel)
        self.assertTrue(np.isfinite(data[NON_REJECTED_FLAG]))
        self.assertEqual(int(np.count_nonzero(np.isnan(data))), 3)

    def test_missing_rejmask_skips_flag_term_with_warning(self):
        cube = self.root / "norej.fits"
        write_psfcommon_cube(cube, rejmask=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            image_set = SpherexMosaicImporter().load(cube, galaxy_name="NGC9999")
        band = _band_for_plane(image_set, "NGC9999", 0)
        self.assertTrue(np.isfinite(image_set.data["NGC9999"]["SPHEREx"][band][REJECTED]))
        self.assertTrue(any("REJMASK" in str(item.message) for item in caught))

    def test_r4_band_header_keys(self):
        image_set = _quiet_load(self.cube)
        header = image_set.header["NGC9999"]["SPHEREx"][_band_for_plane(image_set, "NGC9999", 1)]
        self.assertIs(header["SPXPSFH"], True)
        self.assertEqual(header["SPXPSFMD"], "CUBE-COMMON")
        self.assertAlmostEqual(header["SPXTSIG"], SIGMA, places=5)
        self.assertEqual(header["SPXPLQ"], "HE1083_WING")
        self.assertEqual(header["SPXQFLG"], 1)
        self.assertAlmostEqual(header["SPXSYS"], 0.01, places=6)
        self.assertAlmostEqual(header["SPXERRSC"], 1.3, places=6)
        self.assertEqual(header["SPXPSFQ"], "UNTESTED")
        self.assertNotIn("SPXR80X", header)
        for size in range(2, 8):
            self.assertAlmostEqual(
                header[f"NCORRF{size}"], block_correlation_factor(_noise_corr(), size)
            )
        self.assertAlmostEqual(header["NCORRSC"], 6.15, places=6)
        self.assertAlmostEqual(header["SPXLAMEF"], int(self.bands[1][1:]) / 1000.0, places=5)
        self.assertNotIn("PSFMATCH", header)
        self.assertNotIn("PSFMODE", header)
        mismatch = image_set.header["NGC9999"]["SPHEREx"][
            _band_for_plane(image_set, "NGC9999", MISMATCH_PLANE)
        ]
        self.assertEqual(mismatch["SPXPSFQ"], "MISMATCH")
        self.assertAlmostEqual(mismatch["SPXR80X"], 0.02, places=6)

    def test_r5_product_metadata(self):
        image_set = _quiet_load(self.cube)
        product = image_set.product_metadata["NGC9999"]["SPHEREx"][
            _band_for_plane(image_set, "NGC9999", MISMATCH_PLANE)
        ]
        self.assertEqual(product.product_kind, "coadd")
        self.assertTrue(product.requires_output_effective_psf)
        provenance = product.provenance
        self.assertTrue(provenance["psf_homogenized"])
        self.assertAlmostEqual(provenance["target_sigma_pixel"], SIGMA, places=5)
        self.assertEqual(provenance["psf_grid_hdu"], "PSF_GRID")
        self.assertEqual(provenance["psf_quality"]["psfq"], "MISMATCH")
        self.assertAlmostEqual(provenance["psf_quality"]["r80_excess"], 0.02, places=6)
        self.assertEqual(provenance["psf_mismatch_policy"], "keep")

    def test_t7_cube_plane_and_unknown_modes_are_rejected(self):
        plane_cube = self.root / "plane.fits"
        write_psfcommon_cube(plane_cube, mode="CUBE-PLANE")
        with self.assertRaisesRegex(ValueError, "CUBE-PLANE"):
            SpherexMosaicImporter().load(plane_cube, galaxy_name="NGC9999")
        unknown = self.root / "unknown.fits"
        write_psfcommon_cube(unknown, mode=None)
        with self.assertRaisesRegex(ValueError, "unsupported PSFMODE"):
            SpherexMosaicImporter().load(unknown, galaxy_name="NGC9999")

    def test_t1_native_cube_path_is_unchanged(self):
        native = self.root / "native.fits"
        write_psfcommon_cube(native, mode=None, psfmatch=False)
        image_set = _quiet_load(native)
        self.assertEqual(len(image_set.data["NGC9999"]["SPHEREx"]), PLANES)
        self.assertFalse(hasattr(image_set, "_spherex_dropped_planes"))
        cube = fits.getdata(native, "IMAGE_MJYPIX")
        for band, product in image_set.product_metadata["NGC9999"]["SPHEREx"].items():
            np.testing.assert_array_equal(image_set.data["NGC9999"]["SPHEREx"][band], cube[product.plane])
            header = image_set.header["NGC9999"]["SPHEREx"][band]
            self.assertNotIn("SPXPSFH", header)
            self.assertNotIn("NCORRF3", header)
            self.assertEqual(set(product.provenance), NATIVE_PROVENANCE_KEYS)


class ProductMetadataTests(unittest.TestCase):
    """0.17.0 handoff items 1, 3, 4 (record only), 6 and 9."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.dr1 = self.root / "NGC9999-DR1-SPHEREx-MOSAIC-PSFCOMMON.fits"
        self.old = self.root / "NGC9999-SPHEREx-MOSAIC-PSFCOMMON.fits"
        write_psfcommon_cube(self.dr1, dr1=True)
        write_psfcommon_cube(self.old)

    def tearDown(self):
        self.directory.cleanup()

    def test_parsers_are_robust_to_padding_and_types(self):
        self.assertEqual(parse_version_tuple("6.1     "), (6, 1))
        self.assertEqual(parse_version_tuple("4       "), (4,))
        self.assertEqual(parse_version_tuple(7), (7,))
        self.assertEqual(parse_version_tuple(6.1), (6, 1))
        self.assertEqual(parse_version_tuple([6, 1]), (6, 1))
        self.assertEqual(parse_version_tuple("v7"), (7,))
        for value in (None, "", "   ", "abc", True):
            self.assertIsNone(parse_version_tuple(value), value)
        self.assertEqual(parse_version_int(" 7 "), 7)
        self.assertEqual(parse_version_int("6.1"), 6)
        self.assertIsNone(parse_version_int(None))
        self.assertLess(parse_version_tuple("4"), (6,))
        self.assertGreaterEqual(parse_version_tuple("6.1"), (6,))
        self.assertEqual(
            parse_syscorr(" plane:plane, DICHROIC:PLANE,PSF:DETECTOR,CAL:DETECTOR ,bad,"),
            {"PLANE": "PLANE", "DICHROIC": "PLANE", "PSF": "DETECTOR", "CAL": "DETECTOR"},
        )
        self.assertEqual(parse_syscorr(None), {})
        np.testing.assert_allclose(parse_extbias(EXTBIAS), [0.019, 0.014, 0.015, 0.041, 0.047, 0.075])
        self.assertEqual(parse_extbias("1.0, x,2"), (0.01, None, 0.02))
        self.assertEqual(parse_extbias(None), ())

    def test_dr1_keys_provenance_and_no_version_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", fits.verify.VerifyWarning)
            image_set, messages, _ = _recorded_load(self.dr1, galaxy_name="NGC9999")
        for text in ("PLQVER", "PROJVER", "NCORRMTH", "outermost lag"):
            self.assertFalse(any(text in message for message in messages), (text, messages))
        table = fits.getdata(self.dr1, "PLANE_QUALITY")
        for band, header in image_set.header["NGC9999"]["SPHEREx"].items():
            product = image_set.product_metadata["NGC9999"]["SPHEREx"][band]
            row = table[product.plane]
            for component, key in SYS_COMPONENT_KEYS.items():
                self.assertAlmostEqual(header[key], float(row[f"SYS_{component}"]), places=7)
                self.assertAlmostEqual(
                    product.provenance["sys_components"][component],
                    float(row[f"SYS_{component}"]),
                    places=7,
                )
            hypot = np.sqrt(sum(header[key] ** 2 for key in SYS_COMPONENT_KEYS.values()))
            self.assertAlmostEqual(hypot, header["SPXSYS"], delta=1e-6)
            self.assertEqual(header["SPXSYSCR"], SYSCORR)
            self.assertEqual(header["SPXNCMTH"], "OS-COVARIANCE")
            self.assertAlmostEqual(header["SPXEXTB"], 0.019)  # every synthetic plane is D1
            for size in NOISE_CORRELATION_BLOCK_SIZES:
                self.assertAlmostEqual(
                    header[f"NCORRF{size}"], block_correlation_factor(_noise_corr(), size)
                )
            provenance = product.provenance
            self.assertEqual(provenance["plane_quality_version"], (6, 1))
            self.assertEqual(provenance["projection_version"], 7)
            self.assertEqual(provenance["sys_correlation"], parse_syscorr(SYSCORR))
            self.assertEqual(provenance["noise_corr_method"], "OS-COVARIANCE")
            self.assertEqual(provenance["noise_corr_version"], 2)
            self.assertAlmostEqual(provenance["extbias_fraction"], 0.019)
            self.assertFalse(provenance["mask_partial_rejection"])
            self.assertEqual(provenance["epsf_stamp"], "33x33@5x")
        self.assertEqual(
            [size for size in NOISE_CORRELATION_BLOCK_SIZES], list(range(2, 17))
        )
        # The long SYSCORR card must survive a FITS round trip without a VerifyWarning.
        with warnings.catch_warnings():
            warnings.simplefilter("error", fits.verify.VerifyWarning)
            text = fits.PrimaryHDU(header=header).header.tostring()
        self.assertIn(SYSCORR, text)

    def test_old_cube_warns_and_has_no_component_keys(self):
        image_set, messages, _ = _recorded_load(self.old, galaxy_name="NGC9999")
        for text in ("PLQVER=4 < 6", "PROJVER=missing", "NCORRMTH=missing"):
            self.assertTrue(any(text in message for message in messages), (text, messages))
        for band, header in image_set.header["NGC9999"]["SPHEREx"].items():
            for key in (*SYS_COMPONENT_KEYS.values(), "SPXSYSCR", "SPXEXTB", "SPXPRJF"):
                self.assertNotIn(key, header)
            self.assertEqual(header["SPXNCMTH"], "UNKNOWN")
            self.assertAlmostEqual(header["SPXSYS"], 0.01, places=6)
            provenance = image_set.product_metadata["NGC9999"]["SPHEREx"][band].provenance
            self.assertEqual(provenance["plane_quality_version"], (4,))
            self.assertIsNone(provenance["projection_version"])
            self.assertEqual(provenance["sys_components"], dict.fromkeys(SYS_COMPONENT_KEYS))
            self.assertEqual(provenance["sys_correlation"], {})
            self.assertIsNone(provenance["noise_corr_method"])
            self.assertIsNone(provenance["extbias_fraction"])
            self.assertIsNone(provenance["partial_rejection_fraction"])

    def test_partial_rejection_fraction_is_recorded_and_optionally_masked(self):
        valid = SIZE * SIZE - 3           # (0, 0), LOW_COVERAGE and REJECTED are invalid
        flagged = 5 * SIZE                # PARTIAL_ROWS; the flag on REJECTED is not counted
        recorded = _quiet_load(self.dr1)
        band = _band_for_plane(recorded, "NGC9999", 0)
        header = recorded.header["NGC9999"]["SPHEREx"][band]
        self.assertAlmostEqual(header["SPXPRJF"], flagged / valid)
        provenance = recorded.product_metadata["NGC9999"]["SPHEREx"][band].provenance
        self.assertAlmostEqual(provenance["partial_rejection_fraction"], flagged / valid)
        data = recorded.data["NGC9999"]["SPHEREx"][band]
        self.assertEqual(int(np.count_nonzero(np.isnan(data))), 3)

        masked = _quiet_load(self.dr1, mask_partial_rejection=True)
        data = masked.data["NGC9999"]["SPHEREx"][band]
        error = masked.error["NGC9999"]["SPHEREx"][band]
        self.assertEqual(int(np.count_nonzero(np.isnan(data))), 3 + flagged)
        self.assertTrue(np.all(np.isnan(data[PARTIAL_ROWS])) and np.all(np.isnan(error[PARTIAL_ROWS])))
        self.assertTrue(np.all(np.isfinite(data[20:25, 1:])))   # other PSF_MASK bits are ignored
        self.assertAlmostEqual(
            masked.header["NGC9999"]["SPHEREx"][band]["SPXPRJF"], flagged / valid
        )
        self.assertTrue(
            masked.product_metadata["NGC9999"]["SPHEREx"][band].provenance["mask_partial_rejection"]
        )

    def test_query_forwards_mask_partial_rejection(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image_set = ImageQuery.querySpherexCube(
                self.dr1, galaxy_name="NGC9999", channels=[0], mask_partial_rejection=True
            )
        band = next(iter(image_set.data["NGC9999"]["SPHEREx"]))
        self.assertTrue(np.all(np.isnan(image_set.data["NGC9999"]["SPHEREx"][band][PARTIAL_ROWS])))

    def test_mask_partial_rejection_without_bit_warns(self):
        image_set, messages, _ = _recorded_load(
            self.old, galaxy_name="NGC9999", mask_partial_rejection=True
        )
        self.assertTrue(any("PARTIAL_REJECTION" in message for message in messages))
        band = _band_for_plane(image_set, "NGC9999", 0)
        self.assertEqual(
            int(np.count_nonzero(np.isnan(image_set.data["NGC9999"]["SPHEREx"][band]))), 3
        )

    def test_legacy_block_factor_is_identical_to_noise_correlation(self):
        rng = np.random.default_rng(4)
        corr = _noise_corr().astype(float) + rng.normal(0.0, 0.01, (15, 15))
        corr[7, 7] = 1.0
        nan_corr = corr.copy()
        nan_corr[0, 3] = np.nan
        for rho in (corr, nan_corr):
            finite = NoiseCorrelation(np.nan_to_num(rho, nan=0.0))
            for size in range(1, 9):
                self.assertEqual(block_correlation_factor(rho, size), max(finite.block_factor(size), 1.0))
        self.assertEqual(block_correlation_factor(np.full((3, 3), np.nan), 3), 1.0)

    def test_noise_corr_outer_ring_warning(self):
        ringed = self.root / "ringed.fits"
        corr = _noise_corr()
        corr[0, :] = corr[-1, :] = corr[:, 0] = corr[:, -1] = 0.01
        write_psfcommon_cube(ringed, dr1=True, noise_corr=corr)
        image_set, messages, _ = _recorded_load(ringed, galaxy_name="NGC9999", channels=[0])
        self.assertTrue(any("outermost lag 7" in message for message in messages), messages)
        header = next(iter(image_set.header["NGC9999"]["SPHEREx"].values()))
        self.assertAlmostEqual(header["NCORRF16"], block_correlation_factor(corr, 16))

    def test_native_dr1_style_cube_key_set_is_unchanged(self):
        native = self.root / "native.fits"
        write_psfcommon_cube(native, mode=None, psfmatch=False, dr1=True)
        image_set, messages, _ = _recorded_load(native, galaxy_name="NGC9999")
        self.assertFalse(any("PLQVER" in message or "PROJVER" in message for message in messages))
        cube = fits.getdata(native, "IMAGE_MJYPIX")
        errors = fits.getdata(native, "ERROR_MJYPIX")
        for band, product in image_set.product_metadata["NGC9999"]["SPHEREx"].items():
            np.testing.assert_array_equal(image_set.data["NGC9999"]["SPHEREx"][band], cube[product.plane])
            np.testing.assert_array_equal(image_set.error["NGC9999"]["SPHEREx"][band], errors[product.plane])
            header = image_set.header["NGC9999"]["SPHEREx"][band]
            self.assertFalse([key for key in header if key.startswith(("SPX", "NCORRF", "NCORRSC"))])
            self.assertEqual(set(product.provenance), NATIVE_PROVENANCE_KEYS)


class ProducerAnswerTests(unittest.TestCase):
    """0.17.0 items from the producer answers: ERRSCALE, negative holes, wing keys, SYSCORR."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.cube = self.root / "NGC9999-DR1-SPHEREx-MOSAIC-PSFCOMMON.fits"
        write_psfcommon_cube(self.cube, dr1=True)

    def tearDown(self):
        self.directory.cleanup()

    def _plane0(self, image_set):
        band = _band_for_plane(image_set, "NGC9999", 0)
        return (
            image_set.data["NGC9999"]["SPHEREx"][band],
            image_set.error["NGC9999"]["SPHEREx"][band],
            image_set.header["NGC9999"]["SPHEREx"][band],
            image_set.product_metadata["NGC9999"]["SPHEREx"][band].provenance,
        )

    def test_errscale_is_applied_by_default_and_can_be_disabled(self):
        _, error, header, provenance = self._plane0(_quiet_load(self.cube, channels=[0]))
        self.assertAlmostEqual(float(np.nanmax(error)), 0.13, places=6)
        self.assertIs(header["SPXERRSA"], True)
        self.assertAlmostEqual(header["SPXERRSV"], 1.3, places=6)
        self.assertEqual(header["SPXERRSS"], "ERRSCALE")
        self.assertTrue(provenance["errscale_applied"])
        _, error, header, provenance = self._plane0(
            _quiet_load(self.cube, channels=[0], apply_errscale=False)
        )
        self.assertAlmostEqual(float(np.nanmax(error)), 0.1, places=6)
        self.assertIs(header["SPXERRSA"], False)
        self.assertAlmostEqual(header["SPXERRSC"], 1.3, places=6)
        self.assertFalse(provenance["errscale_applied"])

    def test_errscale_fallbacks(self):
        self.assertEqual(resolve_error_scale({"errscale": 1.2, "errscale_ref": 1.1}, 1.15), (1.2, "ERRSCALE"))
        self.assertEqual(resolve_error_scale({"errscale": None, "errscale_ref": 1.1}, 1.15), (1.1, "ERRSCALE_REF"))
        self.assertEqual(resolve_error_scale({"errscale": np.nan}, 1.15), (1.15, "ERRSCMED"))
        self.assertEqual(resolve_error_scale({"errscale": 0.0}, None), (None, None))

        def no_errscale(hdul):
            hdul["PLANE_QUALITY"].data["ERRSCALE"][:] = np.nan
            hdul[0].header["ERRSCMED"] = 1.25
        _edit_cube(self.cube, no_errscale)
        _, error, header, _ = self._plane0(_quiet_load(self.cube, channels=[0]))
        self.assertAlmostEqual(float(np.nanmax(error)), 0.125, places=6)
        self.assertEqual(header["SPXERRSS"], "ERRSCMED")
        self.assertNotIn("SPXERRSC", header)

        _edit_cube(self.cube, lambda hdul: hdul[0].header.remove("ERRSCMED"))
        image_set, messages, _ = _recorded_load(self.cube, galaxy_name="NGC9999", channels=[0])
        _, error, header, _ = self._plane0(image_set)
        self.assertAlmostEqual(float(np.nanmax(error)), 0.1, places=6)
        self.assertIs(header["SPXERRSA"], False)
        self.assertTrue(any("no finite ERRSCALE" in message for message in messages), messages)

    def test_negative_hole_mask_rule(self):
        shape = (21, 21)
        plane = np.zeros(shape)
        error = np.ones(shape)
        valid = np.ones(shape, dtype=bool)
        plane[10, 10] = -50.0           # hole: below -10 sigma and 10 sigma below neighbours
        plane[3, 3] = -50.0             # also low in a neighbour plane: not a single-plane hole
        neighbour = np.zeros(shape)
        neighbour[3, 3] = -45.0
        plane[17, 17] = 50.0            # positive outliers are never masked
        mask, cores = negative_hole_mask(plane, neighbour, np.zeros(shape), error, valid)
        self.assertEqual(cores, 1)
        self.assertEqual(int(mask.sum()), 25)          # 3 dilations of one pixel (cross)
        self.assertTrue(mask[10, 13] and mask[10, 7] and not mask[10, 14] and not mask[12, 12])
        self.assertFalse(mask[3, 3] or mask[17, 17])
        # One neighbour at the cube ends; no finite neighbour -> not tested.
        _, cores = negative_hole_mask(plane, None, np.zeros(shape), error, valid)
        self.assertEqual(cores, 2)
        _, cores = negative_hole_mask(plane, None, np.full(shape, np.nan), error, valid)
        self.assertEqual(cores, 0)
        # The mask never extends onto invalid pixels.
        valid[10, 12] = False
        mask, _ = negative_hole_mask(plane, neighbour, np.zeros(shape), error, valid)
        self.assertFalse(mask[10, 12])

    def _with_hole(self, projver):
        def edit(hdul):
            hdul["IMAGE_MJYPIX"].data[0, 30, 30] = -5.0     # error 0.1: -50 sigma
            hdul[0].header["PROJVER"] = projver
        _edit_cube(self.cube, edit)

    def test_negative_holes_are_masked_below_projver_8(self):
        self._with_hole("7")
        data, error, header, provenance = self._plane0(_quiet_load(self.cube))
        self.assertTrue(np.isnan(data[30, 30]) and np.isnan(error[30, 30]) and np.isnan(data[30, 33]))
        self.assertTrue(np.isfinite(data[30, 34]))
        valid = SIZE * SIZE - 3
        self.assertEqual(header["SPXHOLEN"], 1)
        self.assertAlmostEqual(header["SPXHOLEF"], 25 / valid)
        self.assertEqual(provenance["negative_holes"], {"cores": 1, "fraction": 25 / valid})
        other = _quiet_load(self.cube)
        band1 = _band_for_plane(other, "NGC9999", 1)
        self.assertEqual(other.header["NGC9999"]["SPHEREx"][band1]["SPXHOLEN"], 0)
        off = _quiet_load(self.cube, mask_negative_holes=False)
        data, _, header, provenance = self._plane0(off)
        self.assertEqual(data[30, 30], np.float32(-5.0))
        self.assertNotIn("SPXHOLEN", header)
        self.assertIsNone(provenance["negative_holes"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            queried = ImageQuery.querySpherexCube(
                self.cube, galaxy_name="NGC9999", channels=[0], mask_negative_holes=False,
                apply_errscale=False,
            )
        band = next(iter(queried.data["NGC9999"]["SPHEREx"]))
        self.assertEqual(queried.data["NGC9999"]["SPHEREx"][band][30, 30], np.float32(-5.0))
        self.assertAlmostEqual(float(np.nanmax(queried.error["NGC9999"]["SPHEREx"][band])), 0.1, places=6)

    def test_projver_8_products_are_not_hole_masked(self):
        self._with_hole("8")
        data, _, header, provenance = self._plane0(_quiet_load(self.cube))
        self.assertEqual(data[30, 30], np.float32(-5.0))
        self.assertNotIn("SPXHOLEN", header)
        self.assertIsNone(provenance["negative_holes"])

    def test_wing_keys_are_recorded_not_applied(self):
        def edit(hdul):
            header = hdul[0].header
            header["WINGR"] = 12
            header["EXTBAPP"] = False
            for index in range(6):
                header[f"WINGF{index + 1}"] = WING_F[index]
                header[f"WINGE{index + 1}"] = WING_E[index]
                header[f"WINGX{index + 1}"] = WING_X[index]
        reference = self._plane0(_quiet_load(self.cube, channels=[0]))
        _edit_cube(self.cube, edit)
        data, error, header, provenance = self._plane0(_quiet_load(self.cube, channels=[0]))
        self.assertEqual(header["SPXWINGR"], 12)
        self.assertAlmostEqual(header["SPXWINGF"], 0.019)   # every synthetic plane is D1
        self.assertAlmostEqual(header["SPXWINGE"], 0.005)
        self.assertAlmostEqual(header["SPXWINGX"], 0.023)
        self.assertIs(header["SPXEXTBA"], False)
        self.assertEqual(provenance["wing"], {"radius_px": 12.0, "fraction": 0.019, "error": 0.005, "beyond": 0.023})
        self.assertFalse(provenance["extbias_applied"])
        np.testing.assert_array_equal(data, reference[0])
        np.testing.assert_array_equal(error, reference[1])
        # Missing keys: nothing recorded, EXTBAPP missing means "not applied".
        _, _, header, provenance = reference
        for key in ("SPXWINGR", "SPXWINGF", "SPXWINGE", "SPXWINGX"):
            self.assertNotIn(key, header)
        self.assertIs(header["SPXEXTBA"], False)

    def test_syscorr_grammar_and_diagonal_fallback(self):
        from Spec7DT.utils.file_generator import _spherex_fractions

        self.assertEqual(syscorr_problems(SYSCORR), [])
        self.assertEqual(syscorr_problems(None), [])
        self.assertEqual(
            syscorr_problems("PLANE:PLANE,CAL:GLOBAL,FOO:PLANE,bad"), ["CAL:GLOBAL", "FOO:PLANE", "bad"]
        )
        image_set = _quiet_load(self.cube, channels=[0])
        band = _band_for_plane(image_set, "NGC9999", 0)
        product = image_set.product_metadata["NGC9999"]["SPHEREx"][band]
        header = image_set.header["NGC9999"]["SPHEREx"][band]
        f_plane, f_group, _, source = _spherex_fractions(product, header)
        self.assertEqual(source, "SPHEREx:SYSCORR")
        self.assertAlmostEqual(np.hypot(f_plane, f_group), header["SPXSYS"], places=6)

        _edit_cube(
            self.cube,
            lambda hdul: hdul["PLANE_QUALITY"].header.set("SYSCORR", SYSCORR + ",CAL:GLOBAL"),
        )
        image_set, messages, _ = _recorded_load(self.cube, galaxy_name="NGC9999", channels=[0])
        self.assertTrue(any("CAL:GLOBAL" in message for message in messages), messages)
        product = image_set.product_metadata["NGC9999"]["SPHEREx"][band]
        header = image_set.header["NGC9999"]["SPHEREx"][band]
        self.assertEqual(product.provenance["sys_correlation_problems"], ["CAL:GLOBAL"])
        f_plane, f_group, _, source = _spherex_fractions(product, header)
        self.assertEqual(source, "SPHEREx:SYS_FRAC-diagonal")
        self.assertAlmostEqual(f_plane, header["SPXSYS"], places=6)
        self.assertEqual(f_group, 0.0)


class VersionTests(unittest.TestCase):
    def test_checkpoint_version_comes_from_the_package(self):
        setup_py = Path(__file__).resolve().parents[1] / "setup.py"
        if setup_py.exists():
            import re

            match = re.search(r"version\s*=\s*['\"]([^'\"]+)['\"]", setup_py.read_text())
            self.assertIsNotNone(match)
            self.assertEqual(Spec7DT.version, match.group(1))
        self.assertEqual(_package_version(), Spec7DT.version)


class PsfCommonProviderTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.cube = Path(self.directory.name) / "NGC9999-SPHEREx-MOSAIC-PSFCOMMON.fits"
        write_psfcommon_cube(self.cube)

    def tearDown(self):
        self.directory.cleanup()

    def _extract_all(self, image_set, config=None):
        config = config or SafePSFConfig()
        results = {}
        for band, image in image_set.data["NGC9999"]["SPHEREx"].items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results[band] = SafePointSpreadFunction.extract(
                    image,
                    image_set.header["NGC9999"]["SPHEREx"][band],
                    "NGC9999",
                    "SPHEREx",
                    band,
                    image_set,
                    safe_psf_config=config,
                )
        return results

    def test_t4_psf_resolves_through_psfcommon_provider(self):
        image_set = _quiet_load(self.cube)
        results = self._extract_all(image_set)
        models = SafePointSpreadFunction._model_tree(image_set)["NGC9999"]["SPHEREx"]
        for band, result in results.items():
            self.assertEqual(result.metadata["provider"], "spherex-psfcommon-gaussian")
            model = models[band]
            native = _resample_model(model, image_set.product_metadata["NGC9999"]["SPHEREx"][band].sampling)
            y, x = np.indices(native.shape)
            center = (native.shape[0] - 1) / 2.0
            moment = np.sqrt(np.sum(native * (x - center) ** 2) / np.sum(native))
            self.assertAlmostEqual(moment, np.hypot(SIGMA, np.sqrt(1 / 12)), delta=0.002)
            self.assertLess(model.quality["edge_mass"], SafePSFConfig().psf_edge_mass_tolerance)
            self.assertLessEqual(model.quality["spatial_l1_max"], 0.0105)

    def test_provenance_states_the_gaussian_core_scope(self):
        self.assertIn("Limitations", spherex_psfcommon.__doc__)
        dr1 = Path(self.directory.name) / "dr1.fits"
        write_psfcommon_cube(dr1, dr1=True)
        for path, stamp in ((self.cube, None), (dr1, "33x33@5x")):
            image_set = _quiet_load(path, channels=[0])
            self._extract_all(image_set)
            band = next(iter(image_set.data["NGC9999"]["SPHEREx"]))
            model = SafePointSpreadFunction._model_tree(image_set)["NGC9999"]["SPHEREx"][band]
            ensemble = SafePointSpreadFunction._ensemble_tree(image_set)["NGC9999"]["SPHEREx"][band]
            for provenance in (model.provenance, ensemble.provenance):
                self.assertEqual(provenance["psf_model_scope"], "gaussian-core")
                self.assertIs(provenance["wing_light_modeled"], False)
                self.assertEqual(provenance["validation_radius_pixel"], 5.0)  # 11x11 PSF_GRID tiles
                self.assertEqual(provenance["epsf_stamp"], stamp)

    def test_native_prf_is_recovered_from_oversampled_stamp(self):
        image_set = _quiet_load(self.cube, channels=[0])
        self._extract_all(image_set)
        band = next(iter(image_set.data["NGC9999"]["SPHEREx"]))
        model = SafePointSpreadFunction._model_tree(image_set)["NGC9999"]["SPHEREx"][band]
        native = _resample_model(model, image_set.product_metadata["NGC9999"]["SPHEREx"][band].sampling)
        np.testing.assert_allclose(native, spherex_prf(SIGMA, 1), atol=2e-6)

    def test_t5_homogenized_bands_get_delta_kernels(self):
        image_set = _quiet_load(self.cube)
        self._extract_all(image_set)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = SafePointSpreadFunction.prepare(image_set)
        self.assertEqual(summary.data["NGC9999"]["safety_sigma_arcsec"], 0.0)
        for result in SafePointSpreadFunction._match_tree(image_set)["NGC9999"]["SPHEREx"].values():
            kernel = np.asarray(result.kernel, dtype=float)
            delta = np.zeros_like(kernel)
            delta[kernel.shape[0] // 2, kernel.shape[1] // 2] = 1.0
            self.assertLess(float(np.sum(np.abs(kernel - delta))), 1e-6)

    def test_t5_narrower_synthetic_band_keeps_spherex_delta_when_sigma_is_zero(self):
        image_set = _quiet_load(self.cube, channels=[0, 1])
        reference = image_set.header["NGC9999"]["SPHEREx"][_band_for_plane(image_set, "NGC9999", 0)]
        header = reference.copy()
        for key in [key for key in header if key.startswith(("SPX", "NCORR"))]:
            del header[key]
        # A finer-pixel band (3 arcsec/pixel) whose 6 arcsec Gaussian is narrower
        # than the SPHEREx target PSF.
        header["CDELT1"] = -3.0 / 3600.0
        header["CDELT2"] = 3.0 / 3600.0
        header["SEEING"] = 6.0
        image_set.add_array(
            np.ones((SIZE, SIZE), dtype=np.float32),
            header,
            galaxy_name="NGC9999",
            observatory="TEST",
            band="g6",
            error=np.full((SIZE, SIZE), 0.1, dtype=np.float32),
            ensure_filter=False,
        )
        config = SafePSFConfig(max_kernel_size=31, max_target_trials=3, target_bisection_steps=0)
        self._extract_all(image_set, config)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            SafePointSpreadFunction.extract(
                image_set.data["NGC9999"]["TEST"]["g6"], header, "NGC9999", "TEST", "g6",
                image_set, safe_psf_config=config,
            )
            summary = SafePointSpreadFunction.prepare(image_set, safe_psf_config=config)
        self.assertIn("spherex-psfcommon", summary.data["NGC9999"]["base_source"])
        if summary.data["NGC9999"]["safety_sigma_arcsec"] == 0.0:
            for result in SafePointSpreadFunction._match_tree(image_set)["NGC9999"]["SPHEREx"].values():
                self.assertEqual(result.kernel.shape, (1, 1))

    def test_broaden_policy_widens_only_mismatch_planes(self):
        image_set = _quiet_load(self.cube, psf_mismatch_policy="broaden")
        self._extract_all(image_set)
        models = SafePointSpreadFunction._model_tree(image_set)["NGC9999"]["SPHEREx"]
        mismatch = models[_band_for_plane(image_set, "NGC9999", MISMATCH_PLANE)]
        normal = models[_band_for_plane(image_set, "NGC9999", 0)]
        self.assertAlmostEqual(mismatch.provenance["sigma_pixel"], broadened_sigma(SIGMA, 0.02), places=6)
        self.assertGreater(mismatch.provenance["sigma_pixel"], SIGMA)
        self.assertAlmostEqual(normal.provenance["sigma_pixel"], SIGMA, places=6)
        self.assertAlmostEqual(mismatch.r80_arcsec / normal.r80_arcsec, 1.02, delta=0.02)

    def test_provider_rejects_psf_grid_that_disagrees(self):
        image_set = _quiet_load(self.cube, channels=[0])
        band = next(iter(image_set.data["NGC9999"]["SPHEREx"]))
        product = image_set.product_metadata["NGC9999"]["SPHEREx"][band]
        with fits.open(self.cube, mode="update") as hdul:
            hdul["PSF_GRID"].data[0] = _psf_tiles(sigma=1.6)
        SpherexPSFCommonProvider._grid_cache.clear()
        SpherexPSFCommonProvider._resolved_cache.clear()
        provider = SpherexPSFCommonProvider(validator=_validate_psf)
        request = PSFRequest(product, "NGC9999", "SPHEREx", band, (SIZE, SIZE), image_set.header["NGC9999"]["SPHEREx"][band])
        from Spec7DT.psf.providers import ProviderRejected

        with self.assertRaisesRegex(ProviderRejected, "PSF_GRID"):
            provider.resolve(request, SafePSFConfig())

    def test_r7_and_t6_homogenized_cubes_are_never_synthesized(self):
        image_set = _quiet_load(self.cube)
        self.assertEqual(_group_products(image_set), {})
        self.assertFalse(spherex_mosaic_synthesis_required(image_set))
        synthesis = SpherexMosaicPSFSynthesisConfig(
            exposure_list=None,
            artifact_dir=Path(self.directory.name) / "generated",
        )
        network = AssertionError("network or synthesis must not be used")
        processes = {
            name: name in {"psf", "psfconv"}
            for name in (
                "background", "psf", "psfconv", "register", "trim", "unit",
                "dered", "mask", "skyinter", "bin", "cutout",
            )
        }
        with mock.patch.object(
            pipeline_module.Filters, "ensure_filters_for_image_set"
        ), mock.patch.object(
            pipeline_module.inputGenerator, "dataframe_generator", return_value=None
        ), mock.patch(
            "Spec7DT.handlers.spherex_mosaic_psf.build_spherex_mosaic_psf_manifest",
            side_effect=network,
        ), mock.patch(
            "Spec7DT.handlers.spherex_mosaic_psf._query_irsa_exposures", side_effect=network
        ), mock.patch(
            "Spec7DT.handlers.spherex_mosaic_psf._download_to_cache", side_effect=network
        ), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline_module.execute_pipeline(
                image_set,
                "goyangyi",
                processes=processes,
                psf_strategy="safe",
                safe_psf_config=SafePSFConfig(mosaic_synthesis=synthesis),
                output_config={"progress": False},
            )
        matches = SafePointSpreadFunction._match_tree(image_set)["NGC9999"]["SPHEREx"]
        self.assertEqual(len(matches), 4)
        self.assertTrue(all(result.kernel.shape == (1, 1) for result in matches.values()))
        for header in image_set.header["NGC9999"]["SPHEREx"].values():
            self.assertIn("NCORRF3", header)


class GenericChangeTests(unittest.TestCase):
    """O1, O2, O4 and the registration check."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.cube = Path(self.directory.name) / "NGC9999-SPHEREx-MOSAIC-PSFCOMMON.fits"
        write_psfcommon_cube(self.cube)
        self.image_set = _quiet_load(self.cube, channels=[1])
        self.band = next(iter(self.image_set.data["NGC9999"]["SPHEREx"]))

    def tearDown(self):
        self.directory.cleanup()

    def _band(self):
        return (
            self.image_set.data["NGC9999"]["SPHEREx"][self.band],
            self.image_set.error["NGC9999"]["SPHEREx"][self.band],
            self.image_set.header["NGC9999"]["SPHEREx"][self.band],
        )

    def test_o1_binned_error_includes_noise_correlation(self):
        # 0.17: the native-pixel NCORR cards are replaced by cards for the binned grid.
        data, error, header = self._band()
        error = np.full_like(error, 0.1)
        data = np.ones_like(data)
        rho = NoiseCorrelation.from_map(_noise_corr(), "test")
        Bin.do_binning(3, data, error, "NGC9999", "SPHEREx", self.band, self.image_set)
        binned = self.image_set.error["NGC9999"]["SPHEREx"][self.band]
        expected = np.sqrt(9 * 0.1 ** 2) * np.sqrt(header["NCORRF3"])
        np.testing.assert_allclose(binned, expected, rtol=1e-6)
        new_header = self.image_set.header["NGC9999"]["SPHEREx"][self.band]
        self.assertAlmostEqual(new_header["NCORRAP"], header["NCORRF3"])
        binned_rho = self.image_set.get_noise_correlation("NGC9999", "SPHEREx", self.band)
        np.testing.assert_allclose(binned_rho.rho, rho.bin(3).rho)
        self.assertAlmostEqual(new_header["NCORRF3"], max(rho.bin(3).block_factor(3), 1.0))
        self.assertAlmostEqual(new_header["NCORRTOT"], rho.bin(3).total())
        self.assertAlmostEqual(new_header["NCORRSC"], 3 * 6.15, places=6)

    def test_o1_stored_rho_ignores_stale_ncorrsc(self):
        data, error, header = self._band()
        header = header.copy()
        header["NCORRSC"] = 3.0
        self.image_set.update_header(header, "NGC9999", "SPHEREx", self.band)
        Bin.do_binning(3, np.ones_like(data), np.full_like(error, 0.1), "NGC9999", "SPHEREx",
                       self.band, self.image_set)
        factor = NoiseCorrelation.from_map(_noise_corr(), "test").block_factor(3)
        np.testing.assert_allclose(
            self.image_set.error["NGC9999"]["SPHEREx"][self.band], 0.3 * np.sqrt(factor), rtol=1e-6
        )

    def test_o1_scale_mismatch_leaves_error_and_warns(self):
        # Header-only fallback (no stored rho, e.g. a band read back from FITS).
        data, error, header = self._band()
        del self.image_set._noise_correlation["NGC9999"]["SPHEREx"][self.band]
        header = header.copy()
        header["NCORRSC"] = 3.0
        self.image_set.update_header(header, "NGC9999", "SPHEREx", self.band)
        error = np.full_like(error, 0.1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Bin.do_binning(3, np.ones_like(data), error, "NGC9999", "SPHEREx", self.band, self.image_set)
        np.testing.assert_allclose(self.image_set.error["NGC9999"]["SPHEREx"][self.band], 0.3, rtol=1e-6)
        self.assertTrue(any("correlated-noise correction skipped" in str(item.message) for item in caught))

    def test_o1_non_delta_safe_kernel_recomputes_noise_correlation(self):
        # 0.17: the NCORR cards are recomputed from the convolved rho (0.16 removed them)
        # and the propagated error is scaled by sqrt(vf0).
        from Spec7DT.reduction.PSF_safe import PSFMatchResult

        data, error, header = self._band()
        model = spherex_prf(SIGMA, 1)
        kernel = np.zeros((3, 3), dtype=np.float32)
        kernel[1, 1] = 0.6
        kernel[0, 1] = kernel[2, 1] = kernel[1, 0] = kernel[1, 2] = 0.1
        validated = _validate_psf(model, 6.15, "test")
        self.image_set._psf_match = {"NGC9999": {"SPHEREx": {self.band: PSFMatchResult(
            validated, validated, kernel, model, {"ee_max_error": 0.0, "l1_error": 0.0}
        )}}}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            SafePointSpreadFunction.convolution(
                np.nan_to_num(data), header, np.full_like(error, 0.1),
                "NGC9999", "SPHEREx", self.band, self.image_set,
            )
        expected, vf0 = NoiseCorrelation.from_map(_noise_corr(), "test").convolve(kernel)
        self.assertGreater(vf0, 1.0)
        stored = self.image_set.get_noise_correlation("NGC9999", "SPHEREx", self.band)
        np.testing.assert_allclose(stored.rho, expected.rho)
        new_header = self.image_set.header["NGC9999"]["SPHEREx"][self.band]
        self.assertNotEqual(new_header["NCORRF3"], header["NCORRF3"])
        for size in NOISE_CORRELATION_BLOCK_SIZES:
            self.assertAlmostEqual(new_header[f"NCORRF{size}"], max(expected.block_factor(size), 1.0))
        self.assertAlmostEqual(new_header["NCORRTOT"], expected.total())
        self.assertAlmostEqual(new_header["NCORRSC"], 6.15, places=6)
        interior = self.image_set.error["NGC9999"]["SPHEREx"][self.band][15:25, 15:25]
        np.testing.assert_allclose(
            interior, 0.1 * np.sqrt(np.sum(kernel.astype(float) ** 2) * vf0), rtol=1e-5
        )

    def test_o2_bins_touching_invalid_pixels_never_have_small_errors(self):
        data, error, header = self._band()
        interpolate_sky(data, "NGC9999", "SPHEREx", self.band, self.image_set)
        data, error, header = self._band()
        self.assertEqual(data[REJECTED], 0.0)
        self.assertTrue(np.isnan(error[REJECTED]))
        conversion().unitConvertor(data, header, error, "NGC9999", "SPHEREx", self.band, self.image_set)
        data, error, header = self._band()
        self.assertEqual(error[REJECTED], INVALID_ERROR_FILL)
        Bin.do_binning(3, data, error, "NGC9999", "SPHEREx", self.band, self.image_set)
        binned = self.image_set.error["NGC9999"]["SPHEREx"][self.band]
        for y, x in (LOW_COVERAGE, REJECTED):
            value = binned[y // 3, x // 3]
            self.assertFalse(np.isfinite(value) and value < INVALID_ERROR_FILL)

    def test_o4_background_mode_by_observatory(self):
        config = BackgroundConfig(mode_by_observatory={"SPHEREx": "constant"})
        self.assertEqual(config.mode_for("SPHEREx"), "constant")
        self.assertEqual(config.mode_for("spherex"), "constant")
        self.assertEqual(config.mode_for("SDSS"), "auto")
        self.assertEqual(config.for_observatory("SDSS").mode, "auto")
        self.assertEqual(BackgroundConfig.from_value({"mode_by_observatory": {"SPHEREx": "constant"}}), config)
        with self.assertRaises(ValueError):
            BackgroundConfig(mode_by_observatory={"SPHEREx": "plane"})
        self.assertTrue(BackgroundConfig(mode="legacy").legacy_only)
        self.assertFalse(
            BackgroundConfig(mode="legacy", mode_by_observatory={"SPHEREx": "constant"}).legacy_only
        )

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        y, x = np.mgrid[0:200, 0:200]
        gradient = (1.0 + 0.01 * x + 0.02 * y + np.random.default_rng(3).normal(0, 0.05, (200, 200))).astype(np.float32)
        header = fits.Header({"NAXIS": 2, "NAXIS1": 200, "NAXIS2": 200})
        for observatory in ("SPHEREx", "SDSS"):
            image_set.add_array(
                gradient.copy(), header.copy(), galaxy_name="NGC9999", observatory=observatory,
                band="r", error=np.full_like(gradient, 0.05), ensure_filter=False,
            )
        algorithms = {}
        for observatory in ("SPHEREx", "SDSS"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = backgroundSubtraction(
                    image_set, image_set.data["NGC9999"][observatory]["r"], "NGC9999",
                    observatory, "r", header=header.copy(), background_config=config,
                )
            algorithms[observatory] = result.data["algorithm"]
        self.assertEqual(algorithms["SPHEREx"], "constant")
        self.assertNotEqual(algorithms["SDSS"], "constant")

    def _registered(self, shift):
        data, error, header = self._band()
        registered_header = header.copy()
        registered_header["CRPIX1"] = header["CRPIX1"] - shift[0]
        registered_header["CRPIX2"] = header["CRPIX2"] - shift[1]
        ix, iy = int(np.floor(shift[0])), int(np.floor(shift[1]))
        registered_data = np.roll(np.roll(data, -iy, axis=0), -ix, axis=1)
        target = _ImageTarget("NGC9999", "SPHEREx", self.band, data, header, error, self.cube)
        return _RegisteredTarget(target, registered_data, registered_header, error)

    def test_registration_check_accepts_integer_offsets(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Register._audit_unresampled(self.image_set, self._registered((2.0, 1.0)))
        self.assertFalse(any("native grid" in str(item.message) for item in caught))

    def test_registration_check_warns_on_subpixel_shift(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Register._audit_unresampled(self.image_set, self._registered((0.5, 0.0)))
        messages = [str(item.message) for item in caught if "sub-pixel shift" in str(item.message)]
        self.assertTrue(messages)
        # 0.17.1: the alert no longer claims that the noise correlation is propagated.
        self.assertFalse(any("correlation is propagated" in message for message in messages))
        self.assertTrue(any("NOT included" in message for message in messages))


class _RealCubeMaskChecks:
    """test_t2 for one real cube; subclasses set ``CUBE`` and ``BAND_COUNT``."""

    CUBE = None
    BAND_COUNT = None

    @classmethod
    def setUpClass(cls):
        cls.image_set, cls.messages, _ = _recorded_load(cls.CUBE)
        cls.galaxy = next(iter(cls.image_set.data))

    def test_t2_bands_mask_and_headers(self):
        cube = self.CUBE
        bands = self.image_set.data[self.galaxy]["SPHEREx"]
        self.assertEqual(len(bands), self.BAND_COUNT)
        with fits.open(cube, memmap=True) as hdul:
            area = hdul["PIXEL_AREA"].data
            rejmask = np.uint64(hdul["FLAGS"].header["REJMASK"])
            threshold = hdul[0].header["PSFCOVTH"]
            flags = fits.getdata(cube, "FLAGS", memmap=False)
            for band, data in bands.items():
                plane = self.image_set.product_metadata[self.galaxy]["SPHEREx"][band].plane
                image = hdul["IMAGE"].data[plane]
                expected_invalid = (
                    ~np.isfinite(hdul["IMAGE_MJYPIX"].data[plane])
                    | ~(hdul["PSF_COVERAGE"].data[plane] >= threshold)
                    | ((flags[plane].astype(np.uint64) & rejmask) != 0)
                )
                header = self.image_set.header[self.galaxy]["SPHEREx"][band]
                science = hdul["IMAGE_MJYPIX"].data
                if int(hdul[0].header.get("PROJVER", 0)) < 8:
                    holes, cores = negative_hole_mask(
                        science[plane],
                        science[plane - 1] if plane > 0 else None,
                        science[plane + 1] if plane + 1 < science.shape[0] else None,
                        hdul["ERROR_MJYPIX"].data[plane],
                        ~expected_invalid,
                    )
                    self.assertEqual(header["SPXHOLEN"], cores)
                    expected_invalid = expected_invalid | holes
                else:
                    self.assertNotIn("SPXHOLEN", header)
                np.testing.assert_array_equal(np.isnan(data), expected_invalid)
                valid = ~expected_invalid
                np.testing.assert_allclose(data[valid], (image * area * 1e9)[valid], rtol=1e-5)
                self.assertIs(header["SPXERRSA"], True)
                np.testing.assert_allclose(
                    self.image_set.error[self.galaxy]["SPHEREx"][band][valid],
                    (hdul["ERROR_MJYPIX"].data[plane] * header["SPXERRSV"])[valid],
                    rtol=1e-5,
                )
                # PLQVER 4: 4.74-5.18; DR1 (OS-COVARIANCE): 4.92-5.33.
                self.assertTrue(4.6 <= header["NCORRF3"] <= 5.5, (band, header["NCORRF3"]))
                self.assertNotIn("PSFMATCH", header)
                self.assertNotIn("PSFMODE", header)


@unittest.skipUnless(REAL_NGC3627.is_file(), "real NGC 3627 PSFCOMMON cube is not available")
class RealNgc3627Tests(_RealCubeMaskChecks, unittest.TestCase):
    CUBE = REAL_NGC3627
    BAND_COUNT = 99

    def test_t2_he_wing_plane_is_kept(self):
        header17 = self.image_set.header[self.galaxy]["SPHEREx"][_band_for_plane(self.image_set, self.galaxy, 17)]
        self.assertEqual(header17["SPXPLQ"], "HE1083_WING")

    def test_old_cube_version_warnings_and_absent_component_keys(self):
        for text in ("PLQVER=4 < 6", "PROJVER=6 < 7", "NCORRMTH=missing"):
            self.assertTrue(any(text in message for message in self.messages), text)
        with fits.open(REAL_NGC3627) as hdul:
            columns = set(hdul["PLANE_QUALITY"].columns.names)
        for header in self.image_set.header[self.galaxy]["SPHEREx"].values():
            for component, key in SYS_COMPONENT_KEYS.items():
                self.assertEqual(key in header, f"SYS_{component}" in columns, key)
            self.assertNotIn("SPXSYSPL", header)
            self.assertNotIn("SPXSYSCA", header)
            for key in ("SPXSYSCR", "SPXEXTB", "SPXPRJF"):
                self.assertNotIn(key, header)
            self.assertEqual(header["SPXNCMTH"], "UNKNOWN")

    def test_t4_t5_provider_and_delta_kernels(self):
        image_set = SpherexMosaicImporter().load(REAL_NGC3627, channels=[0, 17, 50, 90])
        config = SafePSFConfig()
        for band, image in image_set.data[self.galaxy]["SPHEREx"].items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = SafePointSpreadFunction.extract(
                    image, image_set.header[self.galaxy]["SPHEREx"][band], self.galaxy,
                    "SPHEREx", band, image_set, safe_psf_config=config,
                )
            self.assertEqual(result.metadata["provider"], "spherex-psfcommon-gaussian")
            self.assertLessEqual(result.metadata["spatial_l1_max"], 0.0105)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = SafePointSpreadFunction.prepare(image_set, safe_psf_config=config)
        self.assertEqual(summary.data[self.galaxy]["safety_sigma_arcsec"], 0.0)
        for result in SafePointSpreadFunction._match_tree(image_set)[self.galaxy]["SPHEREx"].values():
            self.assertEqual(result.kernel.shape, (1, 1))

    def test_o1_real_band_bin(self):
        image_set = SpherexMosaicImporter().load(REAL_NGC3627, channels=[50])
        band = next(iter(image_set.data[self.galaxy]["SPHEREx"]))
        data = image_set.data[self.galaxy]["SPHEREx"][band]
        error = image_set.error[self.galaxy]["SPHEREx"][band]
        factor = image_set.header[self.galaxy]["SPHEREx"][band]["NCORRF3"]
        crop = (data.shape[0] // 3) * 3, (data.shape[1] // 3) * 3
        quadrature = np.sqrt(
            (error[:crop[0], :crop[1]] ** 2).reshape(crop[0] // 3, 3, crop[1] // 3, 3).sum(3).sum(1)
        )
        Bin.do_binning(3, data, error, self.galaxy, "SPHEREx", band, image_set)
        np.testing.assert_allclose(
            image_set.error[self.galaxy]["SPHEREx"][band], quadrature * np.sqrt(factor), rtol=1e-5
        )


@unittest.skipUnless(REAL_NGC3627_DR1.is_file(), "real NGC 3627 DR1 PSFCOMMON cube is not available")
class RealNgc3627Dr1Tests(_RealCubeMaskChecks, unittest.TestCase):
    CUBE = REAL_NGC3627_DR1
    BAND_COUNT = 98

    def test_dr1_metadata_matches_plane_quality(self):
        for text in ("PLQVER", "PROJVER", "NCORRMTH", "outermost lag"):
            self.assertFalse(any(text in message for message in self.messages), text)
        with fits.open(REAL_NGC3627_DR1) as hdul:
            table = hdul["PLANE_QUALITY"].data
            syscorr = hdul["PLANE_QUALITY"].header["SYSCORR"]
            extbias = parse_extbias(hdul[0].header["EXTBIAS"])
        for band, header in self.image_set.header[self.galaxy]["SPHEREx"].items():
            product = self.image_set.product_metadata[self.galaxy]["SPHEREx"][band]
            row = table[product.plane]
            components = []
            for component, key in SYS_COMPONENT_KEYS.items():
                self.assertEqual(header[key], float(row[f"SYS_{component}"]), key)
                components.append(header[key])
            self.assertAlmostEqual(float(np.hypot.reduce(components)), header["SPXSYS"], delta=1e-6)
            self.assertEqual(header["SPXSYSCR"], syscorr)
            self.assertEqual(header["SPXNCMTH"], "OS-COVARIANCE")
            self.assertAlmostEqual(header["SPXEXTB"], extbias[int(header["DETECTOR"]) - 1])
            self.assertTrue(0.0 < header["SPXPRJF"] < 1.0, header["SPXPRJF"])
            self.assertIn("NCORRF16", header)
            provenance = product.provenance
            # psf_v5: PLQVER 6.2, PROJVER 8, no NCORRVER (not a merged product).
            self.assertGreaterEqual(provenance["plane_quality_version"], (6, 2))
            self.assertGreaterEqual(provenance["projection_version"], 8)
            self.assertEqual(provenance["epsf_stamp"], "33x33@5x")
            detector = int(header["DETECTOR"])
            self.assertEqual(header["SPXWINGR"], 12)
            self.assertAlmostEqual(header["SPXWINGF"], WING_F[detector - 1] / 100.0)
            self.assertAlmostEqual(header["SPXWINGE"], WING_E[detector - 1] / 100.0)
            self.assertAlmostEqual(header["SPXWINGX"], WING_X[detector - 1] / 100.0)
            self.assertIs(header["SPXEXTBA"], False)
            self.assertAlmostEqual(header["SPXERRSV"], float(row["ERRSCALE"]), places=6)
            self.assertEqual(header["SPXERRSS"], "ERRSCALE")
            self.assertIsNone(provenance["negative_holes"])
            self.assertEqual(provenance["sys_correlation_problems"], [])

    def test_producer_reference_bins(self):
        """Producer Q22 psf_v5 numbers: 3x3 bins aligned at pixel 0, stat with ERRSCALE."""
        planes = sorted({plane for _, plane in PRODUCER_REFERENCE})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image_set = SpherexMosaicImporter().load(REAL_NGC3627_DR1, channels=planes)
        area = fits.getdata(REAL_NGC3627_DR1, "PIXEL_AREA")
        galaxy = next(iter(image_set.data))
        for band in list(image_set.data[galaxy]["SPHEREx"]):
            plane = image_set.product_metadata[galaxy]["SPHEREx"][band].plane
            header = image_set.header[galaxy]["SPHEREx"][band]
            Bin.do_binning(
                3, image_set.data[galaxy]["SPHEREx"][band], image_set.error[galaxy]["SPHEREx"][band],
                galaxy, "SPHEREx", band, image_set,
            )
            data = image_set.data[galaxy]["SPHEREx"][band]
            error = image_set.error[galaxy]["SPHEREx"][band]
            for (bx, by), ref_plane in PRODUCER_REFERENCE:
                if ref_plane != plane:
                    continue
                flux, stat, total, sky = PRODUCER_REFERENCE[((bx, by), ref_plane)]
                sky_mjy = sky * 1e9 * area[3 * by:3 * by + 3, 3 * bx:3 * bx + 3].sum()
                self.assertAlmostEqual(data[by, bx] - sky_mjy, flux, delta=max(1e-3, 2e-3 * flux))
                self.assertAlmostEqual(error[by, bx] / stat, 1.0, delta=1e-3)
                self.assertAlmostEqual(
                    np.hypot(error[by, bx], header["SPXSYS"] * abs(flux)) / total, 1.0, delta=1e-3
                )

    def test_stored_rho_matches_noise_corr_and_legacy_factors(self):
        with fits.open(REAL_NGC3627_DR1, memmap=True) as hdul:
            for band, header in self.image_set.header[self.galaxy]["SPHEREx"].items():
                plane = self.image_set.product_metadata[self.galaxy]["SPHEREx"][band].plane
                raw = np.array(hdul["NOISE_CORR"].section[plane], dtype=float)
                stored = self.image_set.get_noise_correlation(self.galaxy, "SPHEREx", band)
                np.testing.assert_array_equal(stored.rho, raw / raw[7, 7])
                for size in range(2, 9):
                    self.assertEqual(stored.block_factor(size), block_correlation_factor(raw, size))
                    self.assertEqual(header[f"NCORRF{size}"], block_correlation_factor(raw, size))
                self.assertEqual(header["NCORRTOT"], stored.total())

    def test_safe_matching_keeps_delta_kernels_rho_and_ncorr_cards(self):
        """End to end on a few real DR1 channels: extract, prepare, convolve, bin."""
        image_set = SpherexMosaicImporter().load(REAL_NGC3627_DR1, channels=[0, 50, 90])
        config = SafePSFConfig()
        before = {}
        for band, image in image_set.data[self.galaxy]["SPHEREx"].items():
            header = image_set.header[self.galaxy]["SPHEREx"][band]
            before[band] = (
                {key: header[key] for key in header if key.startswith("NCORR")},
                image_set.get_noise_correlation(self.galaxy, "SPHEREx", band),
                image.copy(),
                image_set.error[self.galaxy]["SPHEREx"][band].copy(),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                SafePointSpreadFunction.extract(
                    image, header, self.galaxy, "SPHEREx", band, image_set, safe_psf_config=config,
                )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            SafePointSpreadFunction.prepare(image_set, safe_psf_config=config)
        for band in before:
            self.assertEqual(
                SafePointSpreadFunction._match_tree(image_set)[self.galaxy]["SPHEREx"][band].kernel.shape,
                (1, 1),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                SafePointSpreadFunction.convolution(
                    image_set.data[self.galaxy]["SPHEREx"][band],
                    image_set.header[self.galaxy]["SPHEREx"][band],
                    image_set.error[self.galaxy]["SPHEREx"][band],
                    self.galaxy, "SPHEREx", band, image_set, safe_psf_config=config,
                )
            cards, rho, image, error = before[band]
            header = image_set.header[self.galaxy]["SPHEREx"][band]
            self.assertEqual({key: header[key] for key in header if key.startswith("NCORR")}, cards)
            self.assertIs(image_set.get_noise_correlation(self.galaxy, "SPHEREx", band), rho)
            np.testing.assert_array_equal(image_set.error[self.galaxy]["SPHEREx"][band], error)
            data = image_set.data[self.galaxy]["SPHEREx"][band]
            Bin.do_binning(3, data, image_set.error[self.galaxy]["SPHEREx"][band],
                           self.galaxy, "SPHEREx", band, image_set)
            self.assertEqual(image_set.header[self.galaxy]["SPHEREx"][band]["NCORRAP"], cards["NCORRF3"])


@unittest.skipUnless(REAL_NGC0628_QR3.is_file(), "real NGC 628 QR3 PSFCOMMON cube is not available")
class RealNgc0628Qr3Tests(unittest.TestCase):
    def test_t3_real_qr3_planes(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image_set = SpherexMosaicImporter().load(REAL_NGC0628_QR3)
        galaxy = next(iter(image_set.data))
        self.assertEqual(len(image_set.data[galaxy]["SPHEREx"]), 91)
        dropped = {item["plane"] for item in image_set._spherex_dropped_planes[galaxy]}
        self.assertEqual(dropped, {8, 9, 10, 11, 59, 60, 61, 62, 14, 15, 16})


@unittest.skipUnless(all(path.is_file() for path in REAL_NATIVE), "real native mosaics are not available")
class RealNativeRegressionTests(unittest.TestCase):
    def test_t1_native_cubes_import_planes_verbatim(self):
        for path in REAL_NATIVE:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_set = SpherexMosaicImporter().load(path)
            galaxy = next(iter(image_set.data))
            self.assertEqual(len(image_set.data[galaxy]["SPHEREx"]), 102)
            self.assertFalse(hasattr(image_set, "_spherex_dropped_planes"))
            with fits.open(path, memmap=True) as hdul:
                for band, data in list(image_set.data[galaxy]["SPHEREx"].items())[::17]:
                    plane = image_set.product_metadata[galaxy]["SPHEREx"][band].plane
                    np.testing.assert_array_equal(data, hdul["IMAGE_MJYPIX"].data[plane])
                    self.assertNotIn("SPXPSFH", image_set.header[galaxy]["SPHEREx"][band])
            # Native mosaics carry no pixel noise correlation (white).
            self.assertEqual(image_set._noise_correlation, {})


if __name__ == "__main__":
    unittest.main()
