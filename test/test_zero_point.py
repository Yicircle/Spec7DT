"""7DT zero-point key selection (ZP_TOT before ZP_AUTO) for ADU -> mJy."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from Spec7DT.noise.calibration import calibration_floor
from Spec7DT.utils.file_generator import (
    _error_model_hdus,
    band_error_model,
    read_catalog_error_model,
)
from Spec7DT.utils.unit import (
    DEFAULT_7DT_ZP_KEYS,
    conversion,
    normalize_unit_config,
    select_zero_point,
)

TEST_DIR = Path(os.environ.get("SPEC7DT_TEST_DATA", Path(__file__).resolve().parent))
REAL_M650 = TEST_DIR / "NGC3627" / "NGC3627-7DT-m650.fits"


def _legacy_sdt(image_data, header):
    """Spec7DT 0.16 ``conversion.SDT`` verbatim."""
    ZP = header['ZP_AUTO']
    return image_data * 10 ** (-0.4 * (ZP - 8.90)) * 1e3


def _header(**cards):
    header = fits.Header()
    for key, value in cards.items():
        header[key] = value
    return header


class _ImageSet:
    def __init__(self, image, error, header):
        self.data = {"G": {"7DT": {"m650": image}}}
        self.error = {"G": {"7DT": {"m650": error}}}
        self.header = {"G": {"7DT": {"m650": header}}}

    def update_data(self, value, galaxy, observatory, band):
        self.data[galaxy][observatory][band] = value

    def update_error(self, value, galaxy, observatory, band):
        self.error[galaxy][observatory][band] = value

    def update_header(self, value, galaxy, observatory, band):
        self.header[galaxy][observatory][band] = value


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.conv = conversion()
        self.image = np.array([[1.0, 2.5], [100.0, -3.0]], dtype=np.float32)

    def test_default_order(self):
        self.assertEqual(DEFAULT_7DT_ZP_KEYS, ("ZP_TOT", "ZP_AUTO"))

    def test_zp_tot_wins_when_both_present(self):
        header = _header(ZP_AUTO=24.344, ZP_TOT=24.4521)
        self.assertEqual(select_zero_point(header), ("ZP_TOT", 24.4521))
        expected = self.image * 10 ** (-0.4 * (24.4521 - 8.90)) * 1e3
        np.testing.assert_array_equal(self.conv.SDT(self.image, header), expected)

    def test_falls_back_to_zp_auto(self):
        header = _header(ZP_AUTO=24.344)
        self.assertEqual(select_zero_point(header), ("ZP_AUTO", 24.344))
        np.testing.assert_array_equal(self.conv.SDT(self.image, header),
                                      _legacy_sdt(self.image, header))

    def test_neither_key_raises_with_searched_keys(self):
        with self.assertRaises(KeyError) as ctx:
            self.conv.SDT(self.image, _header(EXPTIME=60.0))
        self.assertIn("ZP_TOT", str(ctx.exception))
        self.assertIn("ZP_AUTO", str(ctx.exception))

    def test_zp_auto_only_priority_is_bit_identical_to_legacy(self):
        header = _header(ZP_AUTO=24.344, ZP_TOT=24.4521)
        image = np.random.default_rng(1).normal(50, 30, (64, 64)).astype(np.float32)
        image[3, 4] = np.nan
        new = self.conv.SDT(image, header, zp_keys=("ZP_AUTO",))
        old = _legacy_sdt(image, header)
        self.assertEqual(new.dtype, old.dtype)
        self.assertEqual(new.tobytes(), old.tobytes())

    def test_one_adu_at_zp_23_9_is_one_microjansky(self):
        flux = self.conv.SDT(np.array([1.0]), _header(ZP_TOT=23.9))
        self.assertAlmostEqual(flux[0], 1.0e-3, places=15)

    def test_non_finite_value_is_skipped(self):
        header = {"ZP_TOT": float("nan"), "ZP_AUTO": 24.0}
        self.assertEqual(select_zero_point(header), ("ZP_AUTO", 24.0))

    def test_normalize_unit_config(self):
        self.assertEqual(normalize_unit_config(None), {"7DT": {"zp_keys": ["ZP_TOT", "ZP_AUTO"]}})
        self.assertEqual(normalize_unit_config({"7dt": {"zp_keys": "zp_auto"}}),
                         {"7DT": {"zp_keys": ["ZP_AUTO"]}})
        with self.assertRaises(ValueError):
            normalize_unit_config({"7DT": {"zp_keys": []}})
        with self.assertRaises(ValueError):
            normalize_unit_config({"7DT": {"zp_key": ["ZP_TOT"]}})
        with self.assertRaises(ValueError):
            normalize_unit_config({"SDSS": {}})


class ConvertorTests(unittest.TestCase):
    def _run(self, header, unit_config=None):
        image = np.full((3, 3), 10.0, dtype=np.float32)
        error = np.full((3, 3), 1.0, dtype=np.float32)
        image_set = _ImageSet(image, error, header)
        conversion().unitConvertor(image, header, error, "G", "7DT", "m650", image_set,
                                   unit_config=unit_config)
        return image_set

    def test_records_key_and_value_and_uses_same_key_for_error(self):
        header = _header(ZP_AUTO=24.344, EZP_AUTO=0.015, ZP_TOT=24.4521, EZP_TOT=0.0141)
        image_set = self._run(header)
        out = image_set.header["G"]["7DT"]["m650"]
        self.assertEqual(out["ZPKEY"], "ZP_TOT")
        self.assertEqual(out["ZPUSED"], 24.4521)
        self.assertEqual(out["EZPKEY"], "EZP_TOT")
        self.assertEqual(out["EZPUSED"], 0.0141)
        self.assertEqual(out["BUNIT"], "mJy")
        factor = np.float32(10 ** (-0.4 * (24.4521 - 8.90)) * 1e3)
        np.testing.assert_allclose(image_set.data["G"]["7DT"]["m650"], 10 * factor, rtol=1e-6)
        np.testing.assert_allclose(image_set.error["G"]["7DT"]["m650"], factor, rtol=1e-6)
        self.assertNotIn("ZPKEY", header)  # input header untouched

    def test_unit_config_zp_auto_only(self):
        header = _header(ZP_AUTO=24.344, EZP_AUTO=0.015, ZP_TOT=24.4521, EZP_TOT=0.0141)
        out = self._run(header, {"7DT": {"zp_keys": ["ZP_AUTO"]}}).header["G"]["7DT"]["m650"]
        self.assertEqual((out["ZPKEY"], out["ZPUSED"], out["EZPKEY"]), ("ZP_AUTO", 24.344, "EZP_AUTO"))

    def test_missing_error_card_keeps_ezpkey_without_value(self):
        out = self._run(_header(ZP_TOT=24.0)).header["G"]["7DT"]["m650"]
        self.assertEqual(out["EZPKEY"], "EZP_TOT")
        self.assertNotIn("EZPUSED", out)

    def test_calibration_floor_follows_ezpkey(self):
        header = _header(ZP_AUTO=24.344, EZP_AUTO=0.015, ZP_TOT=24.4521, EZP_TOT=0.05)
        out = self._run(header).header["G"]["7DT"]["m650"]
        fraction, source = calibration_floor("7DT", "m650", out)
        self.assertEqual(source, "7DT:EZP_TOT")
        self.assertAlmostEqual(fraction, 1 - 10 ** (-0.4 * 0.05))
        # EZPKEY present but its card missing: minimum floor, no fallback to EZP_AUTO.
        out = self._run(_header(ZP_TOT=24.0, EZP_AUTO=0.2)).header["G"]["7DT"]["m650"]
        self.assertEqual(calibration_floor("7DT", "m650", out), (0.01, "7DT:minimum"))

    def test_errmodel_hdu_carries_zero_point(self):
        header = _header(ZP_AUTO=24.344, EZP_AUTO=0.015, ZP_TOT=24.4521, EZP_TOT=0.0141)
        image_set = self._run(header)
        model = band_error_model(image_set, "G", "7DT", "m650")
        self.assertEqual((model["zp_key"], model["zp_used"], model["ezp_key"], model["ezp_used"]),
                         ("ZP_TOT", 24.4521, "EZP_TOT", 0.0141))
        error_model = {"version": 1, "systematic_errors": True, "correlated_totals": True,
                       "galaxies": {"G": {"shape": [3, 3], "bands": {"7DT.m650": model}}}}
        hdus = _error_model_hdus(error_model, ["G"], {"G": [("7DT", "m650", "7DT.m650", "7DT.m650_err")]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cat.fits"
            fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path)
            restored = read_catalog_error_model(path)["galaxies"]["G"]["bands"]["7DT.m650"]
        self.assertEqual(restored["zp_key"], "ZP_TOT")
        self.assertAlmostEqual(restored["zp_used"], 24.4521)
        self.assertEqual(restored["ezp_key"], "EZP_TOT")
        self.assertAlmostEqual(restored["ezp_used"], 0.0141)


@unittest.skipUnless(REAL_M650.is_file(), "NGC3627 7DT m650 not available")
class RealDataTests(unittest.TestCase):
    def test_ngc3627_m650_ratio(self):
        with fits.open(REAL_M650, memmap=True) as hdul:
            header = hdul[0].header
            if "ZP_TOT" not in header:
                self.skipTest("stage-0 ZP_TOT card not present")
            image = np.array(hdul[0].data[3000:3100, 5000:5100], dtype=np.float32)
        self.assertEqual(header["ZP_AUTO"], 24.344)
        self.assertAlmostEqual(header["ZP_TOT"], 24.4521)
        conv = conversion()
        tot = conv.SDT(image, header, zp_keys=("ZP_TOT", "ZP_AUTO"))
        auto = conv.SDT(image, header, zp_keys=("ZP_AUTO",))
        good = np.isfinite(tot) & (auto != 0)
        ratio = tot[good] / auto[good]
        # flux ∝ 10**(-0.4 ZP): the larger ZP_TOT (+0.1081 mag) gives *lower* fluxes,
        # F_TOT / F_AUTO = 10**(-0.4*0.1081) = 0.9052 (1.1047 is F_AUTO / F_TOT).
        np.testing.assert_allclose(ratio, 10 ** (-0.4 * 0.1081), rtol=1e-5)
        self.assertAlmostEqual(float(np.median(ratio)), 0.9052, places=4)
        self.assertAlmostEqual(float(np.median(1 / ratio)), 1.1047, places=4)


if __name__ == "__main__":
    unittest.main()
