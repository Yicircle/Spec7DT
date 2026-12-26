"""Spec7DT 0.18.2: a relative SWarp work folder."""

import os
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from Spec7DT.reduction.registration import Register
from test_v018 import _grid_header


class _InDirectory:
    """Run a block with the given current directory."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.previous = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *exc):
        os.chdir(self.previous)


class RelativeWorkDirTests(unittest.TestCase):
    """SWarp runs inside the run folder, so every path it gets must be absolute."""

    def test_run_directory_is_absolute(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with _InDirectory(tmpdir):
                run_dir = Register._create_run_directory(Path("x.fits"), "run1", "NGC1", work_dir="work")
            self.assertTrue(run_dir.is_absolute())
            self.assertEqual(run_dir, Path(tmpdir).resolve() / "work" / "SWarp" / "runs" / "run1" / "NGC1")
            self.assertTrue(run_dir.is_dir())

    @unittest.skipUnless(shutil.which("swarp"), "SWarp is not installed")
    def test_registration_with_relative_work_dir(self):
        from Spec7DT.utils.file_handler import GalaxyImageSet

        image_set = GalaxyImageSet(auto_ensure_filters=False)
        rng = np.random.default_rng(3)
        for band, crval in (("m600", (170.06, 12.99)), ("m650", (170.0601, 12.9901))):
            data = rng.normal(1.0, 0.05, (60, 64)).astype(np.float32)
            image_set.add_array(data, _grid_header((60, 64), 0.505, crval=crval), galaxy_name="NGC1",
                                observatory="7DT", band=band, error=np.full_like(data, 0.05),
                                ensure_filter=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            with _InDirectory(tmpdir), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_dirs = Register.register_image_set(image_set, work_dir="work")
            run_dir = run_dirs["NGC1"]
            self.assertTrue(run_dir.is_absolute())
            self.assertEqual(run_dir.parents[3], Path(tmpdir).resolve() / "work")
            self.assertTrue((run_dir / "swarp.log").exists())
        # Without a cube there is no fixed output grid: SWarp gives each image its own
        # extent on one common projection.
        headers = [image_set.header["NGC1"]["7DT"][band] for band in ("m600", "m650")]
        for key in ("CRVAL1", "CRVAL2"):
            self.assertAlmostEqual(headers[0][key], headers[1][key], places=9)
        for band in ("m600", "m650"):
            self.assertTrue(np.isfinite(image_set.data["NGC1"]["7DT"][band]).any())


if __name__ == "__main__":
    unittest.main()
