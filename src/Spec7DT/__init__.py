# Defined before the subpackage imports so modules can read it while the
# package initialises (e.g. checkpoint manifests).
version = "0.19.2"
Version = version

from .utils import *
from .division import *
from .manipulation import *
from .reduction import *
from .plot import *
from .core import AnalysisProduct, CatalogFrame, FitResultSet
from .psf import ImageProductMetadata, PixelSampling, PSFEnsemble, PSFRequest, PSFSample
from .sed_drill import BandInfo, PixelSelection, PixelSpectrum, SedDrillSession
from .handlers.spherex_mosaic_psf import (
    SpherexMosaicPSFBuildError,
    SpherexMosaicPSFBuildResult,
    SpherexMosaicPSFSynthesisConfig,
    build_spherex_mosaic_psf_manifest,
)

# Exported on first use: importing the pipeline loads every processing module.
_LAZY_EXPORTS = {
    "ErrorModelConfig": ".noise.config",
    "PipelineOutputConfig": ".utils.pipeline",
    "execute_pipeline": ".utils.pipeline",
}


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        from importlib import import_module

        return getattr(import_module(_LAZY_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY_EXPORTS})
