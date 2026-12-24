# Changelog

All notable changes to Spec7DT are recorded here. Versions follow
[PEP 440](https://peps.python.org/pep-0440/). Checkpoints can be resumed only
with the exact Spec7DT version that wrote them.

## [0.17.0] — 2026-12-23

### Added
- Catalogue error model: `<band>_err` is the total error, the statistical
  error combined in quadrature with plane-independent (`f_p`) and
  group-common (`f_g`) fractional systematics. Each part is published
  separately, and total rows use the pixel noise correlation
  (`docs/error_model.md`).
- `Spec7DT.noise` package: noise correlation (`NoiseCorrelation`, sky
  measurement, empty-aperture check), the 7DT source Poisson term, and the
  calibration floor.
- The noise correlation is propagated through PSF convolution, registration,
  binning, checkpoints and totals. For 7DT bands without one, it is measured
  on the sky (`RHOSRC = 'SKY-L3'`).
- PHANGS-7DT products: the `NOISECOR` HDU of the flux file is read as the
  band's noise correlation.
- `unit_config` selects the 7DT zero-point keys. The default is
  `["ZP_TOT", "ZP_AUTO"]`; `ZP_TOT` lowers 7DT fluxes by 5–14 % compared with
  `ZP_AUTO`. `ZPKEY`, `ZPUSED`, `EZPKEY` and `EZPUSED` are recorded.
- SPHEREx PSFCOMMON cubes:
  - `PLANE_QUALITY` `ERRSCALE` is applied to the errors by default.
  - Negative holes are masked for `PROJVER < 8` products.
  - `mask_partial_rejection` option.
  - `EXTBIAS` and wing information are recorded only.

### Known issues (fixed in 0.17.1)
- Wheels and sdists since 0.13.0 ship no filter curves. Bands whose curve is
  neither cached nor available from SVO (every 7DT band) skip the
  Galactic-extinction correction with only a `UserWarning`.

## [0.16.0]

- SPHEREx DR1 support.

Earlier versions: see the git history.
