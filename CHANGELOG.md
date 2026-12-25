# Changelog

All notable changes to Spec7DT are recorded here. Versions follow
[PEP 440](https://peps.python.org/pep-0440/). Checkpoints can be resumed only
with the exact Spec7DT version that wrote them.

## [Unreleased] — 0.17.1

0.17.0 on PyPI is to be yanked: its wheel has no bundled filter curves.

### Fixed
- Filter curves are packaged again (`setup.py` `package_data`, `MANIFEST.in`).
- 7DT curves: 42 system-throughput curves (filter × optics × camera QE × sky,
  final_transmission set of 2026-12-24).
  - The 20 standard medium bands are replaced. Pivot shifts are −16.5…+4.6 Å
    and |ΔA/A| ≤ 0.25 %.
  - 22 bands are new: m386 … m661, m375w … m832w, and 7DT u, g, r, i, z.
  - The 7DT band names are known to the file-name parser.
- SVO lookup:
  - Uses `get_filter_list(facility[, instrument])`.
  - Missing facilities are cached.
  - One grouped alert replaces the per-band warnings.
- Loading:
  - A `NOISECOR` HDU is never taken as the image.
  - An `_err` file whose shape differs from the image, or that has no finite
    non-zero value (e.g. WISE w1/w2), is ignored with an alert and
    `ERRIGNOR`. The error is then re-estimated from the local sky RMS plus the
    source Poisson term, as for a missing `_err`.
  - `queryImages` and `queryAllImages` skip `_err`/`_flags` companions and
    3-D cubes; for cubes the alert points to `querySpherexCube`.
- A missing packaged PSF library gives an alert instead of
  `ModuleNotFoundError`.
- SWarp:
  - Staged input names are short.
  - Paths are made relative to the run directory when the longest would reach
    255 characters; a clear error is raised if they are still too long.
  - Failures quote the end of the SWarp log.
- The sub-pixel resample alert no longer claims that the correlation is
  propagated.
- Noise correlation:
  - A sky-measured rho with a non-finite sum or a sum ≤ 0.1 is rejected
    (alert; white noise; `RHOSRC = 'WHITE'`, `RHOWHY = 'rejected: …'`).
  - A bin block factor ≤ 0 is replaced by 1 (alert, `NCORRAP = 1`,
    `NCORRBAD`); 0.17.0 raised an error.
  - A non-positive correlated total variance falls back to the white sum
    (alert).
  - rho that is not positive definite is still accepted.
- The out-of-range dereddening alert names CCM89 (it said "CCM98").

### Changed (results)
- Galactic extinction:
  - E(B−V) is 0.86 × SFD (`EXTMAP = 'SFDx0.86'`).
  - A per-galaxy `ebv` in the galaxy metadata overrides it.
  - Planck is the fallback, with an alert.
  - 7DT bands are now dereddened.
  - A 7DT band without a curve uses CCM89 at its nominal wavelength
    (`EXTCORR = 'approx: …'`, with an alert).
  - Every band records `EXTCORR`, `EXTEBV`, `EXTMAP` and `EXTAMAG`. Skipped
    bands give an alert and `EXTCORR = 'none: <reason>'`.
- See also the `_err` handling under Fixed: all-zero error files are now
  re-estimated instead of carrying only the calibration floor.
- Header PSF FWHM: a `SEEING` card whose comment gives the unit as pixels
  (UKIRT: "Average FWHM (pixels)") is multiplied by the pixel scale. 0.17.0
  read it as arcsec; for NGC3627, UKIRT J 4.19 px was taken as 4.18″ instead
  of 0.84″.
  - UKIRT J and H now get empirical PSFs (0.90″ and 0.94″) instead of
    Gaussians of 4.18″ and 2.28″.
  - UKIRT K (1.8 px) is now below `SafePSFConfig.undersampled_fwhm_pixels`
    (2.0), so it uses the header Gaussian instead of the empirical PSF.

### Added
- Provenance of the noise correlation (`Spec7DT.noise.provenance`):
  - `RHOSRC` records the origin of each band's rho: `NOISECOR`, `SKY-L<n>`,
    `WHITE`, `SPHEREX-CUBE` or `USER` (`NOISECOR-ERR`, `ACF-FILE` and
    `NCORR-FIT` are reserved for 0.18).
  - `RHOPROV` holds the provider label, `RHOWHY` the reason for `WHITE`, and
    `RHOPROC` the operations applied (e.g. `conv,resample,bin3`).
  - The catalogue error model and the `<GAL>_ERRMODEL` table gain
    `rho_source` and `rho_reason`.
- Start-of-run check in `execute_pipeline`: bands that get no rho and will not
  be measured are marked `RHOSRC = 'WHITE'` (`no-source`). One alert per
  galaxy lists those of `ErrorModelConfig.measure_correlation` observatories
  (7DT by default); 0.17.0 left them white without a warning.
- Catalogue metadata: `df.attrs['spec7dt_extinction']`, which
  `concat_catalogs` merges.
- `SafePSFConfig.analytic_fallback` (`'alert'` default, `'error'`, `'allow'`).
  It controls what happens when a band falls back to the header Gaussian PSF.
- An alert at PSF extraction for a band with no PSF model (e.g. SDSS and
  2MASS without a FWHM card). It gives the reasons and says that PSF
  matching will stop with `PSFMatchError`; before, the error appeared only at
  the matching step.
- `PipelineOutputConfig.swarp_work_dir` and `register_image_set(work_dir=)`.
  The default location is unchanged.
- Effective gain can be overridden per band
  (`error_model_config={'effective_gain': {'7DT/m650': g}}`). The COMBINET
  warning shows this fix.
- An alert when 7DT `ZP_TOT` is missing and `ZP_AUTO` is used.
- `region_variance(..., clip=True)`.

### Known issues (planned for 0.18)
- PHANGS-7DT products: `EGAIN` is already the effective gain, but 0.17 scales
  it by the frame count. This makes bright-pixel Poisson errors 0.22–0.29× the
  product's. Workaround: give `EGAIN` per band as `effective_gain`.
- The sky rho measurer (max lag 3) underestimates large-aperture factors.
- Invalid SWarp pixels (NaN `_err`, non-zero flux) are not yet tracked.
- Trimming 7DT and SPHEREx to a common size needs an explicit `trim_size`.
- When a band fails PSF matching, every trial of the safety-sigma search
  solves all bands again. On NGC3627 (20 7DT bands and 98 SPHEREx planes), a
  band that never passes costs about 4.8 h before `PSFMatchError`. The real
  data pass at the first trial.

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
