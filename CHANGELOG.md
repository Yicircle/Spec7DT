# Changelog

All notable changes to Spec7DT are recorded here. Versions follow
[PEP 440](https://peps.python.org/pep-0440/). Checkpoints can be resumed only
with the exact Spec7DT version that wrote them.

## [0.19.2] — 2027-01-02

### Fixed
- **Foreground-star contamination masking on extended galaxies (`StarMaskConfig`)**:
  - Close Gaia visual binaries and crowded pairs (`separation < 1.2 * PSF_FWHM`)
    no longer punch out the target star's own core from the fit window,
    preventing ill-conditioned wing-only polynomial fits from blowing up to
    `max_radius_arcsec` (`120"`) across galaxy disks, and clamping local
    background plane terms outside `fit_radius`.
  - Representative single-band and multi-band coadd noise maps (`_band_record`,
    `_representative_band`) are now calibrated against a gradient-immune
    second-difference sky noise floor outside the galaxy, preventing correlated
    resampling / inter-channel sky residuals from underestimating `sigma` by
    `2–6x` and over-masking faint stars or border ripples.
  - Off-image / coreless Gaia candidates (`innermost > core_radius`) now require
    a statistically significant radially decaying wing fit before masking, and
    bright-star empirical halo profiles beyond `1.5 * PSF_FWHM` use an
    azimuthally symmetric quadrant estimator so adjacent one-sided galaxy spiral
    arms or disks are not mistaken for symmetric stellar wings.
  - On flux-calibrated images (`7DT`, `GALEX`, `SPHEREx`, `mJy`, etc.),
    unsaturated faint stars (`G > no_astrometry_gmag_max`) apply a conservative
    `Gmag` / `BP-RP` stellar flux upper bound so compact galaxy HII knots,
    bar ends, and spiral-arm ridges projected behind faint Milky Way M-dwarfs
    are not masked as bright stars.
  - Unified segmentation masking (`build_galaxy_unified_mask`,
    `_stack_segmentation_mask`) now runs on the star-masked S/N stack and
    protects outer spiral arms connected to the galaxy down to `2 sigma`,
    preventing confirmed Gaia stars from being inflated to segmentation circles
    and protecting extended outer HII complexes when `r25_arcsec` is not given.

## [0.19.1] — 2027-01-02

### Fixed
- **Safe PSF matching with heterogeneous wing scope (`SafePSFConfig.wing_scope_policy`)**:
  - Core-only targets (`wing_light_modeled=False`, including default
    PSF-homogenized `SPHEREx` cubes without `psf_wing_model=True` and
    `header-gaussian` fallbacks) previously rejected or stalled on input PSFs
    that carry extended outer wings (for example Aniano et al. 2011 `GALEX`
    `r <= 128"` PSFs with `5–10%` wing flux outside the core), because no
    non-negative kernel can remove outer source wings to match a wingless
    Gaussian target within `encircled_energy_tolerance=0.01`.
  - With `wing_scope_policy="match_target"` (the default), extended-wing source
    PSFs are smoothly cosine-tapered to the modeled core scope before solving
    core-to-core under the full strict QC tolerances (`EE < 1%`, `L1 < 2%`),
    preserving `sum(kernel) == 1` while recording `PSFWINGF` /
    `unmodeled_wing_fraction` and emitting an explicit info alert. Targets that
    model wings (`psf_wing_model=True` or empirical/manifest full-wing targets)
    and `wing_scope_policy="strict"` perform full-wing matching unchanged.
  - `_required_kernel_size` now falls back to the core-FWHM width difference
    whenever outer source wings inflate the source second moment above the
    target (`variance_source >= variance_target`), preventing the solver from
    starting at `3–5 px` kernels while keeping pure-Gaussian behavior unchanged.
  - Native-grid `_match_one` and `_match_ensemble` now skip weaker
    regularizations on edge-mass-only failures (`_fails_only_on_edge_mass`,
    matching `0.18.3` binned solves) and reject mathematically impossible
    encircled-energy trials in `< 1 ms` via an exact finite-stamp non-negative
    convolution tail bound (`_exceeds_nonnegative_ee_bound`).

## [0.19.0] — 2027-01-01

### Added
- **Optimal band-consistent foreground-star masking (`StarMaskConfig`)**:
  - `gaia_mask=StarMaskConfig(...)` (or `gaia_mask="contamination"` / `"auto"`)
    determines whether each Gaia DR3 foreground star needs masking and its
    optimal mask radius from the relative contamination threshold
    `I_*(r) > sqrt((stat_sigma * sigma_stat)^2 + (contamination_tolerance * I_gal(r))^2)`
    (default `contamination_tolerance=0.03`, `stat_sigma=2.0`), using the
    actual statistical error map and a local curvature-aware galaxy background
    fit with two-pass outer-annulus refinement for bright stars and wing
    fitting for off-image or saturated/pre-masked cores.
  - Confirmed foreground selection across all Gaia paths (`is_gaia_foreground_candidate`,
    `match_reference_sources`, `build_gaia_reference`, `unmatched_gaia_records`,
    `gaia_source_mask`): signed positive parallax (`Plx / e_Plx >= parallax_sigma`),
    proper-motion significance (`PM / e_PM >= pm_sigma`), bright 2-parameter
    fallback (`no_astrometry_gmag_max=13.5`), optional `gmag_max` and
    `ruwe_max`, and galaxy-nucleus protection (`nucleus_protection_fwhm=1.0`).
  - One unified 2-D mask per galaxy (`band_consistent=True`) is applied across
    every band (`GALEX`, `7DT`, `SPHEREx`, etc.), preventing per-band partial
    masking from distorting bin SEDs.
  - PSF-scaled segmentation masking (`segmentation_npixels="auto"` and
    `segmentation_psf_margin_fwhm=0.75`) in `py2dmask`.
- **Configurable S/N cut (`ErrorModelConfig.min_snr`)**:
  - `ErrorModelConfig(min_snr=...)` replaces the hardcoded `2.0` (`s > 0.5 F`)
    catalogue S/N mask with a configurable scalar, `None`/`False` (no cut), or
    per-observatory / per-band mapping (for example
    `min_snr={"default": 2.0, "GALEX": None}` or `{"GALEX/FUV": None}`).
  - Truly invalid pixels (`NaN`, `s <= 0`, `s >= 999`) are still set to `NaN`
    before the cut; setting `min_snr=None` preserves low-S/N positive and
    noise-fluctuated negative linear fluxes for unbiased linear-flux SED
    fitting and `<GAL>_Total` sums.
  - Recorded per band in `band_error_model` and the `<GAL>_ERRMODEL` FITS HDU
    (`min_snr` column), and alerted when explicit mapping keys match no band.
- **Correlated-noise adaptive 2-D Voronoi binning (`VoronoiBinConfig`)**:
  - `execute_pipeline(..., bin=VoronoiBinConfig(target_snr=..., ...))` (or
    `voronoi_config=...`) performs adaptive 2-D Voronoi tessellation with exact
    `O(1)` incremental correlated-noise variance (`NoiseCorrelation`),
    single-band, multi-band minimum (`combine="min"`), or inverse-variance
    `"white"` (`combine="ivar"`) reference S/N, locked high-S/N 1-pixel bins,
    S/N-guarded CVT/WVT relaxation, and strict single-component topological
    contiguity around star-mask holes.
  - Pipeline order automatically places `cutout_measure -> residual_background -> cutout_apply`
    on the unbinned registered 2-D grid before `voronoi_bin`.
  - Multi-scale sky-block (`1, 2, 4, 8 px`) variance decomposition
    (`c1 * N_k + c2 * N_k^2`, cards `SIGBUC`, `SIGBCOH`, `SIGBCSRC`, `DELTA0C`)
    prevents 1-pixel variance scatter or slightly underestimated error maps
    from inflating multi-pixel Voronoi bin and `<GAL>_Total` background errors.
  - FITS catalogues keep `<GAL>` (`id = <GAL>_0 .. <GAL>_{N_bins-1}`) unchanged
    for downstream fitters (`GIGALE` / `pcigale`) while adding `<GAL>_VORBIN`
    (`bin_id, x_cen, y_cen, ra, dec, n_pixels, area_arcsec2, ref_snr`) and
    `<GAL>_BINMAP` (2-D `int32` WCS image), with full support across
    `<GAL>_LAMEFF`, `<GAL>_Total`, `write_white_image`, `DrawGalaxy`,
    `SedDrillSession`, and `CheckpointManager`.
- Top-level lazy exports on `Spec7DT` for `ErrorModelConfig`,
  `PipelineOutputConfig`, and `execute_pipeline`, alongside `StarMaskConfig`,
  `VoronoiBinConfig`, `VoronoiBinResult`, `VoronoiBinning`, and
  `read_catalog_voronoi`.

### Fixed
- `CutRegion.get_cutout_image`: boundary fractional-aperture weighting no longer
  attenuates `INVALID_ERROR_FILL` (`999.0`) below the invalid-error threshold.

## [0.18.3] — 2026-12-28

### Changed (results)
- Galactic extinction: whether a band lies inside the CCM89 range is now
  decided by the wavelengths where its response is at least 1 % of the peak.
  Before, the whole tabulated curve had to lie inside. SPHEREx detector-4
  curves are tabulated to 4.3 µm, so all 51 channels from m2445 on were
  skipped.
  - The 11 channels m2445–m3204 are now corrected (1.7–1.1 % brighter for
    E(B−V) = 0.06). The 40 channels from m3293 on reach beyond 3.3 µm, where
    CCM89 is not defined, and stay uncorrected, with the same alert.
  - The response beyond the range (< 1 % of the integral) is left out of the
    mean extinction. Bands that were corrected before are unchanged.
- Aperture (`cutout`): each band's ellipse is now measured on the source at the
  galaxy's position (the segment that covers its coordinate, or the nearest
  within 3 pixels). Before, it was the largest source in the trimmed image,
  without a check or an alert. With a 20.7′ trim that was a bright star 11′
  from NGC4254, and the whole catalogue described the star.
  - With no source at that position, or no known position, the largest source is
    still used, now with an alert.
- `empirical_method='stack'` (opt-in): only point sources are stacked. Up to 200
  candidates are measured, those whose half-light radius is on the stellar locus
  are kept, and the 100 brightest of them are used. Galaxies and stars with a
  saturated, flattened core spoiled the stack before.
  - On the 366 7DT bands of 17 galaxies, 13 fail the growth-curve check instead
    of 103. The default (`'mixture'`) is unchanged.
  - The PSF provenance gains `stack_extended` and `stack_r50_arcsec`.

### Added
- Galactic extinction in the catalogue's ERRMODEL table: `ext_status`
  (EXTCORR), `ext_ebv`, `ext_map` and `ext_amag` per band. They are also in the
  error-model metadata and are read back by `read_catalog_error_model`.

### Fixed
- Sky background term with fewer than 16 sky bins beyond r0 R25: the band was
  skipped, so it got neither the header sigma_b nor `max(ERR_CHI, 1)`. Both now
  apply (`SIGBSRC = 'header'`, `SKYNBIN` < 16, no `SKYCONST`), as documented.
  The alert now suggests a larger `trim_size`.
- The 1.5 % calibration floor for 7DT bands at 400 nm and bluer now also covers
  m375w; the wide-band suffix was not recognised. The other wide bands keep
  1 %. No PHANGS-7DT band changes.

### Changed
- Binned PSF-kernel solves go to the next kernel size when a solve fails only
  on the edge mass, instead of trying the weaker regularizations first. On the
  366 7DT bands of 17 galaxies (Gaussian PSFs from the header FWHM) the kernels
  are identical and the solves take 21 s instead of 1491 s of CPU time. For a
  source with wings (`empirical_method='stack'` or a supplied PSF) the kernel can
  be one size larger than before; it passes the same QC.
- The missing optional PSF library (`Spec7DT/reference/psfs`, not in the wheel)
  is reported as information, not as a warning.
- Docs: how large `trim_size` must be for `residual_region='r25'`.

## [0.18.2] — 2026-12-26

### Fixed
- A relative `swarp_work_dir` (`PipelineOutputConfig`, or `work_dir` of
  `Register.register_image_set`) made SWarp fail with "File not found:
  …/<galaxy>.list". SWarp runs with the run folder as its working directory,
  and the paths handed to it were relative to the Python working directory.
  The work folder is now made absolute (from the current directory) before
  use. SWarp itself is unchanged.

## [0.18.1] — 2026-12-26

### Changed (results)
- Total rows of bands with their own invalid bins (cube holes) are set
  invalid (−99) when the light missing from them exceeds 1 Total error
  (`incomplete_total_sigma`, default 1.0; `None` keeps every Total).
  - Own invalid rows are those of the band, minus rows invalid in ≥ 90 % of
    the bands (survey edges).
  - The missing fraction is taken from up to 2 neighbouring bands in log λ
    that are valid on ≥ 98 % of these rows: Σ max(F_ref, 0) on the rows over
    Σ on all usable rows, averaged. Missing light = T·f/(1−f).
  - One alert per galaxy names the excluded bands with the missing percentage
    and sigma. Bands with no valid neighbour are kept with an alert.
  - The result is in `df.attrs["spec7dt_total_completeness"]` and in the
    catalogue's ERRMODEL table (`total_own_invalid`, `total_missing_fraction`,
    `total_missing_sigma`, `total_excluded`, `total_references`; card
    `EMTOTSIG`).
  - A valid-pixel fraction cut was rejected: on NGC3627 it either excluded 22–32
    bands or missed 3–5 of the 10 that lose more than 1σ (m4915 has 32 %
    invalid bins but loses 1.8 % of its light).
  - On NGC3627 (0.18.0 catalogue) 10 of 98 SPHEREx Totals are excluded:
    m2399 (44 % missing, 19σ), m4331, m4951, m3476, m4148, m1284, m2951,
    m4533, m4879, m1631.
- A cube channel no longer reuses an already registered filter curve with the
  same name. If the curve differs from the IRSA channel response (pivot by
  more than 1e-4 or FWHM by more than 1e-3, relative), an alert names its
  origin and the IRSA response replaces it. A copy of the IRSA response (for
  example one written for CIGALE and loaded again) is kept silently. The
  homogenized provenance records the replaced curve as
  `filter_curve_replaced`. `register_spherex_filter(..., replaced=dict)`
  reports the replacements.

### Fixed
- Both known issues of 0.18.0 above (filter-name collision, low Totals from
  cube holes).

## [0.18.0] — 2026-12-26

### Changed (results)
- Effective gain for estimated error maps: EGAIN is used as the coadd's
  effective gain, without frame scaling, when the header says so. This is the
  case for `GAINTYPE = 'EFFECTIVE'`, `EGAINEFF = T`, or an EGAIN comment
  containing "effective"; PHANGS-7DT products have the comment "Effective
  EGAIN for coadded image".
  - A positive `GAINEFF` card is used directly.
  - A `GAIN` card that disagrees with such an EGAIN gives a warning, and EGAIN
    is kept.
  - `GAINSRC` records the origin of the gain.
  - For PHANGS-7DT products without `_err`, bright-pixel Poisson errors were
    0.22–0.29× the product's in 0.17.
- SWarp registration no longer copies the non-WCS cards of SWarp's output
  (GAIN, EXPTIME, SATURATE, SOFT*, …) into the product header. Only the WCS
  and NAXIS cards change.
- Sky measurement of the pixel noise correlation (`measure_sky_noise_correlation`):
  - It now masks the extended galaxy and subtracts a plane per tile. 0.17
    subtracted a 33-px local mean, which removed correlated power.
  - Lags are summed by FFT, and the tile size adapts to small images.
  - It refuses with a reason when there is too little sky (3 tiles and
    `100 (2L+1)²` pixels needed), when the bias correction is unstable, or
    when the result is unphysical.
  - `ErrorModelConfig.correlation_max_lag` defaults to 20 (was 3), so
    measured bands record `RHOSRC = 'SKY-L20'`.
  - On the 20 NGC3627 7DT bands, 16×16 block factors are within −8.6…−0.1 %
    of the product NOISECOR, and sum(ρ) within −11…+8 %. 0.17 was 34–63 %
    low in the 16×16 block factor.
- Rho supply order on loading (`Spec7DT.noise.supply`):
  1. flux NOISECOR;
  2. `_err` NOISECOR (`NOISECOR-ERR`; an alert if both exist and differ);
  3. ACF file (`ACF-FILE`);
  4. fit to the `_err` NCORRn cards (`NCORR-FIT`);
  5. sky measurement;
  6. white.

  PHANGS-7DT bands without NOISECOR (e.g. NGC0253) now get a fitted rho
  instead of a sky measurement.
- SWarp output grid (P4). With a PSF-homogenized SPHEREx cube in the set, the
  output grid is the cube's native grid, written to `coadd.head`. The cube
  planes are copied unchanged, and only the other images are resampled.
  - 0.17 let SWarp choose a grid offset by up to half a pixel, which moved
    the cube contents by about 3″, or smoothed them by +7–9.5 % in FWHM.
  - An image coarser than the cube (e.g. Herschel) sets the grid instead.
    The cube planes are then resampled, with one alert per galaxy.
  - Several cubes on different grids: the first cube's grid is used, with
    one alert.
  - `coadd.head` is kept with the SWarp manifest and log.
- Final trim (P4): a `trim_size` larger than the registered field around the
  galaxy centre is reduced to the largest size that fits every band, with one
  alert per galaxy, instead of raising `ValueError`. `TRIMREQ` records the
  requested size.
- SWarp manifest order: images are listed from the finest pixel scale to the
  coarsest, whatever the loading order. SWarp 2.41.5 takes its automatic
  oversampling from the first image. With a SPHEREx cube loaded before 7DT,
  0.17 decimated the 7DT images (one sample per output pixel, about 12× the
  noise, with errors and rho propagated as if averaged) without an alert. The
  notebook loads 7DT first, so its results do not change.
- Invalid pixels stay invalid through registration, binning and the catalogue
  (P3, strict). In 0.17 SWarp wrote 0 ± 0 where no valid input fell and filled
  partly covered pixels with the mean of the valid part. The S/N mask then passed
  0 ± 0, and the calibration floor turned a zero statistical error into
  `f_sys |F|`.
  - A pixel is invalid when its flux or error is not finite or its error is
    ≤ 0. For PHANGS-7DT this is the `_err` NaN of `ERRNAN = 'weight<=0'`,
    including 146–210 px per band whose flux is not 0. Without `_err`, the
    estimated error map is 0 where the flux is exactly 0, so those pixels are
    invalid too.
  - PSF convolution: a zero or NaN error counts as missing support, like a NaN
    flux, and the flux of such pixels is not used. Flux and error share one
    mask: an output pixel is NaN when invalid input, or the image edge,
    carries more than `SafePSFConfig.support_tolerance` of the |kernel| weight.
    The default is now 1 %; it was 1e-6, so any kernel overlap counted. On
    NGC3627 m500 with a 16.7″ target, the 64 maskfilled holes (159 px) made
    529 000 native pixels NaN before. Now only the 86-px saturated star does,
    with 2 401 px. Nearby pixels are at most 1 % low. New cards `PSFINVTL` and
    `NPSFINV`.
  - Registration: inputs with invalid pixels also send a 0/1 validity map
    through SWarp, listed after all images. Output pixels that are not wholly
    valid input are NaN in flux and error: validity below 1, zero SWarp weight,
    or corners outside the input array (geometric check, for every input).
    `REGVALID` lists the checks; `NREGINV` counts the NaN pixels.
  - Unit conversion: invalid pixels get flux 0 and error 999, as NaN did
    before. An error ≤ 0 raises an alert. New cards `NINVALID` and `NERRLE0`.
  - Binning: a bin with any invalid native pixel is invalid; its error is
    raised to ≥ 999 (NaN stays NaN). Its flux stays the sum of the valid
    pixels. New card `NBININV`.
  - Catalogue: invalid entries are NaN before the S/N mask and the floor, with
    one alert per galaxy. The counts are in
    `df.attrs["spec7dt_invalid_pixels"]`.
  - Total rows sum the remaining entries as before. One alert per galaxy names
    the bands that lost pixels.
- Background mesh limit (P1.5, `mode='auto'`, all observatories). When
  neither a constant nor a plane passes, the extended source at the image
  centre is detected (2σ on a block-averaged copy). A mesh whose box is
  smaller than its extent is no longer considered; the candidate list gives
  the reason.
  - A selected mesh raises an alert with the fraction of the galaxy light
    inside the 2σ isophote that it removes. The sky under the galaxy is taken
    from the mesh beyond the galaxy's reach (quadratic surface). On synthetic
    galaxies the estimate is 1–4 points above the true loss, so it errs high.
  - New cards `BKGEXT` (galaxy extent, yx px) and `BKGLOS` (that fraction).
  - NGC3627 7DT products keep a constant background (full frames and the
    cube field), so their results do not change.

### Changed
- The SWarp workspace defaults to the system temporary directory (`$TMPDIR`)
  instead of the first input's folder. Successful runs still keep the
  manifest and log; failed runs keep everything.
- Checkpoints (`save_checkpoints=True`) default to `./Spec7DT/runs/<run>`
  under the current working directory instead of the first input's folder.
- SWarp `NTHREADS` is taken, in this order, from `Register.swarp(nthreads=)`,
  the new `SPEC7DT_SWARP_THREADS` environment variable, `OMP_NUM_THREADS`, and
  the `default.swarp` value (16). With `SPEC7DT_SWARP_THREADS`, SWarp can use
  several threads while BLAS is pinned with `OMP_NUM_THREADS=1`. An invalid
  value raises an alert and is skipped.
- Frame count for estimated error maps: the `IMGnnnnn` cards (one per frame in
  PHANGS-7DT products) are counted after `NCOMBINE` and before `FILEnnnn`.
  NGC3627 m500 gets 120 × 60 s instead of 72 × 100 s from the EXPTIME rule.
  The rule now always warns when its count sets the gain, because frame
  exposures can be mixed (60 s, 100 s, 61–84 s). It does not warn when the gain
  is an effective EGAIN, which does not use the count.
- The warning for a missing or ignored `_err` file says that the estimated
  error map has no 1/weight term, so it does not follow depth changes between
  pixels.
- Safe PSF kernel step (`SafePointSpreadFunction.prepare`) is faster, with the
  same kernels and the same target width:
  - Bands whose PSF and pixel sampling are identical (e.g. the planes of a
    PSF-homogenized cube) share one kernel solve. Each band still gets its own
    copy of the kernel and metrics.
  - A target-width trial starts with the band that failed the previous trial
    and stops at its first failure, also during bisection. The error message
    says that bands after the first failure were not evaluated.
  - Kernel solves run in up to `SafePSFConfig.kernel_workers` (default 4)
    forked processes once one solve takes ≥ 1 s. Where `fork` is not
    available, or a worker dies, the solves continue serially with a detail
    message. `kernel_workers=1` keeps everything in one process.
  - NGC3627 (98 cube planes + 20 7DT bands with winged PSF models): 123 s
    serial, 37 s with 4 workers, identical kernels.

### Added
- Opt-in sky window for large images:
  `ImageQuery.queryAllImages(..., window=...)`, also for `queryImages` and
  `GalaxyImageSet.add_image`.
  - `window` accepts an `ImageWindow` (`ImageWindow.box(center, size)`), a
    `{galaxy: ImageWindow}` mapping, or an image set such as a SPHEREx cube,
    whose field is then used per galaxy.
  - Only the window plus a 2′ margin is read, through a memory-mapped
    section. The `_err` file is cut to the same box.
  - The cut image records `WINDOW` and `WINORIG`.
  - For NGC3627 m500 with the psf_v5 cube field, 4033×4033 of 6800×10200 px
    are read.
- Noise information of the product is kept. Before 0.18 the `_err` header
  and the NOISECOR provenance cards were dropped.
  - From the `_err` header: ERR_CHI, ERR_NPIX, ERR_RSKY, SIG_SKY, ERRTYPE,
    ERRDEF, ERRNAN, ACF_SRC, ACF_FILE, ACF_C00, FLUXMAP, PRODVER, NCORRn,
    BLKRn and BLKBn are copied to the band header with an `[_err]` comment.
    `ERRFILE` and `ERRHIST` record the file name and its first HISTORY line.
    Nothing is copied when the `_err` file is missing or ignored.
  - From the NOISECOR HDU: NCDEF, NCLAGMAX, NCSUM and NCCODE are copied.
    Its ACF_SRC, ACF_FILE, ACF_C00 and PRODVER become NCACFSRC, NCACFFIL,
    NCACFC00 and NCPRDVER. `NCHIST` keeps its first HISTORY line.
  - The cards describe the product on its native grid. PSF matching,
    registration and binning do not update them.
  - They are saved in checkpoints. The catalogue error model stores them
    per band as `product_noise`, in `df.attrs` and as a JSON column of
    `<GAL>_ERRMODEL`.
- `noise_correlation_files` argument of `ImageQuery.queryAllImages`,
  `queryImages` and `GalaxyImageSet.add_image`. It gives ACF or rho FITS
  files per image, keyed by path, file name, stem, `(galaxy, observatory,
  band)` or `'galaxy/observatory/band'`. Unmatched keys, unreadable files, and
  files shadowed by a NOISECOR all raise alerts. The checkpoint manifest is
  unchanged. When the flux header has `BACKSIG`, an unnormalised ACF is used
  only if C(0,0) = `BACKSIG²` within 1 %; otherwise it raises an alert and the
  next rho source is tried.
- Sidecar rho file `<flux stem>_noisecor.fits` next to the flux file
  (`RHOSRC = 'NOISECOR-SIDECAR'`). It is read after the `_err` NOISECOR HDU,
  and `queryAllImages` does not load it as an image.
- `RHOPAIR` checks a NOISECOR rho against the `_err` file. Its block factors
  must match the `NCORRn` cards within 1e-3, and `NCCODE`/`NCSRC` must agree
  when the `_err` header has them. A mismatch, or an `_err` `FLUXMAP` naming
  another flux file, raises an alert; the rho is still used. All 20 NGC3627
  bands are `OK`.
- Product version: `S7PRDVER`, with its origin in `S7PRDSRC`. It is the first
  of: flux `PRODVER`, `_err` `PRODVER`, NOISECOR `PRODVER`, and the NOISECOR
  `NCCODE` (`'ed89c971c91b'` is PHANGS-7DT v1.2). Both cards are kept in
  `product_noise`. A product noise card whose value is already on the band
  header now keeps the existing card and its comment.
- Sky around the galaxy (opt-in), on the final grid. These are bins beyond r0
  times the R25 ellipse from `galaxy_metadata` (`r25_arcsec`, `pa_deg`,
  `axis_ratio`, optional `sky_r0`), without invalid or user-masked bins and
  without sources (S/N stack of all bands).
  - `BackgroundConfig(residual_region='r25')`: the residual background step
    subtracts the 3σ-clipped mean of these bins from every band. It uses the
    same estimator for 7DT and SPHEREx and runs without the `background` and
    `cutout` processes. Cards `SKYREG`, `SKYNBIN`, `SKYCONST`.
  - `ErrorModelConfig(background_term=("7DT",))`: additive sky background term.
    Bin errors become `sqrt(max(ERR_CHI, 1)^2 err^2 + sigma_b^2)`, with sigma_b
    measured in the same bins. Total rows use `(N delta0)^2` instead. With fewer
    than 1000 sky pixels, sigma_b comes from the product header (`BLKB16`,
    `NCORR16`, `ERR_CHI`, `SIG_SKY`), with an alert. Cards `SIGBGRID`,
    `SIGBSRC`, `DELTA0`, `ERRCHIF`. It replaces the multiplicative `BLKBn`
    scaling planned in 0.18 item 18.
  - Error-model fields `sigma_b`, `sigma_b_source`, `delta0`, `err_chi_factor`
    (also `<GAL>_ERRMODEL` columns), and a `background` column in
    `error_components` when used.
  - New cards `PXSCLIN` (pixel scale before registration) and `BINSIZE`.
- Opt-in SPHEREx wing model (item 14b, option A):
  `querySpherexCube(..., psf_wing_model=False)`.
  - When on, each plane's PSF model is the Gaussian core plus an r⁻³ wing from
    the ePSF stamp edge (3.3 px) to `WINGR` (12 px), holding `WINGF<d>` of the
    core light.
  - The safe matcher matches every band to the widest model (D6 when loaded), so
    7DT images and D1–D5 planes get the difference as a kernel. The cube planes
    are then convolved and their rho changes.
  - `WINGX` stays recorded only. Cards `SPXWINGM`; provenance
    `wing_light_modeled`, `wing_fraction`, `wing_inner_pixel`,
    `wing_outer_pixel`.
  - Off by default until checked on stars.
- Safe PSF matching: a binned kernel solve whose largest kernel still has too
  much edge mass is retried once. The retry is sized from the target's support,
  may use up to `2 max_kernel_size + 1` binned pixels, and removes the solver's
  flat floor (the median of the kernel edge, about 4e-7 per pixel). Solves
  that pass without it are unchanged. This is needed for wing targets: on
  NGC3627 the 7DT → D6 kernel is 345 px, with L1 0.79 % and EE 0.32 %.
- Effective wavelength of each catalogue bin for PSF-homogenized SPHEREx cube
  planes (item 14a). At the binning step the cube's `WAVELENGTH_EFF`,
  `BANDWIDTH_EFF` and `WAVELENGTH_STD` maps are read and averaged in each bin
  with `max(flux, 0)` weights (unweighted, flag 1, when the weights sum to
  ≤ 0). The CIGALE table is unchanged. The values go into
  `df.attrs["spec7dt_effective_wavelength"]` and a `<GAL>_LAMEFF` table per
  galaxy in FITS catalogues, with Total rows. They are saved in checkpoints
  (`LAMEFF` HDU) and read back with `read_catalog_effective_wavelength`. On
  NGC3627, one 3×3 bin of m1905 matches a hand calculation (1.91454 µm).
- `Spec7DT.noise.correlation.fit_block_factors`: an isotropic rho fitted to
  block factors (NCORRn cards). It reproduces the NGC3627 NOISECOR block
  factors within 3.3 % for n ≤ 16.
- Opt-in stacked empirical PSF: `SafePSFConfig(empirical_method="stack")`
  (`Spec7DT.psf.stack.build_stacked_epsf`). The default stays `"mixture"`.
  - Up to 100 unsaturated stars are stacked out to `stack_radius_arcsec`
    (30″). Each stamp gets an annulus background and a mask for neighbours
    brighter than 10 % of the star; stamps with a masked core are rejected.
  - The stack is normalized to 1 inside `ee_normalization_radius_arcsec`
    (25″).
  - The result is checked against the stars' own growth curves at 9″ and 12″
    (`stack_growth_tolerance`, 0.3 %). If the check fails or there are fewer
    than `min_stars` (20) stars, the mixture model is used, and the reason is recorded.
  - Source `empirical-stack`; star count and growth-curve differences are in
    the PSF provenance.
  - NGC3627 m500: 100 stars, FWHM 1.71″ (header SEEING 1.75″), growth-curve
    differences +0.09 % at 9″ and 12″.

### Known issues
- (Fixed in 0.18.1.) A cube channel reuses an already registered filter
  curve with the same name (`SPHEREx.m1001`, …) instead of the IRSA channel
  response, without a warning. Old per-galaxy SPHEREx mosaic curves loaded with
  `Filters.load_filter` before `querySpherexCube` therefore replace the cube's
  curves. Do not load such curves together with PSFCOMMON cubes. On NGC3627
  the old curves differ by up to 1 % in pivot and 10 % in FWHM.
- (Fixed in 0.18.1.) Total rows of bands with their own invalid bins (cube
  holes) are summed without those bins and are low; an alert lists the bands. On NGC3627 the
  missing light, estimated from the neighbouring channels, exceeds the Total
  error in 10 of 98 SPHEREx bands (m2399: 44 %).
- With `psf_wing_model=True` the invalid regions around cube holes grow (see
  docs/spherex_psfcommon.md).

## [0.17.1] — 2026-12-25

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
