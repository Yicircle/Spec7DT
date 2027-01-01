# Catalogue error model (Spec7DT 0.17)

The SED-fitting catalogue made by `execute_pipeline` (and stored as
`image_set.last_catalog`) reports, for every band, the flux `F` and an error
`<band>_err`. Since 0.17 that error is the **total** error: the statistical
error combined in quadrature with the band's fractional systematic
(calibration) error. Each part is also published separately, so a fitter can
build a full covariance matrix if it needs one.

## The model

For band *b* of a galaxy, after every image step:

| symbol | meaning |
|---|---|
| `s` | statistical error per pixel or bin: the band's error map (`image_set.error`) after every image step |
| `f_p` | plane-independent fractional systematic; independent between bands |
| `f_g` | group-common fractional systematic; fully correlated between bands of the same group |
| group | `SPHEREx:D<detector>`, `7DT`, `WISE`, `SDSS`, ... |
| ρ | pixel noise correlation of the final grid (`image_set.get_noise_correlation`) |

**Pixels and bins**

```
err = sqrt(s² + (f_p² + f_g²) F²)
```

The S/N mask (by default a pixel or bin is set to NaN when `s > 0.5 F`, i.e.
`min_snr = 2.0`) uses the statistical error `s` only, so a systematic floor
never removes bright pixels. `ErrorModelConfig(min_snr=...)` accepts a scalar,
`None`/`False` (disabling the cut so low-S/N positive and noise-fluctuated
negative linear fluxes are kept), or a per-observatory / per-band mapping such
as `{"default": 2.0, "GALEX": None}`. The resolved threshold is stored per band
as `min_snr` (`NaN` in `<GAL>_ERRMODEL` when disabled). The flux cut (more than
half the bands must have `F > 0` on regular grids) is unchanged.

**Integrated (total) rows** (`add_total_flux_rows`, used by
`prepare_galaxy_catalogs`, `write_catalog(include_total=True)` and
`plot_sed(row="total")`):

```
F_T   = Σ F_i                            over the rows present in the catalogue
s_T²  = Σ_ij s_i s_j ρ(i − j)            over the same rows
sys_T = sqrt(f_p² + f_g²) · |F_T|
err_T = sqrt(s_T² + sys_T²)
```

The systematic term is applied to the total flux, not summed pixel by pixel,
because a calibration error scales every pixel of a band in the same way. The
statistical errors `s_i` are recovered from the catalogue as
`sqrt(max(err² − (f_p² + f_g²) F², 0))`, so the result is the same for every
caller, including a catalogue that has been filtered by the user.

Pixel noise correlation matters for totals. A PSF-homogenised SPHEREx band has
`Σρ ≈ 11–13` at the native pixel scale. A sum over an extended region
therefore has a statistical error about 3.5 times larger than a white-noise
quadrature sum. Convolution, registration and binning update ρ, as described
in `docs/spherex_psfcommon.md`.

## Where the fractions come from

| bands | `f_p` | `f_g` | `fraction_source` |
|---|---|---|---|
| SPHEREx PSF-homogenised, `PLQVER` ≥ 6 | `SYS_*` components whose `SYSCORR` scope is `PLANE` (in quadrature) | all other components (`DETECTOR` scope) | `SPHEREx:SYSCORR` |
| SPHEREx PSF-homogenised, `SYSCORR` outside the PLQVER 6.x grammar | `SYS_FRAC` | 0 | `SPHEREx:SYS_FRAC-diagonal` |
| SPHEREx PSF-homogenised, `PLQVER` < 6 (not supported; warned) | `SYS_DICHROIC` | `SYS_PSF` | `SPHEREx:v4-components` |
| SPHEREx PSF-homogenised, only `SYS_FRAC` | 0 | `SYS_FRAC` | `SPHEREx:SYS_FRAC` |
| SPHEREx native mosaics | 0 | 0.03 (SPHEREx Explanatory Supplement v2.1, Eq. 19) | `SPHEREx:native-ES-v2.1` |
| 7DT | 0 | `max(1 − 10^(−0.4·EZP), 1 %)`, at least 1.5 % for m400 and bluer; `EZP` is the error of the zero point used (header `EZPKEY`: `EZP_TOT` or `EZP_AUTO`) | `7DT:EZP_TOT` / `7DT:EZP_AUTO` / `7DT:minimum` |
| GALEX, SDSS, 2MASS, WISE, Spitzer | 0 | DustPedia calibration table (Clark et al. 2018) | `default:DustPedia` |
| other observatories | 0 | 0, with one warning | `unknown` |

For DR1 cubes, `f_p² + f_g²` equals `SYS_FRAC²` (`SPXSYS`); `SYS_FRAC`
replaces the official 3 %, it is not added to it. The statistical error `s` of
SPHEREx bands already includes `ERRSCALE` (applied at import, header
`SPXERRSA`). This is not double counting: every `SYS_*` component was measured
beyond the ERRSCALE-inflated statistical error (producer answer Q10c), so
leaving ERRSCALE out would under-estimate the total error. `EXTBIAS`
(`SPXEXTB`) and the wing keys are recorded in the band headers but not applied.

## Configuration

`execute_pipeline(..., error_model_config=...)` takes an `ErrorModelConfig`, a
dict, or `None`:

```python
from Spec7DT.noise import ErrorModelConfig

config = ErrorModelConfig(
    calibration_floor={"WISE": {"w1": 0.024}, "UKIRT": 0.03},  # band, then observatory-wide
    use_default_calibration_floor=True,  # False: only the overrides above (SPHEREx unaffected)
    systematic_errors=True,               # False: _err is the statistical error only
    correlated_totals=True,               # False: totals use white-noise quadrature
    poisson=("7DT",),                     # source Poisson term on estimated error maps; False: off
    frame_exptime={},                     # e.g. {"7DT": 60.0}: seconds per frame (overrides the header)
    effective_gain={},                    # e.g. {"7DT": 27.3}: e-/ADU of the coadd
    measure_correlation=("7DT",),         # measure native pixel correlation on sky; False: off
    correlation_max_lag=20,               # lags measured (pixels; 3 before 0.18)
    background_term=False,                # e.g. ("7DT",): sky background term (0.18, opt-in)
)
```

### 7DT zero point

`execute_pipeline(..., unit_config=...)` selects the 7DT ADU → mJy zero point:

```python
unit_config={"7DT": {"zp_keys": ["ZP_TOT", "ZP_AUTO"]}}  # default: first key present wins
unit_config={"7DT": {"zp_keys": ["ZP_AUTO"]}}            # Spec7DT <= 0.16 (bit-identical)
```

`ZP_TOT` is the total-flux zero point, `ZP_5 − 2.5 log10 EE(5″)` from the
coadd's ePSF; `ZP_AUTO` is fitted on Kron fluxes, which hold about 90–95 % of
a star's light, so it makes extended emission too bright. Since flux ∝
10^(−0.4·ZP), `ZP_TOT − ZP_AUTO` = +0.06…+0.16 mag lowers 7DT fluxes by
5–14 %. Neither key present: `KeyError` listing the keys searched. The
converted header records `ZPKEY`, `ZPUSED`, `EZPKEY` and (when the card
exists) `EZPUSED`; the 7DT calibration floor reads the `EZPKEY` card, so the
zero-point error is never mixed into the pixel error maps. Runs resumed from
checkpoints written before `unit_config` existed keep `ZP_AUTO`.

`calibration_floor` does not apply to SPHEREx: its fractions come from the
product (`SYS_*` columns, or the ES v2.1 value for native mosaics). A SPHEREx
entry is ignored with a warning.

**Comparison with 0.16.** `systematic_errors=False` and
`correlated_totals=False` switch off only the catalogue terms. The catalogue
values and totals equal those of Spec7DT 0.16 only when, in addition,

* `poisson=False` (the 7DT source Poisson term changes estimated error maps), and
* no image step propagates a noise correlation: no non-delta PSF kernel on a
  band with a stored correlated ρ, no registration onto a different pixel grid,
  and no binning of a band with a stored ρ. These image-step factors are not
  controlled by `ErrorModelConfig`; they correct the error maps themselves
  (for example, a white band downsampled by SWarp has its linearly averaged
  error map divided by about `N`).

One intended difference remains in every case: EAZY-style `E_<band>` errors in
total rows are combined in quadrature, where 0.16 summed them linearly. This
applies to every catalogue, including DataFrames without error-model metadata.

### 7DT source Poisson term

An error map estimated from the sky RMS (no `_err` file) describes only the
background noise. For observatories listed in `poisson` (default: 7DT), the
background step adds the source shot noise:

```
var += max(I, 0) / g_eff        I: background-subtracted data in ADU
g_eff = c · N · EGAIN
```

* `N`, the number of combined frames, in this order:
  1. `EXPTIME / frame_exptime[observatory]` when set by the user;
  2. the header: `NCOMBINE`, else the number of `IMGnnnnn` cards (one per
     frame in PHANGS-7DT products, 0.18), else the number of SWarp `FILEnnnn`
     cards (one per input frame, written by `WRITE_FILEINFO`);
  3. the `EXPTIME` rule: 100 s frames when `EXPTIME` is a multiple of 100 s,
     else 60 s when it is a multiple of 60 s, else 100 s. Since 0.18 the rule
     always warns when its count sets `g_eff`, because frame exposures can be
     mixed (PHANGS-7DT coadds have 60 s, 100 s and 61–84 s frames). NGC 3627
     m500 has 7200 s from 120 × 60 s, where the rule gives 72 × 100 s.

  The header count matters: the NGC 3627 7DT coadds are built from 60 s frames
  in every band (`EXPTIME / N_FILE = 60`), but seven of them (m400, m475, m575,
  m675, m700, m850, m875) have totals that are multiples of 300 s, where the
  rule alone would assume 100 s frames and over-estimate the Poisson variance
  by 1.67×.
* `c`: 2/π for `COMBINET = 'MEDIAN'` (also assumed, with a warning, when
  `COMBINET` is missing or unknown), 1 for `MEAN`/`AVERAGE`/`WEIGHTED`. For
  `COMBINET = 'SUM'`, `g_eff = EGAIN`.
* `effective_gain[observatory]` replaces `g_eff` directly. Without a usable
  gain the term is skipped with a warning.
* Header cards: `ERRPOIS = T`, `GAINEFF` (e-/ADU) and `NFRAMES` (its comment names
  the source: `NCOMBINE`, `IMG cards`, `FILE cards`, `config` or `EXPTIME rule`).
* An estimated error map has no 1/weight term, so it does not follow depth
  changes between pixels (coadd edges, dithers). The loader warning for a
  missing or ignored `_err` file says so.

Bands with a provided error map are not changed.

## Metadata and components

The model travels with the catalogue:

* `df.attrs["spec7dt_error_model"]` and
  `image_set.last_catalog.filter_metadata["spec7dt_error_model"]`. Both hold
  `{"version": 1, "systematic_errors", "correlated_totals", "galaxies": {g:
  {"shape": [ny, nx], "bands": {<flux column>: {"error_column", "observatory",
  "band", "f_sys_plane", "f_sys_group", "group", "detector", "rho", "rho_total",
  "rho_source", "rho_reason", "fraction_source", "zp_key", "zp_used", "ezp_key",
  "ezp_used", "product_noise"}}}}}`. The `zp_*` fields name the zero point of the unit conversion
  (`None` for bands without one). `rho_source`/`rho_reason` are the band's
  `RHOSRC`/`RHOWHY` cards (see "Provenance of ρ" below). `product_noise`
  (0.18) maps the noise cards copied from the product's `_err` header and
  NOISECOR HDU (ERR_CHI, NCORRn, BLKRn/BLKBn, NCCODE, …;
  `Spec7DT.noise.product_cards`) to their values; `{}` when there are none.
  These cards describe the product on its native grid. The mapping is shared between copies of the
  DataFrame, so treat it as read-only. Row id `<galaxy>_<flat index>` locates
  the pixel on the final image grid.
* FITS catalogues (`write_catalog`) get one `<GAL>_ERRMODEL` table per galaxy.
  Its columns are `flux_column`, `error_column`, `observatory`, `band`,
  `group`, `detector` (−1 if none), `f_sys_plane`, `f_sys_group`, `f_sys`,
  `rho_total`, `NCORRF3`, `fraction_source`, `rho_source`, `rho_reason`, `rho`
  (JSON), `zp_key`, `zp_used`, `ezp_key`, `ezp_used` (`""`/NaN when none),
  `product_noise` (JSON) and the Galactic extinction. `ext_status` is the
  `EXTCORR` text: `none: <reason>` for a skipped band, `""` when dereddening did
  not run. `ext_ebv`, `ext_map` and `ext_amag` [mag] are NaN/`""` for a band that
  was not corrected. The same four keys are in the metadata. The zero-point
  columns are absent in catalogues written before ZP_TOT support, the `rho_*`
  columns before 0.17.1, `product_noise` before 0.18 and `ext_*` before 0.18.3.
  Its header holds
  `EMGAL`, `EMVER`, `EMNY`, `EMNX`, `EMSYSERR` and `EMCORTOT`. Every existing HDU
  and column is unchanged, so readers of older catalogues keep working. ASCII
  drilling sidecars carry the same model under `error_model`.

```python
from Spec7DT.utils.file_generator import error_components, read_catalog_error_model

parts = error_components(image_set.last_catalog)
# id, column, flux, error, stat, sys_plane (= f_p|F|), sys_group (= f_g|F|), group, detector

model = read_catalog_error_model("catalog.fits")      # from the *_ERRMODEL tables
parts = error_components(table_dataframe, error_model=model)
```

**Keep the model with the catalogue.** Total rows need the model to recover
the statistical errors; without it every `_err`/`E_` column is summed in
quadrature as if it were purely statistical, which averages the systematic
term down by about `sqrt(N)`. `add_total_flux_rows` warns in these cases:

* `pandas.concat` of catalogues from different runs drops `DataFrame.attrs`
  that differ. Use `concat_catalogs([...], ignore_index=True)` from
  `Spec7DT.utils`, which merges the per-galaxy models.
* Renaming flux or error columns keeps `attrs` but the model keys no longer
  match the columns; the unmatched error columns are named in the warning.
* A catalogue read back from FITS or CSV: pass
  `error_model=read_catalog_error_model("catalog.fits")`.

Pickled catalogues store the model as a plain dict, so they load without
Spec7DT 0.17.

A full covariance between bands *a* and *b* of one pixel or total is
`δ_ab (s_a² + (f_p,a F_a)²) + [group_a == group_b] f_g,a F_a f_g,b F_b`.

`SedDrillSession` shows total errors in absolute mode. In ratio mode it uses
the statistical errors, because a band's systematic error scales every pixel
alike and cancels in a pixel-to-pixel ratio.

## Invalid pixels (0.18)

A pixel is invalid when its flux or error is not finite, or its error is ≤ 0.
It stays invalid through the pipeline; the floor is never added to it.

| stage | invalid pixel | record |
|---|---|---|
| PSF convolution | flux and error NaN where invalid input (or the image edge) carries more than `SafePSFConfig.support_tolerance` (1 %) of the \|kernel\| weight; the flux of invalid pixels is not used | `PSFINVTL`, `NPSFINV` |
| registration (SWarp) | flux and error NaN | `REGVALID`, `NREGINV` |
| unit conversion | flux 0, error 999 | `NINVALID`, `NERRLE0` |
| binning | bin error ≥ 999 (NaN stays NaN); flux = sum of the valid pixels | `NBININV` |
| catalogue | flux and error NaN (written as −99) | `df.attrs["spec7dt_invalid_pixels"]` |

Registration is strict. An output pixel is NaN unless all of it is valid
input:

* inputs with invalid pixels also send a 0/1 validity map through SWarp, and
  a resampled value below 1 marks a hole;
* pixels with zero SWarp weight are NaN;
* pixels whose corners fall outside the input array are NaN. SWarp
  renormalizes such edge pixels, and a validity map cannot reveal them.

For PHANGS-7DT, `_err` NaN (`ERRNAN = 'weight<=0'`) marks no coverage and
filled holes, including pixels whose flux is not 0. Their maskfilled flux
(`NANFILL = 'MASKFILL'`) is not reliable; a saturated star core, for example, is
much too faint. Without `_err`, the estimated error map is 0 where the flux is
exactly 0, so those pixels are invalid too.

PSF convolution spreads a hole over the kernel. An output pixel is NaN when
more than 1 % of the |kernel| weight falls on invalid pixels
(`support_tolerance = 0.01`). Output pixels below it keep the convolution of
the valid pixels, which is at most 1 % low near the hole. A stricter limit
(any kernel weight at all, `1e-6`) was tried during 0.18 development. On
NGC 3627 m500 with a 16.7″ target, the 64 filled holes (159 px) then made
529 000 native pixels NaN; with 1 % only the 86-px saturated star does, with
2 401 pixels.

`add_total_flux_rows` sums each band over its remaining entries. A band that
lost pixels covers fewer pixels than the others; one alert per galaxy names
these bands with their valid fraction.

### Incomplete Total rows (0.18.1)

A Total row summed without the band's own invalid bins is low. Since 0.18.1
the light it misses is estimated, and the Total flux and error are set
invalid (−99) when that light exceeds `incomplete_total_sigma` (default 1.0)
Total errors. Only error-modelled catalogues are checked.

1. Rows invalid in ≥ 90 % of the bands (survey edges) are common and ignored.
   The band's own invalid rows are its other invalid rows.
2. References are up to 2 bands nearest in log λ (filter pivot, else the
   `m<nm>` name) that are invalid on ≤ 2 % of these rows.
3. For each reference, f = Σ max(F_ref, 0) over the own rows / Σ over all
   usable rows (neither common nor invalid in the reference); f is averaged.
4. Missing light = T·f/(1−f), where T is the Total; sigma = |missing| / σ_T.

A fraction of valid bins is not used as the rule: the light, not the area,
matters. On NGC3627 a > 5 % (> 10 %) cut excluded 32 (22) SPHEREx bands and
still kept 3 (5) of the 10 bands that lose more than 1σ; m4915 has 32 %
invalid bins but loses 1.8 % of its light (0.4σ). The rule above excludes
exactly those 10 bands (m2399 loses 44 %, 19σ).

* One alert per galaxy names the excluded bands, with the missing percentage
  and sigma. Bands with no valid neighbour keep their Total, with an alert.
  Bands without a known wavelength are only noted.
* `incomplete_total_sigma=None` records the estimate but keeps every Total.
  The option is accepted by `add_total_flux_rows`, `prepare_galaxy_catalogs`,
  `write_image_set_catalog` and `GalaxyImageSet.write_catalog`.
* The record per band is in `df.attrs["spec7dt_total_completeness"]`
  (`{galaxy: {flux_column: {...}}}`) and in the ERRMODEL table of FITS
  catalogues: `total_own_invalid`, `total_missing_fraction`,
  `total_missing_sigma`, `total_excluded`, `total_references`; header card
  `EMTOTSIG` gives the threshold (−1 for none).

## Sky around the galaxy (0.18, opt-in)

Two opt-in features use the same pixels, the sky around the galaxy. They follow
the PHANGS-7DT producer's recommendation (answers to Q1, Q6 and Q7). The region
is defined on the final grid, after binning:

* bins beyond `r0` times the R25 ellipse, inside the trimmed image;
* without invalid bins. An error that is not finite, ≤ 0 or ≥ 999 is invalid,
  and this includes the user's mask;
* without sources. One mask per galaxy is detected at 2.5σ on the S/N stack of
  all bands and dilated by one bin.

The ellipse comes from `galaxy_metadata`. Without it, the features cannot be
used for that galaxy, and an alert is raised:

```python
galaxy_metadata = {"NGC3627": {"r25_arcsec": 273.0, "pa_deg": 173.0,   # PA east of north
                               "axis_ratio": 0.46, "sky_r0": 3.0}}     # r0 in R25
background_config = {"residual_region": "r25"}       # default r0: residual_r0 = 2
error_model_config = {"background_term": ("7DT",)}   # needs residual_region='r25'
```

The producer recommends r0 = 2 in general and 3 for NGC 3627, which has light
from the galaxy's outskirts at 1.5–2 R25.

**The trimmed image must reach beyond r0 R25.** The trim comes before these
features, so a small `trim_size` leaves no sky. On the 6.15″ SPHEREx grid,
`trim_size=(100, 100)` is 615″ wide. NGC 0628 then has no bin beyond 2 R25 and
NGC 3627 none beyond 3 R25; with 202 px they have about 1250 and 2000 (3×3 bins,
before the source mask). Use about 200 px. With `bin=3`, a size of 100 + 6k px
(e.g. 202) keeps the bins of a 100-px trim at the same sky positions.

**Residual constant** (`BackgroundConfig(residual_region='r25')`). The residual
background step subtracts the 3σ-clipped mean of these bins from every band. It
uses the same estimator on the same grid and region for 7DT and SPHEREx. It
replaces the default region (outside 1.25 times the cutout aperture) and runs
even without the `background` and `cutout` processes. A galaxy without an
ellipse keeps the default region. Cards: `SKYREG`, `SKYNBIN`, `SKYCONST`, and
`RBG*` as before.

**Sky background term** (`ErrorModelConfig(background_term=...)`). Fluctuations
of the sky on scales larger than the PSF are fully correlated within a bin. In
the same bins, after the constant is removed:

```
sigma_b^2 = max(0, var_4sigma(sky) - ERR_CHI^2 median(err^2))    per bin, final unit
bin rows:   err^2 = max(ERR_CHI, 1)^2 err_stat^2 + sigma_b^2
Total rows: s_T^2 = max(ERR_CHI, 1)^2 s_rho^2 + (N delta0)^2
```

* `err_stat` is the propagated statistical error and `s_rho` its correlated sum
  over the N bins of the Total row.
* `delta0` is the larger of sigma_b and the largest |clipped mean| of the
  1-R25-wide rings beyond r0.
* The S/N mask uses the bin error with the term.
* The term is added only when the catalogue is made. Adding it to the pixel
  error map before binning would make it uncorrelated, and too small.

With fewer than 1000 registered pixels of sky (`n_bins × bin²`) or fewer than 16
sky bins, sigma_b comes from the frame values of the product header, with an
alert. With fewer than 16 bins no residual constant is subtracted either
(`SKYNBIN` < 16, no `SKYCONST`):

```
sigma_b,hdr^2 = max(BLKB16 - 1, 0) NCORR16 ERR_CHI^2 SIG_SKY^2 / 256     ADU^2 per native pixel
```

It is scaled to one bin with `(bin scale / PXSCLIN)^2`, the zero point
(`ZPUSED`) and the dereddening factor (`EXTAMAG`). Around the galaxy the frame
value is usually larger than the local one (local/header = 0.25–0.92 with a
source mask on the producer's bands). Without either value no sigma_b is added,
with an alert, but `max(ERR_CHI, 1)` still applies.

Cards: `SIGBGRID`, `SIGBSRC` (`local`/`header`), `DELTA0`, `ERRCHIF` (plus
`SIGBUC`, `SIGBCOH`, `SIGBCSRC`, and `DELTA0C` on unbinned sky grids used by
adaptive Voronoi binning, decomposing excess sky variance across `1, 2, 4, 8`
pixel blocks into `c1 * N_k + c2 * N_k^2` so uncorrelated 1-pixel scatter is
not scaled coherently as `N_k^2`). The catalogue error model stores `sigma_b`,
`sigma_b_source`, `delta0`, `err_chi_factor` (and the multi-scale Voronoi sky
components when present) per band (also as `<GAL>_ERRMODEL` columns), and
`error_components` gains a `background` column.

## Do not count the systematic error twice

The catalogue errors already contain the calibration and systematic terms.

* **CIGALE:** `additionalerror` should hold only a model-mismatch term (how
  well the templates can describe a perfect measurement); `0.0` means the models
  are taken as exact. The default 10 % would add the calibration again. Bright
  7DT bins have errors near the 1 % floor, below typical template mismatches,
  so `0.0` can overfit them.
* **eazy-py:** set `SYS_ERR = 0` (the template error function is separate and
  may stay).
* Other fitters: do not add a separate flux-calibration floor.

If a fitter can use a covariance matrix, take the stat, plane and group parts
from `error_components` and add `_err` only in that form.

## Literature basis

* **Calibration in quadrature, systematic on the total:** Aniano et al. (2012)
  add the calibration uncertainty in quadrature to the per-pixel noise in
  resolved dust SED fitting. Resolved SED studies with CIGALE (e.g. Boquien et
  al. 2016) also combine per-pixel noise with calibration uncertainties. In this
  model a fully correlated calibration error enters the integrated flux once,
  `f |F_T|`, and does not average down over pixels.
* **SPHEREx:** the form `err² = stat² + (SYS·F)²` is the Explanatory
  Supplement v2.1, §3.3 Note 1, Eq. 19. For PSF-homogenised products the terms
  (`SYS_*` components with their `SYSCORR` scopes, `ERRSCALE`, `NOISE_CORR`)
  come from the producer's product documentation (`PLANE_QUALITY` v6.2 header
  and module docstring). The statistical term departs from the official rule
  in two places: exact propagation of the pixel correlation and the empirical
  `ERRSCALE`. Native mosaics use the official 3 %.
* **Calibration floors:** DustPedia (Clark et al. 2018) for GALEX, SDSS,
  2MASS, WISE and Spitzer. For 7DT, the uncertainty of the zero point used
  for the unit conversion (`EZP_TOT` with `ZP_TOT`, else `EZP_AUTO`; Kim et
  al. 2024), with a 1 % floor (1.5 % at m400 and bluer).
* **Correlated noise in apertures:** resampled and convolved images have
  correlated pixel noise, so aperture errors grow faster than `sqrt(N)`. The
  empty-aperture method measures this directly (Gawiser et al. 2006; Whitaker et
  al. 2011; Skelton et al. 2014). Spec7DT propagates ρ through every image step
  and uses `Σ_ij s_i s_j ρ(i − j)`. Empty apertures on the final images are a
  useful independent check (see below).

## Native noise correlation of other bands

PSF-homogenised SPHEREx bands start with the product's ρ (`NOISE_CORR`).
Resampled coadds are not white either: the 7DT coadds (`RESAMPT1 = 'LANCZOS3'`)
have `ρ(±1) ≈ 0.1`, `ρ(±2) ≈ −0.04` and `Σρ ≈ 1.6–1.9`. Treated as white, their
aperture, binned and total statistical errors come out 15–40 % low.

### Where ρ comes from (0.18)

When an image is loaded, the first available source wins
(`Spec7DT.noise.supply`):

1. the `NOISECOR` HDU of the flux file (`RHOSRC = 'NOISECOR'`);
2. the `NOISECOR` HDU of the `_err` file (`'NOISECOR-ERR'`). If both files have
   one and they differ, the flux file's is used and an alert is raised;
3. a sidecar file `<flux stem>_noisecor.fits` next to the flux file
   (`'NOISECOR-SIDECAR'`; its `NOISECOR` HDU, else its first odd square image).
   `queryAllImages` does not load it as an image. An earlier source wins, with
   an alert if the two differ;
4. an ACF or ρ FITS file given to the loader (`'ACF-FILE'`):
   `ImageQuery.queryAllImages(pattern, noise_correlation_files={"NGC3627-7DT-m500": "…_acf.fits"})`.
   Keys may be the image path, file name or stem, `(galaxy, observatory, band)`
   or `"galaxy/observatory/band"`. Keys that match no image raise an alert. A
   file given for a band that already has a NOISECOR is not used (alert); use
   `set_noise_correlation()` after loading to override. When the flux header has
   `BACKSIG`, an unnormalised ACF is used only if its zero lag C(0,0) equals
   `BACKSIG²` within 1 %; otherwise an alert is raised and the next source is
   tried. The PHANGS-7DT pipeline `_acf.fits` of NGC 0253 fail this check;
5. a fit to the `NCORR2/4/8/16` cards of the `_err` header (`'NCORR-FIT'`,
   `fit_block_factors`). The model is a delta core plus non-negative Gaussians
   of 0.35–15.8 px on 41 × 41 pixels. On NGC 3627 it reproduces the product
   NOISECOR block factors within 3.3 % for n ≤ 16, within 6.3 % for n = 24–40,
   and sum(ρ) within −12…+6 %. Fits that miss the cards by more than 10 % are
   not used (alert);
6. measurement on sky in the background step (`'SKY-L<n>'`, below);
7. white noise, with an alert (`'WHITE'`).

A ρ from a NOISECOR (steps 1–3) is checked against the `_err` header, and the
result goes to `RHOPAIR`:

| `RHOPAIR` | meaning |
|---|---|
| `OK` | block factors of ρ equal the `_err` `NCORRn` within 1e-3 |
| `NCORR-OFF` | they differ by more (alert) |
| `CODE-OFF` | `NCCODE` or `NCSRC` of the `_err` header differs (alert) |
| `UNCHECKED` | the `_err` header has no `NCORRn` |

The ρ is used in every case. An `_err` `FLUXMAP` that names another flux file
raises an alert, and the `_err` file is still used. On the 20 NGC 3627 bands all
pairs are `OK` (largest difference 3.3e-5, the rounding of the cards).

The product version goes to `S7PRDVER`, with its origin in `S7PRDSRC`. The
first one found is used: `PRODVER` of the flux header, of the `_err` header,
of the NOISECOR HDU, and finally the NOISECOR `NCCODE`. `'ed89c971c91b'` is
PHANGS-7DT v1.2. These cards are kept with the product noise cards in the
catalogue error model (`product_noise`).

Spec7DT checkpoints (`S7STEP` card) and outputs that already record `RHOSRC`
are not re-supplied.

### Measurement on sky

For observatories listed in `measure_correlation` (default: 7DT) the background
step (or the error-estimation step) measures ρ on source-free sky when the band
has no correlation of its own (no stored ρ, no `NCORR*` cards):

* the extended galaxy is masked first: the segment 2σ above the median of a
  block-averaged copy (at most 1024 px on a side), dilated by half its radius
  (at least 25 px);
* the background-subtracted image is cut into square tiles of at most 512 px,
  and at most a third of the shorter side. The (up to) eight tiles with the most
  usable sky are used. At least 3 tiles and `100 (2L + 1)²` sky pixels are
  required;
* sources are positive excursions above 4σ of a 5 × 5 mean, plus single pixels
  beyond ±6σ, grown by 5 pixels (detection on the smoothed map keeps the mask
  from biasing the covariance);
* a plane fitted to each tile's sky is subtracted, and the bias of that
  subtraction (about 3 Σρ / N per lag) is corrected;
* lags up to `correlation_max_lag` (default 20, like the PHANGS-7DT NOISECOR)
  are pooled over the tiles by FFT and normalised at zero lag;
* the result is refused when the bias correction is unstable or when sum(ρ) or
  a block factor is not positive.

On the 20 NGC 3627 7DT bands (full frames) the 0.18 measurer gives 16 × 16
block factors within −8.6…−0.1 % of the product NOISECOR and sum(ρ) within
−11…+8 %. The 0.17 measurer (33-px local mean, lag 3) was 34–63 % low in the
16 × 16 block factor.

The result is stored like any other ρ, written as `NCORRF2..16`/`NCORRTOT`
with `RHOSRC = 'SKY-L20'`, and propagated through convolution, registration,
binning, checkpoints and totals. If there is not enough sky, the measurement is
refused, or the measured sum(ρ) is not finite or ≤ 0.1, an alert is raised and
the band stays white (`RHOSRC = 'WHITE'`, `RHOWHY = 'measure-failed: …'` or
`'rejected: sum=…'`). Bands with a provided error map and no background
step are not measured; store ρ yourself in that case:

```python
from Spec7DT.noise import empty_aperture_check, measure_sky_noise_correlation

rho, info = measure_sky_noise_correlation(sky_subtracted, invalid_mask, max_lag=20)
image_set.set_noise_correlation(galaxy, observatory, band, rho)   # propagated by every step

# Independent check on any image: ratio ≈ 1 when the errors are right.
empty_aperture_check(data, error_map, sky_mask, rho, sizes=(3, 5, 9))
```

Check on the NGC 3627 7DT coadds with the 0.17 measurer (lag 3; square empty
apertures, measured scatter / predicted error):

| band | ρ | 3 px | 5 px | 9 px | 15 px |
|---|---|---|---|---|---|
| m400 | white | 1.17 | 1.21 | 1.40 | 1.38 |
| m400 | measured (lag 3) | 1.02 | 1.00 | 1.09 | 1.05 |
| m650 | white | 1.15 | 1.24 | 1.36 | 1.52 |
| m650 | measured (lag 3) | 1.01 | 1.03 | 1.09 | 1.20 |
| m875 | white | 1.20 | 1.18 | 1.29 | 1.55 |
| m875 | measured (lag 3) | 1.07 | 1.00 | 1.06 | 1.25 |

The pixel-scale correlation is captured. The excess that remains in 15 px and
larger apertures comes from structure on larger scales (background residuals,
faint sources), not from pixel correlation; extending `correlation_max_lag`
does not remove it.

`empty_aperture_check` places random square apertures on valid sky and
compares the scatter of their sums (1.4826 × MAD) with the median propagated
error `sqrt(Σ_ij s_i s_j ρ(i − j))`. Spec7DT FITS files that carry a `NOISECOR`
HDU (checkpoint science images) restore their ρ when loaded with
`ImageQuery.queryImages`/`queryAllImages`. Bands with `NCORR*` header cards
but no stored ρ fall back to white noise with a warning; at registration they
get the white-noise error factor (a lower bound) and lose their stale cards.

## Provenance of ρ (0.17.1)

Every band records where its ρ comes from in its header, and the catalogue error
model keeps the same values (`rho_source`, `rho_reason`):

| `RHOSRC` | origin |
|---|---|
| `NOISECOR` | `NOISECOR` HDU of the flux file (provider label in `RHOPROV`, e.g. `NCSRC`) |
| `NOISECOR-ERR` | `NOISECOR` HDU of the `_err` file (0.18) |
| `NOISECOR-SIDECAR` | `<flux stem>_noisecor.fits` next to the flux file (0.18) |
| `ACF-FILE` | external ρ file given to the loader (0.18) |
| `NCORR-FIT` | ρ fitted to NCORRn header cards (0.18) |
| `SKY-L<n>` | measured on sky, largest lag `n` |
| `WHITE` | white noise assumed; reason in `RHOWHY` (`no-source`, `measure-failed: …`, `rejected: sum=…`, `unusable-plane`) |
| `SPHEREX-CUBE` | `NOISE_CORR` plane of a SPHEREx cube |
| `USER` | given with `set_noise_correlation()` |

`RHOPROC` lists the operations applied since the origin (e.g. `conv,resample,bin3`).
Before the first step, `execute_pipeline` checks every band: bands that get no ρ
and will not be measured are marked `WHITE`/`no-source`, and one alert per galaxy
lists those of observatories in `ErrorModelConfig.measure_correlation` (7DT by
default), with the fixes. Existing `RHOSRC` cards are never replaced, so resumed
runs and re-loaded Spec7DT outputs keep theirs. Bands described only by NCORRF
cards of older Spec7DT outputs (no stored ρ) keep the 0.16 behaviour and get no
`RHOSRC`.
