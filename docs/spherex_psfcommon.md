# PSF-homogenized SPHEREx mosaic cubes

Spec7DT imports PSF-homogenized SPHEREx mosaic cubes (`*-PSFCOMMON.fits`, primary
header `PSFMATCH = T`, `PSFMODE = 'CUBE-COMMON'`) through the same entry points as
native mosaics:

```python
from Spec7DT.utils.file_handler import ImageQuery

image_set = ImageQuery.querySpherexCube(
    "NGC3627-DR1-SPHEREx-MOSAIC-PSFCOMMON.fits",
    drop_flagged_planes=True,       # default
    psf_mismatch_policy="keep",     # default; or "broaden" / "drop"
    mask_partial_rejection=False,   # default; True also masks PSF_MASK PARTIAL_REJECTION
)
```

Native mosaics (`PSFMATCH = F`) are imported exactly as before. Cubes with
`PSFMODE = 'CUBE-PLANE'` (`*-PSFPLANE.fits`) are rejected, because their planes
have different resolutions and cannot form pixel SEDs.

## What the importer does

* **Plane screening.** Planes with `PLANEQ = 'HE1083'` (He 1.083 µm airglow) and
  planes without any finite pixel are dropped. `HE1083_WING` and `HE1083_LEAK`
  planes are kept. If you pass `channels=` explicitly, your selection is kept and
  a warning names every selected plane that would otherwise have been dropped.
  Dropped planes and reasons are stored in `image_set._spherex_dropped_planes`.
* **Pixel validity.** A pixel is set to NaN in both data and error when it is
  non-finite, when `PSF_COVERAGE < PSFCOVTH` (it does not have the target PSF),
  or when `FLAGS & REJMASK != 0`.
* **Negative holes** (`mask_negative_holes=True`, the default). In products with
  `PROJVER < 8`, single unflagged negative L2 pixels survive the coadd and the
  kernel spreads each into a PSF-shaped negative hole in one plane (producer
  answer Q9). The importer applies the producer's interim rule: a valid pixel
  is a hole core when `IMAGE < −10·ERROR` and `IMAGE` is also `10·ERROR` below
  the lower finite adjacent-plane value (adjacent in the full cube; the one
  neighbour at the cube ends; pixels without a finite neighbour are not
  tested). Cores are dilated 3 times in that plane only and masked. The core
  count and the masked fraction of valid pixels are recorded as `SPXHOLEN` and
  `SPXHOLEF`. `PROJVER ≥ 8` products reject these pixels before the coadd
  (header `NEGOUTN`) and are not masked again. Positive single-plane features
  are never masked; they can be real (compact line emission, asteroids).
* **Error scale** (`apply_errscale=True`, the default). Each plane's error is
  multiplied by its `PLANE_QUALITY` `ERRSCALE` (1.4826·MAD of the sky
  `(IMAGE − bg)/ERROR` per pixel), as the producer recommends: it holds real
  per-pixel noise that `ERROR` lacks, mainly sky confusion, and the `SYS_*`
  components were measured on top of the rescaled error, so applying both does
  not double count (Q10). Fallbacks: `ERRSCALE_REF` (detector median over clean
  planes), then the primary `ERRSCMED`; 1.0 is never assumed (about 15 % low)
  and a warning is emitted when all are missing. `ERRSCAPP = F` in the product
  only says that its `ERROR` HDU is not rescaled.
* **Partial rejection.** `PSF_MASK` marks valid pixels where at least one
  contributing exposure deposited a rejected L2 pixel (any `REJMASK` bit,
  partial overlap counts) while another exposure supplied valid data, with the
  bit named `PARTIAL_REJECTION` (located through the `BIT<n>` header names, not
  a fixed bit number). Its causes are flagged detector rows and regions (halo,
  transient, non-functional pixels) and, in D3/D4, the dichroic transition
  region, so in NGC 3627 DR1 it covers 7–40 % of the valid pixels in
  stripe-like patterns. `ERROR` is correct for these pixels and, since
  `PROJVER` 7, their flux is unbiased. The fraction of valid pixels with this
  bit is recorded as `SPXPRJF`. The pixels are kept by default;
  `mask_partial_rejection=True` masks them too. Products with `PROJVER < 7`
  have no such bit; a warning is then emitted if masking was requested.
* **Rejection bits.** The product's `REJMASK` is used as given. L2 bit 19
  (`OUTLIER`) and bit 21 (`SOURCE`) are deliberately not in it (official
  convention; `SOURCE` covers the galaxy itself).
* **Product checks.** The importer warns (once per file) when
  - `PLQVER < 6`: the SYS error model is not supported; `SYS_FRAC` is used as
    given but lacks the plane-to-plane and calibration terms (about 1–1.5 %
    too small);
  - `PROJVER < 7` or missing: pixels with partially rejected exposures can be
    biased (fixed by producer fix 1);
  - `SYSCORR` has an entry outside the `COMPONENT:SCOPE` grammar of PLQVER 6.x
    (scopes `PLANE` and `DETECTOR`): the catalogue then uses `SYS_FRAC` as a
    plane-independent (diagonal) term;
  - the `NOISE_CORR` HDU has no `NCORRMTH = 'OS-COVARIANCE'`: the older
    correlation map under-predicts neighbour correlation, so binned errors are
    about 2 % low;
  - `NOISE_CORR` is not negligible (|ρ| > 10⁻³) on its outermost stored lag,
    so large-block `NCORRF<n>` would be truncated.
* **Filter curves.** Each channel is registered as `SPHEREx.<band>` with the
  IRSA mean channel response (description `IRSA SPHEREx 202607 MeanAllPixel
  SubChannel17 detector <d> subchannel <s>`). Since 0.18.1 a curve already
  registered under that name (for example an old per-galaxy mosaic curve
  loaded with `Filters.load_filter`) is replaced with an alert when its pivot
  differs by more than 1e-4 or its FWHM by more than 1e-3 (relative). A copy
  of the IRSA response is kept without an alert. The replaced curve's origin
  is in the homogenized provenance as `filter_curve_replaced` (`None` when
  nothing was replaced). On NGC3627 the old curves differed by up to 1 % in
  pivot (m1025: 10250 Å vs 10150 Å) and 10 % in FWHM.
* **PSF.** Every plane has the same PSF: a circular Gaussian of
  `TARGET_SIGMA` native pixels convolved with the 6.15″ pixel. The
  `spherex-psfcommon-gaussian` provider renders it and validates it against the
  cube's `PSF_GRID` tiles. No PSF is synthesized from the Level-2 exposures, so
  `SafePSFConfig.mosaic_synthesis` never triggers an IRSA query for these cubes.
  When SPHEREx has the broadest PSF of the image set, its matching kernels are
  exact deltas.
* **PSF limitations.** The model is the Gaussian core only
  (`psf_model_scope = 'gaussian-core'`, `wing_light_modeled = False` in the PSF
  provenance). The producer's ePSF stamp (`EPSFSTMP = '33x33@5x'`) does not
  model wings beyond about 3.3 px, and `PSF_GRID` is model-achieved from it, so
  the `PSF_GRID` check (inside `validation_radius_pixel`, the tile half-size)
  tests consistency with the producer's model, not the true PSF. On bright
  stars the cube holds about 2.0/1.5/1.1/4.3/4.9/7.2 % (D1–D6) more light within
  12 px than the model. Data matched to the SPHEREx resolution do not acquire
  these wings, so compact-source colours between SPHEREx and other bands in
  small apertures or bins can be biased by up to these amounts. Smooth extended
  emission is not affected.
* **`PSFQ = 'MISMATCH'` planes** (measured r80 larger than the target by
  `PSF_R80_EXCESS`): `keep` uses the target PSF and warns; `broaden` widens the
  Gaussian so that r80 grows by `PSF_R80_EXCESS`; `drop` removes the planes.

## Band header keys

| Key | Meaning |
|---|---|
| `SPXPSFH`, `SPXPSFMD` | Homogenized cube flag and source `PSFMODE` (the cube's `PSFMATCH`/`PSFMODE` cards are removed) |
| `SPXTSIG` | Target Gaussian sigma [native px] |
| `SPXPLQ`, `SPXQFLG` | Plane quality `PLANEQ` and `QFLAGS` |
| `SPXSYS` | Fractional systematic error `SYS_FRAC` (total; see below) |
| `SPXSYSPL`, `SPXSYSDI`, `SPXSYSPS`, `SPXSYSCA` | Components `SYS_PLANE`, `SYS_DICHROIC`, `SYS_PSF`, `SYS_CAL`; each key is absent when its column is absent (before `PLQVER` 6) |
| `SPXSYSCR` | `PLANE_QUALITY` `SYSCORR`, the correlation scope of each component (`PLANE` or `DETECTOR`) |
| `SPXERRSC` | `PLANE_QUALITY` `ERRSCALE` of the plane (absent when NaN) |
| `SPXERRSA`, `SPXERRSV`, `SPXERRSS` | Whether the error was rescaled, the scale used and its source (`ERRSCALE`, `ERRSCALE_REF` or `ERRSCMED`) |
| `SPXHOLEN`, `SPXHOLEF` | Negative-hole cores and masked fraction of valid pixels (only when the interim rule ran, `PROJVER < 8`) |
| `SPXPSFQ`, `SPXR80X` | `PSFQ` and `PSF_R80_EXCESS` |
| `NCORRF2` … `NCORRF16` | Variance factor of an n×n block sum relative to the quadrature sum, from `NOISE_CORR` (lags beyond the stored ±7 are taken as zero) |
| `NCORRSC` | Pixel scale [arcsec] at which `NCORRF*` are valid |
| `NCORRTOT` | Σρ on the current pixel grid (large-aperture variance factor) |
| `NCORRRF` | Factor applied to the SWarp-resampled error map at registration (`sqrt(NCORRF<N>)/N` for an N×N block average; 1 on the same grid) |
| `SPXNCMTH` | `NOISE_CORR` `NCORRMTH`, or `UNKNOWN` |
| `SPXEXTB` | `EXTBIAS` fraction for the plane's detector; recorded only, **not applied** |
| `SPXWINGR`, `SPXWINGF`, `SPXWINGE`, `SPXWINGX` | PLQVER 6.2 wing budget for the plane's detector: radius `WINGR` [px], wing light within it `WINGF` (= `EXTBIAS`), its uncertainty `WINGE`, and the upper end of the light beyond it `WINGX` (fractions); the fluxes are not corrected. `WINGR` and `WINGF` shape the PSF model only with `psf_wing_model=True` |
| `SPXWINGM` | Whether the PSF model has the wing (`psf_wing_model`, 0.18 opt-in) |
| `SPXEXTBA` | Product `EXTBAPP` (EXTBIAS applied by the producer); `F` when missing |
| `SPXPRJF` | Fraction of valid pixels with the `PSF_MASK` `PARTIAL_REJECTION` bit |
| `SPXLAMEF`, `SPXLAMSP` | Median and P1–P99 spread of the per-pixel effective wavelength [µm]; per-bin values are in the catalogue (see below) |

The product provenance (`image_set.product_metadata[galaxy]["SPHEREx"][band].provenance`)
also records `plane_quality_version` (integer tuple, e.g. `(6, 1)`),
`projection_version`, `sys_components` (`{PLANE, DICHROIC, PSF, CAL}`, `None`
when absent), `sys_correlation` (parsed `SYSCORR`), `noise_corr_method`,
`noise_corr_version`, `sys_correlation_problems`, `extbias_fraction`,
`extbias_applied`, `wing` (`radius_px`, `fraction`, `error`, `beyond`),
`partial_rejection_fraction`, `mask_partial_rejection`, `errscale`,
`errscale_source`, `errscale_applied`, `negative_holes` (`{"cores",
"fraction"}` or `None`), `epsf_stamp` and, since 0.18, `wavelength_maps`
(cube path, plane and the HDU of each wavelength map).

**EXTBIAS and PSF wings.** `EXTBIAS` (and the PLQVER 6.2 `WINGF<d>`) is the
light of bright stars at 3.3–12 px outside the producer's ePSF normalisation,
plus, in D4–D6, 1–2.6 % inside 3.3 px. It biases extended surface brightness
only if the gain is tied to ePSF-forced fluxes, which is not confirmed (producer
Q14). The producer does not apply it (`EXTBAPP = F`), and there is no separate
systematic for extended emission. Spec7DT records the per-detector values and
neither corrects them nor turns them into an error term. No radial wing profile
is shipped, so by default the PSF model stays the Gaussian core.

## Wing model (0.18, opt-in)

The cube PSF model is the Gaussian core. On bright stars there is more light
within 12 px, per detector (`WINGF1..6` = 1.9/1.4/1.5/4.1/4.7/7.5 %). Other
images matched to the core do not get this wing. So the colour of a compact
source between SPHEREx and those images, or between D1 and D6, is biased by up
to these amounts in small apertures and bins. Smooth extended emission is not
affected.

```python
image_set = ImageQuery.querySpherexCube(path, psf_wing_model=True)
```

- Each plane's PSF model is the core plus an r⁻³ wing from the ePSF stamp edge
  (`EPSFSTMP`; 3.3 px for `33x33@5x`) to `WINGR` (12 px). The wing holds
  `WINGF<d>` of the core light. Like the core it is integrated over a pixel,
  and the model is normalized to one.
- The safe matcher takes the widest model as the common target. This is the
  largest r80, i.e. the D6 wing when D6 planes are loaded. Planes of the other
  detectors and the other images get the difference as a kernel. The cube planes
  are then convolved, so their noise correlation and NCORR cards change.
- Light beyond 12 px (`WINGX`) is not modelled; it stays recorded only.
- The cube needs the PLQVER 6.2 `WINGR` and `WINGF1..6` cards; without them the
  import stops with an error. On a native mosaic the option gives an alert and is
  ignored.
- The PSF_GRID check still compares the core, because the tiles are built from
  the core.
- The kernels are large. A 7DT image (0.505″/px) needs a 345 px kernel to reach
  the 12 px wing, and a D1 plane needs 33 px. A binned kernel solve whose kernel
  still has too much edge mass is retried once, sized from the target's support.
  The retry may exceed `max_kernel_size` up to `2 max_kernel_size + 1` binned
  pixels, and removes the solver's flat floor (the median of the kernel edge)
  first. Solves that pass without the retry are unchanged.
- On NGC3627 (σ = 1.11 px):
  - D1 → D6 gives a 33×33 kernel with L1 1.1 % and EE 0.26 %, in 26 s.
  - The 1.7″ 7DT model → D6 gives a 345×345 kernel (3× binned solve) with
    L1 0.79 % and EE 0.32 %, in 38 s.
- With the option the cube planes are convolved too. A convolved pixel is invalid
  when more than 1 % of its kernel weight falls on invalid pixels, so the
  invalid region around cube holes grows with the wider kernel.
  - NGC3627 e2e run (trim 100×100, bin 3):
    - NaN bins of m2399: 185 → 251; m955: 31 → 67.
    - Totals over the valid bins: m2399 0.37×, m4951 0.74×, m4331 0.79×. The
      other SPHEREx bands change by a median of −0.7 %; 7DT bands +0.25…0.63 %.
    - Kernel preparation took 49 min instead of 1 s, with child processes
      peaking at 40 GiB.
- The default stays off until the model is checked on stars.

## Effective wavelength of each bin (0.18)

The cube has per-pixel `WAVELENGTH_EFF`, `BANDWIDTH_EFF` and `WAVELENGTH_STD`
maps (before the PSF homogenization; the producer makes no post-PSF maps).
Within one plane they spread by 0.6–0.8 of the bandwidth (P1–P99). This does
not matter for the continuum, but lines at R ≈ 40 (3.3 µm PAH, Paα, Brα, CO
2.3 µm) are shifted differently in each pixel.

- At the binning step the plane's maps are read from the cube file and put on
  the pre-binning grid through the WCS. On the cube grid (also after a trim)
  the cube values are used exactly; when a coarser image sets the output grid
  they are interpolated bilinearly (`LAMGRID = 'interpolated'`).
- Each bin gets the `max(flux, 0)`-weighted mean of `lam_eff` and `bw_eff`, and
  `lam_std`, the standard deviation of the weighted mixture:
  `lam_std² = Σ w (std² + lam²) / Σ w − lam_eff²`. A bin whose weights sum to
  0 or less gets unweighted means and flag 1.
- The CIGALE table does not change. The values are in
  `df.attrs["spec7dt_effective_wavelength"]` (an `EffectiveWavelengthTable`;
  `.frame(galaxy)` gives a DataFrame keyed by `id`) and, in FITS catalogues,
  in one `<GAL>_LAMEFF` table per galaxy. Columns per band: `<flux
  column>_lam_eff`, `_bw_eff`, `_lam_std` [µm], `_lam_wgt` (Σ max(flux, 0) in
  the bin, catalogue flux units) and `_lam_flag` (0 weighted, 1 unweighted,
  2 bin-centre value, −1 none).
- A `<GAL>_Total` row gets the mean over the bins valid in that band, weighted
  by `_lam_wgt`.
- `read_catalog_effective_wavelength(path)` reads the tables back;
  `concat_catalogs` merges them. Checkpoints keep the binned maps in a `LAMEFF`
  HDU of the band FITS.
- Only PSF-homogenized cubes get these maps; native mosaics are imported
  unchanged. If the cube file cannot be read at the binning step, an alert
  says so and the band gets no values.

## Errors in the SED catalog

* **Correlated noise.** Each homogenized band carries its `NOISE_CORR` map ρ.
  PSF-matching convolution, resampling during registration and binning
  propagate ρ and rewrite the `NCORR*` header cards from it, so binned errors
  and integrated (total) errors include the pixel correlation. Bands with an
  exact delta kernel and an unresampled grid keep the imported factors.
* **Invalid pixels.** After unit conversion, pixels without a valid measurement
  have flux 0 and error 999 (the same fill value as the Gaia mask), so a bin
  that touches one never reports a small error.
* **Systematic error.** The catalogue `<band>_err` is the statistical error and
  the fractional systematic error combined in quadrature,
  `err² = stat² + (f_plane² + f_group²)·F²`. For SPHEREx the components are
  split by `SYSCORR`: `PLANE`-scope components are independent between planes,
  `DETECTOR`-scope components are common to all planes of one detector
  (group `SPHEREx:D<n>`). Before `PLQVER` 6, `SYS_DICHROIC` is taken as
  plane-scope and `SYS_PSF` as detector-scope. A cube with only `SYS_FRAC`
  puts all of it in the detector group. Native (not homogenized) mosaics use
  `f_group = 0.03`. The components are published separately
  (`error_components`, and the `<GAL>_ERRMODEL` table of the catalogue FITS),
  so a fitter can build the full covariance. The S/N mask uses the statistical
  error only.
* **Totals.** An integrated (`<galaxy>_Total`) row has the statistical error
  `s_T² = Σ_ij s_i s_j ρ(i − j)` over the surviving pixels, plus the systematic
  term `sqrt(f_plane² + f_group²)·|F_T|` on the total flux. The full model,
  configuration and references are in `docs/error_model.md`.
* **Do not add them twice.** Because the catalogue errors already contain the
  calibration/systematic terms, set CIGALE `additionalerror = 0` (or only a
  model-mismatch term) and eazy-py `SYS_ERR = 0`.
* **Error scale.** The statistical error includes `ERRSCALE` (applied at
  import), so a 3×3 bin error is `sqrt(Σ (ERROR·ERRSCALE)²)·sqrt(NCORRF3)`. It
  reproduces the producer's reference bins of NGC 3627 psf_v5 to 0.02 %.
* **`SYS_FRAC` replaces the official 3 %.** Do not add both (producer Q12).
  The systematic term uses the measured `|F|` of the quantity whose error is
  quoted (pixel, bin or total), with no floor.
* **`EXTBIAS` (`SPXEXTB`) and the wing keys** are recorded but not applied.

## Background subtraction

These cubes are zodi-subtracted (`IMAGE = IMAGE_RAW − ZODI_MODEL`). When the
global background mode is `auto`, PSF-homogenized SPHEREx bands remove only a
constant residual offset
(`BackgroundConfig.psf_homogenized_spherex_mode = 'constant'`), so a flexible
model cannot absorb extended galaxy light. An explicit
`mode_by_observatory` entry takes precedence:

```python
background_config = {"mode_by_observatory": {"SPHEREx": "auto"}}  # opt out
```

## Registration (SWarp)

Since 0.18 the SWarp output grid is the native grid of the homogenized cube
(WCS and size, written to `coadd.head` in the SWarp workspace). The SPHEREx
planes are copied unchanged, and only the other images are resampled onto
that grid. The registration check then records "native grid preserved
(integer offset 0, 0)" for every plane.

- An image coarser than the cube (e.g. Herschel) sets the grid instead. The
  SPHEREx planes are then resampled, and one alert per galaxy says so.
- With several cubes on different grids, the first cube's grid is used, and
  one alert names the planes that are resampled.

Before 0.18, SWarp chose the grid itself (`CENTER_TYPE ALL`, `PIXELSCALE_TYPE
MAX`). It could shift SPHEREx by up to 0.5 output pixel, and the check only
warned. Spec7DT still checks every homogenized SPHEREx band after
registration, and alerts if the grid or the pixel values changed when they
should not have.

The field of a cube is not always 293 px. A final `trim_size` larger than the
registered field is reduced to the largest size that fits every band, with an
alert.
