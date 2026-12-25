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
| `SPXWINGR`, `SPXWINGF`, `SPXWINGE`, `SPXWINGX` | PLQVER 6.2 wing budget for the plane's detector: radius `WINGR` [px], wing light within it `WINGF` (= `EXTBIAS`), its uncertainty `WINGE`, and the upper end of the light beyond it `WINGX` (fractions); recorded only, **not applied** |
| `SPXEXTBA` | Product `EXTBAPP` (EXTBIAS applied by the producer); `F` when missing |
| `SPXPRJF` | Fraction of valid pixels with the `PSF_MASK` `PARTIAL_REJECTION` bit |
| `SPXLAMEF`, `SPXLAMSP` | Median and P1–P99 spread of the per-pixel effective wavelength [µm] |

The product provenance (`image_set.product_metadata[galaxy]["SPHEREx"][band].provenance`)
also records `plane_quality_version` (integer tuple, e.g. `(6, 1)`),
`projection_version`, `sys_components` (`{PLANE, DICHROIC, PSF, CAL}`, `None`
when absent), `sys_correlation` (parsed `SYSCORR`), `noise_corr_method`,
`noise_corr_version`, `sys_correlation_problems`, `extbias_fraction`,
`extbias_applied`, `wing` (`radius_px`, `fraction`, `error`, `beyond`),
`partial_rejection_fraction`, `mask_partial_rejection`, `errscale`,
`errscale_source`, `errscale_applied`, `negative_holes` (`{"cores",
"fraction"}` or `None`) and `epsf_stamp`.

**EXTBIAS and PSF wings.** `EXTBIAS` (and the PLQVER 6.2 `WINGF<d>`) is the
light of bright stars at 3.3–12 px outside the producer's ePSF normalisation,
plus, in D4–D6, 1–2.6 % inside 3.3 px. It biases extended surface brightness
only if the gain is tied to ePSF-forced fluxes, which is not confirmed (producer
Q14). The producer does not apply it (`EXTBAPP = F`), and there is no separate
systematic for extended emission. Spec7DT records the per-detector values and
neither corrects them nor turns them into an error term. No radial wing profile
is shipped, so the PSF model stays the Gaussian core.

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
