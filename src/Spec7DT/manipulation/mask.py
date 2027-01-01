import hashlib
import json
import math
import numpy as np
import pandas as pd
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

from astropy import units as u
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.time import Time
from astropy.wcs import WCS
from photutils.segmentation import detect_sources
from photutils.background import Background2D, MedianBackground, LocalBackground, MMMBackground
from photutils.detection import DAOStarFinder
from astropy.stats import sigma_clipped_stats
from photutils.psf import PSFPhotometry, MoffatPSF
from photutils.aperture import CircularAperture, aperture_photometry
from scipy.ndimage import binary_dilation, find_objects
from scipy.ndimage import label as label_regions

from ..noise.calibration import normalize_band, normalize_observatory
from ..utils.utility import useful_functions
from ..utils.reporting import emit_alert, emit_detail

# ``gaia_mask`` strings that select the default contamination mask.
_CONTAMINATION_NAMES = ("auto", "contamination")
# Bands of one galaxy share a grid when their corner and centre pixels agree this well.
_GRID_TOLERANCE_PIXELS = 0.05
# Observatories with more bands than this are coadded in groups of about _BANDS_PER_GROUP.
_MAX_SINGLE_BANDS = 6
_MAX_BAND_GROUPS = 6
_BANDS_PER_GROUP = 8
# Fewest sky pixels for a local sky level and noise.
_MIN_SKY_PIXELS = 32
# Step [pixel] of the stellar radial profiles.
_PROFILE_STEP = 0.25
# Star fit window: radius in PSF FWHM, and at least this many pixels. Galaxy light is
# smooth (a quadratic) on this scale only; with a plane, or a wider window, the curvature
# of an exponential disk looks like a star of several per cent of the disk brightness.
_FIT_RADIUS_FWHM = 3.2
_FIT_RADIUS_MIN_PIXELS = 6.0
# A star masked to this radius [PSF FWHM] or more is measured again with the background of
# an annulus outside it: its halo fills the fit window.
_BRIGHT_RADIUS_FWHM = 2.2
_BRIGHT_PASSES = 6
_ANNULUS_GALAXY_ALLOWANCE = 0.2
# S/N of the astrometry and largest RUWE that confirm a star on the galaxy nucleus.
_NUCLEUS_SIGMA = 5.0
_NUCLEUS_RUWE_MAX = 2.0
# Settings that do not change a mask.
_REPORT_SETTINGS = ("debug", "debug_plot", "warn")


@dataclass(frozen=True)
class StarMaskConfig:
    """Foreground-star and artifact mask of ``execute_pipeline(gaia_mask=...)`` (0.19).

    A confirmed foreground star is masked out to the radius where its light falls below
    ``sqrt((stat_sigma sigma_stat)^2 + (contamination_tolerance I_gal)^2)``; a star that
    is never above it is left alone. The radius is the largest over representative bands
    and the same mask is applied to every band of the galaxy.

    query / catalog / local_catalog: Gaia archive query, or a catalogue (table or path)
        used when the query is off or fails.
    radius_policy: ``'contamination'``, or ``'legacy'`` for the radii of 0.18.
    band_consistent: one mask per galaxy (needs all bands on one grid; otherwise each
        band is masked on its own, with an alert).
    contamination_tolerance: largest allowed ratio of star to galaxy light.
    stat_sigma: starlight below this many statistical errors is not masked.
    detect_sigma: a star must be detected at this S/N in a band to be masked there.
    parallax_sigma / pm_sigma: significance that confirms a foreground star. Only a
        positive parallax counts.
    ruwe_max: reject sources with a larger Gaia RUWE (poor astrometry), unless they are
        brighter than ``no_astrometry_gmag_max`` (``None``: no limit).
    nucleus_protection_fwhm: within this many PSF FWHM of the galaxy centre a star needs
        5 sigma astrometry and RUWE <= 2, with an alert (0: no protection).
    saturation_level: pixels at or above this flux, in the unit of the images at the mask
        step, do not enter the star fit; a saturated core is always masked. A number, or a
        mapping by ``'OBS'`` or ``'OBS/BAND'``.
    require_astrometric_foreground: reject sources without a significant motion or parallax.
    no_astrometry_gmag_max: sources without astrometry count as stars up to this G
        magnitude (``None``: never).
    gmag_max: ignore fainter Gaia sources (``None``: no limit).
    min_radius_fwhm / max_radius_fraction / max_radius_arcsec: bounds of the mask radius
        (PSF FWHM, fraction of the shorter image side, arcsec).
    psf_moffat_beta: Moffat exponent of the PSF wings beyond (or without) a PSF stamp.
    segmentation_mask: also mask other sources (background galaxies, artifacts) above
        ``segmentation_threshold_sigma`` with at least ``segmentation_npixels`` pixels
        (``'auto'``: ``segmentation_npixels_psf_scale`` PSF core areas, 4 or more),
        widened by ``segmentation_psf_margin_fwhm``.
    protect_galaxy_segmentation / segmentation_protection_scale: keep sources inside the
        galaxy ellipse out of that segmentation mask.
    mask_max_wavelength_angstrom: bands redder than this do not set star radii.
    """

    query: bool = True
    catalog: Any = None
    local_catalog: Any = None
    radius_policy: Literal["contamination", "legacy"] = "contamination"
    band_consistent: bool = True
    contamination_tolerance: float = 0.03
    stat_sigma: float = 2.0
    detect_sigma: float = 3.0
    parallax_sigma: float = 3.0
    pm_sigma: float = 3.0
    ruwe_max: float | None = None
    nucleus_protection_fwhm: float = 1.0
    require_astrometric_foreground: bool = True
    no_astrometry_gmag_max: float | None = 13.5
    gmag_max: float | None = None
    min_radius_fwhm: float = 0.5
    max_radius_fraction: float = 0.25
    max_radius_arcsec: float | None = 120.0
    psf_moffat_beta: float = 3.0
    saturation_level: float | Mapping[str, float] | None = None
    segmentation_mask: bool = True
    segmentation_threshold_sigma: float = 5.0
    segmentation_npixels: int | Literal["auto"] = "auto"
    segmentation_npixels_psf_scale: float = 1.0
    segmentation_psf_margin_fwhm: float = 0.75
    protect_galaxy_segmentation: bool = True
    segmentation_protection_scale: float = 1.0
    error_fill: float = 999.0
    query_radius_margin: float = 1.05
    gaia_row_limit: int = -1
    mask_max_wavelength_angstrom: float | None = None
    fallback_fwhm_arcsec: float | None = None
    debug: bool = False
    debug_plot: bool = False
    warn: bool = True

    def __post_init__(self):
        _validate_contamination_settings(self.to_dict())

    def to_dict(self):
        """Settings as the plain dict ``gaia_mask`` also accepts (catalogues not copied)."""
        return {item.name: getattr(self, item.name) for item in fields(self)}


def _validate_contamination_settings(config):
    """Check the settings of :class:`StarMaskConfig` in a (complete) mapping."""
    if config["radius_policy"] not in {"contamination", "legacy"}:
        raise ValueError("radius_policy must be 'contamination' or 'legacy'.")

    def check(name, value, minimum, strict=False):
        number = math.nan if isinstance(value, (bool, np.bool_)) else float(value)
        if not math.isfinite(number) or number < minimum or (strict and number == minimum):
            bound = f"{'above' if strict else 'at least'} {minimum:g}"
            raise ValueError(f"{name} must be a finite number {bound}, got {value!r}.")

    def number(name, minimum, *, strict=False, optional=False):
        if config[name] is not None or not optional:
            check(name, config[name], minimum, strict)

    number("contamination_tolerance", 0.0)
    for name in ("parallax_sigma", "pm_sigma", "min_radius_fwhm", "segmentation_psf_margin_fwhm",
                 "nucleus_protection_fwhm", "segmentation_protection_scale",
                 "query_radius_margin"):
        number(name, 0.0)
    for name in ("stat_sigma", "detect_sigma", "max_radius_fraction",
                 "segmentation_threshold_sigma", "segmentation_npixels_psf_scale", "error_fill"):
        number(name, 0.0, strict=True)
    for name in ("max_radius_arcsec", "fallback_fwhm_arcsec", "mask_max_wavelength_angstrom",
                 "ruwe_max"):
        number(name, 0.0, strict=True, optional=True)
    number("psf_moffat_beta", 1.0, strict=True)
    for name in ("no_astrometry_gmag_max", "gmag_max"):
        number(name, -math.inf, optional=True)
    number("gaia_row_limit", -1.0)
    levels = config["saturation_level"]
    if isinstance(levels, Mapping):
        for key, value in levels.items():
            if not (isinstance(key, str) and key.strip()):
                raise ValueError(f"saturation_level has an invalid key {key!r}.")
            if value is not None:
                check(f"saturation_level[{key!r}]", value, 0.0, strict=True)
    else:
        number("saturation_level", 0.0, strict=True, optional=True)
    _validate_segmentation_npixels(config["segmentation_npixels"])


def _validate_segmentation_npixels(value):
    if isinstance(value, str) and value.strip().casefold() == "auto":
        return
    if isinstance(value, (bool, np.bool_)) or isinstance(value, str) or int(value) != value or value < 1:
        raise ValueError(f"segmentation_npixels must be 'auto' or a positive integer, got {value!r}.")


class Masking:
    _MANUAL_MASK_COLUMNS = ("_RAJ2000", "_DEJ2000", "radius", "matched_galaxy")
    _RA_COLUMNS = ("_RAJ2000", "RA_ICRS", "RAJ2000", "RA", "ra", "ra_deg")
    _DEC_COLUMNS = ("_DEJ2000", "DE_ICRS", "DEJ2000", "DEC", "dec", "dec_deg")
    _GMAG_COLUMNS = ("Gmag", "phot_g_mean_mag")
    _PLX_COLUMNS = ("Plx", "plx", "parallax")
    _E_PLX_COLUMNS = ("e_Plx", "e_plx", "parallax_error")
    _PM_COLUMNS = ("PM", "pm")
    _E_PM_COLUMNS = ("e_PM", "pm_error")
    _PMRA_COLUMNS = ("pmRA", "pmra")
    _E_PMRA_COLUMNS = ("e_pmRA", "pmra_error")
    _PMDEC_COLUMNS = ("pmDE", "pmdec")
    _E_PMDEC_COLUMNS = ("e_pmDE", "pmdec_error")
    _QSO_COLUMNS = ("QSO", "qso", "in_qso_candidates")
    _GAL_COLUMNS = ("Gal", "gal", "in_galaxy_candidates")
    _RUWE_COLUMNS = ("RUWE", "ruwe")
    _BP_RP_COLUMNS = ("BP-RP", "bp_rp")
    _SOURCE_ID_COLUMNS = ("source_id", "SOURCE_ID", "Source")
    _REF_EPOCH_COLUMNS = ("ref_epoch", "REF_EPOCH", "Epoch")

    def __init__(self):
        pass
    
    @classmethod
    def adapt_mask(cls, image_data, header, error_data, galaxy_name, observatory, band, image_set,
                   manual, gaia_mask=None, metadata_resolver=None):
        gaia_config = cls._gaia_config(gaia_mask)
        debug_plot = gaia_config is not None and gaia_config.get("debug_plot", False)
        debug_sources = {"masked": [], "rejected": []} if debug_plot else None
        reference = None
        if gaia_config is not None:
            reference = cls.prepare_gaia_reference(
                image_data=image_data,
                header=header,
                error_data=error_data,
                galaxy_name=galaxy_name,
                observatory=observatory,
                band=band,
                image_set=image_set,
                gaia_mask=gaia_config,
                metadata_resolver=metadata_resolver,
            )
        reference_sources = cls.reference_sources_for_target(
            image_set,
            galaxy_name,
            observatory,
            band,
            gaia_config,
            reference,
        )
        try:
            fwhm_arcsec = cls._target_psf_fwhm_arcsec(image_set, galaxy_name, gaia_config)
        except ValueError as exc:
            warnings.warn(
                f"Skipping masking for {galaxy_name}/{observatory}/{band}: {exc}",
                RuntimeWarning,
            )
            return
        pixel_scale = useful_functions.get_pixel_scale(header)
        if not np.isfinite(pixel_scale) or pixel_scale <= 0:
            raise ValueError(
                f"Invalid pixel scale for {galaxy_name}/{observatory}/{band}: {pixel_scale}"
            )
        if manual is not None:
            try:
                WCS(header)
            except Exception as exc:
                target = f"{galaxy_name}/{observatory}/{band}"
                raise ValueError(
                    f"Could not construct WCS for manual mask target {target}: {exc}"
                ) from exc
        fwhm = fwhm_arcsec / pixel_scale  # in pixel

        unified = None
        if cls._uses_unified_mask(gaia_config):
            unified = cls.unified_mask_for_band(
                image_set,
                galaxy_name,
                observatory,
                band,
                gaia_config,
                fwhm_arcsec,
                manual=manual,
                metadata_resolver=metadata_resolver,
                reference=reference,
            )
        if unified is not None:
            mask_image = unified["mask"]
            masked_image = np.where(mask_image, np.nan, image_data)
            # The mask is the same for every band of the galaxy: plot it once.
            debug_plot = debug_plot and unified["applied"] == {(observatory, band)}
            debug_sources = unified["debug_sources"]
        else:
            psf_profile = None
            if gaia_config is not None and gaia_config.get("radius_policy") == "contamination":
                psf_profile = cls.target_psf_profile(
                    image_set, galaxy_name, pixel_scale, fwhm, gaia_config
                )
            mask_image, masked_image, _ = cls.make_mask(
                cls,
                image_data,
                header,
                galaxy_name,
                fwhm,
                manual,
                gaia_mask=cls._band_settings(gaia_config, observatory, band),
                metadata_resolver=metadata_resolver,
                debug_sources=debug_sources,
                reference_sources=reference_sources,
                observatory=observatory,
                band=band,
                error=error_data,
                psf_profile=psf_profile,
            )
        if debug_plot:
            cls.plot_mask_debug(mask_image, masked_image, debug_sources)

        error_fill = gaia_config.get("error_fill", 999.0) if gaia_config is not None else 999.0
        masked_err = np.where(mask_image, error_fill, error_data)
        
        image_set.update_data(masked_image, galaxy_name, observatory, band)
        image_set.update_error(masked_err, galaxy_name, observatory, band)

    @classmethod
    def _target_psf_fwhm_arcsec(cls, image_set, galaxy_name, gaia_config=None):
        from ..reduction.PSF import PointSpreadFunction

        fallback = None if gaia_config is None else gaia_config.get("fallback_fwhm_arcsec")
        safe_values = []
        for bands in getattr(image_set, "psf_match", {}).get(galaxy_name, {}).values():
            for result in bands.values():
                try:
                    value = float(result.target_psf.fwhm_arcsec)
                except (AttributeError, TypeError, ValueError):
                    continue
                if np.isfinite(value) and value > 0:
                    safe_values.append(value)
        if safe_values:
            return float(np.nanmax(safe_values))
        try:
            return PointSpreadFunction.target_fwhm(image_set, galaxy_name)
        except ValueError as exc:
            if fallback is not None:
                return float(fallback)
            raise ValueError("No valid PSF FWHM values are available for masking.") from exc

    @classmethod
    def prepare_gaia_reference(cls, image_data, header, error_data, galaxy_name, observatory,
                               band, image_set, gaia_mask=None, metadata_resolver=None):
        gaia_config = cls._gaia_config(gaia_mask)
        if gaia_config is None:
            return None

        mode = gaia_config.get("reference_detection_mode", "auto")
        if mode not in {"auto", "off", "required"}:
            raise ValueError("reference_detection_mode must be 'auto', 'off', or 'required'.")

        cache = getattr(image_set, "_gaia_mask_reference_cache", None)
        if cache is None:
            cache = {}
            setattr(image_set, "_gaia_mask_reference_cache", cache)
        signature = cls._config_signature(gaia_config)
        cached = cache.get(galaxy_name)
        # A reference without a signature is of an older checkpoint of this run.
        if galaxy_name in cache and (
            not isinstance(cached, dict) or cached.get("config_signature", signature) == signature
        ):
            return cached

        if cls._uses_unified_mask(gaia_config) and mode != "required":
            # The Gaia stars are evaluated once on the registered common-PSF grid
            # (adapt_mask), not on the large mosaics before registration.
            result = {
                "status": "deferred_band_consistent",
                "reason": "band-consistent contamination mask runs on registered common-PSF grid",
                "mask_sources": None,
                "config_signature": signature,
            }
            cache[galaxy_name] = result
            return result

        if mode == "off":
            result = {"status": "legacy", "reason": "reference detection disabled",
                      "config_signature": signature}
            cache[galaxy_name] = result
            return result

        try:
            result = cls.build_gaia_reference(
                image_set,
                galaxy_name,
                gaia_config,
                metadata_resolver=metadata_resolver,
            )
        except Exception as exc:
            if mode == "required":
                raise
            result = {"status": "legacy", "reason": str(exc)}

        if result.get("status") != "ready" and mode == "required":
            raise ValueError(f"Could not prepare required GAIA mask reference: {result.get('reason')}")

        result["config_signature"] = signature
        cache[galaxy_name] = result
        if result.get("status") != "ready":
            if gaia_config.get("warn", True):
                warnings.warn(
                    "Could not prepare optical GAIA mask reference; using legacy per-band "
                    f"masking: {result.get('reason', 'unknown reason')}"
                )
            return result

        cls.report_reference_debug(result, gaia_config)
        if gaia_config.get("debug_plot", False):
            cls.plot_reference_debug(result)
        return result

    @staticmethod
    def _config_signature(gaia_config, *extra):
        """Digest of the settings that change a mask; the same after a checkpoint."""
        def plain(value):
            if isinstance(value, Mapping):
                return {str(key): plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple, set)):
                return [plain(item) for item in value]
            if isinstance(value, np.generic):
                return value.item()
            to_pandas = getattr(value, "to_pandas", None)
            if callable(to_pandas):
                value = to_pandas()
            if isinstance(value, pd.DataFrame):
                return value.to_csv()
            if value is None or isinstance(value, (bool, int, float, str)):
                return value
            return str(value)

        settings = {
            key: plain(value) for key, value in (gaia_config or {}).items()
            if key not in _REPORT_SETTINGS
        }
        text = json.dumps([settings, [plain(item) for item in extra]], sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _saturation_level(gaia_config, observatory, band):
        """Saturation level of one band, or ``None``."""
        levels = (gaia_config or {}).get("saturation_level")
        if not isinstance(levels, Mapping):
            return levels
        canonical = normalize_observatory(observatory).casefold()
        names = {str(band).strip().casefold(), normalize_band(observatory, band).casefold()}
        general = None
        for key, value in levels.items():
            text = str(key).strip()
            if normalize_observatory(text).casefold() == canonical:
                general = value
                continue
            for separator in ("/", "."):
                name, found, item = text.partition(separator)
                if (found and normalize_observatory(name).casefold() == canonical
                        and item.strip().casefold() in names):
                    return value
        return general

    @classmethod
    def _band_settings(cls, gaia_config, observatory, band):
        """Settings with the saturation level of one band."""
        if gaia_config is None or not isinstance(gaia_config.get("saturation_level"), Mapping):
            return gaia_config
        return {**gaia_config,
                "saturation_level": cls._saturation_level(gaia_config, observatory, band)}

    @classmethod
    def build_gaia_reference(cls, image_set, galaxy_name, gaia_config, metadata_resolver=None):
        candidates = cls.reference_candidates(image_set, galaxy_name, gaia_config)
        if not candidates:
            return {"status": "legacy", "reason": "no optical image with a known wavelength"}

        sky_region = cls.reference_sky_region(candidates, gaia_config)
        first = candidates[0]
        catalog = cls.load_gaia_catalog(
            cls,
            first["image"],
            first["header"],
            gaia_config,
            sky_region=sky_region,
        )
        sources = cls.normalize_gaia_catalog(cls, catalog)
        if not sources:
            return {"status": "legacy", "reason": "no usable GAIA catalog sources"}

        requested_target = gaia_config.get("reference_target")
        evaluated = {}
        if requested_target is not None:
            selected_candidate = cls.find_requested_reference(candidates, requested_target)
            selected = cls.evaluate_reference_candidate(selected_candidate, sources, gaia_config)
            evaluated[selected_candidate["key"]] = selected
            selection_reason = "explicit reference target"
        else:
            minimum_matches = max(1, int(gaia_config.get("reference_min_matches", 3)))
            eligible = []
            for candidate in candidates:
                if not candidate["error_valid"]:
                    continue
                try:
                    evaluation = cls.evaluate_reference_candidate(candidate, sources, gaia_config)
                except Exception as exc:
                    if gaia_config.get("debug", False):
                        warnings.warn(
                            f"Could not evaluate GAIA reference candidate {candidate['key']}: {exc}",
                            UserWarning,
                        )
                    continue
                evaluated[candidate["key"]] = evaluation
                if evaluation["match_count"] >= minimum_matches and np.isfinite(evaluation["snr_score"]):
                    eligible.append(evaluation)

            if eligible:
                fallback_wave = float(gaia_config.get("reference_fallback_angstrom", 6000.0))
                selected = max(
                    eligible,
                    key=lambda item: (
                        item["snr_score"],
                        item["match_count"],
                        -abs(item["candidate"]["wavelength"] - fallback_wave),
                    ),
                )
                selection_reason = "highest matched-star S/N"
            else:
                fallback_wave = float(gaia_config.get("reference_fallback_angstrom", 6000.0))
                selected_candidate = min(
                    candidates,
                    key=lambda item: abs(item["wavelength"] - fallback_wave),
                )
                selected = evaluated.get(selected_candidate["key"])
                if selected is None:
                    selected = cls.evaluate_reference_candidate(selected_candidate, sources, gaia_config)
                    evaluated[selected_candidate["key"]] = selected
                selection_reason = "closest wavelength fallback"

        matched_records = cls.add_reference_radii(selected, gaia_config)
        matched_indices = {record["gaia_index"] for record in matched_records}
        fallback_records = cls.unmatched_gaia_records(
            sources,
            matched_indices,
            selected["candidate"]["header"],
            gaia_config,
        )
        summaries = []
        for evaluation in evaluated.values():
            summaries.append({
                "observatory": evaluation["candidate"]["observatory"],
                "band": evaluation["candidate"]["band"],
                "wavelength": evaluation["candidate"]["wavelength"],
                "error_valid": evaluation["candidate"]["error_valid"],
                "detections": len(evaluation["detections"]),
                "matches": evaluation["match_count"],
                "snr_score": evaluation["snr_score"],
            })

        candidate = selected["candidate"]
        return {
            "status": "ready",
            "reason": selection_reason,
            "galaxy": galaxy_name,
            "observatory": candidate["observatory"],
            "band": candidate["band"],
            "wavelength": candidate["wavelength"],
            "snr_score": selected["snr_score"],
            "match_radius_arcsec": selected["match_radius_arcsec"],
            "catalog_rows": cls.catalog_length(cls, catalog),
            "normalized_sources": len(sources),
            "candidate_summaries": summaries,
            "detections": selected["detections"],
            "matched_sources": matched_records,
            "fallback_sources": fallback_records,
            "mask_sources": matched_records + fallback_records,
            "reference_image": candidate["image"],
            "reference_header": candidate["header"],
        }

    @classmethod
    def reference_candidates(cls, image_set, galaxy_name, gaia_config):
        galaxy_data = getattr(image_set, "data", {}).get(galaxy_name, {})
        optical_range = gaia_config.get("reference_optical_range_angstrom", (3500.0, 10000.0))
        try:
            wave_min, wave_max = map(float, optical_range)
        except Exception as exc:
            raise ValueError("reference_optical_range_angstrom must contain two values") from exc
        requested_target = gaia_config.get("reference_target")
        requested_key = tuple(requested_target) if requested_target is not None else None

        candidates = []
        for obs, bands in galaxy_data.items():
            for candidate_band, image in bands.items():
                key = (obs, candidate_band)
                try:
                    curve = image_set.filter_inst.get_filter(name=candidate_band, facility=obs)
                    wavelength = float(curve.pivot_wavelength)
                except Exception:
                    if requested_key != key:
                        continue
                    wavelength = float(gaia_config.get("reference_fallback_angstrom", 6000.0))
                if requested_key != key and not (wave_min <= wavelength <= wave_max):
                    continue

                header = image_set.header[galaxy_name][obs][candidate_band]
                error = getattr(image_set, "error", {}).get(galaxy_name, {}).get(obs, {}).get(candidate_band)
                error_valid, error_fraction = cls.valid_reference_error(image, error, gaia_config)
                psf_arcsec = cls.reference_psf_fwhm(image_set, galaxy_name, obs, candidate_band, gaia_config)
                candidates.append({
                    "key": key,
                    "observatory": obs,
                    "band": candidate_band,
                    "wavelength": wavelength,
                    "image": np.asarray(image),
                    "header": header,
                    "error": None if error is None else np.asarray(error),
                    "error_valid": error_valid,
                    "error_fraction": error_fraction,
                    "psf_arcsec": psf_arcsec,
                })
        return candidates

    @staticmethod
    def find_requested_reference(candidates, requested_target):
        try:
            target = tuple(requested_target)
        except Exception as exc:
            raise ValueError("reference_target must be (observatory, band)") from exc
        if len(target) != 2:
            raise ValueError("reference_target must be (observatory, band)")
        for candidate in candidates:
            if candidate["key"] == target:
                return candidate
        raise ValueError(f"Requested reference image is unavailable: {target}")

    @staticmethod
    def valid_reference_error(image, error, gaia_config):
        if error is None or np.shape(error) != np.shape(image):
            return False, 0.0
        image = np.asarray(image)
        error = np.asarray(error)
        science_valid = np.isfinite(image) & (image != 0)
        science_count = int(np.sum(science_valid))
        if science_count == 0:
            return False, 0.0
        error_valid = science_valid & np.isfinite(error) & (error > 0)
        fraction = float(np.sum(error_valid) / science_count)
        minimum = float(gaia_config.get("reference_min_error_fraction", 0.5))
        return fraction >= minimum, fraction

    @classmethod
    def reference_psf_fwhm(cls, image_set, galaxy, observatory, band, gaia_config):
        try:
            value = float(
                image_set.psf_match[galaxy][observatory][band].target_psf.fwhm_arcsec
            )
            if np.isfinite(value) and value > 0:
                return value
        except Exception:
            pass
        try:
            value = float(image_set.psf[galaxy][observatory][band])
            if np.isfinite(value) and value > 0:
                return value
        except Exception:
            pass
        fallback = gaia_config.get("fallback_fwhm_arcsec")
        if fallback is not None and np.isfinite(float(fallback)) and float(fallback) > 0:
            return float(fallback)
        values = useful_functions.extract_values_recursive(getattr(image_set, "psf", {}), galaxy)
        numeric = []
        for value in values:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value) and value > 0:
                numeric.append(value)
        if numeric:
            return float(np.nanmedian(numeric))
        raise ValueError(f"No valid PSF is available for {galaxy}/{observatory}/{band}")

    @classmethod
    def reference_sky_region(cls, candidates, gaia_config):
        corners = []
        for candidate in candidates:
            image = candidate["image"]
            ny, nx = image.shape
            pixels = np.array([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], dtype=float)
            sky = WCS(candidate["header"]).pixel_to_world(pixels[:, 0], pixels[:, 1])
            sky = sky if isinstance(sky, SkyCoord) else SkyCoord(sky)
            corners.append(sky.icrs)
        all_sky = SkyCoord(
            ra=np.concatenate([coord.ra.deg for coord in corners]) * u.deg,
            dec=np.concatenate([coord.dec.deg for coord in corners]) * u.deg,
            frame="icrs",
        )
        cartesian = all_sky.cartesian
        center = SkyCoord(
            x=np.mean(cartesian.x),
            y=np.mean(cartesian.y),
            z=np.mean(cartesian.z),
            representation_type="cartesian",
            frame="icrs",
        )
        margin = float(gaia_config.get("query_radius_margin", 1.05))
        radius = np.nanmax(center.separation(all_sky)) * margin
        return center, radius

    @classmethod
    def evaluate_reference_candidate(cls, candidate, sources, gaia_config):
        image = np.asarray(candidate["image"], dtype=float)
        coverage_mask = ~np.isfinite(image) | (image == 0)
        finite = image[~coverage_mask]
        if finite.size == 0:
            raise ValueError(f"Reference image has no finite coverage: {candidate['key']}")

        try:
            ny, nx = image.shape
            box_size = (max(3, min(ny, ny // 4)), max(3, min(nx, nx // 4)))
            background = Background2D(
                image,
                box_size=box_size,
                filter_size=(3, 3),
                coverage_mask=coverage_mask,
                fill_value=0.0,
                bkg_estimator=MedianBackground(),
                exclude_percentile=50.0,
            )
            background_map = np.asarray(background.background, dtype=float)
            background_rms = np.asarray(background.background_rms, dtype=float)
        except Exception:
            _, median, std = sigma_clipped_stats(finite, sigma=3.0)
            if not np.isfinite(std) or std <= 0:
                std = np.nanstd(finite)
            std = std if np.isfinite(std) and std > 0 else np.finfo(float).eps
            background_map = np.full_like(image, median, dtype=float)
            background_rms = np.full_like(image, std, dtype=float)

        positive_rms = background_rms[np.isfinite(background_rms) & (background_rms > 0)]
        rms_fallback = np.nanmedian(positive_rms) if positive_rms.size else np.nanstd(finite)
        if not np.isfinite(rms_fallback) or rms_fallback <= 0:
            rms_fallback = np.finfo(float).eps
        background_rms = np.where(
            np.isfinite(background_rms) & (background_rms > 0),
            background_rms,
            rms_fallback,
        )
        if candidate["error_valid"]:
            error = np.asarray(candidate["error"], dtype=float)
            error = np.where(np.isfinite(error) & (error > 0), error, background_rms)
            noise = np.maximum(error, background_rms)
        else:
            noise = background_rms

        signal = image - background_map
        snr_image = np.divide(signal, noise, out=np.zeros_like(signal), where=noise > 0)
        snr_image[coverage_mask | ~np.isfinite(snr_image)] = 0.0
        pixel_scale = useful_functions.get_pixel_scale(candidate["header"])
        fwhm_pix = max(1.0, float(candidate["psf_arcsec"]) / pixel_scale)
        finder = DAOStarFinder(
            fwhm=fwhm_pix,
            threshold=float(gaia_config.get("detection_sigma", 5.0)),
        )
        try:
            table = finder(snr_image, mask=coverage_mask)
        except Exception as exc:
            if gaia_config.get("debug", False):
                warnings.warn(
                    f"Reference source detection failed for {candidate['key']}: {exc}",
                    UserWarning,
                )
            table = None

        detections = []
        if table is not None:
            positions = np.array(
                [(float(row["xcentroid"]), float(row["ycentroid"])) for row in table],
                dtype=float,
            )
            if positions.size:
                aperture = CircularAperture(positions, r=max(1.0, 1.5 * fwhm_pix))
                photometry = aperture_photometry(
                    signal,
                    aperture,
                    error=noise,
                    mask=coverage_mask,
                )
                wcs = WCS(candidate["header"])
                sky = wcs.pixel_to_world(positions[:, 0], positions[:, 1])
                sky = sky if isinstance(sky, SkyCoord) else SkyCoord(sky)
                for index, (x, y) in enumerate(positions):
                    flux = float(photometry["aperture_sum"][index])
                    flux_error = float(photometry["aperture_sum_err"][index])
                    snr = flux / flux_error if np.isfinite(flux_error) and flux_error > 0 else np.nan
                    detections.append({
                        "x": x,
                        "y": y,
                        "ra": float(sky[index].icrs.ra.deg),
                        "dec": float(sky[index].icrs.dec.deg),
                        "snr": float(snr),
                    })

        matches, match_radius = cls.match_reference_sources(
            detections,
            sources,
            candidate["header"],
            candidate["psf_arcsec"],
            gaia_config,
        )
        matched_snr = np.array([record["snr"] for record in matches], dtype=float)
        matched_snr = matched_snr[np.isfinite(matched_snr) & (matched_snr > 0)]
        score = float(np.nanmedian(matched_snr)) if matched_snr.size else np.nan
        return {
            "candidate": candidate,
            "detections": detections,
            "matches": matches,
            "match_count": len(matches),
            "snr_score": score,
            "match_radius_arcsec": match_radius,
        }

    @classmethod
    def match_reference_sources(cls, detections, sources, header, psf_arcsec, gaia_config):
        configured_radius = gaia_config.get("crossmatch_radius_arcsec")
        if configured_radius is None:
            match_radius = float(np.clip(max(1.0, 0.5 * float(psf_arcsec)), 1.0, 3.0))
        else:
            match_radius = float(configured_radius)
        if match_radius <= 0:
            raise ValueError("crossmatch_radius_arcsec must be positive")
        if not detections or not sources:
            return [], match_radius

        usable_indices = [
            index for index, source in enumerate(sources)
            if cls.is_gaia_foreground_candidate(cls, source, gaia_config)
        ]
        if not usable_indices:
            return [], match_radius
        detection_sky = SkyCoord(
            ra=[item["ra"] for item in detections] * u.deg,
            dec=[item["dec"] for item in detections] * u.deg,
            frame="icrs",
        )
        propagated = [cls.source_skycoord(source=sources[index], header=header) for index in usable_indices]
        gaia_sky = SkyCoord(
            ra=[coord.icrs.ra.deg for coord in propagated] * u.deg,
            dec=[coord.icrs.dec.deg for coord in propagated] * u.deg,
            frame="icrs",
        )
        det_indices, local_gaia_indices, separations, _ = search_around_sky(
            detection_sky,
            gaia_sky,
            match_radius * u.arcsec,
        )
        order = np.argsort(separations.to_value(u.arcsec))
        used_detections = set()
        used_gaia = set()
        matches = []
        for pair_index in order:
            detection_index = int(det_indices[pair_index])
            gaia_index = usable_indices[int(local_gaia_indices[pair_index])]
            if detection_index in used_detections or gaia_index in used_gaia:
                continue
            used_detections.add(detection_index)
            used_gaia.add(gaia_index)
            detection = detections[detection_index]
            matches.append({
                "kind": "matched",
                "gaia_index": gaia_index,
                "source": sources[gaia_index],
                "x": detection["x"],
                "y": detection["y"],
                "ra": detection["ra"],
                "dec": detection["dec"],
                "snr": detection["snr"],
                "separation_arcsec": float(separations[pair_index].to_value(u.arcsec)),
            })
        return matches, match_radius

    @classmethod
    def source_skycoord(cls, source, header=None):
        coord = SkyCoord(ra=float(source["ra"]) * u.deg, dec=float(source["dec"]) * u.deg, frame="icrs")
        ref_epoch = source.get("ref_epoch", np.nan)
        pmra = source.get("pmra", np.nan)
        pmdec = source.get("pmdec", np.nan)
        target_time = cls.header_observation_time(header)
        if target_time is None or not all(np.isfinite(value) for value in (ref_epoch, pmra, pmdec)):
            return coord
        try:
            moving = SkyCoord(
                ra=float(source["ra"]) * u.deg,
                dec=float(source["dec"]) * u.deg,
                pm_ra_cosdec=float(pmra) * u.mas / u.yr,
                pm_dec=float(pmdec) * u.mas / u.yr,
                obstime=Time(float(ref_epoch), format="jyear"),
                frame="icrs",
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return moving.apply_space_motion(new_obstime=target_time).icrs
        except Exception:
            return coord

    @staticmethod
    def header_observation_time(header):
        if header is None:
            return None
        for key, kwargs in (("DATE-OBS", {}), ("MJD-OBS", {"format": "mjd"})):
            value = header.get(key)
            if value is None:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return Time(value, **kwargs)
            except Exception:
                continue
        return None

    @classmethod
    def add_reference_radii(cls, evaluation, gaia_config):
        records = [record.copy() for record in evaluation["matches"]]
        if not records:
            return records
        candidate = evaluation["candidate"]
        gaia_config = cls._band_settings(
            gaia_config, candidate.get("observatory"), candidate.get("band")
        )
        positions = np.array([(record["x"], record["y"]) for record in records], dtype=float)
        pixel_scale = useful_functions.get_pixel_scale(candidate["header"])
        fwhm_pix = max(1.0, float(candidate["psf_arcsec"]) / pixel_scale)
        for index, record in enumerate(records):
            nearest = np.inf
            if len(positions) > 1:
                distances = np.hypot(positions[:, 0] - record["x"], positions[:, 1] - record["y"])
                distances[index] = np.inf
                nearest = np.nanmin(distances)
            radius = cls.estimate_gaia_mask_radius(
                cls,
                candidate["image"],
                record["x"],
                record["y"],
                fwhm_pix,
                nearest,
                pixel_scale,
                gaia_config,
                radius_mode="standard",
            )
            if radius is None or radius <= 0:
                radius = max(1.0, fwhm_pix * gaia_config.get("min_radius_fwhm", 1.0))
            record["reference_radius_arcsec"] = float(radius * pixel_scale)
        return records

    @classmethod
    def unmatched_gaia_records(cls, sources, matched_indices, header, gaia_config):
        policy = gaia_config.get("unmatched_gaia_policy", "significant_or_bright")
        if policy not in {"foreground", "significant_or_bright", "matched_only", "all"}:
            raise ValueError(
                "unmatched_gaia_policy must be 'foreground', 'significant_or_bright', "
                "'matched_only', or 'all'."
            )
        if policy == "matched_only":
            return []

        records = []
        for index, source in enumerate(sources):
            if index in matched_indices:
                continue
            if cls.flag_true(cls, source.get("qso")) or cls.flag_true(cls, source.get("gal")):
                continue
            if cls.fainter_than_gmag_max(source, gaia_config):
                continue
            if policy == "foreground":
                if not cls.is_gaia_foreground_candidate(cls, source, gaia_config):
                    continue
            elif policy != "all" and not cls.is_strong_gaia_fallback(source, gaia_config):
                continue
            coord = cls.source_skycoord(source, header=header)
            records.append({
                "kind": "gaia_fallback",
                "gaia_index": index,
                "source": source,
                "ra": float(coord.ra.deg),
                "dec": float(coord.dec.deg),
                "reference_radius_arcsec": None,
            })
        return records

    @classmethod
    def is_strong_gaia_fallback(cls, source, gaia_config):
        plx = source.get("plx", np.nan)
        e_plx = source.get("e_plx", np.nan)
        if np.isfinite(plx) and np.isfinite(e_plx) and e_plx > 0:
            if abs(plx / e_plx) >= gaia_config.get("parallax_sigma", 3.0):
                return True
        pm_significance = cls.proper_motion_significance(cls, source)
        if np.isfinite(pm_significance) and pm_significance >= gaia_config.get("pm_sigma", 3.0):
            return True
        gmag = source.get("gmag", np.nan)
        gmag_limit = gaia_config.get("unmatched_gaia_gmag_max", 15.0)
        return gmag_limit is not None and np.isfinite(gmag) and gmag <= float(gmag_limit)

    @classmethod
    def reference_sources_for_target(cls, image_set, galaxy, observatory, band, gaia_config, reference):
        if gaia_config is None:
            return None
        maximum_wavelength = gaia_config.get("mask_max_wavelength_angstrom")
        if maximum_wavelength is not None:
            try:
                curve = image_set.filter_inst.get_filter(name=band, facility=observatory)
                if float(curve.pivot_wavelength) > float(maximum_wavelength):
                    return []
            except Exception:
                if gaia_config.get("warn", True):
                    warnings.warn(
                        f"Could not resolve wavelength for {observatory}.{band}; applying GAIA mask."
                    )
        if reference is None or reference.get("status") != "ready":
            return None
        return reference.get("mask_sources", [])

    @staticmethod
    def report_reference_debug(reference, gaia_config):
        if not gaia_config.get("debug", False):
            return
        score = reference.get("snr_score")
        score_text = "nan" if score is None or not np.isfinite(score) else f"{score:.3g}"
        candidate_scores = []
        for item in reference.get("candidate_summaries", []):
            candidate_score = item.get("snr_score")
            candidate_score = (
                "nan" if candidate_score is None or not np.isfinite(candidate_score)
                else f"{candidate_score:.3g}"
            )
            candidate_scores.append(
                f"{item.get('observatory')}.{item.get('band')}:"
                f"snr={candidate_score}/matches={item.get('matches')}"
            )
        warnings.warn(
            "GAIA reference debug: "
            f"reference={reference.get('observatory')}.{reference.get('band')}, "
            f"wavelength={reference.get('wavelength'):.1f}A, reason={reference.get('reason')}, "
            f"snr={score_text}, detections={len(reference.get('detections', []))}, "
            f"matched={len(reference.get('matched_sources', []))}, "
            f"gaia_fallback={len(reference.get('fallback_sources', []))}, "
            f"candidates=[{'; '.join(candidate_scores)}]",
            UserWarning,
        )

    @staticmethod
    def plot_reference_debug(reference):
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
        ax.imshow(reference["reference_image"], origin="lower", cmap="bone")
        detections = reference.get("detections", [])
        if detections:
            ax.scatter(
                [item["x"] for item in detections],
                [item["y"] for item in detections],
                s=12,
                facecolors="none",
                edgecolors="gray",
                label="Detected",
            )
        matches = reference.get("matched_sources", [])
        if matches:
            ax.scatter(
                [item["x"] for item in matches],
                [item["y"] for item in matches],
                marker="+",
                color="lime",
                label="GAIA matched",
            )
        fallback_positions = []
        wcs = WCS(reference["reference_header"])
        ny, nx = reference["reference_image"].shape
        for item in reference.get("fallback_sources", []):
            x, y = wcs.all_world2pix(item["ra"], item["dec"], 0)
            if np.isfinite(x) and np.isfinite(y) and 0 <= x < nx and 0 <= y < ny:
                fallback_positions.append((x, y))
        if fallback_positions:
            positions = np.asarray(fallback_positions)
            ax.scatter(
                positions[:, 0],
                positions[:, 1],
                marker="x",
                color="orange",
                label="GAIA-only fallback",
            )
        if detections or matches or fallback_positions:
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        ax.set_title(
            f"GAIA reference: {reference['observatory']}.{reference['band']} "
            f"({reference['wavelength'] / 10.0:.0f} nm)"
        )
        plt.show()

    @staticmethod
    def plot_mask_debug(mask_image, masked_image, debug_sources):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        masked_sources = debug_sources.get("masked", [])
        rejected_sources = debug_sources.get("rejected", [])
        for plot_image, title in ((mask_image, "Mask image"), (masked_image, "Masked image")):
            _, ax = plt.subplots()
            ax.imshow(plot_image, origin="lower", cmap="bone")

            for index, (x, y, radius) in enumerate(masked_sources):
                ax.add_patch(Circle(
                    (x, y),
                    radius,
                    fill=False,
                    edgecolor="lime",
                    linewidth=1.2,
                    label="Masked radius" if index == 0 else None,
                ))
            if masked_sources:
                positions = np.asarray([(x, y) for x, y, _ in masked_sources])
                ax.scatter(
                    positions[:, 0],
                    positions[:, 1],
                    marker="+",
                    color="lime",
                    linewidths=1.2,
                    label="Masked center",
                )
            if rejected_sources:
                positions = np.asarray(rejected_sources)
                ax.scatter(
                    positions[:, 0],
                    positions[:, 1],
                    marker="x",
                    color="red",
                    linewidths=1.2,
                    label="Rejected center",
                )

            if masked_sources or rejected_sources:
                ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
            ax.set_title(title)
            plt.show()
    
    
    def make_mask(self, image, header, galaxy, psf_fwhm, manual, gaia_mask=None,
                  metadata_resolver=None, debug_sources=None, reference_sources=None,
                  observatory=None, band=None, error=None, psf_profile=None):
        gaia_mask = self._mask_settings(gaia_mask)
        mask, masked, sky = self.py2dmask(
            self,
            image,
            header,
            galaxy,
            psf_fwhm,
            mask_config=gaia_mask,
            metadata_resolver=metadata_resolver,
        )
        segmentation_mask = np.asarray(mask, dtype=bool)
        masks = [segmentation_mask]
        component_counts = {"segmentation": int(np.sum(segmentation_mask))}
        
        if manual is not None:
            manual_mask = self.manual_mask(
                self,
                image,
                header,
                psf_fwhm,
                manual,
                galaxy,
                observatory=observatory,
                band=band,
            )
            masks.append(manual_mask)
            component_counts["manual"] = int(np.sum(manual_mask))
        else:
            component_counts["manual"] = 0

        gaia_source_mask = self.gaia_source_mask(
            self,
            image,
            header,
            psf_fwhm,
            gaia_mask,
            debug_sources=debug_sources,
            reference_sources=reference_sources,
            error=error,
            psf_profile=psf_profile,
            position=(
                None if gaia_mask is None
                else self._galaxy_position(galaxy, header, image.shape, metadata_resolver)
            ),
            galaxy=galaxy,
            observatory=observatory,
            band=band,
        )
        if gaia_source_mask is not None:
            masks.append(gaia_source_mask)
            component_counts["gaia"] = int(np.sum(gaia_source_mask))
        else:
            component_counts["gaia"] = 0

        combined_mask = np.logical_or.reduce(masks)
        component_counts["combined"] = int(np.sum(combined_mask))
        self.report_mask_component_debug(self, gaia_mask, component_counts)
        masked = np.where(combined_mask, np.nan, image)
            
        return combined_mask, masked, sky
    
    
    @classmethod
    def prepare_manual_mask(cls, manual):
        if manual is None:
            return None
        if not isinstance(manual, pd.DataFrame):
            raise TypeError(
                "manual_mask must be a pandas.DataFrame or None. The legacy "
                "{'coord': ..., 'radius': ...} format is no longer supported; pass a "
                "DataFrame with _RAJ2000, _DEJ2000, radius, and matched_galaxy columns."
            )

        missing = [column for column in cls._MANUAL_MASK_COLUMNS if column not in manual.columns]
        if missing:
            expected = ", ".join(cls._MANUAL_MASK_COLUMNS)
            raise ValueError(
                f"manual_mask is missing required columns: {', '.join(missing)}. "
                f"Expected columns: {expected}."
            )

        prepared = manual.copy(deep=True)
        ra = pd.to_numeric(prepared["_RAJ2000"], errors="coerce").astype(float)
        dec = pd.to_numeric(prepared["_DEJ2000"], errors="coerce").astype(float)
        radius = pd.to_numeric(prepared["radius"], errors="coerce").astype(float)
        galaxy = prepared["matched_galaxy"].astype("string").str.strip()

        finite_coordinates = np.isfinite(ra.to_numpy()) & np.isfinite(dec.to_numpy())
        coordinate_range = (
            finite_coordinates
            & ra.between(0.0, 360.0, inclusive="left").to_numpy()
            & dec.between(-90.0, 90.0, inclusive="both").to_numpy()
        )
        valid_radius = np.isfinite(radius.to_numpy()) & (radius.to_numpy() > 0)
        valid_galaxy = (
            galaxy.notna().to_numpy(dtype=bool)
            & galaxy.ne("").fillna(False).to_numpy(dtype=bool, na_value=False)
        )
        valid = coordinate_range & valid_radius & valid_galaxy

        invalid_count = int(np.sum(~valid))
        if invalid_count:
            nonfinite_coordinates = int(np.sum(~finite_coordinates))
            out_of_range_coordinates = int(np.sum(finite_coordinates & ~coordinate_range))
            invalid_radius = int(np.sum(~valid_radius))
            invalid_galaxy = int(np.sum(~valid_galaxy))
            warnings.warn(
                "Manual mask catalog: skipped "
                f"{invalid_count} invalid row(s) "
                f"(nonfinite_coordinates={nonfinite_coordinates}, "
                f"out_of_range_coordinates={out_of_range_coordinates}, "
                f"invalid_radius={invalid_radius}, invalid_galaxy={invalid_galaxy}).",
                RuntimeWarning,
                stacklevel=2,
            )

        prepared["_RAJ2000"] = ra
        prepared["_DEJ2000"] = dec
        prepared["radius"] = radius
        prepared["matched_galaxy"] = galaxy
        prepared = prepared.loc[valid].copy()
        return prepared

    @staticmethod
    def normalize_manual_galaxy_name(value):
        if value is None or pd.isna(value):
            return None
        normalized = str(value).strip().casefold()
        return normalized or None

    @classmethod
    def manual_sources_for_galaxy(cls, manual, galaxy):
        prepared = cls.prepare_manual_mask(manual)
        galaxy_key = cls.normalize_manual_galaxy_name(galaxy)
        if galaxy_key is None or prepared.empty:
            return prepared.iloc[0:0]

        source_keys = prepared["matched_galaxy"].str.casefold()
        return prepared.loc[source_keys == galaxy_key]

    def manual_mask(self, image, header, psf_fwhm, manual, galaxy, observatory=None, band=None):
        del psf_fwhm  # Manual aperture radii are supplied directly in arcsec.
        sources = self.manual_sources_for_galaxy(manual, galaxy)
        mask = np.zeros(np.shape(image), dtype=bool)
        if sources.empty:
            return mask

        target = "/".join(
            str(value) for value in (galaxy, observatory, band) if value is not None
        )
        try:
            wcs = WCS(header)
        except Exception as exc:
            raise ValueError(f"Could not construct WCS for manual mask target {target}: {exc}") from exc

        pixel_scale = useful_functions.get_pixel_scale(header)
        if not np.isfinite(pixel_scale) or pixel_scale <= 0:
            raise ValueError(
                f"Invalid pixel scale for manual mask target {target}: {pixel_scale}"
            )

        height, width = np.shape(image)
        invalid_projection = 0
        outside_image = 0
        applied = 0

        source_values = sources[["_RAJ2000", "_DEJ2000", "radius"]]
        for ra, dec, radius_arcsec in source_values.itertuples(index=False, name=None):
            radius_pix = float(radius_arcsec) / pixel_scale
            try:
                x, y = wcs.all_world2pix(ra, dec, 0)
            except Exception:
                invalid_projection += 1
                continue

            if not np.all(np.isfinite([x, y, radius_pix])) or radius_pix <= 0:
                invalid_projection += 1
                continue
            if (
                x + radius_pix < 0
                or x - radius_pix >= width
                or y + radius_pix < 0
                or y - radius_pix >= height
            ):
                outside_image += 1
                continue

            aperture_image = CircularAperture(
                positions=(x, y),
                r=radius_pix,
            ).to_mask().to_image(shape=np.shape(image))
            if aperture_image is None:
                outside_image += 1
                continue
            mask |= aperture_image > 0
            applied += 1

        if invalid_projection or outside_image:
            emit_alert(
                f"Manual mask selected={len(sources)}, applied={applied}, "
                f"invalid_projection={invalid_projection}, outside_image={outside_image}.",
                context=target,
                dedupe_key="mask.manual.partially_applied",
            )

        return mask

    def gaia_source_mask(self, image, header, psf_fwhm, gaia_config, debug_sources=None,
                         reference_sources=None, error=None, psf_profile=None, position=None,
                         galaxy=None, observatory=None, band=None):
        """Mask of the Gaia foreground stars of one image.

        ``error`` (statistical error map) and ``psf_profile`` (``P(r)``, r in pixels) are
        used by ``radius_policy='contamination'`` only. ``position`` is the pixel
        ``(x, y)`` of ``galaxy``.
        """
        gaia_config = self._mask_settings(gaia_config)
        if gaia_config is None:
            return None

        masked_sources = None if debug_sources is None else debug_sources.setdefault("masked", [])
        rejected_sources = None if debug_sources is None else debug_sources.setdefault("rejected", [])
        using_reference = reference_sources is not None
        if using_reference:
            catalog = None
            sources = reference_sources
        else:
            catalog = self.load_gaia_catalog(self, image, header, gaia_config)
            sources = self.normalize_gaia_catalog(self, catalog)
        debug_stats = {
            "queried_rows": len(sources) if using_reference else self.catalog_length(self, catalog),
            "normalized_sources": len(sources),
            "reference_sources": int(using_reference),
            "image_candidates": 0,
            "foreground_rejected": 0,
            "disk_protected_skips": 0,
            "radius_failures": 0,
            "fallback_masks": 0,
            "masked_sources": 0,
        }
        if not sources:
            if not using_reference:
                warnings.warn("No source queried from GAIA.", UserWarning)
            self.report_gaia_debug(self, gaia_config, debug_stats)
            return np.zeros_like(image, dtype=bool)

        wcs = WCS(header)
        candidates = []
        ny, nx = image.shape
        if using_reference:
            pixel_scale = useful_functions.get_pixel_scale(header)
            contamination = gaia_config.get("radius_policy") == "contamination"
            for record in sources:
                source = record.get("source", {}).copy()
                confirm = contamination or record.get("kind") == "matched"
                is_foreground = not confirm or self.is_gaia_foreground_candidate(
                    self, source, gaia_config
                )
                try:
                    if record.get("kind") == "matched":
                        coord = SkyCoord(
                            ra=float(record["ra"]) * u.deg,
                            dec=float(record["dec"]) * u.deg,
                            frame="icrs",
                        )
                    else:
                        coord = self.source_skycoord(source, header=header)
                    x, y = wcs.all_world2pix(coord.ra.deg, coord.dec.deg, 0)
                except Exception:
                    continue
                if not is_foreground:
                    debug_stats["foreground_rejected"] += 1
                    if (
                        rejected_sources is not None
                        and np.isfinite(x) and np.isfinite(y)
                        and (0 <= x < nx) and (0 <= y < ny)
                    ):
                        rejected_sources.append((float(x), float(y)))
                    continue
                if contamination and np.isfinite(x) and np.isfinite(y):
                    # Stars just outside the image still have wings in it.
                    source["x"] = float(x)
                    source["y"] = float(y)
                    candidates.append(source)
                elif np.isfinite(x) and np.isfinite(y) and (0 <= x < nx) and (0 <= y < ny):
                    source["x"] = float(x)
                    source["y"] = float(y)
                    source["reference_kind"] = record.get("kind")
                    reference_radius = record.get("reference_radius_arcsec")
                    source["reference_radius_pix"] = (
                        None if reference_radius is None else float(reference_radius) / pixel_scale
                    )
                    candidates.append(source)
        else:
            for source in sources:
                is_foreground = self.is_gaia_foreground_candidate(self, source, gaia_config)
                if not is_foreground:
                    debug_stats["foreground_rejected"] += 1
                    if rejected_sources is None:
                        continue
                try:
                    if gaia_config.get("radius_policy") == "contamination":
                        coord = self.source_skycoord(source, header=header)
                        x, y = wcs.all_world2pix(coord.ra.deg, coord.dec.deg, 0)
                    else:
                        x, y = wcs.all_world2pix(source["ra"], source["dec"], 0)
                except Exception:
                    continue
                if not np.isfinite(x) or not np.isfinite(y):
                    continue
                inside = (0 <= x < nx) and (0 <= y < ny)
                if inside or (is_foreground and gaia_config.get("radius_policy") == "contamination"):
                    source = source.copy()
                    source["x"] = float(x)
                    source["y"] = float(y)
                    if is_foreground:
                        candidates.append(source)
                    else:
                        rejected_sources.append((source["x"], source["y"]))

        debug_stats["image_candidates"] = len(candidates)
        if not candidates:
            self.report_gaia_debug(self, gaia_config, debug_stats)
            return np.zeros_like(image, dtype=bool)

        if gaia_config.get("radius_policy") == "contamination":
            candidates = self._guard_nucleus(
                candidates, position, psf_fwhm, gaia_config, galaxy, rejected_sources
            )
            combined_mask = self.single_band_contamination_mask(
                image, header, psf_fwhm, candidates, gaia_config, error=error,
                psf_profile=psf_profile, debug_stats=debug_stats,
                masked_sources=masked_sources, rejected_sources=rejected_sources,
                position=position, observatory=observatory, band=band,
            )
            self.report_gaia_debug(self, gaia_config, debug_stats)
            return combined_mask

        positions = np.array([(source["x"], source["y"]) for source in candidates], dtype=float)
        combined_mask = np.zeros_like(image, dtype=bool)
        pixel_scale = useful_functions.get_pixel_scale(header)
        galaxy_disk = self.galaxy_disk_geometry(self, image, gaia_config, position=position)
        for index, source in enumerate(candidates):
            nearest = np.inf
            if len(positions) > 1:
                distances = np.hypot(positions[:, 0] - source["x"], positions[:, 1] - source["y"])
                distances[index] = np.inf
                nearest = np.nanmin(distances)

            radius_mode = "standard"
            inside_disk = self.inside_galaxy_disk(self, source["x"], source["y"], galaxy_disk)
            if inside_disk:
                if not gaia_config.get("mask_bright_stars_on_disk", True):
                    debug_stats["disk_protected_skips"] += 1
                    if rejected_sources is not None:
                        rejected_sources.append((source["x"], source["y"]))
                    continue
                if not self.is_bright_star_on_disk(self, image, source["x"], source["y"], psf_fwhm, gaia_config):
                    debug_stats["disk_protected_skips"] += 1
                    if rejected_sources is not None:
                        rejected_sources.append((source["x"], source["y"]))
                    continue
                radius_mode = gaia_config.get("on_disk_radius_mode", "minimal")

            radius = self.estimate_gaia_mask_radius(
                self,
                image,
                source["x"],
                source["y"],
                psf_fwhm,
                nearest,
                pixel_scale,
                gaia_config,
                radius_mode=radius_mode,
            )
            reference_radius = source.get("reference_radius_pix")
            if reference_radius is not None and np.isfinite(reference_radius) and reference_radius > 0:
                min_radius, max_radius = self.gaia_radius_bounds(
                    self,
                    image,
                    source["x"],
                    source["y"],
                    psf_fwhm,
                    nearest,
                    pixel_scale,
                    gaia_config,
                    radius_mode=radius_mode,
                )
                if max_radius > 0:
                    reference_radius = min(max(float(reference_radius), min_radius), max_radius)
                    radius = reference_radius if radius is None else max(float(radius), reference_radius)
            if radius is None or radius <= 0:
                debug_stats["radius_failures"] += 1
                if inside_disk or not gaia_config.get("mask_all_gaia_outside_disk", True):
                    if rejected_sources is not None:
                        rejected_sources.append((source["x"], source["y"]))
                    continue
                radius = self.gaia_fallback_mask_radius(
                    self,
                    image,
                    source["x"],
                    source["y"],
                    psf_fwhm,
                    nearest,
                    gaia_config,
                )
                if radius is None or radius <= 0:
                    if rejected_sources is not None:
                        rejected_sources.append((source["x"], source["y"]))
                    continue
                debug_stats["fallback_masks"] += 1

            aperture_mask = CircularAperture((source["x"], source["y"]), r=radius).to_mask().to_image(shape=image.shape)
            if aperture_mask is None:
                if rejected_sources is not None:
                    rejected_sources.append((source["x"], source["y"]))
                continue
            combined_mask |= aperture_mask > 0
            debug_stats["masked_sources"] += 1
            if masked_sources is not None:
                masked_sources.append((source["x"], source["y"], float(radius)))

        self.report_gaia_debug(self, gaia_config, debug_stats)
        return combined_mask

    @classmethod
    def _gaia_config(cls, gaia_mask):
        if gaia_mask is None or gaia_mask is False:
            return None

        if isinstance(gaia_mask, str) and gaia_mask.strip().casefold() in _CONTAMINATION_NAMES:
            gaia_mask = StarMaskConfig()
        if isinstance(gaia_mask, StarMaskConfig):
            gaia_mask = gaia_mask.to_dict()

        config = {
            "query": True,
            "catalog": None,
            "local_catalog": None,
            "n_sigma": 2.0,
            "min_radius_fwhm": 1.0,
            "parallax_sigma": 3.0,
            "pm_sigma": 3.0,
            "require_astrometric_foreground": True,
            "error_fill": 999.0,
            "max_radius_fraction": 0.15,
            "bright_sigma": 50.0,
            "saturation_level": None,
            "ruwe_max": None,
            "nucleus_protection_fwhm": 0.0,
            "protect_galaxy_disk": True,
            "disk_protection_scale": 1.0,
            "mask_bright_stars_on_disk": True,
            "on_disk_bright_sigma": 20.0,
            "on_disk_radius_mode": "minimal",
            "on_disk_max_radius_fwhm": 3.0,
            "on_disk_max_radius_arcsec": None,
            "on_disk_n_sigma": 2.0,
            "on_disk_floor_consecutive": 2,
            "on_disk_bright_radius_boost": 1.5,
            "protect_galaxy_segmentation": True,
            "segmentation_protection_scale": 1.0,
            "query_radius_margin": 0.3,
            "gaia_row_limit": -1,
            "mask_all_gaia_outside_disk": True,
            "outside_disk_fallback_radius_fwhm": 1.0,
            "reference_detection_mode": "auto",
            "reference_target": None,
            "reference_optical_range_angstrom": (3500.0, 10000.0),
            "reference_fallback_angstrom": 6000.0,
            "reference_min_matches": 3,
            "reference_min_error_fraction": 0.5,
            "detection_sigma": 5.0,
            "crossmatch_radius_arcsec": None,
            "unmatched_gaia_policy": "significant_or_bright",
            "unmatched_gaia_gmag_max": 15.0,
            "no_astrometry_gmag_max": 13.5,
            "gmag_max": None,
            "radius_policy": "legacy",
            "band_consistent": False,
            "segmentation_mask": True,
            "segmentation_threshold_sigma": 5.0,
            "segmentation_npixels": 30,
            "segmentation_npixels_psf_scale": 1.0,
            "segmentation_psf_margin_fwhm": 0.0,
            "mask_max_wavelength_angstrom": None,
            "debug": False,
            "debug_plot": False,
            "warn": True,
        }

        if isinstance(gaia_mask, dict):
            policy = gaia_mask.get("radius_policy", "legacy")
            if policy not in {"contamination", "legacy"}:
                raise ValueError("radius_policy must be 'contamination' or 'legacy'.")
            if policy == "contamination":
                # Everything the dict leaves out follows StarMaskConfig.
                config.update(StarMaskConfig().to_dict(), unmatched_gaia_policy="foreground")
            config.update(gaia_mask)
            if policy == "contamination":
                _validate_contamination_settings(config)
            else:
                _validate_segmentation_npixels(config["segmentation_npixels"])
        elif gaia_mask is not True:
            config["local_catalog"] = gaia_mask

        mode = config.get("reference_detection_mode")
        if mode not in {"auto", "off", "required"}:
            raise ValueError("reference_detection_mode must be 'auto', 'off', or 'required'.")
        error_fraction = float(config.get("reference_min_error_fraction", 0.5))
        if not 0.0 <= error_fraction <= 1.0:
            raise ValueError("reference_min_error_fraction must be between 0 and 1.")
        if int(config.get("reference_min_matches", 3)) < 1:
            raise ValueError("reference_min_matches must be at least 1.")
        if float(config.get("detection_sigma", 5.0)) <= 0:
            raise ValueError("detection_sigma must be positive.")
        match_radius = config.get("crossmatch_radius_arcsec")
        if match_radius is not None and float(match_radius) <= 0:
            raise ValueError("crossmatch_radius_arcsec must be positive.")
        maximum_wavelength = config.get("mask_max_wavelength_angstrom")
        if maximum_wavelength is not None and float(maximum_wavelength) <= 0:
            raise ValueError("mask_max_wavelength_angstrom must be positive.")

        return config

    @classmethod
    def _mask_settings(cls, value):
        """``value`` itself for legacy dicts (used as given), else normalized settings."""
        if value is None or (
            isinstance(value, dict) and value.get("radius_policy", "legacy") == "legacy"
        ):
            return value
        return cls._gaia_config(value)

    @staticmethod
    def _uses_unified_mask(gaia_config):
        """One contamination mask for all bands of a galaxy."""
        return (
            gaia_config is not None
            and gaia_config.get("radius_policy") == "contamination"
            and bool(gaia_config.get("band_consistent", False))
        )

    def load_gaia_catalog(self, image, header, gaia_config, sky_region=None):
        catalog = None
        if gaia_config.get("query", True):
            try:
                if sky_region is None:
                    catalog = self.query_gaia_catalog(self, image, header, gaia_config)
                else:
                    catalog = self.query_gaia_catalog(
                        self,
                        image,
                        header,
                        gaia_config,
                        sky_region=sky_region,
                    )
            except Exception as exc:
                if gaia_config.get("warn", True):
                    warnings.warn(f"GAIA query failed; falling back to local catalog if available: {exc}")
            if self.catalog_length(self, catalog) > 0:
                return catalog

        local_catalog = None
        for key in ("local_catalog", "catalog", "path", "filepath"):
            if gaia_config.get(key) is not None:
                local_catalog = gaia_config.get(key)
                break
        if local_catalog is None:
            return None

        try:
            return self.read_gaia_catalog(self, local_catalog)
        except Exception as exc:
            if gaia_config.get("warn", True):
                warnings.warn(f"Could not read local GAIA catalog; GAIA masking disabled: {exc}")
            return None

    def query_gaia_catalog(self, image, header, gaia_config, sky_region=None):
        center, radius = sky_region or self.image_sky_region(self, image, header, gaia_config)
        from astroquery.gaia import Gaia

        row_limit = gaia_config.get("gaia_row_limit", -1)
        original_row_limit = getattr(Gaia, "ROW_LIMIT", None)
        if row_limit is not None:
            Gaia.ROW_LIMIT = row_limit
        try:
            job = Gaia.cone_search_async(center, radius=radius)
            return job.get_results()
        finally:
            if row_limit is not None:
                Gaia.ROW_LIMIT = original_row_limit

    def image_sky_region(self, image, header, gaia_config=None):
        wcs = WCS(header)
        ny, nx = image.shape
        center = wcs.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0)
        if not isinstance(center, SkyCoord):
            center = SkyCoord(center)

        corners = np.array(
            [
                [0, 0],
                [nx - 1, 0],
                [0, ny - 1],
                [nx - 1, ny - 1],
            ],
            dtype=float,
        )
        corner_sky = wcs.pixel_to_world(corners[:, 0], corners[:, 1])
        margin = 1.05 if gaia_config is None else gaia_config.get("query_radius_margin", 1.05)
        radius = np.nanmax(center.separation(corner_sky)) * float(margin)
        if not np.isfinite(radius.to_value(u.deg)) or radius <= 0 * u.deg:
            radius = (
                max(image.shape)
                * useful_functions.get_pixel_scale(header)
                / 3600.0
                * float(margin)
            ) * u.deg
        return center, radius

    def read_gaia_catalog(self, catalog):
        if isinstance(catalog, (str, Path)):
            import pandas as pd

            path = Path(catalog).expanduser()
            try:
                return pd.read_csv(path, sep=None, engine="python", keep_default_na=False)
            except Exception:
                return pd.read_csv(path, sep=r"\s+", engine="python", keep_default_na=False)
        return catalog

    def catalog_length(self, catalog):
        if catalog is None:
            return 0
        try:
            return len(catalog)
        except Exception:
            return 0

    def normalize_gaia_catalog(self, catalog):
        if self.catalog_length(self, catalog) == 0:
            return []

        try:
            import pandas as pd

            if isinstance(catalog, pd.DataFrame):
                dataframe = catalog
            elif hasattr(catalog, "to_pandas"):
                dataframe = catalog.to_pandas()
            elif isinstance(catalog, dict):
                dataframe = pd.DataFrame(catalog)
            else:
                dataframe = pd.DataFrame(catalog)
        except Exception:
            return []

        column_lookup = {str(column).lower(): column for column in dataframe.columns}
        source_id_col = None
        for candidate in self._SOURCE_ID_COLUMNS:
            if candidate.lower() in column_lookup:
                source_id_col = column_lookup[candidate.lower()]
                break
        source_id_series = dataframe[source_id_col] if source_id_col is not None else None
        sources = []
        for catalog_index, (_, row) in enumerate(dataframe.iterrows()):
            ra = self.row_value(self, row, column_lookup, self._RA_COLUMNS)
            dec = self.row_value(self, row, column_lookup, self._DEC_COLUMNS)
            ra = self.to_float(self, ra)
            dec = self.to_float(self, dec)
            if not np.isfinite(ra) or not np.isfinite(dec):
                continue

            raw_source_id = (
                source_id_series.iloc[catalog_index]
                if source_id_series is not None
                else self.row_value(self, row, column_lookup, self._SOURCE_ID_COLUMNS)
            )
            if isinstance(raw_source_id, np.generic):
                raw_source_id = raw_source_id.item()

            sources.append(
                {
                    "catalog_index": catalog_index,
                    "source_id": raw_source_id,
                    "ref_epoch": self.to_float(
                        self,
                        self.row_value(self, row, column_lookup, self._REF_EPOCH_COLUMNS),
                    ),
                    "ra": ra,
                    "dec": dec,
                    "gmag": self.to_float(self, self.row_value(self, row, column_lookup, self._GMAG_COLUMNS)),
                    "bp_rp": self.to_float(self, self.row_value(self, row, column_lookup, self._BP_RP_COLUMNS)),
                    "plx": self.to_float(self, self.row_value(self, row, column_lookup, self._PLX_COLUMNS)),
                    "e_plx": self.to_float(self, self.row_value(self, row, column_lookup, self._E_PLX_COLUMNS)),
                    "pm": self.to_float(self, self.row_value(self, row, column_lookup, self._PM_COLUMNS)),
                    "e_pm": self.to_float(self, self.row_value(self, row, column_lookup, self._E_PM_COLUMNS)),
                    "pmra": self.to_float(self, self.row_value(self, row, column_lookup, self._PMRA_COLUMNS)),
                    "e_pmra": self.to_float(self, self.row_value(self, row, column_lookup, self._E_PMRA_COLUMNS)),
                    "pmdec": self.to_float(self, self.row_value(self, row, column_lookup, self._PMDEC_COLUMNS)),
                    "e_pmdec": self.to_float(self, self.row_value(self, row, column_lookup, self._E_PMDEC_COLUMNS)),
                    "qso": self.row_value(self, row, column_lookup, self._QSO_COLUMNS),
                    "gal": self.row_value(self, row, column_lookup, self._GAL_COLUMNS),
                    "ruwe": self.to_float(self, self.row_value(self, row, column_lookup, self._RUWE_COLUMNS)),
                }
            )
        return sources

    def row_value(self, row, column_lookup, candidates):
        for candidate in candidates:
            column = column_lookup.get(candidate.lower())
            if column is not None:
                return row[column]
        return None

    def to_float(self, value):
        if value is None:
            return np.nan
        try:
            if isinstance(value, str) and not value.strip():
                return np.nan
            return float(value)
        except Exception:
            return np.nan

    @classmethod
    def fainter_than_gmag_max(cls, source, gaia_config):
        limit = gaia_config.get("gmag_max")
        gmag = source.get("gmag", np.nan)
        return limit is not None and bool(np.isfinite(gmag)) and gmag > float(limit)

    def is_gaia_foreground_candidate(self, source, gaia_config):
        """Whether a Gaia source is a confirmed Milky Way star.

        It needs a significant positive parallax or a proper motion. Sources without measured
        astrometry (2-parameter solutions) count only when bright
        (``no_astrometry_gmag_max``): faint ones are mostly HII regions, clusters and
        nuclei of nearby galaxies.
        """
        if self.flag_true(self, source.get("qso")) or self.flag_true(self, source.get("gal")):
            return False
        if self.fainter_than_gmag_max(source, gaia_config):
            return False

        limit = gaia_config.get("no_astrometry_gmag_max", 13.5)
        gmag = source.get("gmag", np.nan)
        bright = limit is not None and bool(np.isfinite(gmag) and gmag <= float(limit))
        ruwe, ruwe_max = source.get("ruwe", np.nan), gaia_config.get("ruwe_max")
        if ruwe_max is not None and np.isfinite(ruwe) and ruwe > float(ruwe_max) and not bright:
            return False

        # A significant negative parallax is a spurious solution (nuclei, clusters), not a star.
        plx_sig = self.parallax_significance(source)
        has_plx = bool(np.isfinite(plx_sig))
        if has_plx and plx_sig >= float(gaia_config.get("parallax_sigma", 3.0)):
            return True

        pm_sig = self.proper_motion_significance(self, source)
        has_pm = bool(np.isfinite(pm_sig))
        if has_pm and pm_sig >= float(gaia_config.get("pm_sigma", 3.0)):
            return True

        if not gaia_config.get("require_astrometric_foreground", True):
            return True
        return bright and not (has_plx or has_pm)

    @staticmethod
    def parallax_significance(source):
        """Signed ``parallax / error``, NaN when not measured."""
        plx, e_plx = source.get("plx", np.nan), source.get("e_plx", np.nan)
        if np.isfinite(plx) and np.isfinite(e_plx) and e_plx > 0:
            return float(plx / e_plx)
        return np.nan

    @classmethod
    def _guard_nucleus(cls, candidates, position, psf_fwhm, gaia_config, galaxy, rejected=None):
        """Candidates without weakly confirmed stars on the galaxy nucleus.

        Gaia solutions of nuclei and central clusters can have spurious astrometry, and a
        wrong star there masks the nucleus in every band. Stars that stay are marked
        ``nucleus``.
        """
        reach = float(gaia_config.get("nucleus_protection_fwhm") or 0.0) * float(psf_fwhm)
        if position is None or reach <= 0:
            return candidates
        parallax = max(_NUCLEUS_SIGMA, float(gaia_config.get("parallax_sigma", 3.0)))
        motion = max(_NUCLEUS_SIGMA, float(gaia_config.get("pm_sigma", 3.0)))
        kept = []
        for source in candidates:
            if math.hypot(source["x"] - position[0], source["y"] - position[1]) > reach:
                kept.append(source)
                continue
            ruwe = source.get("ruwe", np.nan)
            strong = (
                cls.parallax_significance(source) >= parallax
                or cls.proper_motion_significance(cls, source) >= motion
            ) and not (np.isfinite(ruwe) and ruwe > _NUCLEUS_RUWE_MAX)
            if strong:
                kept.append({**source, "nucleus": str(galaxy)})
                continue
            if rejected is not None:
                rejected.append((source["x"], source["y"]))
            emit_alert(
                f"{cls._source_label(source)} is on the galaxy nucleus and its astrometry is "
                f"not clear enough for a star (needs {_NUCLEUS_SIGMA:g} sigma and RUWE <= "
                f"{_NUCLEUS_RUWE_MAX:g}); it is not masked. Use a manual mask if it is a star",
                context=str(galaxy),
                dedupe_key=("mask-nucleus-skipped", str(galaxy), str(source.get("source_id"))),
            )
        return kept

    @staticmethod
    def _source_label(source):
        name = source.get("source_id")
        name = "a Gaia source" if name is None else f"Gaia source {name}"
        gmag = source.get("gmag", np.nan)
        return f"{name} (G={gmag:.1f})" if gmag is not None and np.isfinite(gmag) else name

    def proper_motion_significance(self, source):
        pm = source.get("pm", np.nan)
        e_pm = source.get("e_pm", np.nan)
        if np.isfinite(pm) and np.isfinite(e_pm) and e_pm > 0:
            return abs(pm / e_pm)

        pmra = source.get("pmra", np.nan)
        e_pmra = source.get("e_pmra", np.nan)
        pmdec = source.get("pmdec", np.nan)
        e_pmdec = source.get("e_pmdec", np.nan)
        components = []
        if np.isfinite(pmra) and np.isfinite(e_pmra) and e_pmra > 0:
            components.append((pmra / e_pmra) ** 2)
        if np.isfinite(pmdec) and np.isfinite(e_pmdec) and e_pmdec > 0:
            components.append((pmdec / e_pmdec) ** 2)
        if not components:
            return np.nan
        return np.sqrt(np.sum(components))

    def flag_true(self, value):
        if value is None:
            return False
        if isinstance(value, str):
            stripped = value.strip().lower()
            if stripped in {"", "nan", "none", "null", "--"}:
                return False
            return stripped in {"1", "true", "t", "yes", "y"}
        try:
            if not np.isfinite(value):
                return False
        except (TypeError, ValueError):
            pass
        try:
            return bool(int(value))
        except Exception:
            return bool(value)

    def report_gaia_debug(self, gaia_config, debug_stats):
        if not gaia_config.get("debug", False):
            return

        summary = ", ".join(f"{key}={value}" for key, value in debug_stats.items())
        warnings.warn(f"GAIA mask debug: {summary}", UserWarning)

    def report_mask_component_debug(self, mask_config, component_counts):
        if mask_config is None or not mask_config.get("debug", False):
            return

        summary = ", ".join(f"{key}={value}" for key, value in component_counts.items())
        warnings.warn(f"Mask component debug: {summary}", UserWarning)

    def galaxy_disk_geometry(self, image, gaia_config, position=None):
        if not gaia_config.get("protect_galaxy_disk", True):
            return None

        first_error = None
        try:
            x0, y0, a, b, theta = (
                useful_functions.get_galaxy_radius(image)
                if position is None
                else useful_functions.get_galaxy_radius(image, position=position)
            )
            x0, y0, a, b, theta = map(float, (x0, y0, a, b, theta))
            if not all(np.isfinite(value) for value in (x0, y0, a, b, theta)):
                raise ValueError("non-finite disk geometry")
            if a <= 0 or b <= 0:
                raise ValueError("non-positive disk radius")
            ny, nx = image.shape
            if a >= nx and b >= ny:
                raise ValueError("galaxy disk segmentation returned the full image")
        except Exception as exc:
            first_error = exc
            try:
                x0, y0, a, b, theta = self.segmented_galaxy_disk_geometry(self, image)
            except Exception as fallback_exc:
                if gaia_config.get("warn", True):
                    warnings.warn(
                        "Could not estimate galaxy disk; GAIA disk protection skipped: "
                        f"{first_error}; fallback failed: {fallback_exc}"
                    )
                return None

        scale = float(gaia_config.get("disk_protection_scale", 1.0))
        return {
            "x0": x0,
            "y0": y0,
            "a": a * scale,
            "b": b * scale,
            "theta": theta,
        }

    def segmented_galaxy_disk_geometry(self, image):
        finite_image = image[np.isfinite(image)]
        if finite_image.size == 0:
            raise ValueError("no finite pixels")

        _, median, std = sigma_clipped_stats(finite_image, sigma=3.0)
        if not np.isfinite(std) or std <= 0:
            std = np.nanstd(finite_image)
        if not np.isfinite(std) or std <= 0:
            raise ValueError("no usable image contrast")

        segment_map = detect_sources(image, threshold=median + 3.0 * std, npixels=5)
        if segment_map is None:
            raise ValueError("no segmented galaxy disk")

        labels, counts = np.unique(segment_map.data[segment_map.data > 0], return_counts=True)
        if labels.size == 0:
            raise ValueError("no positive segmentation labels")

        label = labels[np.argmax(counts)]
        disk_mask = segment_map.data == label
        yy, xx = np.nonzero(disk_mask)
        if xx.size < 5:
            raise ValueError("segmented disk has too few pixels")

        values = np.asarray(image[disk_mask], dtype=float)
        weights = values - median
        weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
        if np.sum(weights) <= 0:
            weights = np.ones_like(values, dtype=float)

        x0 = float(np.average(xx, weights=weights))
        y0 = float(np.average(yy, weights=weights))
        dx = xx - x0
        dy = yy - y0
        cov_xx = float(np.average(dx * dx, weights=weights))
        cov_yy = float(np.average(dy * dy, weights=weights))
        cov_xy = float(np.average(dx * dy, weights=weights))
        cov = np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]], dtype=float)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvec = eigvecs[:, order[0]]
        if eigvals[0] <= 0 or eigvals[1] <= 0:
            raise ValueError("invalid segmented disk covariance")

        a = float(2.0 * np.sqrt(eigvals[0]))
        b = float(2.0 * np.sqrt(eigvals[1]))
        theta = float(math.atan2(eigvec[1], eigvec[0]))
        ny, nx = image.shape
        if a >= nx and b >= ny:
            raise ValueError("segmented disk returned the full image")

        return x0, y0, a, b, theta

    def galaxy_segmentation_geometry(self, image, mask_config, position=None):
        if mask_config is None or not mask_config.get("protect_galaxy_segmentation", True):
            return None

        segmentation_config = dict(mask_config)
        segmentation_config["protect_galaxy_disk"] = True
        segmentation_config["disk_protection_scale"] = mask_config.get("segmentation_protection_scale", 1.0)
        return self.galaxy_disk_geometry(self, image, segmentation_config, position=position)

    def galaxy_ellipse_mask(self, image_shape, galaxy_disk):
        if galaxy_disk is None:
            return np.zeros(image_shape, dtype=bool)

        yy, xx = np.indices(image_shape)
        dx = xx - galaxy_disk["x0"]
        dy = yy - galaxy_disk["y0"]
        cos_t = math.cos(galaxy_disk["theta"])
        sin_t = math.sin(galaxy_disk["theta"])
        x_rot = dx * cos_t + dy * sin_t
        y_rot = -dx * sin_t + dy * cos_t
        value = (x_rot / galaxy_disk["a"]) ** 2 + (y_rot / galaxy_disk["b"]) ** 2
        return np.isfinite(value) & (value <= 1.0)

    def inside_galaxy_disk(self, x, y, galaxy_disk):
        if galaxy_disk is None:
            return False

        dx = x - galaxy_disk["x0"]
        dy = y - galaxy_disk["y0"]
        cos_t = math.cos(galaxy_disk["theta"])
        sin_t = math.sin(galaxy_disk["theta"])
        x_rot = dx * cos_t + dy * sin_t
        y_rot = -dx * sin_t + dy * cos_t
        value = (x_rot / galaxy_disk["a"]) ** 2 + (y_rot / galaxy_disk["b"]) ** 2
        return np.isfinite(value) and value <= 1.0

    def is_bright_star_on_disk(self, image, x, y, psf_fwhm, gaia_config):
        stats = self.gaia_source_local_stats(self, image, x, y, psf_fwhm)
        if stats is None:
            return False

        saturation_level = gaia_config.get("saturation_level")
        saturated = saturation_level is not None and stats["peak"] >= float(saturation_level)
        bright = stats["peak"] > stats["median"] + gaia_config.get("on_disk_bright_sigma", 20.0) * stats["std"]
        return saturated or bright

    def gaia_source_local_stats(self, image, x, y, psf_fwhm):
        ny, nx = image.shape
        radius = max(3.0, 4.0 * float(psf_fwhm))
        radius = min(radius, x + 1, y + 1, nx - x, ny - y)
        if radius < 1:
            return None

        radius_int = int(np.ceil(radius))
        x0 = max(0, int(np.floor(x - radius_int)))
        x1 = min(nx, int(np.ceil(x + radius_int + 1)))
        y0 = max(0, int(np.floor(y - radius_int)))
        y1 = min(ny, int(np.ceil(y + radius_int + 1)))
        cutout = image[y0:y1, x0:x1]
        if cutout.size == 0:
            return None

        yy, xx = np.indices(cutout.shape)
        rr = np.hypot(xx + x0 - x, yy + y0 - y)
        finite = np.isfinite(cutout)
        annulus_inner = max(2.0 * float(psf_fwhm), float(psf_fwhm) + 2.0)
        annulus = finite & (rr >= annulus_inner) & (rr <= radius)
        if np.sum(annulus) >= 10:
            _, local_median, local_std = sigma_clipped_stats(cutout[annulus], sigma=3.0)
        else:
            finite_image = image[np.isfinite(image)]
            if finite_image.size == 0:
                return None
            _, local_median, local_std = sigma_clipped_stats(finite_image, sigma=3.0)

        if not np.isfinite(local_std) or local_std <= 0:
            local_std = np.finfo(float).eps

        core = finite & (rr <= max(1.0, 0.5 * float(psf_fwhm)))
        if np.sum(core) == 0:
            return None

        peak = np.nanmax(cutout[core])
        if not np.isfinite(peak) or not np.isfinite(local_median):
            return None
        return {"peak": peak, "median": local_median, "std": local_std}

    def gaia_radius_bounds(self, image, x, y, psf_fwhm, nearest_source_distance, pixel_scale,
                           gaia_config, radius_mode="standard"):
        ny, nx = image.shape
        min_radius = max(1.0, float(psf_fwhm) * gaia_config.get("min_radius_fwhm", 1.0))
        max_radius = gaia_config.get("max_radius_pix")
        if max_radius is None:
            max_radius = max(3.0 * min_radius, min(image.shape) * gaia_config.get("max_radius_fraction", 0.15))

        max_radius_arcsec = gaia_config.get("max_radius_arcsec")
        if max_radius_arcsec is not None:
            max_radius = min(max_radius, float(max_radius_arcsec) / pixel_scale)

        if radius_mode == "minimal":
            on_disk_max_fwhm = gaia_config.get("on_disk_max_radius_fwhm")
            if on_disk_max_fwhm is not None:
                max_radius = min(max_radius, float(psf_fwhm) * float(on_disk_max_fwhm))
            on_disk_max_arcsec = gaia_config.get("on_disk_max_radius_arcsec")
            if on_disk_max_arcsec is not None:
                max_radius = min(max_radius, float(on_disk_max_arcsec) / pixel_scale)
            max_radius = max(max_radius, min_radius)

        if np.isfinite(nearest_source_distance):
            max_radius = min(max_radius, 0.45 * nearest_source_distance)

        edge_cap = min(x + 1, y + 1, nx - x, ny - y)
        max_radius = min(max_radius, edge_cap)
        return min_radius, max_radius

    def gaia_fallback_mask_radius(self, image, x, y, psf_fwhm, nearest_source_distance, gaia_config):
        ny, nx = image.shape
        radius = max(1.0, float(psf_fwhm) * gaia_config.get("outside_disk_fallback_radius_fwhm", 1.0))
        if np.isfinite(nearest_source_distance):
            radius = min(radius, 0.45 * nearest_source_distance)

        edge_cap = min(x + 1, y + 1, nx - x, ny - y)
        radius = min(radius, edge_cap)
        if radius <= 0:
            return None
        return radius

    def estimate_gaia_mask_radius(self, image, x, y, psf_fwhm, nearest_source_distance, pixel_scale,
                                  gaia_config, radius_mode="standard"):
        min_radius, max_radius = self.gaia_radius_bounds(
            self,
            image,
            x,
            y,
            psf_fwhm,
            nearest_source_distance,
            pixel_scale,
            gaia_config,
            radius_mode=radius_mode,
        )
        if max_radius <= 0:
            return None

        radius_int = int(np.ceil(max_radius))
        ny, nx = image.shape
        x0 = max(0, int(np.floor(x - radius_int)))
        x1 = min(nx, int(np.ceil(x + radius_int + 1)))
        y0 = max(0, int(np.floor(y - radius_int)))
        y1 = min(ny, int(np.ceil(y + radius_int + 1)))
        cutout = image[y0:y1, x0:x1]
        if cutout.size == 0:
            return None

        yy, xx = np.indices(cutout.shape)
        rr = np.hypot(xx + x0 - x, yy + y0 - y)
        finite = np.isfinite(cutout)
        annulus_inner = max(2.0 * min_radius, min_radius + 2.0)
        annulus = finite & (rr >= annulus_inner) & (rr <= max_radius)
        if np.sum(annulus) >= 10:
            _, local_median, local_std = sigma_clipped_stats(cutout[annulus], sigma=3.0)
        else:
            _, local_median, local_std = sigma_clipped_stats(image[np.isfinite(image)], sigma=3.0)
        if not np.isfinite(local_std) or local_std <= 0:
            local_std = np.finfo(float).eps

        core = finite & (rr <= max(1.0, 0.5 * min_radius))
        if np.sum(core) == 0:
            return None
        peak = np.nanmax(cutout[core])
        threshold_sigma = gaia_config.get("n_sigma", 2.0)
        if radius_mode == "minimal":
            threshold_sigma = gaia_config.get("on_disk_n_sigma", threshold_sigma)
        threshold = local_median + threshold_sigma * local_std
        if not np.isfinite(peak) or peak <= threshold:
            return None

        last_excess_radius = 0.0
        first_floor_radius = None
        floor_count = 0
        floor_required = max(1, int(gaia_config.get("on_disk_floor_consecutive", 2)))
        for radius in range(1, int(np.floor(max_radius)) + 1):
            annulus_mask = finite & (rr >= radius - 0.5) & (rr < radius + 0.5)
            if np.sum(annulus_mask) == 0:
                continue
            annulus_value = np.nanmedian(cutout[annulus_mask])
            if np.isfinite(annulus_value) and annulus_value > threshold:
                last_excess_radius = float(radius)
                floor_count = 0
            elif radius_mode == "minimal" and radius >= min_radius:
                floor_count += 1
                if floor_count >= floor_required:
                    first_floor_radius = float(radius)
                    break

        if radius_mode == "minimal" and first_floor_radius is not None:
            radius = max(min_radius, first_floor_radius)
        else:
            radius = max(min_radius, last_excess_radius + 1.0)
        saturation_level = gaia_config.get("saturation_level")
        bright_sigma = gaia_config.get("bright_sigma", 50.0)
        saturated = saturation_level is not None and peak >= float(saturation_level)
        very_bright = peak > local_median + bright_sigma * local_std
        if radius_mode == "minimal":
            radius = min(radius * gaia_config.get("on_disk_bright_radius_boost", 1.5), max_radius)
        elif saturated or very_bright:
            radius = max(radius, min(2.0 * radius, max_radius))

        return min(radius, max_radius)

    def py2dmask(self, image, header, galaxy, psf_fwhm, mask_config=None, metadata_resolver=None):
        """Mask of detected sources outside the galaxy, each replaced by a circle."""
        mask_config = self._mask_settings(mask_config)
        if mask_config is None:
            mask_config = self._gaia_config(True)

        center_coord = useful_functions.get_sky_loc(
            galaxy,
            header=header,
            metadata_resolver=metadata_resolver,
            required=True,
            image_shape=image.shape,
        )
        
        wcs = WCS(header)
        x, y = wcs.all_world2pix(center_coord.ra.deg, center_coord.dec.deg, 0)
        
        from astropy.stats import sigma_clipped_stats
        mean, median, std = sigma_clipped_stats(image, sigma=10.0, mask=np.where(image == 0, True, False))
        
        from photutils.segmentation import detect_sources
        segment_map = None
        if mask_config.get("segmentation_mask", True):
            segment_map = detect_sources(
                image,
                threshold=float(mask_config.get("segmentation_threshold_sigma", 5.0)) * std,
                npixels=self.segmentation_npixels(mask_config, psf_fwhm),
            )
        if segment_map is None:
            masked_image = image
            return np.zeros_like(masked_image), masked_image, np.full_like(masked_image, fill_value=median)

        segmentation_data = np.array(segment_map.data, copy=True)
        protected_labels = set()
        try:
            center_label = int(segmentation_data[int(y), int(x)])
            if center_label > 0:
                protected_labels.add(center_label)
        except Exception:
            pass

        inside = -0.5 <= x < image.shape[1] - 0.5 and -0.5 <= y < image.shape[0] - 0.5
        galaxy_geometry = self.galaxy_segmentation_geometry(
            self, image, mask_config, position=(float(x), float(y)) if inside else None
        )
        galaxy_mask = self.galaxy_ellipse_mask(self, image.shape, galaxy_geometry)
        if np.any(galaxy_mask):
            labels = np.unique(segmentation_data[galaxy_mask & (segmentation_data > 0)])
            protected_labels.update(int(label) for label in labels)

        if protected_labels:
            segmentation_data[np.isin(segmentation_data, list(protected_labels))] = 0

        mask = self.circular_segmentation_mask(
            segmentation_data, psf_fwhm, margin_fwhm=self.segmentation_margin(mask_config)
        )
        masked_image = np.where(mask, np.nan, image) if np.any(mask) else image
        return mask, masked_image, np.full_like(masked_image, fill_value=median)

    @staticmethod
    def segmentation_npixels(mask_config, psf_fwhm):
        """Smallest source area: a number, or the PSF core area (4 or more) for ``'auto'``."""
        value = mask_config.get("segmentation_npixels", 30)
        if isinstance(value, str) and value.strip().casefold() == "auto":
            scale = float(mask_config.get("segmentation_npixels_psf_scale", 1.0))
            return max(4, int(round(scale * math.pi / 4.0 * float(psf_fwhm) ** 2)))
        return int(value)

    @staticmethod
    def segmentation_margin(mask_config):
        default = 0.75 if mask_config.get("radius_policy", "legacy") == "contamination" else 0.0
        return float(mask_config.get("segmentation_psf_margin_fwhm", default))

    @staticmethod
    def circular_segmentation_mask(segmentation_data, psf_fwhm, margin_fwhm=0.0):
        """Replace each labeled component with an equal-area circle (+ ``margin_fwhm`` PSFs)."""
        segmentation_data = np.asarray(segmentation_data)
        circular_mask = np.zeros(segmentation_data.shape, dtype=bool)
        try:
            minimum_radius = float(psf_fwhm)
        except (TypeError, ValueError):
            minimum_radius = 0.0
        if not np.isfinite(minimum_radius) or minimum_radius < 0:
            minimum_radius = 0.0

        for label, slices in enumerate(find_objects(segmentation_data), start=1):
            if slices is None:
                continue
            component = segmentation_data[slices] == label
            area = int(np.count_nonzero(component))
            if area == 0:
                continue

            local_y, local_x = np.nonzero(component)
            center_x = float(np.mean(local_x) + slices[1].start)
            center_y = float(np.mean(local_y) + slices[0].start)
            radius = max(minimum_radius, math.sqrt(area / math.pi)) + (
                float(margin_fwhm) * minimum_radius
            )
            aperture_mask = CircularAperture(
                (center_x, center_y),
                r=radius,
            ).to_mask(method="center")
            large_slices, small_slices = aperture_mask.get_overlap_slices(
                segmentation_data.shape
            )
            if large_slices is None:
                continue
            circular_mask[large_slices] |= aperture_mask.data[small_slices] > 0

        return circular_mask
    

    # ------------------------------------------------------------------
    # Contamination mask (StarMaskConfig, 0.19)
    # ------------------------------------------------------------------

    @classmethod
    def unified_mask_for_band(cls, image_set, galaxy_name, observatory, band, gaia_config,
                              fwhm_arcsec, manual=None, metadata_resolver=None, reference=None):
        """The galaxy's common mask, built on its first band; ``None`` without a common grid.

        It is built from the unmasked images of all bands, so it must exist before the
        first band is masked. A band that asks again starts a new mask.
        """
        cache = getattr(image_set, "_galaxy_mask_cache", None)
        if cache is None:
            cache = {}
            image_set._galaxy_mask_cache = cache
        key = (observatory, band)
        entry = cache.get(galaxy_name)
        signature = cls._config_signature(gaia_config, manual, fwhm_arcsec)
        if (entry is None or key in entry["applied"] or key not in entry["bands"]
                or entry.get("config_signature") != signature):
            entry = cls.build_galaxy_unified_mask(
                image_set,
                galaxy_name,
                gaia_config,
                fwhm_arcsec,
                manual=manual,
                metadata_resolver=metadata_resolver,
                reference=reference,
            )
            entry["config_signature"] = signature
            cache[galaxy_name] = entry
        entry["applied"].add(key)
        return entry if entry["mask"] is not None else None

    @classmethod
    def build_galaxy_unified_mask(cls, image_set, galaxy_name, gaia_config, fwhm_arcsec,
                                  manual=None, metadata_resolver=None, reference=None):
        """One mask for all bands of a galaxy: Gaia stars, other sources and manual circles.

        Returns a dict with ``mask`` (``None`` when the bands do not share one grid),
        ``bands``, ``applied`` (bands that used it), ``stars`` and ``debug_sources``.
        """
        bands = [
            (observatory, band)
            for observatory, items in image_set.data[galaxy_name].items()
            for band in items
        ]
        entry = {
            "mask": None, "bands": set(bands), "applied": set(), "stars": [],
            "debug_sources": {"masked": [], "rejected": []},
        }
        header = cls.common_galaxy_header(image_set, galaxy_name, bands)
        if header is None:
            emit_alert(
                "the bands do not share one pixel grid; stars are masked band by band, so "
                "the masks can differ. Register the images for a common mask",
                context=galaxy_name,
                dedupe_key=("mask-no-common-grid", str(galaxy_name)),
            )
            return entry

        observatory, band = bands[0]
        shape = np.shape(image_set.data[galaxy_name][observatory][band])
        pixel_scale = useful_functions.get_pixel_scale(header)
        psf_fwhm = float(fwhm_arcsec) / pixel_scale
        position = cls._galaxy_position(galaxy_name, header, shape, metadata_resolver)

        protected = cls._r25_mask(galaxy_name, header, shape, metadata_resolver)
        provisional = cls._stacked_snr(image_set, galaxy_name, bands, gaia_config)
        geometry = cls.galaxy_segmentation_geometry(
            cls, provisional, {**gaia_config, "protect_galaxy_segmentation": True,
                               "segmentation_protection_scale": 1.0}, position=position,
        )
        galaxy_mask = cls.galaxy_ellipse_mask(cls, shape, geometry) | protected
        representative = cls.representative_bands(
            image_set, galaxy_name, bands, gaia_config, galaxy_mask, psf_fwhm=psf_fwhm
        )

        components = {}
        mask = np.zeros(shape, dtype=bool)
        stats = {"foreground_rejected": 0, "image_candidates": 0,
                 "below_contamination_skips": 0, "masked_sources": 0}
        candidates = cls._unified_gaia_candidates(
            mask, header, gaia_config, reference, stats, entry["debug_sources"]["rejected"]
        )
        candidates = cls._guard_nucleus(
            candidates, position, psf_fwhm, gaia_config, galaxy_name,
            entry["debug_sources"]["rejected"],
        )
        star_bands = [item for item in representative if item["gaia"]]
        star_mask, stars = cls.contamination_star_mask(
            star_bands, shape, candidates, psf_fwhm, pixel_scale,
            cls.target_psf_profile(image_set, galaxy_name, pixel_scale, psf_fwhm, gaia_config),
            gaia_config, stats,
        )
        mask |= star_mask
        components["gaia"] = int(np.count_nonzero(star_mask))

        if gaia_config.get("segmentation_mask", True):
            segmentation = cls._stack_segmentation_mask(
                representative, galaxy_mask, geometry, protected, position, psf_fwhm, gaia_config,
                exclude_mask=star_mask,
            )
            mask |= segmentation
            components["segmentation"] = int(np.count_nonzero(segmentation))
        if manual is not None:
            manual_mask = cls.manual_mask(
                cls, mask, header, psf_fwhm, manual, galaxy_name,
                observatory=observatory, band=band,
            )
            mask |= manual_mask
            components["manual"] = int(np.count_nonzero(manual_mask))
        components["combined"] = int(np.count_nonzero(mask))
        entry["mask"] = mask
        entry["stars"] = stars
        for star in stars:
            if star["radius"] > 0:
                entry["debug_sources"]["masked"].append((star["x"], star["y"], star["radius"]))
            else:
                entry["debug_sources"]["rejected"].append((star["x"], star["y"]))
        cls.report_gaia_debug(cls, gaia_config, stats)
        cls.report_mask_component_debug(cls, gaia_config, components)
        emit_detail(
            f"Mask {galaxy_name}: {stats['masked_sources']} of {stats['image_candidates']} "
            f"foreground stars masked ({components['gaia']} px), "
            f"{components['combined']} of {mask.size} px in total, same for {len(bands)} bands."
        )
        return entry

    @staticmethod
    def common_galaxy_header(image_set, galaxy_name, bands):
        """Header of the grid all bands share, or ``None`` when they differ."""
        reference_header = None
        reference_shape = None
        for observatory, band in bands:
            shape = np.shape(image_set.data[galaxy_name][observatory][band])
            header = image_set.header[galaxy_name][observatory][band]
            if len(shape) != 2:
                return None
            try:
                wcs = WCS(header, relax=True).celestial
            except Exception:
                return None
            if wcs.naxis != 2:
                return None
            if reference_header is None:
                ny, nx = shape
                px = np.array([0, nx - 1, 0, nx - 1, (nx - 1) / 2.0], dtype=float)
                py = np.array([0, 0, ny - 1, ny - 1, (ny - 1) / 2.0], dtype=float)
                sky = wcs.pixel_to_world_values(px, py)
                reference_header, reference_shape = header, shape
                continue
            if shape != reference_shape:
                return None
            x, y = wcs.world_to_pixel_values(*sky)
            offset = np.hypot(np.asarray(x) - px, np.asarray(y) - py)
            if not np.all(offset <= _GRID_TOLERANCE_PIXELS):
                return None
        return reference_header

    @staticmethod
    def _galaxy_position(galaxy_name, header, shape, metadata_resolver):
        """Pixel ``(x, y)`` of the galaxy, or ``None`` when it is unknown or off the image."""
        try:
            coord = useful_functions.get_sky_loc(
                galaxy_name, header=header, metadata_resolver=metadata_resolver,
                required=False, image_shape=shape,
            )
            x, y = WCS(header).all_world2pix(coord.ra.deg, coord.dec.deg, 0)
        except Exception:
            return None
        x, y = float(x), float(y)
        inside = np.isfinite(x) and np.isfinite(y) and -0.5 <= x < shape[1] - 0.5 and (
            -0.5 <= y < shape[0] - 0.5
        )
        return (x, y) if inside else None

    @staticmethod
    def _r25_mask(galaxy_name, header, shape, metadata_resolver):
        """Pixels inside the R25 ellipse of ``galaxy_metadata`` (none when not given)."""
        from ..reduction.sky_region import elliptical_radius, galaxy_sky_ellipse

        ellipse = galaxy_sky_ellipse(
            galaxy_name, metadata_resolver, 1.0, header=header, shape=shape
        )
        if ellipse is None:
            return np.zeros(shape, dtype=bool)
        with np.errstate(invalid="ignore"):
            return elliptical_radius(header, shape, ellipse) <= 1.0

    @classmethod
    def _usable_band(cls, image, error, gaia_config):
        """``(flux, error, valid)``: float images; bad errors are NaN, ``valid`` has data.

        Pixels flagged in the error map (``error_fill`` or more; zero, negative or NaN when
        other errors are positive) are not valid. Without any positive error the map says
        nothing about single pixels, and only the flagged ones are left out.
        """
        flux = np.asarray(image, dtype=np.float64)
        valid = np.isfinite(flux) & (flux != 0)
        sigma = np.full(flux.shape, np.nan)
        if error is not None and np.shape(error) == flux.shape:
            values = np.asarray(error, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                flagged = values >= float(gaia_config.get("error_fill", 999.0))
                good = np.isfinite(values) & (values > 0) & ~flagged
            sigma[good] = values[good]
            valid &= good if good.any() else ~flagged
        return flux, sigma, valid

    @staticmethod
    def _sky_statistics(image, valid, galaxy_mask=None):
        """``(sky level, sky rms)`` from 3-sigma clipped pixels outside the galaxy.

        Without a galaxy ellipse, or with too little sky outside it, the level comes from
        the outer 15 % of the image and the rms from the whole image. A sky level below
        zero counts as zero.
        """
        floor = max(1e-12, np.finfo(np.float64).eps)
        everything = image[valid]
        if everything.size == 0:
            return 0.0, floor
        ny, nx = image.shape
        outside = None
        if galaxy_mask is not None and np.any(galaxy_mask):
            outside = image[valid & ~galaxy_mask]
        if outside is None or outside.size < _MIN_SKY_PIXELS:
            by, bx = max(1, int(round(0.15 * ny))), max(1, int(round(0.15 * nx)))
            border = np.ones(image.shape, dtype=bool)
            border[by:ny - by, bx:nx - bx] = False
            level_pixels = image[valid & border]
            if level_pixels.size == 0:
                level_pixels = everything
            noise_pixels = everything
        else:
            level_pixels = noise_pixels = outside
        _, level, _ = sigma_clipped_stats(level_pixels, sigma=3.0)
        _, median, rms = sigma_clipped_stats(noise_pixels, sigma=3.0)
        if not np.isfinite(rms) or rms <= 0:
            rms = 1.4826 * float(np.median(np.abs(noise_pixels - np.median(noise_pixels))))
        rms = float(rms) if np.isfinite(rms) and rms > floor else floor
        return (float(level) if np.isfinite(level) and level > 0 else 0.0), rms

    @classmethod
    def _stacked_snr(cls, image_set, galaxy_name, bands, gaia_config):
        """S/N stack of all bands, to find the galaxy ellipse before the sky is known."""
        total = None
        count = None
        for observatory, band in bands:
            flux, sigma, valid = cls._usable_band(
                image_set.data[galaxy_name][observatory][band],
                cls._band_error(image_set, galaxy_name, observatory, band),
                gaia_config,
            )
            level, rms = cls._sky_statistics(flux, valid)
            if total is None:
                total = np.zeros(flux.shape)
                count = np.zeros(flux.shape)
            total[valid] += (flux[valid] - level) / rms
            count[valid] += 1
        return total / np.sqrt(np.maximum(count, 1.0))

    @staticmethod
    def _band_error(image_set, galaxy_name, observatory, band):
        return (
            (getattr(image_set, "error", None) or {})
            .get(galaxy_name, {}).get(observatory, {}).get(band)
        )

    @staticmethod
    def _band_wavelength(image_set, observatory, band):
        """Pivot wavelength [Angstrom], from the filter curve or an ``m<nm>`` name."""
        try:
            value = float(
                image_set.filter_inst.get_filter(name=band, facility=observatory).pivot_wavelength
            )
            if np.isfinite(value) and value > 0:
                return value
        except Exception:
            pass
        match = re.fullmatch(r"m(\d+(?:\.\d+)?)w?", str(band).strip())
        return 10.0 * float(match.group(1)) if match else None

    @staticmethod
    def _band_detector(image_set, galaxy_name, observatory, band):
        """SPHEREx detector number of a band, or ``None``."""
        if str(observatory).strip().casefold() != "spherex":
            return None
        product = (
            (getattr(image_set, "product_metadata", None) or {})
            .get(galaxy_name, {}).get(observatory, {}).get(band)
        )
        value = getattr(product, "detector", None)
        if value is None:
            value = image_set.header[galaxy_name][observatory][band].get("DETECTOR")
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def representative_bands(cls, image_set, galaxy_name, bands, gaia_config, galaxy_mask,
                             psf_fwhm=None):
        """Images the stars are measured on.

        Observatories with few bands give each band; the others give inverse-variance
        coadds of neighbouring wavelengths (SPHEREx: of a detector), where stars have a
        higher S/N and single-channel noise peaks average out. Each item has ``label``,
        ``flux``, ``sigma``, ``valid``, ``saturated``, ``sky`` and ``gaia`` (whether the
        band is allowed to set star radii).
        """
        limit = gaia_config.get("mask_max_wavelength_angstrom")
        by_observatory = {}
        for observatory, band in bands:
            wavelength = cls._band_wavelength(image_set, observatory, band)
            if limit is not None and wavelength is None and gaia_config.get("warn", True):
                warnings.warn(
                    f"Could not resolve wavelength for {observatory}.{band}; applying GAIA mask."
                )
            too_red = limit is not None and wavelength is not None and wavelength > float(limit)
            by_observatory.setdefault((observatory, not too_red), []).append((band, wavelength))

        result = []
        for (observatory, gaia), members in by_observatory.items():
            if len(members) <= _MAX_SINGLE_BANDS:
                groups = [[band] for band, _ in members]
            else:
                detectors = {
                    band: cls._band_detector(image_set, galaxy_name, observatory, band)
                    for band, _ in members
                }
                ordered = [band for band, _ in sorted(
                    members,
                    key=lambda item: (item[1] is None, item[1] or 0.0, str(item[0])),
                )]
                if None not in detectors.values():
                    groups = [
                        [band for band in ordered if detectors[band] == detector]
                        for detector in sorted(set(detectors.values()))
                    ]
                else:
                    count = min(_MAX_BAND_GROUPS, math.ceil(len(ordered) / _BANDS_PER_GROUP))
                    groups = [
                        [ordered[index] for index in part]
                        for part in np.array_split(np.arange(len(ordered)), count)
                    ]
            for group in groups:
                item = cls._representative_band(
                    image_set, galaxy_name, observatory, group, gaia_config, galaxy_mask,
                    psf_fwhm=psf_fwhm,
                )
                item["gaia"] = gaia
                result.append(item)
        return result

    @staticmethod
    def _unit_scale_to_mjy(observatory, band, header):
        """mJy per unit of ``image`` before or after unit conversion, or ``None``."""
        if header is None or observatory is None or band is None:
            return None
        bunit = str(header.get("BUNIT", "")).strip()
        if bunit == "mJy":
            return 1.0
        from ..utils.unit import conversion
        from ..utils.utility import Observatories

        canonical = Observatories.normalize_name(observatory)
        if canonical == "SPHEREx" and bunit.lower() in {"mjy/sr", "mjy / sr"}:
            try:
                scale = useful_functions.get_pixel_scale(header)
                value = float(1e9 * (scale / 206265.0) ** 2)
                return value if math.isfinite(value) and value > 0 else None
            except Exception:
                return None
        converter = conversion()
        func = converter.obs_match.get(canonical)
        if func is None or converter._unsupported_band(canonical, band):
            return None
        try:
            value = float(np.asarray(func(1.0, header, band), dtype=float))
        except Exception:
            return None
        return value if math.isfinite(value) and value > 0 else None

    @staticmethod
    def _max_star_flux_mjy(source, wavelength_angstrom, gaia_config):
        """Conservative upper bound [mJy] on an unsaturated star's flux from Gaia ``Gmag``."""
        if not source:
            return None
        gmag = source.get("gmag", np.nan)
        if gmag is None or not np.isfinite(gmag):
            return None
        bright_limit = gaia_config.get("no_astrometry_gmag_max", 13.5)
        if bright_limit is not None and float(gmag) <= float(bright_limit):
            return None
        g_val = float(gmag)
        flux_g = 3631e3 * (10.0 ** (-0.4 * g_val))
        bp_rp = source.get("bp_rp", np.nan)
        has_color = bp_rp is not None and np.isfinite(bp_rp)
        color = float(bp_rp) if has_color else None
        if wavelength_angstrom is not None and np.isfinite(wavelength_angstrom):
            wave = float(wavelength_angstrom)
            if wave < 2000.0:
                if has_color:
                    dmag = max(-2.25, 5.5 * color - 1.5)
                    factor = 10.0 ** (-0.4 * dmag)
                else:
                    factor = 1.0 if g_val > 18.0 else 8.0
            elif wave < 3300.0:
                if has_color:
                    dmag = max(-1.75, 4.0 * color - 0.8)
                    factor = 10.0 ** (-0.4 * dmag)
                else:
                    factor = 1.0 if g_val > 18.0 else 6.3
            elif wave <= 10500.0:
                if has_color:
                    if wave < 5000.0:
                        dmag = max(-1.0, 0.9 * color - 0.8)
                        factor = 10.0 ** (-0.4 * dmag)
                    else:
                        factor = min(6.0, max(1.8, 10.0 ** (0.4 * (0.45 * max(color, 0.0) + 0.5))))
                else:
                    factor = 6.0
            else:
                if has_color:
                    factor = min(35.0, max(2.2, 10.0 ** (0.4 * (1.15 * max(color, 0.0) + 0.5))))
                else:
                    factor = 30.0
        else:
            factor = 15.0
        return float(flux_g * factor)

    @staticmethod
    def _empirical_noise_floor(flux, valid, galaxy_mask=None, psf_fwhm=None):
        """Gradient-immune sky noise estimate from 2nd spatial differences outside the galaxy."""
        sky_valid = valid if (galaxy_mask is None or not np.any(galaxy_mask)) else (valid & ~galaxy_mask)
        fwhm = 2.5 if (psf_fwhm is None or not np.isfinite(psf_fwhm) or psf_fwhm <= 0) else float(psf_fwhm)
        step = max(2, int(math.ceil(1.5 * max(fwhm, 1.0))))
        ny, nx = flux.shape
        parts = []
        if nx > 2 * step:
            vx = sky_valid[:, step:-step] & sky_valid[:, :-2 * step] & sky_valid[:, 2 * step:]
            if np.any(vx):
                dx = flux[:, step:-step] - 0.5 * (flux[:, :-2 * step] + flux[:, 2 * step:])
                parts.append(dx[vx])
        if ny > 2 * step:
            vy = sky_valid[step:-step, :] & sky_valid[:-2 * step, :] & sky_valid[2 * step:, :]
            if np.any(vy):
                dy = flux[step:-step, :] - 0.5 * (flux[:-2 * step, :] + flux[2 * step:, :])
                parts.append(dy[vy])
        if not parts:
            return None
        diffs = np.concatenate(parts)
        if diffs.size < 64:
            return None
        median = float(np.median(diffs))
        mad_sigma = 1.4826 * float(np.median(np.abs(diffs - median))) / math.sqrt(1.5)
        return mad_sigma if math.isfinite(mad_sigma) and mad_sigma > 0 else None

    @classmethod
    def _calibrate_band_sigma(cls, flux, sigma, valid, galaxy_mask=None, psf_fwhm=None):
        """Scale ``sigma`` up when correlated sky/coadd noise exceeds propagated white errors."""
        empirical = cls._empirical_noise_floor(flux, valid, galaxy_mask, psf_fwhm)
        if empirical is None or not np.any(valid):
            return sigma
        sky_valid = valid if (galaxy_mask is None or not np.any(galaxy_mask)) else (valid & ~galaxy_mask)
        sample = sigma[sky_valid if np.count_nonzero(sky_valid) >= 32 else valid]
        reference = float(np.nanmedian(sample)) if sample.size else math.nan
        if math.isfinite(reference) and reference > 0 and empirical > reference:
            return sigma * (empirical / reference)
        return sigma

    @classmethod
    def _representative_band(cls, image_set, galaxy_name, observatory, group, gaia_config,
                             galaxy_mask, psf_fwhm=None):
        label = f"{observatory}/{group[0]}" + (f"-{group[-1]}" if len(group) > 1 else "")
        headers = getattr(image_set, "header", {}).get(galaxy_name, {}).get(observatory, {})
        if len(group) == 1:
            band0 = group[0]
            return cls._band_record(
                label,
                image_set.data[galaxy_name][observatory][band0],
                cls._band_error(image_set, galaxy_name, observatory, band0),
                cls._band_settings(gaia_config, observatory, band0),
                galaxy_mask,
                psf_fwhm=psf_fwhm,
                observatory=observatory,
                band=band0,
                header=headers.get(band0),
                wavelength=cls._band_wavelength(image_set, observatory, band0),
            )
        weight = weighted = saturated = None
        mjy_scales = []
        wavelengths = []
        all_calibrated = True
        for band in group:
            header = headers.get(band)
            wavelength = cls._band_wavelength(image_set, observatory, band)
            record = cls._band_record(
                band,
                image_set.data[galaxy_name][observatory][band],
                cls._band_error(image_set, galaxy_name, observatory, band),
                cls._band_settings(gaia_config, observatory, band),
                galaxy_mask,
                psf_fwhm=psf_fwhm,
                observatory=observatory,
                band=band,
                header=header,
                wavelength=wavelength,
                calibrate_sigma=False,
            )
            if weight is None:
                weight = np.zeros(record["flux"].shape)
                weighted = np.zeros(record["flux"].shape)
                saturated = np.zeros(record["flux"].shape, dtype=bool)
            valid = record["valid"]
            if not np.any(valid):
                continue
            # Flux units (zero points) can differ between bands before the unit
            # conversion: scale every band to unit sky noise.
            scale = float(np.median(record["sigma"][valid]))
            flux = (record["flux"][valid] - record["sky"]) / scale
            inverse = (scale / record["sigma"][valid]) ** 2
            weight[valid] += inverse
            weighted[valid] += inverse * flux
            saturated |= record["saturated"]
            if record.get("mjy_per_unit") is not None:
                mjy_scales.append(scale * float(record["mjy_per_unit"]))
            else:
                all_calibrated = False
            if wavelength is not None and np.isfinite(wavelength):
                wavelengths.append(float(wavelength))
        valid = weight > 0
        coadd = np.zeros(weight.shape)
        sigma = np.full(weight.shape, np.nan)
        coadd[valid] = weighted[valid] / weight[valid]
        sigma[valid] = 1.0 / np.sqrt(weight[valid])
        sky, rms = cls._sky_statistics(coadd, valid, galaxy_mask)
        sigma = cls._calibrate_band_sigma(coadd, sigma, valid, galaxy_mask, psf_fwhm)
        return {
            "label": label, "flux": coadd, "sigma": sigma, "valid": valid,
            "saturated": saturated, "sky": sky, "rms": rms,
            "mjy_per_unit": (
                float(len(mjy_scales) / np.sum(1.0 / np.asarray(mjy_scales, dtype=float)))
                if (all_calibrated and mjy_scales)
                else None
            ),
            "wavelength": float(np.median(wavelengths)) if wavelengths else None,
        }

    @classmethod
    def _band_record(cls, label, image, error, gaia_config, galaxy_mask, *, psf_fwhm=None,
                     observatory=None, band=None, header=None, wavelength=None,
                     calibrate_sigma=True):
        """One image with its statistical error; the sky rms replaces missing errors."""
        flux, sigma, valid = cls._usable_band(image, error, gaia_config)
        sky, rms = cls._sky_statistics(flux, valid, galaxy_mask)
        sigma[~np.isfinite(sigma)] = rms
        if calibrate_sigma:
            sigma = cls._calibrate_band_sigma(flux, sigma, valid, galaxy_mask, psf_fwhm)
        level = gaia_config.get("saturation_level")
        with np.errstate(invalid="ignore"):
            saturated = (
                np.zeros(flux.shape, dtype=bool) if level is None
                else valid & (flux >= float(level))
            )
        return {
            "label": str(label), "flux": flux, "sigma": sigma, "valid": valid,
            "saturated": saturated, "sky": sky, "rms": rms,
            "mjy_per_unit": cls._unit_scale_to_mjy(observatory, band, header),
            "wavelength": wavelength,
        }

    @classmethod
    def _stack_segmentation_mask(cls, representative, galaxy_mask, geometry, protected, position,
                                 psf_fwhm, gaia_config, exclude_mask=None):
        """Circles on the sources of the S/N stack that do not belong to the galaxy."""
        shape = galaxy_mask.shape
        excluded = None
        if exclude_mask is not None and np.any(exclude_mask):
            # Dilate excluded Gaia stars slightly on the detection stack so <2-sigma
            # stellar skirts do not stack across many bands into 5-sigma ring segments.
            skirt = max(1, int(round(0.5 * max(float(psf_fwhm), 1.0))))
            excluded = binary_dilation(exclude_mask, structure=np.ones((3, 3)), iterations=skirt)
        total = np.zeros(shape)
        count = np.zeros(shape)
        for item in representative:
            valid = item["valid"] if excluded is None else (item["valid"] & ~excluded)
            total[valid] += (item["flux"][valid] - item["sky"]) / item["sigma"][valid]
            count[valid] += 1
        valid = count > 0
        stack = np.zeros(shape)
        stack[valid] = total[valid] / np.sqrt(np.maximum(count[valid], 1.0))
        level, rms = cls._sky_statistics(stack, valid, galaxy_mask)
        segment_map = detect_sources(
            stack,
            threshold=level + float(gaia_config.get("segmentation_threshold_sigma", 5.0)) * rms,
            npixels=cls.segmentation_npixels(gaia_config, psf_fwhm),
        )
        if segment_map is None:
            return np.zeros(shape, dtype=bool)
        labels = np.array(segment_map.data, copy=True)
        keep = set()
        ny, nx = shape
        pos_rc = None
        if position is not None:
            pr, pc = int(round(position[1])), int(round(position[0]))
            if 0 <= pr < ny and 0 <= pc < nx:
                pos_rc = (pr, pc)
                keep.add(int(labels[pr, pc]))
        if gaia_config.get("protect_galaxy_segmentation", True):
            region = protected.copy()
            if geometry is not None:
                scale = float(gaia_config.get("segmentation_protection_scale", 1.0))
                region |= cls.galaxy_ellipse_mask(
                    cls, shape, {**geometry, "a": geometry["a"] * scale, "b": geometry["b"] * scale}
                )
            # Protect outer spiral arms connected to the galaxy down to 2 sigma on the
            # star-masked stack so extended outer HII complexes are not masked as field sources.
            isophote = valid & (stack > level + 2.0 * rms)
            if pos_rc is not None:
                isophote[pos_rc] = True
            iso_labels, _ = label_regions(isophote, structure=np.ones((3, 3)))
            seeds = set(int(val) for val in np.unique(iso_labels[region]) if val > 0)
            if pos_rc is not None and iso_labels[pos_rc] > 0:
                seeds.add(int(iso_labels[pos_rc]))
            if seeds:
                region |= np.isin(iso_labels, list(seeds))
            keep.update(int(label) for label in np.unique(labels[region]))
        labels[np.isin(labels, list(keep))] = 0
        return cls.circular_segmentation_mask(
            labels, psf_fwhm, margin_fwhm=cls.segmentation_margin(gaia_config)
        )

    @classmethod
    def _unified_gaia_candidates(cls, image, header, gaia_config, reference, stats, rejected):
        """Confirmed foreground stars with their pixel position ``x``, ``y``."""
        records = None
        if reference is not None and reference.get("status") == "ready":
            records = reference.get("mask_sources") or []
        if records is None:
            catalog = cls.load_gaia_catalog(cls, image, header, gaia_config)
            records = [
                {"source": source} for source in cls.normalize_gaia_catalog(cls, catalog)
            ]
            if not records:
                warnings.warn("No source queried from GAIA.", UserWarning)
        wcs = WCS(header)
        ny, nx = image.shape
        candidates = []
        for record in records:
            source = dict(record["source"])
            foreground = cls.is_gaia_foreground_candidate(cls, source, gaia_config)
            try:
                if record.get("kind") == "matched":
                    ra, dec = float(record["ra"]), float(record["dec"])
                else:
                    coord = cls.source_skycoord(source, header=header)
                    ra, dec = coord.ra.deg, coord.dec.deg
                x, y = (float(value) for value in wcs.all_world2pix(ra, dec, 0))
            except Exception:
                continue
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            if not foreground:
                stats["foreground_rejected"] += 1
                if 0 <= x < nx and 0 <= y < ny:
                    rejected.append((x, y))
                continue
            candidates.append({**source, "x": x, "y": y})
        return candidates

    @classmethod
    def single_band_contamination_mask(cls, image, header, psf_fwhm, candidates, gaia_config,
                                       error=None, psf_profile=None, debug_stats=None,
                                       masked_sources=None, rejected_sources=None,
                                       position=None, observatory=None, band=None):
        """Contamination mask of one image (bands without a common grid)."""
        geometry = cls.galaxy_segmentation_geometry(
            cls, np.nan_to_num(np.asarray(image, dtype=float)),
            {**gaia_config, "protect_galaxy_segmentation": True,
             "segmentation_protection_scale": 1.0},
            position=position,
        )
        galaxy_mask = cls.galaxy_ellipse_mask(cls, image.shape, geometry)
        wavelength = None
        if band is not None:
            match = re.fullmatch(r"m(\d+(?:\.\d+)?)w?", str(band).strip())
            if match:
                wavelength = 10.0 * float(match.group(1))
            elif str(observatory or "").strip().casefold() == "galex":
                wavelength = {"fuv": 1535.08, "nuv": 2300.78}.get(str(band).strip().casefold())
        record = cls._band_record(
            "image", image, error, gaia_config, galaxy_mask, psf_fwhm=psf_fwhm,
            observatory=observatory, band=band, header=header, wavelength=wavelength,
        )
        if psf_profile is None:
            psf_profile = cls.moffat_profile(psf_fwhm, gaia_config.get("psf_moffat_beta", 3.0))
        mask, stars = cls.contamination_star_mask(
            [record], image.shape, candidates, float(psf_fwhm),
            useful_functions.get_pixel_scale(header), psf_profile, gaia_config,
            debug_stats if debug_stats is not None else {},
        )
        for star in stars:
            if star["radius"] > 0 and masked_sources is not None:
                masked_sources.append((star["x"], star["y"], star["radius"]))
            elif star["radius"] <= 0 and rejected_sources is not None:
                rejected_sources.append((star["x"], star["y"]))
        return mask

    @staticmethod
    def moffat_profile(psf_fwhm, beta=3.0):
        """Moffat ``P(r)`` with ``P(0) = 1``; ``r`` and ``psf_fwhm`` in pixels."""
        beta = float(beta)
        gamma = float(psf_fwhm) / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
        return lambda radius: (1.0 + (np.asarray(radius, dtype=float) / gamma) ** 2) ** (-beta)

    @classmethod
    def target_psf_profile(cls, image_set, galaxy_name, pixel_scale, psf_fwhm, gaia_config):
        """Radial profile ``P(r)`` (image pixels, ``P(0) = 1``) of the common target PSF.

        From the PSF stamp of the PSF matching, continued by a Moffat wing beyond it;
        a Moffat profile of the same FWHM when there is no stamp.
        """
        moffat = cls.moffat_profile(psf_fwhm, gaia_config.get("psf_moffat_beta", 3.0))
        matches = (getattr(image_set, "psf_match", None) or {}).get(galaxy_name, {})
        for bands in matches.values():
            for result in bands.values():
                profile = cls._stamp_profile(
                    getattr(result, "target_psf", None), pixel_scale, moffat
                )
                if profile is not None:
                    return profile
        return moffat

    @staticmethod
    def _stamp_profile(target_psf, pixel_scale, moffat):
        try:
            stamp = np.asarray(target_psf.data, dtype=np.float64)
            scale = float(target_psf.pixel_scale_arcsec) / float(pixel_scale)
        except (AttributeError, TypeError, ValueError):
            return None
        if stamp.ndim != 2 or min(stamp.shape) < 3 or not np.isfinite(scale) or scale <= 0:
            return None
        ny, nx = stamp.shape
        yy, xx = np.indices(stamp.shape)
        radius = np.hypot(yy - (ny - 1) / 2.0, xx - (nx - 1) / 2.0) * scale
        stamp_radius = (min(ny, nx) - 1) / 2.0 * scale
        use = np.isfinite(stamp) & (radius <= stamp_radius * (1 + 1e-9))
        shell = np.round(radius[use] / _PROFILE_STEP).astype(int)
        counts = np.bincount(shell)
        filled = counts > 0
        radii = np.bincount(shell, weights=radius[use])[filled] / counts[filled]
        values = np.bincount(shell, weights=stamp[use])[filled] / counts[filled]
        if values.size < 2 or not np.isfinite(values[0]) or values[0] <= 0:
            return None
        values = np.minimum.accumulate(np.maximum(values / values[0], 0.0))
        # The stamp counts out to where it still has light: matched stamps are padded with
        # zeros or taper off, and the wing of a bright star must not end there.
        join = int(np.flatnonzero(
            values >= np.maximum(1e-4, 0.25 * np.asarray(moffat(radii)))
        )[-1])
        radii, values = radii[:join + 1], values[:join + 1]
        edge_value = float(values[-1])
        edge_radius = float(radii[-1])
        edge_moffat = float(moffat(edge_radius))

        def profile(r):
            r = np.asarray(r, dtype=float)
            inner = np.interp(r, radii, values)
            return np.where(r <= edge_radius, inner, edge_value * moffat(r) / edge_moffat)

        return profile

    @classmethod
    def contamination_star_mask(cls, representative, shape, candidates, psf_fwhm, pixel_scale,
                                psf_profile, gaia_config, stats):
        """Mask of ``candidates`` and a record (position, radius, deciding band) per star."""
        ny, nx = shape
        mask = np.zeros(shape, dtype=bool)
        maximum = gaia_config.get("max_radius_pix")
        if maximum is None:
            maximum = max(
                4.0 * psf_fwhm, min(ny, nx) * float(gaia_config.get("max_radius_fraction", 0.25))
            )
        maximum = float(maximum)
        if gaia_config.get("max_radius_arcsec") is not None:
            maximum = min(maximum, float(gaia_config["max_radius_arcsec"]) / pixel_scale)

        nearby = [
            source for source in candidates
            if -maximum <= source["x"] < nx + maximum and -maximum <= source["y"] < ny + maximum
        ]
        stats["image_candidates"] = len(nearby)
        stats.setdefault("below_contamination_skips", 0)
        stats.setdefault("masked_sources", 0)
        positions = np.array([(star["x"], star["y"]) for star in nearby], dtype=float)
        stamp_half = max(1, int(math.ceil(5.0 * max(float(psf_fwhm), 1.0))))
        yy_psf, xx_psf = np.mgrid[-stamp_half:stamp_half + 1, -stamp_half:stamp_half + 1]
        psf_area_pix = max(1.0, float(np.sum(psf_profile(np.hypot(xx_psf, yy_psf)))))
        stars = []
        for index, source in enumerate(nearby):
            x, y = source["x"], source["y"]
            others = np.delete(positions, index, axis=0)
            radius, band = cls.contamination_radius(
                representative, x, y, others, psf_fwhm, maximum, psf_profile, gaia_config,
                source=source, psf_area_pix=psf_area_pix,
            )
            stars.append({
                "x": x, "y": y, "radius": radius, "band": band,
                "source_id": source.get("source_id"), "gmag": source.get("gmag"),
            })
            if radius <= 0:
                stats["below_contamination_skips"] += 1
                continue
            stats["masked_sources"] += 1
            if source.get("nucleus"):
                emit_alert(
                    f"{cls._source_label(source)} is a confirmed star on the galaxy nucleus; "
                    f"{radius:.1f} pixels around it are masked in every band. Set "
                    "StarMaskConfig(gmag_max=...) or a catalogue without it to keep the nucleus",
                    context=source["nucleus"],
                    dedupe_key=(
                        "mask-nucleus-masked", source["nucleus"], str(source.get("source_id"))
                    ),
                )
            image = CircularAperture((x, y), r=radius).to_mask(method="center").to_image(shape)
            if image is not None:
                mask |= image > 0
            row, column = int(round(y)), int(round(x))
            if 0 <= row < ny and 0 <= column < nx:
                mask[row, column] = True
        return mask, stars

    @classmethod
    def contamination_radius(cls, representative, x, y, others, psf_fwhm, max_radius, psf_profile,
                             gaia_config, source=None, psf_area_pix=None):
        """Largest mask radius [pixel] of a star over the bands and the band that sets it.

        0 when the star is not detected or stays below the contamination threshold in
        every band.
        """
        if not representative:
            return 0.0, None
        ny, nx = representative[0]["flux"].shape
        half = math.ceil(min(max(max_radius, 5.0 * psf_fwhm, 8.0), max(ny, nx)))
        column, row = int(round(x)), int(round(y))
        x0, x1 = max(0, column - half), min(nx, column + half + 1)
        y0, y1 = max(0, row - half), min(ny, row + half + 1)
        if x0 >= x1 or y0 >= y1:
            return 0.0, None
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx - x, yy - y
        rr = np.hypot(dx, dy)
        fit_radius = min(half, max(_FIT_RADIUS_FWHM * psf_fwhm, _FIT_RADIUS_MIN_PIXELS))
        core_radius = max(0.75, 0.5 * psf_fwhm)
        window = rr <= fit_radius
        reach = fit_radius + 1.2 * psf_fwhm
        if len(others):
            close = np.all(np.abs(others - (x, y)) <= reach, axis=1)
            for ox, oy in others[close]:
                r_other = np.hypot(xx - ox, yy - oy)
                # Never punch out pixels closer to (x, y) than to a close companion, or
                # inside (x, y)'s own core, so visual binaries keep a constrained core fit.
                window &= ~((r_other <= 1.2 * psf_fwhm) & (r_other < rr) & (rr > core_radius))
        # Plane and curvature are measured inside the window and clamped beyond it.
        inside = np.minimum(1.0, fit_radius / np.maximum(rr, 1e-9))
        qx, qy = dx * inside / fit_radius, dy * inside / fit_radius
        def clear():
            """Pixels of the cutout that are not on a neighbouring star."""
            free = np.ones(rr.shape, dtype=bool)
            if len(others):
                near = np.all(np.abs(others - (x, y)) <= half + 1.2 * psf_fwhm, axis=1)
                for ox, oy in others[near]:
                    r_other = np.hypot(xx - ox, yy - oy)
                    free &= ~((r_other <= 1.2 * psf_fwhm) & (r_other < rr) & (rr > core_radius))
            return free

        geometry = {
            "rr": rr, "window": window, "profile": psf_profile(rr),
            "dx": dx, "dy": dy, "half": half, "fit_radius": fit_radius, "clear": clear,
            "plane": (np.ones(rr.shape), qx, qy),
            "curvature": (qx * qx, qx * qy, qy * qy),
            "slices": (slice(y0, y1), slice(x0, x1)),
        }
        if psf_area_pix is None and source is not None:
            stamp_half = max(1, int(math.ceil(5.0 * max(float(psf_fwhm), 1.0))))
            yy_psf, xx_psf = np.mgrid[-stamp_half:stamp_half + 1, -stamp_half:stamp_half + 1]
            psf_area_pix = max(1.0, float(np.sum(psf_profile(np.hypot(xx_psf, yy_psf)))))
        best, label = 0.0, None
        for band in representative:
            radius = cls._band_contamination_radius(
                band, geometry, psf_fwhm, max_radius, psf_profile, gaia_config,
                source=source, psf_area_pix=psf_area_pix,
            )
            if radius > best:
                best, label = radius, band["label"]
        return best, label

    @classmethod
    def _band_contamination_radius(cls, band, geometry, psf_fwhm, max_radius, psf_profile,
                                   gaia_config, source=None, psf_area_pix=None):
        """Mask radius [pixel] of one star in one band, 0 when it needs no mask there."""
        flux = band["flux"][geometry["slices"]]
        sigma = band["sigma"][geometry["slices"]]
        valid = band["valid"][geometry["slices"]]
        if not np.any(valid):
            return 0.0
        rr = geometry["rr"]
        saturated = valid & band["saturated"][geometry["slices"]]
        usable = valid & ~saturated
        minimum = max(0.75, float(gaia_config.get("min_radius_fwhm", 0.5)) * psf_fwhm)
        core_radius = max(0.75, 0.5 * psf_fwhm)
        innermost = float(rr[usable].min()) if np.any(usable) else math.inf

        amplitude_cap = None
        if (source is not None and psf_area_pix is not None and not np.any(saturated)
                and band.get("mjy_per_unit")):
            max_flux = cls._max_star_flux_mjy(source, band.get("wavelength"), gaia_config)
            if max_flux is not None:
                amplitude_cap = (max_flux / float(psf_area_pix)) / float(band["mjy_per_unit"])

        def crossing(background, level, amplitude, inner_radius, star_center, inner_sigma):
            # Pass positional arguments so unit-test spies wrapping _crossing_radius(*args) work.
            return cls._crossing_radius(
                flux - background, background, sigma, valid, rr, psf_profile, band["sky"],
                level, amplitude, inner_radius, star_center, inner_sigma, max_radius, minimum,
                gaia_config, geometry["dx"], geometry["dy"], psf_fwhm, amplitude_cap,
            )

        if innermost > core_radius:
            # No usable core: the star is off the image, masked already, or saturated.
            radius = 0.0
            if innermost < max_radius:
                background, amplitude, error = cls._fit_wing(
                    flux, sigma, usable, geometry, psf_fwhm, innermost
                )
                if background is not None:
                    # As for the annulus of bright stars; a small hole needs less.
                    share = min(1.0, (innermost / geometry["fit_radius"]) ** 2)
                    background = background + _ANNULUS_GALAXY_ALLOWANCE * share * np.maximum(
                        background - band["sky"], 0.0
                    )
                    # Beyond the fitted pixels only the PSF wing counts as starlight.
                    reach = innermost + geometry["fit_radius"]
                    background = np.where(rr <= reach, background, flux)
                    radius = crossing(background, None, (amplitude, error),
                                      innermost + core_radius, None, None)
            saturated_radius = cls._saturated_radius(rr, valid, saturated)
            if saturated_radius > 0:
                if radius > 0:
                    radius = max(radius, saturated_radius)
                else:
                    radius = max(1.5 * saturated_radius + psf_fwhm, minimum)
            return float(min(radius, max_radius))

        if not np.any(usable & geometry["window"] & (rr <= max(1.0, 0.75 * psf_fwhm))):
            return 0.0
        background, level, amplitude, error = cls._fit_star(
            flux, sigma, usable & geometry["window"], geometry, psf_fwhm
        )
        if background is None:
            return 0.0
        # The fit is not valid beyond its window: no galaxy light below the sky there.
        background = np.where(
            geometry["window"], background, np.maximum(background, band["sky"])
        )
        core = valid & (rr <= core_radius)
        inner_sigma = float(np.median(sigma[core]))
        radius = crossing(background, level, (amplitude, error), core_radius,
                          float(np.median((flux - background)[core])), inner_sigma)
        if radius < _BRIGHT_RADIUS_FWHM * psf_fwhm:
            return radius

        # A halo that fills the fit window was taken for background: use an annulus outside
        # the mask, again while the mask grows.
        for _ in range(_BRIGHT_PASSES):
            inner = max(radius, 2.5 * psf_fwhm)
            outer = min(geometry["half"], max(radius + 3.0 * psf_fwhm, 6.0 * psf_fwhm))
            annulus = usable & (rr >= inner) & (rr <= outer) & geometry["clear"]()
            if np.count_nonzero(annulus) < 12:
                break
            background = cls._annulus_background(flux, sigma, annulus, geometry)
            # The disk is brighter inside the annulus than a plane through it. Without an
            # allowance that difference looks like a halo.
            background = background + _ANNULUS_GALAXY_ALLOWANCE * np.maximum(
                background - band["sky"], 0.0
            )
            level = float(background[np.unravel_index(np.argmin(rr), rr.shape)])
            previous = radius
            radius = max(previous, crossing(
                background, level, (amplitude, error), core_radius,
                float(np.median((flux - background)[core])), inner_sigma,
            ))
            if radius <= previous + 0.5:
                break
        return radius

    @classmethod
    def _crossing_radius(cls, excess, background, sigma, valid, rr, psf_profile, sky, level,
                         fit, inner_radius, star_center, inner_sigma, max_radius, minimum,
                         gaia_config, dx=None, dy=None, psf_fwhm=None, amplitude_cap=None):
        """Radius where the star falls below the contamination threshold (0: never above).

        ``fit`` is the fitted amplitude and its error. ``star_center``, ``level`` and
        ``inner_sigma`` are the excess, the background and the error at the star; without
        them (no usable core) the innermost pixels, within ``inner_radius``, are used.
        """
        detect_sigma = float(gaia_config.get("detect_sigma", 3.0))
        alpha = float(gaia_config.get("stat_sigma", 2.0))
        tolerance = float(gaia_config.get("contamination_tolerance", 0.03))
        amplitude, amplitude_error = fit
        if not amplitude > 0 or (
            amplitude_error > 0 and amplitude / amplitude_error < detect_sigma
        ):
            # Not constrained by the data.
            amplitude = 0.0
        capped = False
        if amplitude_cap is not None and np.isfinite(amplitude_cap) and amplitude_cap >= 0:
            if amplitude > amplitude_cap:
                amplitude = float(amplitude_cap)
                capped = True
            if star_center is not None and star_center > amplitude_cap:
                star_center = float(amplitude_cap)
                capped = True

        has_core = star_center is not None
        if has_core:
            inner_excess, amplitude_here = star_center, amplitude
        else:
            # Off-image or coreless stars require a statistically detected wing decay
            # that does not peak deeper inside the image.
            if amplitude <= 0:
                return 0.0
            inner = valid & (rr <= inner_radius)
            inner_count = int(np.count_nonzero(inner))
            if inner_count == 0:
                return 0.0
            inner_sigma = float(np.median(sigma[inner]))
            fwhm_step = 2.5 if (psf_fwhm is None or psf_fwhm <= 0) else float(psf_fwhm)
            next_ring = valid & (rr > inner_radius) & (rr <= inner_radius + max(1.5, fwhm_step))
            if np.any(next_ring) and (
                float(np.max(excess[next_ring])) > float(np.max(excess[inner])) + 3.0 * inner_sigma
            ):
                return 0.0
            inner_excess = float(np.median(excess[inner]))
            level = float(np.median(background[inner]))
            profile = float(psf_profile(np.median(rr[inner])))
            # The wings alone constrain the amplitude poorly: not above the data.
            highest = inner_excess + 3.0 * inner_sigma / math.sqrt(inner_count)
            amplitude = min(amplitude, max(highest, 0.0) / max(profile, 1e-12))
            amplitude_here = amplitude * profile

        # Innermost pixels first: most stars are decided there.
        star_here = max(
            amplitude_here, inner_excess if (has_core and np.isfinite(inner_excess)) else 0.0
        )
        detection = (
            amplitude / amplitude_error if (amplitude_error > 0 and not capped) else 0.0
        )
        if inner_sigma is not None and inner_sigma > 0:
            detection = max(detection, star_here / inner_sigma)
        if detection < detect_sigma:
            return 0.0
        if star_here <= math.hypot(alpha * inner_sigma, tolerance * max(level - sky, 0.0)):
            return 0.0

        # Medians in 1-pixel shells, then everything on the fine radius grid.
        shells = np.arange(int(math.floor(max_radius)) + 1)
        shell_index = np.floor(rr + 0.5).astype(int)
        inside = valid & (shell_index <= shells[-1])
        order = np.argsort(shell_index[inside], kind="stable")
        edges = np.searchsorted(shell_index[inside][order], np.arange(shells.size + 1))

        def shell_medians(values, center):
            ordered = values[inside][order]
            medians = np.full(shells.size, np.nan)
            for shell in range(1, shells.size):
                if edges[shell + 1] > edges[shell]:
                    medians[shell] = np.median(ordered[edges[shell]:edges[shell + 1]])
            medians[0] = center
            return medians

        def symmetric_shell_excess(values, center):
            if dx is None or dy is None:
                return shell_medians(values, center)
            fwhm_val = 2.5 if (psf_fwhm is None or psf_fwhm <= 0) else float(psf_fwhm)
            core_shell = max(1, int(math.ceil(1.5 * fwhm_val)))
            ordered_vals = values[inside][order]
            ordered_dx = dx[inside][order]
            ordered_dy = dy[inside][order]
            medians = np.full(shells.size, np.nan)
            medians[0] = center
            for shell in range(1, shells.size):
                start, stop = edges[shell], edges[shell + 1]
                if stop <= start:
                    continue
                sv = ordered_vals[start:stop]
                if shell <= core_shell:
                    medians[shell] = np.median(sv)
                    continue
                sdx, sdy = ordered_dx[start:stop], ordered_dy[start:stop]
                quad_medians = []
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        qmask = (sx * sdx >= 0) & (sy * sdy >= 0)
                        if np.count_nonzero(qmask) >= 2:
                            quad_medians.append(float(np.median(sv[qmask])))
                if len(quad_medians) >= 3:
                    medians[shell] = min(quad_medians)
                else:
                    medians[shell] = float(np.percentile(sv, 25.0))
            return medians

        grid = _PROFILE_STEP * np.arange(int(math.floor(max_radius / _PROFILE_STEP)) + 1)

        def on_grid(medians):
            good = np.isfinite(medians)
            return np.interp(grid, shells[good], medians[good])

        if has_core and not capped:
            measured = np.maximum(symmetric_shell_excess(excess, inner_excess), 0.0)
            # Never rising outwards: a spiral arm or knot cannot extend the star.
            measured = np.minimum.accumulate(np.where(np.isfinite(measured), measured, np.inf))
            finite = np.isfinite(measured)
            if np.any(finite):
                measured = np.where(finite, measured, measured[finite][0])
            else:
                measured = np.zeros(shells.size)
            measured_grid = np.interp(grid, shells, measured)
            if amplitude_cap is not None:
                fwhm_val = 2.5 if (psf_fwhm is None or psf_fwhm <= 0) else float(psf_fwhm)
                wing_env = np.maximum(psf_profile(grid), cls.moffat_profile(fwhm_val, 2.0)(grid))
                measured_grid = np.minimum(measured_grid, float(amplitude_cap) * wing_env)
            star = np.maximum(amplitude * psf_profile(grid), measured_grid)
        else:
            star = amplitude * psf_profile(grid)
        galaxy = np.maximum(on_grid(shell_medians(background, level)) - sky, 0.0)
        noise = on_grid(shell_medians(sigma, inner_sigma))
        difference = star - np.hypot(alpha * noise, tolerance * galaxy)
        above = np.flatnonzero(difference > 0)
        if above.size == 0:
            return 0.0
        last = int(above[-1])
        radius = grid[last]
        if last + 1 < grid.size:
            radius += _PROFILE_STEP * difference[last] / (difference[last] - difference[last + 1])
        return float(min(max(radius, minimum), max_radius))

    @staticmethod
    def _saturated_radius(rr, valid, saturated):
        """Radius to which most valid pixels belong to the star's saturated core (0: none).

        The core is the saturated area with the valid pixel nearest to the star.
        """
        if not np.any(saturated):
            return 0.0
        nearest = np.unravel_index(np.argmin(np.where(valid, rr, np.inf)), rr.shape)
        areas, _ = label_regions(saturated, structure=np.ones((3, 3)))
        if areas[nearest] == 0:
            return 0.0
        core = areas == areas[nearest]
        shell = np.floor(rr + 0.5).astype(int)
        total = np.bincount(shell[valid])
        filled = np.bincount(shell[core], minlength=total.size)
        # A bleed trail is long but fills only a small part of the outer shells.
        mostly = np.flatnonzero((total > 0) & (2 * filled >= total))
        last = int(mostly[-1]) if mostly.size else int(shell[nearest])
        return float(rr[core & (shell <= last + 1)].max()) + 0.5

    @staticmethod
    def _has_full_coverage(used, geometry, count=4):
        """Whether ``used`` has pixels on every side of the star (not an edge crescent)."""
        dx, dy = geometry["dx"][used], geometry["dy"][used]
        return all(
            np.count_nonzero((sx * dx >= 0) & (sy * dy >= 0)) >= count
            for sx in (-1, 1) for sy in (-1, 1)
        )

    @classmethod
    def _annulus_background(cls, flux, sigma, annulus, geometry):
        """Clipped constant, or plane with pixels on every side, of an annulus."""
        ones, px, py = geometry["plane"]
        terms = (ones, px, py) if cls._has_full_coverage(annulus, geometry) else (ones,)
        design = np.stack(terms, axis=-1)
        solution, _ = cls._clipped_fit(design, flux, sigma, annulus, annulus, 6)
        if solution is None:
            _, level, _ = sigma_clipped_stats(flux[annulus], sigma=3.0)
            return np.full(flux.shape, float(level))
        return design @ solution

    @classmethod
    def _fit_wing(cls, flux, sigma, usable, geometry, psf_fwhm, innermost):
        """Background plus ``A P(r)`` of a star without usable core, from its wings.

        Returns ``(background map, A, sigma_A)``. The background is a quadratic with pixels
        on every side of the star, and a constant in a one-sided crescent at the image edge,
        where a slope and the star look alike.
        """
        rr = geometry["rr"]
        reach = min(geometry["half"], innermost + geometry["fit_radius"])
        used = usable & (rr <= reach) & geometry["clear"]()
        if not np.any(used):
            return None, 0.0, 0.0
        outer = rr > innermost + psf_fwhm
        ones, px, py = geometry["plane"]
        choices = [(ones,)]
        if cls._has_full_coverage(used & outer, geometry):
            choices = [(ones, px, py, *geometry["curvature"]), (ones, px, py), (ones,)]
        for terms in choices:
            if np.count_nonzero(used & outer) < 2 * len(terms) + 4:
                continue
            design = np.stack([geometry["profile"], *terms], axis=-1)
            solution, error = cls._clipped_fit(design, flux, sigma, used, outer, 6)
            if solution is not None:
                return design[..., 1:] @ solution[1:], float(solution[0]), error
        pixels = flux[used & outer] if np.any(used & outer) else flux[used]
        _, level, _ = sigma_clipped_stats(pixels, sigma=3.0)
        return np.full(rr.shape, float(level)), 0.0, 0.0

    @staticmethod
    def _clipped_fit(design, flux, sigma, usable, outer, minimum):
        """Weighted linear fit, with ``outer`` pixels clipped twice at 3 sigma.

        Returns the coefficients (``None`` when they are not constrained) and the error of
        the first one.
        """
        selected = usable.copy()
        solution, error = None, 0.0
        for iteration in range(3):
            rows = design[selected] / sigma[selected][:, None]
            scale = np.sqrt(np.sum(rows ** 2, axis=0))
            if np.any(scale <= 0):
                return None, 0.0
            normal = (rows / scale).T @ (rows / scale)
            if np.linalg.cond(normal) > 1e10:
                return None, 0.0
            covariance = np.linalg.inv(normal)
            values = flux[selected] / sigma[selected]
            solution = (covariance @ ((rows / scale).T @ values)) / scale
            error = math.sqrt(max(covariance[0, 0], 0.0)) / scale[0]
            if iteration == 2:
                break
            residual = (flux - design @ solution) / sigma
            reference = residual[usable & outer]
            center = np.median(reference)
            # Galaxy structure, not only noise, scatters around the background.
            spread = max(1.0, 1.4826 * float(np.median(np.abs(reference - center))))
            clipped = usable & (~outer | (np.abs(residual - center) <= 3.0 * spread))
            if np.count_nonzero(clipped & outer) < minimum or np.array_equal(clipped, selected):
                break
            selected = clipped
        return solution, float(error)

    @classmethod
    def _fit_star(cls, flux, sigma, usable, geometry, psf_fwhm):
        """Smooth background plus ``A P(r)`` by weighted least squares.

        Returns ``(background map, its value at the star, A, sigma_A)``. The background is
        a quadratic, or a plane with few pixels. Outer pixels are clipped twice at 3 sigma
        of the residuals (HII knots, arms); the core of the star is never clipped.
        """
        rr = geometry["rr"]
        outer = rr > 1.5 * psf_fwhm
        outer_count = np.count_nonzero(usable & outer)
        profile = geometry["profile"]
        for terms, minimum in (
            ((*geometry["plane"], *geometry["curvature"]), 12), (geometry["plane"], 6)
        ):
            if outer_count < minimum:
                continue
            design = np.stack([profile, *terms], axis=-1)
            solution, error = cls._clipped_fit(design, flux, sigma, usable, outer, minimum)
            if solution is not None:
                background = design[..., 1:] @ solution[1:]
                return background, float(solution[1]), float(solution[0]), error

        pixels = flux[usable & outer]
        if pixels.size == 0:
            pixels = flux[usable]
        if pixels.size == 0:
            return None, np.nan, 0.0, 0.0
        _, level, _ = sigma_clipped_stats(pixels, sigma=3.0)
        level = float(level)
        background = np.full(rr.shape, level)
        core = usable & (rr <= max(1.0, 0.75 * psf_fwhm))
        if not np.any(core):
            return background, level, 0.0, 0.0
        estimates = (flux[core] - level) / np.maximum(profile[core], 0.25)
        return background, level, float(np.max(estimates)), float(np.median(sigma[core]))

    def own_mask(self, image, header, galaxy, psf_fwhm):
        mean, median, std = sigma_clipped_stats(image, sigma=3.0)
        
        daofind = DAOStarFinder(fwhm=psf_fwhm, threshold=15.*std)
        sources = daofind(image - median)
        
        if sources is None:
            emit_alert(
                "No sources were found for legacy PSF masking.",
                context=galaxy,
                dedupe_key="mask.legacy.no_sources",
            )
            return image, image, image

        self.x0, self.y0, self.a, self.b, self.theta = useful_functions.get_galaxy_radius(
            image,
            context=galaxy,
            position=self._galaxy_position(galaxy, header, image.shape, None),
        )

        dist = self.is_point_in_rotated_ellipse(self, sources['xcentroid'], sources['ycentroid'])

        good = dist > 1
        filtered_sources = sources[good]
        if not filtered_sources.indices:
            return image, image, image

        psf_model = MoffatPSF()
        psf_model.alpha.fixed = False
        psf_model.flux.fixed = False
        fit_shape =(int(psf_fwhm*2.0) * 2 + 1, int(psf_fwhm*2.0) * 2 + 1)
        bkgstat = MMMBackground()
        localbkg_estimator = LocalBackground(5, 10, bkgstat)
        
        psfphot = PSFPhotometry(psf_model, fit_shape)
        phot = psfphot(image - median, init_params=filtered_sources["xcentroid", "ycentroid", "flux"],
                       localbkg_estimator=localbkg_estimator)
        
        if phot is None:
            emit_alert(
                "No PSF photometry result was produced by legacy masking.",
                context=galaxy,
                dedupe_key="mask.legacy.no_photometry",
            )
            return image, image, image
        
        emit_detail(f"Phot: {phot}")
        
        resid = psfphot.make_residual_image(image - median)
        mask_image = np.where(image - median - resid > 0, 1, 0)
        masked_image = resid.copy()
        
        return mask_image, masked_image, np.full_like(masked_image, fill_value=median)


    def __make_mask(self, image, header, galaxy, psf_fwhm, metadata_resolver=None):
        psf_fwhm = np.abs(psf_fwhm)
        center_coord = useful_functions.get_sky_loc(
            galaxy,
            header=header,
            metadata_resolver=metadata_resolver,
            required=True,
            image_shape=image.shape,
        )
        image_x, image_y = image.shape
        box_shape = [int(image_x/5), int(image_y/5)]
        filter_shape = [int(psf_fwhm*2.0) * 2 + 1, int(psf_fwhm*2.0) * 2 + 1]
        
        wcs = WCS(header)
        x, y = wcs.all_world2pix(center_coord.ra.deg, center_coord.dec.deg, 0)

        bkg_estimator = MedianBackground()
        try:    
            bkg = Background2D(image, box_shape, filter_size=filter_shape, bkg_estimator=bkg_estimator)
        except ValueError:
            emit_alert(
                "Legacy masking background failed; retrying with a smaller box.",
                context=galaxy,
                dedupe_key="mask.legacy.smaller_background",
            )
            bkg = Background2D(image, (int(box_shape[0]/5), int(box_shape[1]/5)), filter_size=filter_shape, bkg_estimator=bkg_estimator)
        threshold = 1.5*bkg.background_rms

        segment_map = detect_sources(image, threshold, npixels=5)
        if segment_map == None:
            return image, image, image

        sky_map = np.nonzero(segment_map.data)
        sky_image = image.copy()
        sky_image[sky_map] = np.nan

        label_main = segment_map.data[int(y), int(x)]
        if label_main != 0:
            segment_map.remove_labels([label_main])

        mask = np.nonzero(segment_map.data)
        masked_image = image.copy()
        masked_image[mask] = np.nan
            
        mask_image = np.zeros_like(image)
        mask_image[mask] = image[mask]
        
        mean, median, std = sigma_clipped_stats(image, sigma=3.0)
        daofind = DAOStarFinder(fwhm=psf_fwhm, threshold=15.*std)
        sources = daofind(masked_image - mean)
        
        if sources is None:
            emit_alert(
                "No sources were found for legacy PSF masking.",
                context=galaxy,
                dedupe_key="mask.legacy.no_sources",
            )
            return masked_image, masked_image, masked_image

        self.x0, self.y0, self.a, self.b, self.theta = useful_functions.get_galaxy_radius(
            image,
            context=galaxy,
            position=(float(x), float(y)),
        )

        dist = self.is_point_in_rotated_ellipse(self, sources['xcentroid'], sources['ycentroid'])

        good = dist > 1
        filtered_sources = sources[good]
        if not filtered_sources.indices:
            return image, image, image

        psf_model = MoffatPSF()
        psf_model.alpha.fixed = False
        psf_model.flux.fixed = False
        fit_shape = (31, 31) 
        psfphot = PSFPhotometry(psf_model, fit_shape,
                                aperture_radius=psf_fwhm*5)
        phot = psfphot(masked_image - mean, init_params=filtered_sources["xcentroid", "ycentroid", "flux"])
        if phot is None:
            emit_alert(
                "No PSF photometry result was produced by legacy masking.",
                context=galaxy,
                dedupe_key="mask.legacy.no_photometry",
            )
            return masked_image, masked_image, masked_image
        
        resid = psfphot.make_residual_image(masked_image - mean)
        mask_image = np.where(masked_image - mean - resid > 0, 1, 0)
        masked_image = resid.copy()
        
        return mask_image, masked_image, sky_image
        

    def is_point_in_rotated_ellipse(self, x, y):

        dx = x - self.x0
        dy = y - self.y0

        cos_t = math.cos(self.theta)
        sin_t = math.sin(self.theta)
        x_rot =  dx * cos_t + dy * sin_t
        y_rot = -dx * sin_t + dy * cos_t

        value = (x_rot / self.a)**2 + (y_rot / self.b)**2
        return value
