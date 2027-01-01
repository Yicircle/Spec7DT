from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from .metadata import GalaxyMetadataConfig, GalaxyMetadataResolver
from ..handlers.catalog_adapters import get_catalog_columns
from ..noise.calibration import calibration_floor, normalize_observatory
from ..noise.config import ErrorModelConfig
from ..noise.correlation import NoiseCorrelation, region_variance
from ..noise.provenance import rho_source_from_header
from ..noise.product_cards import product_noise_cards
from .effective_wavelength import (
    EFFECTIVE_WAVELENGTH_KEY,
    LAMEFF_EXTNAME_SUFFIX,
    EffectiveWavelengthTable,
    catalog_effective_wavelength,
    catalogue_maps,
    table_entry,
    table_hdus as effective_wavelength_hdus,
)
from .reporting import emit_alert, emit_detail
from .spherex_cube import parse_syscorr, syscorr_problems
from .unit import INVALID_ERROR_FILL


_PIXEL_ID_PATTERN = re.compile(r"^(?P<galaxy>.+)_(?P<pixel>\d+)$")
_TOTAL_ID_PATTERN = re.compile(r"^.+_Total$")
_CATALOG_METADATA_COLUMNS = ("id", "redshift", "distance")
_FITS_MAX_COLUMNS = 999
_DRILL_METADATA_SCHEMA_VERSION = 1

# Catalogue error model (design section 3). The metadata dict travels in
# ``df.attrs[ERROR_MODEL_KEY]`` and ``CatalogFrame.filter_metadata[ERROR_MODEL_KEY]``.
ERROR_MODEL_KEY = "spec7dt_error_model"
# ``df.attrs[INVALID_PIXELS_KEY]``: per galaxy and flux column, the number of
# catalogue entries set to NaN because the pixel was invalid (0.18, P3).
INVALID_PIXELS_KEY = "spec7dt_invalid_pixels"
# ``df.attrs[EXTINCTION_KEY]``: Galactic extinction status per galaxy and band,
# ``{galaxy: {"<obs>.<band>": {"EXTCORR": ..., "EXTEBV": ..., "EXTMAP": ..., "EXTAMAG": ...}}}``.
EXTINCTION_KEY = "spec7dt_extinction"
_EXTINCTION_CARDS = ("EXTCORR", "EXTEBV", "EXTMAP", "EXTAMAG")
# ``df.attrs[TOTAL_COMPLETENESS_KEY]`` (0.18.1): per galaxy and flux column with
# its own invalid rows, the light missing from the Total row (estimated from
# neighbouring bands) and whether the Total entry was excluded.
TOTAL_COMPLETENESS_KEY = "spec7dt_total_completeness"
# A band's Total is excluded when its missing light exceeds this many Total errors.
INCOMPLETE_TOTAL_SIGMA = 1.0
# Rows invalid in at least this fraction of the bands are common to all bands
# (masks, edges); they do not count as a band's own invalid rows.
_COMMON_INVALID_FRACTION = 0.9
# A reference band may be invalid on at most this fraction of the band's own rows.
_REFERENCE_MAX_INVALID = 0.02
_REFERENCE_BANDS = 2


def extinction_metadata(image_set):
    """Galactic-extinction cards of every band header (bands without EXTCORR are omitted)."""
    result = {}
    for galaxy, observatories in getattr(image_set, "header", {}).items():
        for observatory, bands in observatories.items():
            for band, header in bands.items():
                if header is None or "EXTCORR" not in header:
                    continue
                entry = {key: header[key] for key in _EXTINCTION_CARDS if key in header}
                result.setdefault(str(galaxy), {})[f"{observatory}.{band}"] = entry
    return result
ERROR_MODEL_VERSION = 1
ERROR_MODEL_EXTNAME_SUFFIX = "_ERRMODEL"
# SPHEREx Explanatory Supplement v2.1, Eq. 19: 3% flux-calibration uncertainty.
NATIVE_SPHEREX_SYS_FRACTION = 0.03
# Scope of each SPHEREx SYS_* component when SYSCORR is absent (PLQVER < 6).
_SPHEREX_DEFAULT_SCOPES = {
    "PLANE": "PLANE",
    "DICHROIC": "PLANE",
    "PSF": "DETECTOR",
    "CAL": "DETECTOR",
}
_SPHEREX_COMPONENT_HEADER_KEYS = {
    "PLANE": "SPXSYSPL",
    "DICHROIC": "SPXSYSDI",
    "PSF": "SPXSYSPS",
    "CAL": "SPXSYSCA",
}


# Sky background term of Voronoi bins, per pixel (see ``_band_voronoi_background``).
_VORONOI_SKY_KEYS = ("sky_pixel_variance", "sky_coherent", "sky_zero_level")


class ErrorModelMetadata(dict):
    """Catalogue error-model metadata (a plain JSON-like dict; treat as read-only).

    pandas deep-copies ``DataFrame.attrs`` on nearly every operation; this
    mapping is shared instead of copied so that large per-band ``rho`` lists do
    not slow down column access.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # {(galaxy, flux column): 2-D error map} under the Voronoi bins of catalogues made
        # in this session, for exact total errors. Not in the mapping: never written.
        self.pixel_errors = {}

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        # Pickle as a plain dict so catalogues unpickle without Spec7DT >= 0.17.
        return (dict, (dict(self),))


class inputGenerator:
    def __init__(self):
        pass

    @classmethod
    def dataframe_generator(
        cls,
        image_set,
        cat_type,
        metadata_resolver=None,
        error_model_config=None,
    ):
        """Build the pixel catalogue of every galaxy in ``image_set``.

        ``<band>_err`` is the statistical error map combined in quadrature with
        the band's fractional systematic error (``ErrorModelConfig``); the S/N
        mask (``ErrorModelConfig.min_snr``, 2 by default) uses the statistical
        error. The per-band error model is stored in
        ``df.attrs[ERROR_MODEL_KEY]``.
        """
        metadata_resolver = metadata_resolver or GalaxyMetadataResolver()
        config = ErrorModelConfig.from_value(error_model_config)
        galaxy_frames = []
        ordered_data_columns = []
        galaxy_models = {}
        invalid_counts = {}
        used_bands = []
        # Pixel errors under the Voronoi bins, {(galaxy, flux column): 2-D map} (0.19).
        pixel_errors = {}
        # Per galaxy: (kept flat pixel indices, {flux column: binned maps}) (0.18, 14a).
        wavelength_sources = {}

        for galaxy, observatories in image_set.data.items():
            data_dict = {}
            column_pairs = []
            band_models = {}
            band_wavelengths = {}
            expected_size = None
            galaxy_shape = None
            voronoi = _voronoi_binning(image_set, galaxy)

            for observatory, bands in observatories.items():
                for band, values in bands.items():
                    path = f"{galaxy}/{observatory}/{band}"
                    values = np.asarray(values)
                    flat_values = values.flatten()
                    if expected_size is None:
                        expected_size = flat_values.size
                        galaxy_shape = (
                            [int(values.shape[0]), int(values.shape[1])]
                            if values.ndim == 2
                            else [1, int(flat_values.size)]
                        )
                    elif flat_values.size != expected_size:
                        raise ValueError(
                            f"Image size mismatch within galaxy '{galaxy}': "
                            f"{path} has {flat_values.size} pixels; expected {expected_size}."
                        )

                    flat_error = np.asarray(
                        image_set.error[galaxy][observatory][band]
                    ).flatten()
                    if flat_error.size != flat_values.size:
                        raise ValueError(
                            f"Error-map size mismatch for {path}: "
                            f"{flat_error.size} pixels; expected {flat_values.size}."
                        )

                    flux_column = f"{observatory}.{band}"
                    error_column = f"{flux_column}_err"
                    data_dict[flux_column] = flat_values
                    data_dict[error_column] = flat_error
                    column_pairs.append((observatory, band, flux_column, error_column))
                    band_models[flux_column] = band_error_model(
                        image_set, galaxy, observatory, band, config
                    )
                    if voronoi is not None:
                        if values.shape != (1, voronoi.n_bins):
                            raise ValueError(
                                f"{path} has shape {values.shape}; expected "
                                f"(1, {voronoi.n_bins}) for the Voronoi bins of '{galaxy}'."
                            )
                        pixel_error = image_set.get_voronoi_pixel_error(
                            galaxy, observatory, band
                        )
                        if pixel_error is not None:
                            pixel_errors[(str(galaxy), flux_column)] = pixel_error
                    wavelength_maps = catalogue_maps(
                        image_set,
                        galaxy,
                        observatory,
                        band,
                        (getattr(image_set, "header", None) or {})
                        .get(galaxy, {}).get(observatory, {}).get(band),
                        values.shape,
                    )
                    if wavelength_maps is not None:
                        band_wavelengths[flux_column] = wavelength_maps
                    for column in (flux_column, error_column):
                        if column not in ordered_data_columns:
                            ordered_data_columns.append(column)

            if expected_size is None:
                continue

            local_df = pd.DataFrame({
                "id": [f"{galaxy}_{index}" for index in range(expected_size)],
                **data_dict,
            })

            for column in data_dict:
                if local_df[column].dtype.byteorder == ">":
                    dtype = local_df[column].dtype.newbyteorder("=")
                    local_df[column] = local_df[column].astype(dtype)
                local_df[column] = local_df[column].astype("float32")

            flux_columns = [flux_column for _, _, flux_column, _ in column_pairs]
            if flux_columns:
                # Voronoi bins all stay, one row per bin of the bin map.
                if voronoi is None:
                    flux_cut = ((local_df[flux_columns] > 0).sum(axis=1)
                                >= (len(flux_columns) / 2))
                    local_df = local_df.loc[flux_cut].copy()

                for observatory, band, flux_column, error_column in column_pairs:
                    # Invalid pixels (0.18, P3) become NaN before the S/N mask and
                    # the floor, which would pass 0 +- 0 and give err = f_sys |F|.
                    flux = local_df[flux_column].to_numpy(dtype=np.float64)
                    stat = local_df[error_column].to_numpy(dtype=np.float64)
                    with np.errstate(invalid="ignore"):
                        bad = (
                            ~np.isfinite(flux)
                            | ~np.isfinite(stat)
                            | ~(stat > 0)
                            | (stat >= INVALID_ERROR_FILL)
                        )
                    if bad.any():
                        local_df.loc[bad, [flux_column, error_column]] = np.nan
                        invalid_counts.setdefault(str(galaxy), {})[flux_column] = (
                            int(np.count_nonzero(bad)), int(bad.size)
                        )
                    # Sky background term (0.18, opt-in): max(ERR_CHI, 1) and sigma_b
                    # are part of the statistical error, also for the S/N mask.
                    band_model = band_models[flux_column]
                    if _has_background_term(band_model, voronoi is not None):
                        stat = local_df[error_column].to_numpy(dtype=np.float64)
                        local_df[error_column] = _apply_background_term(
                            stat, band_model, None if voronoi is None else voronoi.n_pixels
                        ).astype(np.float32)
                    # S/N mask on the statistical error only. Without one, faint and
                    # negative linear fluxes stay in the catalogue.
                    snr_limit = config.min_snr_for(observatory, band)
                    if snr_limit is not None:
                        with np.errstate(invalid="ignore"):
                            mask = local_df[error_column] > (
                                (1.0 / float(snr_limit)) * local_df[flux_column]
                            )
                        local_df.loc[mask, [flux_column, error_column]] = np.nan
                    fraction_sq = _systematic_fraction_sq(band_models[flux_column])
                    if fraction_sq > 0:
                        flux = local_df[flux_column].to_numpy(dtype=np.float64)
                        stat = local_df[error_column].to_numpy(dtype=np.float64)
                        local_df[error_column] = np.sqrt(
                            stat * stat + fraction_sq * flux * flux
                        ).astype(np.float32)

            used_bands.extend((observatory, band) for observatory, band, *_ in column_pairs)
            galaxy_frames.append(local_df)
            galaxy_models[str(galaxy)] = {
                "shape": galaxy_shape,
                **_voronoi_galaxy_model(voronoi),
                "bands": band_models,
            }
            if band_wavelengths:
                wavelength_sources[str(galaxy)] = (
                    local_df["id"].tolist(),
                    local_df.index.to_numpy(),
                    band_wavelengths,
                )

        unused = config.unmatched_min_snr_keys(used_bands) if used_bands else []
        if unused:
            emit_alert(
                f"ErrorModelConfig.min_snr entries without a band in the images: "
                f"{', '.join(unused)}. They have no effect, and bands meant by them keep the "
                "other limits. Bands: "
                + ", ".join(dict.fromkeys(f"{o}/{b}" for o, b in used_bands)),
                context="min_snr",
                dedupe_key=("min-snr-unmatched", tuple(unused)),
            )

        if galaxy_frames:
            df = pd.concat(galaxy_frames, ignore_index=True, sort=False)
            df = df[["id", *ordered_data_columns]]
        else:
            df = pd.DataFrame(columns=["id", *ordered_data_columns])

        df = df.astype({"id": "str"})
        column_names = get_catalog_columns(cat_type, ordered_data_columns)
        df.rename(columns=column_names, inplace=True)
        error_model = _catalog_error_model(galaxy_models, column_names, config)
        error_model.pixel_errors = {
            (galaxy, column_names.get(column, column)): error
            for (galaxy, column), error in pixel_errors.items()
        }

        # Consolidate the many flux/error blocks before adding metadata columns.
        df = df.copy()
        df["redshift"] = np.nan
        for galaxy in image_set.data:
            redshift = metadata_resolver.get_redshift(galaxy)
            if redshift is not None:
                mask = df["id"].str.startswith(f"{galaxy}_")
                df.loc[mask, "redshift"] = redshift

        renamed_data_columns = [column_names.get(column, column)
                                for column in ordered_data_columns]
        df = df[["id", *renamed_data_columns, "redshift"]]
        df.reset_index(drop=True, inplace=True)
        df.attrs[ERROR_MODEL_KEY] = error_model
        extinction = extinction_metadata(image_set)
        if extinction:
            df.attrs[EXTINCTION_KEY] = extinction
        if invalid_counts:
            df.attrs[INVALID_PIXELS_KEY] = _report_invalid_entries(invalid_counts, column_names)
        if wavelength_sources:
            df.attrs[EFFECTIVE_WAVELENGTH_KEY] = EffectiveWavelengthTable({
                galaxy: table_entry(
                    ids,
                    row_index,
                    {column_names.get(column, column): maps for column, maps in maps_by_column.items()},
                )
                for galaxy, (ids, row_index, maps_by_column) in wavelength_sources.items()
            })
        return df


def _report_invalid_entries(invalid_counts, column_names):
    """``df.attrs[INVALID_PIXELS_KEY]`` and one alert per galaxy (0.18, P3)."""
    record = {}
    for galaxy, columns in invalid_counts.items():
        entries = {}
        for column, (count, rows) in columns.items():
            name = column_names.get(column, column)
            entries[name] = {"invalid": count, "rows": rows}
        record[galaxy] = entries
        listed = ", ".join(
            f"{name} {value['invalid']} ({100.0 * value['invalid'] / max(1, value['rows']):.2g} %)"
            for name, value in sorted(entries.items(), key=lambda item: -item[1]["invalid"])[:8]
        )
        more = ", ..." if len(entries) > 8 else ""
        emit_alert(
            f"{len(entries)} bands have invalid pixels (no valid data, or a bin "
            f"touching one); those catalogue entries are NaN: {listed}{more}",
            context=f"catalogue {galaxy}",
            dedupe_key=("catalogue-invalid-pixels", galaxy),
        )
    return record


# ---------------------------------------------------------------------------
# Catalogue error model
# ---------------------------------------------------------------------------

def _finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _header_get(header, key):
    try:
        return header.get(key) if header is not None else None
    except (AttributeError, TypeError):
        return None


def _image_tree_value(image_set, attribute, galaxy, observatory, band):
    try:
        return getattr(image_set, attribute)[galaxy][observatory][band]
    except (AttributeError, KeyError, TypeError):
        return None


_NCORR_CARD = re.compile(r"^NCORR(?:F\d+|SC|TOT)$")
_WARNED_HEADER_ONLY_RHO = set()


def _band_noise_correlation(image_set, galaxy, observatory, band, header=None):
    has_stored = getattr(image_set, "has_noise_correlation", None)
    getter = getattr(image_set, "get_noise_correlation", None)
    if callable(getter) and (not callable(has_stored) or has_stored(galaxy, observatory, band)):
        return getter(galaxy, observatory, band)
    try:
        keys = [key for key in (header or {}).keys() if _NCORR_CARD.match(str(key).upper())]
    except AttributeError:
        keys = []
    label = f"{galaxy}/{observatory}/{band}"
    if keys and label not in _WARNED_HEADER_ONLY_RHO:
        _WARNED_HEADER_ONLY_RHO.add(label)
        emit_alert(
            "the header has NCORR cards but no noise correlation (rho) is stored; "
            "catalogue total errors assume white noise and are under-estimated. "
            "Load Spec7DT FITS files with their NOISECOR HDU to keep rho.",
            context=label,
            dedupe_key=("catalog-header-only-rho", label),
        )
    return NoiseCorrelation.white()


def _spherex_fractions(product, header):
    """``(f_plane, f_group, detector, fraction_source)`` of one SPHEREx band."""
    provenance = dict(getattr(product, "provenance", None) or {})
    detector = getattr(product, "detector", None)
    if detector is None:
        detector = _header_get(header, "DETECTOR")
    try:
        detector = int(detector) if detector is not None else None
    except (TypeError, ValueError):
        detector = None

    homogenized = bool(provenance.get("psf_homogenized")) or bool(
        _header_get(header, "SPXPSFH")
    )
    if not homogenized:
        return 0.0, NATIVE_SPHEREX_SYS_FRACTION, detector, "SPHEREx:native-ES-v2.1"

    components = {}
    stored = provenance.get("sys_components") or {}
    for component, key in _SPHEREX_COMPONENT_HEADER_KEYS.items():
        value = _finite_float(stored.get(component))
        if value is None:
            value = _finite_float(_header_get(header, key))
        if value is not None:
            components[component] = value

    scopes = {
        str(name).upper(): str(scope).upper()
        for name, scope in dict(provenance.get("sys_correlation") or {}).items()
    }
    if not scopes:
        scopes = parse_syscorr(_header_get(header, "SPXSYSCR"))
    problems = list(provenance.get("sys_correlation_problems") or ()) or syscorr_problems(
        _header_get(header, "SPXSYSCR")
    )
    if problems:
        # Producer Q11e: unknown SYSCORR entries -> plane-diagonal SYS_FRAC.
        sys_frac = _finite_float(_header_get(header, "SPXSYS"))
        if sys_frac is None and components:
            sys_frac = float(np.sqrt(sum(value * value for value in components.values())))
        if sys_frac is not None:
            return sys_frac, 0.0, detector, "SPHEREx:SYS_FRAC-diagonal"
    if components:
        source = "SPHEREx:SYSCORR" if scopes else "SPHEREx:v4-components"
        resolved = {**_SPHEREX_DEFAULT_SCOPES, **scopes}
        plane_sq = sum(
            value * value for name, value in components.items()
            if resolved.get(name, "DETECTOR") == "PLANE"
        )
        group_sq = sum(
            value * value for name, value in components.items()
            if resolved.get(name, "DETECTOR") != "PLANE"
        )
        return float(np.sqrt(plane_sq)), float(np.sqrt(group_sq)), detector, source

    sys_frac = _finite_float(_header_get(header, "SPXSYS"))
    if sys_frac is not None:
        return 0.0, sys_frac, detector, "SPHEREx:SYS_FRAC"
    return 0.0, NATIVE_SPHEREX_SYS_FRACTION, detector, "SPHEREx:default-ES-v2.1"


def _warn_spherex_floor_override(config):
    """SPHEREx fractions come from the product; calibration_floor overrides do not apply."""
    if not any(
        str(key).strip().casefold() == "spherex" for key in config.calibration_floor
    ):
        return
    emit_alert(
        "ErrorModelConfig.calibration_floor entries for SPHEREx are ignored: SPHEREx "
        "systematic fractions come from the product (SYS_* columns / ES v2.1)",
        context="calibration floor",
        dedupe_key=("calibration-floor-spherex-ignored",),
    )


def band_error_model(image_set, galaxy, observatory, band, config=None):
    """Systematic fractions, group and pixel correlation of one band.

    Returns a JSON-serialisable dict with ``observatory``, ``band``,
    ``f_sys_plane`` (independent between bands), ``f_sys_group`` (common to all
    bands of ``group``), ``group``, ``detector``, ``rho`` (nested list),
    ``rho_total``, ``rho_source``/``rho_reason`` (the band's RHOSRC/RHOWHY cards),
    ``fraction_source``, ``product_noise`` (noise cards of the product's
    ``_err`` header and NOISECOR HDU, :mod:`Spec7DT.noise.product_cards`) and
    ``min_snr`` (the catalogue S/N cut, ``None`` without one).
    """
    config = ErrorModelConfig.from_value(config)
    header = _image_tree_value(image_set, "header", galaxy, observatory, band)
    product = _image_tree_value(image_set, "product_metadata", galaxy, observatory, band)
    noise_correlation = _band_noise_correlation(image_set, galaxy, observatory, band, header)

    detector = None
    if str(observatory).strip().casefold() == "spherex":
        _warn_spherex_floor_override(config)
        f_plane, f_group, detector, source = _spherex_fractions(product, header)
        group = "SPHEREx" if detector is None else f"SPHEREx:D{detector}"
    else:
        f_plane = 0.0
        if config.systematic_errors:
            f_group, source = calibration_floor(
                observatory, band, header=header, overrides=config
            )
        else:
            f_group, source = 0.0, "disabled"
        group = normalize_observatory(observatory)
    if not config.systematic_errors:
        f_plane, f_group, source = 0.0, 0.0, "disabled"

    zero_point = _band_zero_point(header)
    return {
        **_band_background_term(header),
        "observatory": str(observatory),
        "band": str(band),
        "f_sys_plane": float(f_plane),
        "f_sys_group": float(f_group),
        "group": str(group),
        "detector": detector,
        "rho": noise_correlation.rho.tolist(),
        "rho_total": float(noise_correlation.total()),
        # RHOSRC/RHOWHY cards (Spec7DT.noise.provenance); None when not recorded.
        **rho_source_from_header(header),
        "fraction_source": str(source),
        **zero_point,
        "product_noise": product_noise_cards(header),
        **_band_extinction(header),
        **_band_voronoi_total(header),
        "min_snr": config.min_snr_for(observatory, band),
    }


def _voronoi_binning(image_set, galaxy):
    """The galaxy's Voronoi bins (0.19), or ``None`` for images on a pixel grid."""
    has_binning = getattr(image_set, "has_voronoi_binning", None)
    if not callable(has_binning) or not has_binning(galaxy):
        return None
    return image_set.get_voronoi_binning(galaxy)


def _voronoi_galaxy_model(voronoi):
    """Error-model keys of a Voronoi-binned galaxy: the 2-D geometry of its rows."""
    if voronoi is None:
        return {}
    return {
        "bin_mode": "voronoi",
        "shape_2d": list(voronoi.shape_2d),
        "voronoi_bin_map": np.asarray(voronoi.bin_map).tolist(),
        "voronoi_n_pixels": np.asarray(voronoi.n_pixels).tolist(),
    }


def _band_voronoi_total(header):
    """Total statistical error, number of valid bins and sky term of a Voronoi-binned band."""
    if str(_header_get(header, "BINMODE") or "").strip().upper() != "VORONOI":
        return {}
    n_bins = int(_header_get(header, "NBINS") or 0)
    return {
        "voronoi_total_stat": _finite_float(_header_get(header, "VBTOTERR")),
        "voronoi_n_valid": n_bins - int(_header_get(header, "NBININV") or 0),
        **_band_voronoi_background(header),
    }


class _VoronoiRows:
    """2-D geometry of the catalogue rows of one Voronoi-binned galaxy."""

    def __init__(self, galaxy_model, bin_ids):
        self.bin_map = np.asarray(
            galaxy_model["voronoi_bin_map"], dtype=np.int64
        ).reshape([int(value) for value in galaxy_model["shape_2d"]])
        self.bin_ids = np.asarray(bin_ids, dtype=np.int64)
        self.n_pixels = np.asarray(
            galaxy_model["voronoi_n_pixels"], dtype=np.float64
        )[self.bin_ids]

    def total_variance(self, stat, band_model, rho, pixel_error=None):
        """Correlated variance of the sum of the rows with a finite ``stat``.

        Exact with the pixel errors (catalogues in memory) or when all valid bins are
        there; otherwise every bin gets one pixel error that gives back its own error.
        """
        from ..division.voronoi import unit_sigma_map

        valid = np.isfinite(stat)
        bin_ids = self.bin_ids[valid]
        if pixel_error is not None and np.shape(pixel_error) == self.bin_map.shape:
            sigma = np.where(
                np.isin(self.bin_map, bin_ids), np.asarray(pixel_error, dtype=np.float64), np.nan
            )
        else:
            total = band_model.get("voronoi_total_stat")
            if total is not None and bin_ids.size == band_model.get("voronoi_n_valid"):
                return float(total) ** 2
            sigma = unit_sigma_map(self.bin_map, self.bin_map.shape, bin_ids, stat[valid], rho)
        return region_variance(sigma, None, rho, clip=False)


def _voronoi_rows(galaxy_model, bin_ids):
    if (galaxy_model or {}).get("bin_mode") != "voronoi":
        return None
    return _VoronoiRows(galaxy_model, bin_ids)


def _band_extinction(header):
    """Galactic extinction applied to a band (``EXTCORR``/``EXTEBV``/``EXTMAP``/``EXTAMAG``).

    ``ext_status`` is ``None`` when the dereddening step did not run; ``ext_amag`` is
    ``None`` for a band it did not correct (``ext_status`` starts with ``'none'``).
    """
    status = _header_get(header, "EXTCORR")
    source = _header_get(header, "EXTMAP")
    return {
        "ext_status": str(status) if status else None,
        "ext_ebv": _finite_float(_header_get(header, "EXTEBV")),
        "ext_map": str(source) if source else None,
        "ext_amag": _finite_float(_header_get(header, "EXTAMAG")),
    }


def _band_background_term(header):
    """Sky background term of a band (0.18; cards of the 'r25' residual step).

    ``sigma_b`` (per bin, final unit) is added to the bin errors with
    ``err_chi_factor = max(ERR_CHI, 1)``; ``delta0`` is the zero-level error per bin
    of Total rows. All ``None`` (factor 1) when the term is not used. Voronoi bins use
    the terms of :func:`_band_voronoi_background` instead.
    """
    factor = _finite_float(_header_get(header, "ERRCHIF"))
    sigma_b = _finite_float(_header_get(header, "SIGBGRID"))
    source = _header_get(header, "SIGBSRC")
    return {
        "sigma_b": sigma_b,
        "sigma_b_source": str(source) if source else None,
        "delta0": _finite_float(_header_get(header, "DELTA0")),
        "err_chi_factor": 1.0 if factor is None else float(factor),
    }


def _band_voronoi_background(header):
    """Sky background term of Voronoi bins (0.19), per pixel of the bin map.

    A bin of N pixels gets the variance ``sky_pixel_variance N + (sky_coherent N)^2``, a
    Total ``sky_pixel_variance N + (sky_zero_level N)^2``.
    """
    independent = _finite_float(_header_get(header, "SIGBUC"))
    coherent = _finite_float(_header_get(header, "SIGBCOH"))
    zero_level = _finite_float(_header_get(header, "DELTA0C"))
    sigma_b = _finite_float(_header_get(header, "SIGBGRID"))
    if independent is None and sigma_b is not None:
        # Images whose sky step ran before 0.19: only the single-pixel scatter is known.
        from_header = str(_header_get(header, "SIGBSRC") or "").strip() == "header"
        independent, coherent = (0.0, sigma_b) if from_header else (sigma_b ** 2, 0.0)
        zero_level = coherent
        emit_alert(
            "the sky step of these images ran before Spec7DT 0.19 and did not measure the "
            "coherent sky error; the Voronoi bin errors use "
            + ("the header sigma_b as coherent" if from_header
               else "sigma_b as independent between pixels, so they may be too small")
            + ". Run the background step again",
            context=str(_header_get(header, "OBJECT") or "voronoi"),
            dedupe_key=("voronoi-old-sky-term", from_header),
        )
    return {
        "sky_pixel_variance": independent,
        "sky_coherent": coherent,
        "sky_zero_level": zero_level,
    }


def _has_background_term(band_model, voronoi=False):
    keys = ("sky_pixel_variance", "sky_coherent") if voronoi else ("sigma_b",)
    return any(band_model.get(key) for key in keys) or (
        float(band_model.get("err_chi_factor") or 1.0) != 1.0
    )


def _background_variance(band_model, n_pixels=None):
    """Sky variance per row: sigma_b^2, or c1 N + c2 N^2 for Voronoi bins of N pixels."""
    if n_pixels is None:
        return float(band_model.get("sigma_b") or 0.0) ** 2
    n_pixels = np.asarray(n_pixels, dtype=np.float64)
    return (
        float(band_model.get("sky_pixel_variance") or 0.0) * n_pixels
        + (float(band_model.get("sky_coherent") or 0.0) * n_pixels) ** 2
    )


def _apply_background_term(stat, band_model, n_pixels=None):
    """Bin errors with the sky background term: sqrt(f^2 s^2 + sigma_b^2) (0.18)."""
    if not _has_background_term(band_model, n_pixels is not None):
        return stat
    factor = float(band_model.get("err_chi_factor") or 1.0)
    return np.sqrt((factor * stat) ** 2 + _background_variance(band_model, n_pixels))


def _band_zero_point(header):
    """Zero point the unit conversion used (``ZPKEY``/``ZPUSED``/``EZPKEY``/``EZPUSED`` cards).

    ``zp_key`` is ``None`` for bands converted without a header zero point.
    """
    zp_key = _header_get(header, "ZPKEY")
    if not zp_key:
        return {"zp_key": None, "zp_used": None, "ezp_key": None, "ezp_used": None}
    ezp_key = _header_get(header, "EZPKEY")
    return {
        "zp_key": str(zp_key),
        "zp_used": _finite_float(_header_get(header, "ZPUSED")),
        "ezp_key": str(ezp_key) if ezp_key else None,
        "ezp_used": _finite_float(_header_get(header, "EZPUSED")),
    }


def _systematic_fraction_sq(band_model):
    return float(band_model.get("f_sys_plane") or 0.0) ** 2 + float(
        band_model.get("f_sys_group") or 0.0
    ) ** 2


def _catalog_error_model(galaxy_models, column_names, config):
    """Key the raw band models by the adapted (renamed) catalogue columns."""
    galaxies = {}
    for galaxy, galaxy_model in galaxy_models.items():
        bands = {}
        for raw_flux, band_model in galaxy_model["bands"].items():
            entry = dict(band_model)
            entry["error_column"] = column_names.get(f"{raw_flux}_err", f"{raw_flux}_err")
            bands[column_names.get(raw_flux, raw_flux)] = entry
        galaxies[galaxy] = {
            **{key: value for key, value in galaxy_model.items() if key != "bands"},
            "shape": list(galaxy_model["shape"]),
            "bands": bands,
        }
    return ErrorModelMetadata(
        version=ERROR_MODEL_VERSION,
        systematic_errors=bool(config.systematic_errors),
        correlated_totals=bool(config.correlated_totals),
        galaxies=galaxies,
    )


def catalog_error_model(source):
    """Return the error-model metadata of a DataFrame or CatalogFrame, or ``None``."""
    if source is None:
        return None
    filter_metadata = getattr(source, "filter_metadata", None)
    if hasattr(filter_metadata, "get") and filter_metadata.get(ERROR_MODEL_KEY):
        return filter_metadata[ERROR_MODEL_KEY]
    frame = getattr(source, "data", source)
    attrs = getattr(frame, "attrs", None)
    if hasattr(attrs, "get") and attrs.get(ERROR_MODEL_KEY):
        return attrs[ERROR_MODEL_KEY]
    return None


def _legacy_error_columns(columns):
    """Error columns of a catalogue without error-model metadata.

    ``<flux>_err`` (CIGALE/native names) and ``E_<x>`` paired with ``F_<x>``
    (EAZY names) are errors; 0.16 summed ``E_`` columns linearly.
    """
    names = set(columns)
    errors = set()
    for column in columns:
        name = str(column)
        if name.endswith("_err"):
            errors.add(column)
        elif name.startswith("E_") and f"F_{name[2:]}" in names:
            errors.add(column)
    return errors


def _pixel_indices(identifiers, shape):
    """Flat pixel index of every ``<galaxy>_<pixel>`` row (validated against ``shape``)."""
    indices = []
    for identifier in identifiers:
        match = _PIXEL_ID_PATTERN.fullmatch(str(identifier))
        indices.append(-1 if match is None else int(match.group("pixel")))
    indices = np.asarray(indices, dtype=np.int64)
    ny, nx = (int(value) for value in shape)
    if np.any((indices < 0) | (indices >= ny * nx)):
        raise ValueError(f"Pixel IDs fall outside the catalogue image shape {ny}x{nx}.")
    if pd.Index(indices).has_duplicates:
        raise ValueError("Pixel IDs must be unique to compute correlated total errors.")
    return indices


def _recover_statistical_error(flux, error, fraction_sq):
    """sqrt(max(err^2 - f^2 F^2, 0)); rows without a finite flux keep ``err``."""
    if fraction_sq <= 0:
        return error
    stat = error.copy()
    has_flux = np.isfinite(flux) & np.isfinite(error)
    stat[has_flux] = np.sqrt(np.maximum(
        error[has_flux] ** 2 - fraction_sq * flux[has_flux] ** 2, 0.0
    ))
    return stat


def _recover_propagated_error(flux, error, band_model, n_pixels=None):
    """Statistical error before the sky background term (rho-propagated part only)."""
    stat = _recover_statistical_error(flux, error, _systematic_fraction_sq(band_model))
    if not _has_background_term(band_model, n_pixels is not None):
        return stat
    factor = float(band_model.get("err_chi_factor") or 1.0)
    variance = np.maximum(stat ** 2 - _background_variance(band_model, n_pixels), 0.0)
    return np.sqrt(variance) / factor


def _band_rho(band_model):
    return np.asarray(band_model.get("rho") or [[1.0]], dtype=np.float64)


def _is_white(rho):
    return rho.size == 1 or not np.any(np.delete(rho.ravel(), rho.size // 2))


def _modelled_total_error(flux, error, pixel_index, shape, band_model, correlated,
                          label="total", voronoi=None, pixel_error=None):
    """Integrated error: hypot(s_T, sqrt(f_p^2 + f_g^2) |F_T|) with correlated s_T.

    With the sky background term (0.18) ``s_T^2 = f^2 s_rho^2 + (N delta0)^2``:
    the per-bin sigma_b is replaced by the zero-level term of the N summed bins
    (Voronoi bins: :func:`_total_zero_level`).
    ``voronoi`` (:class:`_VoronoiRows`) gives the 2-D geometry of Voronoi bins and
    ``pixel_error`` the errors of their pixels.
    """
    fraction_sq = _systematic_fraction_sq(band_model)
    n_pixels = None if voronoi is None else voronoi.n_pixels
    stat = _recover_propagated_error(flux, error, band_model, n_pixels)
    rho = _band_rho(band_model)
    white_variance = float(np.nansum(stat ** 2))
    stat_total = float(np.sqrt(white_variance))
    if correlated and not _is_white(rho):
        if voronoi is not None:
            variance = voronoi.total_variance(stat, band_model, rho, pixel_error)
        else:
            ny, nx = (int(value) for value in shape)
            valid = np.isfinite(stat)
            sigma = np.full(ny * nx, np.nan, dtype=np.float64)
            sigma[pixel_index[valid]] = stat[valid]
            variance = region_variance(sigma.reshape(ny, nx), None, rho, clip=False)
        if np.isfinite(variance) and (variance > 0 or white_variance == 0):
            stat_total = float(np.sqrt(max(variance, 0.0)))
        else:
            # A rho that is not positive definite (allowed) gave a non-positive
            # aperture variance: keep the white sum rather than a zero error.
            emit_alert(
                f"correlated total variance is {variance:.3g} (rho not positive definite "
                f"over this region); the white quadrature sum is used instead, so the "
                "total error may be too small",
                context=label,
                dedupe_key=("total-nonpositive-variance", label),
            )
    stat_total = _total_background_term(stat_total, stat, band_model, n_pixels)
    flux_total = float(np.nansum(flux))
    sys_total = float(np.sqrt(fraction_sq)) * abs(flux_total)
    return stat_total if sys_total == 0 else float(np.hypot(stat_total, sys_total))


def _total_zero_level(stat, band_model, n_pixels=None):
    """(N delta0) of a Total row: N summed bins with a finite error (0 without the term).

    For Voronoi bins N counts the pixels of the bins (``n_pixels`` per row), and the
    independent part of the sky error adds ``c1 N`` in quadrature.
    """
    valid = np.isfinite(stat)
    if n_pixels is None:
        return float(np.count_nonzero(valid)) * float(band_model.get("delta0") or 0.0)
    count = float(np.sum(n_pixels[valid]))
    return math.sqrt(
        float(band_model.get("sky_pixel_variance") or 0.0) * count
        + (float(band_model.get("sky_zero_level") or 0.0) * count) ** 2
    )


def _total_background_term(stat_total, stat, band_model, n_pixels=None):
    factor = float(band_model.get("err_chi_factor") or 1.0)
    zero_level = _total_zero_level(stat, band_model, n_pixels)
    if factor == 1.0 and zero_level == 0.0:
        return stat_total
    return float(np.hypot(factor * stat_total, zero_level))


def error_components(source, *, error_model=None, invalid_values=(99.0, -99.0)):
    """Split catalogue errors into statistical and systematic components.

    ``source`` is a catalogue DataFrame (with ``attrs[ERROR_MODEL_KEY]``) or a
    ``CatalogFrame``; ``error_model`` overrides the attached metadata (e.g. from
    :func:`read_catalog_error_model`). Returns a long DataFrame with columns
    ``id, column, flux, error, stat, sys_plane, sys_group, group, detector``;
    ``sys_plane = f_sys_plane |F|`` and ``sys_group = f_sys_group |F|``. Rows
    whose flux or error is invalid have NaN components. ``<galaxy>_Total`` rows
    are decomposed the same way.

    When a band has the sky background term (0.18), a ``background`` column is
    added: ``sigma_b`` for bin rows and ``N delta0`` for Total rows (Voronoi bins:
    ``sqrt(c1 N + c2 N^2)`` for N pixels), with ``stat`` the remaining statistical part (``error^2 = stat^2 + background^2 +
    sys_plane^2 + sys_group^2``).
    """
    model = error_model if error_model is not None else catalog_error_model(source)
    if not model:
        raise ValueError(
            "The catalogue has no Spec7DT error-model metadata; build it with "
            "Spec7DT 0.17+ or pass error_model=."
        )
    frame = getattr(source, "data", source)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("source must be a pandas.DataFrame or a CatalogFrame.")
    row_galaxies = catalog_row_galaxies(frame)
    invalid_numbers = np.asarray(tuple(invalid_values), dtype=float)

    def clean(column, mask):
        values = pd.to_numeric(frame.loc[mask, column], errors="coerce").to_numpy(dtype=float)
        bad = ~np.isfinite(values)
        if invalid_numbers.size:
            bad |= np.isin(values, invalid_numbers)
        values[bad] = np.nan
        return values

    pieces = []
    with_background = False
    for galaxy, galaxy_model in model.get("galaxies", {}).items():
        mask = (row_galaxies == galaxy).to_numpy()
        if not mask.any():
            continue
        identifiers = frame.loc[mask, "id"].astype(str).to_numpy()
        is_total = np.array([bool(_TOTAL_ID_PATTERN.fullmatch(name)) for name in identifiers])
        n_pixels = None
        if galaxy_model.get("bin_mode") == "voronoi":
            n_pixels = _voronoi_rows(
                galaxy_model, _pixel_indices(identifiers[~is_total], galaxy_model["shape"])
            ).n_pixels
        for flux_column, band_model in galaxy_model.get("bands", {}).items():
            error_column = band_model.get("error_column")
            if flux_column not in frame.columns or error_column not in frame.columns:
                continue
            flux = clean(flux_column, mask)
            error = clean(error_column, mask)
            invalid = ~(np.isfinite(flux) & np.isfinite(error))
            flux[invalid] = np.nan
            error[invalid] = np.nan
            stat = _recover_statistical_error(flux, error, _systematic_fraction_sq(band_model))
            background = np.zeros_like(stat)
            keys = ("sigma_b", "delta0") if n_pixels is None else (
                "sky_pixel_variance", "sky_coherent", "sky_zero_level"
            )
            if any(band_model.get(key) for key in keys):
                with_background = True
                background[~is_total] = np.sqrt(_background_variance(band_model, n_pixels))
                background[is_total] = _total_zero_level(error[~is_total], band_model, n_pixels)
                background[invalid] = np.nan
                stat = np.sqrt(np.maximum(stat ** 2 - background ** 2, 0.0))
            pieces.append(pd.DataFrame({
                "id": identifiers,
                "column": flux_column,
                "flux": flux,
                "error": error,
                "stat": stat,
                "background": background,
                "sys_plane": float(band_model.get("f_sys_plane") or 0.0) * np.abs(flux),
                "sys_group": float(band_model.get("f_sys_group") or 0.0) * np.abs(flux),
                "group": band_model.get("group"),
                "detector": band_model.get("detector"),
            }))
    columns = ["id", "column", "flux", "error", "stat", "sys_plane", "sys_group", "group", "detector"]
    if with_background:
        columns.insert(columns.index("stat") + 1, "background")
    if not pieces:
        return pd.DataFrame(columns=columns)
    return pd.concat(pieces, ignore_index=True)[columns]


def _error_model_hdus(error_model, galaxies, filter_columns, completeness=None):
    """One ``<GAL>_ERRMODEL`` table per galaxy (band fractions, group, rho).

    ``completeness`` (``{galaxy: {flux_column: record}}``, see
    :func:`add_total_flux_rows`) fills the ``total_*`` columns.
    """
    hdus = []
    for galaxy in galaxies:
        galaxy_model = error_model.get("galaxies", {}).get(galaxy)
        if not galaxy_model:
            continue
        bands = galaxy_model.get("bands", {})
        galaxy_completeness = dict((completeness or {}).get(galaxy) or {})
        rows = []
        for observatory, band, flux_column, error_column in filter_columns[galaxy]:
            band_model = bands.get(flux_column)
            if band_model is None:
                continue
            rho = _band_rho(band_model)
            detector = band_model.get("detector")
            rows.append({
                "flux_column": str(flux_column),
                "error_column": str(error_column),
                "observatory": str(observatory),
                "band": str(band),
                "group": str(band_model.get("group", "")),
                "detector": -1 if detector is None else int(detector),
                "f_sys_plane": float(band_model.get("f_sys_plane") or 0.0),
                "f_sys_group": float(band_model.get("f_sys_group") or 0.0),
                "f_sys": float(np.sqrt(_systematic_fraction_sq(band_model))),
                "rho_total": float(band_model.get("rho_total", rho.sum())),
                "NCORRF3": float(NoiseCorrelation(rho).block_factor(3)),
                "fraction_source": str(band_model.get("fraction_source", "")),
                "rho_source": str(band_model.get("rho_source") or ""),
                "rho_reason": str(band_model.get("rho_reason") or ""),
                "rho": json.dumps(rho.tolist()),
                # Zero point used for the unit conversion ("" / NaN when none).
                "zp_key": str(band_model.get("zp_key") or ""),
                "zp_used": _nan_if_none(band_model.get("zp_used")),
                "ezp_key": str(band_model.get("ezp_key") or ""),
                "ezp_used": _nan_if_none(band_model.get("ezp_used")),
                # _err / NOISECOR cards of the product ("{}" when none; Spec7DT 0.18).
                "product_noise": json.dumps(band_model.get("product_noise") or {}),
                # Sky background term (NaN / "" / 1 when not used; Spec7DT 0.18).
                "sigma_b": _nan_if_none(band_model.get("sigma_b")),
                "sigma_b_source": str(band_model.get("sigma_b_source") or ""),
                "delta0": _nan_if_none(band_model.get("delta0")),
                "err_chi_factor": float(band_model.get("err_chi_factor") or 1.0),
                # Galactic extinction (Spec7DT 0.18.3): ext_status is the EXTCORR text,
                # "none: <reason>" for a skipped band and "" when dereddening did not run;
                # the others are NaN / "" when the band was not corrected.
                "ext_status": str(band_model.get("ext_status") or ""),
                "ext_ebv": _nan_if_none(band_model.get("ext_ebv")),
                "ext_map": str(band_model.get("ext_map") or ""),
                "ext_amag": _nan_if_none(band_model.get("ext_amag")),
                # Catalogue S/N cut (NaN: none; Spec7DT 0.19).
                "min_snr": _nan_if_none(band_model.get("min_snr")),
                # Sum of all valid Voronoi bins and their sky term per pixel (only for
                # Voronoi-binned galaxies).
                **({
                    "voronoi_total_stat": _nan_if_none(band_model.get("voronoi_total_stat")),
                    "voronoi_n_valid": int(band_model.get("voronoi_n_valid") or 0),
                    **{key: _nan_if_none(band_model.get(key)) for key in _VORONOI_SKY_KEYS},
                } if galaxy_model.get("bin_mode") == "voronoi" else {}),
                # Total-row completeness (0 / NaN / False / "" when the band has no own
                # invalid rows or no Total was made; Spec7DT 0.18.1).
                **_completeness_columns(galaxy_completeness.get(flux_column)),
            })
        if not rows:
            continue
        hdu = fits.table_to_hdu(Table(rows=rows))
        hdu.name = f"{_safe_output_component(galaxy).upper()}{ERROR_MODEL_EXTNAME_SUFFIX}"
        # Not 'GALAXY': catalogue readers collect every table with a GALAXY card.
        hdu.header["EMGAL"] = (str(galaxy), "Galaxy of this error-model table")
        hdu.header["EMVER"] = (int(error_model.get("version", ERROR_MODEL_VERSION)), "Error-model version")
        hdu.header["EMNY"] = (int(galaxy_model["shape"][0]), "Catalogue image rows")
        hdu.header["EMNX"] = (int(galaxy_model["shape"][1]), "Catalogue image columns")
        if galaxy_model.get("bin_mode") == "voronoi":
            hdu.header["EMBINMOD"] = ("VORONOI", "Rows are Voronoi bins of the BINMAP HDU")
            hdu.header["EMNY2D"] = (int(galaxy_model["shape_2d"][0]), "Bin map rows")
            hdu.header["EMNX2D"] = (int(galaxy_model["shape_2d"][1]), "Bin map columns")
        hdu.header["EMSYSERR"] = (
            bool(error_model.get("systematic_errors", True)), "Systematic terms in _err"
        )
        hdu.header["EMCORTOT"] = (
            bool(error_model.get("correlated_totals", True)), "Correlated total errors"
        )
        thresholds = {
            record.get("threshold_sigma") for record in galaxy_completeness.values()
        }
        if len(thresholds) == 1:
            threshold = thresholds.pop()
            hdu.header["EMTOTSIG"] = (
                -1.0 if threshold is None else float(threshold),
                "Total excluded above this missing/error (-1 none)",
            )
        hdus.append(hdu)
    return hdus


def _float_or_nan(value):
    """``float(value)`` keeping inf; NaN for ``None``."""
    return np.nan if value is None else float(value)


def _completeness_columns(record):
    record = record or {}
    return {
        "total_own_invalid": int(record.get("own_invalid_rows") or 0),
        "total_missing_fraction": _float_or_nan(record.get("missing_fraction")),
        "total_missing_sigma": _float_or_nan(record.get("missing_sigma")),
        "total_excluded": bool(record.get("excluded", False)),
        "total_references": ",".join(record.get("references") or []),
    }


def _nan_if_none(value):
    number = _finite_float(value)
    return np.nan if number is None else number


def _zero_point_from_row(row, colnames):
    """Zero-point fields of one ``_ERRMODEL`` row (absent before Spec7DT 0.17 ZP_TOT support)."""
    if "zp_key" not in colnames:
        return {}
    return {
        "zp_key": str(row["zp_key"]).strip() or None,
        "zp_used": _finite_float(row["zp_used"]),
        "ezp_key": str(row["ezp_key"]).strip() or None,
        "ezp_used": _finite_float(row["ezp_used"]),
    }


def read_catalog_error_model(path):
    """Rebuild the error-model metadata from the ``*_ERRMODEL`` HDUs of a FITS catalogue.

    Returns ``None`` for catalogues written without an error model (Spec7DT <= 0.16).
    """
    from ..division.voronoi import voronoi_results_from_hdul

    galaxies = {}
    flags = {"version": ERROR_MODEL_VERSION, "systematic_errors": True, "correlated_totals": True}
    with fits.open(path, memmap=False) as hdul:
        voronoi = voronoi_results_from_hdul(hdul)
        for hdu in hdul[1:]:
            if not str(hdu.name).upper().endswith(ERROR_MODEL_EXTNAME_SUFFIX):
                continue
            if "EMGAL" not in hdu.header:
                continue
            flags = {
                "version": int(hdu.header.get("EMVER", ERROR_MODEL_VERSION)),
                "systematic_errors": bool(hdu.header.get("EMSYSERR", True)),
                "correlated_totals": bool(hdu.header.get("EMCORTOT", True)),
            }
            bands = {}
            table = Table(hdu.data)
            for row in table:
                detector = int(row["detector"])
                bands[str(row["flux_column"])] = {
                    "observatory": str(row["observatory"]),
                    "band": str(row["band"]),
                    "error_column": str(row["error_column"]),
                    "f_sys_plane": float(row["f_sys_plane"]),
                    "f_sys_group": float(row["f_sys_group"]),
                    "group": str(row["group"]),
                    "detector": None if detector < 0 else detector,
                    "rho": json.loads(str(row["rho"])),
                    "rho_total": float(row["rho_total"]),
                    "fraction_source": str(row["fraction_source"]),
                    **_rho_source_from_row(row, table.colnames),
                    **_zero_point_from_row(row, table.colnames),
                    **_product_noise_from_row(row, table.colnames),
                    **_background_term_from_row(row, table.colnames),
                    **_extinction_from_row(row, table.colnames),
                    **_min_snr_from_row(row, table.colnames),
                    **_voronoi_total_from_row(row, table.colnames),
                }
            galaxy = str(hdu.header["EMGAL"])
            galaxy_voronoi = None
            if str(hdu.header.get("EMBINMOD", "")).strip().upper() == "VORONOI":
                if galaxy not in voronoi:
                    raise ValueError(
                        f"{path}: the error model of '{galaxy}' is for Voronoi bins, but the "
                        "file has no bin map (VORBIN and BINMAP HDUs)."
                    )
                galaxy_voronoi = voronoi[galaxy]
            galaxies[galaxy] = {
                "shape": [int(hdu.header["EMNY"]), int(hdu.header["EMNX"])],
                **_voronoi_galaxy_model(galaxy_voronoi),
                "bands": bands,
            }
    if not galaxies:
        return None
    return ErrorModelMetadata(flags, galaxies=galaxies)


def _rho_source_from_row(row, colnames):
    """rho_source/rho_reason of an ERRMODEL row (columns absent before 0.17.1)."""
    values = {}
    for name in ("rho_source", "rho_reason"):
        value = str(row[name]).strip() if name in colnames else ""
        values[name] = value or None
    return values


def _product_noise_from_row(row, colnames):
    """product_noise of an ERRMODEL row (column absent before 0.18)."""
    if "product_noise" not in colnames:
        return {}
    text = str(row["product_noise"]).strip()
    try:
        value = json.loads(text) if text else {}
    except ValueError:
        value = {}
    return {"product_noise": value if isinstance(value, dict) else {}}


def _background_term_from_row(row, colnames):
    """Sky background term of an ERRMODEL row (columns absent before 0.18)."""
    if "sigma_b" not in colnames:
        return {}
    return {
        "sigma_b": _finite_float(row["sigma_b"]),
        "sigma_b_source": str(row["sigma_b_source"]).strip() or None,
        "delta0": _finite_float(row["delta0"]),
        "err_chi_factor": float(row["err_chi_factor"]),
    }


def _extinction_from_row(row, colnames):
    """Galactic extinction of an ERRMODEL row (columns absent before 0.18.3)."""
    if "ext_status" not in colnames:
        return {}
    return {
        "ext_status": str(row["ext_status"]).strip() or None,
        "ext_ebv": _finite_float(row["ext_ebv"]),
        "ext_map": str(row["ext_map"]).strip() or None,
        "ext_amag": _finite_float(row["ext_amag"]),
    }


def _min_snr_from_row(row, colnames):
    """Catalogue S/N cut of an ERRMODEL row (column absent before 0.19)."""
    if "min_snr" not in colnames:
        return {}
    return {"min_snr": _finite_float(row["min_snr"])}


def _voronoi_total_from_row(row, colnames):
    """Voronoi total of an ERRMODEL row (columns only for Voronoi-binned galaxies)."""
    if "voronoi_total_stat" not in colnames:
        return {}
    return {
        "voronoi_total_stat": _finite_float(row["voronoi_total_stat"]),
        "voronoi_n_valid": int(row["voronoi_n_valid"]),
        **{key: _finite_float(row[key]) for key in _VORONOI_SKY_KEYS},
    }


def _galaxy_error_model(error_model, galaxy):
    """Single-galaxy copy of the metadata (used for per-galaxy sidecars)."""
    galaxy_model = (error_model or {}).get("galaxies", {}).get(galaxy)
    if not galaxy_model:
        return None
    return {
        "version": error_model.get("version", ERROR_MODEL_VERSION),
        "systematic_errors": error_model.get("systematic_errors", True),
        "correlated_totals": error_model.get("correlated_totals", True),
        "galaxies": {galaxy: galaxy_model},
    }


def add_total_flux_rows(
    df: pd.DataFrame,
    galaxy_metadata: dict | None = None,
    *,
    metadata_config: GalaxyMetadataConfig | dict | None = None,
    invalid_values: tuple[float, ...] = (99.0, -99.0),
    error_model: dict | None = None,
    incomplete_total_sigma: float | None = INCOMPLETE_TOTAL_SIGMA,
) -> pd.DataFrame:
    """Return a catalog copy with one integrated-flux row per galaxy.

    Pixel rows must use ``<galaxy>_<integer>`` IDs.  Manual metadata takes
    precedence over cached and live NED metadata.  Fluxes are summed over the
    rows present in ``df``.

    With error-model metadata (``error_model``, else ``df.attrs[ERROR_MODEL_KEY]``)
    a band's total error is ``hypot(s_T, sqrt(f_p^2 + f_g^2) |F_T|)``, where
    ``s_T^2 = sum_ij s_i s_j rho(i - j)`` over the surviving pixels and the
    statistical errors ``s`` are recovered from the catalogue errors. Without
    metadata, errors (``*_err`` and EAZY ``E_*``) are combined in quadrature.
    Other numeric catalog columns are summed.

    Bands of the error model with their own invalid rows (e.g. cube holes) miss
    the light of those rows. It is estimated from the nearest bands in wavelength
    that are valid there: the fraction of their light in those rows. When the
    missing light exceeds ``incomplete_total_sigma`` times the band's Total
    error, the band's Total flux and error are set invalid (0.18.1; ``None``
    keeps every Total). The estimates are in ``df.attrs[TOTAL_COMPLETENESS_KEY]``
    and in the ``total_*`` columns of the FITS ``<GAL>_ERRMODEL`` tables.
    """
    if "id" not in df.columns:
        raise ValueError("add_total_flux_rows requires an 'id' column.")
    if incomplete_total_sigma is not None and not float(incomplete_total_sigma) > 0:
        raise ValueError("incomplete_total_sigma must be positive or None")

    model = error_model if error_model is not None else catalog_error_model(df)
    result = df.copy(deep=True)
    total_mask = result["id"].astype(str).str.match(_TOTAL_ID_PATTERN)
    result = result.loc[~total_mask].copy()

    galaxies = []
    row_galaxies = []
    invalid_ids = []
    for identifier in result["id"].astype(str):
        match = _PIXEL_ID_PATTERN.fullmatch(identifier)
        if match is None:
            invalid_ids.append(identifier)
            row_galaxies.append(None)
            continue
        galaxy = match.group("galaxy")
        row_galaxies.append(galaxy)
        if galaxy not in galaxies:
            galaxies.append(galaxy)

    if invalid_ids:
        examples = ", ".join(repr(identifier) for identifier in invalid_ids[:3])
        raise ValueError(
            "Pixel IDs must use '<galaxy>_<integer>' format; "
            f"invalid examples: {examples}."
        )
    if not galaxies:
        raise ValueError("No pixel rows are available for total-flux calculation.")

    result["redshift"] = np.nan
    result["distance"] = np.nan
    row_galaxies = pd.Series(row_galaxies, index=result.index, dtype="object")

    resolver = GalaxyMetadataResolver(
        metadata=galaxy_metadata,
        config=_total_metadata_config(metadata_config),
    )
    invalid_numbers = np.asarray(tuple(invalid_values), dtype=float)
    numeric_columns = [
        column for column in result.columns
        if column not in {"id", "redshift", "distance"}
        and pd.api.types.is_numeric_dtype(result[column])
    ]

    legacy_errors = _legacy_error_columns(numeric_columns)
    correlated = bool((model or {}).get("correlated_totals", True))
    if not model and legacy_errors:
        emit_alert(
            "no Spec7DT error model is attached; total errors combine the error "
            "columns in quadrature as purely statistical. Spec7DT >= 0.17 errors "
            "include systematic terms: pass error_model=read_catalog_error_model(path) "
            "for a catalogue read from FITS, and use concat_catalogs() instead of "
            "pandas.concat (which drops differing DataFrame.attrs)",
            context="add_total_flux_rows",
            dedupe_key=("total-rows-no-error-model",),
        )
    unmodelled_errors = {}
    completeness = {}

    total_rows = []
    for galaxy in galaxies:
        galaxy_mask = row_galaxies == galaxy
        galaxy_model = (model or {}).get("galaxies", {}).get(galaxy) or {}
        modelled = {
            band_model["error_column"]: (flux_column, band_model)
            for flux_column, band_model in galaxy_model.get("bands", {}).items()
            if flux_column in numeric_columns
            and band_model.get("error_column") in numeric_columns
        }
        if model:
            for column in legacy_errors:
                if column not in modelled:
                    unmodelled_errors.setdefault(str(column), []).append(str(galaxy))
        redshift = resolver.get_redshift(galaxy)
        distance = resolver.get_distance(galaxy)
        result.loc[galaxy_mask, "redshift"] = (
            np.nan if redshift is None else redshift
        )
        result.loc[galaxy_mask, "distance"] = (
            np.nan if distance is None else distance
        )

        total_row = {column: np.nan for column in result.columns}
        total_row["id"] = f"{galaxy}_Total"
        total_row["redshift"] = np.nan if redshift is None else redshift
        total_row["distance"] = np.nan if distance is None else distance

        def cleaned(column):
            values = pd.to_numeric(
                result.loc[galaxy_mask, column], errors="coerce"
            ).to_numpy(dtype=float)
            invalid = ~np.isfinite(values)
            if invalid_numbers.size:
                invalid |= np.isin(values, invalid_numbers)
            values[invalid] = np.nan
            return values

        is_voronoi = bool(modelled) and galaxy_model.get("bin_mode") == "voronoi"
        needs_index = is_voronoi or (correlated and any(
            not _is_white(_band_rho(band_model)) for _, band_model in modelled.values()
        ))
        pixel_index = (
            _pixel_indices(result.loc[galaxy_mask, "id"], galaxy_model["shape"])
            if needs_index
            else None
        )
        voronoi = _voronoi_rows(galaxy_model, pixel_index) if is_voronoi else None
        for column in numeric_columns:
            values = cleaned(column)
            if column in modelled:
                flux_column, band_model = modelled[column]
                total_row[column] = _modelled_total_error(
                    cleaned(flux_column),
                    values,
                    pixel_index,
                    galaxy_model["shape"],
                    band_model,
                    correlated,
                    label=f"{galaxy}/{column}",
                    voronoi=voronoi,
                    pixel_error=getattr(model, "pixel_errors", {}).get((galaxy, flux_column)),
                )
            elif column in legacy_errors:
                total_row[column] = float(np.sqrt(np.nansum(values ** 2)))
            else:
                total_row[column] = float(np.nansum(values))

        if modelled:
            bands = [
                (flux_column, error_column, band_model.get("observatory"), band_model.get("band"))
                for error_column, (flux_column, band_model) in modelled.items()
            ]
            records = _total_completeness(
                bands,
                {flux_column: cleaned(flux_column) for flux_column, *_ in bands},
                total_row,
                incomplete_total_sigma,
            )
            for flux_column, error_column, *_ in bands:
                if records.get(flux_column, {}).get("excluded"):
                    total_row[flux_column] = np.nan
                    total_row[error_column] = np.nan
            completeness[galaxy] = records
            _report_total_completeness(galaxy, records, incomplete_total_sigma)

        total_rows.append(total_row)
        _report_total_invalid(df.attrs.get(INVALID_PIXELS_KEY), galaxy, numeric_columns)

    if unmodelled_errors:
        listed = ", ".join(
            f"{column} ({'/'.join(galaxies)})"
            for column, galaxies in sorted(unmodelled_errors.items())[:8]
        )
        emit_alert(
            f"{len(unmodelled_errors)} error columns have no band in the attached error "
            f"model ({listed}{', ...' if len(unmodelled_errors) > 8 else ''}); their totals "
            "are summed in quadrature, which averages any systematic term down. Renamed "
            "columns or catalogues of other runs need a matching error model "
            "(see concat_catalogs)",
            context="add_total_flux_rows",
            dedupe_key=("total-rows-unmodelled", tuple(sorted(unmodelled_errors))),
        )

    totals_df = pd.DataFrame(total_rows, columns=result.columns)
    df_return = pd.concat([result, totals_df], ignore_index=True, sort=False)
    df_return = df_return.fillna(-99.0)
    df_return.attrs = dict(df.attrs)
    if model:
        df_return.attrs[ERROR_MODEL_KEY] = (
            model if isinstance(model, ErrorModelMetadata) else ErrorModelMetadata(model)
        )
    if completeness:
        df_return.attrs[TOTAL_COMPLETENESS_KEY] = completeness
    return df_return


def _report_total_invalid(invalid_pixels, galaxy, columns):
    """Alert when a Total row sums bands over different pixel sets (0.18, P3)."""
    entries = dict((invalid_pixels or {}).get(galaxy) or {})
    entries = {name: value for name, value in entries.items() if name in columns}
    if not entries:
        return
    listed = ", ".join(
        f"{name} {value['invalid']} px "
        f"(valid {100.0 * (1.0 - value['invalid'] / max(1, value['rows'])):.3g} %)"
        for name, value in sorted(entries.items(), key=lambda item: -item[1]["invalid"])[:8]
    )
    more = ", ..." if len(entries) > 8 else ""
    emit_alert(
        f"the Total row sums {len(entries)} bands without their invalid pixels, so those "
        f"bands cover fewer pixels than the others and the Total colours are biased: "
        f"{listed}{more}",
        context=f"add_total_flux_rows {galaxy}",
        dedupe_key=("total-rows-invalid", galaxy),
    )


def _band_wavelength(observatory, band):
    """Pivot wavelength [Angstrom] of a band, for choosing neighbours, or ``None``.

    Registered filter curve first; else a 7DT/SPHEREx-style name ``m<nm>[w]``.
    """
    if observatory is not None and band is not None:
        try:
            from ..handlers.filter_handler import Filters

            curve = Filters.get_filter(name=f"{observatory}.{band}")
            pivot = float(curve.get_properties().pivot_wavelength)
            if np.isfinite(pivot) and pivot > 0:
                return pivot
        except (KeyError, ValueError, AttributeError, TypeError):
            pass
    match = re.fullmatch(r"m(\d+(?:\.\d+)?)w?", str(band or "").strip())
    return 10.0 * float(match.group(1)) if match else None


def _total_completeness(bands, flux, total_row, threshold):
    """Missing light of the Total rows of bands with their own invalid rows (0.18.1).

    ``bands`` lists ``(flux_column, error_column, observatory, band)``; ``flux``
    maps flux columns to the galaxy's values with NaN for invalid rows. A band's
    own invalid rows are those not invalid in ``_COMMON_INVALID_FRACTION`` of
    the bands. The fraction of light in them is taken from up to
    ``_REFERENCE_BANDS`` bands nearest in wavelength that are valid there, as
    ``sum(max(F_ref, 0) over own rows) / sum(max(F_ref, 0))``. The missing light
    is ``T f / (1 - f)``; it is compared with the band's Total error.
    """
    names = [flux_column for flux_column, *_ in bands]
    if len(names) < 2:
        return {}
    invalid = np.vstack([~np.isfinite(flux[name]) for name in names])
    common = invalid.mean(axis=0) >= _COMMON_INVALID_FRACTION
    errors = {flux_column: error_column for flux_column, error_column, *_ in bands}
    wavelengths = {flux_column: _band_wavelength(obs, band) for flux_column, _, obs, band in bands}
    positive = {
        name: np.clip(np.nan_to_num(flux[name], nan=0.0), 0.0, None) for name in names
    }
    records = {}
    for index, name in enumerate(names):
        own = invalid[index] & ~common
        if not own.any():
            continue
        record = {
            "own_invalid_rows": int(own.sum()),
            "rows": int(np.count_nonzero(~common)),
            "references": [],
            "missing_fraction": None,
            "missing_flux": None,
            "missing_sigma": None,
            "excluded": False,
            "threshold_sigma": None if threshold is None else float(threshold),
            "unchecked_reason": None,
        }
        records[name] = record
        wavelength = wavelengths.get(name)
        if not wavelength:
            record["unchecked_reason"] = "no wavelength"
            continue
        candidates = sorted(
            (other for other in names if other != name and wavelengths.get(other)),
            key=lambda other: abs(np.log(wavelengths[other] / wavelength)),
        )
        fractions = []
        for other in candidates:
            other_index = names.index(other)
            if invalid[other_index][own].mean() > _REFERENCE_MAX_INVALID:
                continue
            usable = ~invalid[other_index] & ~common
            light = float(positive[other][usable].sum())
            if light <= 0:
                continue
            fractions.append(float(positive[other][usable & own].sum()) / light)
            record["references"].append(str(other))
            if len(fractions) == _REFERENCE_BANDS:
                break
        if not fractions:
            record["unchecked_reason"] = "no valid neighbour"
            continue
        fraction = float(np.mean(fractions))
        total = float(total_row.get(name, np.nan))
        error = float(total_row.get(errors[name], np.nan))
        if not np.isfinite(total):
            record["unchecked_reason"] = "no Total"
            continue
        missing = float("inf") if fraction >= 1.0 else total * fraction / (1.0 - fraction)
        if np.isfinite(error) and error > 0:
            sigma = abs(missing) / error
        else:
            sigma = float("inf") if missing != 0 else 0.0
        record.update(
            missing_fraction=fraction,
            missing_flux=missing,
            missing_sigma=sigma,
            excluded=bool(threshold is not None and sigma > float(threshold)),
        )
    return records


def _report_total_completeness(galaxy, records, threshold):
    """Alerts for Total rows excluded or not checked by the completeness rule (0.18.1)."""
    if not records:
        return
    def label(name, record):
        return (
            f"{name} ({100.0 * record['missing_fraction']:.3g} % missing, "
            f"{record['missing_sigma']:.2g} sigma)"
        )
    excluded = [(name, record) for name, record in records.items() if record["excluded"]]
    unchecked = [
        name for name, record in records.items()
        if record["unchecked_reason"] == "no valid neighbour"
    ]
    unknown = [
        name for name, record in records.items()
        if record["missing_sigma"] is None and name not in unchecked
    ]
    if excluded:
        excluded.sort(key=lambda item: -item[1]["missing_sigma"])
        listed = ", ".join(label(name, record) for name, record in excluded[:8])
        emit_alert(
            f"{len(excluded)} bands miss more than {threshold:g} Total error of light in their "
            f"own invalid rows (estimated from neighbouring bands); their Total flux and error "
            f"are set invalid: {listed}{', ...' if len(excluded) > 8 else ''}. "
            "incomplete_total_sigma=None keeps them",
            context=f"add_total_flux_rows {galaxy}",
            dedupe_key=("total-rows-incomplete", galaxy, tuple(name for name, _ in excluded)),
        )
    if unchecked:
        emit_alert(
            f"{len(unchecked)} bands have their own invalid rows but no neighbouring band valid "
            f"there, so the light missing from their Total row is not estimated and the Total "
            f"is kept: {', '.join(unchecked[:8])}{', ...' if len(unchecked) > 8 else ''}",
            context=f"add_total_flux_rows {galaxy}",
            dedupe_key=("total-rows-unchecked", galaxy, tuple(unchecked)),
        )
    if unknown:
        emit_detail(
            f"{galaxy}: the missing Total light of {', '.join(unknown[:8])}"
            f"{', ...' if len(unknown) > 8 else ''} is not estimated (no wavelength or no Total)"
        )
    kept = len(records) - len(excluded) - len(unchecked) - len(unknown)
    if kept:
        emit_detail(
            f"{galaxy}: {kept} bands with their own invalid rows keep their Total "
            + (
                f"(estimated missing light <= {threshold:g} Total error)"
                if threshold is not None
                else "(incomplete_total_sigma=None)"
            )
        )


def concat_catalogs(catalogs, **concat_kwargs) -> pd.DataFrame:
    """``pandas.concat`` of catalogue DataFrames (or CatalogFrames) keeping the error model.

    ``pandas.concat`` drops ``DataFrame.attrs`` that differ between inputs, so the
    per-galaxy error models of separate runs would be lost and total errors would
    fall back to a purely statistical quadrature sum. The models are merged here;
    a galaxy present in two catalogues must have the same model, and the
    ``systematic_errors``/``correlated_totals`` flags must agree.
    """
    catalogs = list(catalogs)
    frames = [getattr(catalog, "data", catalog) for catalog in catalogs]
    result = pd.concat(frames, **concat_kwargs)
    extinction = {}
    for frame in frames:
        for galaxy, bands in dict(getattr(frame, "attrs", {}).get(EXTINCTION_KEY) or {}).items():
            extinction.setdefault(galaxy, {}).update(bands)
    if extinction:
        result.attrs[EXTINCTION_KEY] = extinction
    wavelength_tables = [
        table for table in (catalog_effective_wavelength(catalog) for catalog in catalogs)
        if table is not None
    ]
    if wavelength_tables:
        result.attrs[EFFECTIVE_WAVELENGTH_KEY] = EffectiveWavelengthTable.merged(wavelength_tables)
    models = [catalog_error_model(catalog) for catalog in catalogs]
    present = [model for model in models if model]
    if not present:
        return result
    if len(present) != len(models):
        emit_alert(
            f"{len(models) - len(present)} of {len(models)} catalogues have no error "
            "model; their bands are not modelled in the combined catalogue",
            context="concat_catalogs",
            dedupe_key=("concat-catalogs-missing-model",),
        )
    flags = {}
    for name in ("systematic_errors", "correlated_totals"):
        values = {bool(model.get(name, True)) for model in present}
        if len(values) > 1:
            raise ValueError(f"Cannot concatenate catalogues with different {name} settings.")
        flags[name] = values.pop()
    galaxies = {}
    for model in present:
        for galaxy, galaxy_model in model.get("galaxies", {}).items():
            if galaxy in galaxies and galaxies[galaxy] != galaxy_model:
                raise ValueError(
                    f"Galaxy {galaxy!r} appears in several catalogues with different error models."
                )
            galaxies[galaxy] = galaxy_model
    merged = ErrorModelMetadata(
        version=max(int(model.get("version", ERROR_MODEL_VERSION)) for model in present),
        galaxies=galaxies,
        **flags,
    )
    for model in present:
        merged.pixel_errors = {**merged.pixel_errors, **getattr(model, "pixel_errors", {})}
    result.attrs[ERROR_MODEL_KEY] = merged
    return result


def _total_metadata_config(
    metadata_config: GalaxyMetadataConfig | dict | None,
) -> GalaxyMetadataConfig:
    if isinstance(metadata_config, GalaxyMetadataConfig):
        return replace(
            metadata_config,
            remote_sources=("ned",),
            fallback_order=("manual", "cache", "remote"),
        )

    options = dict(metadata_config or {})
    options["remote_sources"] = ("ned",)
    options["fallback_order"] = ("manual", "cache", "remote")
    return GalaxyMetadataConfig(**options)


def catalog_row_galaxies(df: pd.DataFrame) -> pd.Series:
    """Return the galaxy represented by every supported catalog row ID."""
    if "id" not in df.columns:
        raise ValueError("Catalog requires an 'id' column.")

    galaxies = []
    invalid_ids = []
    for identifier in df["id"].astype(str):
        pixel_match = _PIXEL_ID_PATTERN.fullmatch(identifier)
        if pixel_match is not None:
            galaxies.append(pixel_match.group("galaxy"))
            continue
        if _TOTAL_ID_PATTERN.fullmatch(identifier):
            galaxies.append(identifier.removesuffix("_Total"))
            continue
        galaxies.append(None)
        invalid_ids.append(identifier)

    if invalid_ids:
        examples = ", ".join(repr(identifier) for identifier in invalid_ids[:3])
        raise ValueError(
            "Catalog IDs must use '<galaxy>_<integer>' or '<galaxy>_Total' "
            f"format; invalid examples: {examples}."
        )
    return pd.Series(galaxies, index=df.index, dtype="object")


def galaxy_filter_columns(image_set, galaxy: str, catalog_type: str):
    """Resolve current image keys to their adapted catalog flux/error columns."""
    if galaxy not in image_set.data:
        available = ", ".join(sorted(image_set.data)) or "none"
        raise ValueError(
            f"Galaxy '{galaxy}' is not present in GalaxyImageSet. "
            f"Available galaxies: {available}."
        )

    raw_columns = []
    keys = []
    for observatory, bands in image_set.data[galaxy].items():
        for band in bands:
            flux_column = f"{observatory}.{band}"
            error_column = f"{flux_column}_err"
            raw_columns.extend((flux_column, error_column))
            keys.append((observatory, band, flux_column, error_column))

    mapping = get_catalog_columns(catalog_type, raw_columns)
    resolved = []
    owners = {}
    for observatory, band, raw_flux, raw_error in keys:
        flux_column = mapping.get(raw_flux, raw_flux)
        error_column = mapping.get(raw_error, raw_error)
        pair = (flux_column, error_column)
        owner = f"{observatory}/{band}"
        if pair in owners and owners[pair] != owner:
            raise ValueError(
                f"Catalog adapter maps both {owners[pair]} and {owner} to "
                f"the same columns {pair}."
            )
        owners[pair] = owner
        resolved.append((observatory, band, flux_column, error_column))
    return resolved


def prepare_galaxy_catalogs(
    image_set,
    catalog_frame,
    *,
    include_total=False,
    galaxy_metadata=None,
    metadata_config=None,
    invalid_values=(99.0, -99.0),
    incomplete_total_sigma=INCOMPLETE_TOTAL_SIGMA,
):
    """Build per-galaxy catalog views using the image set's real filters."""
    df = catalog_frame.data
    if not isinstance(df, pd.DataFrame):
        raise TypeError("The stored pipeline catalog must be a pandas.DataFrame.")
    if not df.columns.is_unique:
        duplicates = sorted(set(df.columns[df.columns.duplicated()].astype(str)))
        raise ValueError(f"Catalog contains duplicate columns: {duplicates}.")

    work = (
        add_total_flux_rows(
            df,
            galaxy_metadata,
            metadata_config=metadata_config,
            invalid_values=invalid_values,
            error_model=catalog_error_model(catalog_frame),
            incomplete_total_sigma=incomplete_total_sigma,
        )
        if include_total
        else df.copy(deep=True)
    )
    completeness = work.attrs.get(TOTAL_COMPLETENESS_KEY) or {}
    row_galaxies = catalog_row_galaxies(work)
    catalog_galaxies = list(dict.fromkeys(row_galaxies.tolist()))
    missing_galaxies = sorted(set(catalog_galaxies) - set(image_set.data))
    if missing_galaxies:
        raise ValueError(
            "Catalog contains galaxies absent from GalaxyImageSet: "
            + ", ".join(missing_galaxies)
            + "."
        )

    result = {}
    filter_columns = {}
    for galaxy in sorted(catalog_galaxies):
        filters = galaxy_filter_columns(
            image_set,
            galaxy,
            catalog_frame.catalog_type,
        )
        missing_columns = sorted({
            column
            for _, _, flux_column, error_column in filters
            for column in (flux_column, error_column)
            if column not in work.columns
        })
        if missing_columns:
            raise ValueError(
                f"Catalog is missing expected columns for galaxy '{galaxy}': "
                + ", ".join(missing_columns)
                + "."
            )

        metadata_columns = [
            column for column in _CATALOG_METADATA_COLUMNS
            if column in work.columns
        ]
        measurement_columns = [
            column
            for _, _, flux_column, error_column in filters
            for column in (flux_column, error_column)
        ]
        result[galaxy] = (
            work.loc[row_galaxies == galaxy, metadata_columns + measurement_columns]
            .reset_index(drop=True)
            .copy()
        )
        if galaxy in completeness:
            result[galaxy].attrs[TOTAL_COMPLETENESS_KEY] = {galaxy: completeness[galaxy]}
        filter_columns[galaxy] = filters

    if not result:
        raise ValueError("No galaxy rows are available in the stored catalog.")
    return result, filter_columns


def _normalize_catalog_format(output_path: Path, output_format):
    aliases = {
        "fits": "fits",
        "fit": "fits",
        "fts": "fits",
        "ascii": "ascii.ecsv",
        "ecsv": "ascii.ecsv",
        "ascii.ecsv": "ascii.ecsv",
        "csv": "ascii.csv",
        "ascii.csv": "ascii.csv",
        "txt": "ascii.basic",
        "dat": "ascii.basic",
        "ascii.basic": "ascii.basic",
    }
    if output_format is None:
        suffix = output_path.suffix.lower().lstrip(".")
        if suffix not in aliases:
            raise ValueError(
                "Cannot infer catalog format; use a .fits, .ecsv, .csv, .txt, "
                "or .dat suffix, or pass format explicitly."
            )
        return aliases[suffix]

    key = str(output_format).strip().lower()
    if key not in aliases:
        raise ValueError(
            f"Unsupported catalog format '{output_format}'. "
            "Use fits, ascii.ecsv, ascii.csv, or ascii.basic."
        )
    return aliases[key]


def _safe_output_component(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "unknown"


def _selected_white_bands(image_set, galaxy, bands):
    try:
        observatories = image_set.data[galaxy]
    except (AttributeError, KeyError, TypeError) as exc:
        raise KeyError(f"Galaxy '{galaxy}' is not present in GalaxyImageSet.") from exc

    available = [
        (observatory, band)
        for observatory, observatory_bands in observatories.items()
        for band in observatory_bands
    ]
    if bands is None:
        return sorted(available, key=lambda item: (str(item[0]), str(item[1])))

    selected = []
    for item in bands:
        if isinstance(item, str):
            raise TypeError("bands entries must be (observatory, band) pairs, not strings")
        try:
            observatory, band = item
        except (TypeError, ValueError) as exc:
            raise TypeError("bands entries must be (observatory, band) pairs") from exc
        key = (observatory, band)
        if key not in available:
            raise KeyError(f"Band '{observatory}/{band}' is not available for {galaxy}.")
        if key not in selected:
            selected.append(key)

    if not selected:
        raise ValueError("At least one band is required to build a white image.")
    return selected


def _white_image_unit(image_set, selected_headers):
    catalog_frame = getattr(image_set, "last_catalog", None)
    catalog_units = getattr(catalog_frame, "units", {}) if catalog_frame is not None else {}
    tracked_unit = catalog_units.get("flux") if hasattr(catalog_units, "get") else None
    if tracked_unit is not None and str(tracked_unit).strip().lower() != "native":
        return str(tracked_unit).strip()

    header_units = [str(header.get("BUNIT", "")).strip() for header in selected_headers]
    if header_units and all(header_units) and len(set(header_units)) == 1:
        return header_units[0]

    raise ValueError(
        "White-image bands must have a known common flux unit. Run the pipeline "
        "with unit conversion enabled or provide consistent BUNIT headers."
    )


def _white_image_wcs(header, shape, context):
    try:
        normalized_shape = tuple(int(value) for value in shape)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: a positive 2-D image shape is required") from exc
    if (
        len(normalized_shape) != 2
        or any(value <= 0 for value in normalized_shape)
        or normalized_shape != tuple(shape)
    ):
        raise ValueError(f"{context}: a positive 2-D image shape is required")
    try:
        wcs = WCS(header, relax=True).celestial
    except Exception as exc:
        raise ValueError(f"{context}: celestial WCS could not be parsed ({exc})") from exc
    if wcs.pixel_n_dim != 2 or wcs.world_n_dim != 2:
        raise ValueError(f"{context}: a two-dimensional celestial WCS is required")
    return wcs


def _validate_white_image_alignment(reference_wcs, candidate_wcs, shape, context):
    height, width = shape
    x = np.asarray([0.0, width - 1.0, 0.0, width - 1.0, (width - 1.0) / 2.0])
    y = np.asarray([0.0, 0.0, height - 1.0, height - 1.0, (height - 1.0) / 2.0])
    try:
        world = reference_wcs.pixel_to_world(x, y)
        candidate_x, candidate_y = candidate_wcs.world_to_pixel(world)
        offset = np.hypot(candidate_x - x, candidate_y - y)
    except Exception as exc:
        raise ValueError(f"{context}: WCS alignment could not be checked ({exc})") from exc
    if not np.all(np.isfinite(offset)) or np.max(offset) > 1.0e-3:
        maximum = float(np.nanmax(offset)) if np.any(np.isfinite(offset)) else np.nan
        raise ValueError(
            f"{context}: WCS differs from the reference grid by up to {maximum:.6g} pixels"
        )


def write_white_image(
    image_set,
    output_path,
    *,
    galaxy,
    bands=None,
    overwrite=False,
):
    """Write a final-grid inverse-variance weighted diagnostic image.

    ``bands`` is an optional iterable of ``(observatory, band)`` pairs. Error
    arrays are interpreted as per-pixel standard deviations. The input image
    set is never modified.

    A Voronoi-binned galaxy gives the mean flux per pixel of each bin on the 2-D
    grid of the bin map, which is added as the ``BINMAP`` extension.
    """
    selected = _selected_white_bands(image_set, galaxy, bands)
    if not selected:
        raise ValueError(f"No bands are available for {galaxy}.")
    voronoi = _voronoi_binning(image_set, galaxy)

    entries = []
    for observatory, band in selected:
        context = f"{galaxy}/{observatory}/{band}"
        try:
            data = np.asarray(image_set.data[galaxy][observatory][band])
            error = image_set.error[galaxy][observatory][band]
            header = image_set.header[galaxy][observatory][band]
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"White-image inputs are incomplete for {context}.") from exc
        if error is None:
            raise ValueError(f"White-image error map is missing for {context}.")
        error = np.asarray(error)
        if data.ndim != 2 or error.shape != data.shape:
            raise ValueError(
                f"White-image science/error shapes are invalid for {context}: "
                f"science={data.shape}, error={error.shape}."
            )
        if voronoi is not None:
            if data.shape != (1, voronoi.n_bins):
                raise ValueError(
                    f"White-image shape of {context} is {data.shape}; expected "
                    f"(1, {voronoi.n_bins}) for its Voronoi bins."
                )
            valid = np.isfinite(error) & (error > 0) & (error < INVALID_ERROR_FILL)
            data = voronoi.paint_2d(data, per_pixel=True)
            error = voronoi.paint_2d(np.where(valid, error, np.nan), per_pixel=True)
        entries.append((observatory, band, data, error, header, context))

    reference_shape = entries[0][2].shape
    reference_header = entries[0][4] if voronoi is None else voronoi.wcs_header
    reference_wcs = _white_image_wcs(reference_header, reference_shape, entries[0][5])
    # Voronoi bins share the grid of their bin map.
    for _, _, data, _, header, context in entries[1:] if voronoi is None else []:
        if data.shape != reference_shape:
            raise ValueError(
                f"White-image bands must share one final shape: reference={reference_shape}, "
                f"{context}={data.shape}."
            )
        candidate_wcs = _white_image_wcs(header, data.shape, context)
        _validate_white_image_alignment(reference_wcs, candidate_wcs, reference_shape, context)

    common_unit = _white_image_unit(image_set, [entry[4] for entry in entries])
    weighted_sum = np.zeros(reference_shape, dtype=np.float64)
    inverse_variance = np.zeros(reference_shape, dtype=np.float64)
    contributor_count = np.zeros(reference_shape, dtype=np.uint16)
    band_rows = []

    for observatory, band, data, error, _, context in entries:
        data = np.asarray(data, dtype=np.float64)
        error = np.asarray(error, dtype=np.float64)
        valid = np.isfinite(data) & np.isfinite(error) & (error > 0)
        weight = np.zeros(reference_shape, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            np.divide(1.0, error * error, out=weight, where=valid)
        valid &= np.isfinite(weight) & (weight > 0)
        weight[~valid] = 0.0
        weighted_sum[valid] += weight[valid] * data[valid]
        inverse_variance += weight
        contributor_count[valid] += 1
        error_source = (
            getattr(image_set, "_error_source", {})
            .get(galaxy, {})
            .get(observatory, {})
            .get(band, "provided")
        )
        band_rows.append((str(observatory), str(band), str(error_source), int(np.sum(valid))))

    covered = inverse_variance > 0
    if not np.any(covered):
        raise ValueError(f"No valid inverse-variance samples are available for {galaxy}.")
    white = np.full(reference_shape, np.nan, dtype=np.float64)
    np.divide(weighted_sum, inverse_variance, out=white, where=covered)

    output_header = reference_wcs.to_header(relax=True)
    output_header["OBJECT"] = str(galaxy)
    output_header["CREATOR"] = "Spec7DT"
    output_header["PRODTYPE"] = "WHITE"
    output_header["WHTMETH"] = "IVAR"
    output_header["NBANDS"] = len(entries)
    output_header["REFBAND"] = f"{entries[0][0]}/{entries[0][1]}"
    output_header["BUNIT"] = common_unit
    if voronoi is not None:
        output_header["BINMODE"] = ("VORONOI", "Mean flux per pixel of each Voronoi bin")
        output_header["NBINS"] = (int(voronoi.n_bins), "Number of Voronoi bins")
    output_header["NVALID"] = int(np.sum(covered))
    output_header["COVFRAC"] = float(np.mean(covered))
    finite_white = white[covered]
    output_header["DATAMIN"] = float(np.min(finite_white))
    output_header["DATAMAX"] = float(np.max(finite_white))
    output_header["DATAMED"] = float(np.median(finite_white))
    output_header.add_history("Inverse-variance weighted diagnostic image; not a photometric band.")

    inverse_header = output_header.copy()
    inverse_header["BUNIT"] = f"({common_unit})^-2"
    if voronoi is not None:
        inverse_header["BINCORR"] = (True, "Pixels of a Voronoi bin share one error")
        inverse_header.add_comment(
            "Pixels of one Voronoi bin are one measurement (see BINMAP): they all have the "
            "inverse variance of the mean flux per pixel of the bin. Do not sum them as "
            "independent pixels."
        )
    count_header = output_header.copy()
    count_header["BUNIT"] = "count"
    band_table = Table(
        rows=band_rows,
        names=("observatory", "band", "error_source", "valid_pixels"),
        dtype=("U64", "U64", "U32", "i8"),
    )
    bands_hdu = fits.table_to_hdu(band_table)
    bands_hdu.name = "BANDS"

    output_path = Path(output_path)
    if output_path.suffix.lower() not in {".fits", ".fit", ".fts"}:
        output_path = output_path.with_suffix(".fits")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extra_hdus = []
    if voronoi is not None:
        bin_map_hdu = voronoi.to_hdus(_safe_output_component)[1]
        bin_map_hdu.name = "BINMAP"
        extra_hdus.append(bin_map_hdu)
    fits.HDUList([
        fits.PrimaryHDU(np.asarray(white, dtype=np.float32), header=output_header),
        fits.ImageHDU(
            np.asarray(inverse_variance, dtype=np.float32),
            header=inverse_header,
            name="IVAR",
        ),
        fits.ImageHDU(contributor_count, header=count_header, name="NCONTRIB"),
        bands_hdu,
        *extra_hdus,
    ]).writeto(output_path, overwrite=overwrite)
    return output_path


def _drilling_number(value):
    """Return a JSON-safe finite float or ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _drilling_header_string(header):
    try:
        return header.tostring(sep="\n", endcard=True, padding=False)
    except (AttributeError, TypeError):
        return ""


def _build_drilling_metadata(
    image_set,
    catalog_frame,
    filter_columns,
    *,
    invalid_values,
):
    """Build serialisable 2-D catalogue reconstruction metadata by galaxy."""
    metadata_by_galaxy = {}
    catalog_units = getattr(catalog_frame, "units", {})
    catalog_flux_unit = (
        catalog_units.get("flux")
        if hasattr(catalog_units, "get")
        else None
    )

    for galaxy, filters in filter_columns.items():
        if not filters:
            raise ValueError(f"No filters are available for drilling metadata for {galaxy}.")
        reference_observatory, reference_band, _, _ = filters[0]
        reference_data = np.asarray(
            image_set.data[galaxy][reference_observatory][reference_band]
        )
        if reference_data.ndim != 2 or reference_data.size == 0:
            raise ValueError(
                f"Drilling metadata requires a non-empty 2-D reference image for "
                f"{galaxy}/{reference_observatory}/{reference_band}."
            )
        reference_header = image_set.header[galaxy][reference_observatory][reference_band]
        voronoi = _voronoi_binning(image_set, galaxy)
        flux_unit = (
            str(catalog_flux_unit)
            if catalog_flux_unit is not None
            else str(reference_header.get("BUNIT", "native"))
        )

        filter_metadata = []
        for observatory, band, flux_column, error_column in filters:
            data = np.asarray(image_set.data[galaxy][observatory][band])
            if data.shape != reference_data.shape:
                raise ValueError(
                    f"Drilling metadata requires aligned shapes for {galaxy}: "
                    f"reference={reference_data.shape}, {observatory}/{band}={data.shape}."
                )
            wavelengths = {
                "pivot_wavelength": None,
                "center_wavelength": None,
                "mean_wavelength": None,
                "fwhm": None,
            }
            try:
                curve = image_set.filter_inst.get_filter(name=band, facility=observatory)
            except Exception:
                pass
            else:
                for name in wavelengths:
                    try:
                        wavelengths[name] = _drilling_number(getattr(curve, name))
                    except Exception:
                        continue
            filter_metadata.append({
                "observatory": str(observatory),
                "band": str(band),
                "flux_column": str(flux_column),
                "error_column": str(error_column),
                "unit": flux_unit,
                **wavelengths,
            })

        metadata_by_galaxy[str(galaxy)] = {
            "schema_version": _DRILL_METADATA_SCHEMA_VERSION,
            "galaxy": str(galaxy),
            "shape": (
                [int(reference_data.shape[0]), int(reference_data.shape[1])]
                if voronoi is None
                else list(voronoi.shape_2d)
            ),
            # Rows are pixels in C order, or Voronoi bins of the bin map.
            "flatten_order": "C" if voronoi is None else "VORONOI",
            "reference_observatory": str(reference_observatory),
            "reference_band": str(reference_band),
            "reference_header": _drilling_header_string(
                reference_header if voronoi is None else voronoi.wcs_header
            ),
            "flux_unit": flux_unit,
            "catalog_type": str(getattr(catalog_frame, "catalog_type", "")),
            "invalid_values": [float(value) for value in invalid_values],
            "filters": filter_metadata,
        }
    return metadata_by_galaxy


def _drilling_metadata_hdus(metadata_by_galaxy):
    """Convert drilling metadata to self-contained FITS table extensions."""
    meta_rows = []
    filter_rows = []
    for galaxy, metadata in metadata_by_galaxy.items():
        meta_rows.append({
            "schema_version": int(metadata["schema_version"]),
            "galaxy": galaxy,
            "ny": int(metadata["shape"][0]),
            "nx": int(metadata["shape"][1]),
            "flatten_order": metadata["flatten_order"],
            "reference_observatory": metadata["reference_observatory"],
            "reference_band": metadata["reference_band"],
            "reference_header": metadata["reference_header"],
            "flux_unit": metadata["flux_unit"],
            "catalog_type": metadata["catalog_type"],
            "invalid_values": json.dumps(metadata["invalid_values"]),
        })
        for filter_metadata in metadata["filters"]:
            filter_rows.append({
                "galaxy": galaxy,
                "observatory": filter_metadata["observatory"],
                "band": filter_metadata["band"],
                "flux_column": filter_metadata["flux_column"],
                "error_column": filter_metadata["error_column"],
                "unit": filter_metadata["unit"],
                "pivot_wavelength": (
                    np.nan
                    if filter_metadata["pivot_wavelength"] is None
                    else filter_metadata["pivot_wavelength"]
                ),
                "center_wavelength": (
                    np.nan
                    if filter_metadata["center_wavelength"] is None
                    else filter_metadata["center_wavelength"]
                ),
                "mean_wavelength": (
                    np.nan
                    if filter_metadata["mean_wavelength"] is None
                    else filter_metadata["mean_wavelength"]
                ),
                "fwhm": np.nan if filter_metadata["fwhm"] is None else filter_metadata["fwhm"],
            })

    metadata_hdu = fits.table_to_hdu(Table(rows=meta_rows))
    metadata_hdu.name = "DRILLMETA"
    filters_hdu = fits.table_to_hdu(Table(rows=filter_rows))
    filters_hdu.name = "DRILLFILTERS"
    return [metadata_hdu, filters_hdu]


def write_image_set_catalog(
    image_set,
    catalog_frame,
    output_path,
    *,
    format=None,
    include_total=False,
    galaxy_metadata=None,
    metadata_config=None,
    invalid_values=(99.0, -99.0),
    include_drill_metadata=False,
    overwrite=False,
    incomplete_total_sigma=INCOMPLETE_TOTAL_SIGMA,
):
    """Write a stored pipeline catalog using per-galaxy filter selections.

    FITS output gets one ``<GAL>_ERRMODEL`` table per galaxy when the catalog
    carries error-model metadata (see :func:`read_catalog_error_model`); ASCII
    drilling sidecars carry it under ``error_model``. With SPHEREx cube planes it
    also gets one ``<GAL>_LAMEFF`` table per galaxy, the effective wavelength of
    each row (see :func:`~Spec7DT.utils.effective_wavelength.read_catalog_effective_wavelength`).
    Voronoi-binned galaxies also get a ``<GAL>_VORBIN`` table and a ``<GAL>_BINMAP`` image
    (see :func:`~Spec7DT.division.voronoi.read_catalog_voronoi`).
    With ``include_total`` the Total rows follow the completeness rule of
    :func:`add_total_flux_rows` (``incomplete_total_sigma``).
    """
    output_path = Path(output_path)
    output_format = _normalize_catalog_format(output_path, format)
    galaxy_catalogs, filter_columns = prepare_galaxy_catalogs(
        image_set,
        catalog_frame,
        include_total=include_total,
        galaxy_metadata=galaxy_metadata,
        metadata_config=metadata_config,
        invalid_values=invalid_values,
        incomplete_total_sigma=incomplete_total_sigma,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_model = catalog_error_model(catalog_frame)
    completeness = {}
    for galaxy_df in galaxy_catalogs.values():
        completeness.update(galaxy_df.attrs.get(TOTAL_COMPLETENESS_KEY) or {})
    wavelength_table = catalog_effective_wavelength(catalog_frame)
    drilling_metadata = (
        _build_drilling_metadata(
            image_set,
            catalog_frame,
            filter_columns,
            invalid_values=invalid_values,
        )
        if include_drill_metadata
        else None
    )

    if output_format == "fits":
        if output_path.suffix.lower() not in {".fits", ".fit", ".fts"}:
            output_path = output_path.with_suffix(".fits")

        hdus = [fits.PrimaryHDU()]
        hdus[0].header["CREATOR"] = "Spec7DT"
        for galaxy, galaxy_df in galaxy_catalogs.items():
            metadata_columns = [
                column for column in _CATALOG_METADATA_COLUMNS
                if column in galaxy_df.columns
            ]
            filters = filter_columns[galaxy]
            pair_capacity = (_FITS_MAX_COLUMNS - len(metadata_columns)) // 2
            if pair_capacity < 1:
                raise ValueError(
                    f"Too many metadata columns to create a FITS table for {galaxy}."
                )
            chunks = [
                filters[index:index + pair_capacity]
                for index in range(0, len(filters), pair_capacity)
            ] or [[]]
            safe_galaxy = _safe_output_component(galaxy).upper()

            for part_index, filter_chunk in enumerate(chunks, start=1):
                measurement_columns = [
                    column
                    for _, _, flux_column, error_column in filter_chunk
                    for column in (flux_column, error_column)
                ]
                part_df = galaxy_df[metadata_columns + measurement_columns]
                hdu = fits.table_to_hdu(Table.from_pandas(part_df, index=False))
                hdu.name = (
                    safe_galaxy
                    if len(chunks) == 1
                    else f"{safe_galaxy}_P{part_index:02d}"
                )
                hdu.header["GALAXY"] = str(galaxy)
                hdu.header["PART"] = part_index
                hdu.header["NPART"] = len(chunks)
                hdus.append(hdu)

        for galaxy in galaxy_catalogs:
            voronoi = _voronoi_binning(image_set, galaxy)
            if voronoi is not None:
                hdus.extend(voronoi.to_hdus(_safe_output_component))
        if drilling_metadata is not None:
            hdus.extend(_drilling_metadata_hdus(drilling_metadata))
        if error_model:
            hdus.extend(_error_model_hdus(error_model, galaxy_catalogs, filter_columns, completeness))
        if wavelength_table is not None:
            hdus.extend(effective_wavelength_hdus(
                wavelength_table, galaxy_catalogs, _safe_output_component, invalid_values
            ))

        fits.HDUList(hdus).writeto(output_path, overwrite=overwrite)
        return [output_path]

    if wavelength_table is not None:
        emit_detail(
            "Effective wavelengths of the SPHEREx bins are written to FITS catalogues "
            f"only; for {output_format} use df.attrs['{EFFECTIVE_WAVELENGTH_KEY}']"
        )
    if completeness:
        emit_detail(
            "Total-row completeness estimates are written to FITS catalogues only; for "
            f"{output_format} use add_total_flux_rows(...).attrs['{TOTAL_COMPLETENESS_KEY}']"
        )

    suffix_by_format = {
        "ascii.ecsv": ".ecsv",
        "ascii.csv": ".csv",
        "ascii.basic": ".txt",
    }
    suffix = output_path.suffix or suffix_by_format[output_format]
    catalog_items = list(galaxy_catalogs.items())
    targets = [
        output_path.with_name(
            f"{output_path.stem}_{_safe_output_component(galaxy)}{suffix}"
        )
        for galaxy, _ in catalog_items
    ]
    sidecars = [Path(f"{target}.spec7dt-drill.json") for target in targets]
    write_targets = targets + (sidecars if drilling_metadata is not None else [])
    existing = [path for path in write_targets if path.exists()]
    if existing and not overwrite:
        raise OSError(
            "Catalog output already exists: "
            + ", ".join(str(path) for path in existing)
            + "."
        )

    for (galaxy, galaxy_df), target, sidecar in zip(catalog_items, targets, sidecars):
        Table.from_pandas(galaxy_df, index=False).write(
            target,
            format=output_format,
            overwrite=overwrite,
        )
        if drilling_metadata is not None:
            sidecar_metadata = dict(drilling_metadata[galaxy])
            voronoi = _voronoi_binning(image_set, galaxy)
            if voronoi is not None:
                sidecar_metadata["voronoi_bin_map"] = voronoi.bin_map.tolist()
                sidecar_metadata["voronoi_n_pixels"] = voronoi.n_pixels.tolist()
            galaxy_error_model = _galaxy_error_model(error_model, galaxy)
            if galaxy_error_model is not None:
                sidecar_metadata["error_model"] = galaxy_error_model
            sidecar.write_text(
                json.dumps(sidecar_metadata, indent=2, sort_keys=True),
                encoding="utf-8",
            )
    return targets
