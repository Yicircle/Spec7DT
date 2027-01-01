"""Effective wavelength of each catalogue bin for SPHEREx cube planes (Spec7DT 0.18, 14a).

A SPHEREx mosaic cube carries per-pixel ``WAVELENGTH_EFF``, ``BANDWIDTH_EFF`` and
``WAVELENGTH_STD`` maps (before the PSF homogenization). In one plane they spread by
0.6-0.8 of the bandwidth (P1-P99), which matters for lines at R ~ 40 but not for
the continuum. The producer makes no post-PSF maps and recommends a flux-weighted
mean inside each bin (Q18).

- The importer records where a plane's maps are (``provenance['wavelength_maps']``).
- At the binning step the maps are read from the cube file and mapped onto the
  pre-binning grid through the WCS: exactly on the cube grid (after a trim too),
  bilinearly when a coarser image sets the output grid.
- Each bin gets the ``max(flux, 0)``-weighted mean of ``lam_eff`` and ``bw_eff``
  and the standard deviation of the weighted mixture,
  ``lam_std^2 = sum w (std^2 + lam^2) / sum w - lam_eff^2``. If the weights sum
  to 0 or less, unweighted means are used and the bin is flagged.
- The catalogue keeps these values out of the CIGALE table: they go into
  ``df.attrs[EFFECTIVE_WAVELENGTH_KEY]`` and one ``<GAL>_LAMEFF`` table per galaxy
  in FITS catalogues.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .reporting import emit_alert, emit_detail

PROVENANCE_KEY = "wavelength_maps"
# Cube HDU of each map; only lam_eff is required.
CUBE_HDUS = {
    "lam_eff": "WAVELENGTH_EFF",
    "bw_eff": "BANDWIDTH_EFF",
    "lam_std": "WAVELENGTH_STD",
}
MAP_KINDS = tuple(CUBE_HDUS)
# Planes of the binned maps (checkpoint HDU order).
PLANES = ("lam_eff", "bw_eff", "lam_std", "weight", "flag")
CHECKPOINT_EXTNAME = "LAMEFF"
EFFECTIVE_WAVELENGTH_KEY = "spec7dt_effective_wavelength"
LAMEFF_EXTNAME_SUFFIX = "_LAMEFF"
TABLE_VERSION = 1

FLAG_WEIGHTED = 0
FLAG_UNWEIGHTED = 1
FLAG_CENTRE = 2
FLAG_NONE = -1
FLAG_TEXT = (
    "0 max(flux,0)-weighted, 1 unweighted (weights sum <= 0), "
    "2 value at the bin centre, -1 none"
)
# Column suffix of each table column, after the catalogue flux column name.
COLUMN_SUFFIXES = {
    "lam_eff": "_lam_eff",
    "bw_eff": "_bw_eff",
    "lam_std": "_lam_std",
    "weight": "_lam_wgt",
    "flag": "_lam_flag",
}
# A grid pixel needs this much bilinear weight from finite map pixels.
_MIN_SAMPLE_WEIGHT = 0.5
# Pixel positions this close to an integer are taken as exact (same grid).
_SNAP_TOLERANCE = 1e-6
_FITS_MAX_COLUMNS = 999


def map_record(hdul, filepath, plane, science_extension):
    """``provenance['wavelength_maps']`` of a cube plane, or ``None`` without maps.

    Map HDUs whose shape differs from the science cube are left out with an alert.
    """
    if CUBE_HDUS["lam_eff"] not in hdul:
        return None
    science_shape = _hdu_shape(hdul[science_extension].header)
    hdus = {}
    for kind, extname in CUBE_HDUS.items():
        if extname not in hdul:
            continue
        shape = _hdu_shape(hdul[extname].header)
        if shape != science_shape:
            emit_alert(
                f"SPHEREx {extname} has shape {shape}, not the science shape {science_shape}; "
                "it is not used for the effective wavelength of the bins",
                context=f"SPHEREx import {Path(filepath).name}",
                dedupe_key=("lameff-shape", str(filepath), extname),
            )
            continue
        hdus[kind] = extname
    if "lam_eff" not in hdus:
        return None
    return {
        "path": str(Path(filepath).expanduser().resolve()),
        "plane": int(plane),
        "hdus": hdus,
        # WCS of a map HDU without celestial axes (same grid as the science cube).
        "wcs_hdu": str(science_extension),
    }


def _hdu_shape(header):
    naxis = int(header.get("NAXIS", 0))
    return tuple(int(header.get(f"NAXIS{axis}", 0)) for axis in range(naxis, 0, -1))


def band_record(image_set, galaxy, observatory, band):
    """The band's map record from its product metadata, or ``None``."""
    metadata = (
        getattr(image_set, "product_metadata", {}) or {}
    ).get(galaxy, {}).get(observatory, {}).get(band)
    provenance = getattr(metadata, "provenance", None) or {}
    record = provenance.get(PROVENANCE_KEY)
    return dict(record) if record else None


@dataclass(frozen=True)
class BinnedWavelengthMaps:
    """Effective-wavelength maps of one band on its current (binned) grid."""

    lam_eff: np.ndarray
    bw_eff: np.ndarray
    lam_std: np.ndarray
    weight: np.ndarray
    flag: np.ndarray  # float: FLAG_* values, NaN where there is no value
    grid: str = "native"  # 'native' or 'interpolated'

    @property
    def shape(self):
        return self.lam_eff.shape

    def plane(self, name):
        return getattr(self, name)

    def to_hdu(self):
        """``LAMEFF`` image HDU of a checkpoint science FITS."""
        cube = np.stack([np.asarray(self.plane(name), dtype=np.float32) for name in PLANES])
        hdu = fits.ImageHDU(cube, name=CHECKPOINT_EXTNAME)
        for index, name in enumerate(PLANES, start=1):
            hdu.header[f"LAMPL{index}"] = (name, f"Plane {index}")
        hdu.header["LAMGRID"] = (self.grid, "Map grid: native or interpolated")
        hdu.header["LAMFLAG"] = FLAG_TEXT
        return hdu

    @classmethod
    def from_hdu(cls, hdu):
        cube = np.asarray(hdu.data, dtype=np.float32)
        names = [str(hdu.header.get(f"LAMPL{index}", name)) for index, name in enumerate(PLANES, 1)]
        planes = {name: cube[index] for index, name in enumerate(names)}
        return cls(
            **{name: planes[name] for name in PLANES},
            grid=str(hdu.header.get("LAMGRID", "native")),
        )


def read_checkpoint_maps(path):
    """Maps stored in a checkpoint science FITS, or ``None``."""
    with fits.open(path) as hdul:
        if CHECKPOINT_EXTNAME not in hdul:
            return None
        return BinnedWavelengthMaps.from_hdu(hdul[CHECKPOINT_EXTNAME])


def _celestial_wcs(header, hdul=None):
    # Cube headers have a WAVE-TAB axis, which needs the HDU list.
    return WCS(header, fobj=hdul, relax=True).celestial


def sample_native_maps(record, header, shape):
    """Read a plane's maps from the cube and sample them on the grid of ``header``.

    Returns ``(maps, grid)``: ``maps[kind]`` is a float64 array of ``shape`` (NaN
    outside the cube or where the map is not finite); ``grid`` is ``'native'``
    when every grid pixel falls on a cube pixel, else ``'interpolated'``.
    """
    path = Path(record["path"])
    plane = int(record["plane"])
    ny, nx = (int(shape[0]), int(shape[1]))
    target_key = _celestial_wcs(header).to_header_string(relax=True)
    maps = {}
    grid = "native"
    with fits.open(path, memmap=True) as hdul:
        for kind, extname in record["hdus"].items():
            hdu = hdul[extname]
            native = _celestial_wcs(hdu.header, hdul)
            if native.pixel_n_dim != 2 and record.get("wcs_hdu") in hdul:
                native = _celestial_wcs(hdul[record["wcs_hdu"]].header, hdul)
            if native.pixel_n_dim != 2:
                raise ValueError(f"{extname} has no celestial WCS")
            native_key = native.to_header_string(relax=True)
            x, y, exact = _grid_positions(target_key, native_key, ny, nx)
            if not exact:
                grid = "interpolated"
            values = np.asarray(hdu.section[plane], dtype=np.float64)
            maps[kind] = _bilinear(values, x, y).reshape(ny, nx)
    for kind in MAP_KINDS:
        maps.setdefault(kind, np.full((ny, nx), np.nan))
    return maps, grid


@lru_cache(maxsize=8)
def _grid_positions(target_key, native_key, ny, nx):
    """Cube pixel position of every grid pixel (shared by all planes of a cube)."""
    target = WCS(fits.Header.fromstring(target_key), relax=True)
    native = WCS(fits.Header.fromstring(native_key), relax=True)
    yy, xx = np.mgrid[0:ny, 0:nx]
    world = target.pixel_to_world_values(xx.ravel().astype(float), yy.ravel().astype(float))
    x, y = native.world_to_pixel_values(*world)
    x, y, exact = _snap(np.asarray(x, float), np.asarray(y, float))
    x.setflags(write=False)
    y.setflags(write=False)
    return x, y, exact


def _snap(x, y):
    rx = np.rint(x)
    ry = np.rint(y)
    near_x = np.abs(x - rx) < _SNAP_TOLERANCE
    near_y = np.abs(y - ry) < _SNAP_TOLERANCE
    finite = np.isfinite(x) & np.isfinite(y)
    x = np.where(near_x, rx, x)
    y = np.where(near_y, ry, y)
    exact = bool(np.all((near_x & near_y) | ~finite))
    return x, y, exact


def _bilinear(values, x, y):
    """NaN-aware bilinear sample of ``values`` at pixel positions ``(x, y)``."""
    ny, nx = values.shape
    finite_position = np.isfinite(x) & np.isfinite(y)
    x = np.where(finite_position, x, -10.0)
    y = np.where(finite_position, y, -10.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    total = np.zeros(x.shape)
    weight = np.zeros(x.shape)
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            xi = x0 + dx
            yi = y0 + dy
            w = wx * wy
            inside = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny) & (w > 0)
            sample = np.full(x.shape, np.nan)
            sample[inside] = values[yi[inside], xi[inside]]
            good = inside & np.isfinite(sample)
            total[good] += w[good] * sample[good]
            weight[good] += w[good]
    result = np.full(x.shape, np.nan)
    enough = weight >= _MIN_SAMPLE_WEIGHT
    result[enough] = total[enough] / weight[enough]
    return result


def bin_maps(maps, flux, bin_size, grid="native"):
    """Combine pixel maps into ``bin_size`` x ``bin_size`` blocks.

    ``flux`` and the maps are already cropped to whole blocks. Weights are
    ``max(flux, 0)`` over pixels with finite flux and finite ``lam_eff``.
    """
    ny, nx = np.shape(flux)
    by, bx = ny // bin_size, nx // bin_size

    def block_sum(array):
        return array.reshape(by, bin_size, bx, bin_size).sum(axis=(1, 3))

    return _combine_maps(maps, flux, block_sum, (by, bx), grid)


def voronoi_bin_maps(maps, flux, bin_map, n_bins, grid="native"):
    """Combine pixel maps into Voronoi bins; the result has shape ``(1, n_bins)``.

    ``bin_map`` has the shape of ``flux``, with -1 outside the bins. The weights are those
    of :func:`bin_maps`.
    """
    bin_map = np.asarray(bin_map)
    if bin_map.shape != np.shape(flux):
        raise ValueError(f"flux shape {np.shape(flux)} differs from the bin map {bin_map.shape}")
    inside = bin_map >= 0
    labels = bin_map[inside]

    def bin_sum(array):
        return np.bincount(labels, array[inside], minlength=int(n_bins))[None, :]

    return _combine_maps(maps, flux, bin_sum, (1, int(n_bins)), grid)


def _combine_maps(maps, flux, block_sum, shape, grid):
    """Flux-weighted maps of the bins that ``block_sum`` adds up (``shape`` of them)."""
    flux = np.asarray(flux, dtype=np.float64)
    lam = np.asarray(maps["lam_eff"], dtype=np.float64)
    bw = np.asarray(maps["bw_eff"], dtype=np.float64)
    std = np.asarray(maps["lam_std"], dtype=np.float64)
    if flux.shape != lam.shape:
        raise ValueError(f"flux shape {flux.shape} differs from the map shape {lam.shape}")

    usable = np.isfinite(lam) & np.isfinite(flux)
    with np.errstate(invalid="ignore"):
        weight = np.where(usable, np.maximum(flux, 0.0), 0.0)
    count = block_sum(usable.astype(np.float64))
    weight_sum = block_sum(weight)
    weighted = weight_sum > 0
    unweighted = ~weighted & (count > 0)

    def combine(values, valid):
        values = np.where(valid, values, 0.0)
        w = np.where(valid, weight, 0.0)
        wsum = block_sum(w)
        n = block_sum(valid.astype(np.float64))
        result = np.full(shape, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            use_w = weighted & (wsum > 0)
            result[use_w] = block_sum(w * values)[use_w] / wsum[use_w]
            use_n = (~use_w) & (n > 0)
            result[use_n] = block_sum(values)[use_n] / n[use_n]
        return result

    lam_bin = combine(lam, usable)
    bw_bin = combine(bw, usable & np.isfinite(bw))
    std_valid = usable & np.isfinite(std)
    # Second moment of the weighted mixture of the pixel responses.
    moment = combine(std * std + lam * lam, std_valid)
    lam_for_std = combine(lam, std_valid)
    with np.errstate(invalid="ignore"):
        std_bin = np.sqrt(np.maximum(moment - lam_for_std * lam_for_std, 0.0))

    flag = np.full(shape, np.nan)
    flag[weighted] = FLAG_WEIGHTED
    flag[unweighted] = FLAG_UNWEIGHTED
    return BinnedWavelengthMaps(
        lam_eff=lam_bin.astype(np.float32),
        bw_eff=bw_bin.astype(np.float32),
        lam_std=std_bin.astype(np.float32),
        weight=np.where(count > 0, weight_sum, np.nan).astype(np.float32),
        flag=flag.astype(np.float32),
        grid=grid,
    )


def _label(galaxy, observatory, band):
    return f"{galaxy}/{observatory}/{band}"


def bin_wavelength_maps(image_set, galaxy, observatory, band, flux, header, bin_size):
    """Binning step: store the binned maps of a band that has cube maps.

    ``flux`` is the pre-binning image cropped to whole blocks and ``header`` its
    (pre-binning) header. Bands without a map record are left alone; a record that
    cannot be read gives an alert and no maps.
    """
    return _store_binned_maps(
        image_set, galaxy, observatory, band, flux, header,
        lambda maps, grid: bin_maps(maps, flux, int(bin_size), grid=grid),
    )


def voronoi_bin_wavelength_maps(
    image_set, galaxy, observatory, band, flux, header, bin_map, n_bins
):
    """Like :func:`bin_wavelength_maps`, for the Voronoi bins of ``bin_map``."""
    return _store_binned_maps(
        image_set, galaxy, observatory, band, flux, header,
        lambda maps, grid: voronoi_bin_maps(maps, flux, bin_map, n_bins, grid=grid),
    )


def _store_binned_maps(image_set, galaxy, observatory, band, flux, header, combine):
    record = band_record(image_set, galaxy, observatory, band)
    if record is None:
        return None
    setter = getattr(image_set, "set_wavelength_maps", None)
    if not callable(setter):
        return None
    target = _label(galaxy, observatory, band)
    try:
        maps, grid = sample_native_maps(record, header, np.shape(flux))
        binned = combine(maps, grid)
    except Exception as exc:
        emit_alert(
            f"the effective-wavelength maps of {target} could not be read from "
            f"{record.get('path')} ({exc}); its bins get no effective wavelength",
            context=target,
            dedupe_key=("lameff-read", str(galaxy), str(record.get("path"))),
        )
        image_set.set_wavelength_maps(galaxy, observatory, band, None)
        return None
    setter(galaxy, observatory, band, binned)
    n_unweighted = int(np.count_nonzero(binned.flag == FLAG_UNWEIGHTED))
    if n_unweighted:
        emit_detail(
            f"Effective wavelength of {target}: {n_unweighted} bins have no positive flux "
            "and use the unweighted mean (flag 1)"
        )
    return binned


def catalogue_maps(image_set, galaxy, observatory, band, header, shape):
    """Maps of a band on the catalogue grid, or ``None``.

    Stored binned maps are used when their shape matches. Otherwise (no binning
    step) the cube maps are sampled on the catalogue grid; on a binned grid
    (``BINSIZE`` > 1) these are bin-centre values (flag 2), with an alert.
    """
    getter = getattr(image_set, "get_wavelength_maps", None)
    stored = getter(galaxy, observatory, band) if callable(getter) else None
    target = _label(galaxy, observatory, band)
    if stored is not None:
        if tuple(stored.shape) == tuple(shape):
            return stored
        emit_alert(
            f"the effective-wavelength maps of {target} have shape {stored.shape}, not "
            f"the image shape {tuple(shape)}; its bins get no effective wavelength",
            context=target,
            dedupe_key=("lameff-shape-catalogue", target),
        )
        return None
    if str((header or {}).get("BINMODE", "")).upper() == "VORONOI":
        # The bins are not image pixels; without stored maps there is nothing to sample.
        return None
    record = band_record(image_set, galaxy, observatory, band)
    if record is None:
        return None
    try:
        maps, grid = sample_native_maps(record, header, shape)
    except Exception as exc:
        emit_alert(
            f"the effective-wavelength maps of {target} could not be read from "
            f"{record.get('path')} ({exc}); its bins get no effective wavelength",
            context=target,
            dedupe_key=("lameff-read", str(galaxy), str(record.get("path"))),
        )
        return None
    bin_size = int((header or {}).get("BINSIZE", 1) or 1)
    finite = np.isfinite(maps["lam_eff"])
    flag = np.where(finite, FLAG_WEIGHTED, np.nan)
    if bin_size > 1:
        flag = np.where(finite, FLAG_CENTRE, np.nan)
        emit_alert(
            f"{target} was binned without effective-wavelength maps, so its bins get the "
            "cube value at the bin centre (flag 2) instead of the flux-weighted mean",
            context=target,
            dedupe_key=("lameff-centre", str(galaxy)),
        )
    return BinnedWavelengthMaps(
        lam_eff=maps["lam_eff"].astype(np.float32),
        bw_eff=maps["bw_eff"].astype(np.float32),
        lam_std=maps["lam_std"].astype(np.float32),
        weight=np.full(np.shape(maps["lam_eff"]), np.nan, dtype=np.float32),
        flag=flag.astype(np.float32),
        grid=grid,
    )


class EffectiveWavelengthTable:
    """Per-bin effective wavelengths of a catalogue (read-only).

    One entry per galaxy: the catalogue ``id`` of each row and, for each band with
    cube maps, the columns ``<flux column>_lam_eff``, ``_bw_eff``, ``_lam_std`` [um],
    ``_lam_wgt`` (sum of ``max(flux, 0)`` in the bin, catalogue flux units) and
    ``_lam_flag`` (see ``FLAG_TEXT``). pandas deep-copies ``DataFrame.attrs`` on
    nearly every operation, so the table is shared instead of copied.
    """

    def __init__(self, galaxies, version=TABLE_VERSION):
        self.version = int(version)
        self._galaxies = {}
        for galaxy, entry in dict(galaxies).items():
            columns = {
                str(name): np.asarray(values)
                for name, values in dict(entry.get("columns", {})).items()
            }
            self._galaxies[str(galaxy)] = {
                "id": np.asarray(entry.get("id", ()), dtype=str),
                "bands": [str(band) for band in entry.get("bands", ())],
                "grid": dict(entry.get("grid", {})),
                "columns": columns,
            }

    @classmethod
    def from_value(cls, value):
        """Table from an attrs value (also the plain dict of an unpickled catalogue)."""
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, dict) and "galaxies" in value:
            return cls(value["galaxies"], version=value.get("version", TABLE_VERSION))
        raise TypeError(f"not an effective-wavelength table: {type(value).__name__}")

    @property
    def galaxies(self):
        return tuple(self._galaxies)

    def bands(self, galaxy):
        return list(self._galaxies[str(galaxy)]["bands"])

    def grid(self, galaxy):
        return dict(self._galaxies[str(galaxy)]["grid"])

    def frame(self, galaxy):
        """``pandas.DataFrame`` (``id`` and the band columns) of one galaxy."""
        import pandas as pd

        entry = self._galaxies[str(galaxy)]
        return pd.DataFrame({"id": entry["id"], **entry["columns"]})

    def to_frame(self):
        """All galaxies in one ``pandas.DataFrame`` (missing bands are NaN)."""
        import pandas as pd

        frames = [self.frame(galaxy) for galaxy in self._galaxies]
        if not frames:
            return pd.DataFrame(columns=["id"])
        return pd.concat(frames, ignore_index=True, sort=False)

    def entry(self, galaxy):
        return self._galaxies[str(galaxy)]

    @classmethod
    def merged(cls, tables):
        """Union of several tables; a galaxy in two tables must be identical."""
        galaxies = {}
        for table in tables:
            for galaxy in table.galaxies:
                entry = table.entry(galaxy)
                if galaxy in galaxies and not _same_entry(galaxies[galaxy], entry):
                    raise ValueError(
                        f"Galaxy {galaxy!r} appears in several catalogues with different "
                        "effective-wavelength tables."
                    )
                galaxies[galaxy] = entry
        return cls(galaxies, version=max((t.version for t in tables), default=TABLE_VERSION))

    def to_dict(self):
        return {
            "version": self.version,
            "galaxies": {
                galaxy: {
                    "id": entry["id"].tolist(),
                    "bands": list(entry["bands"]),
                    "grid": dict(entry["grid"]),
                    "columns": {name: values.tolist() for name, values in entry["columns"].items()},
                }
                for galaxy, entry in self._galaxies.items()
            },
        }

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def __reduce__(self):
        # Pickle as a plain dict so catalogues unpickle without Spec7DT >= 0.18.
        return (dict, (self.to_dict(),))

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, EffectiveWavelengthTable):
            return NotImplemented
        if self.galaxies != other.galaxies:
            return False
        return all(
            _same_entry(self.entry(galaxy), other.entry(galaxy)) for galaxy in self.galaxies
        )

    __hash__ = object.__hash__

    def __repr__(self):
        counts = ", ".join(
            f"{galaxy}: {len(entry['id'])} rows x {len(entry['bands'])} bands"
            for galaxy, entry in self._galaxies.items()
        )
        return f"EffectiveWavelengthTable({counts})"


def _same_entry(first, second):
    if not np.array_equal(first["id"], second["id"]):
        return False
    if first["bands"] != second["bands"] or set(first["columns"]) != set(second["columns"]):
        return False
    return all(
        np.array_equal(
            np.asarray(first["columns"][name], dtype=float),
            np.asarray(second["columns"][name], dtype=float),
            equal_nan=True,
        )
        for name in first["columns"]
    )


def table_entry(ids, row_index, band_maps):
    """Table entry of one galaxy.

    ``row_index`` are the flat pixel indices of the catalogue rows, and
    ``band_maps`` maps a catalogue flux column to its :class:`BinnedWavelengthMaps`.
    """
    row_index = np.asarray(row_index, dtype=np.int64)
    columns = {}
    grid = {}
    for flux_column, maps in band_maps.items():
        for name, suffix in COLUMN_SUFFIXES.items():
            values = np.asarray(maps.plane(name)).ravel()[row_index]
            if name == "flag":
                values = np.where(np.isfinite(values), values, FLAG_NONE).astype(np.int16)
            else:
                values = values.astype(np.float32)
            columns[f"{flux_column}{suffix}"] = values
        grid[flux_column] = maps.grid
    return {"id": list(ids), "bands": list(band_maps), "grid": grid, "columns": columns}


def catalog_effective_wavelength(source):
    """The :class:`EffectiveWavelengthTable` of a catalogue DataFrame or CatalogFrame."""
    filter_metadata = getattr(source, "filter_metadata", None)
    if hasattr(filter_metadata, "get") and filter_metadata.get(EFFECTIVE_WAVELENGTH_KEY):
        return EffectiveWavelengthTable.from_value(filter_metadata[EFFECTIVE_WAVELENGTH_KEY])
    data = getattr(source, "data", source)
    attrs = getattr(data, "attrs", None)
    if hasattr(attrs, "get") and attrs.get(EFFECTIVE_WAVELENGTH_KEY):
        return EffectiveWavelengthTable.from_value(attrs[EFFECTIVE_WAVELENGTH_KEY])
    return None


def _total_values(entry, flux_column, valid):
    """Total-row values of one band from the rows valid in the catalogue."""
    columns = entry["columns"]
    lam = np.asarray(columns[f"{flux_column}_lam_eff"], dtype=np.float64)
    bw = np.asarray(columns[f"{flux_column}_bw_eff"], dtype=np.float64)
    std = np.asarray(columns[f"{flux_column}_lam_std"], dtype=np.float64)
    weight = np.asarray(columns[f"{flux_column}_lam_wgt"], dtype=np.float64)
    usable = valid & np.isfinite(lam)
    if not usable.any():
        return {name: np.nan for name in COLUMN_SUFFIXES} | {"flag": FLAG_NONE}
    w = np.where(usable & np.isfinite(weight), np.maximum(weight, 0.0), 0.0)
    flag = FLAG_WEIGHTED
    if not w.sum() > 0:
        w = usable.astype(np.float64)
        flag = FLAG_UNWEIGHTED

    def mean(values, mask):
        ww = np.where(mask, w, 0.0)
        return float(np.sum(ww * np.where(mask, values, 0.0)) / ww.sum()) if ww.sum() > 0 else np.nan

    lam_total = mean(lam, usable)
    std_mask = usable & np.isfinite(std)
    moment = mean(std * std + lam * lam, std_mask)
    lam_std_part = mean(lam, std_mask)
    std_total = (
        float(np.sqrt(max(moment - lam_std_part * lam_std_part, 0.0)))
        if np.isfinite(moment) else np.nan
    )
    return {
        "lam_eff": lam_total,
        "bw_eff": mean(bw, usable & np.isfinite(bw)),
        "lam_std": std_total,
        "weight": float(np.nansum(np.where(usable, weight, np.nan))) if flag == FLAG_WEIGHTED else np.nan,
        "flag": flag,
    }


def table_frame_for_catalogue(table, galaxy, galaxy_df, invalid_values=(99.0, -99.0)):
    """The galaxy's table aligned to the rows of ``galaxy_df`` (Total rows computed).

    A ``<galaxy>_Total`` row gets the weighted mean over the rows whose flux is
    valid in that band, with the per-bin weights (``_lam_wgt``).
    """
    import pandas as pd

    entry = table.entry(galaxy)
    frame = table.frame(galaxy).set_index("id")
    ids = galaxy_df["id"].astype(str)
    total_ids = [identifier for identifier in ids if identifier.endswith("_Total")]
    aligned = frame.reindex([identifier for identifier in ids if identifier not in total_ids])
    if total_ids:
        rows = galaxy_df.loc[~ids.isin(total_ids)].set_index(
            galaxy_df.loc[~ids.isin(total_ids), "id"].astype(str)
        )
        rows = rows.reindex(frame.index)
        invalid_numbers = np.asarray(tuple(invalid_values), dtype=float)
        totals = {}
        for flux_column in entry["bands"]:
            if flux_column in rows.columns:
                flux = pd.to_numeric(rows[flux_column], errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(flux)
                if invalid_numbers.size:
                    valid &= ~np.isin(flux, invalid_numbers)
            else:
                valid = np.zeros(len(frame), dtype=bool)
            values = _total_values(entry, flux_column, valid)
            for name, suffix in COLUMN_SUFFIXES.items():
                totals[f"{flux_column}{suffix}"] = values[name]
        total_frame = pd.DataFrame([totals] * len(total_ids), index=total_ids)
        aligned = pd.concat([aligned, total_frame.reindex(columns=aligned.columns)])
        aligned = aligned.reindex(list(ids))
    aligned.index.name = "id"
    aligned = aligned.reset_index()
    for column in aligned.columns:
        if column.endswith(COLUMN_SUFFIXES["flag"]):
            aligned[column] = aligned[column].fillna(FLAG_NONE).astype(np.int16)
    return aligned


def table_hdus(table, galaxy_catalogs, safe_name, invalid_values=(99.0, -99.0)):
    """``<GAL>_LAMEFF`` tables (split into parts above 999 columns)."""
    from astropy.table import Table

    hdus = []
    for galaxy, galaxy_df in galaxy_catalogs.items():
        if galaxy not in table.galaxies:
            continue
        frame = table_frame_for_catalogue(table, galaxy, galaxy_df, invalid_values)
        bands = table.bands(galaxy)
        per_band = len(COLUMN_SUFFIXES)
        capacity = max((_FITS_MAX_COLUMNS - 1) // per_band, 1)
        chunks = [bands[index:index + capacity] for index in range(0, len(bands), capacity)] or [[]]
        grids = set(table.grid(galaxy).values())
        for part, chunk in enumerate(chunks, start=1):
            columns = ["id"] + [
                f"{band}{suffix}" for band in chunk for suffix in COLUMN_SUFFIXES.values()
            ]
            hdu = fits.table_to_hdu(Table.from_pandas(frame[columns], index=False))
            name = f"{safe_name(galaxy).upper()}{LAMEFF_EXTNAME_SUFFIX}"
            hdu.name = name if len(chunks) == 1 else f"{name}_P{part:02d}"
            hdu.header["GALAXY"] = str(galaxy)
            hdu.header["PART"] = part
            hdu.header["NPART"] = len(chunks)
            hdu.header["LAMVER"] = (table.version, "Spec7DT effective-wavelength table version")
            hdu.header["LAMUNIT"] = ("um", "Unit of lam_eff, bw_eff and lam_std")
            hdu.header["LAMWGT"] = ("max(flux,0)", "Weight inside a bin")
            hdu.header["LAMGRID"] = (
                grids.pop() if len(grids) == 1 else "mixed",
                "native: cube pixels; interpolated: coarser grid",
            )
            hdu.header["LAMFLAG"] = FLAG_TEXT
            hdus.append(hdu)
    return hdus


def read_catalog_effective_wavelength(path):
    """Rebuild the :class:`EffectiveWavelengthTable` from the ``*_LAMEFF`` HDUs of a FITS catalogue.

    ``<galaxy>_Total`` rows are left out (they are recomputed when written).
    Returns ``None`` when the catalogue has no such HDU.
    """
    from astropy.table import Table

    galaxies = {}
    with fits.open(path) as hdul:
        for hdu in hdul[1:]:
            name = str(hdu.name).upper()
            if not isinstance(hdu, fits.BinTableHDU) or LAMEFF_EXTNAME_SUFFIX not in name:
                continue
            if not (name.endswith(LAMEFF_EXTNAME_SUFFIX) or "_LAMEFF_P" in name):
                continue
            galaxy = str(hdu.header.get("GALAXY", name.split(LAMEFF_EXTNAME_SUFFIX)[0]))
            frame = Table(hdu.data).to_pandas()
            frame["id"] = frame["id"].astype(str).str.strip()
            frame = frame.loc[~frame["id"].str.endswith("_Total")]
            entry = galaxies.setdefault(galaxy, {"id": None, "bands": [], "grid": {}, "columns": {}})
            if entry["id"] is None:
                entry["id"] = frame["id"].tolist()
            elif list(entry["id"]) != frame["id"].tolist():
                raise ValueError(f"{hdu.name} rows differ from the other parts of {galaxy}")
            grid = str(hdu.header.get("LAMGRID", "native"))
            for column in frame.columns:
                if column == "id":
                    continue
                entry["columns"][column] = frame[column].to_numpy()
                if column.endswith(COLUMN_SUFFIXES["lam_eff"]):
                    band = column[: -len(COLUMN_SUFFIXES["lam_eff"])]
                    entry["bands"].append(band)
                    entry["grid"][band] = grid
    if not galaxies:
        return None
    return EffectiveWavelengthTable(galaxies)


__all__ = [
    "BinnedWavelengthMaps",
    "CHECKPOINT_EXTNAME",
    "CUBE_HDUS",
    "EFFECTIVE_WAVELENGTH_KEY",
    "EffectiveWavelengthTable",
    "FLAG_CENTRE",
    "FLAG_NONE",
    "FLAG_UNWEIGHTED",
    "FLAG_WEIGHTED",
    "LAMEFF_EXTNAME_SUFFIX",
    "PROVENANCE_KEY",
    "bin_maps",
    "bin_wavelength_maps",
    "catalog_effective_wavelength",
    "catalogue_maps",
    "map_record",
    "read_catalog_effective_wavelength",
    "read_checkpoint_maps",
    "sample_native_maps",
    "table_entry",
    "table_hdus",
]
