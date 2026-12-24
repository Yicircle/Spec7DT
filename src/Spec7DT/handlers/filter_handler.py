from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union, Dict, Tuple
import numpy as np
from importlib import resources
import os
import re
import warnings

from .filter_properties import (
    FilterProperties,
    FilterPropertyCalculator,
    prepare_filter_curve,
)
from .catalog_adapters import get_catalog_columns
from ..utils.reporting import emit_alert, emit_detail


class SvoSourceNotFound(LookupError):
    """SVO FPS has no filters for the requested facility or instrument."""

    def __init__(self, source, role="facility"):
        super().__init__(f"SVO has no filters for {role} '{source}'")
        self.source = str(source)
        self.role = str(role)


def _get_svo_fps():
    """Import SVO only when a network-backed filter lookup is requested."""
    try:
        from astroquery.svo_fps import SvoFps
    except ImportError as exc:
        raise ImportError("astroquery is required to load filters from SVO") from exc
    try:
        SvoFps.TIMEOUT = float(os.environ.get("SPEC7DT_SVO_TIMEOUT", "10"))
    except Exception:
        pass
    return SvoFps


@dataclass
class FilterCurve:
    """Container for filter response curve data."""
    name: str
    wavelength: np.ndarray
    response: np.ndarray
    source_type: str  # 'default', 'file', 'array', or 'svo'
    source_path: Optional[str] = None
    unit_type: str = 'photon'  # 'photon' or 'energy'
    description: str = ''
    
    def __post_init__(self):
        """Validate and convert arrays to numpy."""
        self.wavelength, self.response = prepare_filter_curve(
            self.wavelength,
            self.response,
            require_positive_response=False,
        )

        if self.unit_type not in {'photon', 'energy'}:
            raise ValueError("unit_type must be either 'photon' or 'energy'")

    def get_properties(self) -> FilterProperties:
        """Calculate all supported properties for this filter curve."""
        return FilterPropertyCalculator.calculate(self.wavelength, self.response)

    @property
    def properties(self) -> FilterProperties:
        """Calculated filter response properties."""
        return self.get_properties()

    @property
    def pivot_wavelength(self) -> float:
        """Pivot wavelength of the response curve."""
        return FilterPropertyCalculator.pivot_wavelength(self.wavelength, self.response)

    @property
    def mean_wavelength(self) -> float:
        """Response-weighted mean wavelength."""
        return FilterPropertyCalculator.mean_wavelength(self.wavelength, self.response)

    @property
    def peak_wavelength(self) -> float:
        """Wavelength at maximum response."""
        return FilterPropertyCalculator.peak_wavelength(self.wavelength, self.response)

    @property
    def center_wavelength(self) -> float:
        """Center wavelength based on half-maximum crossings."""
        return FilterPropertyCalculator.center_wavelength(self.wavelength, self.response)

    @property
    def fwhm(self) -> float:
        """Full width at half maximum."""
        return FilterPropertyCalculator.fwhm(self.wavelength, self.response)
    
    def save_to_file(self, filepath: Union[str, Path]):
        """Save filter curve to ASCII .dat file with proper header format."""
        filepath = Path(filepath)
        
        # Create header lines
        header_lines = [
            f"# {self.name}",
            f"# {self.unit_type}",
            f"# {self.description}"
        ]
        
        # Write file manually to control header format exactly
        with open(filepath, 'w') as f:
            # Write header
            for line in header_lines:
                f.write(line + '\n')
            
            # Write data
            for wl, resp in zip(self.wavelength, self.response):
                f.write(f"{wl:.3f} {resp:.3f}\n")


class Filters:
    """Manages astronomical filter transmission curves from multiple sources."""
    _filters: Dict[str, FilterCurve] = {}
    _predefined_loaded: bool = False
    _failed_remote_filters: set[tuple[str, str, str]] = set()
    _svo_missing_sources: set[tuple[str, str]] = set()
    _SVO_SOURCE_ALIASES = {
        "SPIRE": ("Herschel", "SPIRE"),
        "PACS": ("Herschel", "PACS"),
        "IRAC": ("Spitzer", "IRAC"),
        "MIPS": ("Spitzer", "MIPS"),
        "SDSS": ("SLOAN", "SDSS"),
    }
    
    def __init__(self):
        """Initialize and load package-bundled filter curves."""
        self._load_predefined_filters()
    
    @classmethod
    def _load_predefined_filters(cls):
        """Load all .dat files from package filter_curves directory."""
        if cls._predefined_loaded:
            return

        try:
            filter_dir = resources.files("Spec7DT.reference.filter_curves")
            for filepath in filter_dir.iterdir():
                if filepath.name.endswith('.dat'):
                    try:
                        with resources.as_file(filepath) as file_path:
                            cls._load_from_file(file_path, source_type='default')
                    except Exception as e:
                        emit_alert(
                            f"Failed to load bundled filter curve: {e}",
                            context=filepath.name,
                            dedupe_key=f"filter.bundled.{filepath.name}",
                        )
            cls._predefined_loaded = True
        except Exception as e:
            emit_alert(
                f"Could not load bundled filter curves: {e}",
                dedupe_key="filter.bundled_collection",
            )
    
    @classmethod
    def _load_from_file(
        cls,
        filepath: Union[str, Path],
        name: Optional[str] = None,
        source_type: str = 'file',
    ):
        """
        Protected method: Load filter from ASCII file.
        Expected format: header lines starting with '#', then wavelength-response columns.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Filter file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        header = [line[1:].strip() for line in lines if line.startswith('#')]
        filter_name = header[0] if len(header) > 0 else filepath.stem
        unit_type = header[1].lower() if len(header) > 1 else 'photon'
        description = header[2] if len(header) > 2 else ''
        
        data = np.loadtxt(filepath, comments='#', ndmin=2)
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError("Filter file must contain wavelength and response columns")
        
        wavelength = data[:, 0]
        response = data[:, 1]
        
        if name:
            filter_name = name
        
        curve = FilterCurve(
            name=filter_name,
            wavelength=wavelength,
            response=response,
            source_type=source_type,
            source_path=str(filepath),
            unit_type=unit_type,
            description=description
        )
         
        cls._filters[filter_name] = curve
    
    @classmethod
    def _load_from_svo(cls, filter_id: str, name: Optional[str] = None):
        """
        Protected method: Load filter from SVO Filter Profile Service.
        
        Args:
            filter_id: SVO filter identifier (e.g., 'SLOAN/SDSS.u', '2MASS/2MASS.J')
            name: Optional custom name. If None, uses filter_id as name
        """
        SvoFps = _get_svo_fps()
        try:
            data = SvoFps.get_transmission_data(filter_id)
            wavelength = data['Wavelength'].to('angstrom').value
            transmission = data['Transmission'].value

            facility_name = filter_id.split("/")[0]
            description = ''
            unit_type = 'photon'

            try:
                meta = SvoFps.get_filter_list(facility=facility_name).to_pandas()
                meta = meta[meta['filterID'] == filter_id].reset_index(drop=True)
                if len(meta) > 0:
                    description = f"{meta.loc[0, 'Description']}"
                    unit_type = "photon" if int(meta.loc[0, 'DetectorType']) else "energy"
            except Exception:
                pass

            filter_name = name if name else filter_id
            curve = FilterCurve(
                name=filter_name,
                wavelength=wavelength,
                response=transmission,
                source_type='svo',
                source_path="SVO Filter Service Web",
                unit_type=unit_type,
                description=description
            )
            
            cls._filters[filter_name] = curve
            
        except Exception as e:
            raise ValueError(f"Failed to load SVO filter '{filter_id}': {str(e)}")

    @classmethod
    def _resolved_cache_dir(cls, cache_dir: Union[str, Path, None] = None) -> Path:
        if cache_dir is not None:
            return Path(cache_dir).expanduser()
        env_path = os.environ.get("SPEC7DT_FILTER_CACHE")
        if env_path:
            return Path(env_path).expanduser()
        return Path("~/.cache/Spec7DT/filter_curves").expanduser()

    @staticmethod
    def _safe_cache_stem(name: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")

    @classmethod
    def _canonical_filter_name(cls, name: str,
                               facility: Optional[str] = None,
                               instrument: Optional[str] = None) -> str:
        if facility and instrument and facility.lower() != instrument.lower():
            return f"{facility}.{instrument}.{name}"
        if facility:
            return f"{facility}.{name}"
        if instrument:
            return f"{instrument}.{name}"
        return name

    @classmethod
    def _cache_lookup_names(cls, name: str,
                            facility: Optional[str] = None,
                            instrument: Optional[str] = None) -> list[str]:
        names = [
            cls._canonical_filter_name(name, facility=facility, instrument=instrument),
            cls._canonical_filter_name(name, facility=facility),
            cls._canonical_filter_name(name, instrument=instrument),
            name,
        ]
        seen = set()
        unique = []
        for candidate in names:
            key = candidate.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(candidate)
        return unique

    @classmethod
    def _load_from_cache(cls, name: str,
                         facility: Optional[str] = None,
                         instrument: Optional[str] = None,
                         cache_dir: Union[str, Path, None] = None) -> Optional[FilterCurve]:
        cache_path = cls._resolved_cache_dir(cache_dir)
        if not cache_path.exists():
            return None

        for lookup_name in cls._cache_lookup_names(name, facility=facility, instrument=instrument):
            filepath = cache_path / f"{cls._safe_cache_stem(lookup_name)}.dat"
            if not filepath.exists():
                continue
            cls._load_from_file(
                filepath,
                name=cls._canonical_filter_name(name, facility=facility, instrument=instrument),
                source_type="cache",
            )
            return cls.get_filter(name=name, facility=facility, instrument=instrument)
        return None

    @classmethod
    def _save_to_cache(cls, curve: FilterCurve,
                       cache_dir: Union[str, Path, None] = None) -> None:
        cache_path = cls._resolved_cache_dir(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        filepath = cache_path / f"{cls._safe_cache_stem(curve.name)}.dat"
        curve.save_to_file(filepath)

    @classmethod
    def _svo_search_attempts(cls, name: str,
                             facility: Optional[str] = None,
                             instrument: Optional[str] = None) -> list[tuple[Optional[str], Optional[str], str]]:
        attempts = []

        def add(source_facility, source_instrument):
            candidate = (source_facility, source_instrument, name)
            key = tuple("" if item is None else str(item).lower() for item in candidate)
            if key not in seen:
                seen.add(key)
                attempts.append(candidate)

        seen = set()
        add(facility, instrument)

        for source in (facility, instrument):
            if source is None:
                continue
            alias = cls._SVO_SOURCE_ALIASES.get(str(source).upper())
            if alias is not None:
                add(alias[0], alias[1])

        if facility and instrument is None:
            add(None, facility)
        if instrument and facility is None:
            add(instrument, None)

        return attempts

    @classmethod
    def ensure_filter(cls, name: str,
                      facility: Optional[str] = None,
                      instrument: Optional[str] = None,
                      allow_svo: bool = True,
                      cache: bool = True,
                      cache_dir: Union[str, Path, None] = None,
                      unknown_policy: Optional[str] = None,
                      warn: bool = True) -> FilterCurve:
        """
        Ensure a filter curve is available from registry/local references, cache, or SVO.
        """
        try:
            return cls.get_filter(name=name, facility=facility, instrument=instrument)
        except (KeyError, ValueError):
            pass

        # SPHEREx mosaic channels have an authoritative packaged response
        # library. Resolve those locally before consulting user caches or SVO.
        try:
            from .spherex_response import ensure_local_spherex_filter

            local_spherex = ensure_local_spherex_filter(cls, name, facility)
        except KeyError:
            local_spherex = None
        if local_spherex is not None:
            return local_spherex

        if cache:
            try:
                cached = cls._load_from_cache(
                    name=name,
                    facility=facility,
                    instrument=instrument,
                    cache_dir=cache_dir,
                )
                if cached is not None:
                    return cached
            except Exception as exc:
                if warn:
                    warnings.warn(f"Failed to load cached filter '{facility}.{name}': {exc}")

        if not allow_svo:
            raise KeyError(f"Filter '{name}' not found in local references or cache.")

        failure_key = (
            "" if facility is None else str(facility).lower(),
            "" if instrument is None else str(instrument).lower(),
            str(name).lower(),
        )
        if failure_key in cls._failed_remote_filters:
            raise KeyError(f"Previous SVO lookup failed for filter '{facility}.{name}'.")

        errors = []
        not_in_svo = []
        canonical_name = cls._canonical_filter_name(name, facility=facility, instrument=instrument)
        for source_facility, source_instrument, source_name in cls._svo_search_attempts(
            name,
            facility=facility,
            instrument=instrument,
        ):
            source_key = (
                ("facility", str(source_facility).lower()) if source_facility
                else ("instrument", str(source_instrument).lower())
            )
            if source_key in cls._svo_missing_sources:
                not_in_svo.append(str(source_facility or source_instrument))
                continue
            try:
                filter_id = cls._search_svo_filter(
                    facility=source_facility,
                    instrument=source_instrument,
                    filter_name=source_name,
                )
                cls._load_from_svo(filter_id, canonical_name)
                curve = cls.get_filter(name=name, facility=facility, instrument=instrument)
                if cache:
                    try:
                        cls._save_to_cache(curve, cache_dir=cache_dir)
                    except Exception as exc:
                        if warn:
                            warnings.warn(f"Failed to cache filter '{curve.name}': {exc}")
                return curve
            except SvoSourceNotFound as exc:
                cls._svo_missing_sources.add((exc.role, exc.source.lower()))
                not_in_svo.append(exc.source)
            except Exception as exc:
                source = ".".join(str(item) for item in (source_facility, source_instrument, source_name) if item)
                errors.append(f"{source}: {exc}")

        cls._failed_remote_filters.add(failure_key)
        if not errors:
            sources = ", ".join(dict.fromkeys(not_in_svo))
            raise KeyError(
                f"No filter curve for {canonical_name}: not bundled or cached, "
                f"and SVO has no filters for {sources}."
            )
        raise KeyError(
            f"Filter '{name}' not found locally/cache and SVO lookup failed. "
            f"Attempts: {'; '.join(errors)}"
        )

    @classmethod
    def ensure_filters_for_image_set(cls, image_set,
                                     allow_svo: bool = True,
                                     cache: bool = True,
                                     cache_dir: Union[str, Path, None] = None,
                                     unknown_policy: str = "best_effort",
                                     warn: bool = True) -> dict[str, list[str]]:
        """
        Preload all filter curves referenced by a GalaxyImageSet-like data tree.
        """
        loaded = []
        missing = []
        seen = set()

        for galaxy_data in getattr(image_set, "data", {}).values():
            for observatory, bands in galaxy_data.items():
                for band in bands:
                    key = (str(observatory), str(band))
                    if key in seen:
                        continue
                    seen.add(key)

                    try:
                        curve = cls.ensure_filter(
                            name=band,
                            facility=observatory,
                            allow_svo=allow_svo,
                            cache=cache,
                            cache_dir=cache_dir,
                            unknown_policy=unknown_policy,
                            warn=warn,
                        )
                        loaded.append(curve.name)
                    except Exception as exc:
                        if unknown_policy == "strict":
                            raise
                        label = f"{observatory}.{band}"
                        missing.append(label)

        if missing and warn:
            emit_alert(
                f"No filter curve for {len(missing)} band(s): {', '.join(missing)}. "
                "Galactic extinction of these bands is approximated or skipped (header EXTCORR); "
                "add curves with Filters.load_filter(path).",
                dedupe_key="filter.missing_curves." + ",".join(missing),
            )
        return {"loaded": loaded, "missing": missing}
    
    @classmethod
    def _search_svo_filter(cls, facility: Optional[str] = None,
                           instrument: Optional[str] = None,
                           filter_name: Optional[str] = None) -> str:
        """
        Search SVO database for filter ID using flexible naming.
        
        Args:
            facility: Facility/Observatory name (case-insensitive)
            instrument: Instrument name (case-insensitive)
            filter_name: Filter band name (case-insensitive)
            
        Returns:
            Best matching SVO filter ID
        """
        
        # Build query parameters (SVO accepts these fields)
        query_params = {}
        if facility:
            query_params['facility'] = facility
        if instrument:
            query_params['instrument'] = instrument
        
        if not facility and not instrument:
            raise ValueError("SVO lookup needs a facility or an instrument")
        SvoFps = _get_svo_fps()
        # astroquery: get_filter_list(facility, *, instrument=None) needs a facility;
        # instrument-only queries go through data_from_svo. SVO answers an unknown
        # facility/instrument with IndexError.
        try:
            if facility:
                try:
                    if instrument:
                        filter_list = SvoFps.get_filter_list(facility, instrument=instrument)
                    else:
                        filter_list = SvoFps.get_filter_list(facility)
                except IndexError:
                    if not instrument:
                        raise SvoSourceNotFound(facility)
                    try:
                        filter_list = SvoFps.get_filter_list(facility)
                    except IndexError:
                        raise SvoSourceNotFound(facility)
            else:
                try:
                    filter_list = SvoFps.data_from_svo(query={"Instrument": instrument})
                except IndexError:
                    raise SvoSourceNotFound(instrument, role="instrument")
        except SvoSourceNotFound:
            raise
        except Exception as e:
            raise ValueError(f"SVO query failed: {str(e)}")

        if len(filter_list) == 0:
            if facility:
                raise SvoSourceNotFound(facility)
            raise SvoSourceNotFound(instrument, role="instrument")
        
        if filter_name:
            filter_name_lower = filter_name.lower()
            matches = []
            
            for row in filter_list:
                filter_id = row['filterID']
                band = filter_id.split('.')[-1].split('/')[-1].lower()
                
                if band == filter_name_lower or filter_name_lower in band:
                    matches.append(filter_id)
            
            if len(matches) == 0:
                raise ValueError(f"No filter matching '{filter_name}' found in {len(filter_list)} results")
            elif len(matches) > 1:
                exact_match = [_filter_id for _filter_id in matches if filter_name_lower == _filter_id.split('.')[-1].split('/')[-1].lower()]
                if len(exact_match) == 1:
                    matches = exact_match
                else:
                    pass
            
            return matches[0]
        else:
            return filter_list[0]['filterID']
    
    @classmethod
    def load_filter(cls, source: Union[str, Path], name: Optional[str] = None,
                   facility: Optional[str] = None, instrument: Optional[str] = None,
                   filter_name: Optional[str] = None):
        """
        Load filter from file or SVO service.
        
        For files:
            load_filter('path/to/filter.dat')
            load_filter('custom_filter.dat', name='my_filter')
        
        For SVO (flexible naming):
            load_filter('svo', facility='SLOAN', instrument='SDSS', filter_name='u')
            load_filter('svo', facility='2MASS', filter_name='J')
            load_filter('svo', instrument='WFC3', filter_name='F606W')
        
        Args:
            source: File path or 'svo' for SVO service
            name: Optional custom name for the filter
            facility: Facility name (for SVO, case-insensitive)
            instrument: Instrument name (for SVO, case-insensitive)
            filter_name: Filter band name (for SVO, case-insensitive)
        """
        source_str = str(source).lower()
        
        if source_str == 'svo':
            if not any([facility, instrument, filter_name]):
                raise ValueError("Must provide at least one of: facility, instrument, or filter_name")
            
            filter_id = cls._search_svo_filter(facility, instrument, filter_name)
            
            if name:
                final_name = name
            else:
                final_name = filter_id
            
            cls._load_from_svo(filter_id, final_name)
        else:
            cls._load_from_file(str(source), name=name)
    
    @classmethod
    def add_custom(cls, name: str, wavelength: np.ndarray, response: np.ndarray, 
                   unit_type: str = 'photon', description: str = '',
                   announce: bool = True):
        """
        Add custom filter from arrays.

        ``announce=False`` is useful for trusted filter libraries that register
        many curves as one operation.
        
        Args:
            name: Filter name
            wavelength: Wavelength array (Angstroms)
            response: Transmission/response array
            unit_type: 'photon' or 'energy'
            description: Optional description
            announce: Emit the normal one-line registration detail
        """
        curve = FilterCurve(
            name=name,
            wavelength=wavelength,
            response=response,
            source_type='array',
            source_path=None,
            unit_type=unit_type,
            description=description
        )
        
        cls._filters[name] = curve
        if announce:
            emit_detail(f"Added custom filter: {name}")

    @classmethod
    def _matching_filter_keys(cls, name: str,
                              facility: Optional[str] = None,
                              instrument: Optional[str] = None) -> list:
        """Return filter keys matching a flexible name query."""
        cls._load_predefined_filters()
        name_lower = name.lower()
        keys = list(cls._filters.keys())

        exact = [key for key in keys if key.lower() == name_lower]
        if exact:
            return exact

        candidates = []
        if facility and instrument:
            candidates.append(f"{facility}/{instrument}.{name}".lower())
            candidates.append(f"{facility}.{instrument}.{name}".lower())
            candidates.append(f"{facility}_{instrument}_{name}".lower())
        if facility:
            candidates.append(f"{facility}.{name}".lower())
            candidates.append(f"{facility}_{name}".lower())
        if instrument:
            candidates.append(f"{instrument}.{name}".lower())
            candidates.append(f"{instrument}_{name}".lower())

        for candidate in candidates:
            matches = [key for key in keys if key.lower() == candidate]
            if matches:
                return matches

        matches = []
        for key in keys:
            key_lower = key.lower()
            band = key_lower.split('/')[-1].split('.')[-1].split('_')[-1]
            if band != name_lower:
                continue
            if facility and facility.lower() not in key_lower:
                continue
            if instrument and instrument.lower() not in key_lower:
                continue
            matches.append(key)

        return matches

    @classmethod
    def resolve_name(cls, name: str,
                     facility: Optional[str] = None,
                     instrument: Optional[str] = None) -> str:
        """Return the canonical registered filter name for a lookup query."""
        if name is None:
            raise ValueError("Filter name must be provided")

        matches = cls._matching_filter_keys(name, facility=facility, instrument=instrument)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise KeyError(f"Filter '{name}' is ambiguous. Matches: {matches}")
        raise KeyError(f"Filter '{name}' not found. Available: {cls.list_filters()}")
    
    @classmethod
    def get_filter_curve(cls, name: str = None, 
                    facility: Optional[str] = None, 
                    instrument: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get wavelength and transmission arrays for a filter.
        
        Args:
            name: Filter name
            
        Returns:
            Tuple of (wavelength, response) arrays
        """
        curve = cls.get_filter(name=name, facility=facility, instrument=instrument)
        return curve.wavelength, curve.response

    @classmethod
    def get_filter_properties(cls, name: str = None,
                              facility: Optional[str] = None,
                              instrument: Optional[str] = None) -> FilterProperties:
        """Get calculated response-curve properties for a filter."""
        return cls.get_filter(name=name, facility=facility, instrument=instrument).get_properties()
    
    @classmethod
    def get_filter(cls, name: str = None, 
                    facility: Optional[str] = None, 
                    instrument: Optional[str] = None) -> FilterCurve:
        """
        Get complete FilterCurve object for a filter.
        
        Args:
            name: Filter name
            
        Returns:
            FilterCurve object
        """
        return cls._filters[cls.resolve_name(name, facility=facility, instrument=instrument)]
    
    @classmethod
    def get_all_filters(cls):
        return [_filter.split("/")[-1].split(".")[-1] for _filter in cls.list_filters()]
    
    @classmethod
    def list_filters(cls) -> list:
        """Return list of available filter names."""
        cls._load_predefined_filters()
        return list(cls._filters.keys())
    
    def __getitem__(self, name: str) -> FilterCurve:
        """Allow dictionary-style access to filters."""
        return self.get_filter(name)
    
    def __contains__(self, name: str) -> bool:
        """Check if filter exists."""
        try:
            self.get_filter(name)
            return True
        except (KeyError, ValueError):
            return False
    
    def __len__(self) -> int:
        """Return number of loaded filters."""
        return len(self._filters)
    
    def __repr__(self) -> str:
        """String representation showing loaded filters."""
        return f"Filter({len(self)} filters: {', '.join(self.list_filters())})"
    
    
    @classmethod
    def get_catcols(cls, cat_type, col_names):
        """Backward-compatible catalog adapter lookup."""
        warnings.warn(
            "Filters.get_catcols() is deprecated; use "
            "Spec7DT.handlers.catalog_adapters.get_catalog_columns() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return get_catalog_columns(cat_type, col_names)
    
    
    def cigale(self):
        warnings.warn(
            "Filters.cigale() is deprecated; use catalog_adapters.cigale_columns().",
            DeprecationWarning,
            stacklevel=2,
        )
        return get_catalog_columns("cigale")
    
    def eazy(self, col_names):
        warnings.warn(
            "Filters.eazy() is deprecated; use catalog_adapters.eazy_columns().",
            DeprecationWarning,
            stacklevel=2,
        )
        return get_catalog_columns("eazy", col_names)
    
    def lephare(self):
        warnings.warn(
            "Filters.lephare() is deprecated; use catalog_adapters.lephare_columns().",
            DeprecationWarning,
            stacklevel=2,
        )
        return get_catalog_columns("lephare")
    
    def ppxf(self):
        warnings.warn(
            "Filters.ppxf() is deprecated; use catalog_adapters.ppxf_columns().",
            DeprecationWarning,
            stacklevel=2,
        )
        return get_catalog_columns("ppxf")
    
    
    def goyangyi(self):
        warnings.warn(
            "Filters.goyangyi() is deprecated; use catalog_adapters.get_catalog_columns().",
            DeprecationWarning,
            stacklevel=2,
        )
        return get_catalog_columns("goyangyi")
