import math
import warnings
from collections.abc import Mapping
from functools import partial

import numpy as np
from .utility import Observatories, useful_functions
from .reporting import emit_alert

# Error assigned to pixels without a valid measurement (same as the Gaia-mask fill).
INVALID_ERROR_FILL = 999.0


def invalid_bin_errors(error):
    """Entries without a usable error: not finite, <= 0, or ``INVALID_ERROR_FILL`` and above."""
    error = np.asarray(error, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(error) | ~(error > 0) | (error >= INVALID_ERROR_FILL)

# 7DT ADU -> mJy zero-point keys, first header match wins. ZP_TOT is the
# total-flux (ePSF EE(5")-corrected) zero point; ZP_AUTO the Kron-aperture one.
DEFAULT_7DT_ZP_KEYS = ("ZP_TOT", "ZP_AUTO")
# Resumed runs whose checkpoint predates unit_config keep their original key.
LEGACY_7DT_ZP_KEYS = ("ZP_AUTO",)


def normalize_unit_config(unit_config=None, *, default_zp_keys=DEFAULT_7DT_ZP_KEYS):
    """Canonical ``{"7DT": {"zp_keys": [...]}}`` form of ``execute_pipeline(unit_config=...)``.

    ``unit_config["7DT"]["zp_keys"]`` is the ordered list of header keys tried for
    the 7DT zero point; a single string is accepted. Missing entries use
    ``default_zp_keys``.
    """
    if unit_config is None:
        unit_config = {}
    if not isinstance(unit_config, Mapping):
        raise TypeError("unit_config must be a mapping like {'7DT': {'zp_keys': [...]}}")
    seven_dt = {}
    for key, value in unit_config.items():
        if Observatories.normalize_name(key) == "7DT":
            if not isinstance(value, Mapping):
                raise TypeError("unit_config['7DT'] must be a mapping")
            seven_dt = dict(value)
        else:
            raise ValueError(f"unit_config: unsupported observatory {key!r} (only '7DT')")
    unknown = set(seven_dt) - {"zp_keys"}
    if unknown:
        raise ValueError(f"unit_config['7DT']: unknown option(s) {sorted(unknown)}")
    keys = seven_dt.get("zp_keys", default_zp_keys)
    if isinstance(keys, str):
        keys = (keys,)
    keys = [str(key).strip().upper() for key in keys]
    if not keys or any(not key for key in keys):
        raise ValueError("unit_config['7DT']['zp_keys'] must be a non-empty list of header keys")
    return {"7DT": {"zp_keys": keys}}


def select_zero_point(header, zp_keys=DEFAULT_7DT_ZP_KEYS):
    """``(key, value)`` of the first ``zp_keys`` entry present in ``header`` with a finite value."""
    if isinstance(zp_keys, str):
        zp_keys = (zp_keys,)
    for key in zp_keys:
        try:
            value = header[key]
        except (KeyError, TypeError):
            continue
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError):
            finite = False
        if finite:
            return key, value
    raise KeyError(f"Zero Point value is not found; looked for {list(zp_keys)}.")


def zero_point_error(header, zp_key):
    """``(key, value)`` of the error card matching ``zp_key`` (``E<zp_key>``), value ``None`` if absent."""
    error_key = f"E{zp_key}"
    try:
        value = float(header[error_key])
    except (KeyError, TypeError, ValueError):
        return error_key, None
    return error_key, (value if math.isfinite(value) else None)

class conversion:
    def __init__(self):
        self.obs_match = {'GALEX': self.GALEX,
                         'SDSS': self.SDSS,
                         '7DT': self.SDT,
                         'PS1': self.PanStarr1,
                         'Spitzer': self.Spitzer,
                         'WISE': self.WISE,
                         '2MASS': self.TMASS,
                         'UKIRT': self.UKIRT,
                         'SPHEREx': self.SPHEREx,
                         'PACS': self.pacs,
                         'SPIRE': self.spire
                         }
        self.supported_bands = {
            "GALEX": {"FUV", "NUV"},
            "WISE": {"w1", "w2", "w3", "w4"},
            "2MASS": {"j", "h", "k", "ks"},
            "UKIRT": {"Y", "J", "H", "K"},
        }
    
    def unitConvertor(self, image_data, header, error_data, galaxy_name, observatory, band, image_set, filter_config=None, unit_config=None):
        """
        Convert image data to consistent flux units based on observatory and band.
        
        Parameters:
        -----------
        image_data : array-like
            Raw image data to be converted
        header : dict
            FITS header or dictionary containing metadata
        galaxy_name : str
            Name of the galaxy (for logging/tracking purposes)
        observatory : str
            Observatory name (key in obs_match)
        band : str
            Filter/band name
        unit_config : dict, optional
            ``{"7DT": {"zp_keys": [...]}}``; 7DT zero-point keys in priority order
            (default ``DEFAULT_7DT_ZP_KEYS``). The key and value used are written to
            the output header as ``ZPKEY``/``ZPUSED`` (and ``EZPKEY``/``EZPUSED``).

        Returns:
        --------
        array-like
            Converted flux data in mJy
        """
        
        filter_config = filter_config or {}
        unknown_policy = filter_config.get("unknown_policy", "best_effort")
        conversion_observatory = Observatories.normalize_name(observatory)

        # Check if observatory is supported
        if conversion_observatory not in self.obs_match:
            message = (
                f"Observatory '{observatory}' not supported. "
                f"Available observatories: {list(self.obs_match.keys())}"
            )
            if unknown_policy == "strict":
                raise ValueError(message)
            warnings.warn(f"Skipping unit conversion for {galaxy_name}/{observatory}/{band}: {message}")
            return

        if self._unsupported_band(conversion_observatory, band):
            message = f"Filter '{band}' not supported for observatory '{conversion_observatory}'."
            if unknown_policy == "strict":
                raise ValueError(message)
            warnings.warn(f"Skipping unit conversion for {galaxy_name}/{observatory}/{band}: {message}")
            return
        
        # Get the conversion function
        conversion_func = self.obs_match[conversion_observatory]
        zero_point_cards = {}
        if conversion_observatory == "7DT":
            zp_keys = normalize_unit_config(unit_config)["7DT"]["zp_keys"]
            zp_key, zp_value = select_zero_point(header, zp_keys)
            if zp_key != zp_keys[0]:
                note = (
                    " ZP_AUTO is fitted on Kron fluxes, so extended emission comes out "
                    "about 5-14 % too bright compared with ZP_TOT."
                    if zp_key == "ZP_AUTO" else ""
                )
                emit_alert(
                    f"zero point {zp_keys[0]} is missing or not finite; using {zp_key} "
                    f"(ZPKEY={zp_key}).{note}",
                    context=f"{galaxy_name}/{observatory}/{band}",
                    dedupe_key=f"unit.zp_fallback.{galaxy_name}.{observatory}.{band}",
                )
            ezp_key, ezp_value = zero_point_error(header, zp_key)
            # Both maps use the same selected key.
            conversion_func = partial(self.SDT, zp_keys=(zp_key,))
            zero_point_cards = {
                "ZPKEY": (zp_key, "Spec7DT: header ZP key used for 7DT ADU->mJy"),
                "ZPUSED": (float(zp_value), "[mag] Spec7DT: AB zero point used"),
            }
            # EZPKEY always names the matching error card, so the calibration floor
            # never falls back to another zero point's error.
            zero_point_cards["EZPKEY"] = (ezp_key, "Spec7DT: error key of ZPKEY")
            if ezp_value is not None:
                zero_point_cards["EZPUSED"] = (ezp_value, "[mag] Spec7DT: error of ZPUSED")

        try:
            # All functions now have standardized signature
            convert_im, convert_err = conversion_func(image_data, header, band), conversion_func(error_data, header, band)
            # Pixels without a valid measurement get zero flux and the invalid-error
            # fill value (the Gaia-mask convention), so a bin that touches one can
            # never report a small error. Invalid: non-finite flux or error, or an
            # error <= 0 (0.18, P3: pixels SWarp left at 0 +- 0 count here too).
            convert_im = np.asarray(convert_im)
            convert_err = np.asarray(convert_err)
            with np.errstate(invalid="ignore"):
                nonpositive = np.isfinite(convert_err) & ~(convert_err > 0)
                invalid = ~np.isfinite(convert_im) | ~np.isfinite(convert_err) | nonpositive
            convert_im = np.where(invalid, 0.0, convert_im)
            convert_err = np.where(invalid, INVALID_ERROR_FILL, convert_err)
            target = f"{galaxy_name}/{observatory}/{band}"
            n_nonpositive = int(np.count_nonzero(nonpositive))
            if n_nonpositive:
                emit_alert(
                    f"{n_nonpositive} pixels have a finite error <= 0; they are treated as "
                    f"invalid (flux 0, error {INVALID_ERROR_FILL:g})",
                    context=target,
                    dedupe_key=f"unit.error_nonpositive.{target}",
                )

            image_set.update_data(convert_im.astype(np.float32), galaxy_name, observatory, band)
            image_set.update_error(convert_err.astype(np.float32), galaxy_name, observatory, band)
            updated_header = header.copy()
            updated_header["BUNIT"] = ("mJy", "Spec7DT flux density unit")
            updated_header["NINVALID"] = (
                int(np.count_nonzero(invalid)), "Invalid pixels (flux 0, error fill)"
            )
            updated_header["NERRLE0"] = (n_nonpositive, "Invalid pixels with a finite error <= 0")
            for card_key, card in zero_point_cards.items():
                updated_header[card_key] = card
            update_header = getattr(image_set, "update_header", None)
            if callable(update_header):
                update_header(updated_header, galaxy_name, observatory, band)
                
        except Exception:
            raise

    def _unsupported_band(self, observatory, band):
        supported = self.supported_bands.get(observatory)
        if supported is None:
            return False
        band = "" if band is None else str(band)
        return band.lower() not in {value.lower() for value in supported}
    
    # UVs
    def GALEX(self, image_data, header=None, band=None):
        if band == 'FUV':
            coeff = 1.4 * 1e-15
            l_eff = 1535.08
        elif band == 'NUV':
            coeff = 2.06 * 1e-16
            l_eff = 2300.78
        else:
            raise ValueError(f'Unknown filter name: {band}')
        
        f_lambda = coeff * image_data
        f_nu = f_lambda * (l_eff ** 2) * 3.33564095e4 * 1e3
        return np.array(f_nu)
    
    
    # Opticals
    def SDSS(self, image_data, header=None, band=None):  # nmgy
        return np.array(image_data) * 3.631 * 10 ** (-3)
    
    def SDT(self, image_data, header, band=None, zp_keys=DEFAULT_7DT_ZP_KEYS):  # ADU
        _, ZP = select_zero_point(header, zp_keys)
        flux = image_data * 10 ** (-0.4 * (ZP - 8.90)) * 1e3
        return flux

    def PanStarr1(self, image_data, header, band=None):
        exptime = header['EXPTIME']
        mag = -2.5 * np.log10(image_data) + 25 + 2.5 * np.log10(exptime)
        flux = 10 ** (-0.4 * mag) * 3631 * 1e3
        return flux
    
    
    # IRs
    def Spitzer(self, image_data, header=None, band=None):  # MJy/sr
        pixel_scale = useful_functions.get_pixel_scale(header, typical=0.0001666667)
        return 1e9 * ((pixel_scale / 206265.0) ** 2) * image_data
    
    def SPHEREx(self, image_data, header=None, band=None):  # MJy/sr
        # pixel_scale = useful_functions.get_pixel_scale(header, typical=0.0017222222)
        # return 1e9 * ((pixel_scale / 206265.0) ** 2) * image_data
        return image_data
    
    def WISE(self, image_data, header=None, band=None):  #ADU/DN
        # WISE flux calibration factors
        F_nu0 = {'w1': 309.540,
                'w2': 171.787,
                'w3': 31.674,
                'w4': 8.363
                }
        M_inst0 = {'w1': 20.5,
                'w2': 19.5,
                'w3': 18.0,
                'w4': 13.0
                }
        
        band = band.lower()

        image_data = np.where(image_data == 0, 0.1, image_data)
        image_data = np.where(np.isnan(image_data), 0.1, image_data)
        M_cal = M_inst0[band] - 2.5 * np.log10(image_data)
        flux = np.power(10, - M_cal / 2.5) * F_nu0[band] * 1e3
        return flux
    
    def TMASS(self, image_data, header, band=None):
        zp_2mass = {'j': 21.1258,
                    'h': 20.7288,
                    'k': 20.1106,
                    'ks': 20.1106
                    }
        zpflux_2mass = {'j': 1594,
                        'h': 1024,
                        'k': 666.7,
                        'ks': 666.7
                        }

        mag = -2.5 * np.log10(image_data) + zp_2mass[header.get("FILTER", band.lower())]
        f_nu = 10 ** (-0.4 * mag) * zpflux_2mass[header.get("FILTER", band.lower())] * 1e3  # [mJy]
        return f_nu

    def UKIRT(self, image_data, header, band=None):  # ADU
        zero_point_flux = {
            'Y': 2092,
            'J': 1570,
            'H': 1019,
            'K': 653,
        }

        band = str(band).strip().upper()
        try:
            magnitude_zero_point = float(header['MAGZPT'])
        except KeyError as exc:
            raise KeyError("Magnitude zero point 'MAGZPT' is not found.") from exc
        try:
            exposure_time = float(header['EXP_TIME'])
        except KeyError as exc:
            raise KeyError("Exposure time 'EXP_TIME' is not found.") from exc

        if exposure_time <= 0:
            raise ValueError("Exposure time 'EXP_TIME' must be positive.")

        # Equivalent to converting ADU/exposure_time to a Vega magnitude and
        # then converting that magnitude to mJy. Keeping the expression linear
        # also makes it valid for uncertainty maps and background-subtracted data.
        conversion_factor = (
            1e3
            * zero_point_flux[band]
            * 10 ** (-0.4 * magnitude_zero_point)
            / exposure_time
        )
        return np.asarray(image_data) * conversion_factor
    
    # sub-mms
    def pacs(self, image_data, header=None, band=None):  # Jy/pixel
        return 1e3 * image_data
    
    def spire(self, image_data, header=None, band=None):  # Jy/pixel
        return 1e3 * image_data
