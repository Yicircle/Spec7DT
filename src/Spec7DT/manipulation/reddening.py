import warnings

import numpy as np

from ..handlers.filter_handler import Filters
from ..noise.calibration import SEVEN_DT_BAND_NAME
from ..utils.utility import useful_functions
from ..utils.reporting import emit_alert, emit_detail

# Schlafly & Finkbeiner (2011) recalibration of the SFD (1998) E(B-V) map.
SFD_EBV_SCALE = 0.86
# Wavelength range [Angstrom] of reddening_ccm.
CCM89_RANGE = (9.1e2, 3.3e4)
# A band is inside the range when its response above this fraction of the peak is.
RESPONSE_EDGE_FRACTION = 0.01


class Reddening:
    """Galactic (Milky Way) extinction correction with the CCM89 law (R_V = 3.1).

    E(B-V) comes from, in order: a per-galaxy value (``galaxy_metadata={gal: {"ebv": x}}``),
    0.86 x SFD at the galaxy position, and the Planck map as a last resort (with an alert,
    because at a galaxy centre it includes the galaxy's own dust). Every band records
    ``EXTCORR`` (and ``EXTEBV``/``EXTMAP``/``EXTAMAG`` when corrected) in its header.
    """

    def __init__(self):
        # The dustmaps configuration belongs to the user; it is never reset here.
        self.filter_inst = Filters()
        self._dust_queries = {}

    @staticmethod
    def _record(image_set, header, galaxy_name, observatory, band, status, **cards):
        """Write EXTCORR (+ optional value cards) into the live band header."""
        if header is None:
            return
        try:
            header["EXTCORR"] = (str(status), "Galactic extinction correction")
            for key, (value, comment) in cards.items():
                header[key] = (value, comment)
        except Exception:
            return
        updater = getattr(image_set, "update_header", None)
        if callable(updater):
            try:
                updater(header, galaxy_name, observatory, band)
            except Exception:
                pass

    def _skip(self, image_set, header, reason, status, message):
        emit_alert(
            f"Galactic extinction NOT corrected: {message}",
            context=self._target,
            dedupe_key=f"reddening.skip.{reason}.{self._target}",
        )
        self._record(image_set, header, self.obj, self.obs, self.filt, status)

    def _dust_query(self, name):
        if name not in self._dust_queries:
            if name == "sfd":
                from dustmaps.sfd import SFDQuery

                self._dust_queries[name] = SFDQuery()
            else:
                from dustmaps.planck import PlanckQuery

                self._dust_queries[name] = PlanckQuery()
        return self._dust_queries[name]

    def galactic_ebv(self, coords, galaxy_name, metadata_resolver=None):
        """Return ``(E(B-V), source)`` for a galaxy position.

        ``source`` is ``'manual'``, ``'SFDx0.86'`` or ``'Planck'``. Raises when no map works.
        """
        getter = getattr(metadata_resolver, "get_ebv", None)
        if callable(getter):
            value = getter(galaxy_name)
            if value is not None:
                return float(value), "manual"
        try:
            return SFD_EBV_SCALE * float(self._dust_query("sfd")(coords)), "SFDx0.86"
        except Exception as sfd_exc:
            sfd_error = sfd_exc
        ebv = float(self._dust_query("planck")(coords))
        emit_alert(
            f"SFD dust map unavailable ({sfd_error}); E(B-V)={ebv:.3f} is taken from the "
            "Planck map at the galaxy centre, which includes the galaxy's own dust and can "
            "over-correct. Install the SFD map (dustmaps.sfd.fetch()) or give "
            f"galaxy_metadata={{'{galaxy_name}': {{'ebv': value}}}}.",
            context=galaxy_name,
            dedupe_key=f"reddening.planck_fallback.{galaxy_name}",
        )
        return ebv, "Planck"

    @staticmethod
    def nominal_wavelength(observatory, band):
        """Return the nominal central wavelength [Angstrom] encoded in a band name, or None.

        Only 7DT names (``m650``, ``m769w``: centre in nm) are interpreted.
        """
        if str(observatory).upper() != "7DT":
            return None
        match = SEVEN_DT_BAND_NAME.match(str(band).strip())
        if match is None:
            return None
        return float(match.group(1)) * 10.0

    def dered(self, image_data, header, error_data, galaxy_name, observatory, band, image_set,
              metadata_resolver=None, filter_config=None):
        self.obj, self.obs, self.filt = galaxy_name, observatory, band
        self._target = f"{galaxy_name}/{observatory}/{band}"
        self.filter_config = filter_config or {}
        coords = useful_functions.get_sky_loc(
            self.obj,
            header=header,
            metadata_resolver=metadata_resolver,
            required=False,
        )
        if coords is None:
            self._skip(image_set, header, "no_coordinate", "none: no galaxy coordinate",
                       "galaxy coordinate unavailable.")
            return

        try:
            self.ebv, ebv_source = self.galactic_ebv(coords, galaxy_name, metadata_resolver)
        except Exception as exc:
            self._skip(image_set, header, "dust_map", "none: dust map unavailable",
                       f"dust map query failed ({exc}).")
            return

        status = "CCM89 RV=3.1"
        try:
            wave, resp = self.get_resp_curve()
        except Exception as exc:
            nominal = self.nominal_wavelength(observatory, band)
            if nominal is None:
                self._skip(image_set, header, "no_filter_curve", "none: no filter curve",
                           f"no filter curve ({exc}).")
                return
            emit_alert(
                f"No filter curve for {observatory}.{band}; Galactic extinction is approximated "
                f"by CCM89 at the nominal wavelength {nominal:.0f} A (EXTCORR='approx').",
                context=self._target,
                dedupe_key=f"reddening.approx.{self._target}",
            )
            wave, resp = np.array([nominal]), None
            status = f"approx: CCM89 RV=3.1 at {nominal:.0f} A"

        # Check if filter is valid for the CCM89 model
        inside, (low, high) = self._ccm89_samples(wave, resp)
        if inside is None:
            emit_alert(
                "Skipping dereddening because the filter response lies outside "
                f"the CCM89 range ({low:.1f}–{high:.1f} Angstrom).",
                context=self._target,
                dedupe_key="reddening.ccm89_range",
            )
            self._record(image_set, header, galaxy_name, observatory, band,
                         "none: outside CCM89 range")
            return 0
        if resp is not None and not inside.all():
            total = np.trapezoid(resp, x=wave)
            wave, resp = wave[inside], resp[inside]
            emit_detail(
                f"{self._target}: {100 * (1 - np.trapezoid(resp, x=wave) / total):.2g} % of the "
                "response lies outside the CCM89 range and is not used for the mean extinction"
            )

        if resp is None:
            red = self.reddening_ccm(wave, ebv=self.ebv, a_v=None, r_v=3.1, model='ccm89')
            A_mean = float(2.5 * np.log10(red[0]))
        else:
            A_mean = self._calculate_mean_extinction(wave, resp)
        deredden_img = image_data * 10 ** (0.4 * A_mean)
        deredden_err = error_data * 10 ** (0.4 * A_mean)

        image_set.update_data(deredden_img, galaxy_name, observatory, band)
        image_set.update_error(deredden_err, galaxy_name, observatory, band)
        self._record(
            image_set, header, galaxy_name, observatory, band,
            status,
            EXTEBV=(float(self.ebv), "Galactic E(B-V) used for the correction"),
            EXTMAP=(ebv_source, "Source of the Galactic E(B-V)"),
            EXTAMAG=(float(A_mean), "Band-mean Galactic extinction [mag]"),
        )

    @staticmethod
    def _ccm89_samples(wave, resp=None):
        """``(inside, (low, high))``: curve samples inside the CCM89 range, or ``None``.

        ``low``-``high`` is the wavelength span where the response is at least
        ``RESPONSE_EDGE_FRACTION`` of its peak. The band is usable when that span
        lies inside the range. Before 0.18.3 the whole curve had to, so out-of-band
        leakage (SPHEREx detector 4 is tabulated to 4.3 um) excluded bands well
        inside the range.
        """
        wave = np.asarray(wave, dtype=float)
        core = np.ones(wave.shape, dtype=bool)
        if resp is not None:
            resp = np.asarray(resp, dtype=float)
            peak = float(np.max(resp))
            if peak > 0:
                core = resp >= RESPONSE_EDGE_FRACTION * peak
        low, high = float(wave[core].min()), float(wave[core].max())
        if low < CCM89_RANGE[0] or high > CCM89_RANGE[1]:
            return None, (low, high)
        return (wave >= CCM89_RANGE[0]) & (wave <= CCM89_RANGE[1]), (low, high)

    def get_resp_curve(self, verbose=False):
        """Get response curve using the Filters class."""
        
        try:
            # Try to get filter curve using observatory and band
            curve = self.filter_inst.ensure_filter(
                name=self.filt,
                facility=self.obs,
                **getattr(self, "filter_config", {}),
            )
            
            # Filter out zero response values
            mask = (curve.response != 0)
            wave = curve.wavelength[mask]
            resp = curve.response[mask]
            
            if verbose:
                emit_detail(f"Loaded filter: {curve.name} ({curve.unit_type})")
                if curve.description:
                    emit_detail(f"Description: {curve.description}")
            
            return wave, resp
            
        except Exception:
            raise
    
    def reddening_ccm(self, wave, ebv=None, a_v=None, r_v=3.1, model='ccm89'):
        """
        Not used in FIREFLY
        Determines a CCM reddening curve.

        Parameters
        ----------
        wave: ~numpy.ndarray
            wavelength in Angstroms
        flux: ~numpy.ndarray
        ebv: float
            E(B-V) differential extinction; specify either this or a_v.
        a_v: float
            A(V) extinction; specify either this or ebv.
        r_v: float, optional
            defaults to standard Milky Way average of 3.1
        model: {'ccm89', 'gcc09'}, optional
            * 'ccm89' is the default Cardelli, Clayton, & Mathis (1989) [1]_, but
            does include the O'Donnell (1994) parameters to match IDL astrolib.
            * 'gcc09' is Gordon, Cartledge, & Clayton (2009) [2]_. This paper has
            incorrect parameters for the 2175A bump; not yet corrected here.

        Returns
        -------
        reddening_curve: ~numpy.ndarray
            Multiply to deredden flux, divide to redden.

        Notes
        -----
        Cardelli, Clayton, & Mathis (1989) [1]_ parameterization is used for all
        models. The default parameter values are from CCM except in the optical
        range, where the updated parameters of O'Donnell (1994) [3]_ are used
        (matching the Goddard IDL astrolib routine CCM_UNRED).

        The function is works between 910 A and 3.3 microns, although note the
        default ccm89 model is scientifically valid only at >1250 A.

        Model gcc09 uses the updated UV coefficients of Gordon, Cartledge, & Clayton
        (2009) [2]_, and is valid from 910 A to 3030 A. This function will use CCM89
        at longer wavelengths if GCC09 is selected, but note that the two do not
        connect perfectly smoothly. There is a small discontinuity at 3030 A. Note
        that GCC09 equations 14 and 15 apply to all x>5.9 (the GCC09 paper
        mistakenly states they do not apply at x>8; K. Gordon, priv. comm.).

        References
        ----------
        [1] Cardelli, J. A., Clayton, G. C., & Mathis, J. S. 1989, ApJ, 345, 245
        [2] Gordon, K. D., Cartledge, S., & Clayton, G. C. 2009, ApJ, 705, 1320
        [3] O'Donnell, J. E. 1994, ApJ, 422, 158O

        """

        import warnings

        model = model.lower()
        if model not in ['ccm89','gcc09']:
            raise ValueError('model must be ccm89 or gcc09')
        if (a_v is None) and (ebv is None):
            raise ValueError('Must specify either a_v or ebv')
        if (a_v is not None) and (ebv is not None):
            raise ValueError('Cannot specify both a_v and ebv')
        if a_v is not None:
            ebv = a_v / r_v

        if model == 'gcc09':
            raise ValueError('TEMPORARY: gcc09 currently does 2175A bump '+
                'incorrectly')

        x = 1e4 / wave      # inverse microns
        if any(x < 0.3) or any(x > 11):
            raise ValueError('ccm_dered valid only for wavelengths from 910 A to '+
                '3.3 microns')
        if any(x > 8) and (model == 'ccm89'):
            warnings.warn('CCM89 should not be used below 1250 A.')
        #    if any(x < 3.3) and any(x > 3.3) and (model == 'gcc09'):
        #        warnings.warn('GCC09 has a discontinuity at 3030 A.')

        a = np.zeros(x.size)
        b = np.zeros(x.size)

        # NIR
        valid = (0.3 <= x) & (x < 1.1)
        a[valid] = 0.574 * x[valid]**1.61
        b[valid] = -0.527 * x[valid]**1.61

        # optical, using O'Donnell (1994) values
        valid = (1.1 <= x) & (x < 3.3)
        y = x[valid] - 1.82
        coef_a = np.array([-0.505, 1.647, -0.827, -1.718, 1.137, 0.701, -0.609,
            0.104, 1.])
        coef_b = np.array([3.347, -10.805, 5.491, 11.102, -7.985, -3.989, 2.908,
            1.952, 0.])
        a[valid] = np.polyval(coef_a,y)
        b[valid] = np.polyval(coef_b,y)

        # UV
        valid = (3.3 <= x) & (x < 8)
        y = x[valid]
        f_a = np.zeros(y.size)
        f_b = np.zeros(y.size)
        select = (y >= 5.9)
        yselect = y[select] - 5.9

        f_a[select] = -0.04473 * yselect**2 - 0.009779 * yselect**3
        f_b[select] = 0.2130 * yselect**2 + 0.1207 * yselect**3
        a[valid] = 1.752 - 0.316*y - (0.104 / ((y-4.67)**2 + 0.341)) + f_a
        b[valid] = -3.090 + 1.825*y + (1.206 / ((y-4.62)**2 + 0.263)) + f_b

        # far-UV CCM89 extrapolation
        valid = (8 <= x) & (x < 11)
        y = x[valid] - 8.
        coef_a = np.array([-0.070, 0.137, -0.628, -1.073])
        coef_b = np.array([0.374, -0.420, 4.257, 13.670])
        a[valid] = np.polyval(coef_a,y)
        b[valid] = np.polyval(coef_b,y)

        # Overwrite UV with GCC09 model if applicable. Not an extrapolation.
        if model == 'gcc09':
            valid = (3.3 <= x) & (x < 11)
            y = x[valid]
            f_a = np.zeros(y.size)
            f_b = np.zeros(y.size)
            select = (5.9 <= y)
            yselect = y[select] - 5.9
            f_a[select] = -0.110 * yselect**2 - 0.0099 * yselect**3
            f_b[select] = 0.537 * yselect**2 + 0.0530 * yselect**3
            a[valid] = 1.896 - 0.372*y - (0.0108 / ((y-4.57)**2 + 0.0422)) + f_a
            b[valid] = -3.503 + 2.057*y + (0.718 / ((y-4.59)**2 + 0.0530*3.1)) + f_b

        if isinstance(ebv, np.ndarray):
            if (len(ebv.shape) > 1):
                a = a[np.newaxis, np.newaxis, :]; b = b[np.newaxis, np.newaxis, :]
                ebv = ebv[:, :, np.newaxis]
        
        a_v = ebv * r_v
        a_lambda = a_v * (a + b/r_v)
        reddening_curve = 10**(0.4 * a_lambda)

        return reddening_curve

    def _calculate_mean_extinction(self, wavelength, response):
        """
        Compute the mean extinction over a bandpass.

        This calculates the response-weighted mean of the extinction A(λ)
        over the given bandpass.

        Parameters
        ----------
        wavelength : array_like
            Wavelengths in Angstroms.
        response : array_like
            Filter transmission values corresponding to wavelength.

        Returns
        -------
        A_mean : float
            The mean extinction in magnitudes for the given bandpass.
        """
        # Ensure the inputs are numpy arrays
        wavelength = np.asarray(wavelength)
        response = np.asarray(response)
        
        # Get reddening curve (extinction in magnitudes for each wavelength)
        red_curve_multiplier = self.reddening_ccm(wavelength, ebv=self.ebv, a_v=None, r_v=3.1, model='ccm89')
        A_lambda = 2.5 * np.log10(red_curve_multiplier)

        # Calculate response-weighted mean extinction:
        # A_mean = integral(T(λ) * A(λ) dλ) / integral(T(λ) dλ)
        numerator = np.trapezoid(response * A_lambda, x=wavelength)
        denominator = np.trapezoid(response, x=wavelength)
        
        if denominator == 0:
            return 0.0

        A_mean = numerator / denominator
        return A_mean
