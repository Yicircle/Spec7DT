import re

import numpy as np
from astropy.wcs import WCS
from ..utils.utility import useful_functions
from ..utils.effective_wavelength import bin_wavelength_maps
from ..utils.reporting import emit_alert, emit_detail
from ..utils.unit import INVALID_ERROR_FILL

_NCORR_KEY = re.compile(r"^NCORR(?:F\d+|SC|TOT)$")


def noise_correlation_keys(header):
    """Return the NCORRF<n>/NCORRSC/NCORRTOT cards describing pixel noise correlation."""
    return [key for key in header.keys() if _NCORR_KEY.match(str(key).upper())]


def stored_noise_correlation(image_set, galaxy_name, observatory, band):
    """The band's stored NoiseCorrelation, or ``None`` (also for image sets without the tree)."""
    has_stored = getattr(image_set, "has_noise_correlation", None)
    if callable(has_stored) and has_stored(galaxy_name, observatory, band):
        return image_set.get_noise_correlation(galaxy_name, observatory, band)
    return None


def current_noise_correlation(image_set, galaxy_name, observatory, band, header):
    """Noise correlation of a band before an operation changes its noise.

    Returns the stored :class:`~Spec7DT.noise.NoiseCorrelation`; white noise when
    nothing is stored and ``header`` has no NCORR cards; ``None`` when only header
    cards describe the correlation (its rho is unknown, so it cannot be propagated).
    """
    stored = stored_noise_correlation(image_set, galaxy_name, observatory, band)
    if stored is not None:
        return stored
    if noise_correlation_keys(header):
        return None
    from ..noise.correlation import NoiseCorrelation

    return NoiseCorrelation.white()


def store_noise_correlation(image_set, header, galaxy_name, observatory, band, correlation):
    """Store ``correlation`` for the band and rewrite the NCORR cards of ``header`` in place.

    Cards are written when the noise is correlated or the header already had
    cards; a white band without cards keeps its header unchanged.
    """
    from ..noise.provenance import update_rho_processing

    setter = getattr(image_set, "set_noise_correlation", None)
    if callable(setter):
        setter(galaxy_name, observatory, band, correlation)
    update_rho_processing(header, correlation)
    if correlation.is_white and not noise_correlation_keys(header):
        return header
    from ..psf.products import sampling_from_header

    sampling = sampling_from_header(header)
    correlation.write_header(
        header,
        None if sampling is None else sampling.equivalent_scale_arcsec,
    )
    return header


def convolve_noise_correlation(image_set, header, kernel, galaxy_name, observatory, band, reason):
    """Propagate a convolution with ``kernel`` into the band's noise correlation.

    Updates the stored rho and the NCORR cards of ``header`` (in place) and returns
    the factor that the error map propagated as ``sqrt(conv(sigma^2, kernel^2))``
    must be multiplied by (1 for white input noise). A band whose correlation is
    known only from header cards keeps the 0.16 behaviour: the cards are removed.
    """
    target = f"{galaxy_name}/{observatory}/{band}"
    correlation = current_noise_correlation(image_set, galaxy_name, observatory, band, header)
    if correlation is None:
        strip_noise_correlation(header, target, reason)
        return 1.0
    convolved, variance_factor = correlation.convolve(kernel)
    store_noise_correlation(image_set, header, galaxy_name, observatory, band, convolved)
    if correlation.is_white:
        return 1.0
    return float(np.sqrt(variance_factor))


def strip_noise_correlation(header, target, reason):
    """Remove stale noise-correlation cards after an operation changed the noise."""
    keys = noise_correlation_keys(header)
    for key in keys:
        while key in header:
            del header[key]
    if keys:
        emit_alert(
            f"noise-correlation factors removed because {reason}; binned errors "
            "of this band will not be corrected for correlated noise",
            context=target,
            dedupe_key=("ncorr-stripped", target, reason),
        )
    return header


def correlated_noise_factor(header, bin_size, target):
    """Variance factor NCORRF<bin_size> when it is valid for this header, else None."""
    if bin_size <= 1 or not noise_correlation_keys(header):
        return None
    key = f"NCORRF{int(bin_size)}"
    reason = None
    factor = None
    if key not in header:
        reason = f"{key} is not available"
    else:
        try:
            factor = float(header[key])
            valid_scale = float(header["NCORRSC"])
        except (KeyError, TypeError, ValueError):
            reason = "NCORRSC is missing or invalid"
        else:
            from ..psf.products import sampling_from_header

            sampling = sampling_from_header(header)
            scale = None if sampling is None else sampling.equivalent_scale_arcsec
            if not np.isfinite(factor) or factor < 1.0:
                reason = f"{key}={factor!r} is invalid"
            elif scale is None or not np.isclose(scale, valid_scale, rtol=1e-3, atol=0.0):
                reason = (
                    f"pixel scale {scale!r} arcsec differs from NCORRSC={valid_scale:.6g}"
                )
    if reason is not None:
        emit_alert(
            f"correlated-noise correction skipped for {bin_size}x{bin_size} bins: {reason}",
            context=target,
            dedupe_key=("ncorr-skip", target, int(bin_size), reason),
        )
        return None
    return factor

class Bin:
    def __init__(self):
        pass
    
    @classmethod
    def do_binning(cls, bin_size, image_data, error_data, galaxy_name, observatory, band, image_set):
        im_header = image_set.header[galaxy_name][observatory][band]
        if bin_size < 1:
            raise ValueError("bin_size must be >= 1")

        binned_y = int(image_data.shape[0] // bin_size)
        binned_x = int(image_data.shape[1] // bin_size)
        if binned_y < 1 or binned_x < 1:
            raise ValueError("bin_size is larger than the image dimensions")

        crop_y = binned_y * bin_size
        crop_x = binned_x * bin_size
        image_data = image_data[:crop_y, :crop_x]
        error_data = error_data[:crop_y, :crop_x]

        binned_img = cls.binning(image_data, binned_y, binned_x)
        binned_err = cls.binning_err(error_data, binned_y, binned_x)
        target = f"{galaxy_name}/{observatory}/{band}"
        # Flux-weighted effective wavelength of each bin for SPHEREx cube planes (0.18, 14a).
        bin_wavelength_maps(
            image_set, galaxy_name, observatory, band, image_data, im_header, bin_size
        )
        correlation = stored_noise_correlation(image_set, galaxy_name, observatory, band)
        invalid_factor = None
        if correlation is not None:
            # Exact factor from the propagated rho (no clipping, no scale check).
            noise_factor = None
            if bin_size > 1 and not correlation.is_white:
                noise_factor = correlation.block_factor(bin_size)
                if not (np.isfinite(noise_factor) and noise_factor > 0):
                    # rho need not be positive definite; only a factor that would
                    # give a zero or NaN error is replaced (by the white value).
                    emit_alert(
                        f"noise correlation gives an invalid {bin_size}x{bin_size} block "
                        f"factor {noise_factor!r}; white noise (factor 1) is used, so the "
                        "binned errors may be too small",
                        context=target,
                        dedupe_key=("ncorr-invalid-block", target, int(bin_size)),
                    )
                    invalid_factor = noise_factor
                    noise_factor = 1.0
        else:
            noise_factor = correlated_noise_factor(im_header, bin_size, target)
        if noise_factor is not None:
            binned_err = binned_err * np.float32(np.sqrt(noise_factor))
        # Strict validity (0.18, P3): a bin with any invalid native pixel is invalid.
        # Its flux stays the sum of the valid pixels (invalid ones carry 0), and a
        # finite error is raised to the fill value; a NaN error stays NaN.
        invalid_bins = cls.invalid_bins(image_data, error_data, binned_y, binned_x)
        n_invalid_bins = int(np.count_nonzero(invalid_bins))
        if n_invalid_bins:
            binned_err = np.array(binned_err, dtype=np.float32, copy=True)
            raise_error = invalid_bins & np.isfinite(binned_err)
            binned_err[raise_error] = np.maximum(
                binned_err[raise_error], np.float32(INVALID_ERROR_FILL)
            )
            emit_detail(
                f"Binning {target} ({bin_size}x{bin_size}): {n_invalid_bins} bins contain "
                "invalid pixels and are marked invalid"
            )
        wcs_out = cls.binned_wcs(WCS(im_header), bin_size)
        
        header_clean = im_header.copy()
        # Factors describe native-pixel blocks; they are invalid after binning.
        if bin_size > 1:
            for key in noise_correlation_keys(header_clean):
                while key in header_clean:
                    del header_clean[key]
        if noise_factor is not None:
            header_clean["NCORRAP"] = (
                float(noise_factor),
                "Applied correlated-noise variance factor",
            )
            if invalid_factor is not None:
                header_clean["NCORRBAD"] = (
                    float(invalid_factor) if np.isfinite(invalid_factor) else str(invalid_factor),
                    "Invalid rho block factor; white used",
                )
        wcs_keys = ['CD1_1', 'CD1_2', 'CD2_1', 'CD2_2', 'PC1_1', 'PC1_2', 'PC2_1', 'PC2_2',
                    'CDELT1', 'CDELT2', 'CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2', 'CTYPE1', 'CTYPE2',
                    'CUNIT1', 'CUNIT2', 'RADESYS', 'LONPOLE', 'LATPOLE']
        
        for key in wcs_keys:
            if key in header_clean:
                del header_clean[key]
        
        for key in list(header_clean.keys()):
            if key.startswith('PV'):
                del header_clean[key]
        
        updated_header = useful_functions.update_header(header_clean, wcs_out.to_header())
        updated_header["NAXIS1"] = binned_x
        updated_header["NAXIS2"] = binned_y
        updated_header["NBININV"] = (n_invalid_bins, "Bins with an invalid native pixel")
        updated_header["BINSIZE"] = (int(bin_size), "Spec7DT bin size (pixels per side)")
        if correlation is not None and bin_size > 1:
            # Cards for the binned grid (the native-pixel cards were removed above).
            store_noise_correlation(
                image_set, updated_header, galaxy_name, observatory, band, correlation.bin(bin_size)
            )

        image_set.update_data(binned_img, galaxy_name, observatory, band)
        image_set.update_error(binned_err, galaxy_name, observatory, band)
        image_set.update_header(updated_header, galaxy_name, observatory, band)

    @staticmethod
    def binned_wcs(wcs, bin_size):
        wcs_out = wcs.deepcopy()
        wcs_out.wcs.crpix = (wcs_out.wcs.crpix - 0.5) / bin_size + 0.5

        try:
            if wcs_out.wcs.has_cd():
                wcs_out.wcs.cd = wcs_out.wcs.cd * bin_size
            else:
                wcs_out.wcs.cdelt = wcs_out.wcs.cdelt * bin_size
        except AttributeError:
            wcs_out.wcs.cdelt = wcs_out.wcs.cdelt * bin_size

        return wcs_out
        
    @staticmethod
    def invalid_bins(image, error, bin_y, bin_x):
        """Bins holding a native pixel with non-finite flux or error, error <= 0 or the fill."""
        image = np.asarray(image)
        error = np.asarray(error)
        with np.errstate(invalid="ignore"):
            invalid = (
                ~np.isfinite(image)
                | ~np.isfinite(error)
                | ~(error > 0)
                | (error >= INVALID_ERROR_FILL)
            )
        return invalid.reshape(
            bin_y, image.shape[0] // bin_y, bin_x, image.shape[1] // bin_x
        ).any(axis=(1, 3))

    def binning(image, bin_x, bin_y):
        return image.reshape(bin_x, image.shape[0] // bin_x, bin_y, image.shape[1] // bin_y).sum(3).sum(1)

    def binning_err(image, bin_x, bin_y):
        image = image ** 2
        image = image.reshape(bin_x, image.shape[0] // bin_x, bin_y, image.shape[1] // bin_y).sum(3).sum(1)
        return image ** (0.5)
