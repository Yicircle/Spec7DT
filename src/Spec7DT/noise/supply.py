"""Where a loaded image gets its pixel noise correlation (rho) from (Spec7DT 0.18, P1).

When an image is loaded, the first available source wins:

1. ``NOISECOR`` HDU of the flux file (``RHOSRC = 'NOISECOR'``).
2. ``NOISECOR`` HDU of the ``_err`` file (``'NOISECOR-ERR'``). If both files have
   one and they differ, the flux file's is used and an alert is raised.
3. Sidecar file ``<flux stem>_noisecor.fits`` next to the flux file
   (``'NOISECOR-SIDECAR'``; its ``NOISECOR`` HDU, else its first odd square
   image). An earlier source wins, with an alert if they differ.
4. ACF file given to the loader with ``noise_correlation_files`` (``'ACF-FILE'``).
   When the flux header has ``BACKSIG``, an unnormalised ACF is used only if its
   zero lag C(0,0) is ``BACKSIG**2`` within 1 %; otherwise an alert is raised
   and the next source is tried (PHANGS-7DT pipeline ``_acf.fits`` files of
   NGC0253 fail this).
5. Fit to the ``NCORRn`` cards of the ``_err`` header (``'NCORR-FIT'``,
   :func:`Spec7DT.noise.correlation.fit_block_factors`).
6. Measurement on sky in the background step (``'SKY-L<n>'``).
7. White noise, with an alert (``'WHITE'``).

Steps 1-5 run in :meth:`GalaxyImageSet.add_image`; 6-7 in the pipeline.

A rho from a NOISECOR (steps 1-3) is checked against the ``_err`` header
(:func:`check_error_pair`, card ``RHOPAIR``): its block factors must match the
``NCORRn`` cards within 1e-3, and ``NCSRC``/``NCCODE`` must agree when the
``_err`` header has them. An ``_err`` ``FLUXMAP`` that names another flux file
raises an alert, and the rho is still used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils.reporting import emit_alert, emit_detail
from .correlation import NoiseCorrelation, fit_block_factors

# Relative block-factor difference above which two NOISECOR maps differ.
NOISECOR_MATCH_TOLERANCE = 1e-4
# NCORRn fits with a larger block-factor residual are not used.
NCORR_FIT_MAX_RESIDUAL = 0.10
NCORR_FIT_SIZES = (2, 4, 8, 16)
_COMPARE_SIZES = (2, 4, 8, 16, 32)
# Sidecar NOISECOR file: <flux stem>_noisecor<flux suffix> (0.18).
NOISECOR_SIDECAR_SUFFIX = "_noisecor"
# rho block factors vs the _err NCORRn cards (relative).
PAIR_TOLERANCE = 1e-3
# C(0,0) of an ACF file vs BACKSIG**2 of the flux header (relative).
ACF_ZERO_LAG_TOLERANCE = 0.01
RHOPAIR_KEY = "RHOPAIR"
_NOISECOR_SOURCES = ("NOISECOR", "NOISECOR-ERR", "NOISECOR-SIDECAR")


class NoiseCorrelationFiles:
    """``noise_correlation_files`` of the loaders: ACF/rho FITS files for given images.

    ``value`` maps an image to a file. The key may be the image path, its file
    name or stem (``'NGC3627-7DT-m500'``), a ``(galaxy, observatory, band)``
    tuple, or ``'galaxy/observatory/band'`` (case-insensitive). Keys that match
    no loaded image are reported by :meth:`report_unused`.
    """

    def __init__(self, value=None):
        self._entries = []
        self._used = set()
        if value is None:
            return
        if isinstance(value, NoiseCorrelationFiles):
            self._entries = list(value._entries)
            return
        if not hasattr(value, "items"):
            raise TypeError(
                "noise_correlation_files must be a mapping {image: file}; keys are image paths, "
                "file names or stems, (galaxy, observatory, band) tuples or 'galaxy/observatory/band'"
            )
        for key, path in value.items():
            self._entries.append((key, self._normalise_key(key), Path(path).expanduser()))

    @staticmethod
    def _normalise_key(key):
        if isinstance(key, (tuple, list)):
            if len(key) != 3:
                raise ValueError(
                    f"noise_correlation_files key {key!r} must be (galaxy, observatory, band)"
                )
            return ("gob", tuple(str(part).strip().casefold() for part in key))
        text = str(key).strip()
        if text.count("/") == 2 and not Path(text).suffix:
            return ("gob", tuple(part.strip().casefold() for part in text.split("/")))
        return ("path", text)

    def __bool__(self):
        return bool(self._entries)

    def lookup(self, filepath, galaxy, observatory, band):
        """File given for this image, or ``None``."""
        if not self._entries:
            return None
        filepath = Path(filepath)
        names = {str(filepath), filepath.name, filepath.stem}
        try:
            names.add(str(filepath.resolve()))
        except OSError:
            pass
        triple = tuple(str(part).strip().casefold() for part in (galaxy, observatory, band))
        for index, (_, (kind, value), path) in enumerate(self._entries):
            if kind == "gob" and value == triple:
                self._used.add(index)
                return path
            if kind == "path":
                candidates = {value}
                try:
                    candidates.add(str(Path(value).expanduser().resolve()))
                except OSError:
                    pass
                if candidates & names:
                    self._used.add(index)
                    return path
        return None

    def report_unused(self):
        """Alert for keys that matched no image; returns them."""
        unused = [key for index, (key, _, _) in enumerate(self._entries) if index not in self._used]
        if unused:
            emit_alert(
                f"noise_correlation_files: {len(unused)} entr{'y' if len(unused) == 1 else 'ies'} "
                f"matched no loaded image and {'was' if len(unused) == 1 else 'were'} not used: "
                f"{', '.join(repr(key) for key in unused[:10])}",
                context="noise correlation",
                dedupe_key=("noise-correlation-files-unused", tuple(map(str, unused))),
            )
        return unused


def _correlation_hdu(hdul, path):
    for hdu in hdul:
        if str(hdu.header.get("EXTNAME", "")).strip().upper() in ("NOISECOR", "ACF"):
            return hdu
    for hdu in hdul:
        shape = getattr(getattr(hdu, "data", None), "shape", None)
        if shape is not None and len(shape) == 2 and shape[0] == shape[1] and shape[0] % 2:
            return hdu
    raise ValueError(f"{Path(path).name} has no 2-D odd square image HDU")


def read_correlation_file(path, *, return_zero_lag=False):
    """rho from an ACF or rho FITS file (any normalisation; centre = zero lag).

    Uses a ``NOISECOR`` or ``ACF`` HDU when there is one, else the first 2-D
    odd square image HDU. Returns ``(NoiseCorrelation, header)``, and with
    ``return_zero_lag`` also the stored centre value C(0,0) before normalisation.
    """
    from astropy.io import fits

    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        chosen = _correlation_hdu(hdul, path)
        data = np.asarray(chosen.data, dtype=np.float64)
        label = str(chosen.header.get("NCSRC", "") or "").strip() or path.name
        correlation = NoiseCorrelation.from_map(data, label)
        if return_zero_lag:
            centre = data.shape[0] // 2
            return correlation, chosen.header.copy(), float(data[centre, centre])
        return correlation, chosen.header.copy()


def sidecar_path(filepath):
    """``<flux stem>_noisecor<suffix>`` next to ``filepath``."""
    filepath = Path(filepath)
    return filepath.with_name(filepath.stem + NOISECOR_SIDECAR_SUFFIX + filepath.suffix)


def _positive_card(header, key):
    if header is None or key not in header:
        return None
    try:
        value = float(header[key])
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def check_acf_zero_lag(zero_lag, flux_header, file_name, target):
    """Whether an ACF file may be used: C(0,0) = BACKSIG**2 within 1 % (0.18).

    Not checked (usable) when the flux header has no positive ``BACKSIG`` or the
    file is normalised (centre 1, a rho file). A failed check raises an alert.
    """
    backsig = _positive_card(flux_header, "BACKSIG")
    if backsig is None:
        emit_detail(f"{target}: {file_name} used without the C(0,0) check (no BACKSIG card)")
        return True
    if np.isfinite(zero_lag) and abs(zero_lag - 1.0) < 1e-6:
        emit_detail(f"{target}: {file_name} is normalised (centre 1); C(0,0) is not checked")
        return True
    expected = backsig**2
    if np.isfinite(zero_lag) and abs(zero_lag / expected - 1.0) <= ACF_ZERO_LAG_TOLERANCE:
        return True
    emit_alert(
        f"noise_correlation_files: C(0,0) of {file_name} is {zero_lag:.6g}, but BACKSIG**2 of "
        f"the flux header is {expected:.6g} (more than {100 * ACF_ZERO_LAG_TOLERANCE:g} % apart), "
        "so the ACF does not describe this flux map; it is not used and the next rho source "
        "is tried",
        context=target,
        dedupe_key=("acf-file-zero-lag", target),
    )
    return False


def _same_file_name(first, second):
    def stem(name):
        name = Path(str(name).strip()).name
        for suffix in (".gz", ".fz", ".bz2"):
            name = name.removesuffix(suffix)
        return name

    return stem(first) == stem(second)


def check_error_pair(header, correlation, error_header, flux_name, error_name, target):
    """Check that the band's rho and ``_err`` file belong to the flux map (0.18, P1).

    Writes ``RHOPAIR`` (``'OK'``, ``'NCORR-OFF'``, ``'CODE-OFF'`` or ``'UNCHECKED'``)
    when the rho comes from a NOISECOR. Raises an alert when the ``_err``
    ``FLUXMAP`` names another file or the check fails; the rho is used anyway.
    Returns the ``RHOPAIR`` value, or ``None`` when nothing was checked.
    """
    if header is None or error_header is None:
        return None
    from .provenance import RHOPROV_KEY, RHOSRC_KEY

    status = None
    detail = ""
    if correlation is not None and str(header.get(RHOSRC_KEY, "")) in _NOISECOR_SOURCES:
        cards = error_card_block_factors(error_header)
        offsets = {
            n: correlation.block_factor(n) / value - 1.0 for n, value in sorted(cards.items())
        }
        worst = max(offsets.items(), key=lambda item: abs(item[1]), default=None)
        codes = []
        for key, own in (("NCCODE", header.get("NCCODE")), ("NCSRC", header.get(RHOPROV_KEY))):
            if key in error_header and own not in (None, ""):
                if str(error_header[key]).strip() != str(own).strip():
                    codes.append(f"{key} {error_header[key]!r} vs {own!r}")
        if codes:
            status = "CODE-OFF"
            detail = "; ".join(codes)
        elif worst is not None and abs(worst[1]) > PAIR_TOLERANCE:
            status = "NCORR-OFF"
            detail = f"NCORR{worst[0]} off by {100 * worst[1]:+.2g} %"
        elif worst is not None:
            status = "OK"
        else:
            status = "UNCHECKED"
            detail = f"{error_name} has no NCORRn cards"
        header[RHOPAIR_KEY] = (status, "rho vs _err NCORRn/NCCODE (rel 1e-3)")
        if status in ("NCORR-OFF", "CODE-OFF"):
            emit_alert(
                f"the rho (RHOSRC={header[RHOSRC_KEY]}) does not match {error_name} ({detail}), "
                "so the rho and the error map may not come from the same product; the rho is "
                "still used",
                context=target,
                dedupe_key=("rho-error-pair", target),
            )
    fluxmap = error_header.get("FLUXMAP")
    if fluxmap not in (None, "") and not _same_file_name(fluxmap, flux_name):
        pair = {
            None: "the rho does not come from a NOISECOR, so there is nothing to compare",
            "OK": "the rho matches its NCORRn cards",
            "UNCHECKED": "it has no NCORRn cards to compare with the rho",
        }.get(status, f"the rho does not match it ({detail})")
        emit_alert(
            f"{error_name} says FLUXMAP={fluxmap!r}, not {Path(flux_name).name!r}; it is used "
            f"as the error map of this band anyway ({pair})",
            context=target,
            dedupe_key=("error-fluxmap", target),
        )
    return status


def correlation_difference(first, second):
    """Largest relative block-factor difference of two rho maps (n = 2 ... 32)."""
    return max(
        abs(first.block_factor(n) / second.block_factor(n) - 1.0) for n in _COMPARE_SIZES
    )


def error_card_block_factors(error_header):
    """``{n: NCORRn}`` of an ``_err`` header (positive finite values only)."""
    if error_header is None:
        return {}
    values = {}
    for size in NCORR_FIT_SIZES:
        if f"NCORR{size}" not in error_header:
            continue
        try:
            value = float(error_header[f"NCORR{size}"])
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            values[size] = value
    return values


def fit_error_cards(error_header, target, error_name):
    """rho fitted to the NCORRn cards of an ``_err`` header, or ``None`` (with an alert)."""
    cards = error_card_block_factors(error_header)
    if len(cards) < 2:
        return None, None
    sizes = "/".join(str(n) for n in sorted(cards))
    try:
        fitted, info = fit_block_factors(cards, source=f"NCORR{sizes} fit")
    except ValueError as exc:
        emit_alert(
            f"rho could not be fitted to the NCORR{sizes} cards of {error_name} ({exc})",
            context=target,
            dedupe_key=("ncorr-fit-failed", target),
        )
        return None, None
    if info["max_residual"] > NCORR_FIT_MAX_RESIDUAL:
        emit_alert(
            f"rho fitted to the NCORR{sizes} cards of {error_name} misses them by up to "
            f"{100 * info['max_residual']:.0f} % (> {100 * NCORR_FIT_MAX_RESIDUAL:.0f} %); "
            "it is not used",
            context=target,
            dedupe_key=("ncorr-fit-poor", target),
        )
        return None, None
    emit_detail(
        f"Noise correlation {target}: fitted to NCORR{sizes} of {error_name} "
        f"(max residual {100 * info['max_residual']:.1f} %, sum(rho)={fitted.total():.3f})"
    )
    return fitted, f"NCORR{sizes} of {error_name}"


__all__ = [
    "ACF_ZERO_LAG_TOLERANCE",
    "NCORR_FIT_MAX_RESIDUAL",
    "NOISECOR_MATCH_TOLERANCE",
    "NOISECOR_SIDECAR_SUFFIX",
    "NoiseCorrelationFiles",
    "PAIR_TOLERANCE",
    "RHOPAIR_KEY",
    "check_acf_zero_lag",
    "check_error_pair",
    "correlation_difference",
    "error_card_block_factors",
    "fit_error_cards",
    "read_correlation_file",
    "sidecar_path",
]
