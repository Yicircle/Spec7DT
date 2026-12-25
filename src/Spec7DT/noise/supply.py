"""Where a loaded image gets its pixel noise correlation (rho) from (Spec7DT 0.18, P1).

When an image is loaded, the first available source wins:

1. ``NOISECOR`` HDU of the flux file (``RHOSRC = 'NOISECOR'``).
2. ``NOISECOR`` HDU of the ``_err`` file (``'NOISECOR-ERR'``). If both files have
   one and they differ, the flux file's is used and an alert is raised.
3. ACF file given to the loader with ``noise_correlation_files`` (``'ACF-FILE'``).
4. Fit to the ``NCORRn`` cards of the ``_err`` header (``'NCORR-FIT'``,
   :func:`Spec7DT.noise.correlation.fit_block_factors`).
5. Measurement on sky in the background step (``'SKY-L<n>'``).
6. White noise, with an alert (``'WHITE'``).

Steps 1-4 run in :meth:`GalaxyImageSet.add_image`; 5-6 in the pipeline.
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


def read_correlation_file(path):
    """rho from an ACF or rho FITS file (any normalisation; centre = zero lag).

    Uses a ``NOISECOR`` or ``ACF`` HDU when there is one, else the first 2-D
    odd square image HDU. Returns ``(NoiseCorrelation, header)``.
    """
    from astropy.io import fits

    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        chosen = None
        for hdu in hdul:
            if str(hdu.header.get("EXTNAME", "")).strip().upper() in ("NOISECOR", "ACF"):
                chosen = hdu
                break
        if chosen is None:
            for hdu in hdul:
                shape = getattr(getattr(hdu, "data", None), "shape", None)
                if shape is not None and len(shape) == 2 and shape[0] == shape[1] and shape[0] % 2:
                    chosen = hdu
                    break
        if chosen is None:
            raise ValueError(f"{path.name} has no 2-D odd square image HDU")
        correlation = NoiseCorrelation.from_map(np.asarray(chosen.data, dtype=np.float64), path.name)
        return correlation, chosen.header.copy()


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
    "NCORR_FIT_MAX_RESIDUAL",
    "NOISECOR_MATCH_TOLERANCE",
    "NoiseCorrelationFiles",
    "correlation_difference",
    "error_card_block_factors",
    "fit_error_cards",
    "read_correlation_file",
]
