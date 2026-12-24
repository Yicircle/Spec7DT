"""Source Poisson term for *estimated* error maps (Spec7DT 0.17, design section 5).

An error map estimated from the sky RMS describes only background noise. For a
co-added image with a known detector gain the source shot noise is added as

    var += max(I, 0) / g_eff

with ``I`` the background-subtracted data in native units (ADU) and

    g_eff = c * N * EGAIN,

where ``N`` is the number of combined frames, taken in this order from
``error_model_config.frame_exptime`` (``N = EXPTIME / t_frame``), the header
(``NCOMBINE``, else the number of SWarp ``FILEnnnn`` cards), and finally the
100 s / 60 s EXPTIME rule,

where ``c = 2/pi`` for a median combine, ``1`` for a mean/average/weighted
combine, and ``g_eff = EGAIN`` for a summed combine.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np

from .config import ErrorModelConfig


DEFAULT_FRAME_EXPTIME = 100.0
ALTERNATE_FRAME_EXPTIME = 60.0
MEDIAN_EFFICIENCY = 2.0 / math.pi
_MEAN_COMBINES = {"MEAN", "AVERAGE", "WEIGHTED"}
_FILE_CARD = re.compile(r"^FILE\d{4}$")


def _lookup(mapping, observatory, band=None):
    """Value for ``'<observatory>/<band>'`` (or ``'<observatory>.<band>'``), else ``'<observatory>'``."""
    if band is not None:
        for separator in ("/", "."):
            value = _lookup(mapping, f"{observatory}{separator}{band}")
            if value is not None:
                return value
    key = str(observatory).strip().casefold()
    for name, value in dict(mapping or {}).items():
        if str(name).strip().casefold() == key:
            return float(value)
    return None


def _positive(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def _is_multiple(value, step):
    ratio = value / step
    return abs(ratio - round(ratio)) < 1e-6


def frame_exposure(exptime, override=None):
    """Return ``(t_frame, warning)`` for a total exposure ``exptime`` in seconds.

    ``override`` wins; otherwise 100 s when ``exptime`` is a multiple of 100,
    60 s when it is a multiple of 60, and 100 s with a warning text otherwise
    (``warning`` is ``None`` when the rule is unambiguous).
    """
    if override is not None:
        return float(override), None
    exptime = float(exptime)
    if _is_multiple(exptime, DEFAULT_FRAME_EXPTIME):
        return DEFAULT_FRAME_EXPTIME, None
    if _is_multiple(exptime, ALTERNATE_FRAME_EXPTIME):
        return ALTERNATE_FRAME_EXPTIME, None
    return DEFAULT_FRAME_EXPTIME, (
        f"EXPTIME={exptime:g} s is not a multiple of 100 s or 60 s; "
        f"assuming {DEFAULT_FRAME_EXPTIME:g} s frames"
    )


def header_frame_count(header):
    """Return ``(n_frames, source)`` recorded in a coadd header, or ``(None, None)``.

    ``NCOMBINE`` wins; otherwise the SWarp ``FILEnnnn`` cards (WRITE_FILEINFO)
    are counted.
    """
    if header is None:
        return None, None
    ncombine = _positive(header.get("NCOMBINE"))
    if ncombine is not None and _is_multiple(ncombine, 1.0):
        return float(round(ncombine)), "NCOMBINE"
    try:
        keys = list(header.keys())
    except AttributeError:
        return None, None
    count = sum(1 for key in keys if _FILE_CARD.match(str(key).upper()))
    return (float(count), "FILE cards") if count else (None, None)


def frame_count(header, exptime, override=None):
    """Return ``(n_frames, t_frame, source, warning)`` for a coadd.

    ``source`` is ``'config'``, ``'NCOMBINE'``, ``'FILE cards'`` or ``'rule'``.
    """
    if override is not None:
        t_frame = float(override)
        return exptime / t_frame, t_frame, "config", None
    n_frames, source = header_frame_count(header)
    if n_frames is not None:
        return n_frames, exptime / n_frames, source, None
    t_frame, warning = frame_exposure(exptime)
    return exptime / t_frame, t_frame, "rule", warning


def effective_gain(header, observatory, config=None, band=None):
    """Return ``(g_eff, n_frames, t_frame, notes)`` for one co-added image.

    ``g_eff`` is in e-/ADU of the co-added image, or ``None`` when it cannot be
    derived. ``notes`` is a tuple of human-readable remarks; the ambiguous frame
    rule and an unknown combine type also raise a ``RuntimeWarning``.
    """
    config = ErrorModelConfig.from_value(config)
    header = header if header is not None else {}
    notes = []

    n_frames = t_frame = None
    exptime = _positive(header.get("EXPTIME"))
    if exptime is not None:
        frame_override = _lookup(config.frame_exptime, observatory, band)
        n_frames, t_frame, source, warning = frame_count(header, exptime, frame_override)
        if source == "config":
            notes.append("frame exposure from error_model_config.frame_exptime")
        elif source == "rule":
            notes.append("frame exposure from the 100 s / 60 s EXPTIME rule")
        else:
            notes.append(f"frame count from header {source}")
        if warning is not None:
            notes.append(warning)
            warnings.warn(f"{observatory}: {warning}.", RuntimeWarning, stacklevel=2)

    override = _lookup(config.effective_gain, observatory, band)
    if override is not None:
        notes.append("effective gain from error_model_config.effective_gain")
        return override, n_frames, t_frame, tuple(notes)

    egain = _positive(header.get("EGAIN"))
    if egain is None:
        notes.append("no positive EGAIN in header")
        return None, n_frames, t_frame, tuple(notes)

    combine = str(header.get("COMBINET", "") or "").strip().upper()
    if combine == "SUM":
        return egain, n_frames, t_frame, tuple(notes)
    if n_frames is None:
        notes.append("no positive EXPTIME in header")
        return None, None, None, tuple(notes)
    if combine == "MEDIAN":
        efficiency = MEDIAN_EFFICIENCY
    elif combine in _MEAN_COMBINES:
        efficiency = 1.0
    else:
        efficiency = MEDIAN_EFFICIENCY
        note = (
            f"unknown COMBINET {combine or '<missing>'!r}; "
            "assuming a median combine (2/pi efficiency)"
        )
        notes.append(note)
        target = observatory if band is None else f"{observatory}/{band}"
        warnings.warn(
            f"{target}: {note}, g_eff = (2/pi) x N x EGAIN. If EGAIN is already the "
            "effective gain of the coadd (e.g. PHANGS-7DT products), set "
            f"error_model_config={{'effective_gain': {{'{target}': EGAIN}}}} "
            f"(or {{'{observatory}': EGAIN}} for every band).",
            RuntimeWarning,
            stacklevel=2,
        )
    return efficiency * n_frames * egain, n_frames, t_frame, tuple(notes)


def poisson_variance(signal, g_eff, invalid=None):
    """Return ``max(signal, 0) / g_eff`` as float32, zero where ``invalid``."""
    variance = np.maximum(np.asarray(signal, dtype=np.float32), np.float32(0.0))
    variance = np.nan_to_num(variance, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    variance /= np.float32(g_eff)
    if invalid is not None:
        variance[np.asarray(invalid, dtype=bool)] = 0.0
    return variance


def add_poisson_term(error, signal, header, observatory, config=None, invalid=None, band=None):
    """Add the source Poisson term to an estimated 1-sigma ``error`` map.

    Returns ``(error, cards)``. ``cards`` maps header keys (ERRPOIS, GAINEFF,
    NFRAMES) to ``(value, comment)`` and is empty when the term was not applied
    (observatory not enabled, or no usable gain; the latter warns).
    """
    config = ErrorModelConfig.from_value(config)
    if not config.poisson_enabled(observatory):
        return error, {}
    g_eff, n_frames, _, notes = effective_gain(header, observatory, config, band=band)
    if g_eff is None:
        warnings.warn(
            f"{observatory}: source Poisson term skipped ({'; '.join(notes)}); "
            "set error_model_config.effective_gain to enable it.",
            RuntimeWarning,
            stacklevel=2,
        )
        return error, {}

    variance = poisson_variance(signal, g_eff, invalid)
    error = np.asarray(error, dtype=np.float32)
    combined = np.square(error)
    combined += variance
    np.sqrt(combined, out=combined)
    cards = {
        "ERRPOIS": (True, "Source Poisson term in error map"),
        "GAINEFF": (float(g_eff), "[e-/ADU] Effective gain of the coadd"),
    }
    if n_frames is not None:
        value = int(round(n_frames)) if _is_multiple(n_frames, 1.0) else round(float(n_frames), 4)
        exptime = _positive(header.get("EXPTIME"))
        source = frame_count(header, exptime, _lookup(config.frame_exptime, observatory, band))[2]
        label = {"config": "config", "rule": "EXPTIME rule"}.get(source, source)
        cards["NFRAMES"] = (value, f"Frames in the coadd ({label})")
    return combined, cards


__all__ = [
    "add_poisson_term",
    "effective_gain",
    "frame_count",
    "frame_exposure",
    "header_frame_count",
    "poisson_variance",
]
