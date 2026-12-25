"""Noise information of a product kept on the band header (Spec7DT 0.18, design item 17).

0.17 dropped the ``_err`` header and the provenance cards of the NOISECOR HDU.
They are now copied onto the band header when an image is loaded, so they
reach later steps, checkpoints and the catalogue error model
(``product_noise`` in ``df.attrs`` and the ``<GAL>_ERRMODEL`` table).

From the ``_err`` header (same key, comment prefixed with ``[_err]``):
    ERR_CHI, ERR_NPIX, ERR_RSKY, SIG_SKY, ERRNAN, ERRDEF, ERRTYPE, ACF_SRC,
    ACF_FILE, ACF_C00, FLUXMAP, PRODVER, NCORRn, BLKRn, BLKBn;
    plus ``ERRFILE`` (file name) and ``ERRHIST`` (first HISTORY line).

From the NOISECOR HDU header (comment prefixed with ``[NOISECOR]``):
    NCDEF, NCLAGMAX, NCSUM, NCCODE; ACF_SRC/ACF_FILE/ACF_C00/PRODVER as
    NCACFSRC/NCACFFIL/NCACFC00/NCPRDVER; ``NCHIST`` (first HISTORY line).
    ``NCSRC`` is kept as ``RHOPROV`` (``Spec7DT.noise.provenance``); the NCORRn
    of the HDU follow from the stored rho and are not copied.

Product version (0.18, form 2 item 8): ``S7PRDVER`` holds the version of the
product and ``S7PRDSRC`` where it was read, in this order: ``PRODVER`` of the
flux header, ``PRODVER`` of the ``_err`` header, ``PRODVER`` of the NOISECOR
HDU (``NCPRDVER``), and the ``NCCODE`` of the NOISECOR HDU for batches without
``PRODVER`` (``'ed89c971c91b'`` is PHANGS-7DT v1.2). No card is written when
none of these is present. ``RHOPAIR`` (:func:`Spec7DT.noise.supply.check_error_pair`)
is kept with them.

These cards describe the product on its native grid; they are not updated by
PSF matching, registration or binning.
"""

from __future__ import annotations

import re

from ..utils.reporting import emit_detail

_ERR_CARD = re.compile(
    r"^(ERR_CHI|ERR_NPIX|ERR_RSKY|SIG_SKY|ERRNAN|ERRDEF|ERRTYPE|ACF_SRC|ACF_FILE|ACF_C00"
    r"|FLUXMAP|PRODVER|NCORR\d+|BLK[RB]\d+)$"
)
NOISECOR_CARD_MAP = {
    "NCDEF": "NCDEF",
    "NCLAGMAX": "NCLAGMAX",
    "NCSUM": "NCSUM",
    "NCCODE": "NCCODE",
    "ACF_SRC": "NCACFSRC",
    "ACF_FILE": "NCACFFIL",
    "ACF_C00": "NCACFC00",
    "PRODVER": "NCPRDVER",
}
PRODUCT_VERSION_KEY = "S7PRDVER"
PRODUCT_VERSION_SOURCE_KEY = "S7PRDSRC"
# NOISECOR code sha -> product batch, for batches that have no PRODVER card.
KNOWN_PRODUCT_CODES = {"ed89c971c91b": "PHANGS-7DT v1.2"}
_EXTRA_KEYS = ("ERRFILE", "ERRHIST", "NCHIST", PRODUCT_VERSION_KEY, PRODUCT_VERSION_SOURCE_KEY,
               "RHOPAIR")
_TEXT_LIMIT = 68


def _first_history(header):
    try:
        history = list(header["HISTORY"])
    except (KeyError, TypeError, AttributeError):
        return None
    for line in history:
        text = str(line).strip()
        if text:
            return text[:_TEXT_LIMIT]
    return None


def _comment(header, key):
    try:
        return str(header.comments[key] or "")
    except (AttributeError, KeyError, IndexError):
        return ""


def _set(header, key, value, comment, origin):
    if key in header:
        if header[key] != value:
            emit_detail(
                f"{origin} card {key}={value!r} not copied: the band header already has "
                f"{key}={header[key]!r}"
            )
        # The same value is already there: keep that card and its comment (origin).
        return False
    if isinstance(value, str):
        value = value[:_TEXT_LIMIT]
        value_width = max(20, len(value) + 2)
    else:
        value_width = 20
    # 80-column card: 8 key + '= ' + value + ' / ' + comment.
    room = 80 - 10 - value_width - 3
    text = f"[{origin}] {comment}"
    # Drop the comment rather than keep a stub that does not even show the origin.
    header[key] = (value, text[:room]) if room >= len(origin) + 2 else value
    return True


def copy_error_file_cards(header, error_header, error_name=None):
    """Copy the noise cards of an ``_err`` header onto ``header``; returns the copied keys."""
    if header is None or error_header is None:
        return []
    copied = []
    for key in error_header:
        if key and _ERR_CARD.match(str(key)):
            if _set(header, key, error_header[key], _comment(error_header, key), "_err"):
                copied.append(key)
    if error_name is not None and _set(header, "ERRFILE", str(error_name), "error map file", "_err"):
        copied.append("ERRFILE")
    history = _first_history(error_header)
    if history is not None and _set(header, "ERRHIST", history, "first HISTORY line", "_err"):
        copied.append("ERRHIST")
    return copied


def copy_noisecor_cards(header, noisecor_header):
    """Copy the provenance cards of a NOISECOR HDU header onto ``header``."""
    if header is None or noisecor_header is None:
        return []
    copied = []
    for source, target in NOISECOR_CARD_MAP.items():
        if source in noisecor_header:
            if _set(header, target, noisecor_header[source], _comment(noisecor_header, source),
                    "NOISECOR"):
                copied.append(target)
    history = _first_history(noisecor_header)
    if history is not None and _set(header, "NCHIST", history, "first HISTORY line", "NOISECOR"):
        copied.append("NCHIST")
    return copied


def record_product_version(header):
    """Write ``S7PRDVER``/``S7PRDSRC`` to ``header``; returns the version or ``None``."""
    if header is None:
        return None
    version = source = None
    if str(header.get("PRODVER", "") or "").strip():
        version = str(header["PRODVER"]).strip()
        source = "_err PRODVER" if _comment(header, "PRODVER").startswith("[_err]") else "PRODVER"
    elif str(header.get("NCPRDVER", "") or "").strip():
        version, source = str(header["NCPRDVER"]).strip(), "NOISECOR PRODVER"
    else:
        code = str(header.get("NCCODE", "") or "").strip()
        if code in KNOWN_PRODUCT_CODES:
            version, source = KNOWN_PRODUCT_CODES[code], f"NCCODE {code}"
    if version is None:
        return None
    header[PRODUCT_VERSION_KEY] = (version[:_TEXT_LIMIT], "Product version (Spec7DT)")
    header[PRODUCT_VERSION_SOURCE_KEY] = (source, "Where S7PRDVER was read")
    return version


def _plain(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, str)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def product_noise_cards(header):
    """``{key: value}`` of the product noise cards on a band header (``{}`` when none)."""
    if header is None:
        return {}
    keys = [str(key) for key in header if key and _ERR_CARD.match(str(key))]
    keys += [target for target in NOISECOR_CARD_MAP.values() if target in header]
    keys += [key for key in _EXTRA_KEYS if key in header]
    return {key: _plain(header[key]) for key in dict.fromkeys(keys)}


__all__ = [
    "KNOWN_PRODUCT_CODES",
    "NOISECOR_CARD_MAP",
    "PRODUCT_VERSION_KEY",
    "PRODUCT_VERSION_SOURCE_KEY",
    "copy_error_file_cards",
    "copy_noisecor_cards",
    "product_noise_cards",
    "record_product_version",
]
