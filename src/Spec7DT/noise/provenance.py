"""Provenance cards of a band's pixel noise correlation (rho).

``RHOSRC``
    Origin of the band's rho, one value per band:

    ``NOISECOR``      NOISECOR HDU of the flux file
    ``NOISECOR-ERR``  NOISECOR HDU of the ``_err`` file
    ``NOISECOR-SIDECAR``  ``<flux name>_noisecor.fits`` next to the flux file
    ``ACF-FILE``      external rho file given to the loader
    ``NCORR-FIT``     rho fitted to NCORRn header cards
    ``SKY-L<n>``      measured on sky, largest lag ``n``
    ``WHITE``         white noise assumed (reason in ``RHOWHY``)
    ``SPHEREX-CUBE``  NOISE_CORR plane of a SPHEREx cube
    ``USER``          given with ``set_noise_correlation()``

``RHOPROV``
    The provider's own label (e.g. the NOISECOR ``NCSRC``), when there is one.
``RHOWHY``
    Why white noise is assumed: ``no-source``, ``measure-failed: <reason>``,
    ``rejected: sum=<value>`` or ``unusable-plane``.
``RHOPROC``
    Operations applied to the rho since its origin, e.g. ``conv,resample,bin3``.

The same values are stored per band in the catalogue error model
(``rho_source``, ``rho_reason``).
"""

from __future__ import annotations

import re

from ..utils.reporting import emit_alert, emit_detail

RHOSRC_KEY = "RHOSRC"
RHOPROV_KEY = "RHOPROV"
RHOWHY_KEY = "RHOWHY"
RHOPROC_KEY = "RHOPROC"

RHO_SOURCES = (
    "NOISECOR",
    "NOISECOR-ERR",
    "NOISECOR-SIDECAR",
    "ACF-FILE",
    "NCORR-FIT",
    "WHITE",
    "SPHEREX-CUBE",
    "USER",
)
_SKY_SOURCE = re.compile(r"^SKY-L\d+$")
_FITS_TEXT_LIMIT = 68


def _text(value) -> str:
    return str(value)[:_FITS_TEXT_LIMIT]


def is_rho_source(value) -> bool:
    value = str(value)
    return value in RHO_SOURCES or bool(_SKY_SOURCE.match(value))


def rho_origin_label(source) -> str:
    """Provider part of a NoiseCorrelation source (before the first ``|``)."""
    return str(source).split("|", 1)[0]


def rho_processing(source) -> str:
    """Operations recorded in a NoiseCorrelation source: ``'a|conv|bin3'`` -> ``'conv,bin3'``."""
    return ",".join(part for part in str(source).split("|")[1:] if part)


def record_rho_source(header, source, *, provenance=None, reason=None, replace=True):
    """Write ``RHOSRC`` (and ``RHOPROV``/``RHOWHY``) to ``header`` in place.

    With ``replace=False`` an existing ``RHOSRC`` is kept (idempotent for resumed
    runs and re-loaded Spec7DT outputs).
    """
    if header is None:
        return None
    if not is_rho_source(source):
        raise ValueError(f"unknown RHOSRC value {source!r}; use one of {RHO_SOURCES} or SKY-L<n>")
    if not replace and RHOSRC_KEY in header:
        return header
    header[RHOSRC_KEY] = (str(source), "Origin of the noise correlation (rho)")
    for key in (RHOPROV_KEY, RHOWHY_KEY):
        while key in header:
            del header[key]
    if provenance:
        header[RHOPROV_KEY] = (_text(provenance), "Provider label of the rho")
    if reason:
        header[RHOWHY_KEY] = (_text(reason), "Why white noise is assumed")
    return header


def update_rho_processing(header, correlation):
    """Rewrite ``RHOPROC`` from the operations recorded in ``correlation.source``."""
    if header is None:
        return None
    chain = rho_processing(getattr(correlation, "source", ""))
    while RHOPROC_KEY in header:
        del header[RHOPROC_KEY]
    if chain:
        header[RHOPROC_KEY] = (_text(chain), "Operations applied to the rho")
    return header


def rho_source_from_header(header) -> dict:
    """``{'rho_source': ..., 'rho_reason': ...}`` from the cards (``None`` when absent)."""
    if header is None:
        return {"rho_source": None, "rho_reason": None}
    source = header.get(RHOSRC_KEY)
    reason = header.get(RHOWHY_KEY)
    return {
        "rho_source": None if source in (None, "") else str(source),
        "rho_reason": None if reason in (None, "") else str(reason),
    }


def audit_noise_correlation_supply(
    image_set,
    error_model_config=None,
    *,
    background_planned=False,
    estimate_planned=False,
):
    """Record where every band's rho comes from before the pipeline runs.

    - A stored rho without ``RHOSRC`` was given by the user: ``RHOSRC = 'USER'``.
    - A band known only from Spec7DT NCORR cards keeps the 0.16 behaviour (no card).
    - A band whose rho will be measured on sky is left to the measurement, which
      writes ``SKY-L<n>`` or ``WHITE``.
    - Every other band gets ``RHOSRC = 'WHITE'``, ``RHOWHY = 'no-source'``. For
      observatories whose correlation is expected
      (``ErrorModelConfig.measure_correlation``) one alert per galaxy lists them.

    Existing ``RHOSRC`` cards are never replaced. Returns
    ``{galaxy: {"obs/band": RHOSRC or None}}``.
    """
    from ..division.binning import noise_correlation_keys, stored_noise_correlation
    from .config import ErrorModelConfig

    config = ErrorModelConfig.from_value(error_model_config)
    summary = {}
    for galaxy, observatories in getattr(image_set, "header", {}).items():
        expected_white = []
        other_white = []
        for observatory, bands in observatories.items():
            for band, header in bands.items():
                label = f"{observatory}/{band}"
                if header is None:
                    summary.setdefault(galaxy, {})[label] = None
                    continue
                stored = stored_noise_correlation(image_set, galaxy, observatory, band)
                if RHOSRC_KEY in header:
                    pass
                elif stored is not None:
                    record_rho_source(
                        header, "USER", provenance=rho_origin_label(stored.source)
                    )
                    update_rho_processing(header, stored)
                elif noise_correlation_keys(header):
                    pass
                else:
                    getter = getattr(image_set, "get_error_source", None)
                    error_source = getter(galaxy, observatory, band) if callable(getter) else None
                    measured = config.measure_correlation_enabled(observatory) and (
                        background_planned or (estimate_planned and error_source == "missing")
                    )
                    if not measured:
                        record_rho_source(header, "WHITE", reason="no-source")
                        if config.measure_correlation_enabled(observatory):
                            expected_white.append(label)
                        else:
                            other_white.append(label)
                summary.setdefault(galaxy, {})[label] = header.get(RHOSRC_KEY)
        if expected_white:
            emit_alert(
                f"no noise correlation (rho) for {len(expected_white)} band(s): "
                f"{', '.join(expected_white)}. White noise is assumed (RHOSRC='WHITE'), so "
                "aperture, binned and total errors of these bands are too small. Fixes: keep the "
                "NOISECOR HDU of the flux file (also in cutouts), give an ACF file with "
                "queryAllImages(..., noise_correlation_files=...), enable "
                "processes['background'] to measure it on sky, or give it with "
                "image_set.set_noise_correlation(...)",
                context=str(galaxy),
                dedupe_key=("rho-white-assumed", str(galaxy), tuple(expected_white)),
            )
        if other_white:
            emit_detail(
                f"{galaxy}: white noise assumed (RHOSRC='WHITE', no rho supplied) for "
                f"{', '.join(other_white)}"
            )
    return summary
