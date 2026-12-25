"""Read only a sky window of large images (Spec7DT 0.18, opt-in).

A 7DT coadd is 10200 x 6800 px, but a SPHEREx PSFCOMMON cube covers about
30'. ``ImageQuery.queryAllImages(..., window=...)`` reads only the part of each
image that covers the window plus a margin (default 2', enough for the PSF
matching kernel halo), through a memory-mapped section. The ``_err`` file is
cut with the same pixel box. The cut image records ``WINDOW`` (0-based
``[y0:y1,x0:x1]`` of the original) and ``WINORIG`` (original ``NAXIS2xNAXIS1``).

``window`` may be
- an :class:`ImageWindow`,
- a ``{galaxy: ImageWindow}`` mapping (galaxies not listed are read whole), or
- a ``GalaxyImageSet`` (e.g. from ``querySpherexCube``): each galaxy uses the
  union of that set's image footprints for the same galaxy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

DEFAULT_WINDOW_MARGIN = 2.0 * u.arcmin


def _angle(value, unit=u.arcmin):
    quantity = u.Quantity(value, unit) if not isinstance(value, u.Quantity) else value
    return quantity.to(u.arcsec)


@dataclass(frozen=True)
class ImageWindow:
    """Sky region (polygon corners) to cover, plus a margin on every side."""

    corners: SkyCoord
    margin: u.Quantity = DEFAULT_WINDOW_MARGIN

    def __post_init__(self):
        corners = SkyCoord(self.corners).icrs
        if corners.isscalar or len(corners) < 1:
            raise ValueError("ImageWindow needs at least one corner coordinate")
        margin = _angle(self.margin)
        if not np.isfinite(margin.value) or margin.value < 0:
            raise ValueError("ImageWindow margin must be a finite, non-negative angle")
        object.__setattr__(self, "corners", corners)
        object.__setattr__(self, "margin", margin)

    @classmethod
    def box(cls, center, size, margin=DEFAULT_WINDOW_MARGIN):
        """Box of ``size`` (one angle, or (width, height); floats are arcmin) at ``center``."""
        center = SkyCoord(center).icrs
        if np.ndim(size) == 0 and not (isinstance(size, u.Quantity) and size.ndim):
            width = height = _angle(size)
        else:
            width, height = (_angle(item) for item in size)
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [center.ra.deg, center.dec.deg]
        wcs.wcs.crpix = [0.0, 0.0]
        wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
        half_w, half_h = width.value / 2.0, height.value / 2.0
        x = np.array([-half_w, half_w, half_w, -half_w])
        y = np.array([-half_h, -half_h, half_h, half_h])
        return cls(wcs.pixel_to_world(x, y), margin=margin)

    @classmethod
    def from_header(cls, header, margin=DEFAULT_WINDOW_MARGIN):
        """Footprint of an image header."""
        wcs = WCS(header).celestial
        footprint = wcs.calc_footprint(
            axes=(int(header["NAXIS1"]), int(header["NAXIS2"])), undistort=False
        )
        return cls(SkyCoord(footprint[:, 0], footprint[:, 1], unit="deg"), margin=margin)

    @classmethod
    def from_image_set(cls, image_set, margin=DEFAULT_WINDOW_MARGIN):
        """``{galaxy: ImageWindow}`` covering every image of each galaxy."""
        windows = {}
        for galaxy, observatories in image_set.header.items():
            corners = []
            for bands in observatories.values():
                for header in bands.values():
                    corners.append(cls.from_header(header, margin=margin).corners)
            if corners:
                ra = np.concatenate([item.ra.deg for item in corners])
                dec = np.concatenate([item.dec.deg for item in corners])
                windows[str(galaxy)] = cls(SkyCoord(ra, dec, unit="deg"), margin=margin)
        return windows

    def pixel_box(self, header, shape):
        """``(y0, y1, x0, x1)`` covering the window in an image, or ``None`` without overlap."""
        wcs = WCS(header).celestial
        x, y = wcs.world_to_pixel(self.corners)
        x, y = np.asarray(x, float), np.asarray(y, float)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            return None
        scale = float(np.min(np.abs(proj_plane_pixel_scales(wcs)))) * 3600.0
        pad = self.margin.to_value(u.arcsec) / scale
        ny, nx = int(shape[0]), int(shape[1])
        x0 = max(0, int(np.floor(x.min() - pad)))
        x1 = min(nx, int(np.ceil(x.max() + pad)) + 1)
        y0 = max(0, int(np.floor(y.min() - pad)))
        y1 = min(ny, int(np.ceil(y.max() + pad)) + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        return y0, y1, x0, x1


def resolve_window(window, galaxy):
    """The :class:`ImageWindow` that applies to ``galaxy``, or ``None`` (read whole)."""
    if window is None:
        return None
    if isinstance(window, ImageWindow):
        return window
    if isinstance(window, dict):
        selected = window.get(galaxy)
        if selected is None:
            for key, value in window.items():
                if str(key).casefold() == str(galaxy).casefold():
                    selected = value
                    break
        if selected is None or isinstance(selected, ImageWindow):
            return selected
        raise TypeError(f"window[{galaxy!r}] must be an ImageWindow, got {type(selected).__name__}")
    if hasattr(window, "header") and hasattr(window, "data"):
        return resolve_window(ImageWindow.from_image_set(window), galaxy)
    raise TypeError(
        "window must be an ImageWindow, a {galaxy: ImageWindow} mapping, or a GalaxyImageSet"
    )


def cut_header(header, box, original_shape):
    """Header of the cut ``box`` with shifted CRPIX and the WINDOW/WINORIG cards."""
    y0, y1, x0, x1 = box
    header = header.copy()
    for key, offset in (("CRPIX1", x0), ("CRPIX2", y0)):
        if key in header:
            header[key] = float(header[key]) - offset
    header["NAXIS1"], header["NAXIS2"] = x1 - x0, y1 - y0
    header["WINDOW"] = (f"[{y0}:{y1},{x0}:{x1}]", "Spec7DT window: 0-based [y0:y1,x0:x1] read")
    header["WINORIG"] = (f"{int(original_shape[0])}x{int(original_shape[1])}",
                         "Original NAXIS2xNAXIS1 before the window")
    return header


__all__ = ["DEFAULT_WINDOW_MARGIN", "ImageWindow", "cut_header", "resolve_window"]
