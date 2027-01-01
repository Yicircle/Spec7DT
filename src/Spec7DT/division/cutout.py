import numpy as np
from astropy.wcs import WCS

from ..utils.reporting import emit_alert
from ..utils.unit import INVALID_ERROR_FILL
from ..utils.utility import useful_functions
from ..core import AnalysisProduct

class CutRegion:
    
    @classmethod
    def get_shape(cls, box_size, image_data, galaxy_name, observatory, band, image_set, cut_coeff,
                  header=None, metadata_resolver=None):
        """Aperture of one band: ``box_size``, or ``cut_coeff`` times the ellipse of the source
        at the galaxy's position (0.18.3; before, the largest source in the image)."""
        if (box_size is None) or (not box_size):
            context = f"{galaxy_name}/{observatory}/{band}"
            x, y, a, b, th = useful_functions.get_galaxy_radius(
                image_data,
                context=context,
                position=cls._galaxy_position(
                    image_data, header, galaxy_name, metadata_resolver, context),
            )
            a = cut_coeff * a; b = cut_coeff * b
            box_size = (x, y, a, b, th)
            
        image_set.cutout_shape = (galaxy_name, observatory, band, box_size)
        return AnalysisProduct(
            kind="cutout_shape",
            data={"x": box_size[0], "y": box_size[1], "a": box_size[2],
                  "b": box_size[3], "theta": box_size[4]},
        )
    
    @staticmethod
    def _galaxy_position(image_data, header, galaxy_name, metadata_resolver, context):
        """Pixel (x, y) of the galaxy from its coordinate and the WCS; None with an alert."""
        try:
            if header is None:
                raise ValueError("no header")
            coord = useful_functions.get_sky_loc(
                galaxy_name,
                header=header,
                metadata_resolver=metadata_resolver,
                required=True,
                image_shape=np.shape(image_data),
            )
            x, y = (float(value) for value in WCS(header).celestial.world_to_pixel(coord))
            if not (np.isfinite(x) and np.isfinite(y)):
                raise ValueError("the coordinate has no pixel in this image")
            return x, y
        except Exception as exc:
            emit_alert(
                f"The galaxy's position in the image is not known ({exc}); the largest source "
                "in the image is taken as the galaxy. Check the aperture.",
                context=context,
                dedupe_key="galaxy_geometry.position_unknown",
            )
            return None

    @classmethod
    def cutout_region(cls, image_data, error_data, galaxy_name, observatory, band, image_set,
                      mask_method="exact"):
        """Set everything outside the galaxy's common aperture to zero.

        ``mask_method='exact'`` scales flux and error of the pixels on the edge by their
        covered fraction; ``'center'`` keeps whole pixels (Voronoi binning).
        """
        cuts = useful_functions.extract_values_recursive(image_set.cutout_shape, galaxy_name)
        box_size = np.median(np.array(cuts), axis=0)
        
        cut_img, cut_error = cls.get_cutout_image(image_data, error_data, box_size, 'ellipse',
                                                  mask_method=mask_method)
        image_set.update_data(cut_img, galaxy_name, observatory, band)
        image_set.update_error(cut_error, galaxy_name, observatory, band)
    

    @staticmethod
    def _apply_weights(img, error, weights):
        """Scaled image and error; a partly covered invalid pixel stays invalid."""
        cut_error = error * weights.astype(error.dtype)
        with np.errstate(invalid="ignore"):
            invalid = (error >= INVALID_ERROR_FILL) & (weights > 0)
        cut_error[invalid] = error[invalid]
        return img * weights.astype(img.dtype), cut_error

    def get_cutout_image(img, error, size, _shape: str='box', mask_method='exact'):
        """
        Mask out everything except a central region of shape 'box', 'circle', or 'ellipse'.

        Parameters
        ----------
        img : 2D ndarray
            Input image.
        size : float or tuple of floats
            - If _shape in {'box','circle'}: scalar = side‐length (box) or diameter (circle).
            - If _shape=='ellipse': either
                * scalar = major and minor axes
                * tuple (width, height) in pixels for major/minor axes.
        _shape : {'box','circle','ellipse'}
            Shape of the kept region.
        mask_method : {'exact','center'}
            Weight of edge pixels: the covered fraction, or 1 when the centre is inside.

        Returns
        -------
        cutout : 2D ndarray
            Same shape as `img`, with pixels **outside** the requested region set to zero.
        """
        if mask_method not in {'exact', 'center'}:
            raise ValueError("mask_method must be 'exact' or 'center'")
        x0, y0, a, b, theta = size
        

        if _shape == 'box':
            from photutils.aperture import RectangularAperture
            mask = RectangularAperture((x0, y0), w=a, h=b, theta=theta)
            mask_im = mask.to_mask(method=mask_method).to_image(shape=img.shape)
            
            return CutRegion._apply_weights(img, error, mask_im)

        elif _shape == 'circle':
            from photutils.aperture import CircularAperture
            mask = CircularAperture((x0, y0), r=a)
            mask_im = mask.to_mask(method=mask_method).to_image(shape=img.shape)
            
            return CutRegion._apply_weights(img, error, mask_im)

        elif _shape == 'ellipse':
            from photutils.aperture import EllipticalAperture
            mask = EllipticalAperture((x0, y0), a=a, b=b, theta=theta)
            mask_im = mask.to_mask(method=mask_method).to_image(shape=img.shape)
            
            return CutRegion._apply_weights(img, error, mask_im)

        else:
            raise ValueError(f"Unknown shape '{_shape}'. Choose 'box', 'circle', or 'ellipse'.")
