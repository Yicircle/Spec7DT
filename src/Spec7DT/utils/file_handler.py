import numpy as np
from pathlib import Path
from astropy.io import fits
import re
import inspect
import warnings
from glob import glob
from rich.console import Console
from rich.tree import Tree

from .utility import Observatories
from .utility import useful_functions
from .file_generator import *
from .reporting import emit_alert, emit_detail
from ..plot.plot import DrawGalaxy
from ..handlers.filter_handler import Filters
from ..core import CatalogFrame


class DuplicateImageError(ValueError):
    """Raised when multiple files map to the same image identity."""

    def __init__(self, collisions):
        normalized = {}
        for key, paths in collisions.items():
            normalized[tuple(key)] = tuple(sorted({str(path) for path in paths}))
        self.collisions = dict(sorted(normalized.items()))
        details = []
        for (galaxy, observatory, band), paths in self.collisions.items():
            details.append(
                f"  {galaxy}/{observatory}/{band}: " + ", ".join(paths)
            )
        super().__init__(
            "Duplicate image keys were found; each galaxy/observatory/band must map "
            "to exactly one input:\n" + "\n".join(details)
        )


class GalaxyImageSet:
    __signature__ = inspect.Signature()
    _IMAGE_EXTENSION_KEYS = ("EXTNAME", "EXTTYPE", "HDUCLAS1", "HDUCLAS2")
    _IMAGE_EXTENSION_VALUES = {"IMAGE", "SCI", "SCIENCE", "DATA"}
    _HEADER_MERGE_SKIP_KEYS = {
        "",
        "XTENSION",
        "PCOUNT",
        "GCOUNT",
        "CHECKSUM",
        "DATASUM",
        "ZIMAGE",
        "ZBITPIX",
        "ZNAXIS",
        "ZCMPTYPE",
        "ZQUANTIZ",
        "ZDITHER0",
        "ZBLANK",
    }
    _HEADER_MERGE_SKIP_PREFIXES = ("ZTILE", "ZNAME", "ZVAL")

    def __init__(
        self,
        auto_ensure_filters=True,
        unknown_policy="best_effort",
        filter_config=None,
    ):
        if unknown_policy not in {"best_effort", "strict"}:
            raise ValueError("unknown_policy must be 'best_effort' or 'strict'")

        self._data = {}
        self._header = {}
        self._error = {}
        self._error_source = {}
        self._psf = {}
        self._safe_psf_models = {}
        self._safe_psf_failures = {}
        self._psf_match = {}
        self._psf_ensembles = {}
        self._product_metadata = {}
        self._noise_correlation = {}
        self._wavelength_maps = {}
        self._voronoi_binning = {}
        self._voronoi_pixel_errors = {}
        self._cutout_shape = {}
        self._obs = {}
        self._files = {}
        self._last_catalog = None
        self._pipeline_output_dirs = {}
        self.filter_inst = Filters()
        self.auto_ensure_filters = bool(auto_ensure_filters)
        self.unknown_policy = unknown_policy
        self.filter_config = {"allow_svo": True, "cache": True, "warn": True}
        if filter_config:
            self.filter_config.update(filter_config)

    def _invalidate_last_catalog(self):
        self._last_catalog = None

    def _error_sources(self):
        """Return the provenance tree, initializing legacy unpickled instances."""
        if not hasattr(self, "_error_source"):
            self._error_source = {}
        return self._error_source

    def _set_last_catalog(self, catalog_frame):
        if not isinstance(catalog_frame, CatalogFrame):
            raise TypeError("catalog_frame must be a CatalogFrame instance")
        self._last_catalog = catalog_frame

    def _require_last_catalog(self):
        if self._last_catalog is None:
            raise RuntimeError(
                "No pipeline catalog is available. Run execute_pipeline() before "
                "plot_sed(), write_catalog(), or write_white_image()."
            )
        return self._last_catalog

    @property
    def last_catalog(self):
        """Most recent pipeline catalog, or ``None`` after image mutation."""
        return self._last_catalog

    def add_image(self, filepath, window=None, noise_correlation_files=None):
        """Add one FITS image and its ``_err`` companion.

        ``window`` (opt-in, 0.18) reads only a sky window of the image plus a
        margin; see :mod:`Spec7DT.utils.window`.

        ``noise_correlation_files`` gives an ACF or rho FITS file for this
        image: a path, or a mapping as in
        :class:`Spec7DT.noise.supply.NoiseCorrelationFiles`. The rho of the
        image comes from the first available source in the order of
        :mod:`Spec7DT.noise.supply`.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File {filepath} not found")

        file_name = filepath.stem
        galaxy_name = Parsers._galaxy_name_parser(file_name=file_name)
        from .window import resolve_window

        image_window = resolve_window(window, galaxy_name) if galaxy_name is not None else None
        image_data, image_header, product_metadata, window_box = self._read_fits_image(
            filepath,
            return_product_metadata=True,
            window=image_window,
            return_box=True,
        )
        best_effort = self.unknown_policy == "best_effort"
        observatory = Parsers._observatory_name_parser(
            file_name=file_name,
            header=image_header,
            best_effort=best_effort,
        )
        band = Parsers._band_name_parser(
            file_name=file_name,
            filter_inst=self.filter_inst,
            header=image_header,
            observatory=observatory,
            best_effort=best_effort,
        )
        if galaxy_name is None or band is None or observatory is None:
            warnings.warn(
                f"Skipping {filepath}: could not parse galaxy, observatory, and band."
            )
            return

        from ..psf.products import finalize_product_metadata

        product_metadata = finalize_product_metadata(
            product_metadata,
            facility=observatory,
            channel=band,
            source_path=filepath,
        )

        existing_path = (
            self._files.get(galaxy_name, {})
            .get(observatory, {})
            .get(band)
        )
        if band in self._data.get(galaxy_name, {}).get(observatory, {}):
            key = (galaxy_name, observatory, band)
            raise DuplicateImageError(
                {key: (existing_path or f"<in-memory:{'/'.join(key)}>", filepath)}
            )

        if self.auto_ensure_filters:
            self._ensure_filter_for_image(filepath, observatory, band)

        error_sources = self._error_sources()
        for attr in [
            self._data,
            self._header,
            self._error,
            error_sources,
            self._psf,
            self._cutout_shape,
            self._files,
            self._product_metadata,
        ]:
            attr.setdefault(galaxy_name, {}).setdefault(observatory, {})

        self._data[galaxy_name][observatory][band] = image_data
        self._header[galaxy_name][observatory][band] = image_header
        self._psf[galaxy_name][observatory][band] = ""
        self._cutout_shape[galaxy_name][observatory][band] = set()
        self._files[galaxy_name][observatory][band] = str(filepath)
        self._product_metadata[galaxy_name][observatory][band] = product_metadata
        self._restore_noise_correlation(filepath, galaxy_name, observatory, band)
        self._invalidate_last_catalog()

        err_name = filepath.with_name(filepath.stem + "_err").with_suffix(filepath.suffix)
        error_header = None
        if not err_name.exists():
            warnings.warn(
                f"Error File {err_name} not found. Marking the error map as missing; "
                f"execute_pipeline() will estimate it from the background RMS. "
                f"{_ERROR_ESTIMATE_LIMIT}."
            )
            self._error[galaxy_name][observatory][band] = None
            self._error_source[galaxy_name][observatory][band] = "missing"
        else:
            error_data, error_header = self._read_fits_image(err_name, box=window_box)
            reason = None
            if np.shape(error_data) != np.shape(image_data):
                reason = (
                    f"has shape {np.shape(error_data)}, but the image has {np.shape(image_data)}"
                )
                card = "shape mismatch"
            elif not np.any(np.isfinite(error_data) & (error_data != 0)):
                reason = "has no finite non-zero value (all zero or NaN)"
                card = "all zero"
            if reason is not None:
                emit_alert(
                    f"error map {err_name} {reason}; it is ignored and the error is "
                    f"re-estimated as {_ERROR_ESTIMATE_METHOD}. {_ERROR_ESTIMATE_LIMIT}",
                    context=f"{galaxy_name}/{observatory}/{band}",
                    dedupe_key=("error-file-ignored", str(err_name)),
                )
                header = self._header[galaxy_name][observatory][band]
                if header is not None:
                    header["ERRIGNOR"] = (card, "_err file ignored; error re-estimated")
                self._error[galaxy_name][observatory][band] = None
                self._error_source[galaxy_name][observatory][band] = "missing"
                # An ignored _err file gives neither cards nor rho.
                error_header = None
            else:
                self._error[galaxy_name][observatory][band] = error_data
                self._error_source[galaxy_name][observatory][band] = "file"
                band_header = self._header[galaxy_name][observatory][band]
                if band_header is not None and "S7STEP" not in band_header:
                    # Noise cards of the _err header (ERR_CHI, NCORRn, BLKRn/BLKBn, ...; item 17).
                    from ..noise.product_cards import copy_error_file_cards

                    copy_error_file_cards(band_header, error_header, err_name.name)
        self._supply_noise_correlation(
            filepath,
            err_name if error_header is not None else None,
            error_header,
            galaxy_name,
            observatory,
            band,
            noise_correlation_files,
        )

    def _supply_noise_correlation(
        self,
        filepath,
        error_path,
        error_header,
        galaxy_name,
        observatory,
        band,
        noise_correlation_files,
    ):
        """Steps 2-5 of the rho supply (:mod:`Spec7DT.noise.supply`) for a loaded image.

        Step 1 (the flux file's NOISECOR) ran in :meth:`_restore_noise_correlation`.
        Then the rho is checked against the ``_err`` file (``RHOPAIR``) and the
        product version is recorded (``S7PRDVER``). Spec7DT checkpoints and
        outputs that already record ``RHOSRC`` are left alone.
        """
        from ..noise.provenance import (
            RHOSRC_KEY,
            record_rho_source,
            rho_origin_label,
            update_rho_processing,
        )
        from ..noise.product_cards import copy_noisecor_cards, record_product_version
        from ..noise.supply import (
            NOISECOR_MATCH_TOLERANCE,
            NoiseCorrelationFiles,
            check_acf_zero_lag,
            check_error_pair,
            correlation_difference,
            fit_error_cards,
            read_correlation_file,
            sidecar_path,
        )
        from .checkpoint import _read_noise_correlation

        header = self._header[galaxy_name][observatory][band]
        target = f"{galaxy_name}/{observatory}/{band}"
        if header is not None and "S7STEP" in header:
            return
        has_rho = self.has_noise_correlation(galaxy_name, observatory, band)
        if header is not None and RHOSRC_KEY in header and not has_rho:
            return

        def store(correlation, source, provenance):
            self.set_noise_correlation(galaxy_name, observatory, band, correlation)
            record_rho_source(header, source, provenance=provenance)
            update_rho_processing(header, correlation)

        # 2. NOISECOR HDU of the _err file.
        if error_path is not None:
            try:
                error_rho, error_noisecor_header = _read_noise_correlation(
                    error_path, return_header=True
                )
            except (OSError, ValueError) as exc:
                emit_alert(
                    f"NOISECOR HDU of {Path(error_path).name} could not be read ({exc}); it is ignored",
                    context=target,
                    dedupe_key=("noisecor-err-unreadable", str(error_path)),
                )
                error_rho = None
            if error_rho is not None:
                if has_rho:
                    current = self.get_noise_correlation(galaxy_name, observatory, band)
                    difference = correlation_difference(current, error_rho)
                    if difference > NOISECOR_MATCH_TOLERANCE:
                        emit_alert(
                            f"the NOISECOR HDUs of {Path(filepath).name} and "
                            f"{Path(error_path).name} differ (block factors by up to "
                            f"{100 * difference:.2g} %); the flux file's is used",
                            context=target,
                            dedupe_key=("noisecor-err-differs", target),
                        )
                else:
                    store(error_rho, "NOISECOR-ERR", rho_origin_label(error_rho.source))
                    copy_noisecor_cards(header, error_noisecor_header)
                    has_rho = True

        # 3. Sidecar <flux stem>_noisecor.fits (0.18).
        sidecar = sidecar_path(filepath)
        if sidecar.is_file():
            try:
                sidecar_rho, sidecar_header = read_correlation_file(sidecar)
            except (OSError, ValueError) as exc:
                emit_alert(
                    f"noise-correlation sidecar {sidecar.name} could not be read ({exc}); it is ignored",
                    context=target,
                    dedupe_key=("noisecor-sidecar-unreadable", str(sidecar)),
                )
            else:
                if has_rho:
                    current = self.get_noise_correlation(galaxy_name, observatory, band)
                    difference = correlation_difference(current, sidecar_rho)
                    if difference > NOISECOR_MATCH_TOLERANCE:
                        emit_alert(
                            f"the sidecar {sidecar.name} differs from the band's rho "
                            f"(RHOSRC={header.get(RHOSRC_KEY) if header is not None else '?'}; "
                            f"block factors by up to {100 * difference:.2g} %), which is used",
                            context=target,
                            dedupe_key=("noisecor-sidecar-differs", target),
                        )
                else:
                    store(sidecar_rho, "NOISECOR-SIDECAR", rho_origin_label(sidecar_rho.source))
                    copy_noisecor_cards(header, sidecar_header)
                    emit_detail(
                        f"Noise correlation {target}: from the sidecar {sidecar.name} "
                        f"(sum(rho)={sidecar_rho.total():.3f})"
                    )
                    has_rho = True

        # 4. ACF / rho file given to the loader.
        if isinstance(noise_correlation_files, (str, Path)):
            acf_path = Path(noise_correlation_files).expanduser()
        elif noise_correlation_files:
            owned = not isinstance(noise_correlation_files, NoiseCorrelationFiles)
            if owned:
                noise_correlation_files = NoiseCorrelationFiles(noise_correlation_files)
            acf_path = noise_correlation_files.lookup(filepath, galaxy_name, observatory, band)
            if owned:
                # A mapping given to add_image itself: report keys that do not fit this image.
                noise_correlation_files.report_unused()
        else:
            acf_path = None
        if acf_path is not None:
            if has_rho:
                emit_alert(
                    f"noise_correlation_files: {acf_path.name} is not used, because the band "
                    f"already has a rho (RHOSRC={header.get(RHOSRC_KEY) if header is not None else '?'}), "
                    "which comes first. To use the file instead, give it with "
                    "image_set.set_noise_correlation(...) after loading",
                    context=target,
                    dedupe_key=("acf-file-not-used", target),
                )
            else:
                try:
                    correlation, _, zero_lag = read_correlation_file(
                        acf_path, return_zero_lag=True
                    )
                except (OSError, ValueError) as exc:
                    emit_alert(
                        f"noise_correlation_files: {acf_path} could not be read ({exc}); it is ignored",
                        context=target,
                        dedupe_key=("acf-file-unreadable", str(acf_path)),
                    )
                else:
                    if check_acf_zero_lag(zero_lag, header, acf_path.name, target):
                        store(correlation, "ACF-FILE", acf_path.name)
                        emit_detail(
                            f"Noise correlation {target}: from {acf_path.name} "
                            f"({correlation.rho.shape[0]} px, sum(rho)={correlation.total():.3f})"
                        )
                        has_rho = True

        # 5. Fit to the NCORRn cards of the _err header.
        if not has_rho and error_header is not None:
            fitted, provenance = fit_error_cards(error_header, target, Path(error_path).name)
            if fitted is not None:
                store(fitted, "NCORR-FIT", provenance)

        if error_header is not None:
            check_error_pair(
                header,
                self.get_noise_correlation(galaxy_name, observatory, band)
                if self.has_noise_correlation(galaxy_name, observatory, band)
                else None,
                error_header,
                Path(filepath).name,
                Path(error_path).name,
                target,
            )
        record_product_version(header)

    def _restore_noise_correlation(self, filepath, galaxy_name, observatory, band):
        """Restore the rho of a Spec7DT checkpoint/output FITS (``NOISECOR`` HDU), if any."""
        from .checkpoint import _read_noise_correlation

        try:
            correlation, noisecor_header = _read_noise_correlation(filepath, return_header=True)
        except (OSError, ValueError) as exc:
            emit_alert(
                f"NOISECOR HDU could not be read ({exc}); noise treated as white",
                context=str(filepath),
                dedupe_key=("noisecor-unreadable", str(filepath)),
            )
            return
        if correlation is not None:
            self.set_noise_correlation(galaxy_name, observatory, band, correlation)
            from ..noise.provenance import (
                record_rho_source,
                rho_origin_label,
                update_rho_processing,
            )

            header = self._header.get(galaxy_name, {}).get(observatory, {}).get(band)
            # Spec7DT outputs already carry RHOSRC; products get 'NOISECOR'.
            record_rho_source(
                header, "NOISECOR", provenance=rho_origin_label(correlation.source), replace=False
            )
            update_rho_processing(header, correlation)
            # Provenance cards of the HDU (NCDEF, NCSUM, NCCODE, ...; design item 17).
            from ..noise.product_cards import copy_noisecor_cards

            copy_noisecor_cards(header, noisecor_header)

    def add_array(
        self,
        image_data,
        image_header,
        *,
        galaxy_name,
        observatory,
        band,
        error=None,
        source_path=None,
        error_source="provided",
        ensure_filter=None,
        product_metadata=None,
    ):
        """Add one in-memory 2-D science/error band to this image set."""
        if not all([galaxy_name, observatory, band]):
            raise ValueError("galaxy_name, observatory, and band are required")

        image = np.asarray(image_data, dtype=np.float32)
        if image.ndim != 2 or image.size == 0:
            raise ValueError(
                f"Image data for {galaxy_name}/{observatory}/{band} must be a non-empty 2-D array"
            )
        uncertainty = None
        if error is not None:
            uncertainty = np.asarray(error, dtype=np.float32)
            if uncertainty.shape != image.shape:
                raise ValueError(
                    f"Error shape {uncertainty.shape} does not match image shape {image.shape} "
                    f"for {galaxy_name}/{observatory}/{band}"
                )

        try:
            header = image_header.copy()
        except AttributeError as exc:
            raise TypeError("image_header must provide copy()") from exc

        key = (str(galaxy_name), str(observatory), str(band))
        source_label = (
            str(source_path)
            if source_path is not None
            else f"<in-memory:{'/'.join(key)}>"
        )
        existing_path = (
            self._files.get(key[0], {}).get(key[1], {}).get(key[2])
        )
        if key[2] in self._data.get(key[0], {}).get(key[1], {}):
            raise DuplicateImageError(
                {key: (existing_path or f"<in-memory:{'/'.join(key)}>", source_label)}
            )

        should_ensure = self.auto_ensure_filters if ensure_filter is None else bool(ensure_filter)
        if should_ensure:
            self._ensure_filter_for_image(source_label, key[1], key[2])

        error_sources = self._error_sources()
        for attr in (
            self._data,
            self._header,
            self._error,
            error_sources,
            self._psf,
            self._cutout_shape,
            self._files,
            self._product_metadata,
        ):
            attr.setdefault(key[0], {}).setdefault(key[1], {})

        self._data[key[0]][key[1]][key[2]] = image
        self._header[key[0]][key[1]][key[2]] = header
        self._error[key[0]][key[1]][key[2]] = uncertainty
        error_sources[key[0]][key[1]][key[2]] = (
            "missing" if uncertainty is None else str(error_source or "provided")
        )
        self._psf[key[0]][key[1]][key[2]] = ""
        self._cutout_shape[key[0]][key[1]][key[2]] = set()
        self._files[key[0]][key[1]][key[2]] = source_label
        from ..psf.models import ImageProductMetadata

        self._product_metadata[key[0]][key[1]][key[2]] = ImageProductMetadata.from_value(
            product_metadata,
            facility=key[1],
            channel=key[2],
            source_path=None if source_path is None else str(source_path),
        )
        self._invalidate_last_catalog()

    @classmethod
    def _read_fits_image(
        cls,
        filepath,
        *,
        return_product_metadata=False,
        window=None,
        box=None,
        return_box=False,
    ):
        """Read the image HDU of ``filepath`` as float32.

        ``window`` (an ``ImageWindow``) reads only the pixel box covering it;
        ``box`` = ``((y0, y1, x0, x1), original_shape)`` reads a given box, and
        is ignored when the file's shape differs from ``original_shape`` (the
        caller's shape check then reports the mismatch). With ``return_box``
        the applied box (or ``None``) is returned last.
        """
        from .window import cut_header

        applied = None
        with fits.open(filepath) as hdul:
            image_index, image_hdu = cls._find_image_hdu(hdul, filepath)
            image_header = cls._merge_primary_and_image_headers(hdul[0].header, image_hdu.header)
            shape = tuple(int(value) for value in image_hdu.shape)
            pixel_box = None
            if len(shape) == 2:
                if box is not None:
                    candidate, original_shape = box
                    if tuple(original_shape) == shape:
                        pixel_box = tuple(candidate)
                elif window is not None:
                    pixel_box = window.pixel_box(image_header, shape)
                    if pixel_box is None:
                        emit_alert(
                            "the requested window does not overlap this image; "
                            "the whole image is read",
                            context=str(filepath),
                            dedupe_key=("window-no-overlap", str(filepath)),
                        )
            if pixel_box is not None and pixel_box == (0, shape[0], 0, shape[1]):
                pixel_box = None
            if pixel_box is not None:
                y0, y1, x0, x1 = pixel_box
                image_data = np.array(image_hdu.section[y0:y1, x0:x1], dtype=np.float32)
                image_header = cut_header(image_header, pixel_box, shape)
                applied = (pixel_box, shape)
                emit_detail(
                    f"{Path(filepath).name}: read window {image_header['WINDOW']} "
                    f"of {shape[0]}x{shape[1]} px"
                )
            else:
                image_data = np.array(image_hdu.data, dtype=np.float32)
            if return_product_metadata:
                from ..psf.products import infer_product_metadata

                product_metadata = infer_product_metadata(
                    hdul,
                    filepath,
                    image_index,
                    image_header,
                )
        result = (image_data, image_header)
        if return_product_metadata:
            result += (product_metadata,)
        if return_box:
            result += (applied,)
        return result

    @classmethod
    def _find_image_hdu(cls, hdul, filepath):
        image_candidates = []
        marked_candidates = []
        cube_candidates = []

        for index, hdu in enumerate(hdul):
            # A noise-correlation HDU (PHANGS-7DT / Spec7DT checkpoints) is never an image.
            extname = str(hdu.header.get("EXTNAME", "")).strip().upper()
            if extname == "NOISECOR":
                continue
            # Nor is the Voronoi bin map of a catalogue or white image.
            if extname == "BINMAP" or extname.endswith("_BINMAP"):
                continue
            data = getattr(hdu, "data", None)
            shape = getattr(data, "shape", None)
            if (
                shape is not None
                and len(shape) == 3
                and np.prod(shape) > 0
                and cls._has_image_extension_marker(hdu.header)
            ):
                cube_candidates.append((index, hdu))
            if not cls._is_2d_image_hdu(hdu):
                continue

            image_candidates.append((index, hdu))
            if cls._has_image_extension_marker(hdu.header):
                marked_candidates.append((index, hdu))

        if marked_candidates:
            return marked_candidates[0]
        if cube_candidates:
            cube_names = ", ".join(
                str(hdu.header.get("EXTNAME", index)) for index, hdu in cube_candidates
            )
            raise ValueError(
                f"3-D image cube detected in {filepath} ({cube_names}); "
                "use ImageQuery.querySpherexCube() for a SPHEREx mosaic"
            )
        if image_candidates:
            return image_candidates[0]

        raise ValueError(f"No 2D image HDU found in {filepath}")

    @staticmethod
    def _is_2d_image_hdu(hdu):
        data = getattr(hdu, "data", None)
        shape = getattr(data, "shape", None)
        return data is not None and shape is not None and len(shape) == 2 and np.prod(shape) > 0

    @classmethod
    def _has_image_extension_marker(cls, header):
        for key in cls._IMAGE_EXTENSION_KEYS:
            value = header.get(key)
            if value is None:
                continue
            if str(value).strip().upper() in cls._IMAGE_EXTENSION_VALUES:
                return True
        return False

    @classmethod
    def _merge_primary_and_image_headers(cls, primary_header, image_header):
        merged_header = primary_header.copy()
        if image_header is primary_header:
            return merged_header

        for card in image_header.cards:
            key = card.keyword
            if cls._should_skip_header_card(key):
                continue
            if key in {"COMMENT", "HISTORY"}:
                continue
            merged_header[key] = (card.value, card.comment)

        return merged_header

    @classmethod
    def _should_skip_header_card(cls, key):
        return (
            key in cls._HEADER_MERGE_SKIP_KEYS
            or any(str(key).startswith(prefix) for prefix in cls._HEADER_MERGE_SKIP_PREFIXES)
        )

    def _ensure_filter_for_image(self, filepath, observatory, band):
        try:
            self.filter_inst.ensure_filter(
                name=band,
                facility=observatory,
                unknown_policy=self.unknown_policy,
                **self.filter_config,
            )
        except Exception as exc:
            if self.unknown_policy == "strict":
                raise
            if self.filter_config.get("warn", True):
                warnings.warn(
                    f"Filter curve unavailable for {observatory}.{band} from {filepath}: {exc}. "
                    "Keeping image in best-effort mode."
                )

    def update_data(self, image_data, galaxy_name, observatory, band):
        if not all([galaxy_name, observatory, band]):
            raise KeyError("Specify galaxy, observatory, and band.")
        try:
            self._data[galaxy_name][observatory][band] = image_data
        except KeyError:
            raise KeyError("Invalid galaxy/observatory/band specified")
        self._invalidate_last_catalog()

    def update_error(self, error_data, galaxy_name, observatory, band, source=None):
        if not all([galaxy_name, observatory, band]):
            raise KeyError("Specify galaxy, observatory, and band.")
        try:
            self._error[galaxy_name][observatory][band] = error_data
        except KeyError:
            raise KeyError("Invalid galaxy/observatory/band specified")
        if source is not None:
            self._error_sources().setdefault(galaxy_name, {}).setdefault(observatory, {})[
                band
            ] = str(source)
        self._invalidate_last_catalog()

    def get_error_source(self, galaxy_name, observatory, band):
        """Return the origin of an error map, defaulting to user-provided data."""
        try:
            error = self._error[galaxy_name][observatory][band]
        except KeyError:
            return "missing"
        if error is None:
            return "missing"

        source = (
            self._error_sources().get(galaxy_name, {})
            .get(observatory, {})
            .get(band)
        )
        if source in {None, "missing"}:
            source = "provided"
            self._error_sources().setdefault(galaxy_name, {}).setdefault(observatory, {})[
                band
            ] = source
        return source

    def has_missing_errors(self):
        """Return whether any loaded image still needs an error estimate."""
        for galaxy_name, observatories in self._data.items():
            for observatory, bands in observatories.items():
                for band in bands:
                    if self.get_error_source(galaxy_name, observatory, band) == "missing":
                        return True
        return False
        
    def update_header(self, updated_header, galaxy_name, observatory, band):
        if not all([galaxy_name, observatory, band]):
            raise KeyError("Specify galaxy, observatory, and band.")
        try:
            self._header[galaxy_name][observatory][band] = updated_header
        except KeyError:
            raise KeyError("Invalid galaxy/observatory/band specified")
        self._invalidate_last_catalog()

        
    # merging / append instance
    def append(self, other):
        """
        Append data from another GalaxyImageSet instance to this instance.
        This modifies the current instance.
        
        Args:
            other (GalaxyImageSet): Another GalaxyImageSet instance to append from
        """
        if not isinstance(other, GalaxyImageSet):
            raise TypeError("Can only append another GalaxyImageSet instance")

        collisions = {}
        for galaxy_name, observatories in other._data.items():
            for observatory, bands in observatories.items():
                for band in bands:
                    if band not in self._data.get(galaxy_name, {}).get(observatory, {}):
                        continue
                    key = (galaxy_name, observatory, band)
                    existing_path = (
                        self._files.get(galaxy_name, {})
                        .get(observatory, {})
                        .get(band, f"<in-memory:{'/'.join(key)}:existing>")
                    )
                    new_path = (
                        other._files.get(galaxy_name, {})
                        .get(observatory, {})
                        .get(band, f"<in-memory:{'/'.join(key)}:new>")
                    )
                    collisions[key] = (existing_path, new_path)
        if collisions:
            raise DuplicateImageError(collisions)
        for galaxy_name, binning in other._voronoi_tree().items():
            existing = self._voronoi_tree().get(galaxy_name)
            if existing is not None and not np.array_equal(existing.bin_map, binning.bin_map):
                raise ValueError(
                    f"Galaxy '{galaxy_name}' has different Voronoi bins in the two image sets."
                )
        
        # Merge data
        for galaxy_name, observatories in other._data.items():
            if galaxy_name not in self._data:
                self._data[galaxy_name] = {}
            
            for observatory, bands in observatories.items():
                if observatory not in self._data[galaxy_name]:
                    self._data[galaxy_name][observatory] = {}
                
                for band, image_data in bands.items():
                    self._data[galaxy_name][observatory][band] = image_data
        
        # Merge headers
        for galaxy_name, observatories in other._header.items():
            if galaxy_name not in self._header:
                self._header[galaxy_name] = {}
            
            for observatory, bands in observatories.items():
                if observatory not in self._header[galaxy_name]:
                    self._header[galaxy_name][observatory] = {}
                
                for band, header_data in bands.items():
                    self._header[galaxy_name][observatory][band] = header_data
        
        # Merge error data
        for galaxy_name, observatories in other._error.items():
            if galaxy_name not in self._error:
                self._error[galaxy_name] = {}
            
            for observatory, bands in observatories.items():
                if observatory not in self._error[galaxy_name]:
                    self._error[galaxy_name][observatory] = {}
                
                for band, error_data in bands.items():
                    self._error[galaxy_name][observatory][band] = error_data

        # Preserve whether error maps came from files or were estimated.
        error_sources = self._error_sources()
        for galaxy_name, observatories in getattr(other, "_error_source", {}).items():
            if galaxy_name not in error_sources:
                error_sources[galaxy_name] = {}
            for observatory, bands in observatories.items():
                if observatory not in error_sources[galaxy_name]:
                    error_sources[galaxy_name][observatory] = {}
                error_sources[galaxy_name][observatory].update(bands)
        
        # Merge PSF data
        for galaxy_name, observatories in other._psf.items():
            if galaxy_name not in self._psf:
                self._psf[galaxy_name] = {}
            
            for observatory, bands in observatories.items():
                if observatory not in self._psf[galaxy_name]:
                    self._psf[galaxy_name][observatory] = {}
                
                for band, psf_data in bands.items():
                    self._psf[galaxy_name][observatory][band] = psf_data

        # Safe PSF models and kernels are immutable analysis state. Preserve
        # them when independently loaded image sets are combined.
        for attribute in (
            "_safe_psf_models",
            "_psf_match",
            "_psf_ensembles",
            "_product_metadata",
            "_noise_correlation",
            "_wavelength_maps",
            "_voronoi_pixel_errors",
        ):
            destination = getattr(self, attribute, None)
            if destination is None:
                destination = {}
                setattr(self, attribute, destination)
            for galaxy_name, observatories in getattr(other, attribute, {}).items():
                for observatory, bands in observatories.items():
                    destination.setdefault(galaxy_name, {}).setdefault(observatory, {}).update(bands)
        self._voronoi_tree().update(other._voronoi_tree())
        if not hasattr(self, "_safe_psf_failures"):
            self._safe_psf_failures = {}
        self._safe_psf_failures.update(getattr(other, "_safe_psf_failures", {}))
        
        # Merge cutout_shape data
        for galaxy_name, observatories in other._cutout_shape.items():
            if galaxy_name not in self._cutout_shape:
                self._cutout_shape[galaxy_name] = {}
            
            for observatory, bands in observatories.items():
                if observatory not in self._cutout_shape[galaxy_name]:
                    self._cutout_shape[galaxy_name][observatory] = {}
                
                for band, cutout_data in bands.items():
                    self._cutout_shape[galaxy_name][observatory][band] = cutout_data
        
        # Merge files data (nested dict structure)
        for galaxy_name, observatories in other._files.items():
            if galaxy_name not in self._files:
                self._files[galaxy_name] = {}
            
            for observatory, bands in observatories.items():
                if observatory not in self._files[galaxy_name]:
                    self._files[galaxy_name][observatory] = {}
                
                for band, filepath in bands.items():
                    self._files[galaxy_name][observatory][band] = filepath
        
        # Merge obs data
        for galaxy_name, obs_data in other._obs.items():
            if galaxy_name not in self._obs:
                self._obs[galaxy_name] = obs_data
            else:
                # If both have obs data for the same galaxy, merge them
                if isinstance(self._obs[galaxy_name], dict) and isinstance(obs_data, dict):
                    self._obs[galaxy_name].update(obs_data)
                else:
                    self._obs[galaxy_name] = obs_data
        self._invalidate_last_catalog()


    def merge(self, other):
        """
        Create a new GalaxyImageSet instance containing data from both instances.
        This does not modify either original instance.
        
        Args:
            other (GalaxyImageSet): Another GalaxyImageSet instance to merge with
            
        Returns:
            GalaxyImageSet: A new instance containing merged data
        """
        if not isinstance(other, GalaxyImageSet):
            raise TypeError("Can only merge with another GalaxyImageSet instance")
        
        # Create new instance
        merged = GalaxyImageSet(
            auto_ensure_filters=self.auto_ensure_filters,
            unknown_policy=self.unknown_policy,
            filter_config=self.filter_config,
        )
        
        # First append self to the new instance
        merged.append(self)
        
        # Then append other to the new instance
        merged.append(other)
        
        return merged
    

    @property
    def files(self):
        """Read Only: Path of Files"""
        return self._files

    @property
    def product_metadata(self):
        """Read-only per-image data-product identity and PSF capabilities."""
        if not hasattr(self, "_product_metadata"):
            self._product_metadata = {}
        return self._product_metadata

    def _noise_correlation_tree(self):
        """Return the noise-correlation tree, initializing legacy unpickled instances."""
        if not hasattr(self, "_noise_correlation"):
            self._noise_correlation = {}
        return self._noise_correlation

    def has_noise_correlation(self, galaxy_name, observatory, band):
        """Whether a pixel noise correlation is stored for this band."""
        return band in self._noise_correlation_tree().get(galaxy_name, {}).get(observatory, {})

    def get_noise_correlation(self, galaxy_name, observatory, band):
        """Stored :class:`~Spec7DT.noise.NoiseCorrelation`, or white noise when none is stored."""
        stored = self._noise_correlation_tree().get(galaxy_name, {}).get(observatory, {}).get(band)
        if stored is not None:
            return stored
        from ..noise.correlation import NoiseCorrelation

        return NoiseCorrelation.white()

    def set_noise_correlation(self, galaxy_name, observatory, band, noise_correlation):
        """Store the pixel noise correlation (a NoiseCorrelation or a centred rho map)."""
        if not all([galaxy_name, observatory, band]):
            raise KeyError("Specify galaxy, observatory, and band.")
        from ..noise.correlation import NoiseCorrelation

        if not isinstance(noise_correlation, NoiseCorrelation):
            noise_correlation = NoiseCorrelation.from_map(noise_correlation, "user")
        self._noise_correlation_tree().setdefault(galaxy_name, {}).setdefault(observatory, {})[
            band
        ] = noise_correlation
        self._invalidate_last_catalog()

    def _wavelength_map_tree(self):
        """Binned effective-wavelength maps (0.18, 14a), also for legacy unpickled instances."""
        if not hasattr(self, "_wavelength_maps"):
            self._wavelength_maps = {}
        return self._wavelength_maps

    def get_wavelength_maps(self, galaxy_name, observatory, band):
        """The band's :class:`~Spec7DT.utils.effective_wavelength.BinnedWavelengthMaps`, or ``None``."""
        return self._wavelength_map_tree().get(galaxy_name, {}).get(observatory, {}).get(band)

    def set_wavelength_maps(self, galaxy_name, observatory, band, maps):
        """Store (or with ``None`` remove) the band's binned effective-wavelength maps."""
        if not all([galaxy_name, observatory, band]):
            raise KeyError("Specify galaxy, observatory, and band.")
        bands = self._wavelength_map_tree().setdefault(galaxy_name, {}).setdefault(observatory, {})
        if maps is None:
            bands.pop(band, None)
        else:
            bands[band] = maps
        self._invalidate_last_catalog()

    def _voronoi_tree(self):
        """Voronoi bins per galaxy (0.19), also for legacy unpickled instances."""
        if not hasattr(self, "_voronoi_binning"):
            self._voronoi_binning = {}
        return self._voronoi_binning

    def has_voronoi_binning(self, galaxy_name):
        """Whether the galaxy's images are ``(1, n_bins)`` Voronoi bin values."""
        return galaxy_name in self._voronoi_tree()

    def get_voronoi_binning(self, galaxy_name):
        """The galaxy's :class:`~Spec7DT.division.VoronoiBinResult`, or ``None``."""
        return self._voronoi_tree().get(galaxy_name)

    def set_voronoi_binning(self, galaxy_name, result):
        """Store (or with ``None`` remove) the Voronoi bins of a galaxy."""
        if not galaxy_name:
            raise KeyError("Specify a galaxy.")
        if result is None:
            self._voronoi_tree().pop(galaxy_name, None)
            getattr(self, "_voronoi_pixel_errors", {}).pop(galaxy_name, None)
        else:
            self._voronoi_tree()[galaxy_name] = result
        self._invalidate_last_catalog()

    def get_voronoi_pixel_error(self, galaxy_name, observatory, band):
        """Statistical error map before the Voronoi binning (NaN outside bins), or ``None``."""
        tree = getattr(self, "_voronoi_pixel_errors", {})
        return tree.get(galaxy_name, {}).get(observatory, {}).get(band)

    def set_voronoi_pixel_error(self, galaxy_name, observatory, band, error):
        """Keep the 2-D error map of a band, for correlated errors of sums of bins."""
        if not all([galaxy_name, observatory, band]):
            raise KeyError("Specify galaxy, observatory, and band.")
        if not hasattr(self, "_voronoi_pixel_errors"):
            self._voronoi_pixel_errors = {}
        self._voronoi_pixel_errors.setdefault(galaxy_name, {}).setdefault(observatory, {})[
            band
        ] = np.asarray(error, dtype=np.float32)
        self._invalidate_last_catalog()

    @property
    def pipeline_output_dirs(self):
        """Read-only mapping of galaxies to the latest checkpoint run directories."""
        return dict(getattr(self, "_pipeline_output_dirs", {}))
    
    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value_tuple):
        galaxy, observatory, band, image_data = value_tuple
        try:
            self._data[galaxy][observatory][band] = image_data
        except KeyError:
            raise KeyError("Invalid galaxy/observatory/band for setting image data.")
        self._invalidate_last_catalog()
        
    @property
    def header(self):
        return self._header

    @header.setter
    def header(self, value_tuple):
        galaxy, observatory, band, header_data = value_tuple
        try:
            self._header[galaxy][observatory][band] = header_data
        except KeyError:
            raise KeyError("Invalid galaxy/observatory/band for setting image data.")
        self._invalidate_last_catalog()
        
    @property
    def error(self):
        return self._error

    @error.setter
    def error(self, value_tuple):
        galaxy, observatory, band, image_data = value_tuple
        try:
            self._error[galaxy][observatory][band] = image_data
        except KeyError:
            raise KeyError("Invalid galaxy/observatory/band for setting image data.")
        self._error_sources().setdefault(galaxy, {}).setdefault(observatory, {})[
            band
        ] = "provided"
        self._invalidate_last_catalog()

    @property
    def error_source(self):
        """Read-only nested mapping describing the origin of each error map."""
        return self._error_sources()

    @property
    def psf(self):
        return self._psf

    @property
    def psf_match(self):
        """Read-only safe PSF model, target, kernel, and QC tree."""
        if not hasattr(self, "_psf_match"):
            self._psf_match = {}
        return self._psf_match
    
    @psf.setter
    def psf(self, value_tuple):
        if not isinstance(value_tuple, tuple):
            raise TypeError("psf.setter expects a tuple.")
        
        if len(value_tuple) == 4:
            galaxy, observatory, band, new_val = value_tuple
            if galaxy not in self._psf:
                self._psf[galaxy] = {}
            if observatory not in self._psf[galaxy]:
                self._psf[galaxy][observatory] = {}
            self._psf[galaxy][observatory][band] = new_val

        elif len(value_tuple) == 3:
            galaxy, val_name, new_val = value_tuple
            if galaxy not in self._psf:
                self._psf[galaxy] = {}
            self._psf[galaxy][val_name] = new_val

        else:
            raise ValueError("value_tuple must be length 3 or 4.")

    @property
    def cutout_shape(self):
        return self._cutout_shape

    @cutout_shape.setter
    def cutout_shape(self, value_tuple):
        if not hasattr(value_tuple, '__iter__'):
            raise TypeError("cutout_shape setter expects an iterable (tuple or list)")
        if len(value_tuple) != 4:
            raise ValueError("cutout_shape setter expects length-4 tuple: (galaxy, observatory, band, box_shape)")

        galaxy, observatory, band, box_shape = value_tuple

        if not (isinstance(box_shape, (list, tuple))):
            raise ValueError("box_shape must be tuple/list")

        if galaxy not in self._cutout_shape:
            self._cutout_shape[galaxy] = {}
        if observatory not in self._cutout_shape[galaxy]:
            self._cutout_shape[galaxy][observatory] = {}

        self._cutout_shape[galaxy][observatory][band] = box_shape

    def summary(self):
        """Print summary of galaxies and available bands using rich."""
        console = Console()

        for galaxy, observatories in self._data.items():
            gal_name = ", ".join(sorted(galaxy)) if isinstance(galaxy, list) else str(galaxy)

            tree = Tree(f"[bold deep_sky_blue2]Galaxy: {gal_name}[/bold deep_sky_blue2]")

            for obs, bands in observatories.items():
                obs_name = ", ".join(sorted(obs)) if isinstance(obs, list) else str(obs)
                band_list = ", ".join(sorted(bands.keys()))

                obs_node = tree.add(f"[bold dark_turquoise]Observatory: {obs_name}[/bold dark_turquoise]")
                obs_node.add(f"[cornflower_blue]Bands:[/cornflower_blue] {band_list}")

            console.print(tree)
            console.print()

    def ensure_filters(self, allow_svo=None, cache=None, cache_dir=None, warn=None, unknown_policy=None):
        """Preload filter curves required by the images in this set."""
        options = self.filter_config.copy()
        if allow_svo is not None:
            options["allow_svo"] = allow_svo
        if cache is not None:
            options["cache"] = cache
        if cache_dir is not None:
            options["cache_dir"] = cache_dir
        if warn is not None:
            options["warn"] = warn
        options["unknown_policy"] = unknown_policy or self.unknown_policy

        return self.filter_inst.ensure_filters_for_image_set(
            self,
            **options,
        )
                
    # ==== Plotting Properties ====
    def plot_image(self, value_tuple):
        if not hasattr(value_tuple, '__iter__'):
            raise TypeError("plot_image expects an iterable (tuple or list)")
        if len(value_tuple) != 3:
            raise ValueError("plot_image expects length-3 tuple: (galaxy, observatory, band)")
        
        galaxy, observatory, band = value_tuple
        try:
            fig, ax = DrawGalaxy.single_galaxy(self, galaxy, observatory, band)
            return fig, ax
        except KeyError:
            raise KeyError("Invalid galaxy/observatory/band for plotting image data.")

    def plot_sed(
        self,
        galaxy="*",
        *,
        row="total",
        galaxy_metadata=None,
        metadata_config=None,
        invalid_values=(99.0, -99.0),
    ):
        """Plot total or single-pixel SEDs from the latest pipeline catalog."""
        catalog_frame = self._require_last_catalog()
        return DrawGalaxy.plot_sed(
            self,
            catalog_frame,
            galaxy=galaxy,
            row=row,
            galaxy_metadata=galaxy_metadata,
            metadata_config=metadata_config,
            invalid_values=invalid_values,
        )

    def sed_drill(
        self,
        galaxy,
        *,
        strict_wcs=True,
        invalid_values=(99.0, -99.0),
    ):
        """Create a single-galaxy interactive SED drilling data session.

        The returned session is widget-independent; use the optional notebook
        frontend in ``test/sed_drill.py`` or any custom viewer to render it.
        """
        from ..sed_drill import SedDrillSession

        return SedDrillSession.from_image_set(
            self,
            galaxy,
            strict_wcs=strict_wcs,
            invalid_values=invalid_values,
        )

    def write_catalog(
        self,
        output_path,
        *,
        format=None,
        include_total=False,
        galaxy_metadata=None,
        metadata_config=None,
        invalid_values=(99.0, -99.0),
        include_drill_metadata=False,
        overwrite=False,
        incomplete_total_sigma=1.0,
    ):
        """Write the latest pipeline catalog as per-galaxy FITS/ASCII tables.

        With ``include_drill_metadata=True``, FITS files receive drilling
        metadata extensions and ASCII files receive per-galaxy JSON sidecars.
        With ``include_total=True``, a band's Total is set invalid when the light
        missing in its own invalid rows exceeds ``incomplete_total_sigma`` Total
        errors (0.18.1; ``None`` keeps every Total, see ``add_total_flux_rows``).
        """
        catalog_frame = self._require_last_catalog()
        return write_image_set_catalog(
            self,
            catalog_frame,
            output_path,
            format=format,
            include_total=include_total,
            galaxy_metadata=galaxy_metadata,
            metadata_config=metadata_config,
            invalid_values=invalid_values,
            include_drill_metadata=include_drill_metadata,
            overwrite=overwrite,
            incomplete_total_sigma=incomplete_total_sigma,
        )

    def write_white_image(
        self,
        output_path,
        *,
        galaxy,
        bands=None,
        overwrite=False,
    ):
        """Write an inverse-variance weighted image on the final pipeline grid."""
        self._require_last_catalog()
        return write_white_image(
            self,
            output_path,
            galaxy=galaxy,
            bands=bands,
            overwrite=overwrite,
        )
        

# 7DT filter names (bundled curves: reference/filter_curves/7DT.<band>.dat). Used to parse band
# names even when a curve cannot be loaded.
_7DT_BANDS = frozenset(
    {f"m{wl}" for wl in range(400, 900, 25)}
    | {"m386", "m438", "m483", "m512", "m534", "m561", "m586", "m615", "m640", "m661"}
    | {"m375w", "m425w", "m466w", "m692w", "m710w", "m769w", "m832w"}
    | {"u", "g", "r", "i", "z"}
)


class Parsers:
    _KNOWN_BANDS_BY_OBSERVATORY = {
        "7DT": set(_7DT_BANDS),
        "GALEX": {"FUV", "NUV"},
        "SDSS": {"u", "g", "r", "i", "z"},
        "PACS": {"blue", "green", "red"},
        "SPIRE": {"PSW", "PMW", "PLW"},
        "WISE": {"W1", "W2", "W3", "W4", "w1", "w2", "w3", "w4"},
        "UKIRT": {"Y", "J", "H", "K"},
    }
    _HEADER_OBSERVATORY_KEYS = ("INSTRUME", "INSTRUMENT", "TELESCOP", "OBSERVAT", "FACILITY", "OBS")
    _HEADER_BAND_KEYS = ("FILTER", "FILTER1", "FILTER2", "FILTERID", "BAND", "BANDPASS")

    def __init__(self):
        pass

    @staticmethod
    def _split_tokens(value):
        if value is None:
            return []
        pattern = "|".join(map(re.escape, ['-', ' ', '_', '.', '/', ':']))
        return [token for token in re.split(pattern, str(value).strip()) if token]

    @staticmethod
    def _header_values(header, keys):
        if header is None:
            return []

        values = []
        for key in keys:
            try:
                value = header.get(key)
            except AttributeError:
                value = header[key] if key in header else None
            if value is None:
                continue
            value = str(value).strip()
            if value and value.upper() not in {"NONE", "UNKNOWN", "N/A", "NULL"}:
                values.append(value)
        return values

    @classmethod
    def _known_observatory_from_value(cls, value):
        candidates = [str(value).strip()] + cls._split_tokens(value)
        for candidate in candidates:
            candidate = Observatories.normalize_name(candidate)
            for obs in Observatories.get_observatories():
                if candidate.lower() == obs.lower():
                    return obs
        return None

    @classmethod
    def _known_band_from_value(cls, value, filter_inst, observatory=None):
        candidates = [str(value).strip()] + cls._split_tokens(value)
        known_bands = list(filter_inst.get_all_filters())
        if observatory in cls._KNOWN_BANDS_BY_OBSERVATORY:
            known_bands.extend(cls._KNOWN_BANDS_BY_OBSERVATORY[observatory])

        for candidate in candidates:
            for band in known_bands:
                if candidate.lower() == str(band).lower():
                    return band
        return None

    @classmethod
    def _observatory_name_parser(cls, file_name, header=None, best_effort=False):
        """Parse observatory names from a given string or list."""
        if not isinstance(file_name, str):
            raise ValueError("file_name must be a string")
        parts = cls._split_tokens(file_name)
        for part in parts:
            known = cls._known_observatory_from_value(part)
            if known is not None:
                return known

        header_values = cls._header_values(header, cls._HEADER_OBSERVATORY_KEYS)
        for value in header_values:
            known = cls._known_observatory_from_value(value)
            if known is not None:
                return known
        if best_effort and header_values:
            return header_values[0]
        if best_effort and len(parts) >= 3:
            return parts[-2]
        return None
    
    @staticmethod
    def _galaxy_name_parser(file_name):
        """Parse galaxy names from a given string or list."""
        if not isinstance(file_name, str):
            raise ValueError("file_name must be a string")
        for galaxy_category in ['NGC', 'IC', 'M']:
            pattern = "|".join(map(re.escape, ['-', ' ', '_', '.']))
            match = [g for g in re.split(pattern, file_name) if galaxy_category in g]
            if match:
                return match[0]
        return None
    
    @classmethod
    def _band_name_parser(cls, file_name, filter_inst, header=None, observatory=None, best_effort=False):
        """Parse band names from a given string or list."""
        if not isinstance(file_name, str):
            raise ValueError("file_name must be a string")

        parts = cls._split_tokens(file_name)
        
        for band in filter_inst.get_all_filters():
            if any(str(band).lower() == part.lower() for part in parts):
                return band

        observatory = observatory or cls._observatory_name_parser(file_name)
        for band in cls._KNOWN_BANDS_BY_OBSERVATORY.get(observatory, set()):
            if any(str(band).lower() == part.lower() for part in parts):
                return band

        header_values = cls._header_values(header, cls._HEADER_BAND_KEYS)
        for value in header_values:
            known = cls._known_band_from_value(value, filter_inst, observatory=observatory)
            if known is not None:
                return known
        if best_effort and header_values:
            return header_values[0]
        if best_effort and len(parts) >= 2:
            return parts[-1]
        return None
    

# How execute_pipeline() estimates a missing error map (reduction/background.py).
_ERROR_ESTIMATE_METHOD = (
    "the local sky RMS (photutils Background2D with 3-sigma clipping; sources are masked "
    "in the default 'auto' mode; a global 3-sigma-clipped RMS if the local model fails) "
    "plus the source Poisson term when a gain is known (see BackgroundConfig.error_mode "
    "and ErrorModelConfig)"
)
# What such an estimate lacks (0.18, form 2 item 6).
_ERROR_ESTIMATE_LIMIT = (
    "Unlike a product error map, the estimate has no 1/weight term, so it does not "
    "follow depth changes between pixels (e.g. at coadd edges or between dithers)"
)
# File stems ending with these suffixes are companions of an image, not images.
_AUXILIARY_IMAGE_SUFFIXES = ("_err", "_flags", "_noisecor")


def _is_auxiliary_image(path):
    return Path(path).stem.endswith(_AUXILIARY_IMAGE_SUFFIXES)


def _is_cube_error(exc):
    return isinstance(exc, ValueError) and "3-D image cube detected" in str(exc)


def _alert_skipped_cube(path):
    emit_alert(
        f"skipped 3-D cube {path}: load it with ImageQuery.querySpherexCube() and combine "
        "the image sets with GalaxyImageSet.append()",
        context=str(path),
        dedupe_key=("image_query.cube", str(path)),
    )


class ImageQuery():
    def __init__(self):
        pass    
                
    def queryImages(self, dir, galaxy_name=None, band=None, window=None,
                    noise_correlation_files=None):
        """
        Query images from a directory based on galaxy names and bands.
        Returns a GalaxyImageSet object containing the queried images.
        ``window`` (opt-in) reads only a sky window; see :mod:`Spec7DT.utils.window`.
        ``noise_correlation_files`` maps images to ACF/rho files
        (:class:`Spec7DT.noise.supply.NoiseCorrelationFiles`).
        """
        from ..noise.supply import NoiseCorrelationFiles

        correlation_files = NoiseCorrelationFiles(noise_correlation_files)
        image_set = GalaxyImageSet()
        dir_path = Path(dir).parent
        file_pattern = Path(dir).name if Path(dir).name.endswith('.fits') else "*.fits"
        
        if not dir_path.is_dir():
            raise NotADirectoryError(f"{dir} is not a valid directory")

        if isinstance(galaxy_name, str):
            galaxy_name = [galaxy_name]
        if isinstance(band, str):
            band = [band]

        collisions = {}
        for fits_file in sorted(dir_path.glob(file_pattern)):
            if _is_auxiliary_image(fits_file):
                continue
            try:
                image_set.add_image(
                    fits_file, window=window, noise_correlation_files=correlation_files
                )
            except DuplicateImageError as exc:
                for key, paths in exc.collisions.items():
                    collisions.setdefault(key, set()).update(paths)
            except Exception as e:
                if _is_cube_error(e):
                    _alert_skipped_cube(fits_file)
                    continue
                emit_alert(
                    f"Could not process FITS input: {e}",
                    context=str(fits_file),
                    dedupe_key=f"image_query.{type(e).__name__}.{e}",
                )
        if collisions:
            raise DuplicateImageError(collisions)
        correlation_files.report_unused()

        return image_set

    @classmethod
    def querySpherexCube(
        cls,
        filepath,
        galaxy_name=None,
        channels=None,
        *,
        response_root=None,
        strict_version=True,
        drop_flagged_planes=True,
        psf_mismatch_policy="keep",
        mask_partial_rejection=False,
        apply_errscale=True,
        mask_negative_holes=True,
        psf_wing_model=False,
    ):
        """Load one or more glob-matched SPHEREx cubes as 2-D bands.

        ``drop_flagged_planes``, ``psf_mismatch_policy``,
        ``mask_partial_rejection``, ``apply_errscale``,
        ``mask_negative_holes`` and ``psf_wing_model`` (0.18, opt-in) apply only
        to PSF-homogenized (``PSFMODE='CUBE-COMMON'``) cubes; see
        :meth:`SpherexMosaicImporter.load`.
        """
        from .spherex_cube import SpherexMosaicImporter

        literal_path = Path(filepath).expanduser()
        if literal_path.is_file():
            matched_paths = [literal_path]
        else:
            pattern = str(literal_path)
            matched_paths = [
                Path(path)
                for path in sorted(glob(pattern, recursive=True))
                if Path(path).is_file()
            ]
        if not matched_paths:
            raise FileNotFoundError(
                f"No SPHEREx mosaic matches input pattern: {filepath}"
            )
        if galaxy_name is not None and len(matched_paths) != 1:
            raise ValueError(
                "galaxy_name can only override a single SPHEREx cube; "
                "omit it when loading a glob pattern with multiple matches"
            )

        importer = SpherexMosaicImporter(
            response_root=response_root,
            strict_version=strict_version,
        )
        image_set = GalaxyImageSet(auto_ensure_filters=False)
        dropped_planes = None
        for path in matched_paths:
            loaded = importer.load(
                path,
                galaxy_name=galaxy_name,
                channels=channels,
                drop_flagged_planes=drop_flagged_planes,
                psf_mismatch_policy=psf_mismatch_policy,
                mask_partial_rejection=mask_partial_rejection,
                apply_errscale=apply_errscale,
                mask_negative_holes=mask_negative_holes,
                psf_wing_model=psf_wing_model,
            )
            loaded_dropped = getattr(loaded, "_spherex_dropped_planes", None)
            if loaded_dropped is not None:
                dropped_planes = {} if dropped_planes is None else dropped_planes
                for galaxy, items in loaded_dropped.items():
                    dropped_planes.setdefault(galaxy, []).extend(items)
            image_set.append(loaded)
        if dropped_planes is not None:
            image_set._spherex_dropped_planes = dropped_planes
        return image_set

    @classmethod
    def queryAllImages(cls, dir, window=None, noise_correlation_files=None):
        """Load every image matching the glob ``dir`` (``_err``/``_flags`` companions skipped).

        ``window`` (opt-in, 0.18) reads only a sky window plus a 2' margin, e.g.
        ``window=ImageQuery.querySpherexCube(...)`` to cut 7DT frames to the cube's field.

        ``noise_correlation_files`` (0.18) maps images to ACF or rho FITS files,
        e.g. ``{"NGC3627-7DT-m500": "m500_coadd_acf.fits"}``; see
        :class:`Spec7DT.noise.supply.NoiseCorrelationFiles`. A file is used
        only when the image has no NOISECOR HDU (flux or ``_err`` file).
        """
        from ..noise.supply import NoiseCorrelationFiles

        correlation_files = NoiseCorrelationFiles(noise_correlation_files)
        image_set = GalaxyImageSet()
        
        if not isinstance(dir, str):
            dir = str(dir)
        
        collisions = {}
        for file in sorted(glob(dir)):
            if _is_auxiliary_image(file):
                continue
            try:
                image_set.add_image(
                    file, window=window, noise_correlation_files=correlation_files
                )
            except DuplicateImageError as exc:
                for key, paths in exc.collisions.items():
                    collisions.setdefault(key, set()).update(paths)
            except ValueError as exc:
                if not _is_cube_error(exc):
                    raise
                _alert_skipped_cube(file)
        if collisions:
            raise DuplicateImageError(collisions)
        correlation_files.report_unused()

        return image_set
