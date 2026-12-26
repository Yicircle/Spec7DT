from __future__ import annotations

import os
import tempfile
import re
import shlex
import shutil
import subprocess
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any, Union
from uuid import uuid4

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.nddata.utils import NoOverlapError, PartialOverlapError
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from ..utils.utility import useful_functions
from ..utils.reporting import emit_alert, emit_detail


@dataclass(frozen=True)
class _ImageTarget:
    galaxy: str
    observatory: str
    band: str
    data: Any
    header: fits.Header
    error: Any
    source_path: Path


@dataclass(frozen=True)
class _StagedTarget:
    target: _ImageTarget
    image_path: Path
    error_path: Path | None
    # 0/1 map of valid input pixels, staged only when some pixel is invalid (0.18, P3).
    validity_path: Path | None = None


@dataclass(frozen=True)
class _OutputGrid:
    header: fits.Header
    note: str
    resampled_products: tuple


@dataclass(frozen=True)
class _RegisteredTarget:
    target: _ImageTarget
    data: np.ndarray
    header: fits.Header
    error: np.ndarray | None


class Register:
    _WCS_KEY_PATTERNS = tuple(
        re.compile(pattern)
        for pattern in (
            # FITS-WCS core keywords, including alternate WCS suffixes A-Z.
            r"^(?:WCSAXES|CRPIX\d+|CDELT\d+|CUNIT\d+|CTYPE\d+|CRVAL\d+|CROTA\d+|"
            r"CD\d+_\d+|PC\d+_\d+|PV\d+_\d+|PS\d+_\d+|RADESYS|RADECSYS|"
            r"EQUINOX|LONPOLE|LATPOLE|WCSNAME)[A-Z]?$",
            # Deprecated projection parameters used by older FITS writers.
            r"^PROJP\d+[A-Z]?$",
            # SIP polynomial distortion keywords.
            r"^(?:A|B|AP|BP)_(?:ORDER|\d+_\d+)[A-Z]?$",
            # Distortion lookup-table descriptors and their parameter records.
            r"^(?:CPDIS|CQDIS|D2IMDIS|DET2IM|CPERR|CQERR|D2IMERR)\d+[A-Z]?$",
            r"^(?:DP|DQ|D2IM)\d+(?:[A-Z]|\..+)?$",
        )
    )
    _WCS_ROUNDTRIP_TOLERANCE_PIXELS = 1.0e-4

    @classmethod
    def register_image_set(cls, image_set, reporter=None, work_dir=None) -> dict[str, Path]:
        """Register every image currently stored in a ``GalaxyImageSet``.

        Each invocation uses an isolated workspace and invokes SWarp exactly once
        per galaxy. Existing files in sibling or legacy SWarp directories are never
        scanned, selected, renamed, or deleted. The workspace is
        ``<work_dir>/SWarp/runs/<run>/<galaxy>``; without ``work_dir`` it is created
        under the system temporary directory (``$TMPDIR``), so input folders are
        never written to. Spec7DT <= 0.17 used the first input image's folder.
        A relative ``work_dir`` is taken from the current directory (0.18.2).

        Returns
        -------
        dict[str, pathlib.Path]
            Retained audit directory for each galaxy. Successful runs retain only
            the input manifest and SWarp log; failed runs retain the full workspace.
        """
        targets_by_galaxy = cls._collect_targets(image_set)
        if not targets_by_galaxy:
            raise ValueError("Cannot run SWarp registration on an empty GalaxyImageSet")

        run_id = cls._new_run_id()
        run_directories: dict[str, Path] = {}

        for galaxy, targets in targets_by_galaxy.items():
            if reporter is not None:
                reporter.set_target(
                    f"{galaxy} (SWarp: {len(targets)} images)"
                )
            run_dir = cls._create_run_directory(
                targets[0].source_path, run_id, galaxy, work_dir=work_dir
            )
            run_directories[galaxy] = run_dir
            input_dir = run_dir / "inputs"
            resample_dir = run_dir / "resampled"
            manifest_path = run_dir / f"{cls._safe_component(galaxy)}.list"
            log_path = run_dir / "swarp.log"

            input_dir.mkdir()
            resample_dir.mkdir()

            head_path = run_dir / "coadd.head"
            try:
                grid = cls._output_grid(image_set, targets)
                if grid is not None:
                    # SWarp takes the output grid from <output stem>.head (0.18, P4).
                    grid.header.totextfile(head_path, endcard=True, overwrite=False)
                    emit_detail(f"SWarp output grid for {galaxy}: {grid.note}")
                staged_targets = cls._stage_targets(targets, input_dir)
                cls._write_manifest(staged_targets, manifest_path, run_dir)
                cls.swarp(
                    input_list=manifest_path,
                    output=run_dir / "coadd.fits",
                    dump_dir=run_dir,
                    resample_dir=resample_dir,
                    log_file=log_path,
                )
                registered_targets = cls._load_registered_targets(
                    staged_targets,
                    resample_dir,
                    log_path,
                )
                cls._apply_registered_targets(
                    image_set,
                    registered_targets,
                    reporter=reporter,
                    expected_resampled=() if grid is None else grid.resampled_products,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"SWarp registration failed for {galaxy}. "
                    f"Workspace retained at {run_dir}: {exc}"
                ) from exc
            else:
                cls._cleanup_successful_run(
                    run_dir, manifest_path, log_path, head_path if grid is not None else None
                )
                emit_detail(f"SWarp manifest and log for {galaxy} kept in {run_dir}")

        return run_directories

    @classmethod
    def _collect_targets(cls, image_set) -> dict[str, list[_ImageTarget]]:
        data_tree = getattr(image_set, "data", None)
        header_tree = getattr(image_set, "header", None)
        file_tree = getattr(image_set, "files", None)
        error_tree = getattr(image_set, "error", {})

        if not isinstance(data_tree, dict):
            raise TypeError("image_set.data must be a nested dictionary")
        if not isinstance(header_tree, dict):
            raise TypeError("image_set.header must be a nested dictionary")
        if not isinstance(file_tree, dict):
            raise TypeError("image_set.files must be a nested dictionary")

        targets_by_galaxy: dict[str, list[_ImageTarget]] = {}
        for galaxy, observatories in data_tree.items():
            for observatory, bands in observatories.items():
                for band, data in bands.items():
                    try:
                        header = header_tree[galaxy][observatory][band]
                        source_path = Path(file_tree[galaxy][observatory][band])
                    except KeyError as exc:
                        raise ValueError(
                            "GalaxyImageSet data, header, and file mappings are out of sync "
                            f"at {galaxy}/{observatory}/{band}"
                        ) from exc

                    try:
                        error = error_tree[galaxy][observatory][band]
                    except (KeyError, TypeError):
                        error = None

                    targets_by_galaxy.setdefault(galaxy, []).append(
                        _ImageTarget(
                            galaxy=galaxy,
                            observatory=observatory,
                            band=band,
                            data=data,
                            header=header,
                            error=error,
                            source_path=source_path,
                        )
                    )

        return targets_by_galaxy

    # Images coarser than the cube by more than this fraction set the output grid.
    _COARSER_TOLERANCE = 0.01

    @staticmethod
    def _pixel_scale_arcsec(header) -> float:
        scales = proj_plane_pixel_scales(WCS(header, relax=True).celestial)
        return float(np.mean(np.abs(scales)) * 3600.0)

    @classmethod
    def _same_grid(cls, first: _ImageTarget, second: _ImageTarget) -> bool:
        if np.shape(first.data) != np.shape(second.data):
            return False
        try:
            ny, nx = np.shape(first.data)
            probe_x = np.array([0.0, nx - 1.0, 0.0, nx - 1.0])
            probe_y = np.array([0.0, 0.0, ny - 1.0, ny - 1.0])
            world = WCS(first.header, relax=True).celestial.pixel_to_world_values(probe_x, probe_y)
            x, y = WCS(second.header, relax=True).celestial.world_to_pixel_values(*world)
        except Exception:
            return False
        return bool(np.max(np.hypot(x - probe_x, y - probe_y)) < 1e-3)

    @classmethod
    def _output_grid(cls, image_set, targets: list[_ImageTarget]) -> _OutputGrid | None:
        """Output grid that SWarp must use (Spec7DT 0.18, P4), or ``None`` for SWarp's own.

        With a product that must keep its native grid (a PSF-homogenized SPHEREx
        cube, ``registration_check='unresampled'``) the output grid is that
        product's grid (WCS and size), so its planes are copied unchanged:

        - several cubes on different grids: the first cube's grid; the others are
          resampled (one alert per galaxy);
        - an image coarser than the cube (e.g. Herschel): the coarsest image's
          grid, and the cube planes are resampled (one alert per galaxy).

        Without such a product SWarp chooses the grid as before (all inputs,
        largest pixel scale).
        """
        products = [t for t in targets if cls._is_unresampled_product(image_set, t)]
        if not products:
            return None
        galaxy = targets[0].galaxy
        reference = products[0]
        others = [t for t in products[1:] if not cls._same_grid(reference, t)]
        resampled = {(t.galaxy, t.observatory, t.band) for t in others}
        try:
            reference_scale = cls._pixel_scale_arcsec(reference.header)
            coarser = []
            product_ids = {id(t) for t in products}
            for target in targets:
                if id(target) in product_ids:
                    continue
                scale = cls._pixel_scale_arcsec(target.header)
                if scale > reference_scale * (1.0 + cls._COARSER_TOLERANCE):
                    coarser.append((scale, target))
        except Exception as exc:
            raise ValueError(f"pixel scales of {galaxy} could not be read ({exc})") from exc
        if coarser:
            scale, grid_target = max(coarser, key=lambda item: item[0])
            resampled = {(t.galaxy, t.observatory, t.band) for t in products}
            emit_alert(
                f"{grid_target.observatory}/{grid_target.band} ({scale:.3g}\"/px) is coarser than "
                f"the {reference.observatory} cube ({reference_scale:.3g}\"/px), so the output "
                f"grid follows {grid_target.observatory}/{grid_target.band} and the "
                f"{len(products)} cube plane(s) are resampled. Their PSF metadata then no longer "
                "describes the registered images exactly",
                context=str(galaxy),
                dedupe_key=("registration-grid-coarser", str(galaxy)),
            )
            note = (
                f"locked to {grid_target.observatory}/{grid_target.band} "
                f"({scale:.4g}\"/px, coarser than the cube)"
            )
        else:
            grid_target = reference
            if others:
                emit_alert(
                    f"{len(others)} cube plane(s) are on another grid than "
                    f"{reference.observatory}/{reference.band}: "
                    f"{', '.join(f'{t.observatory}/{t.band}' for t in others[:5])}"
                    f"{' ...' if len(others) > 5 else ''}. The output grid follows the first "
                    "cube, so those planes are resampled and their PSF metadata no longer "
                    "describes the registered images exactly",
                    context=str(galaxy),
                    dedupe_key=("registration-grid-cubes", str(galaxy)),
                )
            note = (
                f"locked to the native grid of {reference.observatory}/{reference.band} "
                f"({reference_scale:.4g}\"/px)"
            )
        ny, nx = cls._validate_2d_shape(np.shape(grid_target.data), f"grid of {galaxy}")
        header = cls._canonical_celestial_header(grid_target.header, f"grid of {galaxy}")
        header["NAXIS"] = 2
        header["NAXIS1"] = int(nx)
        header["NAXIS2"] = int(ny)
        return _OutputGrid(
            header=header,
            note=f"{note}, {nx}x{ny} px",
            resampled_products=tuple(sorted(resampled)),
        )

    @staticmethod
    def _new_run_id() -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        return f"{timestamp}-{uuid4().hex[:8]}"

    @classmethod
    def _create_run_directory(
        cls, source_path: Path, run_id: str, galaxy: str, work_dir=None
    ) -> Path:
        root = Path(work_dir).expanduser() if work_dir is not None else Path(tempfile.gettempdir())
        # SWarp runs with the run folder as its working directory, so every path
        # handed to it must be absolute; a relative work_dir failed in 0.18.1.
        root = root.resolve()
        run_dir = (
            root
            / "SWarp"
            / "runs"
            / run_id
            / cls._safe_component(galaxy)
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir

    @staticmethod
    def _safe_component(value: Any) -> str:
        component = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
        return component or "unknown"

    @classmethod
    def _stage_targets(
        cls,
        targets: list[_ImageTarget],
        input_dir: Path,
    ) -> list[_StagedTarget]:
        staged_targets = []
        for index, target in enumerate(targets):
            source_stem = cls._safe_component(target.source_path.stem)
            observatory = cls._safe_component(target.observatory)
            band = cls._safe_component(target.band)
            # Short staged names: SWarp aborts on file names of 256 characters or more,
            # and source stems (e.g. SPHEREx cube names) can be ~90 characters long.
            del source_stem
            stage_stem = f"{index:04d}-{observatory}-{band}"
            image_path = input_dir / f"{stage_stem}.fits"

            image_data = np.asarray(target.data)
            fits.writeto(image_path, image_data, target.header, overwrite=False)

            error_path = None
            if target.error is not None:
                error_data = np.asarray(target.error)
                if error_data.shape != image_data.shape:
                    raise ValueError(
                        f"Error image shape {error_data.shape} does not match science image "
                        f"shape {image_data.shape} for "
                        f"{target.galaxy}/{target.observatory}/{target.band}"
                    )
                error_path = input_dir / f"{stage_stem}_err.fits"
                fits.writeto(error_path, error_data, target.header, overwrite=False)

            validity_path = None
            valid = cls._valid_input_pixels(image_data, target.error)
            if not valid.all():
                validity_path = input_dir / f"{stage_stem}_valid.fits"
                fits.writeto(validity_path, valid.astype(np.uint8), target.header, overwrite=False)

            staged_targets.append(
                _StagedTarget(
                    target=target,
                    image_path=image_path,
                    error_path=error_path,
                    validity_path=validity_path,
                )
            )

        return staged_targets

    @staticmethod
    def _valid_input_pixels(data, error=None) -> np.ndarray:
        """Finite flux, and a finite positive error where an error map exists (0.18, P3)."""
        valid = np.isfinite(np.asarray(data))
        if error is not None:
            error = np.asarray(error)
            with np.errstate(invalid="ignore"):
                valid &= np.isfinite(error) & (error > 0)
        return valid

    @classmethod
    def _manifest_order(cls, staged_targets: list[_StagedTarget]) -> list[_StagedTarget]:
        """Finest pixel scale first, otherwise in loading order (0.18).

        SWarp 2.41.5 fixes its automatic OVERSAMPLING from the first image of the
        manifest. With a coarse image (a SPHEREx cube) first, finer images (7DT)
        are decimated, one sample per output pixel, instead of averaged.
        """
        try:
            scales = [cls._pixel_scale_arcsec(staged.target.header) for staged in staged_targets]
        except Exception as exc:
            first = staged_targets[0].target
            raise ValueError(
                f"pixel scales of {first.galaxy} could not be read to order the SWarp "
                f"manifest ({exc})"
            ) from exc
        order = sorted(range(len(staged_targets)), key=lambda index: scales[index])
        if order != list(range(len(staged_targets))):
            first = staged_targets[order[0]].target
            emit_detail(
                f"SWarp manifest of {first.galaxy} starts with the finest image "
                f"{first.observatory}/{first.band} ({scales[order[0]]:.4g}\"/px), because "
                "SWarp takes its automatic oversampling from the first image"
            )
        return [staged_targets[index] for index in order]

    @classmethod
    def _write_manifest(
        cls,
        staged_targets: list[_StagedTarget],
        manifest_path: Path,
        run_dir: Path,
    ) -> None:
        ordered = cls._manifest_order(staged_targets)
        manifest_lines = []
        for staged in ordered:
            manifest_lines.append(staged.image_path.relative_to(run_dir).as_posix())
            if staged.error_path is not None:
                manifest_lines.append(staged.error_path.relative_to(run_dir).as_posix())
        # Validity maps go after all images; the first image (the finest) sets
        # the automatic oversampling.
        for staged in ordered:
            if staged.validity_path is not None:
                manifest_lines.append(staged.validity_path.relative_to(run_dir).as_posix())
        manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    @classmethod
    def _load_registered_targets(
        cls,
        staged_targets: list[_StagedTarget],
        resample_dir: Path,
        log_path: Path,
    ) -> list[_RegisteredTarget]:
        expected_outputs: list[Path] = []
        output_pairs: list[tuple[Path, Path | None]] = []

        for staged in staged_targets:
            image_output = cls._resampled_path(staged.image_path, resample_dir)
            error_output = None
            if staged.error_path is not None:
                error_output = cls._resampled_path(staged.error_path, resample_dir)
            output_pairs.append((image_output, error_output))
            expected_outputs.append(image_output)
            if error_output is not None:
                expected_outputs.append(error_output)
            if staged.validity_path is not None:
                expected_outputs.append(cls._resampled_path(staged.validity_path, resample_dir))

        missing_outputs = [path for path in expected_outputs if not path.is_file()]
        if missing_outputs:
            missing_names = ", ".join(path.name for path in missing_outputs)
            raise RuntimeError(
                f"SWarp did not produce expected resampled files: {missing_names}. "
                f"See log: {log_path}"
            )

        registered_targets = []
        for staged, (image_output, error_output) in zip(staged_targets, output_pairs):
            registered_data = fits.getdata(image_output).astype(np.float32)
            registered_header = fits.getheader(image_output)
            updated_header = cls._merge_registered_header(
                staged.target.header,
                registered_header,
                shape=registered_data.shape,
                context=(
                    "SWarp registration for "
                    f"{staged.target.galaxy}/{staged.target.observatory}/{staged.target.band}"
                ),
            )

            registered_error = None
            if error_output is not None:
                registered_error = fits.getdata(error_output).astype(np.float32)
                if registered_error.shape != registered_data.shape:
                    raise RuntimeError(
                        "Registered science and error images have different shapes for "
                        f"{staged.target.galaxy}/{staged.target.observatory}/{staged.target.band}"
                    )

            if "PXSCLIN" not in updated_header:
                # Native pixel scale, for per-native-pixel quantities after
                # registration (e.g. the sky-background term, 0.18).
                updated_header["PXSCLIN"] = (
                    round(cls._pixel_scale_arcsec(staged.target.header), 6),
                    "[arcsec] Pixel scale before registration",
                )

            registered_data, registered_error, updated_header = cls._restore_invalid_pixels(
                staged,
                resample_dir,
                registered_header,
                registered_data,
                registered_error,
                updated_header,
            )

            registered_targets.append(
                _RegisteredTarget(
                    target=staged.target,
                    data=registered_data,
                    header=updated_header,
                    error=registered_error,
                )
            )

        return registered_targets

    # SWarp quantises a resampled 0/1 map in steps of at least 1/144; this only
    # absorbs float error.
    _VALID_FRACTION_TOLERANCE = 1.0e-3
    # Corners of an output pixel may lie this far (output pixels) outside the input.
    _FOOTPRINT_TOLERANCE_PIXELS = 1.0e-3

    @classmethod
    def _restore_invalid_pixels(
        cls, staged, resample_dir, registered_header, data, error, header
    ):
        """NaN where an output pixel is not wholly made of valid input (0.18, P3).

        SWarp writes 0 (flux and error) where no valid input falls, and fills an
        output pixel that is only partly covered (holes or the input's edge) with
        the mean of the valid part. Strict validity marks invalid:

        - pixels whose resampled validity map (``_valid``) is below 1, for inputs
          with invalid pixels (interior holes);
        - pixels with zero SWarp weight, where the weight maps exist;
        - pixels not wholly inside the input array's footprint (geometric check),
          which covers the input's edge for every input.
        """
        target = staged.target
        invalid = np.zeros(data.shape, dtype=bool)
        methods = ["footprint"]
        if staged.validity_path is not None:
            validity_output = cls._resampled_path(staged.validity_path, resample_dir)
            fraction = fits.getdata(validity_output).astype(np.float64)
            if fraction.shape != data.shape:
                raise RuntimeError(
                    "Registered validity map and science image have different shapes for "
                    f"{target.galaxy}/{target.observatory}/{target.band}"
                )
            validity_header = fits.getheader(validity_output)
            fraction /= float(validity_header.get("FLASCALE", 1.0)) * float(
                validity_header.get("FLXSCALE", 1.0)
            )
            with np.errstate(invalid="ignore"):
                invalid |= ~(fraction >= 1.0 - cls._VALID_FRACTION_TOLERANCE)
            methods.insert(0, "validity-map")
        for path in (staged.image_path, staged.error_path):
            if path is None:
                continue
            weight_output = cls._resampled_path(path, resample_dir)
            weight_output = weight_output.with_name(
                weight_output.name.replace(".resamp.fits", ".resamp.weight.fits")
            )
            if weight_output.is_file():
                weight = fits.getdata(weight_output)
                if weight.shape == data.shape:
                    invalid |= ~(weight > 0)
                    if "weight" not in methods:
                        methods.append("weight")
        invalid |= ~cls._footprint_inside(
            target.header, np.shape(target.data), registered_header, data.shape
        )

        count = int(np.count_nonzero(invalid))
        if count:
            data = data.copy()
            data[invalid] = np.nan
            if error is not None:
                error = error.copy()
                error[invalid] = np.nan
        header = header.copy()
        header["REGVALID"] = ("+".join(methods), "Spec7DT invalid-pixel checks after SWarp")
        header["NREGINV"] = (count, "Pixels set to NaN after SWarp (invalid input)")
        emit_detail(
            f"SWarp registration {target.galaxy}/{target.observatory}/{target.band}: "
            f"{count} output pixels are NaN ({'+'.join(methods)})"
        )
        return data, error, header

    @classmethod
    def _footprint_inside(cls, input_header, input_shape, output_header, output_shape):
        """Output pixels whose four corners lie inside the input array (convex footprint).

        The input array's edge is mapped to output pixel coordinates, and each
        horizontal line of output pixel corners is intersected with it.
        """
        ny_in, nx_in = (int(v) for v in input_shape[-2:])
        ny, nx = (int(v) for v in output_shape[-2:])
        input_wcs = WCS(input_header, relax=True).celestial
        output_wcs = WCS(output_header, relax=True).celestial

        def edge(n):
            return np.linspace(-0.5, n - 0.5, min(n, 512) + 1)

        xs, ys = edge(nx_in), edge(ny_in)
        bx = np.concatenate(
            [xs, np.full(ys.size, nx_in - 0.5), xs[::-1], np.full(ys.size, -0.5)]
        )
        by = np.concatenate(
            [np.full(xs.size, -0.5), ys, np.full(xs.size, ny_in - 0.5), ys[::-1]]
        )
        world = input_wcs.pixel_to_world_values(bx, by)
        ox, oy = output_wcs.world_to_pixel_values(*world)
        ox, oy = np.asarray(ox, dtype=float), np.asarray(oy, dtype=float)
        if not (np.all(np.isfinite(ox)) and np.all(np.isfinite(oy))):
            return np.ones((ny, nx), dtype=bool)

        tolerance = cls._FOOTPRINT_TOLERANCE_PIXELS
        x0, y0, x1, y1 = ox[:-1], oy[:-1], ox[1:], oy[1:]
        # Corner line k lies at y = k - 0.5 (k = 0 .. ny).
        k_low = np.ceil(np.minimum(y0, y1) + 0.5 - tolerance).astype(int)
        k_high = np.floor(np.maximum(y0, y1) + 0.5 + tolerance).astype(int)
        k_low, k_high = np.maximum(k_low, 0), np.minimum(k_high, ny)
        counts = np.maximum(k_high - k_low + 1, 0)
        low = np.full(ny + 1, np.inf)
        high = np.full(ny + 1, -np.inf)
        if counts.sum():
            segment = np.repeat(np.arange(x0.size), counts)
            offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
            line = k_low[segment] + offsets
            dy = (y1 - y0)[segment]
            with np.errstate(invalid="ignore", divide="ignore"):
                t = np.where(dy != 0, (line - 0.5 - y0[segment]) / dy, 0.0)
            t = np.clip(t, 0.0, 1.0)
            x = x0[segment] + t * (x1 - x0)[segment]
            np.minimum.at(low, line, x)
            np.maximum.at(high, line, x)
            # Horizontal segments on a corner line contribute both end points.
            flat = (np.abs(y1 - y0) <= tolerance)
            for x_end in (x0[flat], x1[flat]):
                lines = np.rint(y0[flat] + 0.5).astype(int)
                keep = (lines >= 0) & (lines <= ny) & (np.abs(y0[flat] + 0.5 - lines) <= tolerance)
                np.minimum.at(low, lines[keep], x_end[keep])
                np.maximum.at(high, lines[keep], x_end[keep])
        first = np.ceil(low + 0.5 - tolerance)
        last = np.floor(high - 0.5 + tolerance)
        first_row = np.maximum(first[:-1], first[1:])
        last_row = np.minimum(last[:-1], last[1:])
        columns = np.arange(nx)
        return (columns[None, :] >= first_row[:, None]) & (columns[None, :] <= last_row[:, None])

    @staticmethod
    def _resampled_path(input_path: Path, resample_dir: Path) -> Path:
        return resample_dir / f"{input_path.stem}.resamp{input_path.suffix}"

    @classmethod
    def _merge_registered_header(
        cls,
        original_header: fits.Header,
        registered_header: fits.Header,
        *,
        shape=None,
        context="SWarp registration",
    ) -> fits.Header:
        if shape is None:
            shape = (registered_header.get("NAXIS2"), registered_header.get("NAXIS1"))
        # Only the WCS and NAXIS cards come from SWarp. Its other cards (GAIN, EXPTIME,
        # SATURATE, SOFT*, ...) describe the resampling run, not the product, and
        # would overwrite the original values (Spec7DT <= 0.17 copied them).
        return cls._replace_celestial_wcs(
            original_header,
            registered_header,
            shape=shape,
            context=context,
            copy_metadata=False,
        )

    @classmethod
    def _replace_celestial_wcs(
        cls,
        base_header: fits.Header,
        authoritative_header: fits.Header,
        *,
        shape,
        context: str,
        target_coord: SkyCoord | None = None,
        copy_metadata: bool = True,
    ) -> fits.Header:
        """Replace all celestial WCS cards while preserving non-WCS metadata.

        With ``copy_metadata`` the non-WCS cards of ``authoritative_header`` are
        also copied (overwriting ``base_header`` values).
        """
        normalized_shape = cls._validate_2d_shape(shape, context)
        canonical_wcs = cls._canonical_celestial_header(authoritative_header, context)

        base_metadata = cls._without_wcs_cards(base_header)
        if copy_metadata:
            authoritative_metadata = cls._without_wcs_cards(authoritative_header)
            updated_header = useful_functions.update_header(base_metadata, authoritative_metadata)
        else:
            updated_header = base_metadata
        updated_header.update(canonical_wcs)
        for key in list(updated_header.keys()):
            if re.fullmatch(r"NAXIS\d+", str(key).strip().upper()):
                while key in updated_header:
                    del updated_header[key]
        updated_header["NAXIS"] = 2
        updated_header["NAXIS1"] = normalized_shape[1]
        updated_header["NAXIS2"] = normalized_shape[0]

        cls._validate_celestial_wcs(
            updated_header,
            normalized_shape,
            context=context,
            target_coord=target_coord,
        )
        return updated_header

    @classmethod
    def _without_wcs_cards(cls, header: fits.Header) -> fits.Header:
        cleaned = header.copy()
        for key in list(cleaned.keys()):
            if cls._is_wcs_keyword(key):
                while key in cleaned:
                    del cleaned[key]
        return cleaned

    @classmethod
    def _is_wcs_keyword(cls, keyword: str) -> bool:
        normalized = str(keyword).strip().upper()
        return any(pattern.fullmatch(normalized) for pattern in cls._WCS_KEY_PATTERNS)

    @staticmethod
    def _validate_2d_shape(shape, context: str) -> tuple[int, int]:
        try:
            normalized = tuple(int(value) for value in shape)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context}: image shape {shape!r} is invalid") from exc
        if len(normalized) != 2 or any(value <= 0 for value in normalized):
            raise ValueError(
                f"{context}: a positive 2-D image shape is required, got {normalized}"
            )
        return normalized

    @staticmethod
    def _canonical_celestial_header(header: fits.Header, context: str) -> fits.Header:
        try:
            celestial = WCS(header, relax=True).celestial
        except Exception as exc:
            raise ValueError(f"{context}: celestial WCS could not be parsed ({exc})") from exc
        if celestial.pixel_n_dim != 2 or celestial.world_n_dim != 2:
            raise ValueError(
                f"{context}: exactly two celestial WCS axes are required; "
                f"got pixel_n_dim={celestial.pixel_n_dim}, world_n_dim={celestial.world_n_dim}"
            )
        try:
            return celestial.to_header(relax=True)
        except Exception as exc:
            raise ValueError(f"{context}: celestial WCS could not be serialized ({exc})") from exc

    @classmethod
    def _validate_celestial_wcs(
        cls,
        header: fits.Header,
        shape,
        *,
        context: str,
        target_coord: SkyCoord | None = None,
    ) -> None:
        height, width = cls._validate_2d_shape(shape, context)
        try:
            wcs = WCS(header, relax=True).celestial
            scales = np.asarray(proj_plane_pixel_scales(wcs), dtype=float)
        except Exception as exc:
            raise ValueError(f"{context}: normalized celestial WCS is invalid ({exc})") from exc

        if wcs.pixel_n_dim != 2 or wcs.world_n_dim != 2:
            raise ValueError(f"{context}: normalized WCS is not two-dimensional and celestial")
        if scales.shape != (2,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
            raise ValueError(f"{context}: invalid celestial pixel scales {scales.tolist()}")

        if target_coord is None:
            test_x = (width - 1.0) / 2.0
            test_y = (height - 1.0) / 2.0
        else:
            if not target_coord.isscalar:
                raise ValueError(f"{context}: target coordinate must be scalar")
            try:
                test_x, test_y = wcs.world_to_pixel(target_coord)
            except Exception as exc:
                raise ValueError(
                    f"{context}: target coordinate could not be projected ({exc})"
                ) from exc
            if not (
                np.isfinite(test_x)
                and np.isfinite(test_y)
                and 0.0 <= float(test_x) < float(width)
                and 0.0 <= float(test_y) < float(height)
            ):
                raise ValueError(
                    f"{context}: target coordinate projects outside image shape "
                    f"{(height, width)} at ({test_x}, {test_y})"
                )

        try:
            world = wcs.pixel_to_world(test_x, test_y)
            roundtrip_x, roundtrip_y = wcs.world_to_pixel(world)
            error = float(np.hypot(roundtrip_x - test_x, roundtrip_y - test_y))
        except Exception as exc:
            raise ValueError(f"{context}: WCS round-trip failed ({exc})") from exc
        if not np.isfinite(error) or error > cls._WCS_ROUNDTRIP_TOLERANCE_PIXELS:
            raise ValueError(
                f"{context}: WCS round-trip error {error} pixels exceeds "
                f"{cls._WCS_ROUNDTRIP_TOLERANCE_PIXELS}"
            )

    @staticmethod
    def _apply_registered_targets(
        image_set,
        registered_targets: list[_RegisteredTarget],
        reporter=None,
        expected_resampled=(),
    ) -> None:
        expected_resampled = set(expected_resampled)
        for registered in registered_targets:
            target = registered.target
            Register._audit_unresampled(
                image_set,
                registered,
                expected=(target.galaxy, target.observatory, target.band) in expected_resampled,
            )
            registered = Register._propagate_noise_correlation(image_set, registered)
            image_set.update_data(
                registered.data,
                target.galaxy,
                target.observatory,
                target.band,
            )
            image_set.update_header(
                registered.header,
                target.galaxy,
                target.observatory,
                target.band,
            )
            if registered.error is not None:
                image_set.update_error(
                    registered.error,
                    target.galaxy,
                    target.observatory,
                    target.band,
                )
            if reporter is not None:
                reporter.advance_target(
                    f"{target.galaxy}/{target.observatory}/{target.band}"
                )

    # Same-grid tolerance on the output-step matrix (input pixels per output pixel).
    _SAME_GRID_TOLERANCE = 1.0e-4

    @staticmethod
    def output_step_matrix(input_header, output_header) -> np.ndarray:
        """``M``: input-pixel offset ``M @ (dx, dy)`` of an output-pixel step (x first)."""
        from ..noise.correlation import resample_jacobian

        return resample_jacobian(
            WCS(input_header, relax=True).celestial,
            WCS(output_header, relax=True).celestial,
        )

    @classmethod
    def _propagate_noise_correlation(cls, image_set, registered):
        """Carry the band's pixel noise correlation through the SWarp resampling.

        Same pixel grid (integer offsets included): unchanged. Otherwise
        ``rho', f = rho.resample_block(M, scale_out / scale_in)``; the stored rho and
        the NCORR cards are rewritten and the registered error map is multiplied by
        ``f`` (SWarp resamples the error map linearly). A band whose correlation is
        known only from header cards (no stored rho) gets the white-noise factor, a
        lower bound on its true error, and its stale NCORR cards are removed.
        """
        from ..division.binning import (
            current_noise_correlation,
            store_noise_correlation,
            strip_noise_correlation,
        )
        from ..noise.correlation import NoiseCorrelation

        target = registered.target
        label = f"{target.galaxy}/{target.observatory}/{target.band}"
        try:
            matrix = cls.output_step_matrix(target.header, registered.header)
        except Exception as exc:
            emit_alert(
                f"noise correlation not propagated through registration: {exc}",
                context=label,
                dedupe_key=("registration-noise-correlation", label),
            )
            return registered
        if np.allclose(matrix, np.eye(2), atol=cls._SAME_GRID_TOLERANCE):
            return registered
        correlation = current_noise_correlation(
            image_set, target.galaxy, target.observatory, target.band, target.header
        )
        block = float(np.sqrt(abs(np.linalg.det(matrix))))
        header = registered.header.copy()
        if correlation is None:
            # Only NCORR cards describe the input correlation; its rho is unknown.
            resampled, error_factor = NoiseCorrelation.white().resample_block(matrix, block)
            strip_noise_correlation(
                header, label, "registration resampled a band whose rho is unknown"
            )
            emit_alert(
                "noise correlation known only from NCORR header cards; the registered "
                f"error map is scaled by the white-noise factor {error_factor:.4g}, "
                "which under-estimates the error of correlated noise",
                context=label,
                dedupe_key=("registration-header-only-ncorr", label),
            )
        else:
            resampled, error_factor = correlation.resample_block(matrix, block)
            store_noise_correlation(
                image_set, header, target.galaxy, target.observatory, target.band, resampled
            )
        error = registered.error
        if error is not None and error_factor != 1.0:
            error = np.asarray(error, dtype=np.float32) * np.float32(error_factor)
        header["NCORRRF"] = (float(error_factor), "Registration error-map factor applied")
        emit_detail(
            f"Registration noise correlation {label}: block={block:.4g}, "
            f"error factor={error_factor:.4g}, rho "
            f"{'unknown' if correlation is None else correlation.rho.shape}->{resampled.rho.shape}"
        )
        return _RegisteredTarget(target=target, data=registered.data, header=header, error=error)

    @staticmethod
    def _is_unresampled_product(image_set, target) -> bool:
        """Whether the product must keep its native grid (``registration_check='unresampled'``)."""
        product = (
            getattr(image_set, "product_metadata", {})
            .get(target.galaxy, {})
            .get(target.observatory, {})
            .get(target.band)
        )
        if product is None:
            return False
        provenance = getattr(product, "provenance", None)
        if provenance is None and isinstance(product, dict):
            provenance = product.get("provenance")
        return dict(provenance or {}).get("registration_check") == "unresampled"

    @staticmethod
    def _audit_unresampled(image_set, registered, expected=False) -> None:
        """Warn when a product that must keep its native grid was resampled.

        Products opt in with ``provenance['registration_check'] == 'unresampled'``
        (for example PSF-homogenized cubes, whose PSF and noise correlation are
        only valid on the imported pixel grid). ``expected`` marks products that
        the output grid resamples on purpose (a coarser image, or a second cube
        on another grid); they were reported once per galaxy, so a problem is
        only a detail here.
        """
        target = registered.target
        if not Register._is_unresampled_product(image_set, target):
            return
        label = f"{target.galaxy}/{target.observatory}/{target.band}"
        reg = np.asarray(registered.data)
        orig = np.asarray(target.data)
        try:
            original_wcs = WCS(target.header, relax=True).celestial
            output_wcs = WCS(registered.header, relax=True).celestial
            ny, nx = reg.shape
            probe = np.array(
                [[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1], [(nx - 1) / 2, (ny - 1) / 2]],
                dtype=float,
            )
            world = output_wcs.pixel_to_world_values(probe[:, 0], probe[:, 1])
            original_x, original_y = original_wcs.world_to_pixel_values(*world)
            offsets = np.column_stack((original_x, original_y)) - probe
            shift = np.mean(offsets, axis=0)
            distortion = float(np.max(np.abs(offsets - shift)))
        except Exception as exc:
            emit_alert(
                f"could not verify that registration preserved the native grid: {exc}",
                context=label,
                dedupe_key=("registration-unresampled-error", label),
            )
            return
        fractional = np.abs(shift - np.round(shift))
        problems = []
        if distortion > 1e-3:
            problems.append(
                f"pixel scale/orientation changed (up to {distortion:.3g} px across the field)"
            )
        if np.max(fractional) > 1e-3:
            problems.append(
                f"sub-pixel shift of ({fractional[0]:.3f}, {fractional[1]:.3f}) px"
            )
        if not problems:
            ix, iy = (int(value) for value in np.round(shift))
            y0, y1 = max(0, -iy), min(reg.shape[0], orig.shape[0] - iy)
            x0, x1 = max(0, -ix), min(reg.shape[1], orig.shape[1] - ix)
            if y1 > y0 and x1 > x0:
                registered_values = reg[y0:y1, x0:x1].astype(float)
                imported_values = orig[y0 + iy:y1 + iy, x0 + ix:x1 + ix].astype(float)
                both = np.isfinite(registered_values) & np.isfinite(imported_values)
                if np.any(both):
                    scale = max(float(np.max(np.abs(imported_values[both]))), np.finfo(float).tiny)
                    difference = float(
                        np.max(np.abs(registered_values[both] - imported_values[both]))
                    ) / scale
                    if difference > 1e-6:
                        problems.append(
                            f"registered pixel values differ from the imported ones "
                            f"(max relative difference {difference:.3g})"
                        )
        if problems and expected:
            emit_detail(f"Registration check {label}: resampled as planned ({'; '.join(problems)})")
        elif problems:
            emit_alert(
                "registration resampled a product that must keep its native grid: "
                + "; ".join(problems)
                + ". Its PSF metadata no longer describes the registered image, and the "
                "smoothing of a same-scale sub-pixel resample is NOT included in its noise "
                "correlation or error map. The SWarp output grid is locked to the product "
                "grid since 0.18, so this should not happen; please report it.",
                context=label,
                dedupe_key=("registration-unresampled", label),
            )
        else:
            emit_detail(
                f"Registration check {label}: native grid preserved "
                f"(integer offset {int(np.round(shift[0]))}, {int(np.round(shift[1]))})"
            )

    @staticmethod
    def _cleanup_successful_run(
        run_dir: Path, manifest_path: Path, log_path: Path, head_path: Path | None = None
    ) -> None:
        retained_paths = {manifest_path, log_path}
        if head_path is not None:
            retained_paths.add(head_path)
        try:
            for path in run_dir.iterdir():
                if path in retained_paths:
                    continue
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        except OSError as exc:
            warnings.warn(
                f"SWarp registration succeeded, but workspace cleanup failed at "
                f"{run_dir}: {exc}"
            )

    SWARP_THREADS_ENV = "SPEC7DT_SWARP_THREADS"

    @staticmethod
    def _thread_count(value):
        """Positive integer from ``value`` (first entry of an OpenMP list), else ``None``."""
        text = str(value).strip().split(",")[0].strip()
        try:
            count = int(text)
        except ValueError:
            return None
        return count if count >= 1 else None

    @classmethod
    def _swarp_threads(cls, nthreads=None):
        """SWarp ``NTHREADS``; ``None`` keeps the ``default.swarp`` value.

        Order: ``nthreads``, then ``SPEC7DT_SWARP_THREADS``, then ``OMP_NUM_THREADS``.
        ``SPEC7DT_SWARP_THREADS`` lets SWarp use several threads while BLAS is pinned
        with ``OMP_NUM_THREADS=1`` (0.18).
        """
        if nthreads is not None:
            count = cls._thread_count(nthreads)
            if count is None or isinstance(nthreads, bool):
                raise ValueError(f"nthreads must be a positive integer, got {nthreads!r}")
            return count
        value = os.environ.get(cls.SWARP_THREADS_ENV)
        if value is not None and value.strip():
            count = cls._thread_count(value)
            if count is not None:
                return count
            emit_alert(
                f"{cls.SWARP_THREADS_ENV}={value!r} is not a positive integer and is ignored; "
                "SWarp NTHREADS follows OMP_NUM_THREADS or default.swarp instead",
                dedupe_key=("swarp-threads-env", value),
            )
        value = os.environ.get("OMP_NUM_THREADS")
        if value is None:
            return None
        count = cls._thread_count(value)
        if count is None:
            emit_detail(
                f"OMP_NUM_THREADS={value!r} is not a positive integer; "
                "SWarp uses default.swarp NTHREADS"
            )
        return count

    @classmethod
    def swarp(
        cls,
        input_list,
        output=None,
        dump_dir=None,
        resample_dir=None,
        log_file=None,
        nthreads=None,
    ):
        """Execute SWarp with either an input manifest or a list of filenames.

        ``nthreads`` sets SWarp ``NTHREADS``; by default it follows ``OMP_NUM_THREADS``
        and, when that is unset, the value in ``default.swarp``.
        """
        if isinstance(input_list, (str, Path)):
            manifest = str(input_list)
            input_argument = manifest if manifest.startswith("@") else f"@{manifest}"
            input_parent = Path(manifest.removeprefix("@")).parent
        elif isinstance(input_list, list):
            if not input_list:
                raise ValueError("SWarp input list cannot be empty")
            input_argument = ",".join(str(path) for path in input_list)
            input_parent = Path.cwd()
        else:
            raise ValueError("Input must be a list, string, or pathlib.Path")

        dump_dir = Path(dump_dir) if dump_dir is not None else input_parent / "tmp_swarp"
        resample_dir = Path(resample_dir) if resample_dir is not None else dump_dir / "resamp"
        output = Path(output) if output is not None else dump_dir / "coadd.fits"
        log_file = Path(log_file) if log_file is not None else dump_dir / "swarp.log"

        dump_dir.mkdir(parents=True, exist_ok=True)
        resample_dir.mkdir(parents=True, exist_ok=True)
        log_file.parent.mkdir(parents=True, exist_ok=True)

        output_argument, resample_argument = str(output), str(resample_dir)
        input_names = cls._swarp_input_names(input_list)
        longest = cls._longest_swarp_path(output_argument, resample_argument, input_names, dump_dir)
        if len(longest) >= cls._SWARP_PATH_LIMIT:
            # SWarp runs in dump_dir, so paths relative to it are equivalent and shorter.
            output_argument = os.path.relpath(output, dump_dir)
            resample_argument = os.path.relpath(resample_dir, dump_dir)
            if input_argument.startswith("@"):
                input_argument = "@" + os.path.relpath(input_argument[1:], dump_dir)
            longest = cls._longest_swarp_path(
                output_argument, resample_argument, input_names, dump_dir, relative=True
            )
            if len(longest) >= cls._SWARP_PATH_LIMIT:
                raise ValueError(
                    f"SWarp cannot handle file names of {cls._SWARP_PATH_LIMIT} characters or "
                    f"more ({len(longest)}: {longest}); use a shorter work directory"
                )
            emit_detail(
                f"SWarp paths shortened to be relative to {dump_dir} "
                f"(absolute names reach {cls._SWARP_PATH_LIMIT} characters)"
            )

        config_file_resource = resources.files("Spec7DT.reference.configs").joinpath(
            "default.swarp"
        )
        with resources.as_file(config_file_resource) as config_path:
            command = [
                "swarp",
                input_argument,
                "-c",
                str(config_path),
                "-IMAGEOUT_NAME",
                output_argument,
                "-RESAMPLE_DIR",
                resample_argument,
            ]
            threads = cls._swarp_threads(nthreads)
            if threads is not None:
                command += ["-NTHREADS", str(threads)]

            command_text = shlex.join(command)
            with log_file.open("w", encoding="utf-8") as log:
                log.write(command_text + "\n\n\n")
                log.flush()
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=str(dump_dir),
                        shell=False,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                except OSError as exc:
                    log.write(f"Failed to start SWarp: {exc}\n")
                    raise RuntimeError(f"Unable to start SWarp. See log: {log_file}") from exc

                stdout = process.stdout
                try:
                    for line in stdout or ():
                        log.write(line)
                        log.flush()
                finally:
                    close_stdout = getattr(stdout, "close", None)
                    if close_stdout is not None:
                        close_stdout()

                process.wait()
                if process.returncode != 0:
                    log.flush()
                    raise RuntimeError(
                        f"SWarp failed with return code {process.returncode}. "
                        f"See log: {log_file}. Last log lines:\n{cls._log_tail(log_file)}"
                    )

        return command_text

    # SWarp 2.38-2.41 abort ("buffer overflow detected", rc -6) on file names of
    # 256 characters or more.
    _SWARP_PATH_LIMIT = 255

    @staticmethod
    def _swarp_input_names(input_list):
        if isinstance(input_list, list):
            return [str(path) for path in input_list]
        manifest = Path(str(input_list).removeprefix("@"))
        try:
            lines = manifest.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [line.strip() for line in lines if line.strip()]

    @staticmethod
    def _longest_swarp_path(output, resample_dir, input_names, dump_dir, relative=False):
        """Longest file name SWarp will open or write for these arguments."""
        base = Path(".") if relative else Path(dump_dir)
        names = [str(output), str(base / "coadd.weight.fits")]
        for name in input_names:
            path = Path(name)
            names.append(str(path if path.is_absolute() or relative else base / path))
            names.append(str(Path(resample_dir) / f"{path.stem}.resamp.weight.fits"))
        return max(names, key=len)

    @staticmethod
    def _log_tail(log_file, lines=15):
        try:
            text = Path(log_file).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"<log unreadable: {exc}>"
        tail = [line for line in text.splitlines() if line.strip()][-lines:]
        return "\n".join(tail)

    @classmethod
    def pretrim_for_convolution(
        cls,
        image_data,
        header,
        error_data,
        galaxy_name,
        observatory,
        band,
        image_set,
        pretrim_fov,
        kernel_truncate=4.0,
        metadata_resolver=None,
    ):
        """Crop to a sky FoV plus PSF halo, padding unavailable pixels with NaN."""
        from .PSF import PointSpreadFunction

        target_name = f"{galaxy_name}/{observatory}/{band}"
        original_shape = np.shape(image_data)
        if len(original_shape) != 2:
            raise ValueError(f"Pre-convolution trim requires a 2-D image for {target_name}")
        if error_data is not None and np.shape(error_data) != original_shape:
            raise ValueError(
                f"STD error map shape {np.shape(error_data)} does not match science image "
                f"shape {original_shape} for {target_name}"
            )

        center_coord = useful_functions.get_sky_loc(
            galaxy_name,
            header=header,
            metadata_resolver=metadata_resolver,
            required=True,
            image_shape=original_shape,
        )
        try:
            matrix = PointSpreadFunction._pixel_scale_matrix_arcsec(header)
        except ValueError as exc:
            raise ValueError(f"Invalid WCS for pre-convolution trim of {target_name}: {exc}") from exc
        axis_scales = np.sqrt(np.sum(matrix ** 2, axis=0))

        sigma_extra = PointSpreadFunction.extra_sigma_arcsec(
            image_set,
            galaxy_name,
            observatory,
            band,
        )
        halo_arcsec = 0.0 if sigma_extra is None else kernel_truncate * sigma_extra
        requested_size = tuple(
            axis_size + 2.0 * halo_arcsec * u.arcsec
            for axis_size in pretrim_fov
        )

        try:
            trim_image, trim_header, trim_error, coverage_info = cls._trim_sky_with_info(
                image=image_data,
                header=header,
                error=error_data,
                skycoord=center_coord,
                size=requested_size,
                mode="partial",
                fill_value=np.nan,
                context=f"pre-convolution trim for {target_name}",
            )
        except NoOverlapError as exc:
            requested_text = tuple(round(value.to_value(u.arcsec), 6) for value in requested_size)
            scale_text = tuple(round(float(value), 6) for value in axis_scales[::-1])
            raise ValueError(
                f"Pre-convolution FoV does not overlap the image for {target_name}: "
                f"requested(ny,nx)={requested_text} arcsec, input_shape={original_shape}, "
                f"pixel_scale(ny,nx)={scale_text} arcsec/pixel"
            ) from exc

        if coverage_info["coverage"] == "partial":
            emit_alert(
                f"Pre-convolution FoV is partially covered for {target_name}: "
                f"requested_shape={coverage_info['requested_shape']}, "
                f"overlap_shape={coverage_info['overlap_shape']}, "
                f"coverage={coverage_info['coverage_fraction']:.3f}; "
                "padding unavailable science and error pixels with NaN.",
                context=target_name,
                dedupe_key="psf.preconvolution.partial_fov",
            )

        image_set.update_data(trim_image, galaxy_name, observatory, band)
        image_set.update_header(trim_header, galaxy_name, observatory, band)
        if error_data is not None:
            image_set.update_error(trim_error, galaxy_name, observatory, band)

        sigma_text = "invalid" if sigma_extra is None else f"{sigma_extra:.6g}"
        emit_detail(
            f"PSF pretrim {target_name}: shape={original_shape}->{trim_image.shape}, "
            f"core_fov={tuple(value.to_value(u.arcsec) for value in pretrim_fov)} arcsec, "
            f"sigma_extra={sigma_text} arcsec, halo={halo_arcsec:.6g} arcsec, "
            f"coverage={coverage_info['coverage']}:{coverage_info['coverage_fraction']:.3f}"
        )

    @classmethod
    def trim(
        cls,
        image_data,
        header,
        error_data,
        galaxy_name,
        observatory,
        band,
        image_set,
        trim_size,
        metadata_resolver=None,
    ):
        center_coord = useful_functions.get_sky_loc(
            galaxy_name,
            header=header,
            metadata_resolver=metadata_resolver,
            required=True,
            image_shape=image_data.shape,
        )

        target_name = f"{galaxy_name}/{observatory}/{band}"
        size = cls._fitted_trim_size(image_set, galaxy_name, trim_size, center_coord)
        try:
            trim_image, trim_header, trim_error, _ = cls._trim_sky_with_info(
                image=image_data,
                header=header,
                error=error_data,
                skycoord=center_coord,
                size=size,
                mode="strict",
                context=f"final trim for {target_name}",
            )
        except (PartialOverlapError, NoOverlapError) as exc:
            raise ValueError(
                f"Final trim size {size} is not fully covered for {target_name}; "
                f"registered image shape is {np.shape(image_data)}"
            ) from exc
        trim_header[cls._TRIM_REQUEST_KEY] = (
            cls._trim_request_text(trim_size), "Requested final trim size"
        )

        image_set.update_data(trim_image, galaxy_name, observatory, band)
        image_set.update_header(trim_header, galaxy_name, observatory, band)
        if error_data is not None:
            image_set.update_error(trim_error, galaxy_name, observatory, band)

    _TRIM_REQUEST_KEY = "TRIMREQ"

    @staticmethod
    def _trim_request_text(trim_size) -> str:
        return str(trim_size)[:68]

    @staticmethod
    def _trim_shape_pixels(trim_size, header) -> tuple[int, int]:
        """``(ny, nx)`` in pixels of a Cutout2D size (pixels or angles)."""
        if isinstance(trim_size, u.Quantity):
            sides = [trim_size, trim_size] if trim_size.isscalar else list(trim_size)
        elif isinstance(trim_size, (tuple, list, np.ndarray)):
            sides = list(trim_size)
        else:
            sides = [trim_size, trim_size]
        if len(sides) == 1:
            sides = sides * 2
        scales = None
        shape = []
        for axis, side in enumerate(sides[:2]):
            if isinstance(side, u.Quantity) and side.unit != u.pixel:
                if scales is None:
                    scales = proj_plane_pixel_scales(WCS(header, relax=True).celestial) * u.deg
                # Cutout2D order is (ny, nx); pixel scales are (x, y).
                scale = scales[1 - axis]
                shape.append(int(np.round((side / scale).decompose().value)))
            else:
                value = side.value if isinstance(side, u.Quantity) else side
                shape.append(int(np.round(float(value))))
        return shape[0], shape[1]

    @staticmethod
    def _largest_strict_side(length, center, requested) -> int:
        """Largest side <= ``requested`` of a strict cutout centred on ``center`` (0-based)."""
        from astropy.nddata.utils import overlap_slices

        side = int(min(requested, length))
        while side > 0:
            try:
                overlap_slices((int(length),), (side,), (float(center),), mode="strict")
                return side
            except (PartialOverlapError, NoOverlapError, ValueError):
                side -= 1
        return 0

    @classmethod
    def _fitted_trim_size(cls, image_set, galaxy_name, trim_size, center_coord):
        """``trim_size``, or the largest common size that fits every band (P4, 9(d)).

        All bands of a galaxy get the same size. A requested size larger than
        the registered field around the galaxy centre is reduced, with one alert
        per galaxy, instead of failing (the field of a SPHEREx cube is not always
        293 px).
        """
        request = cls._trim_request_text(trim_size)
        bands = [
            (observatory, band, data, image_set.header[galaxy_name][observatory][band])
            for observatory, items in image_set.data.get(galaxy_name, {}).items()
            for band, data in items.items()
        ]
        # Bands already trimmed in this step fix the size for the others.
        for _, _, data, header in bands:
            if header is not None and header.get(cls._TRIM_REQUEST_KEY) == request:
                if np.shape(data) != cls._trim_shape_pixels(trim_size, header):
                    return tuple(int(v) for v in np.shape(data))
                return trim_size
        requested = None
        fitted = None
        for observatory, band, data, header in bands:
            if header is None or data is None:
                continue
            ny, nx = np.shape(data)
            if requested is None:
                requested = cls._trim_shape_pixels(trim_size, header)
                fitted = list(requested)
            try:
                x, y = WCS(header, relax=True).celestial.world_to_pixel(center_coord)
            except Exception:
                continue
            fitted[0] = min(fitted[0], cls._largest_strict_side(ny, float(y), requested[0]))
            fitted[1] = min(fitted[1], cls._largest_strict_side(nx, float(x), requested[1]))
        if requested is None or tuple(fitted) == tuple(requested):
            return trim_size
        if min(fitted) <= 0:
            raise ValueError(
                f"Final trim for {galaxy_name}: the galaxy centre is outside the registered "
                "field of at least one band"
            )
        emit_alert(
            f"final trim {requested[0]}x{requested[1]} px is larger than the registered field "
            f"around the galaxy centre; every band is trimmed to {fitted[0]}x{fitted[1]} px, "
            "the largest size that fits",
            context=str(galaxy_name),
            dedupe_key=("trim-fitted", str(galaxy_name), request),
        )
        return (int(fitted[0]), int(fitted[1]))

    @classmethod
    def trim_sky(
        cls,
        image,
        header,
        error,
        skycoord: Union[tuple, SkyCoord],
        size: tuple,
        mode: str = "strict",
    ):
        cut_image, new_header, cut_error, _ = cls._trim_sky_with_info(
            image=image,
            header=header,
            error=error,
            skycoord=skycoord,
            size=size,
            mode=mode,
        )
        return cut_image, new_header, cut_error

    @classmethod
    def _trim_sky_with_info(
        cls,
        image,
        header,
        error,
        skycoord: Union[tuple, SkyCoord],
        size: tuple,
        mode: str = "strict",
        fill_value=0.0,
        context: str = "sky cutout",
    ):
        wcs = WCS(header)

        skycoord_obj = (
            SkyCoord(ra=skycoord[0] * u.deg, dec=skycoord[1] * u.deg)
            if isinstance(skycoord, tuple)
            else skycoord
        )
        pixel_position = skycoord_obj.to_pixel(wcs=wcs)

        image_array = np.asarray(image)
        error_array = None if error is None else np.asarray(error)
        if not np.isfinite(fill_value):
            if not np.issubdtype(image_array.dtype, np.inexact):
                image_array = image_array.astype(np.float32)
            if error_array is not None and not np.issubdtype(error_array.dtype, np.inexact):
                error_array = error_array.astype(np.float32)

        cut = Cutout2D(
            image_array,
            pixel_position,
            size,
            wcs=wcs,
            mode=mode,
            fill_value=fill_value,
            copy=True,
        )
        cut_error = (
            Cutout2D(
                error_array,
                pixel_position,
                size,
                wcs=wcs,
                mode=mode,
                fill_value=fill_value,
                copy=True,
            )
            if error_array is not None
            else None
        )

        requested_shape = tuple(int(value) for value in cut.shape_input)
        overlap_shape = tuple(
            int(axis_slice.stop - axis_slice.start)
            for axis_slice in cut.slices_original
        )
        requested_pixels = int(np.prod(requested_shape))
        overlap_pixels = int(np.prod(overlap_shape))
        coverage_fraction = (
            float(overlap_pixels / requested_pixels)
            if requested_pixels > 0
            else 0.0
        )
        coverage_info = {
            "coverage": "full" if overlap_shape == requested_shape else "partial",
            "coverage_fraction": coverage_fraction,
            "requested_shape": requested_shape,
            "overlap_shape": overlap_shape,
        }

        new_header = cls._replace_celestial_wcs(
            header,
            cut.wcs.to_header(relax=True),
            shape=cut.data.shape,
            context=context,
            target_coord=skycoord_obj,
        )

        cut_error_data = None if cut_error is None else np.asarray(cut_error.data, order="C")
        return np.asarray(cut.data, order="C"), new_header, cut_error_data, coverage_info
