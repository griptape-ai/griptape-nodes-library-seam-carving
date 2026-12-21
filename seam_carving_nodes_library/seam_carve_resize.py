"""Seam Carve Resize: change an image's size or aspect ratio without distorting, cropping, or padding."""

from enum import StrEnum
from typing import Any, ClassVar

import numpy as np
from griptape_nodes.exe_types.core_types import Parameter
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.traits.options import Options
from griptape_nodes.traits.slider import Slider
from PIL import Image

from seam_carving_nodes_library.base_seam_carve_node import BaseSeamCarveNode
from seam_carving_nodes_library.carve_plan import GrowMode, Size, plan_carve
from seam_carving_nodes_library.utils import load_mask_as_bool


class ResizeMode(StrEnum):
    WIDTH_HEIGHT = "width and height"
    ASPECT_RATIO = "aspect ratio"


ENERGY_MODES = ["forward", "backward"]

MIN_TARGET_SIZE = 1
MAX_TARGET_SIZE = 8192  # 8K DCI is 8192x4320; the slider and validation allow up to 8K x 8K
DEFAULT_TARGET_SIZE = 1000

RATIO_PART_COUNT = 2


def parse_aspect_ratio(ratio_str: str) -> float:
    """Parse '16:9' or a decimal scalar like '1.77' into a width/height factor."""
    if ":" in ratio_str:
        parts = ratio_str.split(":")
        if len(parts) != RATIO_PART_COUNT:
            msg = f"Invalid ratio '{ratio_str}'. Use ratio notation like '16:9' or a scalar like '1.77'."
            raise ValueError(msg)
        try:
            width_part = float(parts[0].strip())
            height_part = float(parts[1].strip())
        except ValueError:
            msg = f"Invalid ratio '{ratio_str}'. Use ratio notation like '16:9' or a scalar like '1.77'."
            raise ValueError(msg) from None
        if height_part == 0:
            msg = f"Invalid ratio '{ratio_str}': denominator cannot be zero."
            raise ValueError(msg)
        return width_part / height_part
    try:
        return float(ratio_str.strip())
    except ValueError:
        msg = f"Invalid aspect ratio '{ratio_str}'. Provide a ratio (e.g. '16:9') or a scalar (e.g. '1.77')."
        raise ValueError(msg) from None


class SeamCarveResize(BaseSeamCarveNode):
    """Resize to a new size or aspect ratio by removing low-detail pixel paths.

    Subjects keep their proportions while the background absorbs the size change. A classic
    deterministic algorithm (Avidan & Shamir 2007) — no AI model, runs locally.
    """

    DEFAULT_OUTPUT_FILENAME: ClassVar[str] = "resize.png"

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        if parameter is self._resize_mode_parameter:
            self._update_visibility()
        return super().after_value_set(parameter, value)

    def validate_before_node_run(self) -> list[Exception] | None:
        exceptions: list[Exception] = []
        resize_mode = self.get_parameter_value("resize_mode")

        if resize_mode == ResizeMode.ASPECT_RATIO:
            ratio_str = self.get_parameter_value("aspect_ratio")
            if ratio_str is not None:
                try:
                    parse_aspect_ratio(ratio_str)
                except ValueError as e:
                    exceptions.append(e)

        if resize_mode == ResizeMode.WIDTH_HEIGHT:
            for parameter_name, label in [("target_width", "Target Width"), ("target_height", "Target Height")]:
                value = self.get_parameter_value(parameter_name)
                if value is not None and (value < MIN_TARGET_SIZE or value > MAX_TARGET_SIZE):
                    msg = f"'{label}' must be between {MIN_TARGET_SIZE} and {MAX_TARGET_SIZE}, got {value}."
                    exceptions.append(ValueError(msg))

        if exceptions:
            details = "; ".join(str(e) for e in exceptions)
            self._set_status_results(was_successful=False, result_details=f"FAILURE: Validation failed: {details}")
            return exceptions
        return None

    def _setup_parameters(self) -> None:
        self._resize_mode_parameter = ParameterString(
            name="resize_mode",
            default_value=ResizeMode.WIDTH_HEIGHT,
            tooltip="Resize to an exact width and height, or retarget to an aspect ratio",
        )
        self._resize_mode_parameter.add_trait(Options(choices=list(ResizeMode)))
        self.add_parameter(self._resize_mode_parameter)

        target_width_param = ParameterInt(
            name="target_width",
            default_value=DEFAULT_TARGET_SIZE,
            tooltip=f"Target width in pixels ({MIN_TARGET_SIZE}-{MAX_TARGET_SIZE})",
        )
        target_width_param.add_trait(Slider(min_val=MIN_TARGET_SIZE, max_val=MAX_TARGET_SIZE))
        self.add_parameter(target_width_param)

        target_height_param = ParameterInt(
            name="target_height",
            default_value=DEFAULT_TARGET_SIZE,
            tooltip=f"Target height in pixels ({MIN_TARGET_SIZE}-{MAX_TARGET_SIZE})",
        )
        target_height_param.add_trait(Slider(min_val=MIN_TARGET_SIZE, max_val=MAX_TARGET_SIZE))
        self.add_parameter(target_height_param)

        self.add_parameter(
            ParameterString(
                name="aspect_ratio",
                default_value="16:9",
                placeholder_text="16:9",
                tooltip="Target aspect ratio as a ratio (16:9) or a decimal scalar (1.77). Keeps the image's size on its anchoring side.",
            )
        )

        grow_mode_param = ParameterString(
            name="grow_mode",
            default_value=GrowMode.STRETCH,
            tooltip=(
                "Used only when the image grows. 'stretch background': duplicate low-detail pixel "
                "paths, so nothing is lost and protected areas stay solid. 'trim edges': remove "
                "pixel paths from the other side instead (a content-aware crop), then scale up."
            ),
        )
        grow_mode_param.add_trait(Options(choices=list(GrowMode)))
        self.add_parameter(grow_mode_param)

        energy_param = ParameterString(
            name="energy",
            default_value="forward",
            tooltip=(
                "How the algorithm scores which pixels to remove. 'forward' usually gives cleaner "
                "edges; 'backward' is slightly faster."
            ),
        )
        energy_param.add_trait(Options(choices=ENERGY_MODES))
        self.add_parameter(energy_param)

        self._add_editable_mask_parameter(
            name="protect_mask",
            tooltip=(
                "Optional mask of areas the carve must leave intact. White (or bright) areas are "
                "protected. Open the mask view to see or paint it over the input image. A mask "
                "at a different size is stretched to fit."
            ),
        )

        self.hide_parameter_by_name("aspect_ratio")

    def _carve_image(self, pil_image: Image.Image) -> Image.Image:
        source = Size(width=pil_image.width, height=pil_image.height)
        target = self._resolve_target_size(source)
        grow_mode = self.get_parameter_value("grow_mode")
        plan = plan_carve(source, target, grow_mode=grow_mode)
        energy = self.get_parameter_value("energy")

        if plan.scale_before is not None:
            self._log(f"[scaling to {plan.scale_before.width}x{plan.scale_before.height}]")
            pil_image = pil_image.resize(plan.scale_before, Image.Resampling.LANCZOS)

        if plan.carve_to is not None:
            inserting = plan.carve_to.width > pil_image.width or plan.carve_to.height > pil_image.height
            verb = "inserting" if inserting else "removing"
            self._log(
                f"[{verb} {plan.seam_count} seams to reach {plan.carve_to.width}x{plan.carve_to.height}, "
                f"{energy} energy]"
            )
            pil_image = self._carve(pil_image, plan.carve_to, energy)
        else:
            self._log("[aspect ratio unchanged; no carving needed]")

        if plan.scale_after is not None:
            self._log(f"[scaling to {plan.scale_after.width}x{plan.scale_after.height}]")
            pil_image = pil_image.resize(plan.scale_after, Image.Resampling.LANCZOS)

        return pil_image

    def _carve(self, pil_image: Image.Image, carve_to: Size, energy: str) -> Image.Image:
        # Deferred import: seam_carving pulls in numba + llvmlite, whose first import JIT-compiles
        # for several seconds; loading it at module import would stall the first node drop.
        import seam_carving

        source = Size(width=pil_image.width, height=pil_image.height)
        keep_mask = self._load_protect_mask(source)
        if keep_mask is not None:
            self._check_protect_mask_fits(keep_mask, source, carve_to)
        carved = seam_carving.resize(
            np.asarray(pil_image),
            (carve_to.width, carve_to.height),
            energy_mode=energy,
            order="width-first",
            keep_mask=keep_mask,
        )
        return Image.fromarray(carved)

    def _load_protect_mask(self, size: Size) -> np.ndarray | None:
        mask_value = self.get_parameter_value("protect_mask")
        if mask_value is None:
            return None
        mask = load_mask_as_bool(mask_value, size)
        if not mask.any():
            self._log("[protect mask has no bright areas; ignoring it]")
            return None
        self._log(f"[protecting {int(mask.sum())} masked pixels]")
        return mask

    def _check_protect_mask_fits(self, keep_mask: np.ndarray, source: Size, carve_to: Size) -> None:
        """Warn when removal cannot avoid the protected area.

        Removing k vertical seams takes k pixels from every row, so a row needs at least k
        unprotected pixels; same for columns when removing horizontal seams. When the mask leaves
        too few, the carve is forced through the protected area and the result looks ignored —
        say so instead of leaving the user guessing.
        """
        seams_from_width = max(0, source.width - carve_to.width)
        if seams_from_width > 0:
            fewest_free_in_a_row = int((~keep_mask).sum(axis=1).min())
            if fewest_free_in_a_row < seams_from_width:
                self._warn(
                    f"The protect mask leaves only {fewest_free_in_a_row} unprotected pixels in its "
                    f"tightest row, but {seams_from_width} must be removed from every row. Part of "
                    f"the protected area will be carved. Shrink the mask or the size change."
                )
        seams_from_height = max(0, source.height - carve_to.height)
        if seams_from_height > 0:
            fewest_free_in_a_column = int((~keep_mask).sum(axis=0).min())
            if fewest_free_in_a_column < seams_from_height:
                self._warn(
                    f"The protect mask leaves only {fewest_free_in_a_column} unprotected pixels in its "
                    f"tightest column, but {seams_from_height} must be removed from every column. Part "
                    f"of the protected area will be carved. Shrink the mask or the size change."
                )

    def _resolve_target_size(self, source: Size) -> Size:
        resize_mode = self.get_parameter_value("resize_mode")
        match resize_mode:
            case ResizeMode.WIDTH_HEIGHT:
                target_width = self.get_parameter_value("target_width")
                target_height = self.get_parameter_value("target_height")
                return Size(width=max(1, int(target_width)), height=max(1, int(target_height)))
            case ResizeMode.ASPECT_RATIO:
                target_ratio = parse_aspect_ratio(self.get_parameter_value("aspect_ratio"))
                if target_ratio >= 1:
                    return Size(width=source.width, height=max(1, round(source.width / target_ratio)))
                return Size(width=max(1, round(source.height * target_ratio)), height=source.height)
            case _:
                msg = f"Unknown resize mode: {resize_mode!r}"
                raise ValueError(msg)

    def _update_visibility(self) -> None:
        resize_mode = self.get_parameter_value("resize_mode")
        if resize_mode == ResizeMode.ASPECT_RATIO:
            self.hide_parameter_by_name(["target_width", "target_height"])
            self.show_parameter_by_name("aspect_ratio")
        else:
            self.show_parameter_by_name(["target_width", "target_height"])
            self.hide_parameter_by_name("aspect_ratio")
