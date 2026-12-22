"""Seam Carve Resize: change an image's size or aspect ratio without distorting, cropping, or padding.

The sizing surface (preset <-> width/height <-> ratio cascade, fractional internals, live output
size) is cribbed from the standard library's Aspect Ratio node, by its author's direction, so the
two nodes feel the same. Copied rather than imported because a library cannot import another
library's helpers.
"""

from enum import StrEnum
from math import gcd
from typing import Any, ClassVar, NamedTuple

import numpy as np
from griptape_nodes.exe_types.core_types import NodeMessageResult, Parameter, ParameterGroup, ParameterMode
from griptape_nodes.exe_types.node_types import BaseNode
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.traits.button import Button, ButtonDetailsMessagePayload
from griptape_nodes.traits.options import Options
from PIL import Image

from seam_carving_nodes_library.base_seam_carve_node import BaseSeamCarveNode
from seam_carving_nodes_library.carve_plan import GrowMode, Size, plan_carve
from seam_carving_nodes_library.utils import image_value_to_url, load_mask_as_bool, load_pil_image

MAX_DIMENSION = 8192  # 8K DCI is 8192x4320; the node allows up to 8K x 8K

RATIO_PART_COUNT = 2


class SeamQuality(StrEnum):
    BEST = "best - cleaner edges, slightly slower"
    FAST = "fast - slightly quicker, rougher edges"


# The seam-carving package's energy modes behind each quality choice.
SEAM_QUALITY_TO_ENERGY_MODE = {
    SeamQuality.BEST: "forward",
    SeamQuality.FAST: "backward",
}


class AspectRatioPreset(NamedTuple):
    """An aspect ratio preset with optional pixel dimensions and aspect ratio."""

    width: int | None
    height: int | None
    aspect_width: int | None
    aspect_height: int | None


CUSTOM_PRESET_NAME = "Custom"

# Copied from the standard library's Aspect Ratio node so both nodes offer the same vocabulary.
# Format: preset_name -> (width, height, aspect_width, aspect_height); pixel presets carry
# dimensions, ratio-only presets carry just the ratio, Custom carries None.
ASPECT_RATIO_PRESETS: dict[str, tuple[int | None, int | None, int | None, int | None] | None] = {
    CUSTOM_PRESET_NAME: None,
    # Pixel-based presets (common resolutions)
    "1024x1024 (1:1)": (1024, 1024, 1, 1),
    "1152x896 (9:7)": (1152, 896, 9, 7),
    "896x1152 (7:9)": (896, 1152, 7, 9),
    "1344x768 (7:4)": (1344, 768, 7, 4),
    "768x1344 (4:7)": (768, 1344, 4, 7),
    "1216x832 (19:13)": (1216, 832, 19, 13),
    "832x1216 (13:19)": (832, 1216, 13, 19),
    "1536x640 (12:5)": (1536, 640, 12, 5),
    "640x1536 (5:12)": (640, 1536, 5, 12),
    # Model-native presets
    "SD15_512x512 (1:1)": (512, 512, 1, 1),
    "SDXL_1024x1024 (1:1)": (1024, 1024, 1, 1),
    "Flux_768x768 (1:1)": (768, 768, 1, 1),
    # Ratio-only presets (no pixel dimensions)
    "1:1 square": (None, None, 1, 1),
    "2:1 landscape": (None, None, 2, 1),
    "3:1 landscape": (None, None, 3, 1),
    "3:2 landscape": (None, None, 3, 2),
    "4:1 landscape": (None, None, 4, 1),
    "4:3 landscape": (None, None, 4, 3),
    "5:1 landscape": (None, None, 5, 1),
    "5:4 landscape": (None, None, 5, 4),
    "7:5 landscape": (None, None, 7, 5),
    "16:9 landscape": (None, None, 16, 9),
    "16:10 landscape": (None, None, 16, 10),
    "19:9 landscape": (None, None, 19, 9),
    "20:9 landscape": (None, None, 20, 9),
    "21:9 landscape": (None, None, 21, 9),
    "22:9 landscape": (None, None, 22, 9),
    "24:9 landscape": (None, None, 24, 9),
    "32:9 landscape": (None, None, 32, 9),
    "1:2 portrait": (None, None, 1, 2),
    "1:3 portrait": (None, None, 1, 3),
    "1:4 portrait": (None, None, 1, 4),
    "1:5 portrait": (None, None, 1, 5),
    "2:3 portrait": (None, None, 2, 3),
    "3:4 portrait": (None, None, 3, 4),
    "4:5 portrait": (None, None, 4, 5),
    "5:6 portrait": (None, None, 5, 6),
    "5:7 portrait": (None, None, 5, 7),
    "5:8 portrait": (None, None, 5, 8),
    "6:7 portrait": (None, None, 6, 7),
    "7:8 portrait": (None, None, 7, 8),
    "8:9 portrait": (None, None, 8, 9),
    "9:10 portrait": (None, None, 9, 10),
    "9:16 portrait": (None, None, 9, 16),
    "9:19 portrait": (None, None, 9, 19),
    "9:20 portrait": (None, None, 9, 20),
    "9:21 portrait": (None, None, 9, 21),
    "9:22 portrait": (None, None, 9, 22),
    "9:24 portrait": (None, None, 9, 24),
    "9:32 portrait": (None, None, 9, 32),
    "10:11 portrait": (None, None, 10, 11),
    "11:12 portrait": (None, None, 11, 12),
    "12:13 portrait": (None, None, 12, 13),
    "13:14 portrait": (None, None, 13, 14),
    "14:15 portrait": (None, None, 14, 15),
    "15:16 portrait": (None, None, 15, 16),
}

# Common ratios snapped to when fractional internals are close (0.1% tolerance), as in the
# Aspect Ratio node, so 1365.33 x 768 still reads as 16:9.
COMMON_RATIOS = [
    (16, 9),
    (9, 16),
    (4, 3),
    (3, 4),
    (21, 9),
    (9, 21),
    (16, 10),
    (10, 16),
    (3, 2),
    (2, 3),
    (5, 4),
    (4, 5),
    (1, 1),
]
COMMON_RATIO_TOLERANCE = 0.001


def validate_ratio_str(ratio_str: str) -> str | None:
    """Validate 'W:H' ratio strings; returns an error message or None. As the Aspect Ratio node."""
    if not ratio_str or ":" not in ratio_str:
        if not ratio_str:
            return "Ratio string cannot be empty."
        return f"Invalid ratio format '{ratio_str}' - expected format 'width:height' (e.g., '16:9')."
    parts = ratio_str.split(":")
    if len(parts) != RATIO_PART_COUNT:
        return f"Invalid ratio format '{ratio_str}' - expected exactly two parts separated by ':' (e.g., '16:9')."
    try:
        aspect_width = int(parts[0].strip())
        aspect_height = int(parts[1].strip())
    except ValueError as e:
        return f"Invalid ratio format '{ratio_str}' - both parts must be integers: {e}."
    if aspect_width <= 0 or aspect_height <= 0:
        return f"Invalid aspect ratio {aspect_width}:{aspect_height} - values must be positive."
    return None


class SeamCarveResize(BaseSeamCarveNode):
    """Resize to a new size or aspect ratio by removing low-detail pixel paths.

    Subjects keep their proportions while the background absorbs the size change. A classic
    deterministic algorithm (Avidan & Shamir 2007) — no AI model, runs locally.
    """

    DEFAULT_OUTPUT_FILENAME: ClassVar[str] = "seam_carve_resize.png"

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        if not self._updating_lock and any(parameter is p for p in self._sizing_parameters):
            self._updating_lock = True
            try:
                if parameter is self._preset_parameter:
                    self._handle_preset_change(value)
                elif parameter is self._target_width_parameter:
                    self._handle_width_change(value)
                elif parameter is self._target_height_parameter:
                    self._handle_height_change(value)
                elif parameter is self._ratio_str_parameter:
                    self._handle_ratio_str_change(value)
            finally:
                self._publish_output_size()
                self._updating_lock = False
        if any(parameter is p for p in self._growth_input_parameters):
            self._update_when_growing_enabled()
        return super().after_value_set(parameter, value)

    def after_incoming_connection(
        self, source_node: BaseNode, source_parameter: Parameter, target_parameter: Parameter
    ) -> None:
        if any(target_parameter is p for p in self._growth_input_parameters):
            self._connected_growth_inputs.append(target_parameter)
            self._update_when_growing_enabled()
        return super().after_incoming_connection(source_node, source_parameter, target_parameter)

    def after_incoming_connection_removed(
        self, source_node: BaseNode, source_parameter: Parameter, target_parameter: Parameter
    ) -> None:
        self._connected_growth_inputs = [
            connected for connected in self._connected_growth_inputs if connected is not target_parameter
        ]
        self._update_when_growing_enabled()
        return super().after_incoming_connection_removed(source_node, source_parameter, target_parameter)

    def validate_before_node_run(self) -> list[Exception] | None:
        exceptions: list[Exception] = []

        ratio_str = self.get_parameter_value("ratio_str")
        if ratio_str is not None:
            ratio_error = validate_ratio_str(ratio_str)
            if ratio_error:
                exceptions.append(ValueError(ratio_error))

        for parameter in (self._target_width_parameter, self._target_height_parameter):
            value = self.get_parameter_value(parameter.name)
            if value is None or value < 1 or value > MAX_DIMENSION:
                msg = f"'{parameter.display_name}' must be between 1 and {MAX_DIMENSION}, got {value}."
                exceptions.append(ValueError(msg))

        if exceptions:
            details = "; ".join(str(e) for e in exceptions)
            self._set_status_results(was_successful=False, result_details=f"FAILURE: Validation failed: {details}")
            return exceptions
        return None

    def _setup_parameters(self) -> None:
        self._updating_lock = False
        self._source_size_cache: dict[str, Size] = {}
        self._connected_growth_inputs: list[Parameter] = []

        with ParameterGroup(name="Dimensions") as dimensions_group:
            self._preset_parameter = ParameterString(
                name="preset",
                display_name="Preset",
                default_value="1024x1024 (1:1)",
                allowed_modes={ParameterMode.PROPERTY},
                tooltip=(
                    "Pick a target size or aspect ratio preset, or **Custom** to set your own.\n\n"
                    "- Pixel presets set the width and height directly\n"
                    "- Ratio presets keep the current size and retarget the ratio\n\n"
                    "Editing the width, height, or ratio by hand switches back to Custom."
                ),
                traits={Options(choices=list(ASPECT_RATIO_PRESETS.keys()))},
            )

            self._target_width_parameter = ParameterInt(
                name="target_width",
                display_name="Width",
                default_value=1024,
                min_val=1,
                max_val=MAX_DIMENSION,
                tooltip=f"Output width in pixels (**1–{MAX_DIMENSION}**, up to 8K). Editing it updates the ratio.",
            )

            # Fractional internals preserve exact ratios across integer rounding, as in Aspect Ratio.
            self._internal_width_float_parameter = ParameterFloat(
                name="internal_width_float",
                tooltip="Internal fractional width for precise aspect ratio calculations",
                default_value=None,
                allowed_modes={ParameterMode.PROPERTY},
                settable=False,
                hide=True,
                min_val=0,
                max_val=MAX_DIMENSION,
            )

            self._target_height_parameter = ParameterInt(
                name="target_height",
                display_name="Height",
                default_value=1024,
                min_val=1,
                max_val=MAX_DIMENSION,
                tooltip=f"Output height in pixels (**1–{MAX_DIMENSION}**, up to 8K). Editing it updates the ratio.",
            )

            self._internal_height_float_parameter = ParameterFloat(
                name="internal_height_float",
                tooltip="Internal fractional height for precise aspect ratio calculations",
                default_value=None,
                allowed_modes={ParameterMode.PROPERTY},
                settable=False,
                hide=True,
                min_val=0,
                max_val=MAX_DIMENSION,
            )

            self._ratio_str_parameter = ParameterString(
                name="ratio_str",
                display_name="Aspect Ratio",
                default_value="1:1",
                placeholder_text="16:9",
                tooltip=(
                    "Aspect ratio as `width:height` (e.g. `16:9`).\n\n"
                    "Editing it recalculates the width and height, keeping the larger side. "
                    "The **scan button** reads the size and ratio from the input image instead."
                ),
                traits={
                    Button(
                        icon="scan",
                        size="icon",
                        variant="secondary",
                        on_click=self._on_use_image_size_clicked,
                        tooltip="Set width, height, and ratio from the input image",
                    )
                },
            )
        self.add_node_element(dimensions_group)

        self._when_growing_parameter = ParameterString(
            name="when_growing",
            display_name="When Growing",
            default_value=GrowMode.STRETCH,
            tooltip=(
                "What fills the extra space when the output is **larger** than the input "
                "(ignored when shrinking):\n\n"
                "- **stretch background**: duplicate low-detail pixel paths. Nothing is lost, and "
                "protected areas stay solid.\n"
                "- **trim edges**: remove pixel paths from the other side instead — a content-aware "
                "crop — then scale up. Parts of the image are discarded."
            ),
        )
        self._when_growing_parameter.add_trait(Options(choices=list(GrowMode)))
        self.add_parameter(self._when_growing_parameter)

        self._seam_quality_parameter = ParameterString(
            name="seam_quality",
            display_name="Seam Quality",
            default_value=SeamQuality.BEST,
            tooltip=(
                "How carefully seams are chosen:\n\n"
                "- **best** looks at what removing a seam would create (*forward energy*) — "
                "cleaner edges on most images\n"
                "- **fast** only scores existing detail (*backward energy*) — slightly quicker, "
                "can leave jagged edges"
            ),
        )
        self._seam_quality_parameter.add_trait(Options(choices=list(SeamQuality)))
        self.add_parameter(self._seam_quality_parameter)

        self._add_editable_mask_parameter(
            name="protect_mask",
            tooltip=(
                "Optional mask of areas the carve must leave intact — **white (or bright) areas are "
                "protected**.\n\n"
                "Hover the image and use the mask button to view or paint it over the input image. "
                "A mask at a different size is stretched to fit.\n\n"
                "*When shrinking a lot, a mask can be impossible to honor fully; the node warns in "
                "its result details when that happens.*"
            ),
        )

        with ParameterGroup(name="Output Size", ui_options={"collapsed": True}) as output_size_group:
            self._output_width_parameter = ParameterInt(
                name="output_width",
                display_name="Output Width",
                settable=False,
                default_value=1024,
                tooltip="Width the carved image will have, updated live as you change the settings",
                allowed_modes={ParameterMode.OUTPUT},
            )
            self._output_height_parameter = ParameterInt(
                name="output_height",
                display_name="Output Height",
                settable=False,
                default_value=1024,
                tooltip="Height the carved image will have, updated live as you change the settings",
                allowed_modes={ParameterMode.OUTPUT},
            )
            self._output_ratio_str_parameter = ParameterString(
                name="output_ratio_str",
                display_name="Output Ratio",
                settable=False,
                default_value="1:1",
                tooltip="Final aspect ratio as a string (e.g. `16:9`), updated live",
                allowed_modes={ParameterMode.OUTPUT},
            )
            self._output_ratio_decimal_parameter = ParameterFloat(
                name="output_ratio_decimal",
                display_name="Output Ratio (Decimal)",
                settable=False,
                default_value=1.0,
                tooltip="Final aspect ratio as a decimal (width / height), updated live",
                allowed_modes={ParameterMode.OUTPUT},
            )
        self.add_node_element(output_size_group)

        self._sizing_parameters = [
            self._preset_parameter,
            self._target_width_parameter,
            self._target_height_parameter,
            self._ratio_str_parameter,
        ]
        self._growth_input_parameters = [self._input_image_parameter, *self._sizing_parameters]

    def _carve_image(self, pil_image: Image.Image) -> Image.Image:
        source = Size(width=pil_image.width, height=pil_image.height)
        target = self._resolve_target_size()
        # Re-publish the live outputs: workflow loading sets values without the cascade running.
        self._publish_output_size()
        when_growing = self.get_parameter_value("when_growing")
        plan = plan_carve(source, target, grow_mode=when_growing)
        seam_quality = self.get_parameter_value("seam_quality")
        energy_mode = SEAM_QUALITY_TO_ENERGY_MODE.get(seam_quality, "forward")

        if plan.scale_before is not None:
            self._log(f"[scaling to {plan.scale_before.width}x{plan.scale_before.height}]")
            pil_image = pil_image.resize(plan.scale_before, Image.Resampling.LANCZOS)

        if plan.carve_to is not None:
            inserting = plan.carve_to.width > pil_image.width or plan.carve_to.height > pil_image.height
            verb = "inserting" if inserting else "removing"
            self._log(
                f"[{verb} {plan.seam_count} seams to reach {plan.carve_to.width}x{plan.carve_to.height}, "
                f"{energy_mode} energy]"
            )
            pil_image = self._carve(pil_image, plan.carve_to, energy_mode)
        else:
            self._log("[aspect ratio unchanged; no carving needed]")

        if plan.scale_after is not None:
            self._log(f"[scaling to {plan.scale_after.width}x{plan.scale_after.height}]")
            pil_image = pil_image.resize(plan.scale_after, Image.Resampling.LANCZOS)

        return pil_image

    def _carve(self, pil_image: Image.Image, carve_to: Size, energy_mode: str) -> Image.Image:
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
            energy_mode=energy_mode,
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

    def _resolve_target_size(self) -> Size:
        target_width = self.get_parameter_value(self._target_width_parameter.name)
        target_height = self.get_parameter_value(self._target_height_parameter.name)
        return Size(width=max(1, int(target_width)), height=max(1, int(target_height)))

    # ── Sizing cascade, cribbed from the Aspect Ratio node ─────────────────────────────────

    def _publish_output_size(self) -> None:
        """Keep the live output size and ratio in step with the sizing parameters."""
        target = self._resolve_target_size()
        ratio = self._calculate_ratio(target.width, target.height)
        if ratio[1] == 0:
            ratio_decimal = 0.0
        else:
            ratio_decimal = ratio[0] / ratio[1]
        self.parameter_output_values[self._output_width_parameter.name] = target.width
        self.parameter_output_values[self._output_height_parameter.name] = target.height
        self.parameter_output_values[self._output_ratio_str_parameter.name] = f"{ratio[0]}:{ratio[1]}"
        self.parameter_output_values[self._output_ratio_decimal_parameter.name] = ratio_decimal

    def _handle_preset_change(self, preset_name: str) -> None:
        """Apply a preset to the working parameters; Custom leaves them alone."""
        matched_preset_name = None
        for key in ASPECT_RATIO_PRESETS:
            if key.lower() == str(preset_name).lower():
                matched_preset_name = key
                break
        if matched_preset_name == CUSTOM_PRESET_NAME:
            return
        if matched_preset_name is None:
            msg = f"Unknown preset '{preset_name}'."
            raise ValueError(msg)
        preset_value = ASPECT_RATIO_PRESETS[matched_preset_name]
        if preset_value is None:
            msg = f"Preset '{matched_preset_name}' cannot be applied (only '{CUSTOM_PRESET_NAME}' can be None)."
            raise ValueError(msg)
        preset = AspectRatioPreset(*preset_value)

        if preset.width is not None and preset.height is not None:
            self.set_parameter_value(self._internal_width_float_parameter.name, float(preset.width))
            self.set_parameter_value(self._internal_height_float_parameter.name, float(preset.height))
            self.set_parameter_value(self._target_width_parameter.name, preset.width)
            self.set_parameter_value(self._target_height_parameter.name, preset.height)
            if preset.aspect_width is not None and preset.aspect_height is not None:
                self.set_parameter_value(
                    self._ratio_str_parameter.name, f"{preset.aspect_width}:{preset.aspect_height}"
                )
        elif preset.aspect_width is not None and preset.aspect_height is not None:
            self._apply_ratio(preset.aspect_width, preset.aspect_height, set_preset_custom=False)

    def _handle_width_change(self, width: int) -> None:
        self.set_parameter_value(self._internal_width_float_parameter.name, None)
        self.set_parameter_value(self._internal_height_float_parameter.name, None)
        height = self.get_parameter_value(self._target_height_parameter.name)
        self._handle_dimension_change(width, height)

    def _handle_height_change(self, height: int) -> None:
        self.set_parameter_value(self._internal_width_float_parameter.name, None)
        self.set_parameter_value(self._internal_height_float_parameter.name, None)
        width = self.get_parameter_value(self._target_width_parameter.name)
        self._handle_dimension_change(width, height)

    def _handle_dimension_change(self, width: int | None, height: int | None) -> None:
        """A hand-edited dimension updates the ratio readout and flips the preset to Custom."""
        if width is None or height is None or width < 1 or height < 1:
            msg = f"Cannot calculate ratio from dimensions {width}x{height}."
            raise ValueError(msg)
        ratio = self._calculate_ratio(width, height)
        self.set_parameter_value(self._ratio_str_parameter.name, f"{ratio[0]}:{ratio[1]}")
        self.set_parameter_value(self._preset_parameter.name, CUSTOM_PRESET_NAME)

    def _handle_ratio_str_change(self, ratio_str: str) -> None:
        """A hand-edited ratio recalculates the dimensions and flips the preset to Custom."""
        ratio_error = validate_ratio_str(ratio_str)
        if ratio_error:
            raise ValueError(ratio_error)
        parts = ratio_str.split(":")
        self._apply_ratio(int(parts[0].strip()), int(parts[1].strip()), set_preset_custom=True)

    def _apply_ratio(self, aspect_width: int, aspect_height: int, *, set_preset_custom: bool) -> None:
        """Recalculate dimensions for a ratio, keeping the larger current side as the anchor."""
        current_width = self.get_parameter_value(self._target_width_parameter.name)
        current_height = self.get_parameter_value(self._target_height_parameter.name)

        width_is_primary = aspect_width >= aspect_height
        if width_is_primary:
            new_width, new_height, width_float, height_float = self._calculate_dimensions_from_primary(
                current_width, current_height, aspect_width, aspect_height
            )
        else:
            new_height, new_width, height_float, width_float = self._calculate_dimensions_from_primary(
                current_height, current_width, aspect_height, aspect_width
            )
        self.set_parameter_value(self._internal_width_float_parameter.name, width_float)
        self.set_parameter_value(self._internal_height_float_parameter.name, height_float)

        if new_width < 1 or new_height < 1:
            msg = f"Failed to calculate valid dimensions from ratio {aspect_width}:{aspect_height}. Got {new_width}x{new_height}."
            raise ValueError(msg)

        self.set_parameter_value(self._target_width_parameter.name, new_width)
        self.set_parameter_value(self._target_height_parameter.name, new_height)
        self.set_parameter_value(self._ratio_str_parameter.name, f"{aspect_width}:{aspect_height}")
        if set_preset_custom:
            self.set_parameter_value(self._preset_parameter.name, CUSTOM_PRESET_NAME)

    def _calculate_dimensions_from_primary(
        self, primary_dimension: int | None, secondary_dimension: int | None, primary_aspect: int, secondary_aspect: int
    ) -> tuple[int, int, float, float]:
        """Dimensions from the primary side and the ratio; floats preserve fractional precision."""
        has_valid_primary = primary_dimension is not None and primary_dimension >= 1
        has_valid_secondary = secondary_dimension is not None and secondary_dimension >= 1
        if not has_valid_primary and not has_valid_secondary:
            msg = "Cannot calculate dimensions: both current width and height are missing or invalid."
            raise ValueError(msg)

        if has_valid_primary and has_valid_secondary:
            larger_dimension = max(primary_dimension, secondary_dimension)  # type: ignore[type-var]
            new_primary_float = float(larger_dimension)
        elif has_valid_primary:
            new_primary_float = float(primary_dimension)  # type: ignore[arg-type]
        else:
            new_primary_float = float(secondary_dimension) * primary_aspect / secondary_aspect  # type: ignore[arg-type]
        new_secondary_float = new_primary_float * secondary_aspect / primary_aspect
        return (int(new_primary_float), int(new_secondary_float), new_primary_float, new_secondary_float)

    def _calculate_ratio(self, width: int, height: int) -> tuple[int, int]:
        """GCD-reduced ratio, snapping to common ratios when fractional internals say so."""
        width_float = self.get_parameter_value(self._internal_width_float_parameter.name)
        height_float = self.get_parameter_value(self._internal_height_float_parameter.name)
        if width_float is not None and height_float is not None and height_float != 0:
            ratio_decimal = width_float / height_float
            for ratio_w, ratio_h in COMMON_RATIOS:
                expected_decimal = ratio_w / ratio_h
                if abs(ratio_decimal - expected_decimal) / expected_decimal < COMMON_RATIO_TOLERANCE:
                    return (ratio_w, ratio_h)
        divisor = gcd(width, height)
        return (width // divisor, height // divisor)

    # ── Growth confidence and image-size helpers ────────────────────────────────────────────

    def _update_when_growing_enabled(self) -> None:
        """Grey out `when_growing` when the resize can confidently never grow the image.

        Confident means every value that decides growth is local: no incoming connections on the
        image or sizing parameters, a readable input image, and a target no larger than the
        source in either dimension. Any doubt leaves the parameter enabled.
        """
        enabled = True
        if not self._connected_growth_inputs:
            source = self._known_source_size()
            if source is not None:
                target = self._resolve_target_size()
                if target.width <= source.width and target.height <= source.height:
                    enabled = False
        if self._when_growing_parameter.settable != enabled:
            self._when_growing_parameter.settable = enabled

    def _known_source_size(self) -> Size | None:
        """The input image's pixel size, when it can be read locally; None means unknown."""
        input_value = self.get_parameter_value(self._input_image_parameter.name)
        if input_value is None:
            return None
        try:
            url = image_value_to_url(input_value)
        except ValueError:
            return None
        cached = self._source_size_cache.get(url)
        if cached is not None:
            return cached
        try:
            image = load_pil_image(input_value)
        except (ValueError, OSError):
            return None
        size = Size(width=image.width, height=image.height)
        self._source_size_cache[url] = size
        return size

    def _on_use_image_size_clicked(
        self,
        button: Button,  # noqa: ARG002
        button_details: ButtonDetailsMessagePayload,
    ) -> NodeMessageResult | None:
        """Scan button: set width, height, and ratio from the input image."""
        source = self._known_source_size()
        if source is None:
            return NodeMessageResult(
                success=False,
                details="No readable input image to take the size from.",
                response=button_details,
            )
        self._updating_lock = True
        try:
            self.set_parameter_value(self._internal_width_float_parameter.name, None)
            self.set_parameter_value(self._internal_height_float_parameter.name, None)
            self.set_parameter_value(self._target_width_parameter.name, source.width)
            self.set_parameter_value(self._target_height_parameter.name, source.height)
            ratio = self._calculate_ratio(source.width, source.height)
            self.set_parameter_value(self._ratio_str_parameter.name, f"{ratio[0]}:{ratio[1]}")
            self.set_parameter_value(self._preset_parameter.name, CUSTOM_PRESET_NAME)
            for parameter in self._sizing_parameters:
                self.publish_update_to_parameter(parameter.name, self.get_parameter_value(parameter.name))
        finally:
            self._publish_output_size()
            self._updating_lock = False
        self._update_when_growing_enabled()
        return NodeMessageResult(
            success=True,
            details=f"Set size to {source.width}x{source.height} ({ratio[0]}:{ratio[1]})",
            response=button_details,
        )
