"""Shared shell for the seam carving nodes: image in, carved image out, logs, status."""

from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any, ClassVar

from griptape.artifacts import ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterGroup, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.retained_mode.griptape_nodes import logger
from PIL import Image

from seam_carving_nodes_library.utils import image_value_to_url, load_pil_image


class BaseSeamCarveNode(SuccessFailureNode, ABC):
    """Base for nodes that carve an input image and save the result.

    Subclasses add their parameters in `_setup_parameters` and do the work in `_carve_image`,
    returning the finished PIL image. Everything else — input loading, saving through the
    project's output situation, logs, and success/failure status — lives here. A warning added
    with `_warn` shows in the result details, so it reaches users who never open the Logs group.
    """

    DEFAULT_OUTPUT_FILENAME: ClassVar[str] = "output.png"

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)
        self._warnings: list[str] = []
        # Masks whose editor mask view overlays them on the input image. The editor keys that
        # overlay off `source_image_url` in the mask artifact's meta (as Paint Mask does), so
        # this node keeps that meta pointed at the current input image. Subclasses add theirs
        # with _add_editable_mask_parameter.
        self._editable_mask_parameters: list[Parameter] = []

        self._input_image_parameter = ParameterImage(
            name="input_image",
            tooltip="The image to work on.\n\n**Note:** transparency is flattened — seam carving outputs opaque images.",
            ui_options={"clickable_file_browser": True, "expander": True},
        )
        self.add_parameter(self._input_image_parameter)

        self._setup_parameters()

        self.add_parameter(
            ParameterImage(
                name="output",
                allowed_modes={ParameterMode.OUTPUT},
                tooltip="The carved image",
                ui_options={"pulse_on_run": True, "expander": True},
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename=self.DEFAULT_OUTPUT_FILENAME,
        )
        self._output_file.add_parameter()

        with ParameterGroup(name="Logs") as logs_group:
            Parameter(
                name="logs",
                type="str",
                tooltip="What the carve did, step by step",
                ui_options={"multiline": True, "placeholder_text": "Logs"},
                allowed_modes={ParameterMode.OUTPUT},
            )
        logs_group.ui_options = {"hide": True}
        self.add_node_element(logs_group)

        self._create_status_parameters(
            result_details_tooltip="Details about the seam carving result",
            result_details_placeholder="Details on the seam carving will be presented here.",
            parameter_group_initially_collapsed=True,
        )

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        if parameter is self._input_image_parameter and value is not None:
            self._refresh_mask_overlays()
        elif value is not None and any(parameter is mask for mask in self._editable_mask_parameters):
            self._attach_mask_overlay_meta(parameter, value)
        return super().after_value_set(parameter, value)

    def process(self) -> AsyncResult[None]:
        self._clear_execution_status()
        self.parameter_output_values["output"] = None
        self.parameter_output_values["logs"] = ""

        input_image = self.get_parameter_value("input_image")
        if input_image is None:
            error = RuntimeError("Attempted to seam carve, but no input image was provided.")
            self._set_status_results(was_successful=False, result_details=f"FAILURE: {error}")
            self._handle_failure_exception(error)
            return

        try:
            yield lambda: self._run_carve(input_image)
        except Exception as e:
            self._set_status_results(was_successful=False, result_details=f"FAILURE: {e}")
            self._handle_failure_exception(e)

    @abstractmethod
    def _setup_parameters(self) -> None:
        """Add the node's own parameters, between the input image and the output."""

    @abstractmethod
    def _carve_image(self, pil_image: Image.Image) -> Image.Image:
        """Do the carve and return the finished image."""

    def _run_carve(self, input_image: Any) -> None:
        self._warnings = []
        pil_image = load_pil_image(input_image)
        self._log(f"[loaded {pil_image.width}x{pil_image.height}]")
        if pil_image.mode != "RGB":
            self._log(f"[flattening {pil_image.mode} to RGB]")
            pil_image = pil_image.convert("RGB")

        result_image = self._carve_image(pil_image)

        self._log("[saving]")
        self.parameter_output_values["output"] = self._save_image(result_image)

        summary = f"{pil_image.width}x{pil_image.height} -> {result_image.width}x{result_image.height}"
        if self._warnings:
            summary += "\nWARNING: " + "\nWARNING: ".join(self._warnings)
        logger.info(f"{self.__class__.__name__} '{self.name}': {summary}")
        self._set_status_results(was_successful=True, result_details=f"SUCCESS: {summary}")

    def _save_image(self, image: Image.Image) -> ImageUrlArtifact:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        destination = self._output_file.build_file()
        saved = destination.write_bytes(buffer.getvalue())
        return ImageUrlArtifact(saved.location)

    def _log(self, line: str) -> None:
        self.append_value_to_parameter("logs", line + "\n")

    def _warn(self, message: str) -> None:
        self._warnings.append(message)
        self._log(f"[warning: {message}]")
        logger.warning(f"{self.__class__.__name__} '{self.name}': {message}")

    def _add_editable_mask_parameter(self, name: str, tooltip: str) -> ParameterImage:
        """Add a mask parameter whose editor mask view overlays it on the input image."""
        mask_parameter = ParameterImage(
            name=name,
            tooltip=tooltip,
            edit_mask=True,
            ui_options={"clickable_file_browser": True, "expander": True, "edit_mask_paint_mask": True},
        )
        self.add_parameter(mask_parameter)
        self._editable_mask_parameters.append(mask_parameter)
        return mask_parameter

    def _refresh_mask_overlays(self) -> None:
        """Re-point every mask's overlay meta after the input image changes."""
        for mask_parameter in self._editable_mask_parameters:
            mask_value = self.get_parameter_value(mask_parameter.name)
            if mask_value is not None:
                self._attach_mask_overlay_meta(mask_parameter, mask_value)

    def _attach_mask_overlay_meta(self, mask_parameter: Parameter, mask_value: Any) -> None:
        """Set `source_image_url` in the mask artifact's meta so the editor overlays it on the input.

        Idempotent: setting the rebuilt artifact re-enters `after_value_set`, and the meta check
        stops the recursion once the meta is current. Artifact normalization passes an artifact
        with meta through unchanged, so the meta survives the set.
        """
        input_value = self.get_parameter_value(self._input_image_parameter.name)
        if input_value is None:
            return
        try:
            source_url = image_value_to_url(input_value)
        except ValueError:
            return

        if isinstance(mask_value, dict):
            mask_url = mask_value.get("value")
            existing_meta = mask_value.get("meta") or mask_value.get("metadata") or {}
        elif isinstance(mask_value, str):
            mask_url = mask_value
            existing_meta = {}
        else:
            mask_url = getattr(mask_value, "value", None)
            existing_meta = getattr(mask_value, "meta", None) or {}
        if not isinstance(mask_url, str) or not mask_url:
            return
        if not isinstance(existing_meta, dict):
            existing_meta = {}
        if existing_meta.get("source_image_url") == source_url:
            return

        overlay_artifact = ImageUrlArtifact(mask_url, meta={**existing_meta, "source_image_url": source_url})
        self.set_parameter_value(mask_parameter.name, overlay_artifact)
