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

from seam_carving_nodes_library.utils import load_pil_image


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

        self.add_parameter(
            ParameterImage(
                name="input_image",
                tooltip="The image to work on. Transparency is flattened: seam carving outputs opaque images.",
                ui_options={"clickable_file_browser": True, "expander": True},
            )
        )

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
