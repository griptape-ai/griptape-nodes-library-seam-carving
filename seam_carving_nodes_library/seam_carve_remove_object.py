"""Seam Carve Remove Object: erase a masked object by carving seams through it."""

from typing import ClassVar

import numpy as np
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from PIL import Image

from seam_carving_nodes_library.base_seam_carve_node import BaseSeamCarveNode
from seam_carving_nodes_library.carve_plan import Size
from seam_carving_nodes_library.utils import load_mask_as_bool


class SeamCarveRemoveObject(BaseSeamCarveNode):
    """Remove a masked object by carving seams through it until it is gone.

    The background closes over the removed area. A classic deterministic algorithm — no AI
    model, no generative fill, runs locally. Works best when the surroundings are not too busy.
    """

    DEFAULT_OUTPUT_FILENAME: ClassVar[str] = "remove_object.png"

    def _setup_parameters(self) -> None:
        self.add_parameter(
            ParameterImage(
                name="object_mask",
                tooltip=(
                    "Mask of the object to remove. White (or bright) areas are removed. A mask at a "
                    "different size is stretched to fit the image."
                ),
                ui_options={"clickable_file_browser": True, "expander": True},
            )
        )
        self.add_parameter(
            ParameterImage(
                name="protect_mask",
                tooltip=("Optional mask of areas the carve must leave intact. White (or bright) areas are protected."),
                ui_options={"clickable_file_browser": True, "expander": True},
            )
        )
        self.add_parameter(
            ParameterBool(
                name="restore_size",
                default_value=True,
                tooltip=(
                    "Removing an object makes the image narrower by the object's width. On: grow the "
                    "image back to its original size afterward. Off: keep the narrower result."
                ),
            )
        )

    def _carve_image(self, pil_image: Image.Image) -> Image.Image:
        object_mask_value = self.get_parameter_value("object_mask")
        if object_mask_value is None:
            msg = "Attempted to remove an object, but no object mask was provided. Connect or pick a mask image."
            raise ValueError(msg)

        source = Size(width=pil_image.width, height=pil_image.height)
        drop_mask = load_mask_as_bool(object_mask_value, source)
        if not drop_mask.any():
            msg = (
                "Attempted to remove an object, but the object mask has no bright areas. "
                "Paint the object to remove in white."
            )
            raise ValueError(msg)

        keep_mask = self._load_protect_mask(source)

        # Deferred import: seam_carving pulls in numba + llvmlite, whose first import JIT-compiles
        # for several seconds; loading it at module import would stall the first node drop.
        import seam_carving

        self._log(f"[removing object covering {int(drop_mask.sum())} pixels]")
        carved = seam_carving.remove_object(np.asarray(pil_image), drop_mask=drop_mask, keep_mask=keep_mask)
        result = Image.fromarray(carved)
        self._log(f"[object removed; image is now {result.width}x{result.height}]")

        restore_size = self.get_parameter_value("restore_size")
        if restore_size and (result.width, result.height) != (source.width, source.height):
            self._log(f"[growing back to {source.width}x{source.height}]")
            grown = seam_carving.resize(np.asarray(result), (source.width, source.height), energy_mode="forward")
            result = Image.fromarray(grown)

        return result

    def _load_protect_mask(self, size: Size) -> np.ndarray | None:
        mask_value = self.get_parameter_value("protect_mask")
        if mask_value is None:
            return None
        mask = load_mask_as_bool(mask_value, size)
        self._log(f"[protecting {int(mask.sum())} masked pixels]")
        return mask
