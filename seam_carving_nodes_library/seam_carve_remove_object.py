"""Seam Carve Remove Object: erase a masked object by carving seams through it."""

from enum import StrEnum
from typing import ClassVar

import numpy as np
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.traits.options import Options
from PIL import Image

from seam_carving_nodes_library.base_seam_carve_node import BaseSeamCarveNode
from seam_carving_nodes_library.carve_plan import Size
from seam_carving_nodes_library.utils import load_mask_as_bool


class RestoreMode(StrEnum):
    STRETCH = "stretch back to original size - everything widens evenly, usually invisible"
    SEAMS = "rebuild to original size with seams - subjects keep their exact shape, background may repeat"
    KEEP = "keep the carved size - output is narrower than the input"


class SeamCarveRemoveObject(BaseSeamCarveNode):
    """Remove a masked object by carving seams through it until it is gone.

    The background closes over the removed area. A classic deterministic algorithm — no AI
    model, no generative fill, runs locally. Works best when the surroundings are not too busy.
    """

    DEFAULT_OUTPUT_FILENAME: ClassVar[str] = "seam_carve_remove_object.png"

    def _setup_parameters(self) -> None:
        self._add_editable_mask_parameter(
            name="object_mask",
            tooltip=(
                "Mask of the object to remove — **white (or bright) areas are removed**.\n\n"
                "Hover the image and use the mask button to view or paint it over the input image. "
                "A mask at a different size is stretched to fit."
            ),
        )
        self._add_editable_mask_parameter(
            name="protect_mask",
            tooltip=(
                "Optional mask of areas the carve must leave intact — **white (or bright) areas are "
                "protected**.\n\n"
                "Hover the image and use the mask button to view or paint it over the input image."
            ),
        )
        self._restore_mode_parameter = ParameterString(
            name="restore_size",
            display_name="Restore Size",
            default_value=RestoreMode.STRETCH,
            tooltip=(
                "Removing an object makes the image **narrower by the object's width**. "
                "What happens afterward:\n\n"
                "- **stretch back**: one uniform scale to the original size. Everything widens "
                "evenly — for small objects this is usually invisible.\n"
                "- **rebuild with seams**: duplicate low-detail pixel paths back to the original "
                "size. Subjects keep their exact shape, but smooth areas (skies, suns) can "
                "visibly repeat.\n"
                "- **keep the carved size**: no restore; the output stays narrower."
            ),
        )
        self._restore_mode_parameter.add_trait(Options(choices=list(RestoreMode)))
        self.add_parameter(self._restore_mode_parameter)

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

        restore_mode = self.get_parameter_value("restore_size")
        if (result.width, result.height) == (source.width, source.height):
            return result

        match restore_mode:
            case RestoreMode.STRETCH:
                self._log(f"[stretching back to {source.width}x{source.height}]")
                return result.resize(source, Image.Resampling.LANCZOS)
            case RestoreMode.SEAMS:
                self._log(f"[rebuilding to {source.width}x{source.height} with inserted seams]")
                # The protect mask resized to the carved size is approximate (removal shifted
                # pixels), but it still steers inserted seams away from protected subjects.
                carved_size = Size(width=result.width, height=result.height)
                rebuild_keep_mask = self._load_protect_mask(carved_size)
                grown = seam_carving.resize(
                    np.asarray(result),
                    (source.width, source.height),
                    energy_mode="forward",
                    keep_mask=rebuild_keep_mask,
                )
                return Image.fromarray(grown)
            case RestoreMode.KEEP:
                self._log("[keeping the carved size]")
                return result
            case _:
                msg = f"Unknown restore mode: {restore_mode!r}"
                raise ValueError(msg)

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
