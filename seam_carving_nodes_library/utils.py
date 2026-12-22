"""Image and mask loading shared by the seam carving nodes."""

from io import BytesIO
from typing import Any

import numpy as np
from griptape_nodes.files.file import File, FileLoadError
from PIL import Image

from seam_carving_nodes_library.carve_plan import Size

MASK_THRESHOLD = 128


def image_value_to_url(value: Any) -> str:
    """Extract the URL or path string from an image parameter value.

    The value arrives as an ImageUrlArtifact, a serialized artifact dict, or a plain string.
    """
    if isinstance(value, dict):
        url = value.get("value")
    elif hasattr(value, "value"):
        url = value.value
    else:
        url = value
    if not isinstance(url, str) or not url:
        msg = "Attempted to read an image input. Failed because its value is not a usable URL or file path."
        raise ValueError(msg)
    return url


def load_pil_image(value: Any) -> Image.Image:
    """Load an image parameter value as a PIL image."""
    url = image_value_to_url(value)
    try:
        image_bytes = File(url).read_bytes()
    except FileLoadError as e:
        msg = f"Attempted to load the image from '{url}'. Failed because the file could not be read: {e}"
        raise ValueError(msg) from e
    return Image.open(BytesIO(image_bytes))


def load_mask_as_bool(value: Any, size: Size) -> np.ndarray:
    """Load a mask parameter value as a boolean array matching `size`.

    The mask is read as grayscale; pixels at or above half brightness count as inside the mask.
    A mask whose size differs from the image is resized to fit, so masks painted on a preview
    or produced at another resolution still line up.
    """
    mask_image = load_pil_image(value).convert("L")
    if mask_image.size != (size.width, size.height):
        mask_image = mask_image.resize((size.width, size.height), Image.Resampling.NEAREST)
    return np.asarray(mask_image) >= MASK_THRESHOLD
