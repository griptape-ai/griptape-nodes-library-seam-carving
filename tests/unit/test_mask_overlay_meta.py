from griptape.artifacts import ImageUrlArtifact

from seam_carving_nodes_library.seam_carve_remove_object import SeamCarveRemoveObject
from seam_carving_nodes_library.seam_carve_resize import SeamCarveResize

INPUT_URL = "{workspace_dir}/samples/scene.png"
MASK_URL = "{workspace_dir}/samples/mask.png"


def test_mask_set_after_input_gets_overlay_meta() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("input_image", INPUT_URL)
    node.set_parameter_value("protect_mask", MASK_URL)

    mask = node.get_parameter_value("protect_mask")
    assert isinstance(mask, ImageUrlArtifact)
    assert mask.value == MASK_URL
    assert mask.meta["source_image_url"] == INPUT_URL


def test_mask_set_before_input_gets_meta_when_input_arrives() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("protect_mask", MASK_URL)
    node.set_parameter_value("input_image", INPUT_URL)

    mask = node.get_parameter_value("protect_mask")
    assert isinstance(mask, ImageUrlArtifact)
    assert mask.meta["source_image_url"] == INPUT_URL


def test_input_change_repoints_overlay_meta_and_keeps_other_meta() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("input_image", INPUT_URL)
    node.set_parameter_value(
        "protect_mask", ImageUrlArtifact(MASK_URL, meta={"maskEdited": True, "source_image_url": "stale"})
    )
    node.set_parameter_value("input_image", "{workspace_dir}/samples/other.png")

    mask = node.get_parameter_value("protect_mask")
    assert mask.meta["source_image_url"] == "{workspace_dir}/samples/other.png"
    assert mask.meta["maskEdited"] is True


def test_remove_object_wires_both_masks() -> None:
    node = SeamCarveRemoveObject("n")
    node.set_parameter_value("input_image", INPUT_URL)
    node.set_parameter_value("object_mask", MASK_URL)
    node.set_parameter_value("protect_mask", "{workspace_dir}/samples/keep.png")

    assert node.get_parameter_value("object_mask").meta["source_image_url"] == INPUT_URL
    assert node.get_parameter_value("protect_mask").meta["source_image_url"] == INPUT_URL


def test_mask_without_input_image_is_left_alone() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("protect_mask", MASK_URL)

    assert node.get_parameter_value("protect_mask") == MASK_URL
