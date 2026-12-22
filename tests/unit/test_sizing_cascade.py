"""The preset <-> width/height <-> ratio cascade, cribbed from the Aspect Ratio node."""

import pytest

from seam_carving_nodes_library.seam_carve_resize import SeamCarveResize


def test_pixel_preset_sets_dimensions_and_ratio() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("preset", "1536x640 (12:5)")

    assert node.get_parameter_value("target_width") == 1536
    assert node.get_parameter_value("target_height") == 640
    assert node.get_parameter_value("ratio_str") == "12:5"
    assert node.parameter_output_values["output_width"] == 1536
    assert node.parameter_output_values["output_height"] == 640


def test_ratio_preset_keeps_larger_side_and_stays_selected() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("target_width", 1600)
    node.set_parameter_value("target_height", 1200)
    node.set_parameter_value("preset", "16:9 landscape")

    assert node.get_parameter_value("target_width") == 1600
    assert node.get_parameter_value("target_height") == 900
    assert node.get_parameter_value("ratio_str") == "16:9"
    assert node.get_parameter_value("preset") == "16:9 landscape"


def test_hand_edited_width_updates_ratio_and_flips_to_custom() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("preset", "1024x1024 (1:1)")
    node.set_parameter_value("target_width", 2048)

    assert node.get_parameter_value("ratio_str") == "2:1"
    assert node.get_parameter_value("preset") == "Custom"
    assert node.parameter_output_values["output_width"] == 2048


def test_hand_edited_ratio_recalculates_dimensions() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("target_width", 1920)
    node.set_parameter_value("target_height", 1920)
    node.set_parameter_value("ratio_str", "16:9")

    assert node.get_parameter_value("target_width") == 1920
    assert node.get_parameter_value("target_height") == 1080
    assert node.get_parameter_value("preset") == "Custom"
    assert node.parameter_output_values["output_height"] == 1080


def test_ratio_outputs_track_the_sizing_cascade() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("target_width", 1920)
    node.set_parameter_value("target_height", 1920)
    node.set_parameter_value("ratio_str", "16:9")

    assert node.parameter_output_values["output_ratio_str"] == "16:9"
    assert node.parameter_output_values["output_ratio_decimal"] == pytest.approx(16 / 9)

    node.set_parameter_value("preset", "1536x640 (12:5)")
    assert node.parameter_output_values["output_ratio_str"] == "12:5"
    assert node.parameter_output_values["output_ratio_decimal"] == pytest.approx(12 / 5)


def test_portrait_ratio_anchors_the_larger_side_to_height() -> None:
    node = SeamCarveResize("n")
    node.set_parameter_value("target_width", 1200)
    node.set_parameter_value("target_height", 800)
    node.set_parameter_value("ratio_str", "9:16")

    assert node.get_parameter_value("target_height") == 1200
    assert node.get_parameter_value("target_width") == 675
