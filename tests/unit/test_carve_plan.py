import pytest

from seam_carving_nodes_library.carve_plan import CarvePlan, Size, plan_carve


def test_same_size_is_a_no_op() -> None:
    plan = plan_carve(Size(800, 600), Size(800, 600))
    assert plan == CarvePlan(scale_before=None, carve_to=None, scale_after=None, seam_count=0)


def test_same_aspect_downscale_never_carves() -> None:
    plan = plan_carve(Size(1600, 1200), Size(800, 600))
    assert plan.scale_before == Size(800, 600)
    assert plan.carve_to is None
    assert plan.scale_after is None
    assert plan.seam_count == 0


def test_same_aspect_upscale_never_carves() -> None:
    plan = plan_carve(Size(800, 600), Size(1600, 1200))
    assert plan.scale_before is None
    assert plan.carve_to is None
    assert plan.scale_after == Size(1600, 1200)
    assert plan.seam_count == 0


def test_downscale_covers_then_carves_the_overshoot() -> None:
    # 1536x1024 -> 1024x1024: cover scale is 1 on height, so scale to 1536->?x1024 then carve width.
    plan = plan_carve(Size(1536, 1024), Size(1024, 1024))
    assert plan.scale_before is None  # already covers the target
    assert plan.carve_to == Size(1024, 1024)
    assert plan.scale_after is None
    assert plan.seam_count == 512


def test_downscale_with_scaling_carves_at_the_covered_size() -> None:
    # 3072x2048 -> 1024x1024: scale down to cover (1536x1024), then carve 512 width seams.
    plan = plan_carve(Size(3072, 2048), Size(1024, 1024))
    assert plan.scale_before == Size(1536, 1024)
    assert plan.carve_to == Size(1024, 1024)
    assert plan.scale_after is None
    assert plan.seam_count == 512


def test_upscale_carves_at_source_size_then_scales_up() -> None:
    # 1024x1024 -> 4000x3000: carve the 4:3 aspect at source size (1024x768), then scale up.
    plan = plan_carve(Size(1024, 1024), Size(4000, 3000))
    assert plan.scale_before is None
    assert plan.carve_to == Size(1024, 768)
    assert plan.scale_after == Size(4000, 3000)
    assert plan.seam_count == 256


def test_mixed_direction_uses_the_upscale_strategy() -> None:
    # 1000x1000 -> 1920x1080: width grows, so carve height at source size, then scale up.
    plan = plan_carve(Size(1000, 1000), Size(1920, 1080))
    assert plan.scale_before is None
    assert plan.carve_to is not None
    assert plan.carve_to.width == 1000
    assert plan.carve_to.height < 1000
    assert plan.scale_after == Size(1920, 1080)
    assert plan.seam_count == 1000 - plan.carve_to.height


def test_carve_dimensions_never_exceed_the_source() -> None:
    plan = plan_carve(Size(333, 777), Size(1234, 999))
    assert plan.carve_to is not None
    assert plan.carve_to.width <= 333
    assert plan.carve_to.height <= 777


def test_invalid_sizes_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1x1"):
        plan_carve(Size(0, 100), Size(100, 100))
    with pytest.raises(ValueError, match="at least 1x1"):
        plan_carve(Size(100, 100), Size(100, 0))
