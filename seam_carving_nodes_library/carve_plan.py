"""Pure planning for a seam-carve resize: which scales and carves to run, in what order.

Seam carving cost is (seams) x (pixels per seam), so the plan always carves at the smaller of
the source and target sizes and lets uniform scaling do the rest:

- Shrinking: uniform-scale down until the target is covered, then carve the overshoot away.
- Growing: retarget the aspect ratio at the source size, then one uniform scale to the target.
  How the aspect ratio is retargeted is the grow mode:
    - STRETCH: insert seams along the growing side. Nothing is lost; the background stretches,
      and a protect mask can always be honored.
    - TRIM: remove seams from the other side (a content-aware crop). Content outside the
      interesting areas is discarded.
- Same aspect ratio: no carving at all, just the uniform scale.
"""

from enum import StrEnum
from typing import NamedTuple


class Size(NamedTuple):
    width: int
    height: int


class GrowMode(StrEnum):
    STRETCH = "stretch background - keeps everything"
    TRIM = "trim edges - content-aware crop"


class CarvePlan(NamedTuple):
    """Steps for one resize. A None step is skipped.

    `carve_to` larger than the carve input means seam insertion; smaller means removal.
    """

    scale_before: Size | None
    carve_to: Size | None
    scale_after: Size | None
    seam_count: int


def plan_carve(source: Size, target: Size, grow_mode: GrowMode = GrowMode.STRETCH) -> CarvePlan:
    """Plan the cheapest scale/carve/scale sequence from `source` to `target`."""
    if source.width < 1 or source.height < 1:
        msg = f"Attempted to plan a resize from {source.width}x{source.height}. Failed because the source size must be at least 1x1."
        raise ValueError(msg)
    if target.width < 1 or target.height < 1:
        msg = f"Attempted to plan a resize to {target.width}x{target.height}. Failed because the target size must be at least 1x1."
        raise ValueError(msg)

    if source == target:
        return CarvePlan(scale_before=None, carve_to=None, scale_after=None, seam_count=0)

    cover_scale = max(target.width / source.width, target.height / source.height)

    if cover_scale > 1:
        match grow_mode:
            case GrowMode.STRETCH:
                return _plan_grow_stretch(source, target)
            case GrowMode.TRIM:
                return _plan_grow_trim(source, target)
            case _:
                msg = f"Unknown grow mode: {grow_mode!r}"
                raise ValueError(msg)

    # Shrinking (or equal area): scale down to cover the target, then carve the overshoot.
    covered = Size(
        width=max(target.width, round(source.width * cover_scale)),
        height=max(target.height, round(source.height * cover_scale)),
    )
    scale_before = covered if covered != source else None
    seam_count = (covered.width - target.width) + (covered.height - target.height)
    if seam_count == 0:
        # Same aspect ratio: a pure downscale.
        return CarvePlan(scale_before=scale_before, carve_to=None, scale_after=None, seam_count=0)
    return CarvePlan(scale_before=scale_before, carve_to=target, scale_after=None, seam_count=seam_count)


def _plan_grow_stretch(source: Size, target: Size) -> CarvePlan:
    """Insert seams along the growing side at the source size, then scale to the target."""
    source_aspect = source.width / source.height
    target_aspect = target.width / target.height
    if target_aspect > source_aspect:
        carve_to = Size(width=max(1, round(source.height * target_aspect)), height=source.height)
    else:
        carve_to = Size(width=source.width, height=max(1, round(source.width / target_aspect)))
    seam_count = (carve_to.width - source.width) + (carve_to.height - source.height)
    if seam_count == 0:
        # Same aspect ratio: a pure upscale.
        return CarvePlan(scale_before=None, carve_to=None, scale_after=target, seam_count=0)
    scale_after = target if target != carve_to else None
    return CarvePlan(scale_before=None, carve_to=carve_to, scale_after=scale_after, seam_count=seam_count)


def _plan_grow_trim(source: Size, target: Size) -> CarvePlan:
    """Remove seams from the non-growing side at the source size, then scale to the target."""
    fit_scale = min(source.width / target.width, source.height / target.height)
    carve_to = Size(
        width=min(source.width, max(1, round(target.width * fit_scale))),
        height=min(source.height, max(1, round(target.height * fit_scale))),
    )
    seam_count = (source.width - carve_to.width) + (source.height - carve_to.height)
    if seam_count == 0:
        # Same aspect ratio: a pure upscale.
        return CarvePlan(scale_before=None, carve_to=None, scale_after=target, seam_count=0)
    return CarvePlan(scale_before=None, carve_to=carve_to, scale_after=target, seam_count=seam_count)
