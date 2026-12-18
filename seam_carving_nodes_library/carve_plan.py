"""Pure planning for a seam-carve resize: which scales and carves to run, in what order.

Seam carving cost is (seams removed) x (pixels per seam), so the plan always carves at the
smaller of the source and target sizes and lets uniform scaling do the rest:

- Enlarging: carve the aspect-ratio difference away at the source size, then one uniform
  upscale to the target. Carving after upscaling would multiply both factors.
- Shrinking: uniform-scale down until the target is covered, then carve the overshoot.
- Same aspect ratio: no carving at all, just the uniform scale.
"""

from typing import NamedTuple


class Size(NamedTuple):
    width: int
    height: int


class CarvePlan(NamedTuple):
    """Steps for one resize. A None step is skipped."""

    scale_before: Size | None
    carve_to: Size | None
    scale_after: Size | None
    seam_count: int


def plan_carve(source: Size, target: Size) -> CarvePlan:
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
        # Enlarging: retarget the aspect ratio at the source size, then scale up.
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
