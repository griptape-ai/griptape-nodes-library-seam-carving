# Griptape Nodes Seam Carving Library

Resize images and remove objects with **seam carving** — a classic image algorithm that removes
(or inserts) the least noticeable paths of pixels, one at a time. Subjects keep their shape and
proportions while the background absorbs the change.

<!-- Screenshot: "Widen the Castle" node from the "Seam Carving README Showcase" workflow,
     before (600x407) and after (900x407) side by side. -->
![Widening an image: the tower and walker are untouched while sky and grass grow](readme_images/hero_widen_castle.png)

**This is not AI.** Seam carving (Avidan & Shamir, SIGGRAPH 2007) is deterministic and runs
entirely on your machine: the same image and settings always produce the same result, nothing is
generated, and no credits or network calls are involved.

## What it does

### Change aspect ratio without distorting, cropping, or padding

A plain resize to a new aspect ratio makes you pick your poison: `stretch` distorts subjects,
`fill` crops content away, `fit` pads with letterboxing. `Seam Carve Resize` takes none of them —
low-detail pixel paths are removed (or duplicated, when growing), so subjects keep their exact
proportions and the image still fills the frame.

<!-- Screenshot: "Squeeze the Castle" node — 600x407 -> 350x407. -->
![Squeezing to a narrower frame: the tower keeps its shape while sky and grass compress](readme_images/squeeze_castle.png)

### Remove objects — no generative fill

`Seam Carve Remove Object` carves seams through a masked object until it is gone and the
background closes over the gap. Deterministic, local, and honest: on busy backgrounds the
closed-over area can show seams — a visible trade-off, not a model hallucinating.

<!-- Screenshot: "Remove the Bird, Protect the Girl" node — bird gone, beach seamless. -->
![Removing the bird from the classic beach photo; the girl is protected and untouched](readme_images/remove_bird.png)

### Protect what matters

Both nodes take a **protect mask**: paint white over anything the carve must leave intact. Hover
a mask parameter and use the mask button to open the mask view, where you paint the mask
**directly against the input image** — the same mask editing as the `Paint Mask` node.

<!-- Screenshot: the mask paint view open on the beach protect mask. -->
![Painting the protect mask directly against the input image in the mask view](readme_images/mask_paint_view.png)

<!-- Screenshot: "Squeeze the Shelf, Protect the Shoes" node — shelf shrinks, shoes keep shape. -->
![Shrinking a crowded shelf while every protected shoe keeps its shape](readme_images/protect_shoes.png)

Every screenshot above is reproducible: the images are the classic seam carving demo set (see
Credits), and each shot is one node with its inputs set — drop an image into `Seam Carve Resize`
or `Seam Carve Remove Object` and run.

## Nodes

### Seam Carve Resize

- **Dimensions**: a preset (the same size and ratio presets as the standard `Aspect Ratio`
  node), plus always-editable `Width`, `Height`, and `Aspect Ratio` fields that keep each other
  in step — edit any one and the others follow; hand edits flip the preset to Custom. The scan
  button reads the size from the input image.
- **Output Size** (collapsed by default): `Output Width`, `Output Height`, `Output Ratio`, and
  `Output Ratio (Decimal)` update live, before the node runs, and can feed downstream nodes.
- **When Growing**: used only when the image grows — and greyed out when the node can tell no
  growing will occur. `stretch background` (default) duplicates low-detail pixel paths, so
  nothing is lost and protected areas stay solid. `trim edges` removes pixel paths from the
  other side instead — a content-aware crop — then scales up.
- **Seam Quality**: `best` picks seams by what removing them would create (cleaner edges);
  `fast` scores existing detail only (slightly quicker).
- **Protect Mask** (optional): paint white over areas the carve must leave intact. When
  shrinking, a mask can be impossible to honor fully — removing N seams takes N pixels from
  every row (or column), so a row that is almost entirely protected will still be carved. The
  node warns in its result details when that happens.

The node combines uniform scaling with carving automatically, so seams only ever absorb the
aspect-ratio difference, computed at the smaller of the source and target sizes. Resizing without
an aspect-ratio change is a plain high-quality scale.

### Seam Carve Remove Object

- **Object Mask**: paint the object to remove in white.
- **Protect Mask** (optional): areas the carve must not touch.
- **Restore Size**: removing an object makes the image narrower by the object's width. Choose
  whether to stretch back to the original size (one even scale, usually invisible — the
  default), rebuild with inserted seams (subjects keep their exact shape, smooth areas may
  visibly repeat), or keep the narrower carved size.

## Installation

In the Griptape Nodes editor, open **Settings → Libraries** and add this library by its path or
repository URL. The first run installs the library's dependencies (including `numba`, which is
why these nodes live in their own opt-in library rather than the standard one) and JIT-compiles
on first use, so expect the very first carve to take a few extra seconds.

## Notes and limitations

- Output is PNG, named for the node (`seam_carve_resize.png`, `seam_carve_remove_object.png`).
  Transparency is flattened before carving; results are opaque.
- The carve itself runs as a single call, so there is no progress percentage during it; the
  node's Logs show each phase (scale, carve, save).
- Large carves take time: cost grows with both the number of seams (how much the aspect ratio
  changes) and the image size.

## Credits

- Algorithm: ["Seam Carving for Content-Aware Image Resizing"](https://dl.acm.org/doi/10.1145/1275808.1276390), Avidan & Shamir, SIGGRAPH 2007.
- Implementation: the [`seam-carving`](https://github.com/li-plus/seam-carving) package by Jiahao Li (MIT license).
- Example images: the classic seam carving demo set from the
  [`seam-carving` package's figures](https://github.com/li-plus/seam-carving/tree/master/fig);
  the castle is [Broadway Tower by Newton2](https://commons.wikimedia.org/wiki/File:Broadway_tower_edit.jpg)
  (CC BY 2.5).
