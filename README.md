# Griptape Nodes Seam Carving Library

Resize images and remove objects with **seam carving** — a classic image algorithm that removes
(or inserts) the least noticeable paths of pixels, one at a time. Subjects keep their shape and
proportions while the background absorbs the change.

**This is not AI.** Seam carving (Avidan & Shamir, 2007) is deterministic and runs entirely on
your machine: the same image and settings always produce the same result, nothing is generated,
and no credits or network calls are involved.

## Nodes

### Seam Carve Resize

Change an image's size or aspect ratio without the usual trade-offs of plain resizing:

| Plain resize gives you | Seam Carve Resize instead |
| --- | --- |
| `stretch` distorts subjects | subjects keep their proportions |
| `fill` crops content away | nothing is cropped |
| `fit` adds letterbox padding | the image fills the frame |

- **Resize Mode**: an exact `Target Width` x `Target Height`, or an `Aspect Ratio` (`16:9` or `1.77`).
- **Grow Mode**: used only when the image grows. `stretch background` (default) duplicates
  low-detail pixel paths, so nothing is lost and protected areas stay solid. `trim edges` removes
  pixel paths from the other side instead — a content-aware crop — then scales up.
- **Energy**: how the algorithm scores which pixels to remove. `forward` usually gives cleaner
  edges; `backward` is slightly faster.
- **Protect Mask** (optional): paint white over areas the carve must leave intact. Open the mask
  view on the parameter to see the mask overlaid on the input image, or paint it right there —
  the same mask editing as the `Paint Mask` node. When shrinking,
  a mask can be impossible to honor fully — removing N seams takes N pixels from every row (or
  column), so a row that is almost entirely protected will still be carved. The node warns in its
  result details when that happens.

The node combines uniform scaling with carving automatically, so seams only ever absorb the
aspect-ratio difference, computed at the smaller of the source and target sizes. Resizing without
an aspect-ratio change is a plain high-quality scale.

### Seam Carve Remove Object

Erase a masked object; the background closes over the gap.

- **Object Mask**: paint the object to remove in white.
- **Protect Mask** (optional): areas the carve must not touch.
- **Restore Size** (on by default): removing an object makes the image narrower by the object's
  width; this grows it back to the original size afterward.

Works best when the surroundings are not too busy — on complex backgrounds the closed-over area
can show seams. That is the algorithm's honest trade-off, not a model hallucinating.

## Installation

In the Griptape Nodes editor, open **Settings → Libraries** and add this library by its path or
repository URL. The first run installs the library's dependencies (including `numba`, which is
why these nodes live in their own opt-in library rather than the standard one) and JIT-compiles
on first use, so expect the very first carve to take a few extra seconds.

## Notes and limitations

- Output is PNG. Transparency is flattened before carving; results are opaque.
- The carve itself runs as a single call, so there is no progress percentage during it; the
  node's Logs show each phase (scale, carve, save).
- Large carves take time: cost grows with both the number of seams (how much the aspect ratio
  changes) and the image size.

## Credits

- Algorithm: ["Seam Carving for Content-Aware Image Resizing"](https://dl.acm.org/doi/10.1145/1275808.1276390), Avidan & Shamir, SIGGRAPH 2007.
- Implementation: the [`seam-carving`](https://github.com/li-plus/seam-carving) package by Jiahao Li (MIT license).
