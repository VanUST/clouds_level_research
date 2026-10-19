# Figure prompt — what produces the measured height

A prompt kit for a generative image model. The figure must carry one idea:

> **The level is a measurement, the spatial structure is calibration, the response is a
> suppressed signal, and the scatter is the mismatch tail.**

Numbers to encode (from paper §8.1, Table 9; W32):

| term | value | share of the picture |
|---|---|---|
| level `μ` | ≈ 2000 m | the whole column — an order of magnitude above the rest |
| static `β` | 300–750 m ramp across the field | a tilt across the frame |
| temporal `α` | response ratio **0.19** | a nearly flat line against a steep reference |
| scatter `ε` | 230–365 m | a sparse heavy tail of outliers |

Do **not** ask a diffusion model to render these numbers: it will garble them. Generate the
composition with **no text** (Prompt B) and add the labels in post from the kit at the bottom.
If your model handles text well (Ideogram, Flux, DALL·E 3), Prompt A carries four short words.

---

## Prompt A — infographic, text-light (16:9)

> Flat vector scientific infographic on an off-white background, thin black rules, three-colour
> palette of indigo, amber and slate grey. A wide horizontal composition in four panels joined by
> thin connector lines.
> **Left:** a tall solid indigo vertical bar standing on a baseline, occupying almost the full
> height of the panel, labelled "LEVEL" at its foot.
> **Centre:** a square grid representing a camera field of view, filled with a smooth left-to-right
> amber gradient from pale to deep, with a thin diagonal line crossing it, labelled "CALIBRATION".
> **Right, upper:** a small time-series panel with two curves — a steep grey line rising from lower
> left to upper right, and a nearly flat indigo line running just above the horizontal axis,
> labelled "RESPONSE".
> **Right, lower:** a sparse scatter of small dark dots with a long thin tail trailing to the right,
> labelled "SCATTER".
> Clean geometric shapes, generous white space, no 3D, no drop shadows, no photographic texture,
> publication-figure style, sans-serif lettering.

## Prompt B — conceptual, no text (recommended, 3:2)

> A minimal scientific illustration, isometric view. At the lower left, a small black fisheye camera
> on a tripod points straight up. Above it, a flat translucent horizontal plane represents a cloud
> base at two kilometres, rendered as a soft grey-white sheet. A single vertical amber beam rises
> from the camera to the cloud plane, marking the measured height. Across the whole field of view,
> a broad diagonal ribbon of light tilts the plane by a few degrees, rendered as a smooth amber-to-
> slate gradient, suggesting a systematic calibration tilt rather than a physical slope. On the
> right edge, a thin vertical strip shows two miniature curves: one rising steeply in grey, one
> almost flat in indigo. A faint scatter of small dark particles drifts above the cloud plane.
> Muted palette, off-white background, thin linework, no text, no labels, no numbers, editorial
> science-journal aesthetic, high detail, clean composition.

## Prompt C — data-art poster (2:3 portrait, no text)

> A tall vertical data sculpture on a warm paper background. One dominant solid column rises from
> the bottom edge almost to the top, in deep indigo. Wrapped around its lower third, a fine amber
> lattice tilts gently, like a calibration grid seen in perspective. A single thin indigo thread
> runs horizontally across the whole image, almost perfectly level, while a grey thread beside it
> climbs steeply. A light dusting of small dark specks clusters near the top of the column. Minimal,
> geometric, risograph print texture, no text, no numbers, lots of negative space.

---

## Negative prompt (all variants)

> text, letters, numbers, words, watermark, signature, logo, clutter, 3D render, glossy plastic,
> lens flare, bokeh, photorealistic landscape, cartoon, infographic icons, arrows, gradients on
> text, distorted geometry, extra limbs

## Parameters

| setting | value |
|---|---|
| aspect ratio | A: 16:9 · B: 3:2 · C: 2:3 |
| style | flat vector / editorial illustration; **avoid** "photorealistic" |
| steps / guidance | default; raise guidance only if the four-panel structure collapses |
| seed | fix one once the composition is right, then vary only colour |

## Label kit (add in post — Figma, Illustrator, or matplotlib)

Place these as short sans-serif labels, no numbers on the image itself:

- **LEVEL** — *measured disparity, ≈ 2000 m*
- **CALIBRATION** — *u-ramp across the field, 300–750 m*
- **RESPONSE** — *cloud signal ×0.19*
- **SCATTER** — *mismatch tail, IQR 230–365 m*

Caption to run beneath it:

> What the estimate is made of. The height is set by the measured disparity (level); its variation
> across the image is a calibration ramp; its variation over time is the cloud signal, suppressed by
> a factor of five; the remainder is the mismatch tail. The level is an order of magnitude above
> every perturbation, and the perturbations are mutually comparable.

## Why this composition

It encodes the correction that matters: the calibration term is **not** the height, and it is not
even the largest perturbation — it is one of three terms of similar size, all an order of magnitude
below the level. An image that shows a single dominant "calibration" block would reproduce the
misreading the paper's §8.1 exists to prevent.
