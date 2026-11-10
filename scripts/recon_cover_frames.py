#!/usr/bin/env python3
"""Frames for the Seeing Is Measuring web cover, from `recon_v1 render --cover`.

Reads <dir>/<seed>-{truth,base,opt*}.png and <seed>-cover.json, writes to <out>/:
  base.jpg              the part without its loose holes and counterbores
  opt<k>.png            each alternative's image, cropped to its group's box, feathered to transparent
  res-base-<g>.png      the residual (base - truth) in group g's box, as a signed colour
  res-opt<k>.png        the residual (base + alternative k - truth) in its group's box
  frames.json           every box, in frame pixels

The residual is encoded linearly, r = 0.5 + G d, g = 0.5, b = 0.5 - G d (d the sRGB difference,
model minus photograph): red where the model is brighter, blue where it is darker, grey where it
agrees. The encoding is linear in d, so blending residual images by amplitude gives the residual
of the blended image, exactly as the cover blends the pictures.
"""
import json, sys
import numpy as np
from PIL import Image

src, seed, out = sys.argv[1], sys.argv[2], sys.argv[3]
GAIN = 3.0
PAD = 36
FEATHER = 18
load = lambda n: np.asarray(Image.open(f"{src}/{seed}-{n}.png").convert("RGB"), dtype=np.float32) / 255.0
meta = json.load(open(f"{src}/{seed}-cover.json"))
truth, base = load("truth"), load("base")
opts = {o["option"]: load(f"opt{o['option']}") for o in meta["options"]}
H, W, _ = truth.shape
Image.fromarray(np.uint8(base * 255 + 0.5)).save(f"{out}/base.jpg", quality=92)

boxes = []
for gi, g in enumerate(meta["groups"]):
    diff = np.zeros((H, W), bool)
    for k in g:
        diff |= np.abs(opts[k] - base).max(axis=2) > 6 / 255
    ys, xs = np.nonzero(diff)
    x0, y0 = max(xs.min() - PAD, 0), max(ys.min() - PAD, 0)
    x1, y1 = min(xs.max() + PAD, W - 1), min(ys.max() + PAD, H - 1)
    box = [int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)]
    boxes.append(box)
    cw, ch = box[2], box[3]
    yy, xx = np.mgrid[0:ch, 0:cw]
    edge = np.minimum.reduce([xx, yy, cw - 1 - xx, ch - 1 - yy]).astype(np.float32)
    t = np.clip(edge / FEATHER, 0, 1)
    alpha = t * t * (3 - 2 * t)
    sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))

    def residual(img):
        d = (img[sl] - truth[sl]).mean(axis=2)
        rgb = np.stack([0.5 + GAIN * d, np.full_like(d, 0.5), 0.5 - GAIN * d], axis=2)
        return np.uint8(np.clip(rgb, 0, 1) * 255 + 0.5)

    Image.fromarray(residual(base)).save(f"{out}/res-base-{gi}.png")
    for k in g:
        rgba = np.dstack([np.uint8(opts[k][sl] * 255 + 0.5), np.uint8(alpha * 255 + 0.5)])
        Image.fromarray(rgba, "RGBA").save(f"{out}/opt{k}.png")
        Image.fromarray(residual(opts[k])).save(f"{out}/res-opt{k}.png")

json.dump({"seed": int(seed), "size": [W, H], "boxes": boxes, "gain": GAIN}, open(f"{out}/frames.json", "w"))
print(f"part {seed}: {len(boxes)} groups, boxes {boxes}")
