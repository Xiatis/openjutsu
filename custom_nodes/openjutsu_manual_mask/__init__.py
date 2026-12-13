"""H3 Manual Mask: draws the character mask Openjutsu's mask editor made (lib/track.ts), one clip at a time, on the CPU.

The editor sends each keyframe's shape (polygon and brush strokes, 0..1 coordinates) and, per frame of the part,
the keyframes to draw there with their weight and their tracked transform. A pixel is masked where the weighted
sum is at least 0.5. Install: copy or link this folder into ComfyUI/custom_nodes and restart ComfyUI.
"""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def draw_shape(shape, w, h):
    image = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(image)
    if len(shape["polygon"]) >= 3:
        draw.polygon([(x * w, y * h) for x, y in shape["polygon"]], fill=255)
    for stroke in shape["strokes"]:
        r, fill = stroke["size"] * w / 2, 0 if stroke["erase"] else 255
        points = [(x * w, y * h) for x, y in stroke["points"]]
        if len(points) > 1:
            draw.line(points, fill=fill, width=max(1, round(2 * r)))
        for x, y in points:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255)


def warp(mask, affine, w, h):
    """The keyframe mask moved by an affine that maps keyframe 0..1 coordinates to this frame's."""
    a, b, c, d, e, f = affine
    m = torch.tensor([[a, b], [d, e]], dtype=torch.float64)
    t = m @ torch.ones(2, dtype=torch.float64) + 2 * torch.tensor([c, f], dtype=torch.float64) - 1  # the same map in -1..1
    inv = torch.linalg.inv(m)
    theta = torch.cat([inv, (-inv @ t)[:, None]], 1).float()[None]  # per output pixel, where to read
    grid = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
    return F.grid_sample(mask[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]


def finite(*values):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def parse(mask_json):
    data = json.loads(mask_json)
    keyframes, frames = data["keyframes"], data["frames"]
    for shape in keyframes:
        if not all(finite(*p) and len(p) == 2 for p in shape["polygon"]):
            raise ValueError("Manual mask: invalid polygon point.")
        for s in shape["strokes"]:
            if not (finite(s["size"]) and 0 < s["size"] <= 2 and all(finite(*p) and len(p) == 2 for p in s["points"])):
                raise ValueError("Manual mask: invalid brush stroke.")
    for entries in frames:
        for entry in entries:
            if not (len(entry) == 8 and finite(*entry) and entry[0] == int(entry[0]) and 0 <= entry[0] < len(keyframes)):
                raise ValueError("Manual mask: invalid frame entry.")
            if abs(entry[2] * entry[6] - entry[3] * entry[5]) < 1e-6:
                raise ValueError("Manual mask: a tracked transform collapsed the shape.")
    return keyframes, frames


class H3ManualMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE", {"tooltip": "This clip's frames; sets the frame count and SAM's pixel scale."}),
                             "mask_json": ("STRING", {"multiline": True}),
                             "start_frame": ("INT", {"default": 0, "min": 0, "max": 0x7fffffff}),
                             "width": ("INT", {"default": 576, "min": 1}), "height": ("INT", {"default": 1024, "min": 1})}}

    RETURN_TYPES = ("MASK",)
    FUNCTION = "build"
    CATEGORY = "conditioning/minimax/context_loop"
    DESCRIPTION = "The character mask from Openjutsu's manual mask editor: keyframed shapes carried by its tracker. No model, CPU only."

    def build(self, images, mask_json, start_frame, width, height):
        # Like H3PaintedEditArea: the output canvas shape (Source Slice's centre crop) at the frames' pixel scale.
        n, fh, fw = images.shape[:3]
        scale = max(fh, fw) / max(width, height)
        h, w = max(1, round(height * scale)), max(1, round(width * scale))
        keyframes, frames = parse(mask_json)
        drawn = {}
        out = torch.zeros(n, h, w)
        for i in range(n):
            f = start_frame + i
            total = torch.zeros(h, w)
            for entry in frames[f] if f < len(frames) else []:
                k = int(entry[0])
                if k not in drawn:
                    drawn[k] = draw_shape(keyframes[k], w, h)
                total += entry[1] * warp(drawn[k], entry[2:], w, h)
            out[i] = (total >= 0.5 - 1e-4).float()
        return (out,)


NODE_CLASS_MAPPINGS = {"H3ManualMask": H3ManualMask}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ManualMask": "H3 Manual Mask (Openjutsu editor)"}
