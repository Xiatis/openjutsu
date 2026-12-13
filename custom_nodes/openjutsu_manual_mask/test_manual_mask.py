"""Run with ComfyUI's Python:  python_embeded\\python.exe custom_nodes\\openjutsu_manual_mask\\test_manual_mask.py"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openjutsu_manual_mask import H3ManualMask  # noqa: E402

square = {"polygon": [[0.2, 0.2], [0.4, 0.2], [0.4, 0.4], [0.2, 0.4]], "strokes": []}
moved = [0, 1, 1, 0, 0.3, 0, 1, 0.1]  # keyframe 0 moved right by 0.3 and down by 0.1
data = {"keyframes": [square], "frames": [[[0, 1, 1, 0, 0, 0, 1, 0]], [moved], [[0, 0.4, 1, 0, 0, 0, 1, 0]], []]}
images = torch.zeros(4, 100, 100, 3)
(mask,) = H3ManualMask().build(images, json.dumps(data), 0, 100, 100)

assert mask.shape == (4, 100, 100)
assert mask[0, 30, 30] == 1 and mask[0, 30, 60] == 0, "keyframe drawn in place"
assert mask[1, 40, 60] == 1 and mask[1, 30, 30] == 0, "moved by its transform"
assert mask[2].sum() == 0, "weight below one half draws nothing"
assert mask[3].sum() == 0, "frames without entries are empty"
area = mask[0].sum().item()
assert 350 < area < 450, area

# brush: an eraser stroke cuts a line through the square; start_frame picks the clip's frames
data["keyframes"][0]["strokes"] = [{"erase": True, "size": 0.04, "points": [[0.2, 0.3], [0.4, 0.3]]}]
(mask,) = H3ManualMask().build(images[:2], json.dumps(data), 1, 100, 100)
assert mask[0, 40, 60] == 0 and mask[0, 34, 60] == 1, "erased band moves with the shape"
assert mask[1].sum() == 0

# a portrait canvas on landscape frames keeps the frames' pixel scale
(mask,) = H3ManualMask().build(torch.zeros(1, 90, 160, 3), json.dumps(data), 0, 576, 1024)
assert mask.shape == (1, 160, 90), mask.shape
print("ok")
