// Mask video for Simple motion transfer: SAM goes, and a black-and-white mask video the user made
// (white = the character to replace) takes its place. The edit mask still grows by Grow Mask With Blur, and the grey
// mannequin uses the same mask. Works on workflows/simple.api.json as exported or after pruneSimple; the file is never changed.

import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { NODES, isLink, suffixRunName, type ApiGraph } from "./simple.ts";

// Node ids in workflows/simple.api.json that only exist for SAM: the model, the person track and its masks,
// the hat fix and the face track shown on the mannequin (No lip-sync keeps its muted audio and prompt).
const SAM = { model: "23", target: "24", track: "38", peopleMask: "39", mannequinMask: "40", faces: ["69", "70", "71"] };
const SAM_FRAMES = "35"; // source frames at SAM's 1008 px: the mask is sized to these, so Grow Mask keeps its pixel scale
const CLIP_START = "33"; // output 1: this clip's first frame
const CURRENT = "29"; // output 6: this clip's frame count
const MANNEQUIN = "41";

export const MASK_VIDEO = "mask_video";
export const MASK_VERSION = "mask_run_name";

export function useMaskVideo(source: ApiGraph, version = "v1"): ApiGraph {
  const graph: ApiGraph = structuredClone(source);
  for (const id of [SAM.model, SAM.target, SAM.track, SAM.peopleMask, SAM.mannequinMask, ...SAM.faces, ...NODES.hat]) delete graph[id];
  delete graph[MANNEQUIN].inputs.faces;
  delete graph[MANNEQUIN].inputs.face_size;

  graph[MASK_VIDEO] = { class_type: "VHS_LoadVideo", inputs: { video: "", force_rate: 24, custom_width: 0, custom_height: 0, frame_load_cap: 0,
    skip_first_frames: 0, select_every_nth: 1, format: "None" }, _meta: { title: "Character mask video (white = replace)" } };
  graph.mask_size = { class_type: "GetImageSize", inputs: { image: [SAM_FRAMES, 0] }, _meta: { title: "Mask size (SAM's 1008 px frames)" } };
  graph.mask_scaled = { class_type: "ImageScale", inputs: { image: [MASK_VIDEO, 0], upscale_method: "bilinear", width: ["mask_size", 0], height: ["mask_size", 1], crop: "center" },
    _meta: { title: "Mask video at 1008 px" } };
  graph.mask_clip = { class_type: "ImageFromBatch", inputs: { image: ["mask_scaled", 0], batch_index: [CLIP_START, 1], length: [CURRENT, 6] },
    _meta: { title: "Mask frames for this clip" } };
  graph.mask_clip_mask = { class_type: "ImageToMask", inputs: { image: ["mask_clip", 0], channel: "red" }, _meta: { title: "Character mask" } };

  // The edit latent refuses a clip whose mask is empty on every frame (no character in it), so the edit mask gets a
  // 2 px dot in the corner of each clip's first frame. From clip 2 on that frame is in the overlap held from the clip
  // before, so the dot changes nothing; in clip 1 a small corner is redrawn for a few frames.
  // ponytail: ImageBatch is deprecated in favour of BatchImagesNode; swap it in when ImageBatch goes.
  graph.mask_first = { class_type: "ImageFromBatch", inputs: { image: ["mask_clip", 0], batch_index: 0, length: 1 }, _meta: { title: "Mask, first frame" } };
  graph.mask_rest = { class_type: "ImageFromBatch", inputs: { image: ["mask_clip", 0], batch_index: 1, length: 4096 }, _meta: { title: "Mask, other frames" } };
  graph.mask_dot = { class_type: "EmptyImage", inputs: { width: 2, height: 2, batch_size: 1, color: 0xffffff }, _meta: { title: "Corner dot" } };
  graph.mask_first_dot = { class_type: "ImageCompositeMasked", inputs: { destination: ["mask_first", 0], source: ["mask_dot", 0], x: 0, y: 0, resize_source: false },
    _meta: { title: "First frame + corner dot (never an empty edit)" } };
  graph.mask_edit_frames = { class_type: "ImageBatch", inputs: { image1: ["mask_first_dot", 0], image2: ["mask_rest", 0] }, _meta: { title: "Edit mask frames" } };
  graph.mask_edit = { class_type: "ImageToMask", inputs: { image: ["mask_edit_frames", 0], channel: "red" }, _meta: { title: "Edit mask" } };

  graph[NODES.growMask].inputs.mask = ["mask_edit", 0];
  // size only sets the mannequin's blur; the whole mask as size means the soft (close-up) blur, as Object swap's Background mode does
  const mask: [string, number] = ["mask_clip_mask", 0];
  graph[MANNEQUIN].inputs.mask = mask;
  graph[MANNEQUIN].inputs.size = mask;
  // The Swap Plan's run name does not know the mask, so a changed mask must not resume from clips made with the old one.
  suffixRunName(graph, MASK_VERSION, `_mask_${version}`, "Mask version (change it after changing the mask)");

  for (const [id, node] of Object.entries(graph)) {
    for (const [name, value] of Object.entries(node.inputs)) {
      if (isLink(value) && !graph[value[0]]) throw new Error(`Node ${id}.${name} still links to removed node ${value[0]}.`);
    }
  }
  return graph;
}

// Content hash of an uploaded mask video, for the run name.
export async function fileHash(path: string) {
  const hash = createHash("sha1");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest("hex").slice(0, 10);
}
