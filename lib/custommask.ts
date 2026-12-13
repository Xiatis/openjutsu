// Manual mask for Simple motion transfer: SAM goes, and a mask the user made takes its place, either a
// black-and-white mask video (white = the character to replace) or the mask editor's keyframes (H3ManualMask node,
// custom_nodes/openjutsu_manual_mask). The edit mask still grows by Grow Mask With Blur, and the grey mannequin
// uses the same mask. Works on workflows/simple.api.json as exported or after pruneSimple; the file is never changed.

import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { NODES, isLink, suffixRunName, type ApiGraph } from "./simple.ts";

// Node ids in workflows/simple.api.json that only exist for SAM: the model, the person track and its masks,
// the hat fix and the face track shown on the mannequin (No lip-sync keeps its muted audio and prompt).
const SAM = { model: "23", target: "24", track: "38", peopleMask: "39", mannequinMask: "40", faces: ["69", "70", "71"] };
const SAM_FRAMES = "35"; // source frames at SAM's 1008 px: the mask is sized to these, so Grow Mask keeps its pixel scale
const SAM_CLIP_FRAMES = "36"; // the same, this clip only
const CLIP_START = "33"; // output 1: this clip's first frame
const CURRENT = "29"; // output 6: this clip's frame count
const MANNEQUIN = "41";

export const MASK_VIDEO = "mask_video";
export const MASK_VERSION = "mask_run_name";

function replaceSam(source: ApiGraph, mask: [string, number], version: string, add: (graph: ApiGraph) => void): ApiGraph {
  const graph: ApiGraph = structuredClone(source);
  for (const id of [SAM.model, SAM.target, SAM.track, SAM.peopleMask, SAM.mannequinMask, ...SAM.faces, ...NODES.hat]) delete graph[id];
  delete graph[MANNEQUIN].inputs.faces;
  delete graph[MANNEQUIN].inputs.face_size;
  add(graph);
  graph[NODES.growMask].inputs.mask = mask;
  // size only sets the mannequin's blur; the whole mask as size means the soft (close-up) blur, as Object swap's Background mode does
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

export function useMaskVideo(source: ApiGraph, version = "v1"): ApiGraph {
  return replaceSam(source, ["mask_clip_mask", 0], version, (graph) => {
    graph[MASK_VIDEO] = { class_type: "VHS_LoadVideo", inputs: { video: "", force_rate: 24, custom_width: 0, custom_height: 0, frame_load_cap: 0,
      skip_first_frames: 0, select_every_nth: 1, format: "None" }, _meta: { title: "Character mask video (white = replace)" } };
    graph.mask_size = { class_type: "GetImageSize", inputs: { image: [SAM_FRAMES, 0] }, _meta: { title: "Mask size (SAM's 1008 px frames)" } };
    graph.mask_scaled = { class_type: "ImageScale", inputs: { image: [MASK_VIDEO, 0], upscale_method: "bilinear", width: ["mask_size", 0], height: ["mask_size", 1], crop: "center" },
      _meta: { title: "Mask video at 1008 px" } };
    graph.mask_clip = { class_type: "ImageFromBatch", inputs: { image: ["mask_scaled", 0], batch_index: [CLIP_START, 1], length: [CURRENT, 6] },
      _meta: { title: "Mask frames for this clip" } };
    graph.mask_clip_mask = { class_type: "ImageToMask", inputs: { image: ["mask_clip", 0], channel: "red" }, _meta: { title: "Character mask" } };
  });
}

// maskJson: the editor's ManualMask (lib/track.ts), frames counted from the start of the part.
export function useManualMask(source: ApiGraph, maskJson: string): ApiGraph {
  const version = createHash("sha1").update(maskJson).digest("hex").slice(0, 10);
  return replaceSam(source, ["manual_mask", 0], version, (graph) => {
    graph.manual_mask = { class_type: "H3ManualMask", inputs: { images: [SAM_CLIP_FRAMES, 0], mask_json: maskJson, start_frame: [CLIP_START, 1],
      width: [NODES.plan, 1], height: [NODES.plan, 2] }, _meta: { title: "Character mask (manual keyframes)" } };
  });
}

// The editor's mask as sent with the form: checked here for shape, and again by the node for every number.
export function parseManualMask(value: FormDataEntryValue | null): string | undefined {
  if (value === null || value === "") return undefined;
  const mask = JSON.parse(String(value));
  const ok = Array.isArray(mask?.keyframes) && Array.isArray(mask?.frames) && mask.keyframes.length <= 1000
    && mask.frames.every((entries: unknown) => Array.isArray(entries) && entries.every((e) => Array.isArray(e) && e.length === 8 && e.every(Number.isFinite)))
    && mask.frames.some((entries: unknown[]) => entries.length);
  if (!ok) throw new Error("The character mask is invalid or empty. Draw the character on at least one keyframe.");
  return JSON.stringify(mask);
}

// Content hash of an uploaded mask video, for the run name: a new mask never resumes from clips made with the old one.
export async function fileHash(path: string) {
  const hash = createHash("sha1");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest("hex").slice(0, 10);
}
