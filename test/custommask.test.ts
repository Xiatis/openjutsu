import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { MASK_VIDEO, fileHash, useMaskVideo } from "../lib/custommask.ts";
import { NODES, pruneSimple, type ApiGraph } from "../lib/simple.ts";

const graph: ApiGraph = JSON.parse(readFileSync(new URL("../workflows/simple.api.json", import.meta.url), "utf8"));

test("the mask video replaces every SAM node, in the export and after pruning", () => {
  const pruned = pruneSimple(graph, { role: "", resolution: "480p", motion: 512, hatFix: false, noLipSync: false, margin: "normal", target: "person", seed: 1, clipSeconds: 6 });
  for (const g of [useMaskVideo(graph), useMaskVideo(pruned)]) {
    assert.deepEqual(Object.values(g).filter((n) => /^SAM3|^H3PeopleMask$|^CheckpointLoaderSimple$/.test(n.class_type)), []);
    assert.equal(g[MASK_VIDEO].class_type, "VHS_LoadVideo");
    assert.deepEqual(g[NODES.growMask].inputs.mask, ["mask_edit", 0]); // with the corner dot, never empty
    assert.deepEqual(g.mask_edit_frames.inputs, { image1: ["mask_first_dot", 0], image2: ["mask_rest", 0] });
    assert.deepEqual([g["41"].inputs.mask, g["41"].inputs.faces], [["mask_clip_mask", 0], undefined]);
    assert.deepEqual(g.mask_clip.inputs, { image: ["mask_scaled", 0], batch_index: ["33", 1], length: ["29", 6] });
  }
});

test("the mask version joins the run name", () => {
  const g = useMaskVideo(graph, "abc");
  const plan = Object.values(g).find((n) => n.class_type === "MiniMaxH3ChainPlanModern")!;
  assert.deepEqual(plan.inputs.run_name, ["mask_run_name", 0]);
  assert.equal(g.mask_run_name.inputs.string_b, "_mask_abc");
});

test("the mask file's content hash names the run", async () => {
  assert.match(await fileHash(fileURLToPath(new URL("../workflows/simple.api.json", import.meta.url))), /^[0-9a-f]{10}$/);
});
