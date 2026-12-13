import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { MASK_VIDEO, useManualMask, useMaskVideo } from "../lib/custommask.ts";
import { NODES, pruneSimple, type ApiGraph } from "../lib/simple.ts";

const graph: ApiGraph = JSON.parse(readFileSync(new URL("../workflows/simple.api.json", import.meta.url), "utf8"));

test("the mask video replaces every SAM node, in the export and after pruning", () => {
  const pruned = pruneSimple(graph, { role: "", resolution: "480p", motion: 512, hatFix: false, noLipSync: false, margin: "normal", target: "person", seed: 1, clipSeconds: 6 });
  for (const g of [useMaskVideo(graph), useMaskVideo(pruned)]) {
    assert.deepEqual(Object.values(g).filter((n) => /^SAM3|^H3PeopleMask$|^CheckpointLoaderSimple$/.test(n.class_type)), []);
    assert.equal(g[MASK_VIDEO].class_type, "VHS_LoadVideo");
    assert.deepEqual(g[NODES.growMask].inputs.mask, ["mask_clip_mask", 0]);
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

test("the editor's keyframes drive H3ManualMask, and a changed mask is a new run", () => {
  const a = useManualMask(graph, '{"keyframes":[],"frames":[]}'), b = useManualMask(graph, '{"keyframes":[],"frames":[[]]}');
  assert.deepEqual(a.manual_mask.inputs, { images: ["36", 0], mask_json: '{"keyframes":[],"frames":[]}', start_frame: ["33", 1], width: ["11", 1], height: ["11", 2] });
  assert.deepEqual(a[NODES.growMask].inputs.mask, ["manual_mask", 0]);
  assert.notEqual(a.mask_run_name.inputs.string_b, b.mask_run_name.inputs.string_b);
});
