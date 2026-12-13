// Writes workflows/simple_custommask.api.json from workflows/simple.api.json, for testing a mask video in ComfyUI by hand.
// Run again after pulling a new simple.api.json:  node --experimental-strip-types workflows/build/custommask_build.ts

import { readFileSync, writeFileSync } from "node:fs";
import { useMaskVideo } from "../../lib/custommask.ts";

const path = (name: string) => new URL(`../${name}.api.json`, import.meta.url);
const graph = useMaskVideo(JSON.parse(readFileSync(path("simple"), "utf8")));
writeFileSync(path("simple_custommask"), JSON.stringify(graph, null, 2) + "\n");
console.log(`simple_custommask.api.json: ${Object.keys(graph).length} nodes`);
