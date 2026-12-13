import assert from "node:assert/strict";
import test from "node:test";
import { COVERED, MISSING, OFF, apply, buildMask, findCuts, track, type Frames, type Keyframe } from "../lib/track.ts";

const W = 160, H = 90;
// A textured blob at (cx, cy) on a flat background, the same texture every frame.
function frame(cx: number, cy: number, seed = 1) {
  const data = new Uint8Array(W * H).fill(seed === 1 ? 40 : 200);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x - cx, v = y - cy;
    if (u * u + v * v < 18 * 18) data[y * W + x] = 120 + 60 * Math.sin(u * 0.9) * Math.cos(v * 0.7) + 30 * Math.sin((u + v) * 0.35);
  }
  return data;
}
const moving = (n: number): Frames => ({ w: W, h: H, data: Array.from({ length: n }, (_, i) => frame(50 + 2 * i, 40 + i)) });
const box = (cx: number, cy: number, r = 16): Keyframe["polygon"] => [[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]].map(([x, y]) => [x / W, y / H]);

test("the tracker follows a moving textured blob", () => {
  const frames = moving(12);
  const T = track(frames, 0, 11, { polygon: box(50, 40), strokes: [] });
  const [x, y] = apply(T[11], [50, 40]);
  assert.ok(Math.abs(x - 72) < 1 && Math.abs(y - 51) < 1, `ended at ${x}, ${y}`);
  const back = track(frames, 11, 0, { polygon: box(72, 51), strokes: [] });
  const [bx, by] = apply(back[11], [72, 51]);
  assert.ok(Math.abs(bx - 50) < 1 && Math.abs(by - 40) < 1, `backward ended at ${bx}, ${by}`);
});

test("cuts are found and tracking never crosses them", () => {
  const frames = moving(20);
  for (let i = 10; i < 20; i++) frames.data[i] = frame(100, 45, 2);
  assert.deepEqual(findCuts(frames), [0, 10]);
  const keys: Keyframe[] = [{ frame: 2, polygon: box(54, 42), strokes: [] }];
  const { mask, state } = buildMask(frames, keys, [0, 10], []);
  assert.deepEqual([...state.slice(0, 10)], Array(10).fill(COVERED));
  assert.deepEqual([...state.slice(10)], Array(10).fill(MISSING)); // the second shot has no keyframe: reported, not guessed
  assert.equal(mask.frames[12].length, 0);
});

test("between two keyframes both are blended, exact on each keyframe", () => {
  const frames = moving(12);
  const keys: Keyframe[] = [{ frame: 0, polygon: box(50, 40), strokes: [] }, { frame: 10, polygon: box(70, 50), strokes: [] }];
  const { mask, state } = buildMask(frames, keys, [0], [[0, 11]]);
  assert.deepEqual(mask.frames[0].map((e) => e.slice(0, 2)), [[0, 1]]);
  assert.deepEqual(mask.frames[10].map((e) => e.slice(0, 2)), [[1, 1]]);
  assert.deepEqual(mask.frames[4].map((e) => e.slice(0, 2)), [[0, 0.6], [1, 0.4]]);
  assert.equal(state[11], OFF);
  assert.equal(mask.frames[11].length, 0);
});
