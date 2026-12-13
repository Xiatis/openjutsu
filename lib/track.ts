// Manual character mask: shapes drawn on keyframes are carried to the frames around them by a point tracker.
// Every frame between two keyframes blends both, tracked forward from the earlier and backward from the later,
// so each keyframe is exact and a tracking slip never outlives the next keyframe. Tracking never crosses a cut,
// and a shot with no keyframe gets no mask (reported, never guessed).
// Runs on the CPU on small greyscale frames (pyramidal Lucas-Kanade + a robust similarity fit), no models.

export type Point = [number, number]; // 0..1 of the frame width and height
export type Stroke = { erase: boolean; size: number; points: Point[] }; // size: brush diameter as a share of the frame width
export type Shape = { polygon: Point[]; strokes: Stroke[] };
export type Keyframe = Shape & { frame: number };
export type Affine = [number, number, number, number, number, number]; // x' = a x + b y + c, y' = d x + e y + f
export type Entry = [number, number, ...Affine]; // keyframe index, weight, keyframe -> this frame (0..1 coordinates)
// What the ComfyUI node H3ManualMask draws: per frame of the part, the weighted keyframe shapes (mask where the sum >= 0.5).
export type ManualMask = { keyframes: Shape[]; frames: Entry[][] };
export type Range = [number, number]; // frames, end exclusive
export type Frames = { w: number; h: number; data: Uint8Array[] }; // greyscale tracking frames
export const COVERED = 1, MISSING = -1, OFF = 0; // per frame: masked, on but its shot has no keyframe, outside the ranges

export const IDENTITY: Affine = [1, 0, 0, 0, 1, 0];

export function compose(A: Affine, B: Affine): Affine { // A after B
  const [a, b, c, d, e, f] = A, [g, h, i, j, k, l] = B;
  return [a * g + b * j, a * h + b * k, a * i + b * l + c, d * g + e * j, d * h + e * k, d * i + e * l + f];
}

export function apply(A: Affine, [x, y]: Point): Point {
  return [A[0] * x + A[1] * y + A[2], A[3] * x + A[4] * y + A[5]];
}

export function transformShape(shape: Shape, A: Affine): Shape {
  const scale = Math.sqrt(Math.abs(A[0] * A[4] - A[1] * A[3]));
  return { polygon: shape.polygon.map((p) => apply(A, p)),
    strokes: shape.strokes.map((s) => ({ ...s, size: s.size * scale, points: s.points.map((p) => apply(A, p)) })) };
}

export function inPolygon(polygon: Point[], [x, y]: Point) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [xi, yi] = polygon[i], [xj, yj] = polygon[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

// Where to look for points to follow: the polygon, or with no polygon the box around the brush strokes.
function region(shape: Shape): Point[] {
  if (shape.polygon.length >= 3) return shape.polygon;
  const pts = shape.strokes.filter((s) => !s.erase).flatMap((s) => s.points.flatMap(([x, y]) => [[x - s.size / 2, y - s.size / 2], [x + s.size / 2, y + s.size / 2]] as Point[]));
  if (!pts.length) return [];
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
}

// --- Lucas-Kanade -------------------------------------------------------------------------------------------

type Level = { w: number; h: number; img: Float32Array; gx: Float32Array; gy: Float32Array };
const LEVELS = 3, R = 7, SIDE = 2 * R + 1;

function withGradients(w: number, h: number, img: Float32Array): Level {
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      gx[i] = (img[y * w + Math.min(w - 1, x + 1)] - img[y * w + Math.max(0, x - 1)]) / 2;
      gy[i] = (img[Math.min(h - 1, y + 1) * w + x] - img[Math.max(0, y - 1) * w + x]) / 2;
    }
  }
  return { w, h, img, gx, gy };
}

function pyramid(gray: Uint8Array, w: number, h: number): Level[] {
  const out: Level[] = [];
  let img = Float32Array.from(gray);
  for (let l = 0; l < LEVELS; l++) {
    out.push(withGradients(w, h, img));
    const nw = w >> 1, nh = h >> 1, next = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) {
      for (let x = 0; x < nw; x++) {
        const i = 2 * y * w + 2 * x;
        next[y * nw + x] = (img[i] + img[i + 1] + img[i + w] + img[i + w + 1]) / 4;
      }
    }
    img = next; w = nw; h = nh;
  }
  return out;
}

function sample(a: Float32Array, w: number, h: number, x: number, y: number) {
  x = Math.max(0, Math.min(w - 1.001, x)); y = Math.max(0, Math.min(h - 1.001, y));
  const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
  return (a[i] * (1 - fx) + a[i + 1] * fx) * (1 - fy) + (a[i + w] * (1 - fx) + a[i + w + 1] * fx) * fy;
}

const tI = new Float32Array(SIDE * SIDE), tX = new Float32Array(SIDE * SIDE), tY = new Float32Array(SIDE * SIDE);

// Each point's position in the next frame, or null when it is lost (flat patch, off the frame or no longer matching).
function lucasKanade(prev: Level[], next: Level[], pts: Point[]): (Point | null)[] {
  return pts.map(([px, py]) => {
    let dx = 0, dy = 0;
    for (let l = LEVELS - 1; l >= 0; l--) {
      const P = prev[l], N = next[l], x = px / (1 << l), y = py / (1 << l);
      let gxx = 0, gxy = 0, gyy = 0, k = 0;
      for (let j = -R; j <= R; j++) {
        for (let i = -R; i <= R; i++, k++) {
          const ix = sample(P.gx, P.w, P.h, x + i, y + j), iy = sample(P.gy, P.w, P.h, x + i, y + j);
          tI[k] = sample(P.img, P.w, P.h, x + i, y + j); tX[k] = ix; tY[k] = iy;
          gxx += ix * ix; gxy += ix * iy; gyy += iy * iy;
        }
      }
      const det = gxx * gyy - gxy * gxy;
      if (det < 1e-3 * SIDE * SIDE) return null;
      for (let it = 0; it < 12; it++) {
        let bx = 0, by = 0;
        for (let j = -R, k = 0; j <= R; j++) {
          for (let i = -R; i <= R; i++, k++) {
            const diff = tI[k] - sample(N.img, N.w, N.h, x + i + dx, y + j + dy);
            bx += diff * tX[k]; by += diff * tY[k];
          }
        }
        const vx = (gyy * bx - gxy * by) / det, vy = (gxx * by - gxy * bx) / det;
        dx += vx; dy += vy;
        if (vx * vx + vy * vy < 1e-3) break;
      }
      if (l) { dx *= 2; dy *= 2; }
    }
    const nx = px + dx, ny = py + dy, L = next[0];
    if (!(nx >= R && ny >= R && nx < L.w - R && ny < L.h - R)) return null;
    let err = 0;
    for (let j = -R, k = 0; j <= R; j++) for (let i = -R; i <= R; i++, k++) err += Math.abs(sample(prev[0].img, L.w, L.h, px + i, py + j) - sample(L.img, L.w, L.h, nx + i, ny + j));
    return err / (SIDE * SIDE) < 24 ? [nx, ny] : null;
  });
}

// Corners worth following inside the area (Shi-Tomasi), spread at least 6 px apart.
function corners(L: Level, area: Point[], max = 80): Point[] {
  const found: [number, number, number][] = [];
  for (let y = R + 2; y < L.h - R - 2; y += 2) {
    for (let x = R + 2; x < L.w - R - 2; x += 2) {
      if (!inPolygon(area, [x, y])) continue;
      let a = 0, b = 0, c = 0;
      for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) { const g = (y + j) * L.w + x + i; a += L.gx[g] ** 2; b += L.gx[g] * L.gy[g]; c += L.gy[g] ** 2; }
      const score = (a + c) / 2 - Math.sqrt(((a - c) / 2) ** 2 + b * b);
      if (score > 1) found.push([score, x, y]);
    }
  }
  found.sort((p, q) => q[0] - p[0]);
  const picked: Point[] = [];
  for (const [score, x, y] of found) {
    if (score < found[0][0] * 0.02 || picked.length >= max) break;
    if (picked.every(([px, py]) => (px - x) ** 2 + (py - y) ** 2 >= 36)) picked.push([x, y]);
  }
  return picked;
}

// Least-squares move, scale and rotation from src to dst.
function similarity(src: Point[], dst: Point[]): Affine | null {
  const n = src.length;
  if (n < 2) return null;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let num1 = 0, num2 = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const ax = src[i][0] - sx, ay = src[i][1] - sy, bx = dst[i][0] - dx, by = dst[i][1] - dy;
    num1 += ax * bx + ay * by; num2 += ax * by - ay * bx; den += ax * ax + ay * ay;
  }
  if (den < 1e-9) return [1, 0, dx - sx, 0, 1, dy - sy];
  const a = num1 / den, b = num2 / den;
  return [a, -b, dx - (a * sx - b * sy), b, a, dy - (b * sx + a * sy)];
}

// The similarity most points agree on, ignoring points that moved differently (background, a swinging arm).
function robustSimilarity(src: Point[], dst: Point[]): { A: Affine; keep: boolean[] } | null {
  let keep = src.map(() => true), A: Affine | null = null;
  for (let round = 0; round < 4; round++) {
    A = similarity(src.filter((_, i) => keep[i]), dst.filter((_, i) => keep[i]));
    if (!A) return null;
    const res = src.map((p, i) => Math.hypot(apply(A!, p)[0] - dst[i][0], apply(A!, p)[1] - dst[i][1]));
    const sorted = res.filter((_, i) => keep[i]).sort((a, b) => a - b);
    const limit = Math.max(1, 2.5 * sorted[sorted.length >> 1]);
    keep = res.map((r) => r <= limit);
  }
  if (keep.filter(Boolean).length < 4) return null;
  const scale = Math.hypot(A![0], A![3]);
  return scale > 0.85 && scale < 1.18 ? { A: A!, keep } : null;
}

// Pixel transforms from frame `from` to each frame up to `to` (either direction, both included).
// A frame where too few points survive keeps the last transform, and the points are found again.
export function track(frames: Frames, from: number, to: number, shape: Shape): Affine[] {
  const { w, h } = frames, dir = to >= from ? 1 : -1;
  const area = region(shape).map(([x, y]) => [x * w, y * h] as Point);
  let T = IDENTITY, prev = pyramid(frames.data[from], w, h);
  const out: Affine[] = [T];
  if (area.length < 3) return Array(Math.abs(to - from) + 1).fill(T);
  let pts = corners(prev[0], area);
  for (let f = from + dir, step = 1; f !== to + dir; f += dir, step++) {
    const next = pyramid(frames.data[f], w, h);
    if (pts.length < 20 || step % 10 === 0) pts = corners(prev[0], area.map((p) => apply(T, p)));
    const moved = lucasKanade(prev, next, pts);
    const src = pts.filter((_, i) => moved[i]), dst = moved.filter(Boolean) as Point[];
    const fit = src.length >= 4 ? robustSimilarity(src, dst) : null;
    if (fit) { T = compose(fit.A, T); pts = dst.filter((_, i) => fit.keep[i]); } else pts = [];
    out.push(T);
    prev = next;
  }
  return out;
}

// --- Cuts, keyframes and the mask ---------------------------------------------------------------------------

// First frame of every shot, like the node pack's find_shots: a frame much unlike the one before and its neighbours.
export function findCuts(frames: Frames, threshold = 40): number[] {
  const n = frames.data.length, diffs = [0];
  for (let i = 1; i < n; i++) {
    const a = frames.data[i - 1], b = frames.data[i];
    let sum = 0;
    for (let k = 0; k < a.length; k++) sum += Math.abs(a[k] - b[k]);
    diffs.push(sum / a.length);
  }
  const starts = [0];
  for (let i = 1; i < n; i++) {
    const around = [...diffs.slice(Math.max(1, i - 6), i), ...diffs.slice(i + 1, i + 7)].sort((a, b) => a - b);
    const median = around.length ? around[around.length >> 1] : 0;
    if (diffs[i] > threshold && diffs[i] > 2.5 * median && i - starts[starts.length - 1] >= 6) starts.push(i);
  }
  return starts;
}

const toUnit = (T: Affine, w: number, h: number): Affine => [T[0], (T[1] * h) / w, T[2] / w, (T[3] * w) / h, T[4], T[5] / h];

export function buildMask(frames: Frames, keyframes: Keyframe[], cuts: number[], ranges: Range[]): { mask: ManualMask; state: Int8Array } {
  const n = frames.data.length, { w, h } = frames;
  const keys = keyframes.filter((k) => k.frame >= 0 && k.frame < n).sort((a, b) => a.frame - b.frame);
  const sceneOf = (f: number) => cuts.filter((c) => c <= f).length - 1;
  const scenes = cuts.map((c, i) => [c, i + 1 < cuts.length ? cuts[i + 1] : n]);
  const on = (f: number) => !ranges.length || ranges.some(([a, b]) => f >= a && f < b);
  const frameEntries: Entry[][] = Array.from({ length: n }, () => []);
  const state = new Int8Array(n);
  for (let f = 0; f < n; f++) state[f] = on(f) ? MISSING : OFF;

  keys.forEach((key, k) => {
    const [start, end] = scenes[sceneOf(key.frame)];
    const before = keys[k - 1] && keys[k - 1].frame >= start ? keys[k - 1].frame : null;
    const after = keys[k + 1] && keys[k + 1].frame < end ? keys[k + 1].frame : null;
    const lo = before ?? start, hi = after ?? end - 1;
    const forward = track(frames, key.frame, hi, key), backward = track(frames, key.frame, lo, key);
    for (let f = lo; f <= hi; f++) {
      if (!on(f)) continue;
      // full weight on its own side when no keyframe is there, else fading out toward the neighbour
      const weight = f === key.frame ? 1 : f > key.frame ? (after === null ? 1 : (after - f) / (after - key.frame)) : (before === null ? 1 : (f - before) / (key.frame - before));
      if (weight <= 0) continue;
      const T = f >= key.frame ? forward[f - key.frame] : backward[key.frame - f];
      frameEntries[f].push([k, +weight.toFixed(4), ...toUnit(T, w, h).map((v) => +v.toFixed(6)) as Affine]);
      state[f] = COVERED;
    }
  });
  return { mask: { keyframes: keys.map(({ polygon, strokes }) => ({ polygon, strokes })), frames: frameEntries }, state };
}
