"use client";

// Manual character mask for Simple motion transfer: draw the character on a few keyframes (polygon, brush, eraser),
// the tracker in lib/track.ts carries each keyframe to the frames around it, and the result replaces SAM's mask.
import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { COVERED, MISSING, buildMask, findCuts, transformShape, type Affine, type Entry, type Frames, type Keyframe, type Point, type Range, type Shape } from "../lib/track.ts";

type Props = { src: string; start: number; end: number; width: number; height: number;
  onChange: (mask: string | null, missing: number) => void }; // mask: the H3ManualMask JSON, null while nothing is masked
type Tool = "polygon" | "brush" | "eraser";
type Drag = { kind: "vertex"; index: number } | { kind: "move"; from: Point } | { kind: "stroke" };

const FPS = 24;
const TRACK_EDGE = 320; // long edge of the greyscale frames the tracker reads
const EMPTY: Shape = { polygon: [], strokes: [] };

// Draws the source frame like the render crops it: scaled to cover the canvas, centred.
function cover(ctx: CanvasRenderingContext2D, v: HTMLVideoElement, w: number, h: number) {
  const scale = Math.max(w / v.videoWidth, h / v.videoHeight), sw = w / scale, sh = h / scale;
  ctx.drawImage(v, (v.videoWidth - sw) / 2, (v.videoHeight - sh) / 2, sw, sh, 0, 0, w, h);
}

function seek(v: HTMLVideoElement, time: number) {
  return new Promise<void>((resolve) => {
    if (Math.abs(v.currentTime - time) < 1e-4 && v.readyState >= 2) return resolve();
    v.addEventListener("seeked", () => resolve(), { once: true });
    v.currentTime = time;
  });
}

// A shape in pixels on a w x h canvas: filled polygon, then brush strokes adding or cutting.
function drawShape(ctx: CanvasRenderingContext2D, shape: Shape, w: number, h: number, colour = "#fff") {
  ctx.fillStyle = ctx.strokeStyle = colour;
  ctx.lineCap = ctx.lineJoin = "round";
  if (shape.polygon.length >= 3) {
    ctx.globalCompositeOperation = "source-over";
    ctx.beginPath();
    shape.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)));
    ctx.fill();
  }
  for (const s of shape.strokes) {
    ctx.globalCompositeOperation = s.erase ? "destination-out" : "source-over";
    ctx.lineWidth = s.size * w;
    ctx.beginPath();
    s.points.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)));
    if (s.points.length === 1) ctx.lineTo(s.points[0][0] * w + 0.01, s.points[0][1] * h);
    ctx.stroke();
  }
  ctx.globalCompositeOperation = "source-over";
}

// The mask H3ManualMask draws on this frame: the weighted keyframe shapes, kept where the weights reach one half.
function maskImage(entries: Entry[], shapes: Shape[], w: number, h: number) {
  const sum = new Float32Array(w * h), layer = document.createElement("canvas");
  layer.width = w; layer.height = h;
  const ctx = layer.getContext("2d", { willReadFrequently: true })!;
  for (const [k, weight, ...affine] of entries) {
    ctx.clearRect(0, 0, w, h);
    drawShape(ctx, transformShape(shapes[k], affine as Affine), w, h);
    const alpha = ctx.getImageData(0, 0, w, h).data;
    for (let i = 0; i < sum.length; i++) sum[i] += (weight * alpha[i * 4 + 3]) / 255;
  }
  const out = new ImageData(w, h);
  for (let i = 0; i < sum.length; i++) if (sum[i] >= 0.5 - 1e-4) out.data.set([214, 255, 63, 110], i * 4);
  return out;
}

export function MaskEditor({ src, start, end, width, height, onChange }: Props) {
  const view = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const timeline = useRef<HTMLCanvasElement>(null);
  const [frames, setFrames] = useState<Frames | null>(null);
  const [loaded, setLoaded] = useState(0);
  const [cuts, setCuts] = useState<number[]>([0]);
  const [keys, setKeys] = useState<Keyframe[]>([]);
  const [history, setHistory] = useState<Keyframe[][]>([]);
  const [ranges, setRanges] = useState<Range[]>([]);
  const [rangeStart, setRangeStart] = useState<number | null>(null);
  const [frame, setFrame] = useState(0);
  const [tool, setTool] = useState<Tool>("polygon");
  const [brush, setBrush] = useState(40);
  const [draft, setDraft] = useState<Shape | null>(null); // the shape being edited on this frame, until the pointer lets go
  const drag = useRef<Drag | null>(null);
  const [result, setResult] = useState<ReturnType<typeof buildMask> | null>(null);
  const [tracking, setTracking] = useState(false);

  const count = Math.max(1, Math.round((end - start) * FPS));
  const scale = Math.min(1, 1024 / Math.max(width, height));
  const cw = Math.max(1, Math.round(width * scale)), ch = Math.max(1, Math.round(height * scale));
  const tw = Math.round((width >= height ? TRACK_EDGE : (TRACK_EDGE * width) / height) / 2) * 2;
  const th = Math.round((height >= width ? TRACK_EDGE : (TRACK_EDGE * height) / width) / 2) * 2;
  const key = keys.find((k) => k.frame === frame);
  const entries = result?.mask.frames[frame] ?? [];

  // Read every frame of the part once, small and grey, for the tracker and the cut finder.
  useEffect(() => {
    let stop = false;
    const v = document.createElement("video");
    v.src = src; v.muted = true; v.preload = "auto";
    const c = document.createElement("canvas");
    c.width = tw; c.height = th;
    const ctx = c.getContext("2d", { willReadFrequently: true })!;
    (async () => {
      await new Promise((resolve) => v.addEventListener("loadeddata", resolve, { once: true }));
      const data: Uint8Array[] = [];
      for (let i = 0; i < count && !stop; i++) {
        await seek(v, Math.min(start + i / FPS + 0.001, Math.max(start, end - 0.001)));
        cover(ctx, v, tw, th);
        const rgba = ctx.getImageData(0, 0, tw, th).data, grey = new Uint8Array(tw * th);
        for (let p = 0; p < grey.length; p++) grey[p] = (rgba[p * 4] * 299 + rgba[p * 4 + 1] * 587 + rgba[p * 4 + 2] * 114) / 1000;
        data.push(grey);
        if (i % 12 === 0) setLoaded(i);
      }
      if (stop) return;
      const all = { w: tw, h: th, data };
      setCuts(findCuts(all));
      setFrames(all);
    })();
    return () => { stop = true; v.removeAttribute("src"); v.load(); };
  }, [src, start, end, count, tw, th]);

  // Track again whenever the keyframes, cuts or ranges change (after a short pause, so the page stays responsive).
  useEffect(() => {
    if (!frames) return;
    setTracking(true);
    const timer = setTimeout(() => {
      const next = buildMask(frames, keys, cuts, ranges);
      setResult(next);
      setTracking(false);
      const covered = next.state.some((s) => s === COVERED);
      onChange(covered ? JSON.stringify(next.mask) : null, next.state.filter((s) => s === MISSING).length);
    }, 200);
    return () => clearTimeout(timer);
  }, [frames, keys, cuts, ranges]); // eslint-disable-line react-hooks/exhaustive-deps

  // The frame on screen, its mask, and the editable outline.
  const overlay = useMemo(() => (key || draft ? null : entries.length && result ? maskImage(entries, result.mask.keyframes, cw, ch) : null), [entries, result, key, draft, cw, ch]);
  function draw() {
    const v = view.current, c = canvas.current;
    if (!v || !c || v.readyState < 2) return;
    const ctx = c.getContext("2d")!;
    cover(ctx, v, cw, ch);
    const shape = draft ?? key;
    if (shape) {
      const layer = document.createElement("canvas");
      layer.width = cw; layer.height = ch;
      drawShape(layer.getContext("2d")!, shape, cw, ch, "#d6ff3f");
      ctx.globalAlpha = 0.45; ctx.drawImage(layer, 0, 0); ctx.globalAlpha = 1;
      if (shape.polygon.length) {
        ctx.strokeStyle = "#d6ff3f"; ctx.lineWidth = 2;
        ctx.beginPath();
        shape.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x * cw, y * ch) : ctx.moveTo(x * cw, y * ch)));
        ctx.closePath(); ctx.stroke();
        ctx.fillStyle = "#d6ff3f";
        for (const [x, y] of shape.polygon) ctx.fillRect(x * cw - 4, y * ch - 4, 8, 8);
      }
    } else if (overlay) {
      const layer = document.createElement("canvas");
      layer.width = cw; layer.height = ch;
      layer.getContext("2d")!.putImageData(overlay, 0, 0);
      ctx.drawImage(layer, 0, 0);
    }
  }
  useEffect(() => { if (view.current) view.current.currentTime = Math.min(start + frame / FPS + 0.001, Math.max(start, end - 0.001)); }, [frame, start, end, src]);
  useEffect(draw); // eslint-disable-line react-hooks/exhaustive-deps

  // Timeline: green where the character is masked, red where a shot has no keyframe, dark where the mask is off.
  useEffect(() => {
    const c = timeline.current;
    if (!c) return;
    const ctx = c.getContext("2d")!, w = c.width, h = c.height;
    ctx.fillStyle = "#1e1e25"; ctx.fillRect(0, 0, w, h);
    if (result) {
      for (let f = 0; f < count; f++) {
        const s = result.state[f];
        if (!s) continue;
        ctx.fillStyle = s === COVERED ? "#6f8f2a" : "#a33a3a";
        ctx.fillRect(Math.floor((f / count) * w), 8, Math.ceil(w / count), h - 16);
      }
    }
    ctx.fillStyle = "#ececf1";
    for (const cut of cuts.slice(1)) ctx.fillRect(Math.round((cut / count) * w), 0, 2, h);
    ctx.fillStyle = "#d6ff3f";
    for (const k of keys) ctx.fillRect(Math.round((k.frame / count) * w) - 2, 0, 5, 8);
    if (rangeStart !== null) { ctx.fillStyle = "#9a9aa8"; ctx.fillRect(Math.round((rangeStart / count) * w), h - 6, 3, 6); }
    ctx.fillStyle = "#fff"; ctx.fillRect(Math.round((frame / count) * w) - 1, 0, 2, h);
  }, [result, cuts, keys, frame, count, rangeStart]);

  function commit(next: Keyframe[]) {
    setHistory((h) => [...h.slice(-49), keys]);
    setKeys(next.sort((a, b) => a.frame - b.frame));
  }
  function undo() {
    if (!history.length) return;
    setKeys(history[history.length - 1]);
    setHistory((h) => h.slice(0, -1));
  }
  // The shape to edit here: this frame's keyframe, else a copy of the tracked shape, so a fix starts from what the tracker saw.
  function editable(): Shape {
    if (key) return key;
    const best = [...entries].sort((a, b) => b[1] - a[1])[0];
    return best && result ? transformShape(result.mask.keyframes[best[0]], best.slice(2) as Affine) : EMPTY;
  }
  function position(event: PointerEvent<HTMLCanvasElement>): Point {
    const r = event.currentTarget.getBoundingClientRect();
    return [Math.max(0, Math.min(1, (event.clientX - r.left) / r.width)), Math.max(0, Math.min(1, (event.clientY - r.top) / r.height))];
  }
  const px = (event: PointerEvent<HTMLCanvasElement>) => event.currentTarget.getBoundingClientRect().width / cw; // screen px per canvas px

  function down(event: PointerEvent<HTMLCanvasElement>) {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const p = position(event), shape = structuredClone(editable()), near = 10 / px(event);
    const dist = ([x, y]: Point) => Math.hypot((x - p[0]) * cw, (y - p[1]) * ch);
    if (tool !== "polygon") {
      shape.strokes.push({ erase: tool === "eraser", size: brush / cw, points: [p] });
      drag.current = { kind: "stroke" };
    } else {
      const poly = shape.polygon;
      const vertex = poly.findIndex((q) => dist(q) <= near);
      if (vertex >= 0 && (event.altKey || event.button === 2)) {
        poly.splice(vertex, 1);
        drag.current = null;
      } else if (vertex >= 0) {
        drag.current = { kind: "vertex", index: vertex };
      } else if (event.shiftKey) {
        drag.current = { kind: "move", from: p };
      } else {
        // on an edge: insert a point there; elsewhere: add a point after the last one
        let at = poly.length;
        if (poly.length >= 3) {
          for (let i = 0; i < poly.length; i++) {
            const a = poly[i], b = poly[(i + 1) % poly.length];
            const ax = a[0] * cw, ay = a[1] * ch, bx = b[0] * cw, by = b[1] * ch, qx = p[0] * cw, qy = p[1] * ch;
            const t = Math.max(0, Math.min(1, ((qx - ax) * (bx - ax) + (qy - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2 || 1)));
            if (Math.hypot(ax + t * (bx - ax) - qx, ay + t * (by - ay) - qy) <= near) { at = i + 1; break; }
          }
        }
        poly.splice(at, 0, p);
        drag.current = { kind: "vertex", index: at };
      }
    }
    setDraft(shape);
  }
  function move(event: PointerEvent<HTMLCanvasElement>) {
    const d = drag.current;
    if (!d || !draft) return;
    const p = position(event), shape = structuredClone(draft);
    if (d.kind === "vertex") shape.polygon[d.index] = p;
    else if (d.kind === "move") {
      const dx = p[0] - d.from[0], dy = p[1] - d.from[1];
      shape.polygon = shape.polygon.map(([x, y]) => [x + dx, y + dy]);
      shape.strokes = shape.strokes.map((s) => ({ ...s, points: s.points.map(([x, y]) => [x + dx, y + dy] as Point) }));
      drag.current = { kind: "move", from: p };
    } else {
      const points = shape.strokes[shape.strokes.length - 1].points, last = points[points.length - 1];
      if (Math.hypot((p[0] - last[0]) * cw, (p[1] - last[1]) * ch) < 3) return;
      points.push(p);
    }
    setDraft(shape);
  }
  function up() {
    if (draft) commit([...keys.filter((k) => k.frame !== frame), { frame, ...draft }]);
    drag.current = null;
    setDraft(null);
  }

  function step(by: number) { setFrame((f) => Math.max(0, Math.min(count - 1, f + by))); }
  function seekTimeline(event: PointerEvent<HTMLCanvasElement>) {
    if (event.buttons !== 1) return;
    const r = event.currentTarget.getBoundingClientRect();
    setFrame(Math.max(0, Math.min(count - 1, Math.floor(((event.clientX - r.left) / r.width) * count))));
  }
  function closeRange() {
    if (rangeStart === null) return;
    const [a, b] = [Math.min(rangeStart, frame), Math.max(rangeStart, frame) + 1];
    setRanges([...ranges, [a, b] as Range].sort((x, y) => x[0] - y[0]));
    setRangeStart(null);
  }

  const missing = result ? result.state.filter((s) => s === MISSING).length : 0;
  const seconds = (f: number) => (f / FPS).toFixed(2);

  return (
    <div className="placement" tabIndex={0} onKeyDown={(event) => {
      if (event.target instanceof HTMLInputElement) return;
      if (event.key === "ArrowLeft") { event.preventDefault(); step(event.shiftKey ? -FPS : -1); }
      if (event.key === "ArrowRight") { event.preventDefault(); step(event.shiftKey ? FPS : 1); }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") { event.preventDefault(); undo(); }
    }}>
      <strong>Character mask</strong>
      <p className="hint">Outline the character on a frame, then again every second or two (more often when they move fast). The tracker carries each outline to the frames between; where it slips, go to that frame and fix the outline: that makes a new keyframe. It never crosses a cut, and every shot needs its own keyframe.</p>
      {!frames ? <p className="hint">Reading frames for the tracker: {loaded} / {count}…</p> : <>
        <div className="segmented">
          {(["polygon", "brush", "eraser"] as const).map((t) => <button key={t} className={tool === t ? "on" : ""} aria-pressed={tool === t} onClick={() => setTool(t)}>{t[0].toUpperCase() + t.slice(1)}</button>)}
        </div>
        {tool === "polygon"
          ? <p className="hint">Click to add points, drag a point to move it, click an edge to insert one, Alt-click or right-click a point to delete it, Shift-drag to move the whole shape.</p>
          : <label>Brush size: {brush} px<input type="range" min={4} max={200} step={2} value={brush} onChange={(e) => setBrush(Number(e.target.value))} /></label>}
      </>}
      <video ref={view} src={src} preload="auto" muted playsInline hidden onLoadedData={draw} onSeeked={draw} />
      <canvas ref={canvas} width={cw} height={ch} role="img" aria-label="Draw the character mask"
        onContextMenu={(event) => event.preventDefault()}
        onPointerDown={frames ? down : undefined} onPointerMove={move} onPointerUp={up} onPointerCancel={up} />
      <canvas ref={timeline} width={1000} height={34} style={{ cursor: "pointer", borderRadius: 6 }} aria-label="Timeline" role="img"
        onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); seekTimeline(event); }} onPointerMove={seekTimeline} />
      <label>Frame {frame + 1} / {count} · {seconds(frame)} s{key ? " · keyframe" : ""}{tracking ? " · tracking…" : ""}
        <input type="range" min={0} max={count - 1} step={1} value={frame} onChange={(event) => setFrame(Number(event.target.value))} />
      </label>
      <div className="row">
        <button className="secondary" onClick={() => step(-1)}>◀ Frame</button>
        <button className="secondary" onClick={() => step(1)}>Frame ▶</button>
        <button className="secondary" disabled={!frames || !!key} onClick={() => commit([...keys, { frame, ...structuredClone(editable()) }])}>Keyframe here</button>
        <button className="secondary" disabled={!key} onClick={() => commit(keys.filter((k) => k.frame !== frame))}>Remove keyframe</button>
        <button className="secondary" disabled={!history.length} onClick={undo}>Undo</button>
        <button className="secondary" disabled={!keys.length} onClick={() => commit([])}>Clear all</button>
      </div>
      {keys.length > 0 && <div className="placement-keys">{keys.map((k) => (
        <button key={k.frame} className={k.frame === frame ? "on" : ""} onClick={() => setFrame(k.frame)}>{seconds(k.frame)} s</button>
      ))}</div>}
      <div className="row">
        <span className="hint">Mask on: {ranges.length ? ranges.map(([a, b]) => `${seconds(a)}–${seconds(b)} s`).join(", ") : "the whole part"}</span>
        <button className="secondary" onClick={() => setRangeStart(frame)}>{rangeStart === null ? "Range starts here" : `Range starts at ${seconds(rangeStart)} s`}</button>
        <button className="secondary" disabled={rangeStart === null} onClick={closeRange}>Range ends here</button>
        <button className="secondary" disabled={!ranges.length} onClick={() => setRanges([])}>Whole part</button>
      </div>
      {missing > 0 && <p className="error">{missing} frame{missing > 1 ? "s" : ""} ({seconds(missing)} s, red) {missing > 1 ? "are" : "is"} in shots without a keyframe and will stay unchanged. Add a keyframe in each shot that shows the character, or limit the range.</p>}
      <p className="hint">Green: masked. Red: no keyframe in that shot. White lines: cuts. ←/→ step a frame, Shift for a second, Ctrl+Z undoes. Changing the video, part or resolution clears the mask.</p>
    </div>
  );
}
