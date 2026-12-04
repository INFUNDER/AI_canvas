// Air Canvas (browser version): MediaPipe hand tracking + canvas drawing.
import { FilesetResolver, HandLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { loadDocument, loadScript } from "./docs.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/" +
  "hand_landmarker/float16/1/hand_landmarker.task";

const COLORS = [
  ["Red", "#eb3c3c"], ["Orange", "#ff9628"], ["Yellow", "#ffe132"], ["Green", "#46cd5a"],
  ["Cyan", "#32d2e6"], ["Blue", "#2d78eb"], ["Purple", "#a550d7"], ["White", "#f5f5f5"],
];
const TOOL_LABELS = { select: "Select", brush: "Brush", line: "Line", rect: "Rectangle", circle: "Circle" };
const ITEM_LABELS = { stroke: "Stroke", line: "Line", rect: "Rectangle", ellipse: "Circle" };
const BACKGROUNDS = ["Camera", "Dimmed", "Whiteboard", "Blackboard", "Document"];
const MIN_SIZE = 4, MAX_SIZE = 60, ERASER_SCALE = 3;
const HISTORY = 30;
const HAND_LOST_GRACE = 0.25;  // seconds a lost hand may reappear without ending the stroke
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
const Gesture = { NONE: "No hand", IDLE: "Paused", DRAW: "Drawing", HOVER: "Selecting" };
const ACCENT = "#46beff";

const $ = (sel) => document.querySelector(sel);
const stage = $("#stage"), video = $("#video");
const bg = $("#bg").getContext("2d");
const ink = $("#ink").getContext("2d");
const fx = $("#fx").getContext("2d");
const sizeInput = $("#size");

let W = 1280, H = 720;

// --- smoothing -------------------------------------------------------------
// One Euro filter (Casiez et al., 2012): strong smoothing when slow, little lag when fast.
class OneEuro {
  constructor(minCutoff = 1.5, beta = 0.01, dCutoff = 1.0) {
    Object.assign(this, { minCutoff, beta, dCutoff });
    this.reset();
  }
  reset() { this.x = this.dx = this.t = null; }
  static alpha(cutoff, dt) { const tau = 1 / (2 * Math.PI * cutoff); return 1 / (1 + tau / dt); }
  filter(x, t) {
    if (this.t === null) { this.x = x; this.dx = 0; this.t = t; return x; }
    const dt = Math.max(t - this.t, 1e-6);
    this.t = t;
    const a = OneEuro.alpha(this.dCutoff, dt);
    this.dx = a * ((x - this.x) / dt) + (1 - a) * this.dx;
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    const b = OneEuro.alpha(cutoff, dt);
    this.x = b * x + (1 - b) * this.x;
    return this.x;
  }
}

// Only switch gestures after the new one holds for a few frames.
class GestureStabilizer {
  constructor(frames = 3) { this.frames = frames; this.force(Gesture.NONE); }
  force(g) { this.current = g; this.candidate = null; this.count = 0; }
  update(g) {
    if (g === this.current) { this.candidate = null; this.count = 0; }
    else if (g === this.candidate) { if (++this.count >= this.frames) this.force(g); }
    else { this.candidate = g; this.count = 1; }
    return this.current;
  }
}

// --- hand geometry -----------------------------------------------------------
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

// Rotation-invariant: a finger is up when its tip is clearly farther from the wrist than its PIP joint.
function fingersUp(p) {
  const thumb = dist(p[4], p[17]) > dist(p[2], p[17]) * 1.2;
  const others = [[8, 6], [12, 10], [16, 14], [20, 18]].map(([tip, pip]) =>
    dist(p[tip], p[0]) > dist(p[pip], p[0]) * 1.1);
  return [thumb, ...others];
}

function classify([, index, middle, ring]) {
  if (index && !middle && !ring) return Gesture.DRAW;
  if (index && middle && !ring) return Gesture.HOVER;
  return Gesture.IDLE;
}

// --- state -------------------------------------------------------------------
const state = {
  colorIdx: 5, tool: "brush", erasing: false, size: 14, bgIdx: 0, skeleton: false,
  gesture: Gesture.NONE, hand: null, cursor: null, lastSeen: -Infinity, hoverPt: null,
};
const filterX = new OneEuro(), filterY = new OneEuro();
const stabilizer = new GestureStabilizer(3);
const stroke = { active: false, source: null, item: null, start: null, end: null };

// Every page keeps its own drawing (a list of editable items) and its own undo history.
// Without a document there is one blank page.
const newPage = (src = null, size = null) => ({ src, size, items: [], undo: [], redo: [] });
let pages = [newPage()], pageIdx = 0, docName = null, bgBeforeDoc = 0, boardBeforeDoc = null;
const page = () => pages[pageIdx];
let nextId = 1, inkDirty = true;

const inkColor = () => COLORS[state.colorIdx][1];
const strokeWidth = () => state.erasing ? state.size * ERASER_SCALE : state.size;
const freehand = () => state.erasing || state.tool === "brush";
const selecting = () => state.tool === "select" && !state.erasing;
const isBoard = () => state.bgIdx >= 2;

// --- coordinates -------------------------------------------------------------
function toClient(p) {
  const r = stage.getBoundingClientRect();
  return { x: r.left + (p.x / W) * r.width, y: r.top + (p.y / H) * r.height };
}
function toCanvas(clientX, clientY) {
  const r = stage.getBoundingClientRect();
  return { x: ((clientX - r.left) / r.width) * W, y: ((clientY - r.top) / r.height) * H };
}
const uiRects = () => [...document.querySelectorAll(".bar")].map((el) => el.getBoundingClientRect());
function inUI(p) {
  const c = toClient(p);
  return uiRects().some((r) => c.x >= r.left && c.x <= r.right && c.y >= r.top && c.y <= r.bottom);
}

// Where a document page sits on the stage: the free area between the toolbars.
function pageRect(src) {
  const x0 = W * 0.095, x1 = W * 0.905, y0 = W * 0.09, y1 = H - W * 0.045;
  const k = Math.min((x1 - x0) / src.width, (y1 - y0) / src.height);
  const w = src.width * k, h = src.height * k;
  return { x: (x0 + x1 - w) / 2, y: (y0 + y1 - h) / 2, w, h };
}

// --- history -----------------------------------------------------------------
function checkpoint() {
  const pg = page();
  pg.undo.push(JSON.stringify(pg.items));
  if (pg.undo.length > HISTORY) pg.undo.shift();
  pg.redo.length = 0;
}
function restore(from, to) {
  if (!from.length) return false;
  to.push(JSON.stringify(page().items));
  page().items = JSON.parse(from.pop());
  deselect();
  inkDirty = true;
  return true;
}
const hasInk = () => page().items.some((it) => it.type !== "erase");

// --- items: drawing ----------------------------------------------------------
function styleFor(ctx, width, color) {
  ctx.lineWidth = width;
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.strokeStyle = ctx.fillStyle = color;
}

// Freehand points are joined with quadratic curves through midpoints for smooth lines.
function tracePoints(ctx, pts) {
  ctx.moveTo(pts[0].x, pts[0].y);
  if (pts.length === 2) { ctx.lineTo(pts[1].x, pts[1].y); return; }
  ctx.lineTo(...Object.values(mid(pts[0], pts[1])));
  for (let i = 1; i < pts.length - 1; i++) {
    const m = mid(pts[i], pts[i + 1]);
    ctx.quadraticCurveTo(pts[i].x, pts[i].y, m.x, m.y);
  }
  ctx.lineTo(pts[pts.length - 1].x, pts[pts.length - 1].y);
}

function drawItem(ctx, it) {
  ctx.save();
  styleFor(ctx, it.width, it.color || "#000");
  if (it.type === "erase") ctx.globalCompositeOperation = "destination-out";
  ctx.beginPath();
  if (it.type === "stroke" || it.type === "erase") {
    if (it.pts.length === 1) { ctx.arc(it.pts[0].x, it.pts[0].y, it.width / 2, 0, Math.PI * 2); ctx.fill(); }
    else { tracePoints(ctx, it.pts); ctx.stroke(); }
  } else {
    if (it.type === "line") { ctx.moveTo(it.a.x, it.a.y); ctx.lineTo(it.b.x, it.b.y); }
    else if (it.type === "rect") ctx.rect(it.a.x, it.a.y, it.b.x - it.a.x, it.b.y - it.a.y);
    else if (it.type === "ellipse") ctx.ellipse(it.c.x, it.c.y, Math.max(it.rx, 0.5), Math.max(it.ry, 0.5), 0, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();
}

function renderInk() {
  ink.clearRect(0, 0, W, H);
  for (const it of page().items) drawItem(ink, it);
  inkDirty = false;
}

function shapeItem(kind, a, b, color, width) {
  if (kind === "circle") return { type: "ellipse", color, width, c: a, rx: dist(a, b), ry: dist(a, b) };
  return { type: kind, color, width, a, b };
}

// --- items: geometry ---------------------------------------------------------
function points(it) {
  if (it.pts) return it.pts;
  if (it.type === "ellipse") return [{ x: it.c.x - it.rx, y: it.c.y - it.ry }, { x: it.c.x + it.rx, y: it.c.y + it.ry }];
  return [it.a, it.b];
}
function bbox(it, pad = 0) {
  const ps = points(it);
  const xs = ps.map((p) => p.x), ys = ps.map((p) => p.y);
  const extra = pad + it.width / 2;
  return { x0: Math.min(...xs) - extra, y0: Math.min(...ys) - extra,
           x1: Math.max(...xs) + extra, y1: Math.max(...ys) + extra };
}
function segDist(p, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y, len = dx * dx + dy * dy;
  const t = len ? Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / len)) : 0;
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}
function itemDist(it, p) {
  if (it.type === "stroke") {
    if (it.pts.length === 1) return dist(p, it.pts[0]);
    let d = Infinity;
    for (let i = 1; i < it.pts.length; i++) d = Math.min(d, segDist(p, it.pts[i - 1], it.pts[i]));
    return d;
  }
  if (it.type === "line") return segDist(p, it.a, it.b);
  if (it.type === "rect") {
    const { a, b } = it, c = { x: b.x, y: a.y }, e = { x: a.x, y: b.y };
    return Math.min(segDist(p, a, c), segDist(p, c, b), segDist(p, b, e), segDist(p, e, a));
  }
  if (it.type === "ellipse") {
    const nx = (p.x - it.c.x) / Math.max(it.rx, 1), ny = (p.y - it.c.y) / Math.max(it.ry, 1);
    return Math.abs(Math.hypot(nx, ny) - 1) * Math.min(it.rx, it.ry);
  }
  return Infinity;
}
function hitTest(p, tol) {
  const items = page().items;
  for (let i = items.length - 1; i >= 0; i--) {
    const it = items[i];
    if (it.type !== "erase" && itemDist(it, p) <= it.width / 2 + tol) return it;
  }
  return null;
}

// Apply a point transform to a copy of an item (used for move and resize).
function mapItem(it, f, sx = 1, sy = 1) {
  const out = structuredClone(it);
  if (out.pts) out.pts = it.pts.map(f);
  if (out.a) { out.a = f(it.a); out.b = f(it.b); }
  if (out.c) { out.c = f(it.c); out.rx = it.rx * sx; out.ry = it.ry * sy; }
  return out;
}

// --- selection ---------------------------------------------------------------
const SEL_PAD = 8;
const sel = { id: null, mode: null, start: null, orig: null, anchor: null, corner: null, changed: false };
const selected = () => (sel.id === null ? null : page().items.find((it) => it.id === sel.id) || null);
function deselect() { sel.id = null; sel.mode = null; refreshUI(); }

function corners(b) {
  return { nw: { x: b.x0, y: b.y0 }, ne: { x: b.x1, y: b.y0 }, sw: { x: b.x0, y: b.y1 }, se: { x: b.x1, y: b.y1 } };
}
const OPPOSITE = { nw: "se", ne: "sw", sw: "ne", se: "nw" };

function selectItem(it) {
  sel.id = it.id;
  // Show the item's own colour and width in the controls.
  const ci = COLORS.findIndex(([, hex]) => hex === it.color);
  if (ci >= 0) state.colorIdx = ci;
  state.size = it.width;
  sizeInput.value = it.width;
  refreshUI();
}

function selPress(p, source) {
  const tol = source === "hand" ? 20 : 8;
  const it = selected();
  if (it) {
    const box = bbox(it, SEL_PAD), cs = corners(box);
    const handle = Object.keys(cs).find((k) => dist(cs[k], p) <= (source === "hand" ? 26 : 12));
    if (handle) {
      // Scale about the shape's own opposite corner; the handle sits a little outside its corner.
      const raw = corners(bbox(it, -it.width / 2));
      const corner = raw[handle];
      Object.assign(sel, { mode: "resize", corner, anchor: raw[OPPOSITE[handle]],
        grab: { x: cs[handle].x - corner.x, y: cs[handle].y - corner.y } });
    } else if (p.x >= box.x0 && p.x <= box.x1 && p.y >= box.y0 && p.y <= box.y1) {
      sel.mode = "move";
    } else sel.mode = null;
    if (sel.mode) { Object.assign(sel, { start: p, orig: structuredClone(it), changed: false }); return; }
  }
  const hit = hitTest(p, tol);
  if (hit) {
    selectItem(hit);
    Object.assign(sel, { mode: "move", start: p, orig: structuredClone(hit), changed: false });
  } else deselect();
}

function selDrag(p) {
  if (!sel.mode) return;
  if (!sel.changed) {
    if (dist(p, sel.start) < 3) return;
    checkpoint();
    sel.changed = true;
  }
  let next;
  if (sel.mode === "move") {
    const dx = p.x - sel.start.x, dy = p.y - sel.start.y;
    next = mapItem(sel.orig, (q) => ({ x: q.x + dx, y: q.y + dy }));
  } else {
    const { anchor: o, corner: c, grab } = sel;
    // A flat shape (e.g. a horizontal line) keeps its size along the flat axis.
    const scale = (to, from, origin) => Math.abs(from - origin) < 2 ? 1
      : Math.max(0.05, Math.min(20, (to - origin) / (from - origin)));
    const sx = scale(p.x - grab.x, c.x, o.x), sy = scale(p.y - grab.y, c.y, o.y);
    next = mapItem(sel.orig, (q) => ({ x: o.x + (q.x - o.x) * sx, y: o.y + (q.y - o.y) * sy }), sx, sy);
  }
  const items = page().items;
  items[items.findIndex((it) => it.id === sel.id)] = next;
  inkDirty = true;
}

function selRelease() { sel.mode = null; sel.changed = false; }

// Coalesce repeated width changes (e.g. hovering the slider) into one undo step.
let lastStyleEdit = { id: null, kind: null, at: 0 };
function editSelected(kind, apply) {
  const it = selected();
  if (!it) return false;
  const now = performance.now();
  if (lastStyleEdit.id !== it.id || lastStyleEdit.kind !== kind || now - lastStyleEdit.at > 1500) checkpoint();
  lastStyleEdit = { id: it.id, kind, at: now };
  apply(it);
  inkDirty = true;
  return true;
}

// --- strokes (pointer or hand) -------------------------------------------------
function beginStroke(p, source) {
  if (stroke.active) return;
  if (source === "hand" && inUI(p)) return;  // don't start strokes on the toolbars
  hideIntroHelp();
  Object.assign(stroke, { active: true, source, item: null, start: p, end: p });
  if (selecting()) return selPress(p, source);
  if (freehand()) {
    checkpoint();
    stroke.item = state.erasing
      ? { id: nextId++, type: "erase", width: strokeWidth(), pts: [p] }
      : { id: nextId++, type: "stroke", color: inkColor(), width: strokeWidth(), pts: [p] };
    page().items.push(stroke.item);
    drawItem(ink, stroke.item);
  }
}

function extendStroke(p) {
  if (!stroke.active) return;
  stroke.end = p;
  if (selecting()) return selDrag(p);
  if (!freehand() || !stroke.item) return;
  if (stroke.source === "hand" && inUI(p)) return;
  const pts = stroke.item.pts, last = pts[pts.length - 1];
  if (dist(last, p) < 1) return;
  pts.push(p);
  // Draw only the newest curve segment; the full redraw happens when the stroke ends.
  ink.save();
  styleFor(ink, stroke.item.width, stroke.item.color || "#000");
  if (stroke.item.type === "erase") ink.globalCompositeOperation = "destination-out";
  ink.beginPath();
  const n = pts.length;
  if (n === 2) { ink.moveTo(pts[0].x, pts[0].y); ink.lineTo(p.x, p.y); }
  else {
    const m1 = mid(pts[n - 3], pts[n - 2]), m2 = mid(pts[n - 2], pts[n - 1]);
    ink.moveTo(m1.x, m1.y); ink.quadraticCurveTo(pts[n - 2].x, pts[n - 2].y, m2.x, m2.y);
  }
  ink.stroke();
  ink.restore();
}

function endStroke() {
  if (!stroke.active) return;
  stroke.active = false;
  if (selecting()) return selRelease();
  if (freehand()) inkDirty = true;
  else if (dist(stroke.start, stroke.end) > 6) {
    checkpoint();
    const it = shapeItem(state.tool, stroke.start, stroke.end, inkColor(), state.size);
    page().items.push({ id: nextId++, ...it });
    inkDirty = true;
  }
  stroke.item = null;
}

// --- actions -----------------------------------------------------------------
let toastTimer;
function toast(msg, ms = 2200) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), ms);
}

function download(blob, name) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const stamp = () => new Date().toISOString().replace(/[-:]/g, "").replace("T", "_").slice(0, 15);

// A document page with its annotations, at the page's own resolution.
function renderAnnotatedPage(pg) {
  const r = pageRect(pg.src), k = pg.src.width / r.w;
  const out = Object.assign(document.createElement("canvas"), { width: pg.src.width, height: pg.src.height });
  const layer = Object.assign(document.createElement("canvas"), { width: out.width, height: out.height });
  const lc = layer.getContext("2d");
  lc.setTransform(k, 0, 0, k, -r.x * k, -r.y * k);
  for (const it of pg.items) drawItem(lc, it);
  const ctx = out.getContext("2d");
  ctx.drawImage(pg.src, 0, 0);
  ctx.drawImage(layer, 0, 0);
  return out;
}

async function exportPdf() {
  toast("Preparing PDF…", 10000);
  await loadScript("jspdf");
  const { jsPDF } = window.jspdf;
  let pdf;
  for (const pg of pages) {
    const { w, h } = pg.size, orientation = w > h ? "l" : "p";
    if (!pdf) pdf = new jsPDF({ unit: "pt", format: [w, h], orientation });
    else pdf.addPage([w, h], orientation);
    pdf.addImage(renderAnnotatedPage(pg).toDataURL("image/jpeg", 0.92), "JPEG", 0, 0, w, h);
  }
  const base = docName.replace(/\.[^.]+$/, "");
  download(pdf.output("blob"), `${base}_annotated.pdf`);
  toast(`Saved ${base}_annotated.pdf (${pages.length} page${pages.length > 1 ? "s" : ""})`);
}

const actions = {
  undo() { endStroke(); toast(restore(page().undo, page().redo) ? "Undo" : "Nothing to undo"); },
  redo() { endStroke(); toast(restore(page().redo, page().undo) ? "Redo" : "Nothing to redo"); },
  delete() {
    const it = selected();
    if (!it) return toast(state.tool === "select" ? "Nothing selected" : "Pick the Select tool, then an item");
    checkpoint();
    page().items = page().items.filter((x) => x.id !== it.id);
    deselect();
    inkDirty = true;
    toast(`Deleted ${ITEM_LABELS[it.type].toLowerCase()}  (Z to undo)`);
  },
  clear() {
    endStroke();
    if (!page().items.length) return toast(docName ? "This page has no notes" : "Canvas is already empty");
    checkpoint();
    page().items = [];
    deselect();
    inkDirty = true;
    toast(`${docName ? "Page notes" : "Canvas"} cleared  (Z to undo)`);
  },
  save() {
    if (docName) return exportPdf().catch((err) => toast(err.message));
    if (!hasInk()) return toast("Nothing to save yet");
    if (inkDirty) renderInk();
    const out = Object.assign(document.createElement("canvas"), { width: W, height: H });
    const ctx = out.getContext("2d");
    ctx.drawImage(bg.canvas, 0, 0);
    ctx.drawImage(ink.canvas, 0, 0);
    out.toBlob((blob) => { download(blob, `air_canvas_${stamp()}.png`); toast("Saved PNG"); });
  },
  open() { $("#file").click(); },
  prev() { goToPage(pageIdx - 1); },
  next() { goToPage(pageIdx + 1); },
  close() { closeDocument(); },
};

function selectColor(i) {
  state.colorIdx = i;
  state.erasing = false;
  if (selecting() && editSelected("color", (it) => { it.color = COLORS[i][1]; })) toast(`Colour: ${COLORS[i][0]}`);
  refreshUI();
}
function selectEraser() { state.erasing = true; deselect(); }
function selectTool(t) {
  state.tool = t;
  state.erasing = false;
  if (t !== "select") deselect();
  refreshUI();
}
function setSize(v) {
  const size = Math.round(Math.min(MAX_SIZE, Math.max(MIN_SIZE, v)));
  if (size === state.size) return;
  state.size = size;
  sizeInput.value = size;
  if (selecting()) editSelected("width", (it) => { it.width = size; });
  refreshUI();
}
function cycleBackground() {
  const n = docName ? BACKGROUNDS.length : BACKGROUNDS.length - 1;
  state.bgIdx = (state.bgIdx + 1) % n;
  toast(`Background: ${BACKGROUNDS[state.bgIdx]}`);
  refreshUI();
}
function cycleTool() {
  const keys = Object.keys(TOOL_LABELS);
  selectTool(keys[(keys.indexOf(state.tool) + 1) % keys.length]);
  toast(`Tool: ${TOOL_LABELS[state.tool]}`);
}

// --- documents -----------------------------------------------------------------
async function openFile(file) {
  if (!file) return;
  endStroke();
  toast(`Opening ${file.name}…`, 60000);
  try {
    const loaded = await loadDocument(file, (i, n) => toast(`Opening ${file.name}: page ${i} of ${n}…`, 60000));
    if (!docName) { bgBeforeDoc = state.bgIdx; boardBeforeDoc = pages[0]; }
    pages = loaded.map((p) => newPage(p.src, p.size));
    pageIdx = 0;
    docName = file.name;
    state.bgIdx = BACKGROUNDS.indexOf("Document");
    deselect();
    inkDirty = true;
    const extra = loaded.truncated ? " (first 60 pages)" : "";
    toast(`${file.name}: ${pages.length} page${pages.length > 1 ? "s" : ""}${extra}. Draw on it, then Save for a PDF.`, 4000);
  } catch (err) {
    console.error(err);
    toast(err.message || "Could not open that file", 5000);
  }
  refreshUI();
}

function goToPage(i) {
  if (!docName || i < 0 || i >= pages.length || i === pageIdx) return;
  endStroke();
  deselect();
  pageIdx = i;
  inkDirty = true;
  toast(`Page ${i + 1} of ${pages.length}`);
  refreshUI();
}

function closeDocument() {
  if (!docName) return;
  endStroke();
  pages = [boardBeforeDoc || newPage()];  // back to the drawing from before the document
  boardBeforeDoc = null;
  pageIdx = 0;
  docName = null;
  state.bgIdx = bgBeforeDoc;
  deselect();
  inkDirty = true;
  toast("Document closed");
  refreshUI();
}

// --- UI ----------------------------------------------------------------------
function buildPalette() {
  const bar = $("#swatches");
  COLORS.forEach(([name, hex], i) => {
    const b = Object.assign(document.createElement("button"),
      { className: "btn swatch", ariaLabel: name });
    Object.assign(b.dataset, { tip: name, dwell: 350, color: i });
    b.style.setProperty("--c", hex);
    b.onclick = () => selectColor(i);
    bar.append(b);
  });
  const eraser = Object.assign(document.createElement("button"),
    { className: "btn eraser", ariaLabel: "Eraser", onclick: selectEraser });
  Object.assign(eraser.dataset, { tip: "Eraser", dwell: 350, eraser: "" });
  eraser.innerHTML = '<svg viewBox="0 0 24 24"><path d="m14 4 6 6-9 9H6l-3-3z" fill="#f0c8d2"/><path d="M8 19h12"/></svg>';
  bar.append(eraser);
}

function refreshUI() {
  document.querySelectorAll("[data-color]").forEach((b) =>
    b.classList.toggle("active", !state.erasing && +b.dataset.color === state.colorIdx));
  document.querySelector("[data-eraser]").classList.toggle("active", state.erasing);
  document.querySelectorAll("[data-tool]").forEach((b) =>
    b.classList.toggle("active", !state.erasing && b.dataset.tool === state.tool));
  $("#size-out").textContent = `${state.size}px`;
  const it = selected();
  $("#st-tool").textContent = it ? `Selected: ${ITEM_LABELS[it.type]} ${it.width}px`
    : `${state.erasing ? "Eraser" : TOOL_LABELS[state.tool]}${selecting() ? "" : ` ${strokeWidth()}px`}`;
  $("#st-bg").textContent = BACKGROUNDS[state.bgIdx];
  document.querySelector('[data-action="delete"]').classList.toggle("dim", !it);
  $("#docnav").hidden = !docName;
  $("#open-btn").textContent = docName ? "Open another file" : "Open file";
  if (docName) {
    $("#page-label").textContent = `${pageIdx + 1} / ${pages.length}`;
    $("#page-label").title = docName;
    document.querySelector('[data-action="prev"]').classList.toggle("dim", pageIdx === 0);
    document.querySelector('[data-action="next"]').classList.toggle("dim", pageIdx === pages.length - 1);
  }
}

// Dwell-to-select: hover a button with two fingers until its ring fills.
const dwell = { el: null, since: 0, latched: false };
function updateDwell(clientPt, now) {
  let best = null, bestD = Infinity;
  if (clientPt) {
    for (const el of document.querySelectorAll("[data-dwell]")) {
      if (el.closest("[hidden]")) continue;
      const r = el.getBoundingClientRect();
      const d = Math.hypot(clientPt.x - (r.left + r.width / 2), clientPt.y - (r.top + r.height / 2));
      if (d < r.width * 0.65 && d < bestD) { best = el; bestD = d; }
    }
  }
  if (best !== dwell.el) {
    dwell.el?.classList.remove("hover");
    dwell.el?.style.setProperty("--p", 0);
    Object.assign(dwell, { el: best, since: now, latched: false });
    best?.classList.add("hover");
  }
  if (!dwell.el || dwell.latched) return;
  const p = Math.min(1, (now - dwell.since) / (+dwell.el.dataset.dwell / 1000));
  dwell.el.style.setProperty("--p", p);
  if (p >= 1) {
    dwell.latched = true;  // must leave the button before it can fire again
    dwell.el.style.setProperty("--p", 0);
    dwell.el.click();
    dwell.el.classList.remove("flash");
    void dwell.el.offsetWidth;
    dwell.el.classList.add("flash");
  }
}

function updateSliderHover(clientPt) {
  const r = sizeInput.getBoundingClientRect();
  const hit = clientPt && Math.abs(clientPt.x - (r.left + r.width / 2)) < r.width * 1.5 &&
    clientPt.y >= r.top - 10 && clientPt.y <= r.bottom + 10;
  sizeInput.classList.toggle("hover", !!hit);
  if (hit) {
    const frac = Math.min(1, Math.max(0, (clientPt.y - r.top) / r.height));
    setSize(MAX_SIZE - frac * (MAX_SIZE - MIN_SIZE));
  }
}

// --- per-frame hand logic --------------------------------------------------------
function onHand(landmarks, t) {
  let raw = null;
  if (landmarks) {
    const pts = landmarks.map((lm) => ({ x: (1 - lm.x) * W, y: lm.y * H }));  // mirrored
    const fingers = fingersUp(pts);
    state.hand = pts;
    state.lastSeen = t;
    state.cursor = { x: filterX.filter(pts[8].x, t), y: filterY.filter(pts[8].y, t) };
    raw = classify(fingers);
    state.gesture = stabilizer.update(raw);
  } else if (t - state.lastSeen > HAND_LOST_GRACE) {
    if (stroke.source === "hand") endStroke();
    state.hand = state.cursor = null;
    filterX.reset(); filterY.reset();
    stabilizer.force(Gesture.NONE);
    state.gesture = Gesture.NONE;
  } else {
    return;  // brief dropout: hold state, don't extend the stroke
  }

  const pointer = state.gesture === Gesture.HOVER ? toClient(state.cursor) : null;
  updateDwell(pointer, t);
  updateSliderHover(pointer);
  if (state.hand) state.hoverPt = state.gesture === Gesture.HOVER ? state.cursor : null;

  if (state.gesture === Gesture.DRAW) {
    if (!stroke.active) beginStroke(state.cursor, "hand");
    // Hold still while the pose is changing, so a folding finger doesn't drag the stroke along.
    else if (stroke.source === "hand" && raw === Gesture.DRAW) extendStroke(state.cursor);
  } else if (stroke.source === "hand") {
    endStroke();
  }
}

// --- rendering ---------------------------------------------------------------
function drawBackground() {
  const mode = BACKGROUNDS[state.bgIdx];
  if (mode === "Document") {
    bg.fillStyle = "#dfe2e6";
    bg.fillRect(0, 0, W, H);
    const src = page().src, r = pageRect(src);
    bg.save();
    bg.shadowColor = "rgba(0,0,0,0.25)";
    bg.shadowBlur = 18;
    bg.shadowOffsetY = 4;
    bg.fillStyle = "#fff";
    bg.fillRect(r.x, r.y, r.w, r.h);
    bg.restore();
    bg.imageSmoothingQuality = "high";  // keeps small text readable
    bg.drawImage(src, r.x, r.y, r.w, r.h);
    return;
  }
  if (mode === "Whiteboard" || mode === "Blackboard") {
    bg.fillStyle = mode === "Whiteboard" ? "#f5f5f5" : "#181818";
    bg.fillRect(0, 0, W, H);
    return;
  }
  bg.save();
  bg.translate(W, 0);
  bg.scale(-1, 1);
  bg.drawImage(video, 0, 0, W, H);
  bg.restore();
  if (mode === "Dimmed") { bg.fillStyle = "rgba(0,0,0,0.65)"; bg.fillRect(0, 0, W, H); }
}

function drawSelection() {
  if (!selecting()) return;
  const hover = state.hoverPt && !sel.mode ? hitTest(state.hoverPt, stroke.source === "hand" ? 20 : 8) : null;
  const it = selected();
  if (hover && hover !== it) {
    const b = bbox(hover, SEL_PAD);
    fx.save();
    fx.setLineDash([4, 4]); fx.lineWidth = 1.5; fx.strokeStyle = ACCENT;
    fx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
    fx.restore();
  }
  if (!it) return;
  const b = bbox(it, SEL_PAD);
  fx.save();
  fx.setLineDash([6, 5]); fx.lineWidth = 2; fx.strokeStyle = ACCENT;
  fx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
  fx.setLineDash([]);
  for (const c of Object.values(corners(b))) {
    fx.fillStyle = "#fff"; fx.fillRect(c.x - 7, c.y - 7, 14, 14);
    fx.strokeRect(c.x - 7, c.y - 7, 14, 14);
  }
  fx.restore();
}

function renderFx() {
  fx.clearRect(0, 0, W, H);
  const board = isBoard();

  if (state.hand && (state.skeleton || board)) {
    fx.lineWidth = 2;
    fx.strokeStyle = board ? "#969696" : "#dcdcdc";
    fx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      fx.moveTo(state.hand[a].x, state.hand[a].y);
      fx.lineTo(state.hand[b].x, state.hand[b].y);
    }
    fx.stroke();
    fx.fillStyle = ACCENT;
    for (const p of state.hand) { fx.beginPath(); fx.arc(p.x, p.y, 4, 0, Math.PI * 2); fx.fill(); }
  }

  if (stroke.active && !freehand() && !selecting()) {
    drawItem(fx, shapeItem(state.tool, stroke.start, stroke.end, inkColor(), state.size));
  }
  drawSelection();

  const c = state.cursor;
  if (!c) return;
  const circle = (r, color, fill, width = 2) => {
    fx.beginPath(); fx.arc(c.x, c.y, r, 0, Math.PI * 2);
    if (fill) { fx.fillStyle = color; fx.fill(); } else { fx.lineWidth = width; fx.strokeStyle = color; fx.stroke(); }
  };
  if (state.gesture === Gesture.HOVER) {
    const m = state.hand[12];
    fx.lineWidth = 2; fx.strokeStyle = "#fff";
    fx.beginPath(); fx.moveTo(c.x, c.y); fx.lineTo(m.x, m.y); fx.stroke();
    fx.fillStyle = "#c8c8c8"; fx.beginPath(); fx.arc(m.x, m.y, 7, 0, Math.PI * 2); fx.fill();
    circle(11, "#fff", true);
    circle(15, "#282828", false);
  } else if (state.gesture === Gesture.DRAW) {
    if (selecting()) { circle(9, ACCENT, true); circle(13, "#fff", false); return; }
    const r = Math.max(3, strokeWidth() / 2);
    if (state.erasing) { circle(r, "#fff", false); circle(r, "#282828", false, 1); }
    else { circle(r + 2, "#fff", false); circle(Math.max(2, r - 1), inkColor(), true); }
  } else {
    circle(8, "#c8c8c8", false);
  }
}

let fpsAvg = 0, lastDetect = 0, lastStatus = 0;
function updateStatus(now) {
  if (now - lastStatus < 0.25) return;
  lastStatus = now;
  $("#st-gesture").textContent = state.gesture;
  $("#st-fps").textContent = `${fpsAvg.toFixed(0)} fps`;
}

// --- camera ------------------------------------------------------------------
let landmarker = null, stream = null, running = false;
const isPhone = (label) => /iphone|continuity|desk view/i.test(label);
const isBuiltin = (label) => /facetime|built-in|integrated/i.test(label);

// Resizing the canvases rescales every page's items to the new size.
function resizeCanvases(w, h) {
  if (ink.canvas.width === w && ink.canvas.height === h) return;
  const sx = w / ink.canvas.width, sy = h / ink.canvas.height;
  const f = (q) => ({ x: q.x * sx, y: q.y * sy });
  for (const pg of pages) {
    pg.items = pg.items.map((it) => mapItem(it, f, sx, sy));
    pg.undo.length = pg.redo.length = 0;
  }
  W = w; H = h;
  for (const ctx of [bg, ink, fx]) Object.assign(ctx.canvas, { width: W, height: H });
  inkDirty = true;
  fitStage();
}

function fitStage() {
  const ar = W / H;
  const width = Math.min(innerWidth, innerHeight * ar);
  stage.style.width = `${width}px`;
  stage.style.aspectRatio = `${W} / ${H}`;
}

async function startCamera(deviceId) {
  stream?.getTracks().forEach((t) => t.stop());
  const size = { width: { ideal: 1280 }, height: { ideal: 720 } };
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false, video: deviceId ? { deviceId: { exact: deviceId }, ...size } : size,
  });
  video.srcObject = stream;
  await video.play();

  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const track = stream.getVideoTracks()[0];
  // Prefer the laptop's built-in camera over an iPhone connected via Continuity Camera.
  if (!deviceId && isPhone(track.label)) {
    const builtin = cams.find((d) => isBuiltin(d.label) && !isPhone(d.label));
    if (builtin) return startCamera(builtin.deviceId);
  }

  const select = $("#camera-select");
  const current = track.getSettings().deviceId;
  select.replaceChildren(...cams.map((d, i) =>
    new Option(d.label || `Camera ${i + 1}`, d.deviceId, false, d.deviceId === current)));
  try { localStorage.setItem("airCanvasCamera", current); } catch {}

  resizeCanvases(video.videoWidth || 1280, video.videoHeight || 720);
}

function loop(ms) {
  requestAnimationFrame(loop);
  if (!running) return;
  const now = ms / 1000;
  if (video.readyState >= 2) {
    if (!isBoard()) drawBackground();
    if (video.currentTime !== loop.lastVideoTime) {
      loop.lastVideoTime = video.currentTime;
      const res = landmarker.detectForVideo(video, ms);
      onHand(res.landmarks?.[0], now);
      if (lastDetect) fpsAvg = fpsAvg ? fpsAvg * 0.9 + 0.1 / (now - lastDetect) : 1 / (now - lastDetect);
      lastDetect = now;
    }
  }
  if (isBoard()) drawBackground();
  if (inkDirty && !stroke.item) renderInk();
  renderFx();
  updateStatus(now);
}

// --- input -------------------------------------------------------------------
function toggleHelp(force) { $("#help").classList.toggle("hidden", force === undefined ? undefined : !force); }
function hideIntroHelp() { if (!toggleHelp.pinned) toggleHelp(false); }

function bindInput() {
  const canvasFx = fx.canvas;
  canvasFx.addEventListener("pointerdown", (e) => {
    canvasFx.setPointerCapture(e.pointerId);
    beginStroke(toCanvas(e.clientX, e.clientY), "pointer");
  });
  canvasFx.addEventListener("pointermove", (e) => {
    const p = toCanvas(e.clientX, e.clientY);
    if (stroke.source === "pointer" && stroke.active) extendStroke(p);
    else if (!state.hand) state.hoverPt = p;
    canvasFx.style.cursor = selecting() ? (selected() || hitTest(p, 8) ? "move" : "default") : "crosshair";
  });
  canvasFx.addEventListener("pointerleave", () => { if (!state.hand) state.hoverPt = null; });
  for (const type of ["pointerup", "pointercancel"]) {
    canvasFx.addEventListener(type, () => { if (stroke.source === "pointer") endStroke(); });
  }

  document.querySelectorAll("[data-tool]").forEach((b) => (b.onclick = () => selectTool(b.dataset.tool)));
  document.querySelectorAll("[data-action]").forEach((b) => (b.onclick = () => actions[b.dataset.action]()));
  sizeInput.oninput = () => setSize(+sizeInput.value);
  $("#st-bg").onclick = cycleBackground;
  $("#open-btn").onclick = actions.open;
  $("#file").onchange = (e) => { openFile(e.target.files[0]); e.target.value = ""; };
  $("#help-btn").onclick = () => { toggleHelp.pinned = true; toggleHelp(true); };
  $("#help").onclick = () => { toggleHelp.pinned = false; toggleHelp(false); };
  $("#camera-select").onchange = (e) => startCamera(e.target.value).catch(cameraError);
  addEventListener("resize", fitStage);

  // Drop a file anywhere to annotate it.
  addEventListener("dragover", (e) => { e.preventDefault(); stage.classList.add("dropping"); });
  addEventListener("dragleave", (e) => { if (!e.relatedTarget) stage.classList.remove("dropping"); });
  addEventListener("drop", (e) => {
    e.preventDefault();
    stage.classList.remove("dropping");
    openFile(e.dataTransfer.files[0]);
  });

  addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.target.tagName === "SELECT") return;
    const k = e.key.toLowerCase();
    const handlers = {
      h: () => { toggleHelp.pinned = $("#help").classList.contains("hidden"); toggleHelp(toggleHelp.pinned); },
      z: actions.undo, u: actions.undo, y: actions.redo, r: actions.redo,
      c: actions.clear, s: actions.save, b: cycleBackground, t: cycleTool, e: selectEraser,
      v: () => selectTool("select"), o: actions.open,
      delete: actions.delete, backspace: actions.delete, escape: deselect,
      arrowleft: actions.prev, pageup: actions.prev, arrowright: actions.next, pagedown: actions.next,
      k: () => { state.skeleton = !state.skeleton; },
      f: () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(),
      "[": () => setSize(state.size - 2), "-": () => setSize(state.size - 2),
      "]": () => setSize(state.size + 2), "=": () => setSize(state.size + 2),
    };
    if (handlers[k]) handlers[k]();
    else if (/^[1-8]$/.test(k)) selectColor(+k - 1);
    else return;
    e.preventDefault();
  });
}

function cameraError(err) {
  console.error(err);
  $("#intro").classList.remove("hidden");
  $("#intro-status").textContent = err.name === "NotAllowedError"
    ? "Camera access was blocked. Allow it in your browser's site settings and try again."
    : `Could not start the camera (${err.message}).`;
  $("#start").disabled = false;
  $("#start").textContent = "Try again";
}

async function loadLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
    minTrackingConfidence: 0.6,
  });
  try { return await HandLandmarker.createFromOptions(fileset, options("GPU")); }
  catch { return await HandLandmarker.createFromOptions(fileset, options("CPU")); }
}

async function init() {
  buildPalette();
  bindInput();
  refreshUI();
  resizeCanvases(W, H);
  Object.assign(ink.canvas, { width: W, height: H });
  fitStage();
  requestAnimationFrame(loop);

  const start = $("#start");
  try {
    landmarker = await loadLandmarker();
    start.disabled = false;
    start.textContent = "Start camera";
  } catch (err) {
    console.error(err);
    start.textContent = "Could not load the hand model";
    $("#intro-status").textContent = "Check your connection and reload the page.";
    return;
  }

  start.onclick = async () => {
    start.disabled = true;
    start.textContent = "Starting camera…";
    let saved = null;
    try { saved = localStorage.getItem("airCanvasCamera"); } catch {}
    try {
      await startCamera(saved).catch(() => startCamera());
      $("#intro").classList.add("hidden");
      toggleHelp(true);
      running = true;
    } catch (err) {
      cameraError(err);
    }
  };
}

init();
