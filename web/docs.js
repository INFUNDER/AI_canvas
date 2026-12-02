// Turns an uploaded file into page images that can be annotated.
// Supported: PDF, Word (.docx), images and plain text. Libraries load on first use.
const CDN = "https://cdn.jsdelivr.net/npm/";
const PDFJS = CDN + "pdfjs-dist@4.10.38/build/pdf.min.mjs";
const PDF_WORKER = CDN + "pdfjs-dist@4.10.38/build/pdf.worker.min.mjs";
const SCRIPTS = {
  jszip: CDN + "jszip@3.10.1/dist/jszip.min.js",
  docx: CDN + "docx-preview@0.3.5/dist/docx-preview.min.js",
  html2canvas: CDN + "html2canvas@1.4.1/dist/html2canvas.min.js",
  jspdf: CDN + "jspdf@2.5.2/dist/jspdf.umd.min.js",
};
const MAX_PAGES = 60;
const MAX_SIDE = 2000;   // longest side of a rendered page, in pixels

const loaded = {};
export function loadScript(name) {
  loaded[name] ??= new Promise((resolve, reject) => {
    const s = Object.assign(document.createElement("script"), { src: SCRIPTS[name], async: true });
    s.onload = resolve;
    s.onerror = () => reject(new Error(`Could not load ${name}. Check your internet connection.`));
    document.head.append(s);
  });
  return loaded[name];
}

const canvasOf = (w, h) => Object.assign(document.createElement("canvas"),
  { width: Math.round(w), height: Math.round(h) });

// A page is { src: canvas, size: { w, h } } where size is in PDF points.
export async function loadDocument(file, progress = () => {}) {
  const name = file.name.toLowerCase();
  const ext = name.slice(name.lastIndexOf(".") + 1);
  if (ext === "pdf" || file.type === "application/pdf") return loadPdf(file, progress);
  if (ext === "docx") return loadDocx(file, progress);
  if (file.type.startsWith("image/")) return [await loadImage(file)];
  if (["txt", "md", "csv", "log", "json"].includes(ext) || file.type.startsWith("text/")) {
    return loadText(await file.text());
  }
  if (["doc", "ppt", "pptx", "xls", "xlsx", "odt"].includes(ext)) {
    throw new Error(`.${ext} files can't be opened directly. Save it as PDF first, then open the PDF.`);
  }
  throw new Error("Unsupported file. Open a PDF, Word (.docx), image or text file.");
}

// --- PDF ---------------------------------------------------------------------
let pdfjs;
async function getPdfjs() {
  if (pdfjs) return pdfjs;
  pdfjs = await import(PDFJS);
  try {
    // A cross-origin worker script is not allowed directly, so wrap it in a same-origin blob.
    const blob = new Blob([`import "${PDF_WORKER}";`], { type: "text/javascript" });
    pdfjs.GlobalWorkerOptions.workerPort = new Worker(URL.createObjectURL(blob), { type: "module" });
  } catch {
    pdfjs.GlobalWorkerOptions.workerSrc = PDF_WORKER;
  }
  return pdfjs;
}

async function loadPdf(file, progress) {
  const lib = await getPdfjs();
  const pdf = await lib.getDocument({ data: await file.arrayBuffer() }).promise;
  const count = Math.min(pdf.numPages, MAX_PAGES);
  const pages = [];
  for (let i = 1; i <= count; i++) {
    progress(i, count);
    const p = await pdf.getPage(i);
    const base = p.getViewport({ scale: 1 });
    const viewport = p.getViewport({ scale: Math.min(3, MAX_SIDE / Math.max(base.width, base.height)) });
    const c = canvasOf(viewport.width, viewport.height);
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, c.width, c.height);
    await p.render({ canvasContext: ctx, viewport }).promise;
    pages.push({ src: c, size: { w: base.width, h: base.height } });
  }
  pages.truncated = pdf.numPages > count;
  return pages;
}

// --- Word (.docx) --------------------------------------------------------------
async function loadDocx(file, progress) {
  await loadScript("jszip");
  await Promise.all([loadScript("docx"), loadScript("html2canvas")]);
  const host = Object.assign(document.createElement("div"), { className: "docx-host" });
  document.body.append(host);
  try {
    await window.docx.renderAsync(await file.arrayBuffer(), host, host, {
      inWrapper: false, breakPages: true, renderHeaders: true, renderFooters: true,
      useBase64URL: true, experimental: true,
    });
    const sections = [...host.querySelectorAll("section.docx")];
    if (!sections.length) throw new Error("This Word file has no pages to show.");
    const pages = [];
    for (const [i, section] of sections.entries()) {
      progress(i + 1, sections.length);
      const scale = Math.min(3, MAX_SIDE / Math.max(section.offsetWidth, section.offsetHeight / 1.4142));
      const shot = await window.html2canvas(section, { scale, backgroundColor: "#ffffff", logging: false });
      pages.push(...splitTall(shot, section.offsetWidth * 0.75));
      if (pages.length >= MAX_PAGES) break;
    }
    return pages.slice(0, MAX_PAGES);
  } finally {
    host.remove();
  }
}

// A Word section without page breaks renders as one long strip: cut it into A4-shaped pages.
function splitTall(c, widthPt) {
  const pageH = Math.round(c.width * 1.4142);
  if (c.height <= pageH * 1.15) return [{ src: c, size: { w: widthPt, h: widthPt * c.height / c.width } }];
  const out = [];
  for (let y = 0; y < c.height; y += pageH) {
    const h = Math.min(pageH, c.height - y);
    const part = canvasOf(c.width, pageH);
    const ctx = part.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, part.width, part.height);
    ctx.drawImage(c, 0, y, c.width, h, 0, 0, c.width, h);
    out.push({ src: part, size: { w: widthPt, h: widthPt * 1.4142 } });
  }
  return out;
}

// --- images and text ----------------------------------------------------------
async function loadImage(file) {
  const bmp = await createImageBitmap(file);
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const c = canvasOf(bmp.width * k, bmp.height * k);
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  return { src: c, size: { w: c.width * 0.75, h: c.height * 0.75 } };
}

function loadText(text) {
  const W = 1240, H = 1754, M = 110, LINE = 38;   // A4 at 150 dpi
  const ctx = canvasOf(1, 1).getContext("2d");
  ctx.font = "26px ui-monospace, Menlo, Consolas, monospace";
  const lines = [];
  for (const raw of text.replace(/\t/g, "    ").split(/\r?\n/)) {
    let line = "";
    for (const word of raw.split(/(\s+)/)) {
      if (ctx.measureText(line + word).width > W - 2 * M && line) { lines.push(line); line = word.trimStart(); }
      else line += word;
    }
    lines.push(line);
  }
  const perPage = Math.floor((H - 2 * M) / LINE);
  const pages = [];
  for (let i = 0; i < Math.max(1, lines.length) && pages.length < MAX_PAGES; i += perPage) {
    const c = canvasOf(W, H), g = c.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
    g.fillStyle = "#1e1e1e"; g.font = ctx.font; g.textBaseline = "top";
    lines.slice(i, i + perPage).forEach((l, j) => g.fillText(l, M, M + j * LINE));
    pages.push({ src: c, size: { w: 595, h: 842 } });
  }
  return pages;
}
