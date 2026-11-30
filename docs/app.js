// dustlab web page: load two photos, measure, show the result.
// All measurement lives in dustlab-core.js; this file is only the interface.

import { DustlabError, VERSION, measurePair, toGray, toRow } from "./dustlab-core.js";

const MAX_PIXELS = 4_000_000; // larger photos are reduced before analysis to keep the browser responsive
const TARGET_PCT = 95; // the team's objective: at least 95% clearance per use
const BOX_COLOURS = { roi: "#3cdc5a", ref: "#3cc8ff" };

const FLAG_TITLES = {
  WHOLE_PHOTO: "No test area marked",
  SMEAR: "Probable smearing",
  CLUMP: "Probable clumping",
  AREA_INCREASED: "More white area after than before",
  NEGATIVE_REMOVAL: "More dust after than before",
  GLARE: "Glare or clipped pixels",
  LOW_DUST_BEFORE: "Too little dust in the BEFORE photo",
  NO_PAPER: "No clean paper visible",
  EXPOSURE_DRIFT: "Brightness changed between photos",
  THIN_FILM: "Faint film below the threshold",
  SWEEP_UNSTABLE: "Result depends on the threshold",
  SCATTER_OUTSIDE_ROI: "Dust appeared outside the test area",
  REF_SATURATED: "Gray patch is too bright",
  REF_SCALE_LARGE: "Large exposure correction",
  REF_INSIDE_ROI: "Gray patch is inside the test area",
};

const state = {
  photos: { before: null, after: null },
  roi: null,
  ref: null,
  threshold: null, // null = automatic
  mode: null, // "roi" | "ref" while the user is drawing a box
  drag: null,
  result: null,
  example: null,
};

const $ = (id) => document.getElementById(id);
const panel = (which) => document.querySelector(`.photo[data-which="${which}"]`);
const canvasOf = (which) => panel(which).querySelector("canvas");
const fmt = (v, digits = 1) => (v === null || Number.isNaN(v) ? "n/a" : v.toFixed(digits));

// --- loading photos ----------------------------------------------------------

async function loadPhoto(which, blob, name) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    throw new DustlabError(`This browser cannot read "${name}" as an image. Export the photo as PNG or JPEG and try again.`);
  }
  const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (bitmap.width * bitmap.height)));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const work = new OffscreenCanvas(width, height);
  const ctx = work.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  const imageData = ctx.getImageData(0, 0, width, height);
  const photo = { name, width, height, originalWidth: bitmap.width, originalHeight: bitmap.height, scale, imageData, gray: toGray(imageData.data), view: null };
  bitmap.close();

  const other = state.photos[which === "before" ? "after" : "before"];
  if (other && (other.width !== width || other.height !== height)) {
    state.roi = null; // boxes drawn for another photo size no longer mean anything
    state.ref = null;
  }
  state.photos[which] = photo;
  const el = panel(which);
  el.querySelector(".file-name").textContent = scale < 1 ? `${name} (analysed at ${width}×${height}, reduced from ${bitmap.width}×${bitmap.height})` : `${name} (${width}×${height})`;
  el.querySelector(".drop").hidden = true;
  el.querySelector(".replace").hidden = false;
  el.querySelector(".stage").classList.add("has-photo");
  const canvas = canvasOf(which);
  canvas.hidden = false;
  canvas.width = width;
  canvas.height = height;
}

async function loadFile(which, file) {
  if (!file) return;
  setExample(null);
  await guarded(async () => {
    await loadPhoto(which, file, file.name);
    compute();
  });
}

async function loadExample(example) {
  await guarded(async () => {
    const [before, after] = await Promise.all([example.before, example.after].map(async (path) => (await fetch(`samples/${path}`)).blob()));
    await loadPhoto("before", before, example.before);
    await loadPhoto("after", after, example.after);
    state.roi = example.roi;
    state.ref = null;
    state.threshold = null;
    $("auto-threshold").checked = true;
    setExample(example);
    compute();
  });
}

function setExample(example) {
  state.example = example;
  for (const button of $("example-buttons").querySelectorAll("button")) {
    button.classList.toggle("active", Boolean(example) && button.dataset.name === example.name);
  }
  const note = $("example-note");
  note.hidden = !example;
  if (example) note.textContent = `${example.description} True mass removed in this synthetic pair: ${example.true_removed_pct.toFixed(1)}%.`;
}

async function guarded(action) {
  showError(null);
  try {
    await action();
  } catch (error) {
    if (!(error instanceof DustlabError)) console.error(error);
    showError(error instanceof DustlabError ? error.message : `Something went wrong: ${error.message}`);
  }
}

function showError(message) {
  $("error").hidden = !message;
  $("error").textContent = message || "";
}

// --- measuring ---------------------------------------------------------------

function labelFrom(name) {
  return name.replace(/\.[^.]+$/, "").replace(/_before$/i, "") || "pair";
}

function compute() {
  const { before, after } = state.photos;
  state.result = null;
  showError(null);
  if (before && after) {
    try {
      state.result = measurePair({
        before: before.gray,
        after: after.gray,
        width: before.width,
        height: before.height,
        afterWidth: after.width,
        afterHeight: after.height,
        roi: state.roi,
        ref: state.ref,
        threshold: state.threshold,
        label: labelFrom(before.name),
        beforeFile: before.name,
        afterFile: after.name,
      });
    } catch (error) {
      if (!(error instanceof DustlabError)) throw error;
      showError(error.message);
    }
  }
  for (const which of ["before", "after"]) {
    compose(which);
    draw(which);
  }
  renderTools();
  renderResults();
}

// Photo plus the red "counted as dust" overlay, built once per result so
// dragging a box only has to redraw rectangles.
function compose(which) {
  const photo = state.photos[which];
  if (!photo) return;
  const { width, height, gray } = photo;
  const pixels = new Uint8ClampedArray(photo.imageData.data);
  const r = state.result;
  if (r) {
    const [x0, y0, w, h] = r.roi || [0, 0, width, height];
    const scale = which === "after" ? r.refScale : 1;
    for (let y = y0; y < y0 + h; y++) {
      for (let x = x0; x < x0 + w; x++) {
        const i = y * width + x;
        if (gray[i] * scale > r.threshold) {
          const dim = 0.35 * Math.min(255, gray[i]);
          pixels[4 * i] = 255;
          pixels[4 * i + 1] = dim;
          pixels[4 * i + 2] = dim;
        }
      }
    }
  }
  photo.view = new OffscreenCanvas(width, height);
  photo.view.getContext("2d").putImageData(new ImageData(pixels, width, height), 0, 0);
}

function drawBox(ctx, box, colour, name, lineWidth) {
  if (!box) return;
  const [x, y, w, h] = box;
  ctx.strokeStyle = colour;
  ctx.lineWidth = lineWidth;
  ctx.strokeRect(x + lineWidth / 2, y + lineWidth / 2, w - lineWidth, h - lineWidth);
  ctx.fillStyle = colour;
  ctx.font = `600 ${Math.max(13, lineWidth * 9)}px system-ui, sans-serif`;
  ctx.textBaseline = "top";
  ctx.fillText(name, x + lineWidth * 2.5, y + lineWidth * 2);
}

function draw(which) {
  const photo = state.photos[which];
  if (!photo || !photo.view) return;
  const canvas = canvasOf(which);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(photo.view, 0, 0);
  const lineWidth = Math.max(2, Math.round(photo.width / 300));
  drawBox(ctx, state.roi, BOX_COLOURS.roi, "test area", lineWidth);
  drawBox(ctx, state.ref, BOX_COLOURS.ref, "gray", lineWidth);
  if (state.drag) drawBox(ctx, dragBox(), BOX_COLOURS[state.mode], "", lineWidth);
  canvas.classList.toggle("drawing", Boolean(state.mode));
}

// --- drawing boxes -----------------------------------------------------------

function pointerPosition(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  const clamp = (v, max) => Math.max(0, Math.min(max, v));
  return [
    clamp(Math.round(((event.clientX - rect.left) * canvas.width) / rect.width), canvas.width),
    clamp(Math.round(((event.clientY - rect.top) * canvas.height) / rect.height), canvas.height),
  ];
}

function dragBox() {
  const [x0, y0, x1, y1] = state.drag;
  return [Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0)];
}

function attachDrawing(which) {
  const canvas = canvasOf(which);
  canvas.addEventListener("pointerdown", (event) => {
    if (!state.mode) return;
    canvas.setPointerCapture(event.pointerId);
    const [x, y] = pointerPosition(event, canvas);
    state.drag = [x, y, x, y];
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!state.drag || !canvas.hasPointerCapture(event.pointerId)) return;
    [state.drag[2], state.drag[3]] = pointerPosition(event, canvas);
    draw("before");
    draw("after");
  });
  const finish = (event) => {
    if (!state.drag || !canvas.hasPointerCapture(event.pointerId)) return;
    const box = dragBox();
    const mode = state.mode;
    state.drag = null;
    state.mode = null;
    if (box[2] >= 4 && box[3] >= 4) state[mode] = box;
    compute();
  };
  canvas.addEventListener("pointerup", finish);
  canvas.addEventListener("pointercancel", finish);
}

function setMode(mode) {
  state.mode = state.mode === mode ? null : mode;
  state.drag = null;
  draw("before");
  draw("after");
  renderTools();
}

// --- rendering ---------------------------------------------------------------

function renderTools() {
  const ready = Boolean(state.photos.before && state.photos.after);
  $("tools").hidden = !ready;
  if (!ready) return;
  $("draw-roi").classList.toggle("active", state.mode === "roi");
  $("draw-ref").classList.toggle("active", state.mode === "ref");
  const auto = state.threshold === null;
  const shown = state.result ? Math.round(state.result.threshold) : state.threshold ?? 0;
  $("threshold-range").disabled = auto;
  $("threshold-number").disabled = auto;
  $("threshold-range").value = shown;
  $("threshold-number").value = shown;

  let hint;
  if (state.mode === "roi") hint = "Drag a box on either photo around the test area. Leave out tape, table edges and the gray card: anything bright inside the box is counted as dust.";
  else if (state.mode === "ref") hint = "Drag a box inside something gray that did not change between the photos (a gray card or a clean strip of paper). The AFTER photo is rescaled until it matches.";
  else if (!state.roi) hint = "The whole photo is being measured. Mark the test area so tape, edges and the gray card are not counted as dust.";
  else if (!state.ref) hint = "If the lighting or exposure could have changed between the photos, mark a gray patch so the page can correct for it.";
  else hint = "Test area and gray patch are set. They apply to both photos, so the camera must not have moved.";
  $("tool-hint").textContent = hint;
}

function renderResults() {
  const r = state.result;
  $("results").hidden = !r;
  if (!r) return;

  const pct = r.brightnessRemovedPct;
  $("pct").textContent = Number.isNaN(pct) ? "--" : pct.toFixed(1);
  const verdict = $("verdict");
  verdict.classList.remove("met");
  if (Number.isNaN(pct)) {
    verdict.textContent = "No dust was found in the BEFORE photo, so there is nothing to compare.";
  } else if (pct >= TARGET_PCT) {
    verdict.textContent = `At or above the ${TARGET_PCT}% target.`;
    verdict.classList.add("met");
  } else {
    verdict.textContent = `Below the ${TARGET_PCT}% target by ${(TARGET_PCT - pct).toFixed(1)} points.`;
  }
  const caution = $("caution");
  caution.hidden = r.flags.length === 0;
  caution.textContent = `${r.flags.length} warning${r.flags.length === 1 ? "" : "s"} below. Read ${r.flags.length === 1 ? "it" : "them"} before using this number.`;

  $("stat-area").textContent = `${fmt(r.areaRemovedPct)}%`;
  $("stat-threshold").textContent = fmt(r.threshold, 0);
  $("stat-threshold-label").textContent = r.thresholdSource === "manual" ? "threshold (set by hand)" : "threshold (automatic, from BEFORE)";
  $("stat-sweep").textContent = `${fmt(r.sweepBrightnessSpan)} pts`;
  $("stat-ref").textContent = r.ref ? `×${r.refScale.toFixed(3)}` : "not used";

  const flags = $("flags");
  flags.replaceChildren();
  if (r.flags.length === 0) {
    const ok = document.createElement("div");
    ok.className = "no-flags";
    ok.textContent = "No warnings. Area and brightness agree.";
    flags.append(ok);
  }
  for (const flag of r.flags) {
    const box = document.createElement("div");
    box.className = "flag";
    const title = document.createElement("span");
    title.className = "flag-title";
    title.textContent = FLAG_TITLES[flag.code] || flag.code;
    const code = document.createElement("span");
    code.className = "flag-code";
    code.textContent = flag.code;
    const text = document.createElement("p");
    text.textContent = flag.message;
    box.append(title, code, text);
    flags.append(box);
  }

  fillTable($("numbers"), [
    ["Dust area (% of test area)", fmt(r.before.areaPct, 2), fmt(r.after.areaPct, 2)],
    ["Brightness amount (white-pixel equivalents)", fmt(r.before.amount, 0), fmt(r.after.amount, 0)],
    ["Paper level (0 to 255)", fmt(r.before.paperLevel), fmt(r.after.paperLevel)],
    ["Near-white pixels (%)", fmt(r.before.nearWhitePct, 2), fmt(r.after.nearWhitePct, 2)],
  ]);
  fillTable(
    $("sweep"),
    r.sweep.map((row) => [`${row.offsetPct > 0 ? "+" : ""}${row.offsetPct}%`, fmt(row.threshold), `${fmt(row.areaRemovedPct)}%`, `${fmt(row.brightnessRemovedPct)}%`]),
    r.sweep.findIndex((row) => row.offsetPct === 0)
  );
}

function fillTable(body, rows, nominalIndex = -1) {
  body.replaceChildren(
    ...rows.map((cells, index) => {
      const tr = document.createElement("tr");
      if (index === nominalIndex) tr.className = "nominal";
      tr.append(...cells.map((text) => Object.assign(document.createElement("td"), { textContent: text })));
      return tr;
    })
  );
}

// --- downloads ---------------------------------------------------------------

function download(blob, filename) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function wrapText(ctx, text, maxWidth) {
  const lines = [];
  let line = "";
  for (const word of text.split(" ")) {
    const next = line ? `${line} ${word}` : word;
    if (line && ctx.measureText(next).width > maxWidth) {
      lines.push(line);
      line = `    ${word}`;
    } else {
      line = next;
    }
  }
  return [...lines, line];
}

function downloadDiagnostics() {
  const r = state.result;
  const { before, after } = state.photos;
  if (!r) return;
  const panelWidth = Math.min(900, before.width);
  const panelHeight = Math.round((before.height * panelWidth) / before.width);
  const gap = 10;
  const width = panelWidth * 2 + gap;
  const b = r.before;
  const a = r.after;
  const text = [
    `${r.label}   (${r.beforeFile} -> ${r.afterFile})`,
    `PERCENT REMOVED   brightness ${fmt(r.brightnessRemovedPct)}%   area ${fmt(r.areaRemovedPct)}%`,
    `area of test area ${fmt(b.areaPct, 2)}% -> ${fmt(a.areaPct, 2)}%   brightness amount ${fmt(b.amount, 0)} -> ${fmt(a.amount, 0)}   paper level ${fmt(b.paperLevel)} -> ${fmt(a.paperLevel)}`,
    `threshold ${fmt(r.threshold, 0)} (${r.thresholdSource})   gray-patch scale ${r.refScale.toFixed(3)}   sweep +/-20%: brightness moves ${fmt(r.sweepBrightnessSpan)} pts, area moves ${fmt(r.sweepAreaSpan)} pts`,
    `test area: ${r.roi ? r.roi.join(" ") : "whole photo"}   gray patch: ${r.ref ? r.ref.join(" ") : "none"}   analysed at ${before.width}x${before.height}`,
    ...(r.flags.length ? r.flags.map((flag) => `FLAG ${flag.code}: ${flag.message}`) : ["No flags raised."]),
    `dustlab web ${VERSION}  ${r.timestamp}  red = counted as dust; confirm it matches the visible dust.`,
  ];

  const measure = document.createElement("canvas").getContext("2d");
  measure.font = "15px system-ui, sans-serif";
  const lines = text.flatMap((line) => wrapText(measure, line, width - 20).map((part) => ({ part, flag: line.startsWith("FLAG") })));
  const lineHeight = 22;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = panelHeight + lines.length * lineHeight + 20;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#121212";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(canvasOf("before"), 0, 0, panelWidth, panelHeight);
  ctx.drawImage(canvasOf("after"), panelWidth + gap, 0, panelWidth, panelHeight);
  ctx.font = "bold 18px system-ui, sans-serif";
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#000000";
  ctx.lineWidth = 3;
  for (const [label, x] of [["BEFORE", 8], ["AFTER", panelWidth + gap + 8]]) {
    ctx.strokeText(label, x, panelHeight - 10);
    ctx.fillText(label, x, panelHeight - 10);
  }
  ctx.font = "15px system-ui, sans-serif";
  ctx.textBaseline = "top";
  lines.forEach(({ part, flag }, index) => {
    ctx.fillStyle = flag ? "#ffbe50" : "#ebebeb";
    ctx.fillText(part, 10, panelHeight + 10 + index * lineHeight);
  });
  canvas.toBlob((blob) => download(blob, `${r.label}_diag.png`), "image/png");
}

function downloadCsv() {
  const r = state.result;
  if (!r) return;
  const row = toRow(r);
  row.analysis_scale = state.photos.before.scale;
  row.flag_messages = r.flags.map((flag) => flag.message).join(" | ");
  const cell = (value) => {
    if (typeof value === "number") return Number.isNaN(value) ? "" : String(Math.round(value * 1e4) / 1e4);
    const s = String(value);
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  const csv = `${Object.keys(row).join(",")}\n${Object.values(row).map(cell).join(",")}\n`;
  download(new Blob([csv], { type: "text/csv" }), `${r.label}_result.csv`);
}

// --- wiring ------------------------------------------------------------------

function wirePanel(which) {
  const el = panel(which);
  const input = el.querySelector("input[type=file]");
  const stage = el.querySelector(".stage");
  input.addEventListener("change", () => {
    loadFile(which, input.files[0]);
    input.value = "";
  });
  el.querySelector(".replace").addEventListener("click", () => input.click());
  stage.addEventListener("dragover", (event) => {
    event.preventDefault();
    stage.classList.add("dragover");
  });
  stage.addEventListener("dragleave", () => stage.classList.remove("dragover"));
  stage.addEventListener("drop", (event) => {
    event.preventDefault();
    stage.classList.remove("dragover");
    loadFile(which, event.dataTransfer.files[0]);
  });
  attachDrawing(which);
}

function setThreshold(value) {
  const n = Math.max(0, Math.min(254, Math.round(Number(value))));
  if (Number.isNaN(n)) return;
  state.threshold = n;
  compute();
}

async function loadExamples() {
  try {
    const examples = await (await fetch("samples/samples.json")).json();
    for (const example of examples) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = example.title;
      button.dataset.name = example.name;
      button.addEventListener("click", () => loadExample(example));
      $("example-buttons").append(button);
    }
  } catch {
    document.querySelector(".examples").hidden = true; // opened from a file, or samples missing
  }
}

function init() {
  wirePanel("before");
  wirePanel("after");
  $("draw-roi").addEventListener("click", () => setMode("roi"));
  $("draw-ref").addEventListener("click", () => setMode("ref"));
  $("clear-boxes").addEventListener("click", () => {
    state.roi = null;
    state.ref = null;
    state.mode = null;
    compute();
  });
  $("auto-threshold").addEventListener("change", (event) => {
    state.threshold = event.target.checked ? null : Math.round(state.result ? state.result.threshold : 128);
    compute();
  });
  $("threshold-range").addEventListener("input", (event) => setThreshold(event.target.value));
  $("threshold-number").addEventListener("change", (event) => setThreshold(event.target.value));
  $("download-diag").addEventListener("click", downloadDiagnostics);
  $("download-csv").addEventListener("click", downloadCsv);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.mode) setMode(state.mode);
  });

  $("version").textContent = `dustlab web ${VERSION}`;
  // On GitHub Pages the repository address follows from the page address.
  const host = location.hostname.match(/^([^.]+)\.github\.io$/);
  const repo = location.pathname.split("/").filter(Boolean)[0];
  if (host && repo) {
    $("repo-link").href = `https://github.com/${host[1]}/${repo}#readme`;
    $("repo-link").hidden = false;
  }
  loadExamples();
}

init();
