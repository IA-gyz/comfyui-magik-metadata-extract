// Magik Metadata Extract -- frontend file picker for Magik.MetadataExtract.
//
// Adds a visual file source to the V3 node:
//   - "Choose image / video..." button opens the native OS picker (anywhere
//     on the user's system); the chosen file is uploaded byte-for-byte via
//     POST /upload/image (type=input) into ComfyUI's input directory.
//   - Drag & drop of one media file onto the node body (onDragOver/
//     onDragDrop contract as used by the core frontend in 1.59.x -- the
//     canvas calls node.onDragDrop(event) for the node under the cursor).
//   - Live preview of the uploaded original, rendered from /view (images;
//     first seekable frame for browser-previewable videos).
//
// Persistence: the only serialized state is the backend "source_file" String
// widget (path inside the input directory: "name.ext" or "sub/name.ext");
// everything else is transient UI. Backend routing is by file extension
// (extractor.py allowlists; the lists below mirror them).
//
// Verified against frontend 1.59.15 (bundled with ComfyUI 0.47.1). Browser
// behavior (picker upload, preview, drag-drop) is Tier-3 validation.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_TYPE = "Magik.MetadataExtract";
const WIDGET_ID = "source_file";

// Mirrors extractor.py SUPPORTED_IMAGE_EXTENSIONS / SUPPORTED_VIDEO_EXTENSIONS.
const IMAGE_EXT = new Set(["png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff"]);
const VIDEO_EXT = new Set(["mp4", "webm", "mkv", "mov", "avi", "m4v", "mpg", "mpeg", "wmv", "flv", "ts", "ogv"]);

// Session-scoped de-dup: the same file picked twice is not uploaded twice
// (the server also hash-dedups, but this avoids "(1)" renames).
const uploadCache = new Map(); // name|size|lastModified -> "subfolder/name"

let fileInput = null;      // one shared hidden <input type=file>
let pendingNode = null;    // node the picker was opened for

function extOf(name) {
  const i = name.lastIndexOf(".");
  return i < 0 ? "" : name.slice(i + 1).toLowerCase();
}

function isSupported(name) {
  const e = extOf(name);
  return IMAGE_EXT.has(e) || VIDEO_EXT.has(e);
}

function sourceWidget(node) {
  const widgets = node.widgets || [];
  return widgets.find((w) => w.name === WIDGET_ID) || null;
}

function viewUrl(path) {
  const i = path.lastIndexOf("/");
  const name = i < 0 ? path : path.slice(i + 1);
  const subfolder = i < 0 ? "" : path.slice(0, i);
  return api.apiURL(
    `/view?filename=${encodeURIComponent(name)}` +
    `&subfolder=${encodeURIComponent(subfolder)}&type=input`
  );
}

async function uploadFile(file) {
  const key = `${file.name}|${file.size}|${file.lastModified}`;
  const cached = uploadCache.get(key);
  if (cached) return cached;
  const form = new FormData();
  form.append("image", file, file.name);
  form.append("type", "input");
  const res = await fetch(api.apiURL("/upload/image"), { method: "POST", body: form });
  if (!res.ok) throw new Error(`Upload failed (HTTP ${res.status})`);
  const info = await res.json();
  if (!info || !info.name) throw new Error("Upload failed (unexpected server response)");
  const path = info.subfolder ? `${info.subfolder}/${info.name}` : info.name;
  uploadCache.set(key, path);
  return path;
}

// ---------------------------------------------------------------------------
// Per-node transient state:
//   node._mdx = { path, kind, media, ready, aspect, error, errorTimer }
// ---------------------------------------------------------------------------

function showError(node, message) {
  const st = node._mdx;
  st.error = message;
  node.setDirtyCanvas(true, true);
  clearTimeout(st.errorTimer);
  st.errorTimer = setTimeout(() => {
    st.error = null;
    if (node.graph) node.setDirtyCanvas(true, true);
  }, 8000);
}

function widgetRowsHeight(node) {
  let h = 4;
  for (const w of node.widgets || []) {
    if (w.options && w.options.hidden) continue;
    let wh = (typeof LiteGraph !== "undefined" && LiteGraph.NODE_WIDGET_HEIGHT) || 24;
    try {
      const c = w.computeHeight && w.computeHeight(node.size[0]);
      if (typeof c === "number" && c > 0) wh = c;
    } catch (_) { /* keep fallback */ }
    h += wh + 2;
  }
  return h;
}

function previewTop(node) {
  const titleH = (typeof LiteGraph !== "undefined" && LiteGraph.NODE_TITLE_HEIGHT) || 30;
  return titleH + widgetRowsHeight(node) + 10;
}

function resizeNode(node) {
  const st = node._mdx;
  const top = previewTop(node);
  let h;
  if (st.path) {
    if (st.ready && st.aspect > 0) {
      const w = Math.max(64, node.size[0] - 20);
      h = top + Math.min(260, Math.max(90, w * st.aspect));
    } else {
      h = top + 90;
    }
  } else {
    h = top + 12;
  }
  node.setSize([node.size[0], Math.max(top + 12, h)]);
}

function setMedia(node, path) {
  const st = node._mdx;
  st.path = path;
  st.ready = false;
  st.aspect = 0;
  st.media = null;
  if (path) {
    const e = extOf(path);
    st.kind = IMAGE_EXT.has(e) ? "image" : VIDEO_EXT.has(e) ? "video" : "other";
  } else {
    st.kind = undefined;
  }
  if (st.kind === "image") {
    const img = new Image();
    img.onload = () => {
      if (node._mdx.media !== img) return;
      st.aspect = img.naturalHeight / Math.max(1, img.naturalWidth);
      st.ready = true;
      resizeNode(node);
      node.setDirtyCanvas(true, true);
    };
    img.onerror = () => {
      if (node._mdx.media !== img) return;
      st.kind = "other";
      node.setDirtyCanvas(true, true);
    };
    img.src = viewUrl(path);
    st.media = img;
  } else if (st.kind === "video") {
    const v = document.createElement("video");
    v.muted = true;
    v.preload = "metadata";
    v.playsInline = true;
    v.onloadeddata = () => {
      if (node._mdx.media !== v) return;
      st.aspect = (v.videoHeight || 0) / Math.max(1, v.videoWidth);
      // Seek a hair in so the drawn frame is not pure black.
      try {
        if (v.duration > 0) v.currentTime = Math.min(0.1, v.duration * 0.1);
      } catch (_) { /* poster stays at frame 0 */ }
      st.ready = true;
      resizeNode(node);
      node.setDirtyCanvas(true, true);
    };
    v.onerror = () => {
      if (node._mdx.media !== v) return;
      st.kind = "other";
      node.setDirtyCanvas(true, true);
    };
    v.src = viewUrl(path);
    st.media = v;
  }
  resizeNode(node);
  node.setDirtyCanvas(true, true);
}

function setSource(node, path) {
  const w = sourceWidget(node);
  if (w) w.value = path;
  setMedia(node, path);
  if (node._mdxClearBtn) {
    node._mdxClearBtn.options.hidden = !path;
  }
  if (node._mdxPickBtn) {
    node._mdxPickBtn.name = path ? "Change file..." : "Choose image / video...";
    node._mdxPickBtn.update?.();
  }
  app.graph?.setDirtyCanvas(true, true);
}

async function handleFile(node, file) {
  if (!isSupported(file.name)) {
    showError(node, `Unsupported file type: ${extOf(file.name) || file.name}`);
    return;
  }
  try {
    const path = await uploadFile(file);
    setSource(node, path);
  } catch (err) {
    showError(node, err && err.message ? err.message : String(err));
  }
}

function ensureFileInput() {
  if (fileInput) return fileInput;
  fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/*,video/*";
  fileInput.style.display = "none";
  fileInput.addEventListener("change", async () => {
    const node = pendingNode;
    const file = fileInput.files && fileInput.files[0];
    pendingNode = null;
    fileInput.value = "";
    if (!node || !file || !node.graph) return;
    await handleFile(node, file);
  });
  document.body.appendChild(fileInput);
  return fileInput;
}

function truncate(ctx, text, maxWidth) {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let t = text;
  while (t.length > 1 && ctx.measureText(t + "...").width > maxWidth) t = t.slice(0, -1);
  return t + "...";
}

function drawPreview(node, ctx) {
  const st = node._mdx;

  // Lazy sync: also covers workflow load (configure applies widget values
  // after nodeCreated) and any external edit of the String widget.
  const w = sourceWidget(node);
  const path = w ? w.value || "" : "";
  if (path !== st.path) setMedia(node, path);

  const top = previewTop(node);
  const bottom = node.size[1] - 18;
  const availH = bottom - top;
  if (!st.path || availH <= 8) return;

  const videoLinked = (node.inputs || []).some(
    (i) => i.name === "video" && i.links && i.links.length
  );

  if (st.ready && st.media && st.kind !== "other") {
    const iw = st.media.naturalWidth || st.media.videoWidth || 1;
    const ih = st.media.naturalHeight || st.media.videoHeight || 1;
    const scale = Math.min((node.size[0] - 20) / iw, availH / ih);
    const dw = Math.max(1, Math.floor(iw * scale));
    const dh = Math.max(1, Math.floor(ih * scale));
    const dx = Math.floor((node.size[0] - dw) / 2);
    const dy = top + Math.floor((availH - dh) / 2);
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    ctx.fillRect(dx, dy, dw, dh);
    ctx.drawImage(st.media, dx, dy, dw, dh);
    ctx.strokeStyle = "rgba(255,255,255,0.25)";
    ctx.strokeRect(dx - 0.5, dy - 0.5, dw + 1, dh + 1);
  } else {
    ctx.fillStyle = "#8a8a8a";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("loading preview...", node.size[0] / 2, top + availH / 2);
  }

  // Status line: error (red) > VIDEO-link hint (amber) > file name (grey).
  ctx.font = "11px sans-serif";
  ctx.textAlign = "center";
  let text, fill;
  if (st.error) {
    text = st.error;
    fill = "#e08080";
  } else if (videoLinked) {
    text = "VIDEO linked - the File input wins; clear it to use VIDEO";
    fill = "#c8a04a";
  } else {
    text = st.path.split("/").pop() + (st.kind === "video" ? "  [video]" : "");
    fill = "#b0b0b0";
  }
  ctx.fillStyle = fill;
  ctx.fillText(truncate(ctx, text, node.size[0] - 16), node.size[0] / 2, node.size[1] - 7);
}

function initNode(node) {
  node._mdx = { path: null, kind: undefined, media: null, ready: false, aspect: 0, error: null, errorTimer: null };

  const w = sourceWidget(node);
  if (w) w.options = Object.assign({}, w.options, { hidden: true });

  const pickBtn = node.addWidget("button", "Choose image / video...", null, () => {
    pendingNode = node;
    ensureFileInput().click();
  });
  pickBtn.options = Object.assign({}, pickBtn.options, { serialize: false });
  node._mdxPickBtn = pickBtn;

  const clearBtn = node.addWidget("button", "Clear selection", null, () => setSource(node, ""));
  clearBtn.options = Object.assign({}, clearBtn.options, { serialize: false, hidden: true });
  node._mdxClearBtn = clearBtn;

  setSource(node, w ? w.value || "" : "");

  // Drag & drop: the core canvas (frontend 1.59.x) calls onDragOver on the
  // node under the cursor to arm it, then onDragDrop(event) on drop.
  // Returning true from onDragDrop suppresses the default new-node handling.
  node.onDragOver = () => true;
  node.onDragDrop = async (event) => {
    const files = event && event.dataTransfer && event.dataTransfer.files;
    if (!files || !files.length) return false;
    await handleFile(node, files[0]);
    return true;
  };

  const origDraw = node.onDrawBackground;
  node.onDrawBackground = function (ctx, graph, canvas, zoom) {
    if (origDraw) origDraw.call(this, ctx, graph, canvas, zoom);
    drawPreview(this, ctx);
  };
}

app.registerExtension({
  name: "Magik.MetadataExtract.sourcePicker",
  nodeCreated(node) {
    if (node.comfyClass !== NODE_TYPE && node.type !== NODE_TYPE) return;
    initNode(node);
  },
});
