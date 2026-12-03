"use strict";

const $ = id => document.getElementById(id);
const clone = value => JSON.parse(JSON.stringify(value));
const pipelines = ["input_transforms", "shared_transforms", "target_transforms"];
const stochastic = new Set(["flip", "rotate90", "random_crop", "color_jitter", "channel_jitter", "gaussian_noise", "random_blur", "random_jpeg", "random_tone", "random_noise"]);
const operations = {
  grayscale: {title: "Grayscale", defaults: {channels: 1}, fields: {channels: ["select", "Channels", [1, 3]]}},
  film_grayscale: {title: "Film grayscale (RGB weights)", defaults: {weights: [0.061, 0.233, 0.706], channels: 1}, fields: {weights: ["array", "RGB weights (R, G, B)"], channels: ["select", "Channels", [1, 3]]}},
  channel_jitter: {title: "Channel sensitivity jitter", defaults: {amount: 0.2}, fields: {amount: ["range", "Channel jitter", 0, 0.6, 0.01]}},
  gaussian_blur: {title: "Gaussian blur (PSF)", defaults: {sigma: 0.5}, fields: {sigma: ["range", "Blur sigma (px)", 0, 4, 0.05]}},
  random_blur: {title: "Random Gaussian blur", defaults: {min_sigma: 0.2, max_sigma: 1.4}, fields: {min_sigma: ["range", "Min sigma", 0, 4, 0.05], max_sigma: ["range", "Max sigma", 0, 4, 0.05]}},
  jpeg_compression: {title: "JPEG compression", defaults: {quality: 65}, fields: {quality: ["select", "JPEG quality", [30, 45, 60, 75, 90]]}},
  random_jpeg: {title: "Random JPEG compression", defaults: {min_quality: 40, max_quality: 90}, fields: {min_quality: ["select", "Min quality", [20, 35, 40, 50, 65]], max_quality: ["select", "Max quality", [60, 75, 85, 90, 95]]}},
  random_tone: {title: "Random film tone curve", defaults: {gamma_range: [0.65, 1.15], gain_range: [0.65, 1.15], offset_range: [0.0, 0.28]}, fields: {gamma_range: ["array", "Gamma [min, max]"], gain_range: ["array", "Gain [min, max]"], offset_range: ["array", "Offset [min, max]"]}},
  random_noise: {title: "Random film grain noise", defaults: {min_std: 0.01, max_std: 0.05}, fields: {min_std: ["range", "Min std", 0, 0.15, 0.005], max_std: ["range", "Max std", 0, 0.15, 0.005]}},
  downscale: {title: "Downscale", defaults: {factor: 2, restore_size: true, mode: "area"}, fields: {factor: ["select", "Scale factor", [2, 4, 8, 16]], restore_size: ["check", "Restore original dimensions"], mode: ["select", "Interpolation", ["area", "bilinear", "nearest"]]}},
  color_jitter: {title: "Color jitter", defaults: {brightness: 0.1, contrast: 0.1, saturation: 0}, fields: {brightness: ["range", "Brightness", 0, 0.8, 0.01], contrast: ["range", "Contrast", 0, 0.8, 0.01], saturation: ["range", "Saturation", 0, 0.8, 0.01]}},
  exposure: {title: "Exposure", defaults: {stops: 0}, fields: {stops: ["range", "Exposure (EV stops)", -4, 4, 0.1]}},
  brightness: {title: "Brightness", defaults: {factor: 1}, fields: {factor: ["range", "Brightness factor (1 = unchanged)", 0, 3, 0.05]}},
  contrast: {title: "Contrast", defaults: {factor: 1}, fields: {factor: ["range", "Contrast factor (1 = unchanged)", 0, 3, 0.05]}},
  gain: {title: "Gain / offset", defaults: {factor: 1, offset: 0}, fields: {factor: ["range", "Linear gain", 0, 4, 0.05], offset: ["range", "Intensity offset", -0.5, 0.5, 0.01]}},
  gamma: {title: "Gamma", defaults: {gamma: 1}, fields: {gamma: ["range", "Gamma (< 1 brightens)", 0.1, 3, 0.05]}},
  gaussian_noise: {title: "Gaussian noise", defaults: {std: 0.02}, fields: {std: ["range", "Standard deviation", 0, 0.2, 0.005]}},
  normalize: {title: "Normalize", defaults: {mean: [0.5], std: [0.5]}, fields: {mean: ["array", "Mean, per channel"], std: ["array", "Std, per channel"]}},
  resize: {title: "Resize", defaults: {size: 256}, fields: {size: ["size", "Size (height, width)"]}},
  flip: {title: "Random flip", defaults: {horizontal: 0.5, vertical: 0.5}, fields: {horizontal: ["range", "Horizontal probability", 0, 1, 0.05], vertical: ["range", "Vertical probability", 0, 1, 0.05]}},
  rotate90: {title: "Quarter-turn rotation", defaults: {}, fields: {}},
  random_crop: {title: "Valid-aware random crop", defaults: {size: 256}, fields: {size: ["size", "Crop size (height, width)"]}}
};
const state = {bootstrap: null, recipe: null, editors: {}, pipeline: "input_transforms", location: "cathedral",
  locationSeed: 0, excludeSceneId: null, beforeInvalidSource: null, generation: 0, abort: null, timer: null, mode: "side", result: null, jsonDirty: false};
let token = new URLSearchParams(location.hash.slice(1)).get("token") || sessionStorage.getItem("roof-viewer-token") || "";
if (token) sessionStorage.setItem("roof-viewer-token", token);

async function api(path, body) {
  const options = {headers: {"X-Viewer-Token": token}};
  if (body !== undefined) { options.method = "POST"; options.headers["Content-Type"] = "application/json"; options.body = JSON.stringify(body); }
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}
function message(text, error = false) {
  const node = $(error ? "error" : "notice"); node.textContent = text; node.hidden = !text;
}
function parseSize(value) {
  const values = String(value).split(/[x,×]/).map(v => Number(v.trim()));
  if (!values.length || values.some(v => !Number.isInteger(v) || v < 1)) throw new Error("Sizes must be positive whole numbers.");
  return values.length === 1 ? values[0] : values;
}
function addOption(select, value, label = String(value), disabled = false) {
  const option = document.createElement("option"); option.value = value; option.textContent = label; option.disabled = disabled; select.append(option);
}
function selectValue(select, value, label) {
  if (![...select.options].some(o => o.value === String(value))) addOption(select, value, label || String(value));
  select.value = value;
}
function readRecipe() {
  const recipe = clone(state.recipe);
  recipe.size = parseSize($("size").value);
  recipe.seed = Number($("seed").value);
  recipe.catalog = $("catalogPath").value;
  recipe.task = $("task").value;
  recipe.pairing = recipe.task === "segmentation" ? "paired" : $("pairing").value;
  recipe.target_source = recipe.pairing === "self" || recipe.task === "segmentation" ? null : $("targetSource").value.trim();
  recipe.mask_sources = recipe.task === "segmentation" ? $("maskPriority").value.split(",").map(v => v.trim()).filter(Boolean) : [];
  recipe.allow_cross_year_masks = $("crossYear").checked;
  for (const key of pipelines) recipe[key] = state.editors[key].filter(row => row.enabled).map(row => clone(row.spec));
  return recipe;
}
function syncJson() {
  $("recipeJson").value = JSON.stringify(readRecipe(), null, 2);
  $("jsonStatus").textContent = "Ready to export"; state.jsonDirty = false;
}
function changed() {
  try { syncJson(); schedulePreview(); } catch (error) { message(error.message, true); }
}
function loadRecipe(recipe) {
  state.recipe = clone(recipe);
  for (const key of pipelines) state.editors[key] = (recipe[key] || []).map(spec => ({spec: clone(spec), enabled: true}));
  const size = Array.isArray(recipe.size) && recipe.size[0] === recipe.size[1] ? recipe.size[0] : Array.isArray(recipe.size) ? recipe.size.join(",") : recipe.size;
  selectValue($("size"), size, Array.isArray(recipe.size) ? recipe.size.join(" × ") : String(size));
  $("seed").value = recipe.seed ?? 42; $("task").value = recipe.task;
  $("pairing").value = recipe.pairing || "paired";
  $("targetSource").value = recipe.target_source || "modern";
  $("maskPriority").value = (recipe.mask_sources || []).join(", ");
  $("catalogPath").value = recipe.catalog || "data/catalog.json";
  $("crossYear").checked = !!recipe.allow_cross_year_masks;
  const current = state.bootstrap.sources.find(s => s.id === $("source").value && s.logical === recipe.input_source);
  const local = state.bootstrap.sources.find(s => s.enabled && s.kind === "catalog" && s.logical === recipe.input_source);
  const source = (recipe.task === "segmentation" && local) || current || local
    || state.bootstrap.sources.find(s => s.enabled && s.logical === recipe.input_source);
  if (source) $("source").value = source.id;
  renderTransforms(); syncJson();
}
function renderTransforms() {
  const parent = $("transforms"); parent.replaceChildren();
  const isMask = $("task").value === "segmentation" && state.pipeline === "target_transforms";
  const names = state.pipeline === "shared_transforms" ? ["flip", "rotate90", "random_crop", "resize"] : ["grayscale", "film_grayscale", "channel_jitter", "gaussian_blur", "random_blur", "jpeg_compression", "random_jpeg", "random_tone", "random_noise", "brightness", "contrast", "exposure", "gain", "gamma", "downscale", "color_jitter", "gaussian_noise", "normalize", "resize"];
  $("addType").replaceChildren(); names.forEach(name => addOption($("addType"), name, operations[name].title));
  $("addTransform").disabled = isMask; $("addType").disabled = isMask;
  if (isMask) { const hint = document.createElement("p"); hint.className = "no-transforms"; hint.textContent = "Roof masks use shared geometry only. Image operations cannot change class targets."; parent.append(hint); return; }
  const rows = state.editors[state.pipeline];
  if (!rows.length) { const hint = document.createElement("p"); hint.className = "no-transforms"; hint.textContent = "No operations here yet. Add one below."; parent.append(hint); }
  rows.forEach((row, index) => {
    const info = operations[row.spec.name] || {title: row.spec.name, fields: {}};
    const card = document.createElement("div"); card.className = "transform-card" + (row.enabled ? "" : " disabled");
    const title = document.createElement("div"); title.className = "transform-title";
    const name = document.createElement("label"); name.className = "transform-name";
    const enabled = document.createElement("input"); enabled.type = "checkbox"; enabled.checked = row.enabled;
    enabled.addEventListener("change", () => { row.enabled = enabled.checked; renderTransforms(); changed(); });
    const text = document.createElement("span"); text.textContent = `${index + 1}. ${info.title}`; name.append(enabled, text);
    const remove = document.createElement("button"); remove.className = "remove-transform"; remove.textContent = "×"; remove.setAttribute("aria-label", `Remove ${info.title}`);
    remove.addEventListener("click", () => { rows.splice(index, 1); renderTransforms(); changed(); });
    title.append(name, remove); card.append(title);
    const order = document.createElement("div"); order.className = "order-buttons";
    for (const [label, delta] of [["Move up", -1], ["Move down", 1]]) {
      const button = document.createElement("button"); button.textContent = label; button.disabled = index + delta < 0 || index + delta >= rows.length;
      button.setAttribute("aria-label", `${label}: ${info.title}`);
      button.addEventListener("click", () => { [rows[index], rows[index + delta]] = [rows[index + delta], rows[index]]; renderTransforms(); changed(); }); order.append(button);
    }
    card.append(order);
    const params = document.createElement("div"); params.className = "transform-params";
    for (const [key, definition] of Object.entries(info.fields)) {
      const [type, label, ...rest] = definition;
      const value = row.spec[key] ?? info.defaults?.[key];
      const wrapper = document.createElement("label"); wrapper.className = type === "check" ? "check" : "field";
      const input = document.createElement(type === "select" ? "select" : "input");
      if (type === "check") { input.type = "checkbox"; input.checked = !!value; wrapper.append(input, document.createTextNode(label)); }
      else if (type === "range") {
        input.type = "range"; [input.min, input.max, input.step] = rest; input.value = value;
        const heading = document.createElement("span"); heading.className = "range-label";
        const caption = document.createElement("span"); caption.textContent = label;
        const output = document.createElement("output"); output.textContent = Number(value).toFixed(key === "std" ? 3 : 2);
        heading.append(caption, output); wrapper.append(heading, input);
        input.addEventListener("input", () => { output.textContent = Number(input.value).toFixed(key === "std" ? 3 : 2); });
      } else {
        const caption = document.createElement("span"); caption.textContent = label; wrapper.append(caption);
        if (type === "select") { rest[0].forEach(v => addOption(input, v)); selectValue(input, value); }
        else { input.type = "text"; input.value = Array.isArray(value) ? value.join(", ") : value; }
        wrapper.append(input);
      }
      const update = () => {
        try {
          row.spec[key] = type === "check" ? input.checked : type === "range" ? Number(input.value)
            : type === "array" ? input.value.split(",").map(v => Number(v.trim()))
            : type === "size" ? parseSize(input.value) : type === "select" && typeof rest[0][0] === "number" ? Number(input.value) : input.value;
          changed();
        } catch (error) { message(error.message, true); }
      };
      input.addEventListener(type === "range" ? "input" : "change", update); params.append(wrapper);
    }
    card.append(params);
    const bottom = document.createElement("div"); bottom.className = "transform-bottom";
    const only = document.createElement("label"); only.className = "check";
    const train = document.createElement("input"); train.type = "checkbox"; train.checked = row.spec.train_only ?? stochastic.has(row.spec.name);
    train.addEventListener("change", () => { row.spec.train_only = train.checked; changed(); }); only.append(train, document.createTextNode("Train only"));
    bottom.append(only); card.append(bottom); parent.append(card);
  });
}
function chooseLocation(id) {
  if (state.location === "invalid" && id !== "invalid" && state.beforeInvalidSource) {
    $("source").value = state.beforeInvalidSource;
    state.recipe.input_source = state.bootstrap.sources.find(s => s.id === state.beforeInvalidSource).logical;
    state.beforeInvalidSource = null;
  }
  if (id === "invalid") {
    if (state.location !== "invalid") state.beforeInvalidSource = $("source").value;
    const local = state.bootstrap.sources.find(s => s.enabled && s.kind === "catalog" && s.logical !== "1946")
      || state.bootstrap.sources.find(s => s.enabled && s.kind === "catalog");
    if (local) { $("source").value = local.id; state.recipe.input_source = local.logical; }
  }
  state.location = id;
  state.excludeSceneId = id === "random" ? state.result?.metadata.scene_id : null;
  if (["random", "invalid"].includes(id)) state.locationSeed++;
  document.querySelectorAll(".location-button").forEach(button => button.classList.toggle("active", button.dataset.location === id));
  $("rerollLocation").hidden = !["invalid", "random"].includes(id); syncJson(); schedulePreview(0);
}
function schedulePreview(delay = 400) { clearTimeout(state.timer); state.timer = setTimeout(preview, delay); }
async function preview() {
  const generation = ++state.generation;
  let succeeded = false;
  state.abort?.abort(); state.abort = new AbortController();
  $("loading").hidden = false; document.body.classList.add("busy"); message("", true); message("");
  $("labelPatch").disabled = true;
  try {
    const body = {recipe: readRecipe(), source: $("source").value, reference: $("reference").value,
      location: state.location, location_seed: state.locationSeed, exclude_scene_id: state.excludeSceneId, span_m: Number($("span").value),
      center: [Number($("easting").value), Number($("northing").value)], allow_nearest: $("nearest").checked,
      epoch: Number($("epoch").value), split: $("split").value, mask_source: $("maskSource").value || null};
    const response = await fetch("/api/preview", {method: "POST", headers: {"Content-Type": "application/json", "X-Viewer-Token": token}, body: JSON.stringify(body), signal: state.abort.signal});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Preview failed");
    if (generation !== state.generation) return;
    state.result = result; renderResult(result); succeeded = true;
  } catch (error) { if (error.name !== "AbortError" && generation === state.generation) message(error.message, true); }
  finally { if (generation === state.generation) { $("loading").hidden = true; document.body.classList.remove("busy"); $("labelPatch").disabled = !succeeded; } }
}
function setImage(id, value) { if (value) $(id).src = value; else $(id).removeAttribute("src"); }
function renderResult(result) {
  for (const [id, key] of [["originalImage", "original"], ["transformedImage", "transformed"], ["referenceImage", "reference"], ["wipeTransformed", "transformed"], ["wipeReference", "reference"]]) setImage(id, result[key]);
  setImage("originalInvalid", result.overlays.original_invalid); setImage("transformedInvalid", result.overlays.transformed_invalid); setImage("classesOverlay", result.overlays.classes);
  const m = result.metadata; $("locationTitle").textContent = m.location;
  $("coordinates").textContent = m.bounds ? `LV95 · ${m.bounds.map(v => Number(v).toFixed(1)).join(" / ")}` : "Catalog scene · no geographic bounds";
  if (m.bounds) { $("easting").value = ((m.bounds[0] + m.bounds[2]) / 2).toFixed(1); $("northing").value = ((m.bounds[1] + m.bounds[3]) / 2).toFixed(1); }
  const formatShape = shape => `${shape[2]} × ${shape[1]} px · ${shape[0]} channel${shape[0] === 1 ? "" : "s"}`;
  const canonical = size => Array.isArray(size) ? size : [size, size];
  const originalSize = canonical(result.recipe.size);
  $("originalShape").textContent = `${originalSize[1]} × ${originalSize[0]} px`;
  $("transformedShape").textContent = formatShape(m.input_shape); $("referenceShape").textContent = result.reference ? formatShape(m.reference_shape) : "Reference unavailable";
  $("originalSource").textContent = $("source").selectedOptions[0]?.textContent;
  $("referenceSource").textContent = $("reference").selectedOptions[0]?.textContent;
  const count = pipelines.reduce((sum, key) => sum + state.editors[key].filter(r => r.enabled).length, 0);
  $("operationCount").textContent = `${count} operation${count === 1 ? "" : "s"}`;
  $("saveImage").href = result.transformed; $("saveImage").hidden = false;
  $("footprintMeta").textContent = m.bounds ? `${(m.bounds[2] - m.bounds[0]).toFixed(1)} × ${(m.bounds[3] - m.bounds[1]).toFixed(1)} m · same extent` : "Unlocated catalog crop";
  $("validMeta").textContent = m.valid_fraction === null ? "No roof-validity mask" : `${(m.valid_fraction * 100).toFixed(1)}% · ${m.mask_source}`;
  $("tensorMeta").textContent = `[${m.tensor_range.map(v => v.toFixed(3)).join(", ")}] · display denormalized`;
  $("networkMeta").textContent = `${m.network.requests} map GETs · ${m.network.cache_hits} cache hits`;
  $("sourceDetails").textContent = `${m.source_detail} ${m.validity_kind}. ${m.reference_detail}`;
  $("referenceEmpty").textContent = result.reference_error || "No reference selected";
  const notices = [];
  if (m.nearest_distance_m > 0) notices.push(`Showing the catalog crop ${m.nearest_distance_m.toFixed(0)} m from the requested centre. All panels use this crop's actual footprint.`);
  if (result.reference_error) notices.push(`Reference unavailable: ${result.reference_error}`);
  if (m.valid_fraction === null && $("showInvalid").checked) notices.push("This view has no roof-supervision mask. The overlay can show image coverage only.");
  message(notices.join(" ")); updateOverlays(); setMode(state.mode);
}
function updateOverlays() {
  const hasMask = !!state.result?.metadata.has_roof_mask;
  $("showClasses").disabled = !hasMask;
  $("showInvalid").disabled = !hasMask;
  $("maskSource").disabled = !hasMask;
  $("maskStatus").textContent = state.result?.metadata.mask_status || "Select a patch to check annotation coverage.";
  $("originalInvalid").hidden = !$("showInvalid").checked || !$("originalInvalid").hasAttribute("src");
  $("transformedInvalid").hidden = !$("showInvalid").checked || !$("transformedInvalid").hasAttribute("src");
  $("classesOverlay").hidden = !$("showClasses").checked || !$("classesOverlay").hasAttribute("src");
  document.body.classList.toggle("pixelated", $("pixelated").checked);
  updateImageViews();
}
function updateImageViews(center = false) {
  const zoom = Number($("zoom").value);
  document.body.classList.toggle("zoomed", zoom > 1);
  $("pixelHint").hidden = zoom === 1 && !$("pixelated").checked;
  for (const stage of document.querySelectorAll(".image-stage")) {
    const content = stage.querySelector(".image-content"), image = content.querySelector("img");
    if (!image.naturalWidth) continue;
    stage.style.aspectRatio = `${image.naturalWidth} / ${image.naturalHeight}`;
    content.style.width = zoom > 1 ? `${image.naturalWidth * zoom}px` : "100%";
    content.style.height = zoom > 1 ? `${image.naturalHeight * zoom}px` : "100%";
    content.style.setProperty("--pixel-size", `${zoom}px`);
    if (center) { stage.scrollLeft = (stage.scrollWidth - stage.clientWidth) / 2; stage.scrollTop = (stage.scrollHeight - stage.clientHeight) / 2; }
  }
}
function setMode(mode) {
  state.mode = mode;
  const wipe = mode === "wipe" && !!state.result?.reference;
  $("panels").hidden = wipe; $("wipePanel").hidden = !wipe;
  $("sideMode").classList.toggle("active", !wipe); $("wipeMode").classList.toggle("active", wipe);
  $("wipeMode").disabled = !state.result?.reference;
}
async function applyJson(value) {
  const candidate = typeof value === "string" ? JSON.parse(value) : value;
  const recipe = candidate.catalog && candidate.task ? candidate : {...readRecipe(), ...candidate};
  const validated = await api("/api/recipe", {recipe}); loadRecipe(validated.recipe); message("Recipe imported. The training configuration and transform order are preserved."); schedulePreview(0);
}
async function exportRecipe() {
  try {
    if (state.jsonDirty) await applyJson($("recipeJson").value);
    const {recipe} = await api("/api/recipe", {recipe: readRecipe()});
    const url = URL.createObjectURL(new Blob([JSON.stringify(recipe, null, 2) + "\n"], {type: "application/json"}));
    const link = document.createElement("a"); link.href = url; link.download = "dataset_recipe.json"; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) { message(error.message, true); }
}
async function initialize() {
  try {
    state.bootstrap = await api("/api/state"); $("auth").hidden = true; $("app").hidden = false;
    for (const id of ["source", "reference"]) { $(id).replaceChildren(); for (const source of state.bootstrap.sources) addOption($(id), source.id, source.label, !source.enabled); }
    addOption($("reference"), "none", "No reference / clean target");
    const available = state.bootstrap.sources.filter(s => s.enabled);
    if (!available.length) throw new Error("No imagery sources available. Start with --catalog, or enable public map requests.");
    $("source").value = available.find(s => s.id === "2026")?.id || available[0].id;
    $("reference").value = available.find(s => s.id === "1946")?.id || "none";
    $("locations").replaceChildren();
    for (const location of state.bootstrap.presets) {
      const button = document.createElement("button"); button.className = "location-button"; button.dataset.location = location.id;
      button.disabled = !!location.requires_catalog && !state.bootstrap.scene_count;
      if (button.disabled) button.title = "Start the server with --catalog to load real validity masks";
      const title = document.createElement("strong"); title.textContent = location.label;
      const detail = document.createElement("small"); detail.textContent = location.detail; button.append(title, detail);
      button.addEventListener("click", () => chooseLocation(location.id)); $("locations").append(button);
    }
    $("maskSource").replaceChildren(); addOption($("maskSource"), "", "Preferred mask source");
    state.bootstrap.mask_sources.forEach(name => addOption($("maskSource"), name));
    const recipe = clone(state.bootstrap.default_recipe);
    recipe.input_source = available.find(s => s.id === $("source").value).logical;
    loadRecipe(recipe); chooseLocation(available.some(s => s.kind === "public") ? "cathedral" : "random");
  } catch (error) { $("auth").hidden = false; $("app").hidden = true; $("auth").querySelector("p").textContent = error.message; }
}

$("unlock").addEventListener("click", () => { token = $("token").value.trim(); sessionStorage.setItem("roof-viewer-token", token); initialize(); });
$("importButton").addEventListener("click", () => $("importFile").click());
$("importFile").addEventListener("change", async event => { try { const file = event.target.files[0]; if (!file) return; if (file.size > 256 * 1024) throw new Error("Recipe files must fit in 256 KiB."); await applyJson(await file.text()); } catch (error) { message(error.message, true); } event.target.value = ""; });
$("exportButton").addEventListener("click", exportRecipe);
$("applyJson").addEventListener("click", async () => { try { await applyJson($("recipeJson").value); } catch (error) { message(error.message, true); } });
$("copyJson").addEventListener("click", async () => { try { await navigator.clipboard.writeText($("recipeJson").value); $("jsonStatus").textContent = "Copied"; } catch { $("recipeJson").select(); $("jsonStatus").textContent = "Select and copy the JSON above"; } });
$("recipeJson").addEventListener("input", () => { state.jsonDirty = true; $("jsonStatus").textContent = "Manual edits · apply JSON to preview"; });
document.querySelectorAll("[data-pipeline]").forEach(button => button.addEventListener("click", () => { state.pipeline = button.dataset.pipeline; document.querySelectorAll("[data-pipeline]").forEach(b => { b.classList.toggle("active", b === button); b.setAttribute("aria-selected", b === button ? "true" : "false"); }); renderTransforms(); }));
$("addTransform").addEventListener("click", () => { const name = $("addType").value; state.editors[state.pipeline].push({spec: {name, ...clone(operations[name].defaults)}, enabled: true}); renderTransforms(); changed(); });
$("reset").addEventListener("click", () => { for (const key of pipelines) state.editors[key] = []; renderTransforms(); changed(); });
$("source").addEventListener("change", () => { state.beforeInvalidSource = null; const source = state.bootstrap.sources.find(s => s.id === $("source").value); state.recipe.input_source = source.logical; if ($("reference").value === source.id) $("reference").value = state.bootstrap.sources.find(s => s.enabled && s.id !== source.id)?.id || "none"; changed(); });
for (const id of ["reference", "span", "nearest", "split", "epoch", "maskSource"]) $(id).addEventListener("change", () => schedulePreview());
for (const id of ["size", "seed", "pairing", "targetSource", "catalogPath", "maskPriority", "crossYear"]) $(id).addEventListener("change", changed);
$("task").addEventListener("change", () => { if ($("task").value === "segmentation") { $("pairing").value = "paired"; if (!$("maskPriority").value) $("maskPriority").value = state.bootstrap.mask_sources[0] || "automatic"; state.editors.target_transforms = []; } renderTransforms(); changed(); });
$("customLocation").addEventListener("click", () => chooseLocation("custom"));
$("rerollLocation").addEventListener("click", () => chooseLocation(state.location));
$("rerollTransform").addEventListener("click", () => { $("seed").value = (Number($("seed").value) + 1) % 2147483647; changed(); });
$("refresh").addEventListener("click", () => schedulePreview(0));
$("labelPatch").addEventListener("click", async () => {
  if (!state.result) return;
  const target = window.open("about:blank", "_blank");
  if (!target) { message("Allow a new window for this site to open the labeling workspace.", true); return; }
  try {
    const m = state.result.metadata;
    const result = await api("/api/labeling/open", {source: $("source").value, scene_id: m.scene_id,
      bounds: m.bounds, size: 768, title: m.location, split: "train"});
    target.opener = null;
    target.location.href = `/label?frame=${result.frame_id}#token=${encodeURIComponent(token)}`;
  } catch (error) { target.close(); message(error.message, true); }
});
for (const id of ["showInvalid", "showClasses"]) $(id).addEventListener("change", updateOverlays);
$("pixelated").addEventListener("change", () => { if ($("pixelated").checked) { if ($("zoom").value === "1") $("zoom").value = "4"; setMode("side"); } updateOverlays(); updateImageViews(true); });
$("zoom").addEventListener("change", () => { if ($("zoom").value === "1") $("pixelated").checked = false; setMode("side"); updateOverlays(); updateImageViews(true); });
$("sideMode").addEventListener("click", () => setMode("side")); $("wipeMode").addEventListener("click", () => setMode("wipe"));
$("wipeSlider").addEventListener("input", () => { $("wipeClip").style.clipPath = `inset(0 ${100 - Number($("wipeSlider").value)}% 0 0)`; });
for (const stage of document.querySelectorAll(".image-stage")) {
  const content = document.createElement("div"); content.className = "image-content";
  while (stage.firstChild) content.append(stage.firstChild);
  const grid = document.createElement("div"); grid.className = "pixel-grid"; grid.setAttribute("aria-hidden", "true"); content.append(grid);
  stage.append(content); content.querySelector("img").addEventListener("load", () => updateImageViews());
}
initialize();
