// -----------------------------------------------------------------------------
// Application state and shared helpers
// -----------------------------------------------------------------------------

const state = {
  registry: null,
  config: {
    general: {
      sample_data: "benthic_csv",
      output_path: "output",
      track_changes: true,
    },
    steps: [],
  },
  runId: null,
  runKind: "pipeline",
  comparisonResult: null,
  previewManifest: null,
  yamlLocations: [],
  memorySamples: [],
  memorySteps: [],
  exportInProgress: false,
  phaseFailed: false,
};
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const api = async (url, options = {}) => {
  const r = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await r.json().catch(() => ({}));
  if (!r.ok)
    throw new Error(
      typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || body),
    );
  return body;
};
const toast = (msg) => {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 3000);
};
const label = (s) => s.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());
const escapeHtml = (value) => {
  const node = document.createElement("span");
  node.textContent = String(value ?? "");
  return node.innerHTML;
};
// -----------------------------------------------------------------------------
// Schema-driven form controls
// -----------------------------------------------------------------------------

function coerce(input, type) {
  if (type === "boolean") return input.checked;
  if (type === "integer") return input.value === "" ? null : Number.parseInt(input.value, 10);
  if (type === "number") return input.value === "" ? null : Number(input.value);
  if (type === "json") {
    if (!input.value.trim()) return null;
    try {
      return JSON.parse(input.value);
    } catch {
      return input.value;
    }
  }
  return input.value || null;
}
function field(def, value, onchange, path) {
  const wrap = document.createElement("div");
  wrap.className = "field" + (def.type === "json" ? " wide" : "");
  wrap.dataset.configPath = path;
  const lab = document.createElement("label");
  lab.textContent = label(def.name);
  wrap.append(lab);
  let input;
  if (def.type === "select") {
    input = document.createElement("select");
    if (def.nullable) {
      const empty = document.createElement("option");
      empty.value = "";
      empty.textContent = def.name === "sample_data" ? "No sample data" : "None";
      input.append(empty);
    }
    for (const option of def.options) {
      const o = document.createElement("option");
      o.value = option;
      o.textContent = label(String(option));
      input.append(o);
    }
    input.value = value ?? "";
  } else {
    input = document.createElement("input");
    input.type =
      def.type === "boolean"
        ? "checkbox"
        : def.type === "integer" || def.type === "number"
          ? "number"
          : "text";
    if (def.type === "number") input.step = "any";
    if (def.type === "json") input.value = value == null ? "" : JSON.stringify(value);
    else if (def.type === "boolean") input.checked = Boolean(value);
    else input.value = value ?? "";
  }
  input.addEventListener("change", () => onchange(coerce(input, def.type)));
  input.addEventListener("focus", () => selectYamlPath(path));
  wrap.append(input);
  if (def.description) {
    const small = document.createElement("small");
    small.textContent = def.description;
    wrap.append(small);
  }
  return wrap;
}
// -----------------------------------------------------------------------------
// General settings and loading-time operations
// -----------------------------------------------------------------------------

function renderGeneral() {
  const root = $("#general-fields");
  root.innerHTML = "";
  for (const def of state.registry.general) {
    root.append(
      field(
        def,
        state.config.general[def.name] ?? def.default,
        (v) => {
          if (v == null || v === "") delete state.config.general[def.name];
          else state.config.general[def.name] = v;
          changed();
        },
        `general.${def.name}`,
      ),
    );
  }
}
function modeDef(category, mode) {
  return state.registry.categories
    .find((c) => c.name === category)
    ?.modes.find((m) => m.name === mode);
}
function defaultParams(def) {
  const params = {};
  for (const item of def?.fields || []) if (item.default != null) params[item.name] = item.default;
  return params;
}
function renderGeneralSteps() {
  for (const category of ["sampling", "convert"]) {
    const root = $(`#general-${category}`),
      items = state.config.general[category] || [];
    root.innerHTML = "";
    if (!items.length) {
      const empty = document.createElement("p");
      empty.className = "initial-empty";
      empty.textContent = `No initial ${category} configured.`;
      root.append(empty);
      continue;
    }
    items.forEach((data, index) => {
      const base = `general.${category}[${index}]`,
        def = modeDef(category, data.mode),
        card = document.createElement("article");
      card.className = "initial-item";
      card.dataset.configPath = base;
      card.style.setProperty("--step-color", colors[category]);
      card.innerHTML = `<div class="initial-item-head"><b>${index + 1}. ${def?.label || label(data.mode)}</b><button class="icon-button remove" title="Remove">×</button></div><div class="form-grid"></div>`;
      const grid = $(".form-grid", card);
      const modeField = {
        name: "mode",
        type: "select",
        options: state.registry.general_steps
          .find((item) => item.name === category)
          .modes.map((item) => item.name),
        description: `${label(category)} method.`,
      };
      grid.append(
        field(
          modeField,
          data.mode,
          (value) => {
            data.mode = value;
            data.params = defaultParams(modeDef(category, value));
            changed();
          },
          `${base}.mode`,
        ),
      );
      grid.append(
        field(
          {
            name: "test",
            type: "boolean",
            description: "Run this loading operation in test mode.",
          },
          data.test ?? false,
          (value) => {
            data.test = value;
            changed(false);
          },
          `${base}.test`,
        ),
      );
      for (const item of def?.fields || [])
        grid.append(
          field(
            item,
            data.params?.[item.name] ?? item.default,
            (value) => {
              data.params ??= {};
              if (value == null || value === "") delete data.params[item.name];
              else data.params[item.name] = value;
              changed(false);
            },
            `${base}.params.${item.name}`,
          ),
        );
      $(".remove", card).onclick = () => {
        items.splice(index, 1);
        if (!items.length) delete state.config.general[category];
        changed();
      };
      root.append(card);
    });
  }
}
function setupGeneralSteps() {
  for (const category of ["sampling", "convert"]) {
    const definition = state.registry.general_steps.find((item) => item.name === category),
      select = $(`#general-${category}-mode`);
    select.innerHTML = "";
    for (const mode of definition.modes) {
      const option = document.createElement("option");
      option.value = mode.name;
      option.textContent = mode.label;
      select.append(option);
    }
    $(`#add-general-${category}`).onclick = () => {
      const def = modeDef(category, select.value);
      state.config.general[category] ??= [];
      state.config.general[category].push({
        mode: def.name,
        test: false,
        params: defaultParams(def),
      });
      changed();
    };
  }
}
// -----------------------------------------------------------------------------
// Processing step builder
// -----------------------------------------------------------------------------

const colors = {
  position: "#ef7657",
  sampling: "#8b6ab8",
  convert: "#007f95",
  colour: "#e09b32",
  custom: "#607d8b",
};
function renderSteps() {
  const root = $("#steps");
  root.innerHTML = "";
  state.config.steps.forEach((item, index) => {
    const [category, data] = Object.entries(item)[0];
    const base = `steps[${index}].${category}`;
    const stepFieldsAtTopLevel = category === "custom" || category === "library";
    const mode = stepFieldsAtTopLevel ? category : data.mode;
    const def = modeDef(category, mode);
    const card = document.createElement("article");
    card.className = "step-card";
    card.draggable = true;
    card.dataset.index = index;
    card.dataset.runtimeIndex = index + 1;
    card.dataset.configPath = base;
    card.style.setProperty("--step-color", colors[category] || "#007f95");
    card.innerHTML = `<div class="step-head"><span class="step-number">${index + 1}</span><div class="step-title"><b>${data.name || def?.label || label(mode)}</b><small>${label(category)} · ${def?.label || label(mode)}</small></div><span class="step-run-status"></span><button class="icon-button up" title="Move up">↑</button><button class="icon-button down" title="Move down">↓</button><button class="icon-button remove" title="Remove">×</button></div><div class="step-fields"><div class="form-grid"></div></div>`;
    const grid = $(".form-grid", card);
    grid.append(
      field(
        {
          name: "name",
          type: "string",
          description: "A descriptive name for this processing step.",
        },
        data.name,
        (v) => {
          data.name = v || def.label;
          changed(false);
        },
        `${base}.name`,
      ),
    );
    grid.append(
      field(
        {
          name: "test",
          type: "boolean",
          description: "Run this step in test mode.",
        },
        data.test,
        (v) => {
          data.test = v;
          changed(false);
        },
        `${base}.test`,
      ),
    );
    for (const f of def?.fields || []) {
      const currentValue = stepFieldsAtTopLevel ? data[f.name] : data.params?.[f.name];
      const fieldPath = stepFieldsAtTopLevel ? `${base}.${f.name}` : `${base}.params.${f.name}`;
      grid.append(
        field(
          f,
          currentValue ?? f.default,
          (v) => {
            if (stepFieldsAtTopLevel) {
              if (v == null || v === "") delete data[f.name];
              else data[f.name] = v;
            } else {
              data.params ??= {};
              if (v == null || v === "") delete data.params[f.name];
              else data.params[f.name] = v;
            }
            changed(false);
          },
          fieldPath,
        ),
      );
    }
    $(".remove", card).onclick = () => {
      state.config.steps.splice(index, 1);
      changed();
    };
    $(".up", card).onclick = () => move(index, -1);
    $(".down", card).onclick = () => move(index, 1);
    card.ondragstart = (e) => e.dataTransfer.setData("text/plain", String(index));
    card.ondragover = (e) => e.preventDefault();
    card.ondrop = (e) => {
      e.preventDefault();
      const from = Number(e.dataTransfer.getData("text/plain"));
      if (from === index) return;
      const [moving] = state.config.steps.splice(from, 1);
      state.config.steps.splice(index, 0, moving);
      changed();
    };
    root.append(card);
  });
}
function move(index, delta) {
  const target = index + delta;
  if (target < 0 || target >= state.config.steps.length) return;
  [state.config.steps[index], state.config.steps[target]] = [
    state.config.steps[target],
    state.config.steps[index],
  ];
  changed();
}
function setupAdd() {
  const category = $("#step-category"),
    mode = $("#step-mode");
  category.innerHTML = "";
  for (const c of state.registry.categories) {
    const o = document.createElement("option");
    o.value = c.name;
    o.textContent = c.label;
    category.append(o);
  }
  const modes = () => {
    mode.innerHTML = "";
    const current = state.registry.categories.find((c) => c.name === category.value);
    for (const m of current.modes) {
      const o = document.createElement("option");
      o.value = m.name;
      o.textContent = m.label;
      mode.append(o);
    }
  };
  category.onchange = modes;
  modes();
  $("#add-step").onclick = () => {
    const def = modeDef(category.value, mode.value);
    if (category.value === "custom" || category.value === "library") {
      const step = { name: def.label, test: false };
      for (const f of def.fields) if (f.default != null) step[f.name] = f.default;
      state.config.steps.push({ [category.value]: step });
      changed();
      return;
    }
    const params = {};
    for (const f of def.fields) if (f.default != null) params[f.name] = f.default;
    state.config.steps.push({
      [category.value]: {
        name: def.label,
        mode: mode.value,
        test: false,
        params,
      },
    });
    changed();
  };
}

function eligibleComparisonSteps() {
  return state.config.steps
    .map((item, index) => ({
      index: index + 1,
      category: Object.keys(item)[0],
      data: Object.values(item)[0],
    }))
    .filter((item) => ["colour", "convert", "library", "custom"].includes(item.category))
    .filter(
      (item) => item.category !== "custom" || (item.data.processing_type ?? "image") === "image",
    );
}
function renderComparisons() {
  const comparison = state.config.parameter_comparisons,
    root = $("#comparison-editor"),
    chooser = $("#comparison-name");
  root.innerHTML = "";
  chooser.innerHTML = comparison
    ? `<option value="${escapeHtml(comparison.name)}">${escapeHtml(comparison.name)}</option>`
    : '<option value="">No comparison configured</option>';
  $("#add-comparison").disabled = Boolean(comparison);
  if (comparison) {
    const card = document.createElement("article");
    card.className = "comparison-edit-card";
    card.dataset.configPath = "parameter_comparisons";
    card.innerHTML =
      '<div class="comparison-edit-head"><b>Parameter comparison</b><button class="icon-button comparison-remove">×</button></div><div class="form-grid comparison-basics"></div><div class="comparison-targets"></div><button class="add-comparison-target">＋ Add compared step</button>';
    const basics = $(".comparison-basics", card);
    basics.append(
      field(
        { name: "name", type: "string", description: "Unique comparison name." },
        comparison.name,
        (value) => {
          comparison.name = value || "parameter_comparison";
          changed();
        },
        "parameter_comparisons.name",
      ),
      field(
        { name: "first", type: "integer", description: "Number of input images to compare." },
        comparison.images?.first ?? 1,
        (value) => {
          comparison.images = { first: value || 1 };
          changed(false);
        },
        "parameter_comparisons.images.first",
      ),
    );
    const targets = $(".comparison-targets", card);
    for (const [targetIndex, target] of (comparison.steps || []).entries()) {
      const row = document.createElement("div"),
        options = eligibleComparisonSteps()
          .map(
            (step) =>
              `<option value="${escapeHtml(step.data.name)}" ${String(target.step) === String(step.index) || target.step === step.data.name ? "selected" : ""}>${step.index}: ${escapeHtml(step.data.name || step.data.mode)}</option>`,
          )
          .join("");
      row.className = "comparison-target-row";
      row.innerHTML = `<label>Step<select>${options}</select></label><label>Parameter grid (JSON)<textarea spellcheck="false">${escapeHtml(JSON.stringify(target.param_grid || {}, null, 2))}</textarea></label><button class="icon-button">×</button>`;
      $("select", row).onchange = (event) => {
        target.step = event.target.value;
        changed(false);
      };
      $("textarea", row).onchange = (event) => {
        try {
          target.param_grid = JSON.parse(event.target.value);
          changed(false);
        } catch {
          toast("Parameter grid must be a JSON object of value lists");
        }
      };
      $("button", row).onclick = () => {
        comparison.steps.splice(targetIndex, 1);
        changed();
      };
      targets.append(row);
    }
    $(".add-comparison-target", card).onclick = () => {
      const step = eligibleComparisonSteps()[0];
      if (!step)
        return toast(
          "Add a colour, convert, library, or image custom step before creating a comparison",
        );
      comparison.steps ??= [];
      comparison.steps.push({ step: step.data.name, param_grid: {} });
      changed();
    };
    $(".comparison-remove", card).onclick = () => {
      delete state.config.parameter_comparisons;
      changed();
    };
    root.append(card);
  }
  $("#run-comparison").disabled = !comparison;
}
function setupComparisons() {
  $("#add-comparison").onclick = (event) => {
    event.stopPropagation();
    const step = eligibleComparisonSteps()[0];
    if (state.config.parameter_comparisons) return;
    state.config.parameter_comparisons = {
      name: "parameter_comparison",
      images: { first: 1 },
      steps: step ? [{ step: step.data.name, param_grid: {} }] : [],
    };
    changed();
  };
}
// -----------------------------------------------------------------------------
// Configuration synchronization and validation
// -----------------------------------------------------------------------------

async function changed(full = true) {
  if (full) {
    renderGeneral();
    renderGeneralSteps();
    renderSteps();
    renderComparisons();
  }
  const [yamlResult, valid] = await Promise.all([
    api("/api/config/yaml", {
      method: "POST",
      body: JSON.stringify({ config: state.config }),
    }),
    api("/api/config/validate", {
      method: "POST",
      body: JSON.stringify({ config: state.config }),
    }),
  ]);
  $("#yaml").value = yamlResult.yaml;
  state.yamlLocations = yamlResult.locations;
  const badge = $("#validation");
  badge.textContent = valid.ok
    ? "Valid pipeline"
    : (valid.issues[0]?.message || "Invalid pipeline").split("\n")[0];
  badge.title = valid.issues.map((i) => i.message).join("\n");
  badge.className = "status " + (valid.ok ? "ok" : "bad");
  renderSummary();
}
function renderSummary() {
  const general = state.config.general;
  $("#summary").innerHTML =
    `<div class="summary-card"><b>${state.config.steps.length}</b><span>processing steps</span></div><div class="summary-card"><b>${general.sample_data ? label(general.sample_data) : "Custom"}</b><span>input source</span></div><div class="summary-card"><b>${general.n_jobs || 1}</b><span>worker${general.n_jobs === 1 ? "" : "s"}</span></div><div class="summary-card"><b>${general.track_changes === false ? "Off" : "On"}</b><span>step history</span></div>`;
}
// -----------------------------------------------------------------------------
// Workspace navigation, demos, and saved configurations
// -----------------------------------------------------------------------------

function tabs() {
  for (const button of $$(".tabs button"))
    button.onclick = () => {
      $$(".tabs button").forEach((b) => b.classList.toggle("active", b === button));
      $$("[data-panel]").forEach((p) => (p.hidden = p.dataset.panel !== button.dataset.tab));
    };
}
async function loadDemos() {
  const demos = await api("/api/demos");
  const root = $("#demos");
  const groups = new Map();
  for (const demo of demos) {
    if (!groups.has(demo.group)) groups.set(demo.group, []);
    groups.get(demo.group).push(demo);
  }
  for (const [group, groupDemos] of groups) {
    const section = document.createElement("section");
    section.className = "demo-group";
    section.innerHTML = `<h3 class="demo-group-title">${escapeHtml(group)}</h3><div class="demo-group-grid"></div>`;
    const grid = $(".demo-group-grid", section);
    for (const demo of groupDemos) {
      const card = document.createElement("article");
      card.className = "demo-card";
      card.innerHTML = `<span class="dataset-badge">${escapeHtml(demo.dataset)}</span><h3>${escapeHtml(demo.title)}</h3><p>${escapeHtml(demo.description)}</p><div class="dataset-info"><b>Example dataset</b><span>${escapeHtml(demo.dataset_description)}</span></div>${demo.note ? `<div class="demo-note"><b>Before you run this</b><span>${escapeHtml(demo.note)}</span></div>` : ""}<button>Load demo</button>`;
      $("button", card).onclick = async () => {
        state.config = await api("/api/demos/" + demo.id);
        await changed();
        toast(`${demo.title} loaded`);
        $('.tabs button[data-tab="log"]').click();
      };
      grid.append(card);
    }
    root.append(section);
  }
}
async function refreshSaved() {
  const names = await api("/api/configs");
  const sel = $("#saved-configs");
  sel.innerHTML =
    '<option value="">Open saved…</option>' +
    names.map((n) => `<option value="${n}">${n}</option>`).join("");
}
function configActions() {
  $("#save").onclick = async () => {
    try {
      const name = $("#config-name").value.trim();
      if (!name) throw new Error("Enter a configuration name");
      await api("/api/configs", {
        method: "POST",
        body: JSON.stringify({ name, config: state.config }),
      });
      await refreshSaved();
      toast("Configuration saved");
    } catch (e) {
      toast(e.message);
    }
  };
  $("#saved-configs").onchange = async (e) => {
    if (!e.target.value) return;
    state.config = await api("/api/configs/" + encodeURIComponent(e.target.value));
    $("#config-name").value = e.target.value;
    await changed();
    toast("Configuration loaded");
  };
}
// -----------------------------------------------------------------------------
// Bidirectional YAML navigation
// -----------------------------------------------------------------------------

function lineOffset(text, line) {
  let offset = 0;
  for (let i = 0; i < line; i++) {
    const next = text.indexOf("\n", offset);
    if (next < 0) return text.length;
    offset = next + 1;
  }
  return offset;
}
function selectYamlPath(path) {
  const loc = state.yamlLocations.find((item) => item.path === path);
  if (!loc) return;
  const editor = $("#yaml"),
    start = lineOffset(editor.value, loc.start_line),
    endLine = lineOffset(editor.value, loc.end_line + 1);
  editor.setSelectionRange(start, Math.max(start, endLine - 1));
  editor.scrollTop = Math.max(0, loc.start_line * 20 - editor.clientHeight / 3);
}
function navigateFromYaml() {
  const editor = $("#yaml"),
    line = editor.value.slice(0, editor.selectionStart).split("\n").length - 1;
  const matches = state.yamlLocations
    .filter((item) => item.start_line <= line && item.end_line >= line)
    .sort((a, b) => b.path.length - a.path.length);
  if (!matches.length) return;
  let path = matches[0].path;
  let target = $$("[data-config-path]").find((el) => el.dataset.configPath === path);
  while (!target && path.includes(".")) {
    path = path.slice(0, path.lastIndexOf("."));
    target = $$("[data-config-path]").find((el) => el.dataset.configPath === path);
  }
  if (!target) return;
  const details = target.closest("details");
  if (details) details.open = true;
  target.scrollIntoView({ behavior: "smooth", block: "center" });
  target.classList.remove("yaml-target");
  requestAnimationFrame(() => target.classList.add("yaml-target"));
  const input = target.querySelector("input,select,textarea");
  if (input) setTimeout(() => input.focus({ preventScroll: true }), 350);
}
let yamlTimer;
function yamlEditing() {
  const editor = $("#yaml");
  editor.addEventListener("click", navigateFromYaml);
  editor.addEventListener("input", () => {
    clearTimeout(yamlTimer);
    yamlTimer = setTimeout(async () => {
      try {
        const parsed = await api("/api/config/parse", {
          method: "POST",
          body: JSON.stringify({ yaml_content: editor.value }),
        });
        state.config = parsed.config;
        state.yamlLocations = parsed.locations;
        renderGeneral();
        renderGeneralSteps();
        renderSteps();
        renderComparisons();
        renderSummary();
        const badge = $("#validation");
        badge.textContent = "Valid pipeline";
        badge.className = "status ok";
      } catch (e) {
        const badge = $("#validation");
        badge.textContent = "Invalid YAML";
        badge.title = e.message;
        badge.className = "status bad";
      }
    }, 450);
  });
}
// -----------------------------------------------------------------------------
// Logs and processed-image previews
// -----------------------------------------------------------------------------

function appendLog(message, cls = "") {
  const c = $("#console");
  const span = document.createElement("span");
  span.className = cls;
  span.textContent = (c.textContent.trim() ? "\n" : "") + message;
  c.append(span);
  c.scrollTop = c.scrollHeight;
}
function imageFigure(image, caption) {
  const fig = document.createElement("figure");
  fig.className = "image-card";
  fig.innerHTML = `<a href="${image.url}" target="_blank"><img loading="lazy" src="${image.url}" alt="${image.filename}"></a><figcaption title="${caption}">${caption} · ${image.width}×${image.height}</figcaption>`;
  return fig;
}
function renderPreviewStep() {
  const manifest = state.previewManifest,
    stepSelect = $("#image-step"),
    filename = $("#image-file").value,
    root = $("#images");
  root.innerHTML = "";
  if (filename) {
    let shown = 0;
    for (const step of manifest?.steps || []) {
      const image = step.images.find((item) => item.filename === filename);
      if (!image) continue;
      root.append(imageFigure(image, `Step ${step.index}: ${step.name}`));
      shown++;
    }
    $("#image-count").textContent =
      `${shown} pipeline stage${shown === 1 ? "" : "s"} · ${filename}`;
    if (!shown)
      root.innerHTML = '<p class="empty">This image is not available in the retained steps.</p>';
    return;
  }
  const step = manifest?.steps.find((item) => String(item.index) === stepSelect.value);
  if (!step) {
    root.innerHTML = '<p class="empty">No retained images are available for this step.</p>';
    return;
  }
  $("#image-count").textContent =
    `${step.count} image${step.count === 1 ? "" : "s"} · ${step.images.length} previewed`;
  for (const image of step.images) root.append(imageFigure(image, image.filename));
}
async function showPreviews() {
  if (!state.runId) return;
  try {
    const manifest = await api(`/api/runs/${state.runId}/previews`);
    state.previewManifest = manifest;
    const select = $("#image-step"),
      fileSelect = $("#image-file");
    select.innerHTML = "";
    for (const step of manifest.steps) {
      const option = document.createElement("option");
      option.value = step.index;
      option.textContent = `Step ${step.index}: ${step.name} (${step.count})`;
      select.append(option);
    }
    fileSelect.innerHTML = '<option value="">All images in selected step</option>';
    for (const filename of manifest.available_images ||
      manifest.steps.at(-1)?.images.map((item) => item.filename) ||
      []) {
      const option = document.createElement("option");
      option.value = filename;
      option.textContent = filename;
      fileSelect.append(option);
    }
    select.disabled = !manifest.steps.length;
    fileSelect.disabled = !manifest.steps.length;
    $("#save-images").disabled = !manifest.steps.length;
    $("#save-report").disabled = false;
    $("#save-summary-report").disabled = false;
    select.onchange = renderPreviewStep;
    fileSelect.onchange = renderPreviewStep;
    const note = $("#history-note");
    note.hidden = manifest.track_changes;
    note.textContent = manifest.track_changes
      ? ""
      : "Step history was disabled for this run, so only the final output is available.";
    renderPreviewStep();
    await showMetadata();
    renderInvestigationPlots();
  } catch (e) {
    if (!String(e.message).includes("not ready")) toast(e.message);
  }
}

async function showMetadata() {
  if (!state.runId || !state.previewManifest?.metadata) return;
  const root = $("#metadata-table");
  const count = $("#metadata-count");
  const details = state.previewManifest.metadata;
  count.textContent = `${details.displayed} of ${details.count} rows · ${details.columns} columns`;
  try {
    const response = await fetch(`/api/runs/${state.runId}/metadata`);
    if (!response.ok) throw new Error("Metadata preview is not ready");
    root.innerHTML = await response.text();
  } catch (error) {
    root.innerHTML = '<p class="empty">The metadata preview could not be loaded.</p>';
    toast(error.message);
  }
}

function renderInvestigationPlots() {
  const plots = state.previewManifest?.investigations || [];
  const root = $("#investigation-plots");
  const count = $("#investigation-count");
  root.innerHTML = "";
  count.textContent = `${plots.length} plot${plots.length === 1 ? "" : "s"}`;
  if (!plots.length) {
    root.innerHTML = '<p class="empty">No investigation plots were generated during this run.</p>';
    return;
  }
  for (const plot of plots) {
    const figure = document.createElement("figure");
    figure.className = "investigation-card";
    figure.innerHTML = `<a href="${plot.url}" target="_blank" rel="noreferrer"><img loading="lazy" src="${plot.url}" alt="${escapeHtml(plot.title)}"></a><figcaption><span><b>${escapeHtml(plot.title)}</b><small>${escapeHtml(plot.step)}</small></span><a href="${plot.url}" download="${escapeHtml(plot.filename)}">Download</a></figcaption>`;
    root.append(figure);
  }
}
async function saveSelectedStep() {
  const button = $("#save-images"),
    step = Number($("#image-step").value);
  button.disabled = true;
  button.textContent = "Saving…";
  state.exportInProgress = true;
  let messageCursor = 0;
  try {
    const started = await api("/api/export", {
      method: "POST",
      body: JSON.stringify({ run_id: state.runId, step }),
    });
    while (true) {
      await new Promise((resolve) => setTimeout(resolve, 1000));
      const result = await api("/api/exports/" + started.export_id);
      for (const message of (result.messages || []).slice(messageCursor)) {
        if (message.event === "run_event") handleRunEvent(message);
        else if (message.event === "log")
          appendLog(message.message, message.level === "error" ? "log-error" : "");
      }
      messageCursor = (result.messages || []).length;
      if (result.status === "complete") {
        toast(`Images saved to ${result.output_path}`);
        break;
      }
      if (result.status === "failed") {
        const error = result.messages.find((item) => item.event === "error");
        throw new Error(error?.message || "Image export failed");
      }
    }
  } catch (e) {
    toast(e.message);
  } finally {
    state.exportInProgress = false;
    button.disabled = false;
    button.textContent = "Save images";
  }
}
async function waitForExport(exportId, successMessage) {
  let messageCursor = 0;
  while (true) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    const result = await api("/api/exports/" + exportId);
    for (const message of (result.messages || []).slice(messageCursor)) {
      if (message.event === "run_event") handleRunEvent(message);
      else if (message.event === "log")
        appendLog(message.message, message.level === "error" ? "log-error" : "");
    }
    messageCursor = (result.messages || []).length;
    if (result.status === "complete") {
      toast(successMessage || `Export saved to ${result.output_path}`);
      return result;
    }
    if (result.status === "failed") {
      const error = result.messages.find((item) => item.event === "error");
      throw new Error(error?.message || "Export failed");
    }
  }
}
async function savePipelineReport() {
  const buttons = [$("#save-report"), $("#save-summary-report")];
  for (const button of buttons) {
    button.disabled = true;
    button.textContent = "Exporting…";
  }
  try {
    const started = await api(`/api/runs/${state.runId}/report`, { method: "POST" });
    await waitForExport(started.export_id, "Pipeline report is ready");
    window.open(`/api/exports/${started.export_id}/download`, "_blank");
  } catch (error) {
    toast(error.message);
  } finally {
    for (const button of buttons) {
      button.disabled = false;
      button.textContent = "Export report";
    }
  }
}
async function showComparisonResults() {
  if (!state.runId) return;
  try {
    state.comparisonResult = await api(`/api/comparisons/${state.runId}`);
  } catch (error) {
    if (!String(error.message).includes("not ready")) toast(error.message);
    return;
  }
  const root = $("#comparison-results");
  root.innerHTML = "";
  for (const step of state.comparisonResult.steps) {
    const section = document.createElement("section");
    section.className = "comparison-step";
    section.innerHTML = `<h3>Step ${step.index}: ${escapeHtml(step.name)}</h3>`;
    step.original.forEach((original, imageIndex) => {
      const group = document.createElement("div");
      group.className = "comparison-image-group";
      group.innerHTML = `<h4>${escapeHtml(original.filename)}</h4><div class="comparison-gallery"></div>`;
      const gallery = $(".comparison-gallery", group),
        originalCard = document.createElement("article");
      originalCard.className = "comparison-result-card original";
      originalCard.innerHTML = `<b>Original input</b><a href="${original.url}" target="_blank"><img loading="lazy" src="${original.url}" alt="Original input"></a>`;
      gallery.append(originalCard);
      for (const candidate of step.combinations) {
        const card = document.createElement("article"),
          image = candidate.images[imageIndex];
        card.className = `comparison-result-card${candidate.selected ? " selected" : ""}${candidate.error ? " failed" : ""}`;
        card.innerHTML = `<div class="comparison-card-head"><b>Combination ${candidate.id}</b>${candidate.selected ? "<span>Selected</span>" : ""}</div>${image ? `<a href="${image.url}" target="_blank"><img loading="lazy" src="${image.url}" alt="Combination ${candidate.id}"></a>` : `<p class="comparison-error">${escapeHtml(candidate.error || "No output")}</p>`}<pre>${escapeHtml(JSON.stringify(candidate.parameters, null, 2))}</pre><small>${candidate.duration_seconds.toFixed(2)} s</small><button ${candidate.error ? "disabled" : ""}>Select</button>`;
        $("button", card).onclick = async () => {
          await api(`/api/comparisons/${state.runId}/select`, {
            method: "POST",
            body: JSON.stringify({ step: step.index, combination: candidate.id }),
          });
          await showComparisonResults();
        };
        gallery.append(card);
      }
      section.append(group);
    });
    root.append(section);
  }
  $("#apply-comparison").disabled = !state.comparisonResult.steps.some((step) =>
    step.combinations.some((candidate) => candidate.selected),
  );
  $("#export-comparison").disabled = false;
}
async function runComparison() {
  const name = $("#comparison-name").value;
  if (!name) return toast("Configure a parameter comparison first");
  try {
    $('.tabs button[data-tab="comparison"]').click();
    setBuilderLocked(true);
    $("#run-comparison").disabled = true;
    $("#comparison-results").innerHTML = '<p class="empty">Running comparison…</p>';
    const result = await api("/api/comparisons/run", {
      method: "POST",
      body: JSON.stringify({ config: state.config }),
    });
    state.runId = result.run_id;
    state.runKind = "comparison";
    state.comparisonResult = null;
    $("#stop").disabled = false;
    streamEvents();
  } catch (error) {
    setBuilderLocked(false);
    $("#run-comparison").disabled = false;
    toast(error.message);
  }
}
async function applyComparison() {
  try {
    const result = await api(`/api/comparisons/${state.runId}/apply`, { method: "POST" });
    state.config = result.config;
    await changed();
    toast("Selected parameters applied to the pipeline configuration");
  } catch (error) {
    toast(error.message);
  }
}
async function exportComparison() {
  const button = $("#export-comparison");
  button.disabled = true;
  button.textContent = "Exporting…";
  try {
    const started = await api("/api/comparisons/export", {
      method: "POST",
      body: JSON.stringify({
        run_id: state.runId,
        combinations: $("#comparison-export-scope").value,
        image_format: $("#comparison-export-format").value,
        report: $("#comparison-export-report").checked,
      }),
    });
    const result = await waitForExport(started.export_id);
    if (result.report_path) window.open(`/api/exports/${started.export_id}/download`, "_blank");
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Export results";
  }
}
// -----------------------------------------------------------------------------
// Memory chart and structured pipeline progress
// -----------------------------------------------------------------------------

const fmtMb = (value) =>
  value == null
    ? "–"
    : value >= 1024
      ? `${(value / 1024).toFixed(1)} GB`
      : `${Math.round(value)} MB`;
const formatDuration = (seconds) => {
  const rounded = Math.max(0, Math.round(seconds));
  return rounded < 60 ? `${rounded}s` : `${Math.floor(rounded / 60)}m ${rounded % 60}s`;
};
function resetRunDisplay() {
  state.memorySamples = [];
  state.memorySteps = [];
  state.exportInProgress = false;
  $("#memory-meter").hidden = false;
  $("#memory-chart").innerHTML = "";
  $("#memory-current").textContent = "–";
  $("#memory-peak").textContent = "–";
  $("#memory-data").textContent = "–";
  $("#memory-time").textContent = "–";
  $("#pipeline-progress").hidden = true;
  $("#pipeline-progress-phase").textContent = "";
  $("#pipeline-progress-count").textContent = "";
  $("#pipeline-progress-bar").max = 1;
  $("#pipeline-progress-bar").value = 0;
  state.phaseFailed = false;
  $("#general-run-status").textContent = "Pending";
  for (const card of $$(".step-card")) {
    card.classList.remove("run-running", "run-prepared", "run-completed", "run-failed");
    const status = $(".step-run-status", card);
    status.textContent = "Pending";
    delete status.dataset.duration;
  }
}
function showPipelineProgress(
  phase,
  completed = 0,
  total = null,
  unit = "",
  estimatedRemainingSeconds = null,
) {
  const labels = {
      image_computation: "Computing image data",
      image_loading: "Loading images",
      image_saving: "Saving images",
    },
    panel = $("#pipeline-progress"),
    progressBar = $("#pipeline-progress-bar");
  panel.hidden = false;
  $("#pipeline-progress-phase").textContent = labels[phase] || label(phase);
  if (total == null) {
    progressBar.removeAttribute("value");
    $("#pipeline-progress-count").textContent = "";
  } else {
    progressBar.max = Math.max(total, 1);
    progressBar.value = total === 0 ? 1 : Math.min(completed, total);
    const eta =
      estimatedRemainingSeconds == null
        ? ""
        : ` · about ${formatDuration(estimatedRemainingSeconds)} remaining`;
    $("#pipeline-progress-count").textContent =
      `${completed.toLocaleString()} / ${total.toLocaleString()} ${unit}${eta}`;
  }
  if (state.exportInProgress && phase === "image_saving") {
    $("#save-images").textContent =
      total == null ? "Saving…" : `Saving ${completed.toLocaleString()}/${total.toLocaleString()}…`;
  }
}
function stopPipelineProgress(phase, outcome, message = "") {
  const labels = {
      image_computation: "Image computation",
      image_loading: "Image loading",
      image_saving: "Image saving",
    },
    panel = $("#pipeline-progress"),
    progressBar = $("#pipeline-progress-bar");
  panel.hidden = false;
  $("#pipeline-progress-phase").textContent =
    `${labels[phase] || label(phase || "pipeline")} ${outcome}`;
  progressBar.max = 1;
  progressBar.value = 0;
  $("#pipeline-progress-count").textContent = message;
  state.phaseFailed = outcome === "failed";
}
function completePreparedSteps() {
  const generalStatus = $("#general-run-status");
  if (generalStatus.textContent.startsWith("Prepared")) generalStatus.textContent = "✓ Complete";
  for (const card of $$(".step-card.run-prepared")) {
    const status = $(".step-run-status", card),
      duration = status.dataset.duration;
    status.textContent = duration ? `✓ ${duration}` : "✓ Complete";
    card.classList.remove("run-prepared");
    card.classList.add("run-completed");
  }
}
function markPreparedStepsFailed() {
  const generalStatus = $("#general-run-status");
  if (generalStatus.textContent.startsWith("Prepared"))
    generalStatus.textContent = "Output unavailable";
  for (const card of $$(".step-card.run-prepared")) {
    $(".step-run-status", card).textContent = "Output unavailable";
  }
}
function drawMemory() {
  const svg = $("#memory-chart"),
    samples = [...state.memorySamples, ...state.memorySteps].sort(
      (a, b) => a.elapsed_seconds - b.elapsed_seconds,
    );
  if (!samples.length) return;
  const width = Math.max(svg.clientWidth, 100),
    height = 42,
    pad = 3,
    peak = Math.max(...samples.map((item) => item.current_mb || 0), 1),
    last = Math.max(samples.at(-1).elapsed_seconds, 1),
    points = samples
      .map(
        (item) =>
          `${pad + (item.elapsed_seconds / last) * (width - 2 * pad)},${height - pad - (item.current_mb / peak) * (height - 2 * pad)}`,
      )
      .join(" ");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.innerHTML = `<polygon class="mem-area" points="${pad},${height - pad} ${points} ${width - pad},${height - pad}"></polygon><polyline class="mem-line" points="${points}"></polyline>`;
  for (const step of state.memorySteps) {
    const x = pad + (step.elapsed_seconds / last) * (width - 2 * pad),
      y = height - pad - (step.current_mb / peak) * (height - 2 * pad),
      dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("class", "mem-dot");
    dot.setAttribute("cx", x);
    dot.setAttribute("cy", y);
    dot.setAttribute("r", 3);
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = `${step.step_name}: peak ${fmtMb(step.step_peak_mb)}, settled ${fmtMb(step.current_mb)}, data ${fmtMb(step.dataset_mb)}`;
    dot.append(title);
    svg.append(dot);
  }
}
function handleMemory(event) {
  if (event.event === "memory_sample") state.memorySamples.push(event);
  else state.memorySteps.push(event);
  $("#memory-current").textContent = fmtMb(event.current_mb);
  $("#memory-peak").textContent = fmtMb(event.run_peak_mb);
  if (event.dataset_mb != null) $("#memory-data").textContent = fmtMb(event.dataset_mb);
  $("#memory-time").textContent = `${event.elapsed_seconds.toFixed(1)} s`;
  drawMemory();
}
function appendRunEventLog(event) {
  const duration =
      event.duration_seconds == null ? "" : ` in ${event.duration_seconds.toFixed(1)}s`,
    phaseLabels = {
      image_computation: "computing images",
      image_loading: "loading images",
      image_saving: "saving images",
      parameter_comparison: "comparing parameters",
    };
  if (event.type === "step_started") {
    const position = event.step_index == null ? "" : ` ${event.step_index + 1}`;
    appendLog(`Running step${position}: ${event.step_name || event.step_type || "unknown"}`);
  } else if (event.type === "step_completed") {
    appendLog(
      `Completed step: ${event.step_name || event.step_type || "unknown"}${duration}`,
      "log-success",
    );
  } else if (event.type === "step_failed") {
    appendLog(
      `Failed step: ${event.step_name || event.step_type || "unknown"}${event.message ? `: ${event.message}` : ""}`,
      "log-error",
    );
  } else if (
    ["image_loading_started", "compute_started", "save_started", "comparison_started"].includes(
      event.type,
    )
  ) {
    appendLog(`${label(phaseLabels[event.phase] || event.phase || "processing")}…`);
  } else if (
    [
      "image_loading_completed",
      "compute_completed",
      "save_completed",
      "comparison_completed",
    ].includes(event.type)
  ) {
    appendLog(
      `Completed ${phaseLabels[event.phase] || event.phase || "processing"}${duration}${event.message ? ` · ${event.message}` : ""}`,
      "log-success",
    );
  } else if (
    ["image_loading_failed", "compute_failed", "save_failed", "comparison_failed"].includes(
      event.type,
    )
  ) {
    appendLog(
      `Failed ${phaseLabels[event.phase] || event.phase || "processing"}${event.message ? `: ${event.message}` : ""}`,
      "log-error",
    );
  }
}
function handleRunEvent(event) {
  const kind = event.type,
    index = event.step_index;
  appendRunEventLog(event);
  if (kind === "progress") {
    state.phaseFailed = false;
    showPipelineProgress(
      event.phase,
      event.completed,
      event.total,
      event.unit,
      event.estimated_remaining_seconds,
    );
    if (event.phase === "parameter_comparison") {
      $("#comparison-progress").hidden = false;
      $("#comparison-progress-bar").max = Math.max(event.total || 1, 1);
      $("#comparison-progress-bar").value = event.completed;
      $("#comparison-progress-count").textContent =
        `${event.completed} / ${event.total ?? "?"} ${event.unit}`;
    }
    return;
  }
  if (
    ["image_loading_started", "save_started", "compute_started", "comparison_started"].includes(
      kind,
    )
  ) {
    const phase = event.phase || (kind === "compute_started" ? "image_computation" : null);
    state.phaseFailed = false;
    showPipelineProgress(phase);
    return;
  }
  if (
    kind === "image_loading_completed" ||
    kind === "save_completed" ||
    kind === "compute_completed" ||
    kind === "comparison_completed"
  ) {
    const phase = event.phase || "image_computation";
    showPipelineProgress(phase, 1, 1, "phase");
    $("#pipeline-progress-phase").textContent = `${label(phase)} complete`;
    $("#pipeline-progress-count").textContent =
      event.duration_seconds == null ? "" : `${event.duration_seconds.toFixed(1)} s`;
    state.phaseFailed = false;
    if (kind === "compute_completed") completePreparedSteps();
    return;
  }
  if (
    ["image_loading_failed", "save_failed", "compute_failed", "comparison_failed"].includes(kind)
  ) {
    stopPipelineProgress(event.phase, "failed", event.message || "See run log for details.");
    if (kind === "compute_failed") markPreparedStepsFailed();
    return;
  }
  if (kind === "pipeline_failed") {
    if (!state.phaseFailed) stopPipelineProgress("pipeline", "failed", event.message || "");
    return;
  }
  if (kind === "pipeline_completed") {
    state.phaseFailed = false;
    return;
  }
  if (!kind.startsWith("step_")) return;
  const card = index === 0 ? null : $(`.step-card[data-runtime-index="${index}"]`),
    status = index === 0 ? $("#general-run-status") : card?.querySelector(".step-run-status");
  if (!status) return;
  if (kind === "step_started") {
    status.textContent = "Running…";
    if (card) {
      card.classList.remove("run-prepared", "run-completed", "run-failed");
      card.classList.add("run-running");
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  } else if (kind === "step_completed") {
    const duration = event.duration_seconds == null ? "" : `${event.duration_seconds.toFixed(1)} s`;
    status.textContent = duration
      ? `Prepared · ${duration} awaiting computation`
      : "Prepared · awaiting computation";
    if (card) {
      card.classList.remove("run-running", "run-completed", "run-failed");
      card.classList.add("run-prepared");
      status.dataset.duration = duration;
    }
  } else if (kind === "step_failed") {
    status.textContent = "Failed";
    if (card) {
      card.classList.remove("run-running");
      card.classList.add("run-failed");
      card.title = event.message || "";
    }
  }
}
// -----------------------------------------------------------------------------
// Pipeline execution and event streaming
// -----------------------------------------------------------------------------

function setBuilderLocked(locked) {
  for (const control of $$(".builder input,.builder select,.builder button"))
    control.disabled = locked;
  for (const card of $$(".step-card")) card.draggable = !locked;
  $("#yaml").readOnly = locked;
  $("#save").disabled = locked;
  $("#saved-configs").disabled = locked;
}
function streamEvents() {
  const source = new EventSource("/api/run/events");
  source.onmessage = async (e) => {
    const event = JSON.parse(e.data);
    if (event.event === "log") appendLog(event.message, event.level === "error" ? "log-error" : "");
    if (event.event === "status") {
      appendLog(event.message);
      $("#run-state").textContent = event.message;
    }
    if (event.event === "run_event") handleRunEvent(event);
    if (event.event === "memory_sample" || event.event === "memory_step") handleMemory(event);
    if (event.event === "previews_ready") await showPreviews();
    if (event.event === "comparison_ready") await showComparisonResults();
    if (event.event === "complete") {
      appendLog(
        `Completed · previews ready for ${state.previewManifest?.steps.length || 0} retained step(s)`,
        "log-success",
      );
      $("#run-state").textContent = "Complete";
    }
    if (event.event === "error") {
      appendLog(`${event.error_type}: ${event.message}`, "log-error");
      $("#run-state").textContent = "Failed";
      if (!state.phaseFailed) stopPipelineProgress("pipeline", "failed", event.message || "");
    }
    if (event.event === "closed") {
      $("#run").disabled = false;
      $("#stop").disabled = true;
      setBuilderLocked(false);
      if (state.runKind === "comparison") {
        await showComparisonResults();
        $("#run-comparison").disabled = false;
      } else await showPreviews();
      source.close();
    }
  };
  source.onerror = () => source.close();
}
function runActions() {
  $("#run").onclick = async () => {
    try {
      $('.tabs button[data-tab="log"]').click();
      $("#console").textContent = "";
      state.previewManifest = null;
      $("#investigation-count").textContent = "Running…";
      $("#investigation-plots").innerHTML =
        '<p class="empty">Investigation plots will appear here after this run.</p>';
      $("#metadata-count").textContent = "Loading…";
      $("#metadata-table").innerHTML =
        '<p class="empty">Image metadata will appear here after this run.</p>';
      resetRunDisplay();
      setBuilderLocked(true);
      $("#image-step").disabled = true;
      $("#image-file").disabled = true;
      $("#save-images").disabled = true;
      $("#save-report").disabled = true;
      $("#save-summary-report").disabled = true;
      const result = await api("/api/run", {
        method: "POST",
        body: JSON.stringify({ config: state.config }),
      });
      state.runId = result.run_id;
      state.runKind = "pipeline";
      $("#run").disabled = true;
      $("#stop").disabled = false;
      $("#run-state").textContent = "Starting";
      appendLog(`Run ${state.runId} started`);
      streamEvents();
    } catch (e) {
      setBuilderLocked(false);
      toast(e.message);
    }
  };
  $("#stop").onclick = async () => {
    await api("/api/run/stop", { method: "POST" });
    $("#run-state").textContent = "Stopping";
  };
  $("#save-images").onclick = saveSelectedStep;
  $("#save-report").onclick = savePipelineReport;
  $("#save-summary-report").onclick = savePipelineReport;
  $("#run-comparison").onclick = runComparison;
  $("#apply-comparison").onclick = applyComparison;
  $("#export-comparison").onclick = exportComparison;
  $("#clear").onclick = () => {
    $("#console").textContent = "";
    state.previewManifest = null;
    $("#memory-meter").hidden = true;
    $("#image-step").innerHTML = "<option>No run yet</option>";
    $("#image-step").disabled = true;
    $("#image-file").innerHTML = '<option value="">All images</option>';
    $("#image-file").disabled = true;
    $("#save-images").disabled = true;
    $("#save-report").disabled = true;
    $("#save-summary-report").disabled = true;
    $("#images").innerHTML =
      '<p class="empty">Processed previews will appear here after a successful run.</p>';
    $("#image-count").textContent = "No run yet";
    $("#metadata-count").textContent = "No run yet";
    $("#metadata-table").innerHTML =
      '<p class="empty">Image metadata will appear here after a successful run.</p>';
    $("#investigation-count").textContent = "No run yet";
    $("#investigation-plots").innerHTML =
      '<p class="empty">Investigation plots will appear here after a successful test-mode run.</p>';
    $("#history-note").hidden = true;
  };
}
// -----------------------------------------------------------------------------
// Application bootstrap
// -----------------------------------------------------------------------------

async function init() {
  tabs();
  configActions();
  runActions();
  yamlEditing();
  state.registry = await api("/api/registry");
  setupAdd();
  setupGeneralSteps();
  setupComparisons();
  await Promise.all([changed(), loadDemos(), refreshSaved()]);
}
init().catch((e) => {
  console.error(e);
  toast(e.message);
});
