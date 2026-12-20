const $ = (id) => document.getElementById(id);

let datasetId = null;
let modelId = null;
let trainedInputColumns = [];
let pendingTrainPayload = null;
let dateColumnsDetected = [];

function apiBase() {
  return $("apiUrl").value.trim().replace(/\/+$/, "");
}

function showStatus(id, message, type = "") {
  const el = $(id);
  el.textContent = message || "";
  el.className = `status ${type}`;
}

function show(id) { $(id).classList.remove("hidden"); }
function hide(id) { $(id).classList.add("hidden"); }

async function api(path, options = {}) {
  const response = await fetch(`${apiBase()}${path}`, options);
  const text = await response.text();
  let data;
  try { data = text ? JSON.parse(text) : {}; }
  catch { data = { detail: text }; }
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return data;
}

$("uploadBtn").addEventListener("click", async () => {
  const file = $("datasetFile").files[0];
  if (!file) return showStatus("uploadStatus", "Choose a dataset file first.", "error");

  $("uploadBtn").disabled = true;
  showStatus("uploadStatus", "Uploading and profiling dataset...");
  hide("targetPanel"); hide("datePanel"); hide("referencePanel");
  hide("resultsPanel"); hide("predictPanel");

  try {
    const form = new FormData();
    form.append("file", file);
    const data = await api("/upload", { method: "POST", body: form });

    datasetId = data.dataset_id;
    const columns = data.columns || [];
    $("targetSelect").innerHTML = "";
    columns.forEach((column) => {
      const option = document.createElement("option");
      option.value = column.name;
      option.textContent = `${column.name} (${column.dtype}; ${column.unique} unique)`;
      option.dataset.suggestedTask = column.suggested_task || "";
      $("targetSelect").appendChild(option);
    });

    if (!columns.length) throw new Error("The backend did not return any columns.");
    updateSuggestedTask();
    show("targetPanel");
    showStatus("uploadStatus", `Uploaded ${data.filename || file.name}. Dataset ID: ${datasetId}`, "success");
  } catch (error) {
    showStatus("uploadStatus", error.message, "error");
  } finally {
    $("uploadBtn").disabled = false;
  }
});

function updateSuggestedTask() {
  const selected = $("targetSelect").selectedOptions[0];
  const suggested = selected?.dataset.suggestedTask;
  if (suggested === "regression" || suggested === "classification") {
    $("taskSelect").value = suggested;
  }
}
$("targetSelect").addEventListener("change", updateSuggestedTask);

$("trainBtn").addEventListener("click", async () => {
  if (!datasetId) return;
  pendingTrainPayload = {
    target: $("targetSelect").value,
    task: $("taskSelect").value
  };
  await sendTrainingRequest(pendingTrainPayload);
});

async function sendTrainingRequest(payload) {
  $("trainBtn").disabled = true;
  showStatus("trainStatus", "Training models...");
  hide("datePanel"); hide("referencePanel");
  try {
    const data = await api(`/datasets/${datasetId}/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (data.status === "needs_input" && data.needs === "date_columns") {
      dateColumnsDetected = data.date_columns_detected || [];
      renderDateChoices(dateColumnsDetected);
      show("datePanel");
      showStatus("trainStatus", "The backend needs date-column settings before training.", "success");
      return;
    }

    if (data.status === "needs_input" && data.needs === "reference_column") {
      renderReferenceChoices(data.options || []);
      show("referencePanel");
      showStatus("trainStatus", "Choose how the date target should be interpreted.", "success");
      return;
    }

    if (data.status !== "trained") throw new Error(data.detail || "Unexpected training response.");
    renderTrainingResults(data);
    showStatus("trainStatus", "Training completed successfully.", "success");
  } catch (error) {
    showStatus("trainStatus", error.message, "error");
  } finally {
    $("trainBtn").disabled = false;
  }
}

function renderDateChoices(columns) {
  const root = $("dateChoices");
  root.innerHTML = "";
  columns.forEach((column) => {
    const label = document.createElement("label");
    label.textContent = column;
    const select = document.createElement("select");
    select.dataset.column = column;
    [["extract", "Extract date features"], ["drop", "Drop this column"]].forEach(([value, text]) => {
      const option = document.createElement("option");
      option.value = value; option.textContent = text;
      select.appendChild(option);
    });
    label.appendChild(select);
    root.appendChild(label);
  });
}

$("continueDateBtn").addEventListener("click", async () => {
  const dateColumns = {};
  document.querySelectorAll("#dateChoices select").forEach((select) => {
    dateColumns[select.dataset.column] = select.value;
  });
  pendingTrainPayload = {
    ...pendingTrainPayload,
    date_columns: dateColumns,
    date_parts: ["year", "month", "day", "dayofweek"]
  };
  showStatus("dateStatus", "Applying date settings...");
  await sendTrainingRequest(pendingTrainPayload);
});

function renderReferenceChoices(options) {
  const select = $("referenceSelect");
  select.innerHTML = "";
  options.forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value === "none" ? "Predict absolute date" : value;
    select.appendChild(option);
  });
}

$("continueReferenceBtn").addEventListener("click", async () => {
  pendingTrainPayload = {
    ...pendingTrainPayload,
    reference_column: $("referenceSelect").value
  };
  await sendTrainingRequest(pendingTrainPayload);
});

function renderTrainingResults(data) {
  modelId = data.model_id;
  trainedInputColumns = data.input_columns || [];
  $("modelSummary").innerHTML = `
    <strong>Best model:</strong> ${escapeHtml(data.best_model)}<br>
    <strong>Task:</strong> ${escapeHtml(data.task)}<br>
    <strong>Target:</strong> ${escapeHtml(data.target)}<br>
    <strong>Best score:</strong> ${escapeHtml(JSON.stringify(data.best_score))}<br>
    <strong>Rows used:</strong> ${data.rows_used}
  `;

  const body = $("resultsBody");
  body.innerHTML = "";
  Object.entries(data.results || {}).forEach(([name, metrics]) => {
    const row = document.createElement("tr");
    const modelCell = document.createElement("td");
    const metricsCell = document.createElement("td");
    modelCell.textContent = name;
    metricsCell.textContent = Object.entries(metrics)
      .map(([key, value]) => `${key}: ${value === null ? "N/A" : Number(value).toFixed(4)}`)
      .join(" · ");
    row.append(modelCell, metricsCell);
    body.appendChild(row);
  });

  renderPredictionFields(trainedInputColumns);
  show("resultsPanel");
  show("predictPanel");
  $("predictionResult").textContent = "";
}

function renderPredictionFields(columns) {
  const root = $("predictionFields");
  root.innerHTML = "";
  columns.forEach((column) => {
    const label = document.createElement("label");
    label.textContent = column;
    const input = document.createElement("input");
    input.name = column;
    input.placeholder = `Enter ${column}`;
    input.required = true;
    label.appendChild(input);
    root.appendChild(label);
  });
}

$("predictBtn").addEventListener("click", async () => {
  if (!modelId) return;
  const records = {};
  let missing = false;
  $("predictionFields").querySelectorAll("input").forEach((input) => {
    if (!input.value.trim()) missing = true;
    records[input.name] = input.value.trim();
  });
  if (missing) return showStatus("predictStatus", "Fill in every feature field.", "error");

  $("predictBtn").disabled = true;
  showStatus("predictStatus", "Getting prediction...");
  try {
    const data = await api(`/models/${modelId}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records: [records] })
    });
    $("predictionResult").textContent =
      `Predicted ${data.target}: ${JSON.stringify(data.predictions?.[0])}`;
    showStatus("predictStatus", "Prediction received.", "success");
  } catch (error) {
    showStatus("predictStatus", error.message, "error");
  } finally {
    $("predictBtn").disabled = false;
  }
});

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
  })[char]);
}
