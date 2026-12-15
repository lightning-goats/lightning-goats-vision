"use strict";

const byId = (id) => document.getElementById(id);
const labels = ["Cosmo", "Nova", "Newton", "Rowan", "Dexter", "Unknown", "Not a goat", "Defer"];
const preview = byId("preview");
const context = preview.getContext("2d");
let review;
let saving = false;
let selectedCrop = "";
let queueOffset = 0;
let queueRequest = 0;
const reviewPath = () => selectedCrop ? "/api/crops/" + selectedCrop : "/api/review";
let lastFrame = 0;
let currentTracks = [];
let positions = new Map();

function goat(ctx, x, y) {
  ctx.fillStyle = "#c6b98f";
  ctx.beginPath();
  ctx.ellipse(x, y, 27, 14, 0, 0, 2 * Math.PI);
  ctx.arc(x + 26, y - 12, 9, 0, 2 * Math.PI);
  ctx.fill();
  ctx.fillRect(x - 16, y + 6, 4, 18);
  ctx.fillRect(x + 14, y + 6, 4, 18);
}
goat(byId("crop").getContext("2d"), 100, 65);

async function get(path, options) {
  const response = await fetch(path, options);
  if (!response.ok && response.status !== 409) throw new Error("Request failed");
  return {data: await response.json(), conflict: response.status === 409};
}

function render() {
  context.clearRect(0, 0, preview.width, preview.height);
  if (performance.now() - lastFrame > 850) {
    positions.clear();
    byId("preview-status").textContent = "Stale · waiting for replay";
  } else {
    const next = new Map();
    for (const track of currentTracks) {
      const target = track.x * preview.width;
      const x = (positions.get(track.id) ?? target) * 0.78 + target * 0.22;
      next.set(track.id, x);
      const y = track.y * preview.height;
      goat(context, x, y);
      if (track.name) {
        context.font = "bold 17px system-ui";
        const width = context.measureText(track.name).width + 18;
        context.fillStyle = "#142019";
        context.fillRect(x - width / 2, y - 48, width, 25);
        context.fillStyle = "#f6fbec";
        context.textAlign = "center";
        context.fillText(track.name, x, y - 30);
      }
    }
    positions = next;
  }
  requestAnimationFrame(render);
}

async function poll() {
  try {
    const {data} = await get("/api/preview", {signal: AbortSignal.timeout(700)});
    currentTracks = data.tracks;
    lastFrame = performance.now();
    const withheld = currentTracks.filter((track) => !track.name).length;
    byId("preview-status").textContent = data.status === "replay"
      ? `Replay frame ${data.tick} · ${withheld} names withheld`
      : `Simulated ${data.status} · preview cleared`;
  } catch {
    lastFrame = 0;
  }
  setTimeout(poll, 200);
}

function describeReview(prefix = "Saved state") {
  const timestamp = review.updated ? " · " + new Date(review.updated).toLocaleString() : "";
  byId("review-status").textContent =
    `${prefix} · ${review.label ?? "Unreviewed"} · revision ${review.revision}${timestamp}`;
}

async function refreshReview(prefix) {
  const path = reviewPath();
  try {
    const {data} = await get(path, {signal: AbortSignal.timeout(2500)});
    if (path !== reviewPath()) return;
    review = data;
    describeReview(prefix);
  } catch {
    if (path !== reviewPath()) return;
    review = undefined;
    byId("review-status").textContent = "Stale · saved label could not be loaded";
  }
}

async function save(label, action = "label") {
  if (!review || saving) return;
  saving = true;
  byId("queue-item").disabled = true;
  byId("review-status").textContent = action === "undo" ? "Undoing last edit…" : `Saving ${label}…`;
  try {
    const result = await get(reviewPath(), {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, label, revision: review.revision}),
      signal: AbortSignal.timeout(2500),
    });
    review = result.data;
    describeReview(result.conflict ? "Conflict · latest saved revision" : "Saved");
  } catch {
    await refreshReview("Save could not be confirmed · current saved state");
  } finally {
    saving = false;
    byId("queue-item").disabled = false;
    loadQueue();
  }
}

async function loadQueue() {
  const request = ++queueRequest;
  try {
    const query = new URLSearchParams({offset: queueOffset});
    if (byId("queue-filter").value) query.set("status", byId("queue-filter").value);
    const {data} = await get("/api/crops?" + query);
    if (request !== queueRequest) return;
    const options = [new Option("Synthetic replay fixture", "")];
    if (selectedCrop && !data.some((crop) => crop.id === selectedCrop)) {
      options.push(new Option("Current crop (outside filter)", selectedCrop));
    }
    for (const crop of data) {
      const name = crop.provenance.source + " · " + crop.provenance.track + " · "
        + (crop.label ?? "Unreviewed");
      options.push(new Option(name, crop.id));
    }
    byId("queue-item").replaceChildren(...options);
    byId("queue-item").value = selectedCrop;
    byId("queue-prev").disabled = queueOffset === 0;
    byId("queue-next").disabled = data.length < 50;
    byId("queue-status").textContent = data.length
      ? `Crops ${queueOffset + 1}–${queueOffset + data.length}`
      : "No imported crops on this page";
  } catch {
    if (request === queueRequest) byId("queue-status").textContent = "Crop queue unavailable";
  }
}

function turnQueue(offset) {
  queueOffset = Math.max(0, offset);
  loadQueue();
}

byId("queue-filter").addEventListener("change", () => turnQueue(0));
byId("queue-prev").addEventListener("click", () => turnQueue(queueOffset - 50));
byId("queue-next").addEventListener("click", () => turnQueue(queueOffset + 50));
byId("queue-item").addEventListener("change", () => {
  selectedCrop = byId("queue-item").value;
  review = undefined;
  byId("review-status").textContent = "Loading saved label…";
  const image = byId("review-image");
  image.hidden = !selectedCrop;
  byId("crop").hidden = Boolean(selectedCrop);
  if (selectedCrop) image.src = reviewPath() + "/image";
  else image.removeAttribute("src");
  byId("crop-source").textContent = selectedCrop
    ? byId("queue-item").selectedOptions[0].textContent : "Synthetic fixture · track 1 · replay frame 0";
  refreshReview();
});

labels.forEach((label, index) => {
  const button = document.createElement("button");
  button.textContent = `${index + 1} · ${label}`;
  button.addEventListener("click", () => save(label));
  byId("labels").append(button);
});
byId("undo").addEventListener("click", () => { if (review?.revision) save(null, "undo"); });
document.addEventListener("keydown", (event) => {
  const label = labels[Number(event.key) - 1];
  if (label && !event.repeat && !event.ctrlKey && !event.altKey && !event.metaKey) save(label);
});
window.addEventListener("online", () => { if (!saving) refreshReview(); });

function append(id, tag, value) {
  const element = document.createElement(tag);
  element.textContent = value;
  byId(id).append(element);
  return element;
}

async function loadProject() {
  const [{data: project}, {data: reports}] = await Promise.all([
    get("/api/project"), get("/api/experiments"),
  ]);
  byId("summary").textContent = project.summary + " · " + new Date(project.updated).toLocaleString();
  project.roadmap.forEach((item) => append("roadmap", "li", item));
  project.health.forEach((item) => append("health", "li", item));
  byId("next").textContent = project.next;
  for (const report of reports) {
    const row = append("experiments", "li", "");
    const link = document.createElement("a");
    link.href = "#run=" + encodeURIComponent(report.id);
    link.textContent = report.title + " · " + report.status;
    row.append(link);
  }
  const recognitionRuns = reports.filter((run) => run.recognition);
  if (recognitionRuns.length >= 2) {
    byId("comparison").hidden = false;
    for (const id of ["run-left", "run-right"]) {
      byId(id).replaceChildren(...recognitionRuns.map((run) => new Option(run.title, run.id)));
      byId(id).addEventListener("change", () => showComparison(recognitionRuns));
    }
    byId("run-right").selectedIndex = 1;
    showComparison(recognitionRuns);
  }
  showExperiment();
}

function showComparison(runs) {
  const selected = ["run-left", "run-right"].map((id) => runs.find((run) => run.id === byId(id).value));
  const [left, right] = selected;
  byId("comparison-state").textContent = left.recognition.holdout_set === right.recognition.holdout_set
    ? "Same held-out crop IDs and annotations" : "Different holdout sets · compare with caution";
  const percent = (value) => value === null ? "Unavailable" : (value * 100).toFixed(1) + "%";
  const grid = byId("run-grid");
  grid.replaceChildren();
  for (const run of selected) {
    const metrics = run.recognition;
    const section = document.createElement("article");
    grid.append(section);
    const make = (tag, text, parent = section) => {
      const element = document.createElement(tag);
      element.textContent = text;
      parent.append(element);
      return element;
    };
    make("h4", run.title + (metrics.synthetic ? " · Synthetic" : ""));
    make("p", `Unknown rejection ${percent(metrics.unknown_rejection)} · support ${metrics.unknown_support}`);
    const table = make("table", "");
    const heading = make("tr", "", make("thead", "", table));
    for (const label of ["Goat", "Support", "Precision", "Coverage", "Detection", "Abstention"]) {
      make("th", label, heading);
    }
    const body = make("tbody", "", table);
    for (const [name, data] of Object.entries(metrics.per_goat)) {
      const row = make("tr", "", body);
      for (const cell of [name, data.support, percent(data.precision), percent(data.coverage),
                         percent(data.detection_recall), percent(data.abstention_rate)]) make("td", cell, row);
    }
    const confusion = make("details", "");
    make("summary", "Confusion counts by expected identity", confusion);
    for (const [actual, guesses] of Object.entries(metrics.confusion)) {
      const nonzero = Object.entries(guesses).filter(([, count]) => count)
        .map(([name, count]) => `${name} ${count}`);
      make("p", `${actual} → ${nonzero.join(", ") || "no samples"}`, confusion);
    }
    const failures = make("details", "");
    make("summary", `Failure examples (${metrics.failure_count} total)`, failures);
    for (const failure of metrics.failures) {
      const row = make("p", `${failure.actual} → ${failure.shown} · `, failures);
      const link = make("a", "Open crop", row);
      link.href = "/api/crops/" + encodeURIComponent(failure.crop_id) + "/image";
    }
  }
}

async function showExperiment() {
  byId("experiment").replaceChildren();
  if (!location.hash.startsWith("#run=")) return;
  try {
    const {data: run} = await get("/api/experiments/" + encodeURIComponent(location.hash.slice(5)));
    append("experiment", "h3", run.title);
    append("experiment", "p", new Date(run.timestamp).toLocaleString());
    for (const value of [run.recipe, run.revision, run.input, run.result, run.decision, run.next]) {
      append("experiment", "p", value);
    }
  } catch {
    append("experiment", "p", "Experiment could not be loaded.");
  }
}

window.addEventListener("hashchange", showExperiment);
loadProject().catch(() => { byId("summary").textContent = "Project record unavailable"; });
refreshReview();
loadQueue();
poll();
render();
