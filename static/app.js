"use strict";

const byId = (id) => document.getElementById(id);
const labels = ["Cosmo", "Nova", "Newton", "Rowan", "Dexter", "Unknown", "Not a goat", "Defer"];
const preview = byId("preview");
const context = preview.getContext("2d");
let review;
let saving = false;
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
      ? `Replay frame ${data.tick} · ${withheld} names withheld during crossing`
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
  try {
    review = (await get("/api/review", {signal: AbortSignal.timeout(2500)})).data;
    describeReview(prefix);
  } catch {
    review = undefined;
    byId("review-status").textContent = "Stale · saved label could not be loaded";
  }
}

async function save(label, action = "label") {
  if (!review || saving) return;
  saving = true;
  byId("review-status").textContent = action === "undo" ? "Undoing last edit…" : `Saving ${label}…`;
  try {
    const result = await get("/api/review", {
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
  }
}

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
  showExperiment();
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
poll();
render();
