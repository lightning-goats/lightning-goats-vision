"use strict";

const byId = (id) => document.getElementById(id);
const labels = ["Cosmo", "Nova", "Newton", "Rowan", "Dexter", "Unknown", "Not a goat", "Defer"];
const preview = byId("preview");
const context = preview.getContext("2d");
let review;
let saving = false;
let selectedCrop = "";
let heldCrops = new Set();
let queueOffset = 0;
let queueRequest = 0;
const reviewPath = () => selectedCrop ? "/api/crops/" + selectedCrop : "/api/review";
let lastFrame = -Infinity;
let disconnected = false;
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
    if (Number.isFinite(lastFrame)) markDisconnected();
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

function markDisconnected() {
  lastFrame = -Infinity;
  disconnected = true;
  reviewRequest++;
  review = undefined;
  byId("review-status").textContent = "Stale · waiting for the Dell to reconnect";
  controls();
}

function streamPreview() {
  const events = new EventSource("/api/events");
  events.onerror = markDisconnected;
  events.onmessage = (event) => {
    const data = JSON.parse(event.data);
    currentTracks = data.tracks;
    lastFrame = performance.now();
    const reasons = [...new Set(currentTracks.map((track) => track.reason).filter(Boolean))];
    byId("preview-status").textContent = data.status === "replay"
      ? `Replay frame ${data.tick} · ${reasons.join(", ") || "all five visible"}`
      : `Simulated ${data.status} · preview cleared`;
    if (disconnected && !saving && !loadingQueue) {
      disconnected = false;
      loadQueue(queueOffset, true);
      loadSummary();
      loadCamera();
    }
  };
}

const filters = ["queue-source", "queue-filter", "queue-identity", "queue-score", "queue-split"];
const splitNames = {train:"Training", validation:"Validation", holdout:"Final holdout", unassigned:"Check assignment"};
const queue = byId("queue-item");
let loadingQueue = false;
let reviewRequest = 0;
let hasNextPage = false;
let imageReady = false;
let segment;
let segmentRequest = 0;
let thumbnailsReady = false;

function controls() {
  const hint = review?.visual_suggestion;
  const panel = byId("visual-suggestion");
  panel.hidden = !hint || !imageReady || disconnected || loadingQueue || saving;
  if (panel.hidden) panel.open = false;
  byId("suggestion-cue").textContent = panel.hidden ? "" : hint.name + " · " + hint.cue;
  const busy = saving || loadingQueue;
  const canEdit = !busy && !disconnected && review && imageReady;
  for (const id of filters) byId(id).disabled = busy;
  queue.disabled = busy || !queue.length;
  byId("queue-next").disabled = busy || !hasNextPage;
  byId("queue-prev").disabled = busy || !queueOffset;
  byId("training-guide").hidden = !byId("training-guide").hasAttribute("href") || byId("queue-split").value !== "train";
  byId("priority-refresh").hidden = byId("queue-filter").value !== "priority";
  byId("priority-refresh").disabled = busy;
  byId("skip").disabled = busy || (queue.length < 2 && !hasNextPage);
  byId("undo").disabled = !canEdit || !review.revision;
  for (const button of byId("labels").children) button.disabled = !canEdit;
  const canBatch = canEdit && thumbnailsReady && segment && segment.total >= 2 && segment.total <= 16;
  byId("batch-save").disabled = !canBatch || segment.mixed || !byId("batch-label").value;
  byId("batch-undo").disabled = !canBatch || !segment.can_undo;
  byId("batch-label").disabled = !canBatch || segment.mixed;
  byId("split").disabled = !canEdit || !segment?.can_split || !thumbnailsReady;
  for (const button of byId("track-members").children) button.disabled = busy;
}

function tileSizedReview(item) {
  const meta = item.provenance;
  if (item.split !== "train" || meta?.origin !== "instar-snapshot" ||
      meta.channel !== 13 || meta.proposal || !Number.isFinite(meta.score) ||
      meta.frame_size?.[0] !== 1280 || meta.frame_size?.[1] !== 720 ||
      meta.box?.length !== 4 || !meta.box.every(Number.isInteger)) return false;
  const [left, top, right, bottom] = meta.box;
  return [0, 426].some(x => [0, 240].some(y =>
    [left - x, top - y, x + 854 - right, y + 480 - bottom]
      .every(delta => delta >= 0 && delta <= 2)));
}

function describeReview(prefix) {
  const timestamp = review.updated ? " · " + new Date(review.updated).toLocaleString() : "";
  byId("review-status").textContent =
    `${prefix} · ${review.label ?? "Unreviewed"} · revision ${review.revision}${timestamp}`;
  const meta = review.provenance;
  byId("history").hidden = !review.history?.length;
  byId("revisions").replaceChildren();
  for (const edit of review.history ?? []) {
    append("revisions", "li", `${edit.label ?? "Unreviewed"} · ${new Date(edit.updated).toLocaleString()}`);
  }
  byId("context").hidden = !review.has_context;
  if (meta) {
    const type = meta.source === "synthetic" ? "Synthetic" : "Recording";
    byId("crop-source").textContent = meta.origin?.startsWith("instar-")
      ? "INSTAR · Channel " + meta.channel + " · Crop " + meta.track : type + " · Track " + meta.track;
    const details = [new Date(meta.captured_utc).toLocaleString()];
    if (review.split) details.push(splitNames[review.split] + " · Denver day " + review.recording_day);
    if (meta.timestamp_basis === "estimated") details.push("Time estimated");
    if (meta.timestamp_basis === "received") details.push("Dell receipt time");
    if (Number.isFinite(meta.score)) details.push(`${meta.category} score ${meta.score.toFixed(2)}`);
    if (tileSizedReview(review)) {
      details.push("This box fills a detector tile. Check the surrounding frame for fence shadows and partial goats before labeling.");
    }
    if (meta.proposal) details.push(meta.proposal);
    if (meta.scene_revision) details.push("Scene revision " + meta.scene_revision +
      " · Box " + meta.scene_number + (meta.scene_assisted ? " · Draft-assisted" : ""));
    if (meta.conditions?.length) details.push(meta.conditions.join(", "));
    byId("crop-time").textContent = details.join(" · ");
    if (meta.context_box && meta.box) {
      const [left, top, right, bottom] = meta.context_box;
      const [x1, y1, x2, y2] = meta.box;
      const target = byId("context-target");
      target.style.left = 100 * (x1 - left) / (right - left) + "%";
      target.style.top = 100 * (y1 - top) / (bottom - top) + "%";
      target.style.width = 100 * (x2 - x1) / (right - left) + "%";
      target.style.height = 100 * (y2 - y1) / (bottom - top) + "%";
      target.hidden = false;
    }
  }
}

async function refreshReview(prefix = "Saved state") {
  const request = ++reviewRequest;
  const path = reviewPath();
  try {
    const {data} = await get(path, {signal: AbortSignal.timeout(3000)});
    if (request !== reviewRequest) return;
    review = data;
    describeReview(prefix);
  } catch {
    if (request !== reviewRequest) return;
    review = undefined;
    byId("review-status").textContent = "Stale · reconnect to check the saved label";
    byId("retry-review").hidden = false;
  } finally {
    controls();
  }
}

function selectCrop() {
  selectedCrop = queue.value;
  showConflict();
  segmentRequest++;
  segment = undefined;
  byId("track").hidden = !selectedCrop;
  byId("track-members").replaceChildren();
  reviewRequest++;
  review = undefined;
  imageReady = false;
  const image = byId("review-image");
  image.hidden = true;
  byId("crop").hidden = true;
  byId("history").hidden = true;
  byId("context").hidden = true;
  byId("context-target").hidden = true;
  byId("context").open = false;
  byId("context-image").removeAttribute("src");
  byId("retry-review").hidden = true;
  byId("crop-time").textContent = "";
  byId("crop-source").textContent = "";
  byId("review-status").textContent = "";
  byId("image-state").hidden = false;
  controls();
  if (!queue.length) {
    byId("image-state").textContent = "No crops match these filters";
    return;
  }
  byId("review-status").textContent = "Loading saved state…";
  byId("image-state").textContent = "Loading crop…";
  if (selectedCrop) {
    const expected = selectedCrop;
    const next = new Image();
    next.src = reviewPath() + "/image";
    next.decode().then(() => {
      if (selectedCrop !== expected) return;
      image.src = next.src;
      image.hidden = false;
      imageReady = true;
      byId("image-state").hidden = true;
      controls();
    }).catch(() => {
      if (selectedCrop !== expected) return;
      byId("image-state").textContent = "Image unavailable";
      byId("retry-review").hidden = false;
    });
  } else {
    imageReady = true;
    byId("crop-source").textContent = "Synthetic replay fixture · Track 1";
    byId("crop").hidden = false;
    byId("image-state").hidden = true;
  }
  refreshReview();
  if (selectedCrop && byId("track").open) loadSegment();
}

function optionTitle(item) {
  const meta = item.provenance;
  const source = meta.source === "synthetic" ? "Synthetic" : "Recording";
  const time = new Date(meta.captured_utc).toLocaleString();
  if (item.priority) {
    const p = item.priority;
    const history = p.reviewed_here ? ` · ${p.reviewed_here} reviewed in this still` : "";
    return `${p.day} · ${p.day_receipts} stills reviewed that day${history} · ${p.third} · ${time} · ${item.label ?? "Unreviewed"}`;
  }
  if (meta.origin?.startsWith("instar-")) return `INSTAR · ${time} · Crop ${meta.track} · ${item.label ?? "Unreviewed"}`;
  return `${source} · ${time} · Track ${meta.track} · ${item.label ?? "Unreviewed"}`;
}

function queryForPage(offset) {
  const query = new URLSearchParams({offset});
  for (const id of filters) {
    const value = byId(id).value;
    if (value) query.set(id === "queue-filter" ? "status" : id.slice(6), value);
  }
  return "/api/crops?" + query;
}

async function loadQueue(offset = 0, preserve = false) {
  if (saving) return;
  loadingQueue = true;
  controls();
  const request = ++queueRequest;
  try {
    const {data} = await get(queryForPage(offset), {signal: AbortSignal.timeout(3500)});
    if (request !== queueRequest) return;
    queueOffset = offset;
    hasNextPage = data.length === 50;
    const options = data.map((item) => new Option(optionTitle(item), item.id));
    if (!offset && filters.every((id) => !byId(id).value)) {
      options.push(new Option("Synthetic replay fixture", ""));
    }
    queue.replaceChildren(...options);
    if (preserve && selectedCrop && !options.some(option => option.value === selectedCrop)) {
      // An edit can move a crop out of the current filter or onto another page.
      queue.add(new Option("Previous selection · outside current list", selectedCrop));
    }
    if (preserve && [...queue.options].some(option => option.value === selectedCrop)) queue.value = selectedCrop;
    byId("queue-status").textContent = data.length
      ? `Crops ${offset + 1}–${offset + data.length}`
      : "No imported crops on this page";
    if (byId("queue-filter").value === "priority") {
      byId("queue-status").textContent += " · Training stills only. Fresh crops from unseen stills come first. Similar boxes less than an hour apart may appear later. Refresh priorities after edits.";
    }
    if (byId("queue-split").value === "holdout") {
      byId("queue-status").textContent += " · Final holdout. Label independently. Keep these images out of model selection.";
    }
    selectCrop();
  } catch {
    if (request !== queueRequest) return;
    review = undefined;
    byId("queue-status").textContent = "Crop queue unavailable · stale";
    byId("retry-review").hidden = false;
  } finally {
    if (request === queueRequest) loadingQueue = false;
    controls();
  }
}

async function save(label, action = "label") {
  if (disconnected || !review || !imageReady || saving || loadingQueue) return;
  saving = true;
  controls();
  byId("review-status").textContent = action === "undo" ? "Undoing last edit…" : `Saving ${label}…`;
  try {
    const result = await get(reviewPath(), {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, label, revision: review.revision}),
      signal: AbortSignal.timeout(3000),
    });
    if (selectedCrop) queue.selectedOptions[0].textContent = optionTitle(result.data);
    await refreshReview(result.conflict ? "Conflict · latest saved revision" : "Saved");
    if (selectedCrop && byId("track").open) loadSegment();
    loadSummary();
  } catch {
    await refreshReview("Save unconfirmed · check the current label before retrying");
  } finally {
    saving = false;
    controls();
  }
}

async function loadSegment(message = "") {
  const seq = ++segmentRequest;
  const strip = byId("track-members");
  const status = byId("track-state");
  status.textContent = "Loading track…";
  strip.replaceChildren();
  byId("batch-label").value = "";
  thumbnailsReady = false;
  segment = undefined;
  controls();
  try {
    const {data} = await get(reviewPath() + "/segment", {signal: AbortSignal.timeout(3000)});
    if (seq !== segmentRequest) return;
    segment = data;
    const images = [];
    for (const member of data.members) {
      const button = document.createElement("button");
      button.setAttribute("aria-pressed", String(member.id === selectedCrop));
      const image = new Image();
      image.src = "/api/crops/" + member.id + "/image";
      image.alt = "";
      images.push(image.decode());
      button.append(image, new Date(member.captured).toLocaleTimeString(), document.createElement("br"),
                    member.label ?? "Unreviewed");
      button.addEventListener("click", () => {
        if (saving || loadingQueue) return;
        if (![...queue.options].some((option) => option.value === member.id)) {
          queue.add(new Option("Track member outside filter", member.id));
        }
        queue.value = member.id;
        selectCrop();
      });
      strip.append(button);
    }
    await Promise.all(images);
    if (seq !== segmentRequest) return;
    thumbnailsReady = true;
    const guidance = data.total > 16 ? "Split into groups of 16 or fewer."
      : data.mixed ? "Mixed labels. Split before applying one identity."
      : data.total > 1 ? "Apply a label only if all images show the same animal." : "Single crop.";
    status.textContent = [message, `${data.total} in segment.`, guidance].filter(Boolean).join(" ");
  } catch {
    if (seq === segmentRequest) status.textContent = "Track unavailable. Reopen to retry.";
  } finally {
    controls();
  }
}

async function changeSegment(action) {
  if (disconnected || !segment || saving || loadingQueue || !thumbnailsReady) return;
  saving = true;
  controls();
  byId("track-state").textContent = "Saving segment…";
  try {
    const result = await get(reviewPath() + "/segment", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, version: segment.version, label: byId("batch-label").value}),
      signal: AbortSignal.timeout(4500),
    });
    const message = result.conflict ? "Conflict · segment changed. Check the latest labels."
      : action === "split" ? "Track split." : "Segment saved.";
    const revisions = new Map(result.data.members.map((member) => [member.id, member.label]));
    for (const option of queue.options) {
      if (revisions.has(option.value)) {
        const title = option.textContent.split(" · ").slice(0, 3);
        option.textContent = [...title, revisions.get(option.value) ?? "Unreviewed"].join(" · ");
      }
    }
    await Promise.all([refreshReview(message), loadSegment(message), loadSummary()]);
  } catch {
    await Promise.all([refreshReview("Segment save unconfirmed"), loadSegment("Check saved labels before retrying.")]);
  } finally {
    saving = false;
    controls();
  }
}

function showConflict() {
  const notice = byId("duplicate-alert");
  const pair = review?.confirmed_pair;
  if (pair && pair.ids.includes(selectedCrop) && !heldCrops.has(selectedCrop)) {
    notice.hidden = false;
    notice.textContent = pair.chosen === selectedCrop ? "Selected for export over another view. " : "Duplicate view excluded from export. ";
    notice.append(undoPair(pair));
    return;
  }
  notice.hidden = !heldCrops.has(selectedCrop);
  if (!notice.hidden) {
    notice.textContent = "Conflicting identity claims on this frame. Affected crops are excluded until reviewed. ";
    const link = document.createElement("a");
    link.href = "#dataset";
    link.textContent = "Compare crops";
    notice.append(link);
  }
}

function openForReview(id) {
  if (saving || loadingQueue || disconnected) return;
  if (![...queue.options].some(item => item.value === id)) {
    queue.add(new Option("Selected crop · outside current list", id));
  }
  queue.value = id;
  selectCrop();
  location.hash = "review";
  byId("review").scrollIntoView();
}

async function savePair(group,chosen) {
  if (saving || loadingQueue || disconnected) return;
  saving = true;
  controls();
  const message = byId("pair-result");
  message.textContent = "Saving duplicate decision…";
  try {
    const result = await get("/api/duplicate",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({ids:group.ids,version:group.version,chosen}),signal:AbortSignal.timeout(4000)
    });
    message.textContent = result.conflict ? "The reviews changed. Check both crops again." :
      chosen ? "One view selected. Both crop histories preserved." : "Decision undone. Both crops held for review.";
  } catch {
    message.textContent = "Save unconfirmed. Check the latest pair before retrying.";
  } finally {
    await loadSummary();
    if (group.ids.includes(selectedCrop)) await refreshReview("Latest saved review");
    saving = false;
    controls();
  }
}

function undoPair(group) {
  const button = document.createElement("button");
  button.textContent = "Undo duplicate decision";
  button.onclick = () => savePair(group,null);
  return button;
}

function showConflicts(data) {
  const panel = byId("conflicts");
  heldCrops = new Set((data.conflicts ?? []).flatMap(item => item.ids));
  const confirmed = data.confirmed_pairs || [];
  panel.hidden = !data.held && !confirmed.length;
  panel.replaceChildren();
  showConflict();
  if (data.held) {
    append("conflicts", "strong", data.held + " crops excluded due to conflicting same-frame reviews");
    append("conflicts", "p", "Check each target and its context. Correct the name or choose Defer if uncertain.");
  }
  for (const group of [...data.conflicts,...confirmed]) {
    append("conflicts", "p", group.label + " · " + new Date(group.captured_utc).toLocaleString());
    group.ids.slice(0, 6).forEach((id, i) => {
      const button = document.createElement("button");
      const image = new Image();
      image.loading = "lazy";
      image.alt = "";
      image.src = "/api/crops/" + id + "/image";
      button.append(image, "Review " + (i + 1) + (group.chosen===id ? " · selected" : ""));
      button.addEventListener("click", () => openForReview(id));
      panel.append(button);
    });
    if (group.chosen) panel.append(undoPair(group));
    else if (group.version) {
      const choice = document.createElement("select");
      choice.setAttribute("aria-label",group.label + " duplicate selection");
      choice.add(new Option("Same goat? Choose one view…",""));
      group.ids.forEach((id,i)=>choice.add(new Option("Use crop " + (i+1),id)));
      const confirm = document.createElement("button");
      confirm.textContent = "Confirm same goat";
      confirm.disabled = true;
      choice.onchange = () => { confirm.disabled = !choice.value; };
      confirm.onclick = () => { if (choice.value) savePair(group,choice.value); };
      panel.append(document.createElement("br"),choice,confirm);
    }
  }
}

function overlapSummary(row) {
  if (!Number.isInteger(row.overlap_targets)) return "";
  const ratio = (n,d) => d ? n + "/" + d : "untested";
  return " · marked goats overlapping another at ≥10% IoU " + ratio(row.overlap_hits,row.overlap_targets) +
    " · remaining goats " + ratio(row.hits-row.overlap_hits,row.targets-row.overlap_targets) +
    " · " + row.disjoint_predictions + " predictions clear of all marked goats";
}

function trackerSummary(row) {
  if (!Number.isInteger(row.clear_hits)) return "";
  return " · " + row.blocked_boxes + " predictions blocked by overlap or capacity" +
    " · " + row.over_capacity + " frames over capacity · at most " + row.clear_hits +
    (row.clear_hits===1 ? " match" : " matches") + " before motion and identity checks";
}

function showSceneAudit(audit) {
  byId("scene-results").replaceChildren();
  byId("scene-audit").textContent = !audit ? "Scene results unavailable" : !audit.scored
    ? "No scored scenes yet. A saved whole-scene review, assigned training day and session, and saved predictions are required."
    : audit.scored + " operator-reviewed training scenes · " + audit.assisted + " draft-assisted · one match per goat at 50% IoU · unmatched boxes include partial detections.";
  if (audit?.missing_boxes) byId("scene-audit").textContent += " Skipped " + audit.missing_boxes + " scenes with incomplete detection records."
  for (const row of audit?.runs || []) {
    const pair = row.paired_baseline;
    const item = append("scene-results", "li",
      row.detector.slice(0, 8) + " · channel " + row.channel + " · " + row.backend +
      " · cutoff " + row.threshold.toFixed(2) + " · " + row.frames + " scenes · " +
      row.hits + " of " + row.targets + " goats matched · " + row.misses + " missed · " +
      row.unmatched + " unmatched boxes · " + row.possible_merges + " possible merges");
    item.append(row.empty ? " · " + row.empty_detections + " boxes on " + row.empty + " empty scenes"
                          : " · no empty scenes tested");
    item.append(overlapSummary(row),trackerSummary(row));
    if (row.views) {
      const v = row.views;
      const line = document.createElement("p");
      line.textContent = "Five-view replay · " + v.frames + (v.frames===1 ? " usable scene · " : " usable scenes · ") + v.rejected + " rejected";
      if (v.frames) line.textContent += " · full frame " + v.full_hits + "/" + v.targets +
        " matches · with tiles " + v.tiled_hits + "/" + v.targets +
        " · " + v.gained + " gained, " + v.lost + " lost · unmatched " +
        v.full_unmatched + " → " + v.tiled_unmatched +
        ". On tracker-eligible boxes, another view flagged " + v.warned_possible + " of " +
        v.possible + " possible merges and " + (v.warned-v.warned_possible) +
        " other boxes. Withholding flagged boxes would change eligible matches from " +
        v.clear_hits + " to " + v.guarded_hits + ".";
      item.append(line);
    }
    if (pair) item.append(" · same scenes at " + pair.threshold.toFixed(2) +
      " had " + pair.hits + " matches and " + pair.unmatched + " unmatched boxes");
    if (Number.isInteger(pair?.clear_hits)) item.append(" · at most " + pair.clear_hits +
      (pair.clear_hits===1 ? " match" : " matches") + " after the same tracker checks");
    if (row.linked) {
      const details = document.createElement("details");
      details.className = "linked-targets";
      const summary = document.createElement("summary");
      const animals = Object.entries(row.linked.goats);
      const linked = animals.reduce((sum,[,c]) => sum + c.targets, 0);
      summary.textContent = "Detection by goat · " + linked + " of " + row.targets + " marked animals linked to identity reviews";
      const note = document.createElement("p");
      note.textContent = "Training observations only. Detected animals are more likely to have reviewed crops. " +
        "The counts measure detections in this subset. Recognition remains untested. Up to five missed crops per goat are available below.";
      details.append(summary,note);
      const bound = row.linked;
      if (linked && Number.isInteger(bound.minimum_extra)) {
        const limit = document.createElement("p");
        limit.textContent = "With perfect names and no tracking, at most " + bound.joint_max +
          "/" + linked + " linked observations could use a distinct detection. " +
          "Reaching 70% for each goat represented here needs " + bound.required +
          " matches and at least " + bound.minimum_extra + " additional detections. " +
          "Keeping current matches, recovering every small miss would leave " + bound.after_small +
          " more matches needed. Recovering only larger misses would leave " + bound.after_larger + ".";
        details.append(limit);
        if (Number.isInteger(bound.clear_joint_max)) {
          const clear = document.createElement("p");
          clear.textContent = "After blocking overlapping predictions and frames over capacity, at most " +
            bound.clear_joint_max + "/" + linked + " linked animals could use distinct detections. " +
            "Individual limits below can compete for the same box.";
          details.append(clear);
        }
      }
      for (const [name,c] of animals) {
        const line = document.createElement("div");
        line.textContent = name + (c.targets ? " · " + c.hits + "/" + c.targets + " matched " : " · no linked reviews");
        if (c.targets && Number.isInteger(c.clear_eligible))
          line.append(" · at most " + c.clear_eligible + " after tracker checks");
        if (c.targets && Number.isInteger(c.required)) {
          line.append(" · need " + c.required + " for 70% · missed " + c.small_misses +
            " small and " + c.larger_misses + " larger ");
        }
        c.missed.forEach((id,index) => {
          const button = document.createElement("button");
          button.textContent = "Inspect miss " + (index+1);
          button.setAttribute("aria-label",name + " · missed crop " + (index+1));
          button.onclick = () => openForReview(id);
          line.append(button);
        });
        details.append(line);
      }
      item.append(details);
    }
    if (row.coverage) {
      const details = document.createElement("details");
      const title = document.createElement("summary");
      title.textContent = "Matches by position and size · " + row.sized_frames + " scenes with dimensions";
      details.append(title);
      for (const [key, label] of Object.entries({left:"Left", middle:"Middle", right:"Right",
          upper:"Top third", lower:"Below top third", small:"Under 1% of frame", larger:"1% or more"})) {
        const c = row.coverage[key];
        const line = document.createElement("div");
        line.textContent = label + (c.targets ? " · " + c.hits + "/" + c.targets +
          " matched in " + c.frames + " scenes" : " · no marked goats");
        if (c.disjoint !== undefined && c.targets > c.hits)
          line.append(" · " + c.disjoint + " misses without any overlap · " +
            c.near + " at 30% to under 50% IoU · " + c.competing + " competing for a matched box");
        details.append(line);
      }
      item.append(details);
    }
  }
}

function showCoverage(report) {
  byId("coverage-map").hidden = !report;
  byId("coverage-rows").replaceChildren();
  const results = byId("appearance-results");
  results.replaceChildren();
  byId("appearance-audit").hidden = !report?.appearance?.length || report.newer_reviews;
  if (!report) return;
  byId("coverage-note").textContent = "Training export " + report.version + " · " +
    report.samples + " named camera crops · " + report.sessions + " receipts · days " + report.days +
    (report.newer_reviews ? " · Training inputs changed or could not be verified. Refresh the export." : "");
  for (const entry of report.rows) {
    const row = append("coverage-rows", "tr", "");
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = entry.name;
    row.append(name);
    for (const count of entry.thirds) {
      const cell = row.insertCell();
      cell.textContent = count;
      if (!count) cell.className = "missing";
    }
    row.insertCell().textContent = entry.hours.map(h => String(h).padStart(2,"0")).join(", ") || "None";
  }
  if (report.newer_reviews) return;
  const titles = {near:"Same day, under one hour",apart:"Same day, at least one hour",different_days:"Different days"};
  for (const group of report.appearance || []) {
    const heading = document.createElement("h4");
    heading.textContent = titles[group.band];
    results.append(heading);
    if (!group.overall.comparisons) {
      heading.append(" · No eligible comparisons");
      continue;
    }
    const table = document.createElement("table");
    table.className = "motion-table";
    const header = table.createTHead().insertRow();
    for (const label of ["Goat","Comparisons","8 × 8 RGB","Mean color","Position"]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      header.append(cell);
    }
    const body = table.createTBody();
    for (const entry of [group.overall,...group.animals]) {
      const row = body.insertRow();
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = entry.name || "All";
      row.append(name);
      row.insertCell().textContent = entry.comparisons;
      for (const value of entry.scores)
        row.insertCell().textContent = value === null ? "Untested" : (100*value).toFixed(1)+"%";
    }
    results.append(table);
  }
}

function showDetectorValidation(report) {
  byId("validation-comparison").replaceChildren();
  byId("validation-note").textContent = report ?
    "Latest off-air comparison · " + new Date(report.updated).toLocaleString() +
    " · The candidate has not been activated." : "No verified paired validation available.";
  if (!report) return;
  for (const [key,title] of [["full","Full frame"],["tiled","Full frame plus four tiles"]]) {
    const row = report[key];
    append("validation-comparison","li",title + " · " + row.baseline.frames + " frames · " +
      row.gained + " newly matched · " + row.lost + " lost · " + row.neither + " missed by both");
    for (const [side,label] of [["baseline","Original"],["candidate","Candidate"]]) {
      const v = row[side];
      const ratio = (a,b) => b ? a + "/" + b : "untested";
      append("validation-comparison","li",label + " · all " + ratio(v.hits,v.targets) +
        " · small " + ratio(v.small_hits,v.small) + " · larger " + ratio(v.larger_hits,v.larger) +
        " · groups of 3+ " + ratio(v.group_hits,v.group_targets) +
        " · empty frames flagged " + ratio(v.empty_flagged,v.empty) +
        " · " + v.unmatched + " unmatched boxes · " + v.possible_merges + " possible merges" +
        overlapSummary(v) + trackerSummary(v));
    }
  }
}

function showSplits(data) {
  const body = byId("split-rows");
  body.replaceChildren();
  byId("split-support").hidden = !data?.splits;
  if (!data?.splits) return;
  function row(label, value) {
    const tr = body.insertRow();
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = label;
    tr.append(th);
    for (const key of Object.keys(splitNames)) tr.insertCell().textContent = value(data.splits[key]);
  }
  for (const name of Object.keys(data.goats)) row(name, item => item.named[name]);
  row("Unknown", item => item.unknown);
  row("Not a goat", item => item.negative);
  row("Pending", item => item.pending);
}

let supportRequest = 0;
async function loadSceneSupport() {
  const request = ++supportRequest;
  if (!byId("detector-validation").open) return;
  const list = byId("scene-support");
  list.textContent = "Checking retained scenes…";
  try {
    const {data} = await get("/api/detector-support", {signal: AbortSignal.timeout(3000)});
    if (request !== supportRequest) return;
    list.replaceChildren();
    for (const [key, name] of [["train","Training"], ["validation","Validation"]]) {
      const row = data[key];
      const line = append("scene-support", "li", name + " · " + row.frames + " scenes · " +
        row.days + " recording " + (row.days === 1 ? "day" : "days") + " · " +
        row.targets + " goat boxes · " + row.empty + " confirmed empty");
      if (row.unavailable) line.append(" · unavailable images excluded (" + row.unavailable + ")");
      if (row.omissions) line.append(" · fitting blocked by possible omissions (" + row.omissions + ")");
      if (!row.targets) line.append(" · fitting needs reviewed goat boxes");
      if (key === "train" && row.frames > 256) line.append(" · exceeds the 256 scene training limit");
    }
  } catch {
    if (request === supportRequest) list.textContent = "Scene counts unavailable. Check recording roles and retention.";
  }
}
byId("detector-validation").addEventListener("toggle", loadSceneSupport);

async function loadSummary() {
  loadSceneSupport();
  try {
    const {data} = await get("/api/dataset", {signal: AbortSignal.timeout(3000)});
    showConflicts(data);
    showSplits(data);
    showDetectorValidation(data.detector_validation);
    showSceneAudit(data.scenes);
    showCoverage(data.shortcuts);
    const jobs = data.training && Object.entries(data.training)
      .filter(([, count]) => count > 0).map(([state, count]) => count + " " + state);
    byId("training-status").textContent = jobs
      ? "Dell training jobs · " + (jobs.join(" · ") || "No jobs submitted")
      : "Training status unavailable";
    byId("dataset-status").textContent = `${data.pending} pending of ${data.recorded} recorded crops · ${data.duplicates || 0} duplicate views excluded · ${data.synthetic} synthetic crops excluded`;
    const masked = data.masked_review;
    if (masked) {
      byId("dataset-status").append(document.createElement("br"),
        `Hidden assistant suggestions · ${masked.agreed} agreed · ${masked.disagreed} disagreed · ${masked.withheld} withheld · ${masked.pending} awaiting review · ${masked.excluded} excluded · ${masked.expired} expired`);
    }
    byId("progress").replaceChildren();
    for (const [name, counts] of Object.entries(data.goats)) {
      const item = append("progress", "div", "");
      const title = document.createElement("strong");
      title.textContent = name;
      const meter = document.createElement("progress");
      meter.max = data.initial_target;
      meter.value = counts.verified;
      meter.setAttribute("aria-label", name + " verified examples");
      const info = document.createElement("small");
      info.textContent = counts.verified + " / " + data.initial_target + " · " + counts.days + " days";
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Coverage gaps";
      details.append(summary, counts.missing_conditions.join(", ") || "All conditions tagged");
      item.append(title, meter, info, details);
    }
    const mib = (value) => (value / 2**20).toFixed(1);
    const gib = (value) => (value / 2**30).toFixed(1);
    byId("storage").textContent = `Images use ${mib(data.used_bytes)} / ${mib(data.quota_bytes)} MiB · ${gib(data.free_bytes)} GiB free · ${gib(data.reserve_bytes)} GiB reserved`;
  } catch {
    showSplits(null);
    showDetectorValidation(null);
    showSceneAudit(null);
    showCoverage(null);
    byId("dataset-status").textContent = "Stale · dataset counts unavailable";
    byId("training-status").textContent = "Stale · training status unavailable";
  }
}

function showObservation(data) {
  const state = byId("budget-state");
  const host = byId("budget-host");
  host.textContent = "";
  byId("budget-pairs").replaceChildren();
  if (!data.observed) {
    state.textContent = "Recording · " + data.state;
    return;
  }
  const counts = row => ["rendering_lag","encoding_lag","network_drops"].map(key => {
    const v = row.metrics[key];
    return v.count + "/" + v.total;
  }).join(" · ");
  const thermal = row => row.throttle_intervals === null ? "unavailable" :
    row.throttle_intervals + "/" + row.intervals;
  const total = data.observed;
  state.textContent = (data.state==="recent" ? "Recent samples" : "Historical samples") +
    " · " + new Date(data.start).toLocaleString() + " to " + new Date(data.end).toLocaleString() +
    " · " + total.duration_s.toFixed(1) + " seconds · rendering lag, encoding lag and network drops in order · " +
    counts(total);
  host.textContent = "Peak CPU " + total.peak_cpu_c + " °C · peak GPU " + total.peak_gpu_c +
    " °C · minimum free GPU memory " + total.min_free_mib + " MiB · CPU throttle counters rose in " +
    thermal(total) + " intervals · " + data.activations.snapshots + " capture starts observed · " +
    data.activations["review-import"] + " import starts observed · " + data.pairs.length + " matched pairs";
  if (Number.isInteger(total.longest_rise)) host.textContent +=
    " · longest run of increases " + total.longest_rise + " consecutive intervals";
  if (Number.isInteger(total.longest_idle_rise)) host.textContent +=
    " · longest with both workers sampled inactive " + total.longest_idle_rise + " intervals";
  for (const group of data.stages || []) {
    const label = group.stage==="snapshots" ? "Capture" : "CUDA import";
    append("budget-pairs","li",label + " · " + group.pairs +
      (group.pairs===1 ? " confirmed pair" : " confirmed pairs") + " · combined idle " +
      group.before.duration_s.toFixed(1) + " s · " + counts(group.before) + " · combined worker windows " +
      group.during.duration_s.toFixed(1) + " s · " + counts(group.during) +
      " · pairs over lag limit " + group.lag_exceeded + " · throttle intervals " +
      thermal(group.before) + " → " + thermal(group.during) +
      " · largest sampled decrease in free GPU memory " + group.max_free_drop_mib +
      " MiB across the host");
  }
  for (const pair of data.pairs.slice().reverse()) {
    const pp = key => pair.change_pp[key].toFixed(3);
    const receipt = pair.stage==="snapshots";
    const status = pair.corroborated ? (receipt ? "camera receipt found" : "CUDA result found") :
      "completion unconfirmed";
    append("budget-pairs","li",(receipt ? "Capture" : "Import") + " · " + status +
      " · " + new Date(pair.start).toLocaleTimeString() + " · idle " + pair.before.duration_s.toFixed(1) +
      " s · " + counts(pair.before) + " · worker window " + pair.during.duration_s.toFixed(1) +
      " s · " + counts(pair.during) + " · rendering and encoding lag change " +
      pp("rendering_lag") + " and " + pp("encoding_lag") + " percentage points · " +
      (pair.lag_target_met ? "within 0.1 point lag limit" : "lag limit exceeded") +
      " · throttle intervals " + thermal(pair.before) + " → " + thermal(pair.during));
  }
}

async function loadObservation() {
  if (document.hidden) return;
  try {
    showObservation((await get("/api/observation", {signal: AbortSignal.timeout(4000)})).data);
  } catch {
    showObservation({state:"unavailable"});
  }
}

let throttleCount;
async function loadBroadcast() {
  const notice = byId("obs-measurement");
  const list = byId("obs-counters");
  try {
    const {data} = await get("/api/broadcast", {signal: AbortSignal.timeout(2500)});
    list.replaceChildren();
    const stamp = data.updated ? " · " + new Date(data.updated).toLocaleTimeString() : "";
    if (data.state !== "streaming") {
      notice.textContent = "OBS counters · " + data.state + stamp;
      return;
    }
    notice.textContent = `Streaming · ${data.fps.toFixed(2)} fps · ${data.render_ms.toFixed(2)} ms average render time · last ${data.duration_s.toFixed(1)} s` + stamp;
    for (const [key, title] of [["rendering_lag", "Rendering lag"], ["encoding_lag", "Encoding lag"],
                                ["network_drops", "Network drops"]]) {
      const value = data.metrics[key];
      append("obs-counters", "li", `${title} · ${value.count} / ${value.total} frames · ${(100 * value.count / value.total).toFixed(3)}%`);
    }
  } catch {
    list.replaceChildren();
    notice.textContent = "Stale · OBS counters unavailable";
  }
}

let shadowRequest = 0;
let shadowExpiry;
function showShadow(data, started) {
  const node = byId("shadow-state");
  clearTimeout(shadowExpiry);
  const lines = ["Private video trial", data.mode, data.reason, data.samples != null &&
    data.samples + " completed passes", data.target_hz && "requested " + data.target_hz + " Hz",
    "No public labels"].filter(Boolean);
  node.textContent = lines.join(" · ");
  const elapsed = performance.now() - started;
  const age = data.frame_age_ms;
  if (!["sampling", "reduced rate", "capture paused"].includes(data.mode) ||
      !Number.isInteger(data.proposals) || data.proposals < 0 ||
      !Number.isInteger(age) || age < 0 || !(elapsed >= 0 && age + elapsed < 650)) return;
  const detail = document.createElement("span");
  detail.textContent = " · " + data.proposals + " boxes at last sample (" + age +
    " ms after decode when checked)";
  node.append(detail);
  shadowExpiry = setTimeout(() => detail.remove(), 650 - age - elapsed);
}

async function loadShadow() {
  const request = ++shadowRequest;
  const started = performance.now();
  if (document.hidden) {
    showShadow({mode:"hidden"}, started);
    return;
  }
  try {
    const {data} = await get("/api/shadow", {signal: AbortSignal.timeout(1600)});
    if (request === shadowRequest && !document.hidden) showShadow(data, started);
  } catch {
    if (request === shadowRequest) showShadow({mode:"status unavailable"}, started);
  }
}
loadShadow();
setInterval(loadShadow, 2000);
document.addEventListener("visibilitychange", loadShadow);

async function loadCamera() {
  const status = byId("camera-status");
  const storage = byId("camera-storage");
  const still = byId("camera-still");
  const image = byId("camera-image");
  storage.textContent = "";
  try {
    const {data} = await get("/api/camera", {signal: AbortSignal.timeout(2500)});
    const inference = data.inference;
    byId("obs-status").textContent = [
      data.obs?.running ? "OBS process running" : "OBS process not detected",
      data.obs?.output && "Last output marker · " + data.obs.output,
      data.obs?.event_time && data.obs.event_time + " Dell time",
      data.obs?.reconnects != null && data.obs.reconnects + " reconnect attempts logged",
    ].filter(Boolean).join(" · ");
    byId("inference-state").textContent = [
      "Saved image detection · CUDA default", inference?.stale && "Stale",
      inference?.state ?? "awaiting status",
      inference?.cuda_convolutions && `${inference.cuda_convolutions} CUDA convolutions verified on first pass`,
      inference?.proposals != null && `${inference.proposals} proposals, ${inference.inserted} newly queued`,
      inference?.forward_ms != null && `${inference.forward_ms} ms across five model passes`,
      inference?.inference_ms && `${inference.inference_ms} ms including preparation and guard waits`,
      inference?.sampled_vram_mib != null && `${inference.sampled_vram_mib} MiB sampled VRAM increase`,
      inference?.updated && new Date(inference.updated).toLocaleString(),
    ].filter(Boolean).join(" · ");
    byId("control-state").textContent = (
      data.collection === "collection" ? "Collection permitted · check latest receipt below" :
      data.collection === "disabled" ? "Vision disabled · saved images only" : "Control state unavailable"
    ) + (data.control_updated ? " · " + new Date(data.control_updated).toLocaleString() : "");
    byId("cpu-status").textContent = data.cpu
      ? `Dell CPU package ${data.cpu.cpu_c} °C · sampled ${new Date().toLocaleTimeString()}`
      : "CPU temperature unavailable";
    if (data.cpu?.throttle_total != null && throttleCount != null) {
      byId("cpu-status").textContent += data.cpu.throttle_total > throttleCount
        ? " · Throttling recorded since last reading" : " · No new throttle counts since last reading";
    }
    throttleCount = data.cpu?.throttle_total;
    still.hidden = data.state !== "received" || !data.preview;
    if (still.hidden) {
      image.removeAttribute("src");
      still.open = false;
    } else if (image.dataset.version !== data.preview) {
      image.dataset.version = data.preview;
      image.removeAttribute("src");
      if (still.open) image.src = "/api/camera/preview";
    }
    if (data.quota_bytes) {
      const used = (data.used_bytes / 2**20).toFixed(1);
      storage.textContent = `${data.snapshot_count} snapshots · ${used} / ${data.quota_bytes / 2**20} MiB · ${data.days}-day retention`;
      if (data.expired_crops || data.expired_snapshots) {
        storage.textContent += ` · Last pass expired ${data.expired_snapshots || 0} originals and ${data.expired_crops || 0} unattended crops`;
      }
      if (data.reviewed_count != null) {
        const detail = document.createElement("div");
        detail.textContent = [
          `Last cleanup · ${data.reviewed_count} reviewed originals (${(data.reviewed_bytes / 2**20).toFixed(2)} MiB)`,
          data.extended_cap && `${data.extended_count} kept up to ${data.reviewed_days} days within ${data.extended_cap / 2**20} MiB`,
          data.earliest_expiry && "First expiry " + new Date(data.earliest_expiry * 1000).toLocaleString(),
          data.reviewed_soon && `${data.reviewed_soon} expire within 48 hours`,
          data.reviewed_overflow && `${data.reviewed_overflow} exceed the extended budget`,
          "Labels survive image expiry",
        ].filter(Boolean).join(" · ");
        storage.append(detail);
      }
    }
    if (!data.received_utc) {
      status.textContent = ["Capture " + data.state, data.reason,
        data.updated && new Date(data.updated).toLocaleString()].filter(Boolean).join(" · ");
      return;
    }
    const date = new Date(data.received_utc).toLocaleString();
    const prefix = data.state === "stale" ? "Stale · " : "";
    status.textContent = prefix + `Channel ${data.channel} · ${data.width} × ${data.height} · ${data.elapsed_ms} ms · received ${date}`;
  } catch {
    still.hidden = true;
    still.open = false;
    image.removeAttribute("src");
    byId("control-state").textContent = "Stale · control state unavailable";
    byId("inference-state").textContent = "Stale · inference state unavailable";
    byId("cpu-status").textContent = "CPU reading stale";
    byId("obs-status").textContent = "OBS state unavailable";
    status.textContent = "Stale · capture status unavailable";
  }
}

byId("camera-still").addEventListener("toggle", () => {
  const image = byId("camera-image");
  if (byId("camera-still").open && !image.hasAttribute("src")) image.src = "/api/camera/preview";
});

for (const id of filters) byId(id).addEventListener("change", () => loadQueue());
function priorityQueue() {
  if (saving || loadingQueue) return;
  for (const id of filters) byId(id).value = "";
  byId("queue-split").value = "train";
  byId("queue-filter").value = "priority";
  loadQueue();
}
byId("priority-refresh").onclick = () => loadQueue();
byId("priority").onclick = () => {
  if (location.hash === "#priority") priorityQueue();
};
window.addEventListener("hashchange", () => {
  if (location.hash === "#priority") priorityQueue();
});
byId("queue-prev").addEventListener("click", () => loadQueue(Math.max(0, queueOffset - 50)));
byId("queue-next").addEventListener("click", () => loadQueue(queueOffset + 50));
queue.addEventListener("change", selectCrop);
byId("context").addEventListener("toggle", () => {
  if (byId("context").open && review?.has_context) byId("context-image").src = reviewPath() + "/context";
});
byId("track").addEventListener("toggle", () => {
  if (byId("track").open && selectedCrop && !saving) loadSegment();
});
byId("batch-label").addEventListener("change", controls);
byId("batch-save").addEventListener("click", () => changeSegment("label"));
byId("batch-undo").addEventListener("click", () => changeSegment("undo"));
byId("split").addEventListener("click", () => changeSegment("split"));
byId("skip").addEventListener("click", () => {
  if (hasNextPage && queue.selectedIndex === queue.length - 1) return loadQueue(queueOffset + 50);
  queue.selectedIndex = (queue.selectedIndex + 1) % queue.length;
  selectCrop();
});
labels.forEach((label, index) => {
  byId("queue-identity").add(new Option(label, label));
  byId("batch-label").add(new Option(label, label));
  const button = document.createElement("button");
  button.textContent = `${index + 1} · ${label}`;
  button.addEventListener("click", () => save(label));
  byId("labels").append(button);
});
byId("undo").addEventListener("click", () => save(null, "undo"));
byId("retry-review").addEventListener("click", () => loadQueue(queueOffset, true));
document.addEventListener("keydown", (event) => {
  if (event.repeat || event.ctrlKey || event.altKey || event.metaKey || event.target.matches("select,input,textarea")) return;
  if (event.target.closest("#stills")) return;
  const pane = byId("review").getBoundingClientRect();
  if (pane.bottom < 0 || pane.top > window.innerHeight) return;
  const label = labels[Number(event.key) - 1];
  if (label) save(label);
  if (event.key === "ArrowRight") byId("skip").click();
});
window.addEventListener("offline", markDisconnected);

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
    link.textContent = report.clip_window ? "Training clip · " + report.id.slice(16,26) + " · Current request"
      : report.title + " · " + report.status;
    row.append(link);
  }
  const guide = reports.filter(r=>r.id.startsWith("training-views-"))
    .sort((a,b)=>b.timestamp.localeCompare(a.timestamp))[0];
  if (guide) {
    byId("training-guide").href = "#run=" + encodeURIComponent(guide.id);
    byId("training-guide").hidden = byId("queue-split").value !== "train";
  }
  const recognitionRuns = reports.filter((run) => run.recognition)
    .sort((a, b) => b.timestamp.localeCompare(a.timestamp));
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

function showPlatform({results,reference,marks}) {
  append("experiment","h4","Recorded platform encounter · 5 Hz");
  const select = append("experiment","select","");
  select.setAttribute("aria-label","Platform identity method");
  for (const [method,title] of Object.entries({ridge:"Kernel ridge",retrieval:"Nearest references",
        daily:"Daily support",agreement:"Ridge and retrieval agree"})) select.add(new Option(title,method));
  const pane = append("experiment","div","");
  pane.setAttribute("aria-live","polite");
  select.onchange = ()=>{
    const r = results[select.value];
    const p = document.createElement("p");
    p.textContent = r.correct+" correct of "+r.rows.length+" · "+r.wrong_ms+" ms wrong · "+
      r.unnamed_ms+" ms unnamed · "+r.switches+" name changes. Times count 200 ms sample slots.";
    const table = document.createElement("table");
    table.className = "motion-table";
    const head = table.insertRow();
    for (const field of ["Time","Track","Reference","Vote","After confirmation"]) {
      const th = document.createElement("th");
      th.textContent = field;
      head.append(th);
    }
    r.rows.forEach(([ms,id,vote,name],i)=>{
      const row = table.insertRow();
      if (id==null) row.className = "missing";
      for (const value of [(ms/1000).toFixed(2)+" s",id??"Miss",marks.includes(i)?reference:"Inferred",vote??"None",name??"Hidden"]) {
        const cell = row.insertCell();
        cell.textContent = value;
        if (value==="Hidden" || (value!==reference && (value===vote || value===name))) cell.className="missing";
      }
    });
    pane.replaceChildren(p,table);
  };
  select.onchange();
}

function showMotionCases(cases) {
  append("experiment", "h4", "One marked animal · recorded detections");
  const select = append("experiment", "select", "");
  select.setAttribute("aria-label", "Tracking replay condition");
  for (const scenario of cases) select.add(new Option(scenario.title));
  const panel = append("experiment", "div", "");
  panel.setAttribute("aria-live", "polite");
  function renderCase() {
    panel.replaceChildren();
    const scenario = cases[select.selectedIndex];
    const table = document.createElement("table");
    table.className = "motion-table";
    const header = table.insertRow();
    for (const name of ["Time", "Overlap ID", "Motion ID", "With color", "Scripted gate"]) {
      const cell = document.createElement("th");
      cell.textContent = name;
      header.append(cell);
    }
    for (const [ms, overlap, motion, color, eligible] of scenario.rows) {
      const row = table.insertRow();
      if (motion == null) row.className = "missing";
      for (const value of [(ms / 1000).toFixed(1) + " s", overlap, motion, color, eligible ? "Eligible" : "Hidden"]) {
        row.insertCell().textContent = value ?? "Miss";
      }
    }
    const note = document.createElement("p");
    note.textContent = "IDs are temporary and independent across columns. The gate uses the motion track with ideal simulated scores. No actual names were shown.";
    panel.append(note, table);
  }
  select.onchange = renderCase;
  renderCase();
}

function showMergeCases(cases) {
  append("experiment", "h4", "One box around two goats · synthetic replay");
  const select = append("experiment", "select", "");
  select.setAttribute("aria-label", "Merged detection scenario");
  for (const scenario of cases) select.add(new Option(scenario.title));
  const panel = append("experiment", "div", "");
  panel.setAttribute("aria-live", "polite");
  function render() {
    const scenario = cases[select.selectedIndex];
    const note = document.createElement("p");
    note.textContent = "Unsafe naming on merged boxes " + scenario.before +
      " → " + scenario.after + " ms · correct names on separate animals " +
      scenario.oldCorrect + " → " + scenario.correct + " of " + scenario.total + ".";
    const table = document.createElement("table");
    table.className = "motion-table";
    const header = table.insertRow();
    for (const title of ["Time", "Expected", "Original", "Guarded", "Blocked"]) {
      const cell = document.createElement("th");
      cell.textContent = title;
      header.append(cell);
    }
    for (const [ms,truth,old,label,blocked] of scenario.rows) {
      const row = table.insertRow();
      if (!truth && label) row.className = "missing";
      for (const value of [(ms / 1000).toFixed(1)+" s",truth ?? "Merged",old ?? "Hidden",
                           label ?? "Hidden",blocked ? "Yes" : "No"])
        row.insertCell().textContent = value;
    }
    panel.replaceChildren(note,table);
  }
  select.onchange = render;
  render();
}

function showIdentityCases(cases) {
  append("experiment","h4","Conflicting identities · synthetic replay at 5 Hz");
  const select = append("experiment","select","");
  select.setAttribute("aria-label","Identity scenario");
  for (const scenario of cases) select.add(new Option(scenario.title));
  const panel = append("experiment","div","");
  panel.setAttribute("aria-live","polite");
  function render() {
    const {before,after,rows} = cases[select.selectedIndex];
    const note = document.createElement("p");
    note.textContent = "Wrong-name time " + before.wrong_ms + " → " + after.wrong_ms +
      " ms · correct observations " + before.correct + " → " + after.correct + " of " + rows.length +
      " · displayed name changes " + before.switches + " → " + after.switches;
    if ("reacquire_ms" in before && "reacquire_ms" in after) {
      const delay = value=>value==null?"No recovery":value+" ms";
      note.textContent += " · First correct name after return "+delay(before.reacquire_ms)+" → "+delay(after.reacquire_ms)+
        " · Unnamed "+before.unnamed_ms+" → "+after.unnamed_ms+" ms · Duplicate frames "+before.duplicates+" → "+after.duplicates;
    }
    const table = document.createElement("table");
    table.className = "motion-table";
    const header = table.insertRow();
    for (const title of ["Time","Track","Expected","Original","Revised"]) {
      const cell = document.createElement("th");
      cell.textContent = title;
      header.append(cell);
    }
    for (const [ms,track,truth,old,current] of rows) {
      const row = table.insertRow();
      for (const value of [(ms/1000).toFixed(1)+" s",track,truth]) row.insertCell().textContent = value;
      for (const name of [old,current]) {
        const cell = row.insertCell();
        const wrong = name && name!==truth;
        cell.textContent = wrong ? name + " · wrong" : name ?? "Hidden";
        if (wrong) cell.className = "missing";
      }
    }
    panel.replaceChildren(note,table);
  }
  select.onchange = render;
  render();
}

function showBalance({stats,cases}) {
  const table = append("experiment","table","");
  table.className = "motion-table balance-table";
  const header = table.insertRow();
  for (const label of ["Goat","Photos","Original correct","Original false","Balanced correct","Balanced false"]) {
    const th = document.createElement("th");
    th.textContent = label;
    header.append(th);
  }
  for (const name of Object.keys(stats.original.confusion)) {
    const row = table.insertRow();
    row.insertCell().textContent = name;
    row.insertCell().textContent = cases.filter(x=>x.actual===name).length;
    for (const method of ["original","balanced"]) {
      const counts = stats[method].confusion;
      row.insertCell().textContent = counts[name][name] || 0;
      const errors = Object.keys(counts).filter(n=>n!==name).reduce((sum,n)=>sum+(counts[n][name]||0),0);
      const cell = row.insertCell();
      cell.textContent = errors;
      if (errors) cell.className = "missing";
    }
  }
  append("experiment","p","Photos shows how many times each goat appeared. False counts other goats given that name. Select a query to inspect the nearest original reference. The balanced score averages many possible reference sets.");
  const filter = append("experiment","select","");
  filter.setAttribute("aria-label","Comparison filter");
  const groups = [
    ["Changed decisions",x=>x.original!==x.balanced],
    ["False Rowan calls",x=>x.actual!=="Rowan" && [x.original,x.balanced].includes("Rowan")],
    ["Balanced errors",x=>x.balanced && x.balanced!==x.actual],
    ["All queries",()=>true]
  ];
  for (const [label,test] of groups) filter.add(new Option(label+" ("+cases.filter(test).length+")"));
  const select = append("experiment","select","");
  select.setAttribute("aria-label","Reference comparison");
  const strip = append("experiment","div","");
  strip.className = "ear-pair balance-pair";
  const note = append("experiment","p","");
  note.setAttribute("aria-live","polite");
  select.onchange = ()=>{
    strip.replaceChildren();
    note.textContent = "";
    if (select.selectedIndex<0) return;
    const x = cases[Number(select.value)];
    headImage(strip,x.id,"Reviewed · "+x.actual);
    headImage(strip,x.reference,"Nearest · "+x.nearest);
    note.textContent = "Original margin "+x.before.toFixed(4)+" · Balanced margin "+x.after.toFixed(4)+
      " · "+x.k+" references per goat · Margins must exceed 0.02.";
  };
  filter.onchange = ()=>{
    select.replaceChildren();
    cases.forEach((x,i)=>{
      if (groups[filter.selectedIndex][1](x))
        select.add(new Option((i+1)+" · "+x.actual+" · "+(x.original||"Unnamed")+" → "+(x.balanced||"Unnamed"),String(i)));
    });
    select.disabled = !select.length;
    select.onchange();
  };
  filter.onchange();
}

function showLocatorComparison(rows,cases) {
  const table = append("experiment","table","");
  table.className = "motion-table locator-table";
  const header = table.insertRow();
  for (const title of ["View","Photos","Linear hits","Kernel hits"]) {
    const th = document.createElement("th");
    th.textContent = title;
    header.append(th);
  }
  for (const values of rows) {
    const row = table.insertRow();
    for (const text of values) row.insertCell().textContent = text;
  }
  append("experiment","p","Small heads span under 40 pixels, medium 40–79 and large at least 80. Pose and visibility tags cover Cosmo and Rowan. Top rows use the highest scores, including unclear views. Agreement requires at least 50% overlap between predictions. The last row also requires both scores to reach 0.8.");
  if (!cases.length) return;
  const select = append("experiment","select","");
  select.setAttribute("aria-label","Changed head location");
  cases.forEach((x,i)=>select.add(new Option((i+1)+" · "+x.name+" · "+(x.new>=.5?"gained":"lost"))));
  const strip = append("experiment","div","");
  strip.className = "ear-pair locator-pair";
  function render() {
    const item = cases[select.selectedIndex];
    strip.replaceChildren();
    for (const [method,score,label] of [["linear",item.old,"Linear"],["kernel",item.new,"Kernel"]]) {
      headImage(strip,item.id,label+" · "+Math.round(100*score)+"% IoU",item.manual,item[method]);
    }
  }
  append("experiment","p","Gold outline · manual. Cyan dashed outline · predicted. Select a photo for the original crop.");
  select.onchange = render;
  render();
}

function headImage(strip,id,label,manual,automatic,contextBox=null) {
  const link = document.createElement("a");
  link.href = "/api/crops/"+encodeURIComponent(id)+(contextBox?"/context":"/image");
  const frame = document.createElement("div");
  const img = document.createElement("img");
  img.alt = label;
  img.onload = () => {
    for (const [type,coords] of [["manual",manual],["automatic",automatic]]) {
      if (!coords) continue;
      const [x,y,r,b]=coords;
      const [left,top,right,bottom]=contextBox||[0,0,img.naturalWidth,img.naturalHeight];
      const w=right-left,h=bottom-top;
      const box = document.createElement("span");
      box.className = type;
      Object.assign(box.style,{left:100*(x-left)/w+"%",top:100*(y-top)/h+"%",
        width:100*(r-x)/w+"%",height:100*(b-y)/h+"%"});
      frame.append(box);
    }
  };
  img.src = link.href;
  frame.append(img);
  link.append(frame,label);
  strip.append(link);
}

function showEarRegions(results,cases) {
  const labels = {whole:"Whole crop",head:"Head",color:"Head color",head_color:"Head + color",
    fused:"Whole + head",fused_color:"Whole + head + color"};
  const table = append("experiment","table","");
  table.className = "motion-table ear-table";
  const header = table.insertRow();
  for (const name of ["Features","Manual · 2","Manual · 5","Auto · 2","Auto · 5"]) {
    const th = document.createElement("th");
    th.textContent = name;
    header.append(th);
  }
  for (const [key,...values] of results) {
    const row = table.insertRow();
    for (const text of [labels[key],...values]) row.insertCell().textContent = text;
  }
  append("experiment","p","Two goats compares Cosmo and Rowan. Five includes Dexter, Newton and Nova. The table counts correct first choices.");
  if (!cases.length) return;
  append("experiment","h4","Correct with the manual box, wrong with the automatic box");
  const select = append("experiment","select","");
  select.setAttribute("aria-label","Head location error");
  cases.forEach((x,i)=>select.add(new Option((i+1)+" · "+x.actual+" called "+x.shown)));
  const strip = append("experiment","div","");
  strip.className = "ear-pair";
  const note = append("experiment","p","");
  note.setAttribute("aria-live","polite");
  function render() {
    const item = cases[select.selectedIndex];
    strip.replaceChildren();
    note.textContent = "Gold outline · manual. Cyan dashed outline · automatic. Box overlap "+Math.round(100*item.iou)+"%.";
    headImage(strip,item.id,"Reviewed · "+item.actual,item.manual,item.automatic);
    headImage(strip,item.reference,"Matched reference · "+item.shown);
  }
  select.onchange = render;
  render();
}

function showTrainingViews({items,fields,stats,heads,threshold}) {
  const options = append("experiment","div","");
  options.className = "guide-filters";
  function chooser(title,values) {
    const label = document.createElement("label");
    label.textContent = title;
    const select = document.createElement("select");
    select.add(new Option("All",""));
    for (const [code,text] of Object.entries(values)) select.add(new Option(text,code));
    select.onchange = render;
    label.append(select);
    options.append(label);
    return select;
  }
  const filters = ["Head direction","Posture","Visibility"].map((title,i)=>chooser(title,fields[i]));
  const method = threshold!=null ? chooser("Visibility check",{gradient:"Edge patterns",quality:"Image quality",size:"Crop size"}) : null;
  if (method) {
    method.remove(0);
    method.value = "gradient";
  }
  const focus = chooser("Focus",method ? {miss:"Retained errors",caught:"Prevented errors",lost:"Lost correct names",kept:"Retained correct names",common:"Errors kept by all three"} : heads ? {missing:"No matching pose",unclear:"Pose unclear",
    lighting:"Pose only",exact:"Pose and visibility",marked:"Marked head",wrong:"Wrong prediction",held:"Withheld"} : {rare:"No matching day",wrong:"Wrong prediction",held:"Withheld"});
  const repeats = document.createElement("input");
  repeats.type = "checkbox";
  if (method) {
    repeats.checked = true;
    focus.value = "miss";
  }
  const kept = x=>method && x.scores[method.value]>=threshold;
  repeats.onchange = render;
  const repeatLabel = document.createElement("label");
  repeatLabel.append(repeats," Include similar photos");
  options.append(repeatLabel);
  const note = append("experiment","p","");
  note.setAttribute("aria-live","polite");
  const grid = append("experiment","div","");
  grid.className = "guide-columns";
  function render() {
    grid.replaceChildren();
    let total = 0;
    for (const [name,summary] of Object.entries(stats)) {
      const column = document.createElement("div");
      const heading = document.createElement("h4");
      const strip = document.createElement("div");
      strip.className = "reference-strip guide-examples";
      const seen = new Set();
      const matches = items.filter(x=>x.name===name &&
        filters.every((f,i)=>!f.value || x.tag[i]===f.value) &&
        (!focus.value || (focus.value==="rare" && !x.other_days) ||
         (focus.value==="miss" && x.call && x.call!==name && kept(x)) ||
         (focus.value==="caught" && x.call && x.call!==name && !kept(x)) ||
         (focus.value==="lost" && x.call===name && !kept(x)) ||
         (focus.value==="kept" && x.call===name && kept(x)) ||
         (focus.value==="common" && x.call && x.call!==name && Object.values(x.scores).every(v=>v>=threshold)) ||
         (focus.value==="missing" && x.pose_days===0) ||
         (focus.value==="unclear" && x.pose_days===null) ||
         (focus.value==="lighting" && x.pose_days>0 && !x.other_days) ||
         (focus.value==="exact" && x.other_days>0) ||
         (focus.value==="marked" && x.marked) ||
         (focus.value==="wrong" && x.call && x.call!==x.name) ||
         (focus.value==="held" && !x.call)));
      for (const x of matches) {
        if (!repeats.checked && seen.has(x.group)) continue;
        seen.add(x.group);
        const link = document.createElement("a");
        link.href = "/api/crops/"+encodeURIComponent(x.id)+"/image";
        const img = document.createElement("img");
        const tags = fields.map((field,i)=>field[x.tag[i]]).join(" · ");
        img.alt = name+" · "+tags;
        img.loading = "lazy";
        img.src = link.href;
        const call = document.createElement("strong");
        call.textContent = x.call ? "Called "+x.call : "Withheld";
        if (method && x.call) call.textContent = (kept(x)?"Kept ":"Removed ")+x.call;
        if (method) call.textContent += " · score "+x.scores[method.value].toFixed(3);
        if (x.call && x.call!==name) call.className = "guide-error";
        link.append(img,tags,document.createElement("br"),call,document.createElement("br"),
          x.day+" · "+x.other_days+" matching days");
        if (heads) {
          link.lastChild.textContent = x.day+" · "+(x.marked?"Marked head":"No head mark");
          link.append(document.createElement("br"),x.pose_days===null?"Pose unclear":
            x.pose_days+" days with same pose · "+x.other_days+" with same visibility too");
        }
        strip.append(link);
      }
      total += strip.children.length;
      heading.textContent = name+" · "+strip.children.length+" shown of "+matches.length+
        " matching photos ("+summary.total+" total)";
      if (!matches.length) strip.textContent = "No training photos for this combination.";
      column.append(heading,strip);
      grid.append(column);
    }
    note.textContent = total+" photos shown. "+(method ? "Names are retained at scores of "+threshold+" or higher." : heads ?
      "Pose matches require a marked head on another training date with the same direction and posture." :
      "Matching days count other training dates with the same three tags.")+" Select a photo for the original crop.";
  }
  render();
}

function showMissing(scores,cases,rejection) {
  const labels = {ridge:"Kernel ridge",daily:"Daily support",retrieval:"Retrieval",agreement:"Agreement","0.9":"Cutoff 0.90","0.98":"Cutoff 0.98"};
  const table = append("experiment","table","");
  table.className = "motion-table missing-scores";
  const header = table.insertRow();
  for (const text of ["Rule","Correct","Wrong","False after removal"]) {
    const th = document.createElement("th");
    th.textContent = text;
    header.append(th);
  }
  for (const [method,{guarded,missing}] of Object.entries(scores)) {
    const trials = missing.filter(t=>t.remaining);
    const tr = table.insertRow();
    const missed = trials.filter(t=>t.false.length).length;
    for (const text of [labels[method],guarded.correct+" / "+guarded.targets,guarded.wrong,missed+" / "+trials.length]) {
      tr.insertCell().textContent = text;
    }
  }
  append("experiment","p","Correct and wrong count claims with every box present. The last column counts trials where another box took the missing goat’s name. Trials with no remaining boxes are excluded.");
  if (rejection) {
    append("experiment","h4","Correct names by goat");
    const detail = append("experiment","table","");
    detail.className = "motion-table rejection-scores";
    const row = detail.insertRow();
    const methods = Object.keys(scores);
    for (const name of ["Goat",...methods.map(m=>labels[m])]) {
      const th = document.createElement("th");
      th.textContent = name;
      row.append(th);
    }
    for (const name of Object.keys(scores.ridge.guarded.goats)) {
      const line = detail.insertRow();
      line.insertCell().textContent = name;
      for (const method of methods) {
        const g = scores[method].guarded.goats[name];
        line.insertCell().textContent = g.correct+" / "+g.support;
      }
    }
  }
  for (const item of cases) {
    append("experiment","h5",item.methods.map(m=>labels[m]).join(" and ")+" called "+item.actual+" "+item.shown);
    const strip = append("experiment","div","");
    strip.className = "reference-strip missing-views";
    for (const [id,caption] of [[item.excluded,"Removed · "+item.shown],[item.selected,"Remaining · "+item.actual]]) {
      const link = document.createElement("a");
      link.href = "/api/crops/" + encodeURIComponent(id) + "/image";
      const image = document.createElement("img");
      image.alt = caption;
      image.loading = "lazy";
      image.src = link.href;
      link.append(image,caption);
      strip.append(link);
    }
  }
}

function showArrivals(cases, removed=false) {
  append("experiment","h4",removed ? "When the correct goat is missing" : "When appearance picked the wrong goat");
  append("experiment","p",removed ?
    "The middle crop was excluded from the match to simulate a missed detection. The last crop shows a false continuation. Times use your browser’s time zone." :
    "Reviewed training crops in a simulated tie. The last two crops come from the same image. Times use your browser’s time zone.");
  for (const row of cases) {
    append("experiment","h5",row[0].label + " confused with " + row[2].label);
    const strip = append("experiment","div","");
    strip.className = "reference-strip arrival-views";
    row.forEach((item,i) => {
      const link = document.createElement("a");
      link.href = "/api/crops/" + encodeURIComponent(item.id) + "/image";
      const image = document.createElement("img");
      const caption = ["Earlier",removed ? "Excluded" : "Correct match","Tracker chose"][i] + " · " + item.label;
      image.alt = caption;
      image.loading = "lazy";
      image.src = link.href;
      link.append(image,caption,document.createElement("br"),new Date(item.captured).toLocaleString());
      strip.append(link);
    });
  }
}

function showViews(cases) {
  append("experiment","h4","Repeated views and other views of the same goats");
  append("experiment","p","Each row groups similar validation images. Times are local. Select a crop to see its full size.");
  for (const group of cases) {
    append("experiment","h5",group.name + " · " + group.hits + " of " + group.items.length + " correct");
    const strip = append("experiment","div","");
    strip.className = "reference-strip validation-views";
    for (const item of group.items) {
      const link = document.createElement("a");
      link.href = "/api/crops/" + encodeURIComponent(item.id) + "/image";
      const image = document.createElement("img");
      image.alt = item.label + " validation crop";
      image.loading = "lazy";
      image.src = link.href;
      link.append(image,item.calls.length ? "Called " + item.calls.join(", ") : "Withheld",
        document.createElement("br"), new Date(item.captured).toLocaleString());
      strip.append(link);
    }
  }
}

function showPairedCoat({labels,cases,vetoed}) {
  const titles={coat:"Coat",color:"Color",both:"Both"};
  for (const l of labels) append("experiment","p",titles[l.method]+" · "+l.ordered+"/"+l.pairs+
    " pairs ranked correctly · "+l.correct+" correct and "+l.wrong+" wrong Nova calls retained · "+
    l.transfers.agreement+" transfers after agreement and removal");
  append("experiment","p","Each photo shows its reviewed identity and the original ridge call with both crops present. Error markers refer to the separate removal test.");
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Paired snapshot or withheld Nova call");
  cases.forEach((c,i)=>choice.add(new Option((i+1)+" · "+c.day+(c.failed.length?
    " · "+(c.failed.includes("agreement")?"Agreement error":"Ridge error"):""))));
  choice.add(new Option("Withheld by color · "+vetoed.length));
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  function draw(){
    strip.replaceChildren();
    for (const item of cases[choice.selectedIndex]?.photos||vetoed){
      const link=document.createElement("a"), img=document.createElement("img");
      img.alt="Reviewed as "+item.actual;
      link.href=img.src="/api/crops/"+encodeURIComponent(item.id)+"/image";
      link.append(img,item.actual+" → "+(item.call||"Unnamed"));
      labels.forEach((l,i)=>link.append(document.createElement("br"),titles[l.method]+" "+item.scores[i].toFixed(3)));
      strip.append(link);
    }
  }
  choice.onchange=draw;
  draw();
}

function showLossTiming(groups) {
  const rules={baseline:"Default",edge:"Edge",recent:"Overlap history",both:"Both",fresh:"Both + fresh votes"};
  const method=append("experiment","select","");
  method.setAttribute("aria-label","Recognition method");
  method.add(new Option("Agreement","agreement"));
  method.add(new Option("Kernel ridge","ridge"));
  const summary=append("experiment","div","");
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Scripted loss case");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  const chart=append("experiment","div","");
  chart.setAttribute("aria-live","polite");
  function showCase(){
    chart.replaceChildren();
    strip.replaceChildren();
    const item=groups[method.value].cases[choice.selectedIndex];
    if (!item) return;
    headImage(strip,item.excluded,"Removed · "+item.name);
    headImage(strip,item.id,"Remaining · "+item.actual);
    const hint=document.createElement("p");
    hint.textContent="Each block represents 200 ms. Filled blocks show the remaining goat receiving the missing name.";
    chart.append(hint);
    for (const [key,label] of Object.entries(rules)){
      const ticks=item.timeline[key];
      const row=document.createElement("p");
      const blocks=document.createElement("span");
      blocks.setAttribute("aria-label",ticks.length?"Wrong at "+ticks.map(i=>i*200).join(", ")+" ms":"No transfer");
      blocks.setAttribute("role","img");
      blocks.textContent=Array.from({length:8},(_,i)=>ticks.includes(i)?"■":"□").join(" ");
      row.append(blocks," · "+label+" · "+ticks.length*200+" ms");
      chart.append(row);
    }
  }
  function draw(){
    const group=groups[method.value];
    summary.replaceChildren();
    choice.replaceChildren();
    for (const [key,label] of Object.entries(rules)){
      const r=group.totals[key], p=document.createElement("p");
      p.textContent=label+" · "+(r.correct||0)+" correct · "+(r.wrong||0)+" wrong · "+
        (r.transfers||0)+" transfers across "+(r.affected||0)+"/"+group.trials+" trials";
      summary.append(p);
    }
    group.cases.forEach((c,i)=>choice.add(new Option((i+1)+" · "+c.actual+" → "+c.name,i)));
    choice.disabled=!choice.length;
    showCase();
  }
  method.onchange=draw;
  choice.onchange=showCase;
  draw();
}

function showSceneAbsence(groups) {
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Recognition rule");
  const methods={ridge:"Kernel ridge",daily:"Daily support",retrieval:"Retrieval",agreement:"Agreement"};
  for (const [key,label] of Object.entries(methods)){
    choice.add(new Option(label,key));
    choice.add(new Option(label+" · Strict",key+"_strict"));
  }
  const detail=append("experiment","div","");
  const examples=append("experiment","select","");
  examples.setAttribute("aria-label","Observed absence or simulated loss");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  function draw(){
    const g=groups[choice.value], stats=g.stats;
    detail.replaceChildren();
    const line=document.createElement("p");
    line.textContent="Before removal · "+stats.correct+"/"+stats.targets+" correct · "+stats.wrong+
      " wrong. After removal · "+(stats.new_wrong||0)+" new errors and "+(stats.already_wrong||0)+" existing errors involving the missing name.";
    detail.append(line);
    for (const [n,r] of Object.entries(g.by_name)){
      const p=document.createElement("p");
      p.textContent=n+" · Claimed while absent "+(r.claimed||0)+"/"+(r.absent||0)+
        " · Claimed after removal "+(r.transferred||0)+"/"+(r.removed||0);
      detail.append(p);
    }
    examples.replaceChildren();
    const cases=[];
    for (const scene of [...g.natural].sort((a,b)=>Number(b.missing.includes("Nova"))-Number(a.missing.includes("Nova")))){
      examples.add(new Option("Scene "+(cases.length+1)+" · "+(scene.missing.length?"Absent "+scene.missing.join(", "):"All present")));
      cases.push(scene.items.map(i=>[i.id,i.actual+" → "+(i.shown||"Unnamed")]));
    }
    g.failures.forEach((f,i)=>{
      examples.add(new Option("Loss "+(i+1)+" · "+f.actual+" → "+f.shown));
      cases.push([[f.excluded,"Removed · "+f.shown],[f.selected,f.actual+" · "+(f.before||"Unnamed")+" → "+f.shown]]);
    });
    examples.onchange=()=>{
      strip.replaceChildren();
      for (const [id,text] of cases[examples.selectedIndex]||[]) headImage(strip,id,text);
    };
    examples.onchange();
  }
  choice.onchange=draw;
  draw();
}

function showStripes(groups) {
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Lighting comparison group");
  groups.forEach((g,i)=>choice.add(new Option(g.title+" · "+g.total,i)));
  const totals=append("experiment","div","");
  totals.setAttribute("aria-live","polite");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  const methods=[["original","Original"],["uniform","Dimmed"],["striped","Striped"]];
  function draw(){
    const group=groups[choice.selectedIndex];
    totals.replaceChildren();
    strip.replaceChildren();
    for (const [key,label] of methods){
      const line=document.createElement("p");
      const {correct,wrong}=group.metrics[key];
      line.textContent=label+" · "+correct+" correct · "+wrong+" wrong · "+(group.total-correct-wrong)+" unnamed";
      totals.append(line);
    }
    for (const c of group.items){
      const link=document.createElement("a"), img=document.createElement("img");
      img.alt="Reviewed as "+c.actual;
      img.loading="lazy";
      link.href=img.src="/api/crops/"+encodeURIComponent(c.id)+"/image";
      link.append(img,"Reviewed · "+c.actual);
      for (const [key,label] of methods)
        link.append(document.createElement("br"),label+" · "+(c.calls[key]||"Unnamed"));
      strip.append(link);
    }
    if (!group.items.length) strip.textContent="No examples to show in this group.";
  }
  choice.onchange=draw;
  draw();
}

function showTiles({removed,closest}) {
  for (const [title,items] of [["Removed predictions",removed],["Highest possible overlap with a whole tile",closest]]){
    append("experiment","h4",title);
    const strip=append("experiment","div","");
    strip.className="reference-strip";
    for (const item of items){
      const detail=item.peak===undefined?"Detector score "+item.score.toFixed(3):
        "Maximum IoU "+(item.peak*100).toFixed(1)+"%";
      headImage(strip,item.id,item.name+" · "+detail);
    }
  }
}

function showReviewYield(rows) {
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Training date and review strategy");
  const label=m=>m[0].toUpperCase()+m.slice(1).replace(/(10|20)$/," $1");
  rows.forEach((r,i)=>choice.add(new Option(r.day+" · "+label(r.method),i)));
  const totals=append("experiment","p","");
  totals.setAttribute("aria-live","polite");
  const picks=append("experiment","p","");
  const comparison=append("experiment","h4","");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  function draw(){
    const r=rows[choice.selectedIndex];
    totals.textContent=r.test_day+" · "+r.correct+" correct · "+r.wrong+" wrong · "+r.silent+" unnamed";
    picks.textContent="Reviews added · "+(Object.entries(r.choices).map(([n,k])=>n+" "+k).join(" · ")||"None");
    comparison.textContent=r.method==="prior"?"Baseline":label(r.reference)+" → "+label(r.method)+" · "+r.changes.length+" changed";
    strip.replaceChildren();
    for (const c of r.changes){
      const link=document.createElement("a"), img=document.createElement("img");
      img.alt="Reviewed as "+c.actual;
      img.loading="lazy";
      link.href=img.src="/api/crops/"+encodeURIComponent(c.id)+"/image";
      link.append(img,c.actual,document.createElement("br"),(c.before||"Unnamed")+" → "+(c.after||"Unnamed"));
      strip.append(link);
    }
  }
  choice.onchange=draw;
  choice.selectedIndex=rows.findIndex(r=>r.method==="diverse20");
  draw();
}

function showDayCurve(groups) {
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Goat coverage by training days");
  groups.forEach((g,i)=>choice.add(new Option(g.name+" · "+g.cases.length+"/"+g.total+" always missed",i)));
  const chart=append("experiment","div","");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  function draw(){
    const group=groups[choice.selectedIndex];
    chart.replaceChildren();
    strip.replaceChildren();
    group.counts.forEach((r,i)=>{
      const line=document.createElement("p");
      const bar=document.createElement("progress");
      bar.max=r.support;
      bar.value=r.correct;
      bar.setAttribute("aria-label",group.name+" coverage with "+(i+1)+" training days");
      line.append((i+1)+(i?" days ":" day "),bar," "+(100*r.correct/r.support).toFixed(1)+
        "% · "+r.correct+"/"+r.support+" correct · "+r.false_calls+" false "+group.name+" calls");
      chart.append(line);
    });
    for (const row of group.cases){
      const link=document.createElement("a"), img=document.createElement("img");
      img.alt="Reviewed as "+group.name;
      img.loading="lazy";
      link.href=img.src="/api/crops/"+encodeURIComponent(row.id)+"/image";
      link.append(img,row.errors?row.errors+" wrong · "+row.names.join(", "):"Always unnamed");
      strip.append(link);
    }
  }
  choice.onchange=draw;
  draw();
}

function showInfluence(rows) {
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Select a receipt removal case");
  const cases=[...rows].sort((a,b)=>Number(a.actual===a.name)-Number(b.actual===b.name));
  cases.forEach((row,i)=>choice.add(new Option(
    (i+1)+" · "+row.scope+" · "+row.actual+" → "+row.name+" · "+row.failed+" failed",i)));
  const detail=append("experiment","p","");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  function draw(){
    const row=cases[choice.selectedIndex];
    detail.textContent=row.failed+" of "+row.tested+" removals invalidated this name. "+
      "Weakest result · score "+row.score.toFixed(3)+" → "+row.without_score.toFixed(3)+
      " · lead "+row.margin.toFixed(3)+" → "+row.without_margin.toFixed(3)+
      ". Minimum score 0.5 and lead above 0.2 required.";
    strip.replaceChildren();
    [row,row.reference,...row.worst].forEach((item,i)=>{
      const link=document.createElement("a"), photo=document.createElement("img");
      link.href="/api/crops/"+encodeURIComponent(item.id)+"/image";
      photo.src=link.href;
      photo.alt=(i===0?"Query":i===1?"Nearest":"Removed")+" · "+(item.label||item.actual);
      link.append(photo,photo.alt);
      strip.append(link);
    });
  }
  choice.onchange=draw;
  draw();
}

function showDexterCheck(panels) {
  for (const panel of panels) {
    append("experiment","h4",panel.title);
    for (const kept of [false,true]) {
      const rows=panel.items.filter(r=>r.kept===kept);
      const correct=rows.filter(r=>r.actual==="Dexter").length;
      append("experiment","h5",(kept?"Kept":"Withheld")+" · "+correct+" correct and "+
        (rows.length-correct)+" incorrect Dexter claims");
      const strip=append("experiment","div","");
      strip.className="reference-strip validation-views";
      for (const row of rows) {
        const link=document.createElement("a"), image=document.createElement("img");
        link.href="/api/crops/"+encodeURIComponent(row.id)+"/image";
        image.loading="lazy";
        image.src=link.href;
        image.alt="Reviewed as "+row.actual;
        link.append(image,image.alt,document.createElement("br"),"Brighter · "+(row.bright||"Withheld"));
        strip.append(link);
      }
    }
  }
}

function showExposure(rows) {
  append("experiment","h4","Sensitivity to brightness");
  append("experiment","p","Each original training photo links to the reviewed crop. Predictions use 85%, 100% and 115% of the original RGB values. Pose notes are provisional.");
  const controls = append("experiment","div","");
  controls.className = "guide-filters";
  function select(title, options) {
    const label = document.createElement("label"), choice = document.createElement("select");
    label.append(title,choice);
    controls.append(label);
    for (const [key,text] of Object.entries(options)) choice.add(new Option(text,key));
    choice.onchange = draw;
    return choice;
  }
  const method = select("Rule",{ridge:"Ridge",daily:"Daily support"});
  const group = select("View",{all:"All views",shade:"Deep shade",away:"Away or unclear in shade",
    rest:"Resting",dark:"Resting in shade",other:"Other tagged lighting",none:"No tag"});
  const result = select("Original call",{wrong:"Wrong names",correct:"Correct names",missing:"Withheld",all:"Any"});
  const summary = append("experiment","p","");
  const strip = append("experiment","div","");
  strip.className = "reference-strip validation-views";
  function draw() {
    strip.replaceChildren();
    const matched = rows.filter(({tag:t}) => group.value==="all" ||
      (!t ? group.value==="none" : ({shade:t[2]==="D",away:t[2]==="D" && t[0]==="X",
        rest:t[1]==="R",dark:t.slice(1)==="RD",other:t[2]!=="D"})[group.value]));
    const selected = matched.filter(r=>{
      const claim = r[method.value][1];
      return result.value==="all" || result.value===(!claim?"missing":claim===r.label?"correct":"wrong");
    });
    const stable = selected.filter(r=>new Set(r[method.value]).size===1).length;
    summary.textContent = selected.length+" of "+matched.length+" views selected · "+stable+" unchanged at both brightness levels";
    for (const row of selected) {
      const link=document.createElement("a"), image=document.createElement("img");
      link.href="/api/crops/"+encodeURIComponent(row.id)+"/image";
      image.alt="Reviewed as "+row.label;
      image.loading="lazy";
      image.src=link.href;
      link.append(image,image.alt);
      row[method.value].forEach((name,i)=>link.append(document.createElement("br"),
        ["Darker","Original","Brighter"][i]+" · "+(name||"Withheld")));
      strip.append(link);
    }
  }
  draw();
}

function showWireCases(cases) {
  append("experiment","h4","Reviewed query and nearest Dexter reference");
  append("experiment","p","Higher scores indicate stronger repeating vertical lines. The score cannot identify an animal. Daily support requires matching evidence across dates.");
  for (const row of cases) {
    const scope = row.omitted ? row.omitted + " omitted" : "All five goats";
    append("experiment","h5",scope + " · " + row.query.label + " → Dexter · " +
      (row.daily ? "daily support" : "no daily support") + " · margin " + row.margin.toFixed(3));
    const strip = append("experiment","div","");
    strip.className = "reference-strip";
    for (const [role,item] of [["Query",row.query],["Reference",row.reference]]) {
      const link = document.createElement("a");
      link.href = "/api/crops/" + encodeURIComponent(item.id) + "/image";
      const image = document.createElement("img");
      image.src = link.href;
      image.alt = role + " · " + item.label;
      link.append(image,image.alt,document.createElement("br"),
        item.score===null ? "Too small to score" : "Line score " + item.score.toFixed(1),
        document.createElement("br"),new Date(item.captured).toLocaleString());
      strip.append(link);
    }
  }
}

function showReferences(cases) {
  append("experiment","h4","What supported each wrong name");
  append("experiment","p","The first image is the reviewed query. Supporting crops follow in similarity order. Times use your browser’s time zone.");
  for (const row of cases) {
    append("experiment","h5",row.query.label + " → " + row.shown + " · " + row.receipts +
      " receipts · " + row.groups + (row.groups === 1 ? " group" : " groups"));
    const strip = append("experiment","div","");
    strip.className = "reference-strip";
    for (const item of [row.query,...row.examples]) {
      const link = document.createElement("a");
      link.href = "/api/crops/" + encodeURIComponent(item.id) + "/image";
      const image = document.createElement("img");
      image.alt = item.label + " training crop";
      image.loading = "lazy";
      image.src = link.href;
      const role = item.group ? "Group " + item.group : "Query";
      link.append(image,role + " · " + item.label,document.createElement("br"),
        new Date(item.captured).toLocaleString());
      strip.append(link);
    }
  }
}

function showBorderCases(cases) {
  append("experiment","h4","Changed names after excluding corners");
  append("experiment","p","Each link opens the original training crop. The saved review stays unchanged.");
  const list = append("experiment","ul","");
  for (const item of cases) {
    const row = document.createElement("li");
    const link = document.createElement("a");
    link.href = "/api/crops/" + encodeURIComponent(item.id) + "/image";
    link.textContent = "Reviewed as " + item.actual;
    row.append(link, " · Original " + (item.before ?? "unnamed") +
      " → Corners excluded " + (item.after ?? "unnamed"));
    list.append(row);
  }
}

let experimentVersion = 0;
let windowTimer;

function describeWindow(windowInfo, now) {
  const {phase,start,end,checked,note}=windowInfo;
  const details=[];
  if (["request","captured"].includes(phase)) {
    const opening=Date.parse(start);
    if (now>=Date.parse(end)) {
      details.push("Window ended without a final update. Check the Dell journal.");
    } else if (now<opening) {
      const hour=new Intl.DateTimeFormat("en-GB",{timeZone:"America/Denver",hour:"2-digit",minute:"2-digit"}).format(opening);
      details.push("Checks begin at "+hour+" Denver time on the scheduled date.");
    } else if (now-Math.max(opening,Date.parse(checked)||0)>12*60000) {
      details.push("Status stale. No recent check from the Dell.");
    } else {
      details.push("Checks run every seven minutes from the start of each hour until 17:00 Denver time.");
    }
  }
  if (checked) details.push("Last check · "+new Date(checked).toLocaleString());
  if (note) details.push(note);
  return details;
}

async function showExperiment(refresh=false) {
  clearTimeout(windowTimer);
  const version=++experimentVersion;
  const hash=location.hash;
  const current=()=>version===experimentVersion && hash===location.hash;
  const panel=byId("experiment");
  if (refresh!==true) panel.replaceChildren();
  if (!hash.startsWith("#run=")) return;
  const dated=/^#run=training-window-\d{4}-\d{2}-\d{2}-request$/.test(hash);
  let poll=dated;
  try {
    const options=()=>({cache:"no-store",signal:AbortSignal.timeout(8000)});
    const {data: run} = await get("/api/experiments/" + encodeURIComponent(hash.slice(5)),options());
    if (!current()) return;
    const info=run.clip_window;
    let review;
    if (info?.phase==="ready" && /^[a-f0-9]{64}$/.test(info.session)) {
      try {
        const {data: frame}=await get("/api/clips/"+info.session+"/0",options());
        if (frame.frame===0 && /^[a-f0-9]{64}$/.test(frame.hash)) {
          review="/clips#clip="+info.session+"&frame=0&hash="+frame.hash;
        }
      } catch { /* The recording may have expired or become unavailable. */ }
      if (!current()) return;
    }
    panel.replaceChildren();
    const lines=info ? describeWindow(info,Date.now()) : [];
    const delayed=/^(Status stale|Window ended)/.test(lines[0]);
    append("experiment", "h3", delayed ? run.title.split(" · ").slice(0,2).join(" · ") : run.title);
    if (info) {
      poll=dated && (info.phase==="ready" || (["request","captured"].includes(info.phase)
        && Date.now()<Date.parse(info.end)+15*60000));
      for (const line of lines) append("experiment","p",line);
      if (review) append("experiment","a","Review this training clip").href=review;
      else if (info.phase==="ready") append("experiment","p","Review unavailable or recording expired.");
    } else append("experiment", "p", new Date(run.timestamp).toLocaleString());
    for (const value of [run.recipe, run.revision, run.input, run.result, run.decision, delayed ? "Verify the latest receipt on the Dell." : run.next]) {
      append("experiment", "p", value);
    }
    if (run.balance) showBalance(run.balance);
    if (run.location_table) showLocatorComparison(run.location_table,run.location_changes);
    if (run.ear_results) showEarRegions(run.ear_results,run.ear_cases);
    if (run.training_views) showTrainingViews(run.training_views);
    if (run.missing_scores) showMissing(run.missing_scores,run.missing_cases,run.rejection);
    if (run.absence_cases?.length) showArrivals(run.absence_cases,true);
    if (run.arrival_cases?.length) showArrivals(run.arrival_cases);
    if (run.view_cases?.length) showViews(run.view_cases);
    if (run.rank_cases) showRankCases(run.rank_cases);
    if (run.herd_cases) showTransferCases(run.herd_cases,true);
    if (run.vertical_cases) showVerticalCases(run.vertical_cases);
    if (run.middle_cases) showMiddleCases(run.middle_cases);
    if (run.lighting_cases) showLightingCases(run.lighting_cases);
    if (run.edge_panel) showEdgeReplay(run.edge_panel);
    if (run.clip_events) showClipEvents(run.clip_events);
    if (run.border_motion) showBorderMotion(run.border_motion);
    if (run.detector_names) showDetectorNames(run.detector_names);
    if (run.projected_panels) showProjectedPanels(run.projected_panels);
    if (run.projection_cases) showProjectionCases(run.projection_cases);
    if (run.transfer_cases) showTransferCases(run.transfer_cases);
    if (run.pattern_cases) showPairedHeads(run.pattern_cases.training,run.pattern_cases.validation);
    if (run.head_pairs) showPairedHeads(run.head_pairs);
    if (run.paired_coat) showPairedCoat(run.paired_coat);
    if (run.loss_panels) showLossTiming(run.loss_panels);
    if (run.absence_panels) showSceneAbsence(run.absence_panels);
    if (run.motion_controls) showMotionControls(run.motion_controls);
    if (run.worker_recovery) showWorkerRecovery(run.worker_recovery);
    if (run.paired_fit) showPairedFit(run.paired_fit,run.paired_scope);
    if (run.stripe_panels) showStripes(run.stripe_panels);
    if (run.tile_panels) showTiles(run.tile_panels);
    if (run.review_yield) showReviewYield(run.review_yield);
    if (run.day_curve) showDayCurve(run.day_curve);
    if (run.influence?.length) showInfluence(run.influence);
    if (run.dexter_panels?.length) showDexterCheck(run.dexter_panels);
    if (run.exposure?.length) showExposure(run.exposure);
    if (run.wire_cases?.length) showWireCases(run.wire_cases);
    if (run.reference_cases?.length) showReferences(run.reference_cases);
    if (run.border_cases?.length) showBorderCases(run.border_cases);
    if (run.merge_cases?.length) showMergeCases(run.merge_cases);
    if (run.platform) showPlatform(run.platform);
    if (run.motion_cases?.length) showMotionCases(run.motion_cases);
    if (run.identity_cases?.length) showIdentityCases(run.identity_cases);
    if (refresh!==true) panel.scrollIntoView({block:"start"});
  } catch {
    if (!current()) return;
    panel.replaceChildren();
    append("experiment", "p", dated ? "Status unavailable. Retrying in 30 seconds." : "Experiment could not be loaded.");
  } finally {
    if (current() && poll) {
      function refreshVisible() {
        if (!current()) return;
        if (document.hidden) windowTimer=setTimeout(refreshVisible,30000);
        else showExperiment(true);
      }
      windowTimer=setTimeout(refreshVisible,30000);
    }
  }
}

function openDetectorPanel() {
  if (location.hash === "#detector-validation") byId("detector-validation").open = true;
}
window.addEventListener("hashchange", openDetectorPanel);
openDetectorPanel();
window.addEventListener("hashchange", showExperiment);
loadProject().catch(() => { byId("summary").textContent = "Project record unavailable"; });
loadSummary();
loadCamera();
loadBroadcast();
loadObservation();
setInterval(loadObservation, 30000);
setInterval(() => { if (!document.hidden) loadBroadcast(); }, 10000);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    byId("obs-counters").replaceChildren();
    byId("obs-measurement").textContent = "Checking OBS statistics…";
  } else loadBroadcast();
});
setInterval(() => {
  if (!document.hidden) {
    loadSummary();
    loadCamera();
  }
}, 60000);
if (location.hash === "#priority") priorityQueue();
else {
  // Opening an experiment should not also reveal a reserved image in the review panel.
  if (location.hash.startsWith("#run=")) byId("queue-split").value = "train";
  loadQueue();
}
streamPreview();
render();

function showPairedHeads(rows,validation) {
  const groups=[
    ["Removal errors",r=>r.failed],
    ["Marked heads",r=>r.manual],
    ["Automatic box overlap ≥ 50%",r=>r.manual && r.iou>=.5],
    ["Automatic box overlap < 50%",r=>r.manual && r.iou<.5],
    ["Unclear heads",r=>!r.manual]
  ];
  if (validation) {
    rows=rows.concat(validation);
    groups.forEach(group=>{
      const original=group[1];
      group[1]=r=>r.day && original(r);
    });
    groups.unshift(["Validation Nova calls",r=>!r.day]);
  }
  const filter=append("experiment","select","");
  filter.setAttribute("aria-label","Head visibility group");
  groups.forEach(([label,f])=>filter.add(new Option(label+" · "+rows.filter(f).length)));
  const totals=append("experiment","div","");
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Cosmo or Nova training photo");
  const strip=append("experiment","div","");
  strip.className="ear-pair";
  const caption=append("experiment","p","");
  caption.setAttribute("aria-live","polite");
  const labels={whole:"Whole",manual:"Manual",auto:"Automatic"};
  function labelSet(){
    if (!validation) return labels;
    if (!filter.selectedIndex) return {pooled:"Pooled",spatial:"Grid"};
    return {whole:"Whole color",manual:"Manual color",auto:"Automatic color",
      pooled_manual:"Manual pooled",pooled_auto:"Automatic pooled",
      spatial_manual:"Manual grid",spatial_auto:"Automatic grid"};
  }
  function draw(){
    strip.replaceChildren();
    caption.textContent="";
    if (choice.selectedIndex<0) return;
    const r=rows[Number(choice.value)];
    headImage(strip,r.id,r.name+" · Original");
    headImage(strip,r.id,r.manual?"Solid manual · Dashed automatic":"Dashed automatic",r.manual,r.auto);
    caption.textContent=Object.entries(labelSet()).map(([k,v])=>v+" "+(r.scores[k]?.toFixed(3)??"unavailable")).join(" · ")+
      (r.manual?" · IoU "+(100*r.iou).toFixed(1)+"%":r.day?" · Unclear head":" · Automatic head only");
  }
  function update(){
    const keep=groups[filter.selectedIndex][1];
    const subset=rows.filter(keep);
    totals.replaceChildren();
    for (const [k,label] of Object.entries(labelSet())){
      const selected=subset.filter(r=>r.scores[k]!=null);
      if (!selected.length) continue;
      const p=document.createElement("p");
      if (validation && !filter.selectedIndex){
        const kept=selected.filter(r=>r.scores[k]>0);
        p.textContent=label+" · "+kept.length+" Nova calls kept · "+kept.filter(r=>r.name!=="Nova").length+" wrong";
        totals.append(p);
        continue;
      }
      p.textContent=label+" · "+["Cosmo","Nova"].map(n=>{
        const targets=selected.filter(r=>r.name===n);
        return targets.length?n+" "+targets.filter(r=>(r.scores[k]>0)===(n==="Nova")).length+"/"+targets.length+" correct":n+" absent";
      }).join(" · ");
      totals.append(p);
    }
    choice.replaceChildren();
    rows.forEach((r,i)=>{if (keep(r)) choice.add(new Option((i+1)+" · "+(r.day||"Validation")+" · "+r.name,i));});
    draw();
  }
  choice.onchange=draw;
  filter.onchange=update;
  update();
}

function showRankCases(rows) {
  const methods={mined:"Original",combined:"Without mining",balanced:"Equal weights",rank:"Photo ranking"};
  const method=append("experiment","select","");
  method.setAttribute("aria-label","Head locator to compare");
  for (const k of ["balanced","combined","rank"]) method.add(new Option(methods[k],k));
  const feature=append("experiment","select","");
  feature.setAttribute("aria-label","Marking feature");
  feature.add(new Option("Pooled contrast","pooled"));
  feature.add(new Option("Contrast grid","grid"));
  const stats=append("experiment","div","");
  const filter=append("experiment","select","");
  filter.setAttribute("aria-label","Head comparison subset");
  const choice=append("experiment","select","");
  choice.setAttribute("aria-label","Locator comparison photo");
  const strip=append("experiment","div","");
  strip.className="ear-pair";
  const detail=append("experiment","p","");
  detail.setAttribute("aria-live","polite");
  const hit=(r,k)=>r.choices[k].iou>=.5;
  const right=(r,k)=>(r.choices[k][feature.value]>0)===(r.name==="Nova");
  const subsets=[
    ["Removal errors",r=>r.failed],
    ["Gained head",r=>hit(r,method.value)&&!hit(r,"mined")],
    ["Lost head",r=>!hit(r,method.value)&&hit(r,"mined")],
    ["Original oversized",r=>r.choices.mined.scale>=2],
    ["Correct name on missed head",r=>r.manual&&!hit(r,method.value)&&right(r,method.value)],
    ["All marked",r=>r.manual],
    ["Unclear",r=>!r.manual]
  ];
  function photo(){
    strip.replaceChildren();
    detail.textContent="";
    if (!choice.length) return;
    const r=rows[Number(choice.value)];
    const lines=[];
    for (const k of ["mined",method.value]){
      const c=r.choices[k];
      headImage(strip,r.id,methods[k]+(r.manual?" · IoU "+(100*c.iou).toFixed(1)+"%":""),r.manual,c.box);
      lines.push(methods[k]+" · "+c[feature.value].toFixed(3)+" · "+(c[feature.value]>0?"Nova":"Cosmo"));
    }
    detail.textContent=lines.join(" / ");
  }
  function list(){
    choice.replaceChildren();
    rows.forEach((r,i)=>{
      if (subsets[filter.selectedIndex][1](r)) choice.add(new Option((i+1)+" · "+r.day+" · "+r.name,i));
    });
    choice.disabled=!choice.length;
    photo();
  }
  function refresh(){
    const selected=filter.selectedIndex;
    stats.replaceChildren();
    filter.replaceChildren();
    const marked=rows.filter(r=>r.manual);
    for (const k of ["mined",method.value]){
      const p=document.createElement("p");
      p.textContent=methods[k]+" · "+marked.length+" marked · "+marked.filter(r=>hit(r,k)).length+
        " head hits · "+marked.filter(r=>right(r,k)).length+" correct names · "+
        marked.filter(r=>hit(r,k)&&right(r,k)).length+" joint hits";
      stats.append(p);
    }
    for (const [label,keep] of subsets) filter.add(new Option(label+" · "+rows.filter(keep).length));
    filter.selectedIndex=Math.max(0,selected);
    list();
  }
  choice.onchange=photo;
  filter.onchange=list;
  method.onchange=feature.onchange=refresh;
  refresh();
}

function showTransferCases(rows,herd=false) {
  const methods=[["balanced","Equal weights"],["rank","Photo ranking"]];
  const columns=herd?[["before","Two goats"],["after","Five goats"]]:methods;
  let method;
  if (herd) {
    method=append("experiment","select","");
    method.setAttribute("aria-label","Head location method");
    for (const [key,label] of methods) method.add(new Option(label,key));
    method.onchange=refresh;
  }
  const prediction=(row,key)=>herd?row[key][method.value]:row[key];
  const goat=append("experiment","select","");
  goat.setAttribute("aria-label","Goat to inspect");
  for (const name of [...new Set(rows.map(r=>r.label))].sort()) goat.add(new Option(name,name));
  const stats=append("experiment","p","");
  const photo=append("experiment","select","");
  photo.setAttribute("aria-label","Head location photo");
  const strip=append("experiment","div","");
  strip.className="ear-pair";
  function draw() {
    strip.replaceChildren();
    const row=rows[Number(photo.value)];
    if (!row) return;
    for (const [k,label] of columns) {
      const score=row.manual?"IoU "+prediction(row,k).iou.toFixed(2):"unclear";
      headImage(strip,row.id,label+" · "+score,row.manual,prediction(row,k).box);
    }
  }
  function refresh() {
    const subset=rows.filter(r=>r.label===goat.value);
    const clear=subset.filter(r=>r.manual);
    const hits=k=>clear.filter(r=>prediction(r,k).iou>=.5).length;
    const counts=columns.map(([k,label])=>label+" "+hits(k)+"/"+clear.length).join(" · ");
    stats.textContent=counts+" · "+(subset.length-clear.length)+" unclear";
    photo.replaceChildren();
    subset.forEach((r,i)=>{
      const outcome=k=>prediction(r,k).iou>=.5?"hit":"miss";
      const label=r.manual?columns.map(([k])=>outcome(k)).join(" / "):"unclear";
      photo.add(new Option((i+1)+" · "+r.day+" · "+label,String(rows.indexOf(r))));
    });
    draw();
  }
  goat.onchange=refresh;
  photo.onchange=draw;
  refresh();
}

function showVerticalCases(rows) {
  const controls=append("experiment","div","");
  controls.className="guide-filters";
  function select(label,options) {
    const field=document.createElement("label");
    const input=document.createElement("select");
    for (const [value,text] of Object.entries(options)) input.add(new Option(text,value));
    field.append(label,input);
    controls.append(field);
    input.onchange=draw;
    return input;
  }
  const method=select("Rule",{agreement:"Agreement",ridge:"Ridge",daily:"Daily support"});
  const region=select("Added region",{middle:"Middle",lower:"Lower",both:"Both"});
  const group=select("Head",{all:"All",miss:"Missed",hit:"Found",unclear:"Unclear",unmarked:"Outside head study"});
  const names=[...new Set(rows.map(r=>r.label))].sort();
  const goat=select("Reviewed as",{all:"All",...Object.fromEntries(names.map(n=>[n,n]))});
  const change=select("Photos",{changed:"Changed calls",wrong:"Wrong after change",lost:"Lost correct names",
    gain:"New correct names",all:"All"});
  const summary=append("experiment","div","");
  summary.setAttribute("aria-live","polite");
  const photo=select("Example",{});
  const strip=append("experiment","div","");
  strip.className="reference-strip validation-views";
  const call=(r,arm)=>r.calls[arm][method.value];
  function preview() {
    strip.replaceChildren();
    if (!photo.value) return;
    const r=rows[Number(photo.value)];
    const link=document.createElement("a"),image=document.createElement("img");
    link.href="/api/crops/"+encodeURIComponent(r.id)+"/image";
    image.alt="Reviewed as "+r.label;
    image.src=link.href;
    link.append(image,image.alt,document.createElement("br"),r.day);
    strip.append(link);
    for (const [k,label] of Object.entries({original:"Original",middle:"Middle",lower:"Lower",both:"Both"})) {
      link.append(document.createElement("br"),label+" · "+(call(r,k)||"Withheld"));
    }
  }
  function draw() {
    const subset=rows.filter(r=>(goat.value==="all" || goat.value===r.label) &&
      (group.value==="all" || group.value===r.part));
    summary.replaceChildren();
    for (const arm of ["original",region.value]) {
      const correct=subset.filter(r=>call(r,arm)===r.label).length;
      const withheld=subset.filter(r=>!call(r,arm)).length;
      const p=document.createElement("p");
      p.textContent=(arm==="original"?"Original":region.selectedOptions[0].text)+" · "+correct+
        " correct · "+(subset.length-correct-withheld)+" wrong · "+withheld+" withheld";
      summary.append(p);
    }
    photo.replaceChildren();
    for (const r of subset) {
      const a=call(r,"original"),b=call(r,region.value);
      if (!({changed:a!==b,wrong:b && b!==r.label,lost:a===r.label && a!==b,
          gain:b===r.label && a!==b,all:true})[change.value]) continue;
      photo.add(new Option((photo.length+1)+" · "+r.label+" · "+(a||"—")+" → "+(b||"—"),String(rows.indexOf(r))));
    }
    photo.disabled=!photo.length;
    if (photo.disabled) photo.add(new Option("No matching photos",""));
    preview();
  }
  photo.onchange=preview;
  draw();
}

function showMiddleCases(rows) {
  const controls=append("experiment","div","");
  controls.className="guide-filters";
  function field(title,options) {
    const label=document.createElement("label"), select=document.createElement("select");
    label.append(title,select);
    controls.append(label);
    for (const [k,v] of Object.entries(options)) select.add(new Option(v,k));
    return select;
  }
  const names=[...new Set(rows.map(r=>r.label))].sort();
  const goat=field("Reviewed as",{all:"All goats",...Object.fromEntries(names.map(n=>[n,n]))});
  goat.value="Rowan";
  const filter=field("Decisions",{single:"One method correct",wrong:"Both agree on wrong name",
    veto:"Pair veto",false:"False Rowan claim",all:"All views"});
  const photo=field("Training photo",{});
  const detail=append("experiment","p","");
  detail.setAttribute("aria-live","polite");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  const evidence=append("experiment","p","");
  function draw() {
    strip.replaceChildren();
    detail.textContent=evidence.textContent="";
    if (!photo.value) return;
    const r=rows[Number(photo.value)];
    detail.textContent="Ridge · "+(r.ridge||"withheld")+" · Retrieval · "+(r.retrieval||"withheld")+
      " · Same-goat lead "+r.lead.toFixed(4)+" · "+r.sessions+" supporting sessions across "+r.days+" days";
    for (const [title,item] of [["Query",r],["Same goat",r.own],["Nearest rival",r.rival]]) {
      const link=document.createElement("a"),img=document.createElement("img");
      link.href="/api/crops/"+encodeURIComponent(item.id)+"/image";
      img.alt=title+" · "+item.label;
      img.src=link.href;
      link.append(img,img.alt,document.createElement("br"),item.day);
      if (item!==r) link.append(document.createElement("br"),"Similarity "+item.similarity.toFixed(4));
      strip.append(link);
    }
    if (r.ridge) evidence.textContent="Removing one session caused "+r.failed+" of "+r.tested+
      " fits to lose the ridge call. Pair check "+(r.passed?"passed":"withheld the name")+
      ". Scores against each rival · "+Object.entries(r.votes).map(([n,v])=>n+" "+v.toFixed(3)).join(" · ");
  }
  function refresh() {
    photo.replaceChildren();
    rows.forEach((r,i)=>{
      if (goat.value!=="all" && r.label!==goat.value) return;
      const matches={single:(r.ridge===r.label)!==(r.retrieval===r.label),
        wrong:r.ridge && r.ridge===r.retrieval && r.ridge!==r.label,veto:r.ridge && !r.passed,
        false:r.label!=="Rowan" && r.ridge==="Rowan",all:true};
      if (matches[filter.value]) photo.add(new Option((photo.length+1)+" · "+r.day+" · "+r.label,String(i)));
    });
    photo.disabled=!photo.length;
    if (photo.disabled) photo.add(new Option("No matching views",""));
    draw();
  }
  photo.onchange=draw;
  goat.onchange=filter.onchange=refresh;
  refresh();
}

function showLightingCases(rows) {
  const tags={M:"Mesh or posts",S:"Striped light",D:"Deep shade",O:"Other"};
  const controls=append("experiment","div","");
  controls.className="guide-filters";
  function field(title,options) {
    const label=document.createElement("label"),input=document.createElement("select");
    label.append(title,input);
    controls.append(label);
    for (const [k,v] of Object.entries(options)) input.add(new Option(v,k));
    return input;
  }
  const tag=field("Condition",tags);
  const goat=field("Reviewed as",{all:"All goats",...Object.fromEntries([...new Set(rows.map(r=>r.label))].sort().map(n=>[n,n]))});
  const mode=field("Photos",{all:"All",shared:"Rival leads in same condition",recovered:"Recovered match",lost:"Lost match",wrong:"Wrong ridge name"});
  const choice=field("Photo",{});
  const stats=append("experiment","p","");
  const detail=append("experiment","p","");
  detail.setAttribute("aria-live","polite");
  const before=append("experiment","div","");
  const after=append("experiment","div","");
  before.className=after.className="reference-strip";
  function add(strip,r,title) {
    const link=document.createElement("a"),img=document.createElement("img");
    link.href="/api/crops/"+encodeURIComponent(r.id)+"/image";
    img.alt=title+" · "+r.label;
    img.src=link.href;
    link.append(img,img.alt,document.createElement("br"),tags[r.tag],document.createElement("br"),r.day);
    if (r.score!=null) link.append(document.createElement("br"),"Similarity "+r.score.toFixed(4));
    strip.append(link);
  }
  function draw() {
    before.replaceChildren();
    after.replaceChildren();
    detail.textContent="";
    if (!choice.value) return;
    const c=rows[Number(choice.value)];
    detail.textContent="Ridge · "+(c.ridge||"withheld")+". "+c.rival.same+" of "+c.rival.pool+
      " eligible "+c.rival.label+" photos on "+c.rival.day+" share the query condition.";
    add(before,c,"Query");
    add(before,c.own,"Same goat");
    add(before,c.rival,"Rival");
    if (c.complete) {
      add(after,c,"Query");
      add(after,c.own.alternative,"Same goat");
      add(after,c.rival.alternative,"Rival");
    } else detail.append(" Exclusion would remove an identity from the gallery.");
  }
  const loss=c=>c.rival.score>=c.own.score;
  function refresh() {
    const subset=rows.filter(c=>c.tag===tag.value && (goat.value==="all" || c.label===goat.value));
    const mixed=subset.filter(c=>c.rival.same>0 && c.rival.same<c.rival.pool);
    const expected=mixed.reduce((v,c)=>v+c.rival.same/c.rival.pool,0);
    stats.textContent=subset.length+" views · "+subset.filter(loss).length+" rival leads. In "+mixed.length+
      " comparisons with mixed conditions, "+mixed.filter(c=>c.tag===c.rival.tag).length+
      " closest rivals share the condition. Random selection within rival and date would average "+expected.toFixed(1)+".";
    choice.replaceChildren();
    for (const c of subset) {
      const now=c.complete && c.rival.alternative.score>=c.own.alternative.score;
      if (!({all:true,shared:loss(c)&&c.tag===c.rival.tag,recovered:c.complete&&loss(c)&&!now,
          lost:c.complete&&!loss(c)&&now,wrong:c.ridge&&c.ridge!==c.label})[mode.value]) continue;
      choice.add(new Option((choice.length+1)+" · "+c.label+" · "+c.day,String(rows.indexOf(c))));
    }
    choice.disabled=!choice.length;
    if (choice.disabled) choice.add(new Option("No matching views",""));
    draw();
  }
  choice.onchange=draw;
  tag.onchange=goat.onchange=mode.onchange=refresh;
  refresh();
}

function showProjectionCases(rows) {
  const controls=append("experiment","div","");
  controls.className="guide-filters";
  function field(title,options) {
    const label=document.createElement("label"),input=document.createElement("select");
    label.append(title,input);
    controls.append(label);
    for (const [k,v] of Object.entries(options)) input.add(new Option(v,k));
    return input;
  }
  const trial=field("Training",{known:"All goats",unknown:"Query goat omitted"});
  const goat=field("Reviewed as",{all:"All labels",...Object.fromEntries([...new Set(rows.map(r=>r.label))].sort().map(n=>[n,n]))});
  const mode=field("Photos",{new:"New errors",shared:"Shared errors",avoided:"Errors withheld",gain:"New correct calls",lost:"Lost correct calls",all:"All"});
  const choice=field("Photo",{});
  const stats=append("experiment","div","");
  const detail=append("experiment","p","");
  detail.setAttribute("aria-live","polite");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  function draw() {
    strip.replaceChildren();
    detail.textContent="";
    if (!choice.value) return;
    const c=rows[Number(choice.value)];
    const [a,b]=c[trial.value];
    detail.textContent=({S:"Striped light",D:"Deep shade",M:"Mesh or posts",O:"Other"})[c.tag]||"No tag";
    detail.append(" · Original "+(a?.name||"withheld")+" · Projected "+(b?.name||"withheld"));
    for (const [title,r] of [["Query",c],["Original reference",a],["Projected reference",b]]) {
      if (!r) continue;
      const link=document.createElement("a"),img=document.createElement("img");
      link.href="/api/crops/"+encodeURIComponent(r.id)+"/image";
      img.alt=title+" · "+(r.name||r.label);
      img.src=link.href;
      link.append(img,img.alt);
      strip.append(link);
    }
  }
  function refresh() {
    const subset=rows.filter(r=>r[trial.value] && (goat.value==="all" || goat.value===r.label));
    choice.replaceChildren();
    const right=[0,0,0],wrong=[0,0,0];
    for (const r of subset) {
      const [a,b]=r[trial.value].map(p=>p?.name);
      [a,b,a===b?a:null].forEach((n,i)=>{if(n) (n===r.label?right:wrong)[i]++;});
      if (!({new:b&&b!==r.label&&a!==b,shared:a&&a===b&&a!==r.label,avoided:a&&a!==r.label&&!b,
          gain:b===r.label&&a!==b,lost:a===r.label&&a!==b,all:true})[mode.value]) continue;
      choice.add(new Option((choice.length+1)+" · "+r.label+" · "+r.day,String(rows.indexOf(r))));
    }
    stats.replaceChildren();
    ["Original","Projected","Require both"].forEach((name,i)=>{
      const p=document.createElement("p");
      p.textContent=name+" · "+right[i]+" correct · "+wrong[i]+" wrong · "+(subset.length-right[i]-wrong[i])+" withheld";
      stats.append(p);
    });
    choice.disabled=!choice.length;
    if (choice.disabled) choice.add(new Option("No matching views",""));
    draw();
  }
  trial.onchange=goat.onchange=mode.onchange=refresh;
  choice.onchange=draw;
  refresh();
}

function showDetectorNames(data) {
  const controls=append("experiment","div","");
  controls.className="guide-filters";
  function field(title,options) {
    const label=document.createElement("label"),input=document.createElement("select");
    label.append(title,input);
    controls.append(label);
    for (const [k,v] of Object.entries(options)) input.add(new Option(v,k));
    return input;
  }
  const method=field("Identity",{agreement:"Agreement",ridge:"Ridge",daily:"Daily support"});
  const floor=field("Detector score",{raw:"Before holds","0.4":"≥ 0.40","0.5":"≥ 0.50","0.6":"≥ 0.60","0.7":"≥ 0.70","0.8":"≥ 0.80"});
  floor.value="0.4";
  const filter=field("Photos",{wrong:"Wrong names",lost:"Correct calls withheld",negative:"Negative or unknown",all:"All boxes"});
  const photo=field("Example",{});
  const stats=append("experiment","p","");
  const counts=append("experiment","p","");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  function add(parent,id,label) {
    const link=document.createElement("a"),img=document.createElement("img");
    link.href="/api/crops/"+encodeURIComponent(id)+"/image";
    img.alt=label;
    img.src=link.href;
    link.append(img,label);
    parent.append(link);
  }
  function draw() {
    strip.replaceChildren();
    if (!photo.value) return;
    const i=Number(photo.value),r=data.photos[i],calls=data.methods[method.value];
    add(strip,r.id,r.actual+" · "+r.day+" · "+r.score.toFixed(3)+(r.duplicate?" · duplicate":""));
    const p=document.createElement("p");
    p.textContent="Before holds · "+(calls.raw.calls[i]||"withheld")+" · Selected rule · "+(calls[floor.value].calls[i]||"withheld");
    strip.append(p);
  }
  function refresh() {
    const trials=data.methods[method.value],t=trials[floor.value];
    stats.textContent=t.right+" of "+t.targets+" detected targets correctly named · "+t.wrong+" wrong calls";
    counts.textContent=Object.entries(t.goats).map(([n,g])=>n+" "+g.correct+"/"+g.support).join(" · ");
    photo.replaceChildren();
    data.photos.forEach((r,i)=>{
      const call=t.calls[i];
      if (!({wrong:call && call!==r.actual,lost:trials.raw.calls[i]===r.actual && !call,
          negative:!Object.hasOwn(t.goats,r.actual),all:true})[filter.value]) return;
      photo.add(new Option((photo.length+1)+" · "+r.actual+" → "+(call||"—"),String(i)));
    });
    photo.disabled=!photo.length;
    if (photo.disabled) photo.add(new Option("No matching boxes",""));
    draw();
  }
  method.onchange=floor.onchange=filter.onchange=refresh;
  photo.onchange=draw;
  refresh();
  for (const r of data.manual) {
    append("experiment","h4","Manual challenge outside detector results");
    append("experiment","p","Detector boxes on this frame · "+r.proposed+". Agreement on the manually selected crop · "+(r.name||"withheld")+".");
    const row=append("experiment","div","");
    row.className="reference-strip";
    add(row,r.id,r.actual+" · manual crop");
    if (r.reference) add(row,r.reference,r.name+" · reference");
  }
}

function showProjectedPanels(panels) {
  const names={baseline:"Original coat",middle:"Middle band",projected:"Lighting removed"};
  const rules={agreement:"Agreement",ridge:"Kernel ridge",daily:"Daily support"};
  for (const panel of panels) {
    append("experiment","h3",names[panel.arm]);
    showMissing(panel.scores,panel.cases,true);
    if (panel.errors.length) append("experiment","h4","Wrong names with all detections present");
    const strip=append("experiment","div","");
    strip.className="reference-strip";
    for (const r of panel.errors) {
      const link=document.createElement("a"),img=document.createElement("img");
      link.href="/api/crops/"+encodeURIComponent(r.id)+"/image";
      img.alt=r.actual+" → "+r.name;
      img.src=link.href;
      link.append(img,img.alt,document.createElement("br"),r.methods.map(k=>rules[k]).join(", "));
      strip.append(link);
    }
  }
}

function showEdgeReplay(panel) {
  for (const [split,title] of [["train","Training stills"],["validation","Validation stills"]]) {
    const [a,b]=panel.scores[split];
    append("experiment","h4",title+" · "+a.targets+" detected targets");
    append("experiment","p","Correct "+a.correct+" → "+b.correct+" · Wrong "+a.wrong+" → "+b.wrong+
      " · Total simulated wrong name time "+(a.wrong_ms/1000).toFixed(1)+" → "+(b.wrong_ms/1000).toFixed(1)+" s");
  }
  const v=panel.video;
  append("experiment","h4","Recorded clip · "+v.frames+" samples");
  append("experiment","p","Samples with a visible name "+v.shown[0].length+" → "+v.shown[1].length+
    (v.identical?". All recorded decisions matched.":". Decisions changed.")+" Independent annotations are pending.");
  for (const c of panel.changed) {
    append("experiment","h4",c.actual+" · "+(c.actual===c.vote?"Correct name withheld":"Wrong name withheld"));
    const strip=append("experiment","div","");
    strip.className="ear-pair";
    headImage(strip,c.id,"Reviewed crop · "+c.actual,null,null);
    if (c.context) headImage(strip,c.id,"Surrounding view",c.box,null,c.context);
    append("experiment","p","Simulated time showing "+c.vote+" · "+
      c.ticks.map(ts=>(ts.length*panel.step/1000).toFixed(1)+" s").join(" → "));
  }
}

function showBorderMotion(cases) {
  const modes={fixed:"Stationary",jitter:"Alternating",inward:"Moved inward",corrected:"Moved and corrected"};
  const mode=append("experiment","select","");
  mode.setAttribute("aria-label","Scripted movement");
  for (const [k,title] of Object.entries(modes)) mode.add(new Option(title,k));
  mode.value="inward";
  const area=append("experiment","div","");
  area.setAttribute("aria-live","polite");
  function draw() {
    area.replaceChildren();
    cases.forEach((c,i)=>{
      const header=document.createElement("h4");
      header.textContent=(i+1)+" · "+c.actual+" · Initial vote "+c.vote;
      area.append(header);
      c.trials[mode.value].forEach((s,j)=>{
        const p=document.createElement("p");
        const delay=s.correct_delay==null?"no correct name":s.correct_delay+" ms to correct name";
        p.textContent=(j?"Border hold":"Default")+" · "+s.wrong_ms+" ms wrong · "+s.hidden_ms+
          " ms unnamed · "+s.switches+" switches · "+delay;
        area.append(p);
      });
    });
  }
  mode.onchange=draw;
  draw();
}

function showClipEvents(clip) {
  const labels={motion_left:"Left edge movement",motion_right:"Right edge movement",
    motion_top:"Top edge movement",motion_bottom:"Bottom edge movement",inward:"Moving inward",outward:"Moving outward",gap:"Brief detection gap",
    border:"Boundary contact",arrivals:"Several tracks appeared",overlap:"Overlapping boxes",crowd:"Five or more boxes"};
  const status=append("experiment","p","Checking clip availability…");
  const container=append("experiment","div","");
  function link(i,title) {
    const a=document.createElement("a");
    a.href="/clips#clip="+clip.session+"&frame="+i+"&hash="+clip.hashes[i];
    a.textContent=title+" · Frame "+(i+1);
    const p=document.createElement("p");
    p.append(a);
    container.append(p);
  }
  get("/api/clips").then(({data})=>{
    const item=data.find(c=>c.session===clip.session && c.frames===clip.hashes.length);
    if (!item) {
      status.textContent="Recording unavailable or expired. The original event counts remain in this report.";
      return;
    }
    status.textContent=item.reviewed+" of "+item.frames+" frames reviewed. Use the arrow keys to inspect adjacent samples.";
    link(0,"Start review");
    for (const event of clip.events) link(event.frame,labels[event.kind]+" · "+(event.ms/1000).toFixed(2)+" s");
  }).catch(()=>{status.textContent="Unable to check recording availability. Reload to retry.";});
}

function showPairedFit(rows,scope) {
  const edges=scope==="bright-edges";
  const training=edges||scope==="training";
  const titles=edges?[["base","Original colors"],["assisted","Filtered colors"]]:
    [["base","Reviewed only"],["assisted","With suggestions"]];
  const rules=append("experiment","select","");
  rules.setAttribute("aria-label","Paired recognition rule");
  for (const [key,label] of [["agreement","Agreement"],["daily","Daily support"],["ridge","Kernel ridge"]])
    rules.add(new Option(label,key));
  const metrics=append("experiment","div","");
  const filter=append("experiment","select","");
  filter.setAttribute("aria-label",training?"Training replay outcome":"Validation outcome");
  for (const text of ["Errors and withheld","Wrong names","Withheld","Changed","All images"])
    filter.add(new Option(text,text));
  if(edges){rules.value="ridge";filter.value="Changed";}
  const goat=append("experiment","select","");
  goat.setAttribute("aria-label","Reviewed identity");
  goat.add(new Option("All reviewed identities",""));
  for (const name of [...new Set(rows.map(r=>r.actual))].sort()) goat.add(new Option(name,name));
  const summary=append("experiment","div","");
  summary.setAttribute("aria-live","polite");
  const strip=append("experiment","div","");
  strip.className="reference-strip";
  strip.id="paired-fit-images";
  function draw() {
    const group=rows.filter(r=>!goat.value || r.actual===goat.value);
    const pair=r=>r[rules.value];
    const named=r=>!["Unknown","Not a goat"].includes(r.actual);
    const wrong=(r,n)=>n!=="Abstain" && n!==r.actual;
    const withheld=(r,n)=>named(r) && n==="Abstain";
    metrics.replaceChildren();
    const names=["Cosmo","Nova","Newton","Rowan","Dexter"];
    function table(parent,caption,headers) {
      const t=document.createElement("table");
      t.className="motion-table";
      t.createCaption().textContent=caption;
      const head=t.createTHead().insertRow();
      for (const text of headers) {
        const th=document.createElement("th");
        th.scope="col";
        th.textContent=text;
        head.append(th);
      }
      parent.append(t);
      return t.createTBody();
    }
    function line(body,name,values) {
      const tr=body.insertRow(), th=document.createElement("th");
      th.scope="row";
      th.textContent=name;
      tr.append(th);
      for (const value of values) tr.insertCell().textContent=value;
    }
    const body=table(metrics,edges?"Training days · original → filtered colors":(training?"Later training crops":"All validation crops")+" · reviewed only → with suggestions",
      ["Goat","Examples","Precision","Coverage"]);
    for (const name of names) {
      const support=rows.filter(r=>r.actual===name).length;
      function rates(key) {
        const claims=rows.filter(r=>pair(r)[key]===name);
        const hits=claims.filter(r=>r.actual===name).length;
        return [claims.length?hits+"/"+claims.length:"—",support?hits+"/"+support:"—"];
      }
      const before=rates("base"), after=rates("assisted");
      line(body,name,[support,...before.map((v,i)=>v+" → "+after[i])]);
    }
    const matrix=document.createElement("details");
    const heading=document.createElement("summary");
    heading.textContent="Confusion matrices · reviewed identity by predicted name";
    matrix.append(heading);
    for (const [key,title] of titles) {
      const labels=[...names,"Abstain"];
      const body=table(matrix,title,["Reviewed",...labels]);
      for (const actual of [...names,"Unknown","Not a goat"])
        line(body,actual,labels.map(n=>rows.filter(r=>r.actual===actual && pair(r)[key]===n).length));
    }
    metrics.append(matrix);
    summary.replaceChildren();
    strip.replaceChildren();
    for (const [key,title] of titles) {
      const count=test=>group.filter(r=>test(r,pair(r)[key])).length;
      const p=document.createElement("p");
      const support=group.filter(named).length;
      const correct=support?count((r,n)=>r.actual===n)+"/"+support+" correct goat names":"No named targets";
      p.textContent=title+" · "+correct+" · "+count(wrong)+" wrong · "+count(withheld)+" withheld · "+
        count((r,n)=>!named(r) && n==="Abstain")+" correct rejections";
      summary.append(p);
    }
    const selected=group.filter(r=>{
      const {base,assisted}=pair(r);
      const either=test=>test(r,base)||test(r,assisted);
      switch(filter.value) {
        case "Wrong names": return either(wrong);
        case "Withheld": return either(withheld);
        case "Changed": return base!==assisted;
        case "All images": return true;
        default: return either(wrong)||either(withheld);
      }
    });
    const count=document.createElement("p");
    count.textContent=selected.length+" of "+group.length+" images match. Each card shows reviewed identity, then "+(edges?"original → filtered.":"baseline → assisted.");
    summary.append(count);
    for (const r of selected) {
      const {base,assisted}=pair(r);
      headImage(strip,r.id,r.actual+" · "+base+" → "+assisted);
    }
  }
  goat.onchange=rules.onchange=filter.onchange=draw;
  draw();
}

function showWorkerRecovery(data) {
  const titles={control:"Uninterrupted",repeat:"Whole frame repeated",clock:"Changing clock",
    jitter1:"Box shifts 1 px per step",jitter3:"Box shifts 3 px per step",
    region:"Frozen goat region",motion:"Movement outside goat",reencoded:"Movement and JPEG compression"};
  const pick=append("experiment","select","");
  pick.setAttribute("aria-label","Simulated interruption");
  for (const key of new Set(data.groups.map(r=>r.mode))) pick.add(new Option(titles[key],key));
  const detail=append("experiment","div","");
  detail.id="recovery-comparison";
  detail.setAttribute("aria-live","polite");
  const labels={named:"Name shown",stale:"Stale name",reset:"Feed reset",repeated:"Repeated crop",clear:"No name"};
  function draw() {
    detail.replaceChildren();
    const groups=data.groups.filter(r=>r.mode===pick.value);
    const fault=pick.value!=="control";
    for (const group of groups) {
      const row=document.createElement("p");
      const named=group.states.filter(s=>s==="named").length;
      const control=data.groups.find(g=>g.mode==="control" && g.guard===group.guard);
      const baselineQuiet=control && !control.states.slice(data.resume).includes("named");
      const delay=group.returned!=null?group.returned+" ms to return":
        group.stale===data.resume-data.cut?"Never cleared":
        baselineQuiet?"No return · uninterrupted control also unnamed after the freeze window":"No return";
      row.textContent=group.guard+" · "+named+" named outside faults"+
        (fault?" · "+group.stale+"/"+(data.resume-data.cut)+" stale · "+delay:"");
      detail.append(row);
    }
    const t=document.createElement("table");
    t.className="motion-table";
    const head=t.createTHead().insertRow();
    for (const text of ["Time (s)",...groups.map(g=>g.guard)]) {
      const th=document.createElement("th");
      th.textContent=text;
      th.scope="col";
      head.append(th);
    }
    const body=t.createTBody();
    data.times.forEach((ms,i)=>{
      const row=body.insertRow();
      const stamp=row.insertCell();
      stamp.textContent=(ms/1000).toFixed(2);
      if (fault && i>=data.cut && i<data.resume) {
        stamp.textContent+=" · frozen";
        stamp.className="missing";
      }
      for (const group of groups) {
        const cell=row.insertCell();
        const state=group.states[i];
        cell.textContent=labels[state];
        if (state==="stale") cell.className="missing";
      }
    });
    detail.append(t);
  }
  pick.onchange=draw;
  if ([...pick.options].some(o=>o.value==="clock")) pick.value="clock";
  draw();
}

function showMotionControls(data) {
  const target=append("experiment","select","");
  target.setAttribute("aria-label","Subject that stops");
  for (const name of Object.keys(data.targets)) target.add(new Option(name,name));
  const view=append("experiment","div","");
  view.id="paired-motion";
  view.setAttribute("aria-live","polite");
  function draw() {
    view.replaceChildren();
    const name=target.value, group=data.targets[name];
    const note=document.createElement("p");
    note.textContent=name+" pauses after 0.60 s. "+group.other+" moves 6 px per step throughout. Each cell lists "+name+" first and "+group.other+" second.";
    view.append(note);
    const table=document.createElement("table");
    table.className="motion-table";
    const head=table.createTHead().insertRow();
    for (const text of ["Time (s)",name+" step","Global","Global + local"]) {
      const th=document.createElement("th");
      th.scope="col";
      th.textContent=text;
      head.append(th);
    }
    const body=table.createTBody();
    data.steps.forEach((step,i)=>{
      const row=body.insertRow();
      row.insertCell().textContent=(i*.2).toFixed(2);
      row.insertCell().textContent=i===0?"Start":step?step+" px":"Still";
      for (const mode of ["global","local"]) {
        const pair=group.calls[mode][i], cell=row.insertCell();
        cell.textContent=pair.map(v=>({correct:"Correct",clear:"Hidden",wrong:"Wrong"})[v]).join(" / ");
        if (pair.includes("wrong") || (i>=2 && pair.includes("clear"))) cell.className="missing";
      }
    });
    view.append(table);
    const heading=document.createElement("h4");
    heading.textContent="Separate check across "+data.crops[name].total+" reviewed "+name+" crops";
    view.append(heading);
    const note2=document.createElement("p");
    const h=data.crops[name].held;
    note2.textContent="The local check treated "+h[1]+" as frozen after a one-pixel shift and "+h[4]+
      " after a four-pixel shift. With no motion and JPEG quality 72, it correctly held "+h.jpeg72+".";
    view.append(note2);
  }
  target.onchange=draw;
  draw();
}
