"use strict";

function compareContexts(panel, failure) {
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Compare both views in context";
  details.append(summary);
  panel.append(details);
  let pending;
  details.addEventListener("toggle", () => {
    pending?.abort();
    details.replaceChildren(summary);
    if (!details.open) return;
    pending = new AbortController();
    const signal = AbortSignal.any([pending.signal, AbortSignal.timeout(5000)]);
    for (const [id, role, label] of [[failure.crop_id, "Query", failure.actual],
                                     [failure.reference_id, "Reference", failure.shown]]) {
      const caption = role + " · " + label;
      const figure = document.createElement("figure");
      figure.className = "comparison-context";
      const title = document.createElement("figcaption");
      title.textContent = caption;
      const status = document.createElement("span");
      status.textContent = "Loading…";
      figure.append(title, status);
      details.append(figure);
      const path = "/api/crops/" + encodeURIComponent(id);
      fetch(path, {signal, cache:"no-store"}).then(response => {
        if (!response.ok) throw new Error();
        return response.json();
      }).then(data => {
        if (!figure.isConnected || signal.aborted) return;
        if (data.label !== label) title.append(" · now " + (data.label || "unreviewed"));
        if (data.recording_day) title.append(" · " + data.recording_day);
        const meta = data.provenance;
        const rect = data.has_context && meta?.context_box;
        const box = meta?.box;
        const valid = a => Array.isArray(a) && a.length === 4 && a.every(Number.isFinite);
        const marked = valid(rect) && valid(box) && [0,1].every(i =>
          rect[i] <= box[i] && box[i] < box[i+2] && box[i+2] <= rect[i+2]);
        const frame = document.createElement("div");
        const image = document.createElement("img");
        image.alt = caption;
        image.onerror = () => { status.textContent = "Image unavailable"; frame.remove(); };
        image.onload = () => { status.textContent = marked ? "" : "Crop only · no marked context"; };
        frame.append(image);
        if (marked) {
          const target = document.createElement("span");
          const width = rect[2] - rect[0], height = rect[3] - rect[1];
          target.style.left = 100 * (box[0]-rect[0])/width + "%";
          target.style.top = 100 * (box[1]-rect[1])/height + "%";
          target.style.width = 100 * (box[2]-box[0])/width + "%";
          target.style.height = 100 * (box[3]-box[1])/height + "%";
          frame.append(target);
        }
        figure.append(frame);
        image.src = path + (marked ? "/context" : "/image");
      }).catch(() => { status.textContent = "View unavailable · reopen to retry"; });
    }
  });
}

function cropInterval(correct, total) {
  if (!Number.isInteger(total) || total <= 0 || !Number.isInteger(correct) ||
      correct < 0 || correct > total) return "Unavailable";
  const z = 1.959963984540054;
  const p = correct / total;
  const center = correct + z*z/2;
  const radius = z*Math.sqrt(correct*(1-p) + z*z/4);
  const bound = value => (Math.max(0,Math.min(1,value/(total+z*z)))*100).toFixed(1) + "%";
  return correct + "/" + total + " (" + bound(center-radius) + "–" + bound(center+radius) + ")";
}

function showEvidence(metrics, make) {
  const panel = make("details", "");
  make("summary", "Sample counts and uncertainty", panel);
  make("p", "Each fraction counts correct names. Precision uses all claims of that name. " +
    "Coverage uses reviewed examples of that goat. The 95% Wilson ranges assume independent crops. " +
    "Repeated views can make them too narrow. Independent encounters are unverified.", panel);
  for (const [name,data] of Object.entries(metrics.per_goat)) {
    const evidence = metrics.evidence?.[name];
    const p = make("p","",panel);
    make("strong", name, p);
    p.append(" · precision " + cropInterval(data.correct,data.named) +
      " · coverage " + cropInterval(data.correct,data.support));
    if (evidence) {
      for (const [title,group] of [["Reviewed",evidence.targets],["Claims",evidence.claims]]) {
        make("br","",p);
        p.append(title + " · " + group.sessions + " sessions · " + group.days + " days" +
          (group.hour_spaced == null ? "" : " · " + group.hour_spaced + " at least one hour apart"));
      }
      if (data.named) {
        make("br","",p);
        p.append("Nearest matches · " + evidence.nearest_examples + " examples across " +
          evidence.nearest_days + " days · most frequent used for " + evidence.most_reused +
          " of " + data.named + " claims");
      }
    }
  }
}

function showComparison(runs, inspect = false) {
  const images = [];
  const selected = ["run-left", "run-right"].map((id) => runs.find((run) => run.id === byId(id).value));
  const [left, right] = selected.map((run) => run.recognition);
  const same = (left.split ?? "holdout") === (right.split ?? "holdout") &&
    left.synthetic === right.synthetic &&
    (left.evaluation_set ?? left.holdout_set) === (right.evaluation_set ?? right.holdout_set);
  byId("comparison-state").textContent = same
    ? "Same evaluation crop IDs and annotations" : "Different evaluation sets · compare with caution";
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
    if (metrics.unknown_usable !== undefined) {
      make("p", "Unknown and negative crops with usable features · " +
        percent(metrics.unknown_crop_rejection) + " rejected out of " + metrics.unknown_usable);
    }
    if (metrics.omitted_identity) {
      const panel = make("details", "");
      panel.open = true;
      make("summary", "Leave one goat out · " + (metrics.split ?? "holdout"), panel);
      make("p", "Each trial omits one goat from training. A correct rejection leaves that goat unnamed. Counts exclude missing features.", panel);
      for (const [name, fold] of Object.entries(metrics.omitted_identity)) {
        if (fold.skipped) {
          make("p", name + " · " + fold.skipped, panel);
          continue;
        }
        const row = make("p", "", panel);
        make("strong", name + " omitted", row);
        row.append(" · rejected " + fold.rejected + " of " + fold.usable +
          " · sessions " + fold.sessions + " · days " + fold.days +
          " · other goats correctly named " + fold.known_correct + " of " + fold.known_support);
        for (const miss of fold.failures) {
          const link = make("a", name + " → " + miss.shown + " · inspect crop", make("p", "", panel));
          link.href = "/api/crops/" + encodeURIComponent(miss.crop_id) + "/image";
        }
      }
    }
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
    showEvidence(metrics, make);
    const confusion = make("details", "");
    make("summary", "Confusion counts by expected identity", confusion);
    for (const [actual, guesses] of Object.entries(metrics.confusion)) {
      const nonzero = Object.entries(guesses).filter(([, count]) => count)
        .map(([name, count]) => `${name} ${count}`);
      make("p", `${actual} → ${nonzero.join(", ") || "no samples"}`, confusion);
    }
    const failures = make("details", "");
    failures.open = inspect;
    failures.addEventListener("toggle", () => {
      if (!failures.open) {
        for (const pair of failures.querySelectorAll("details[open]")) pair.open = false;
      }
    });
    make("summary", `Failure examples (${metrics.failure_count} total)`, failures);
    for (const failure of metrics.failures) {
      const row = make("div", `${failure.actual} → ${failure.shown} · `, failures);
      const link = make("a", "Open crop", row);
      link.href = "/api/crops/" + encodeURIComponent(failure.crop_id) + "/image";
      if (failure.reference_id) {
        row.append(" · ");
        const ref = make("a", "Closest " + failure.shown + " example", row);
        ref.href = "/api/crops/" + encodeURIComponent(failure.reference_id) + "/image";
        row.append(" · margin " + failure.margin.toFixed(3));
        compareContexts(row, failure);
      }
      if (inspect) {
        const image = make("img", "", row);
        image.alt = failure.actual + " source crop";
        image.src = link.href;
        images.push(image);
      }
    }
  }
  return images;
}
