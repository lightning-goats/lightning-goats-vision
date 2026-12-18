"use strict";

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
      make("summary", "Leave one goat out · validation", panel);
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
    const confusion = make("details", "");
    make("summary", "Confusion counts by expected identity", confusion);
    for (const [actual, guesses] of Object.entries(metrics.confusion)) {
      const nonzero = Object.entries(guesses).filter(([, count]) => count)
        .map(([name, count]) => `${name} ${count}`);
      make("p", `${actual} → ${nonzero.join(", ") || "no samples"}`, confusion);
    }
    const failures = make("details", "");
    failures.open = inspect;
    make("summary", `Failure examples (${metrics.failure_count} total)`, failures);
    for (const failure of metrics.failures) {
      const row = make("p", `${failure.actual} → ${failure.shown} · `, failures);
      const link = make("a", "Open crop", row);
      link.href = "/api/crops/" + encodeURIComponent(failure.crop_id) + "/image";
      if (failure.reference_id) {
        row.append(" · ");
        const ref = make("a", "Closest " + failure.shown + " example", row);
        ref.href = "/api/crops/" + encodeURIComponent(failure.reference_id) + "/image";
        row.append(" · margin " + failure.margin.toFixed(3));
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
