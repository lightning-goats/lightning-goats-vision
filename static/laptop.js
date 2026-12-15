"use strict";

const byId = id => document.getElementById(id);

function step(text) {
  const item = document.createElement("li");
  item.textContent = text;
  byId("steps").append(item);
}

async function request(path, data, expected = 200) {
  const options = {signal: AbortSignal.timeout(6000), cache: "no-store"};
  if (data) Object.assign(options, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  });
  const response = await fetch(path, options);
  if (response.status === 409 && expected !== 409) {
    throw Error("The example changed in another window. Check its current label before trying again.");
  }
  if (response.status !== expected) throw Error("Unexpected response from " + path);
  return response.json();
}

function readReplay() {
  return new Promise((resolve, reject) => {
    const events = new EventSource("/api/events");
    let previous;
    function finish(ok) {
      clearTimeout(timer);
      events.close();
      if (ok) resolve();
      else reject(Error("Replay connection failed. Check the dashboard connection."));
    }
    const timer = setTimeout(() => finish(false), 6000);
    events.onerror = () => finish(false);
    events.onmessage = event => {
      try {
        const frame = JSON.parse(event.data);
        if (!Number.isSafeInteger(frame.tick) || !Array.isArray(frame.tracks)) return finish(false);
        if (frame.tick > previous) return finish(true);
        previous = frame.tick;
      } catch { finish(false); }
    };
  });
}

function verify(saved, label, revision) {
  if (saved?.label !== label || saved.revision !== revision) {
    throw Error("Unexpected saved label or revision. Inspect the synthetic example on the dashboard.");
  }
}

async function compareExamples() {
  const reports = (await request("/api/experiments")).filter(run =>
    run.recognition?.synthetic && run.recognition.failures.length);
  const wrong = reports.find(run => run.recognition.failures.some(
    error => error.actual === "Nova" && error.shown === "Cosmo"));
  const sameSet = run => run.recognition.evaluation_set ?? run.recognition.holdout_set;
  const strict = wrong && reports.find(run => run.id !== wrong.id &&
    sameSet(run) && sameSet(run) === sameSet(wrong) &&
    run.recognition.failures.every(error => error.shown === "Abstain"));
  if (!strict) throw Error("Import the two synthetic comparison runs on the Dell first.");
  byId("run-left").replaceChildren(new Option(wrong.title, wrong.id));
  byId("run-right").replaceChildren(new Option(strict.title, strict.id));
  byId("comparison").hidden = false;
  const images = showComparison([wrong, strict], true);
  if (images.length < 2) throw Error("Missing source examples.");
  await Promise.all(images.map(image => image.decode()));
  step("Opened both synthetic runs and decoded " + images.length + " source images.");
}

async function check() {
  const status = byId("outcome");
  byId("check").disabled = true;
  byId("steps").replaceChildren();
  byId("comparison").hidden = true;
  try {
    status.textContent = "Checking saved results and replay…";
    await compareExamples();
    await readReplay();
    step("Received two changing replay frames and closed the connection.");
    const path = "/api/review";
    const {revision} = await request(path);
    status.textContent = "Checking saved edits…";
    verify(await request(path, {label:"Cosmo", revision}), "Cosmo", revision + 1);
    verify(await request(path, {label:"Nova", revision:revision + 1}), "Nova", revision + 2);
    const corrected = await request(path + "/export");
    verify(corrected.samples[0], "Nova", revision + 2);
    step("Saved the correction to Nova.");
    verify(await request(path, {label:"Rowan", revision:revision + 1}, 409), "Nova", revision + 2);
    step("Conflict detected. The Dell rejected a stale edit and kept Nova.");
    verify(await request(path, {action:"undo", revision:revision + 2}), "Cosmo", revision + 3);
    verify(await request(path, {label:"Nova", revision:revision + 3}), "Nova", revision + 4);
    step("Undid the correction and reapplied it.");
    status.textContent = "Reconnecting to the Dell…";
    await readReplay();
    verify(await request(path), "Nova", revision + 4);
    const final = await request(path + "/export");
    verify(final.samples[0], "Nova", revision + 4);
    if (final.samples.length !== 1 || final.training_eligible !== false ||
        final.samples[0].source !== "synthetic" || final.dataset_version === corrected.dataset_version) {
      throw Error("Unexpected synthetic export version.");
    }
    step("Reconnected and verified the updated export " + final.dataset_version.slice(0, 12) + ".");
    status.textContent = "Passed · Nova · revision " + (revision + 4) + ". Inspect the failure examples below.";
  } catch (error) {
    status.textContent = "Incomplete · " + error.message;
  } finally {
    byId("check").disabled = false;
  }
}

byId("check").addEventListener("click", check);
