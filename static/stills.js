"use strict";

(() => {
  const browser = byId("still-browser");
  const select = byId("still-choice");
  const message = byId("still-message");
  const canvas = byId("still-canvas");
  const ctx = canvas.getContext("2d");
  const conditions = byId("still-conditions");
  let previous = 0;
  let next = 0;
  let canGoBack = false;
  let more = false;
  let busy = false;
  let source;
  let drag;
  let box;
  const endpoint = () => "/api/stills/" + encodeURIComponent(select.value);

  for (const name of ["near", "far", "side", "front", "shadow", "group", "partial", "feeding"]) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = name;
    label.append(input, " " + name);
    conditions.append(label);
  }

  function buttons() {
    byId("still-newer").disabled = busy || !canGoBack;
    byId("still-older").disabled = busy || !more;
    byId("still-refresh").disabled = busy;
    select.disabled = busy || !select.length;
    conditions.disabled = busy || !source;
    byId("still-add").disabled = busy || !box || !!drag;
    byId("still-reset").disabled = busy || !box;
  }

  function draw() {
    if (!source) return;
    ctx.drawImage(source, 0, 0);
    if (!box) return;
    const [x, y, right, bottom] = box;
    for (const [width, color] of [[5, "#12241b"], [2, "#ffdf71"]]) {
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.strokeRect(x, y, right - x, bottom - y);
    }
  }

  function reset() {
    box = drag = undefined;
    for (const input of conditions.querySelectorAll("input")) input.checked = false;
    draw();
    buttons();
  }

  async function load(page) {
    if (busy) return;
    busy = true;
    canvas.hidden = true;
    source = undefined;
    reset();
    message.textContent = "Loading saved still…";
    try {
      if (page !== undefined) {
        const {data} = await get("/api/stills?offset=" + page, {signal: AbortSignal.timeout(4000)});
        select.replaceChildren(...data.items.map(item =>
          new Option(new Date(item.received).toLocaleString() + " · Channel " + item.channel, item.id)));
        previous = data.previous;
        canGoBack = page > 0;
        more = data.more;
        next = page + data.items.length;
      }
      if (!select.length) {
        message.textContent = "No saved stills on this page.";
        return;
      }
      const image = new Image();
      image.src = endpoint();
      await image.decode();
      source = image;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      canvas.hidden = false;
      draw();
      message.textContent = "Saved still · Dell receipt time shown above. Select one goat at a time.";
    } catch {
      message.textContent = "Image unavailable or busy. Refresh to retry.";
    } finally {
      busy = false;
      buttons();
    }
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    const scale = (x, length, size) => Math.round(Math.min(1, Math.max(0, x / length)) * size);
    return [scale(event.clientX - rect.left, rect.width, canvas.width),
            scale(event.clientY - rect.top, rect.height, canvas.height)];
  }

  canvas.addEventListener("pointerdown", (event) => {
    if (busy || !source || drag || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    box = undefined;
    drag = {id: event.pointerId, start: point(event)};
    draw();
    buttons();
  });
  function move(event) {
    if (!drag || event.pointerId !== drag.id) return;
    const [ax, ay] = drag.start;
    const [bx, by] = point(event);
    box = [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
    draw();
  }
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", (event) => {
    if (drag?.id !== event.pointerId) return;
    move(event);
    drag = undefined;
    if (box[2] - box[0] < 4 || box[3] - box[1] < 4) reset();
    buttons();
  });
  canvas.addEventListener("lostpointercapture", () => { if (drag) reset(); });
  byId("still-add").addEventListener("click", async () => {
    if (busy || !box || !source || drag) return;
    if (saving || loadingQueue || disconnected) {
      message.textContent = "Wait for Dataset review to reconnect or finish saving.";
      return;
    }
    busy = true;
    buttons();
    message.textContent = "Saving selection…";
    try {
      const response = await fetch(endpoint(), {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          box: box.map((n, i) => Math.round(n * 10000 / (i % 2 ? canvas.height : canvas.width))),
          conditions: [...conditions.querySelectorAll(":checked")].map(input => input.value),
        }), signal: AbortSignal.timeout(5000),
      });
      const result = await response.json();
      if (!response.ok) {
        message.textContent = result.error;
        return;
      }
      message.textContent = result.added ? "Added to review." : "Reopened matching crop. Saved details preserved.";
      reset();
      loadSummary();
      if (saving || loadingQueue || disconnected) return;
      if (![...queue.options].some(item => item.value === result.id)) {
        queue.add(new Option("Selected camera crop · outside current list", result.id));
      }
      queue.value = result.id;
      selectCrop();
      location.hash = "review";
      byId("review").scrollIntoView();
    } catch {
      message.textContent = "Save unconfirmed. Retry the same box to reopen a saved crop.";
    } finally {
      busy = false;
      buttons();
    }
  });

  byId("still-refresh").addEventListener("click", () => load(0));
  byId("still-newer").addEventListener("click", () => load(previous));
  byId("still-older").addEventListener("click", () => load(next));
  byId("still-reset").addEventListener("click", reset);
  select.addEventListener("change", () => load());
  browser.addEventListener("toggle", () => { if (browser.open && !source) load(0); });
  function openLink() {
    if (location.hash === "#stills") browser.open = true;
  }
  window.addEventListener("hashchange", openLink);
  openLink();
})();
