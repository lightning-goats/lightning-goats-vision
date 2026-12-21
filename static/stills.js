"use strict";

(() => {
  const browser = byId("still-browser");
  const select = byId("still-choice");
  const filter = byId("still-filter");
  const validating = () => ["hourly","validation"].includes(filter.value);
  const message = byId("still-message");
  const canvas = byId("still-canvas");
  const ctx = canvas.getContext("2d");
  const viewport = byId("still-window");
  const zoom = byId("still-zoom");

  // Enlarge only the display. Box coordinates always refer to the entire bitmap.
  function magnify(scale, x = .5, y = .5) {
    zoom.value = String(scale);
    viewport.classList.toggle("enlarged", scale > 1);
    canvas.style.width = (scale * 100) + "%";
    viewport.scrollLeft = x * canvas.clientWidth - viewport.clientWidth / 2;
    viewport.scrollTop = y * canvas.clientHeight - viewport.clientHeight / 2;
  }
  zoom.onchange = () => {
    const x = (viewport.scrollLeft + viewport.clientWidth/2) / canvas.clientWidth;
    const y = (viewport.scrollTop + viewport.clientHeight/2) / canvas.clientHeight;
    magnify(Number(zoom.value), x, y);
  };
  const conditions = byId("still-conditions");
  let previous = 0;
  let next = 0;
  let canGoBack = false;
  let more = false;
  let busy = false;
  let source;
  let drag;
  let box;
  let scene;
  let dirty = false;
  const editor = byId("scene-editor");
  const errorToggle = byId("show-errors");
  const errors = () => filter.value === "errors" && !dirty && !box && !drag && scene?.errors;
  const normalized = () => box.map((n, i) => Math.round(n * 10000 / (i % 2 ? canvas.height : canvas.width)));
  const endpoint = () => "/api/stills/" + encodeURIComponent(select.value);

  for (const name of ["near", "far", "side", "front", "shadow", "group", "partial", "feeding", "resting", "mesh"]) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = name;
    label.append(input, " " + name);
    conditions.append(label);
  }

  // Only an unchanged staged rectangle carries the crop reference to the save.
  const outlineSources = new WeakMap();
  function overlapsHalf(a,b) {
    const w = Math.max(0, Math.min(a[2],b[2]) - Math.max(a[0],b[0]));
    const h = Math.max(0, Math.min(a[3],b[3]) - Math.max(a[1],b[1]));
    const area = r => (r[2]-r[0]) * (r[3]-r[1]);
    return 3*w*h >= area(a)+area(b);
  }

  function buttons() {
    const locked = busy || !scene || !source || !!drag;
    zoom.disabled = busy || !source || !!drag;
    const batch = filter.value === "drafts";
    const issues = errors();
    byId("error-guide").hidden = !issues;
    byId("error-counts").textContent = issues ?
      "Saved cutoff " + issues.threshold.toFixed(2) + " · missed goats " + (issues.missed.join(", ") || "none") +
      " · " + issues.unmatched.length + " unmatched boxes · " + issues.merges.length + " possible merges" : "";
    const links = byId("guide-links");
    links.replaceChildren();
    byId("scene-guides").hidden = !scene?.guides?.length;
    for (const [i,guide] of (scene?.guides || []).entries()) {
      const inspect = document.createElement("button");
      inspect.textContent = "Inspect crop " + (i+1);
      inspect.disabled = locked || dirty || !!box || saving || loadingQueue;
      inspect.onclick = () => openForReview(guide.id);
      const focus = document.createElement("button");
      focus.textContent = "Zoom to outline " + (i+1);
      focus.disabled = locked;
      focus.onclick = () => {
        const [x,y,r,b] = guide.box;
        const [w,h] = scene.frame_size;
        const height = viewport.clientWidth * canvas.height / canvas.width;
        const scale = [3,2].find(n => n*(r-x)/w <= .92 && n*height*(b-y)/h <= innerHeight*.6);
        magnify(scale || 1, (x+r)/(2*w), (y+b)/(2*h));
        viewport.focus({preventScroll:true});
      };
      links.append(inspect, focus);
      const revision = scene.guide_revisions?.[guide.id];
      if (!Number.isInteger(revision) || validating()) continue;
      const rect = guide.box.map((n,k) => Math.round(n*10000/scene.frame_size[k%2]));
      const occupied = scene.boxes.some(r => overlapsHalf(r,rect));
      const stage = document.createElement("button");
      stage.textContent = occupied ? "Outline " + (i+1) + " overlaps a box" : "Stage outline " + (i+1);
      stage.disabled = locked || !!box || occupied || scene.boxes.length >= 8;
      stage.onclick = () => {
        outlineSources.set(rect, [guide.id,revision]);
        scene.boxes.push(rect);
        dirty = true;
        editor.open = true;
        reset();
        message.textContent = "Outline staged. Check the whole scene, then save all boxes or undo the last box.";
      };
      links.append(stage);
    }
    byId("draft-tools").hidden = !batch;
    byId("scene-suggestion").hidden = batch || !scene?.draft || dirty;
    byId("scene-draft").disabled = locked || dirty || !!box || !scene?.draft;
    const boxList = byId("scene-boxes");
    boxList.replaceChildren();
    for (const [index] of (scene?.boxes || []).entries()) {
      const remove = document.createElement("button");
      remove.textContent = "Remove " + (index + 1);
      remove.disabled = locked;
      remove.onclick = () => {
        scene.boxes.splice(index, 1);
        dirty = true;
        reset();
      };
      const group = document.createElement("span");
      if (scene.state === "complete" && !dirty) {
        const reviewTarget = document.createElement("button");
        reviewTarget.textContent = "Review goat " + (index + 1);
        reviewTarget.disabled = locked || !!box;
        reviewTarget.onclick = () => openTarget({scene_revision: scene.revision, scene_number: index + 1});
        group.append(reviewTarget);
      }
      if (box && !locked) {
        const replace = document.createElement("button");
        replace.textContent = "Replace " + (index + 1);
        replace.onclick = () => {
          scene.boxes[index] = normalized();
          dirty = true;
          reset();
        };
        group.append(replace);
      }
      group.append(remove);
      boxList.append(group);
    }
    byId("scene-add").disabled = locked || !box || scene.boxes.length >= 8;
    byId("scene-undo").disabled = locked || !scene.boxes.length;
    byId("scene-save").disabled = locked || !!box || !dirty || !scene.boxes.length;
    byId("draft-load").disabled = byId("scene-draft").disabled;
    byId("draft-save").disabled = byId("scene-save").disabled;
    byId("draft-skip").textContent = dirty || box ? "Discard and skip" : "Skip scene";
    byId("draft-skip").disabled = busy || !!drag || !select.length;
    byId("scene-empty").disabled = locked || !!box || !!scene.boxes.length || scene.state === "empty";
    byId("scene-clear").disabled = locked || dirty || scene.state === "unreviewed";
    byId("scene-reload").disabled = busy || !source;
    byId("scene-state").textContent = !scene ? (source ? "Scene review unavailable. Reload to retry." : "Open a saved image to review.") :
      (dirty ? "Unsaved" : scene.state + " · revision " + scene.revision) + " · " + scene.boxes.length + " boxes" + (scene.assisted ? " · draft-assisted" : "");
    byId("still-newer").disabled = busy || !canGoBack;
    byId("still-older").disabled = busy || !more;
    byId("still-refresh").disabled = busy;
    filter.disabled = busy || dirty || !!drag || !!box;
    select.disabled = busy || !select.length;
    conditions.disabled = busy || !source;
    byId("still-add").disabled = busy || !box || !!drag;
    byId("still-reset").disabled = busy || !box;
    if (dirty || drag || box) {
      for (const control of [select, byId("still-newer"), byId("still-older"), byId("still-refresh")]) control.disabled = true;
    }
  }

  function draw() {
    if (!source) return;
    ctx.drawImage(source, 0, 0);
    if (scene?.guides) {
      const [w,h] = scene.frame_size;
      ctx.save();
      ctx.strokeStyle = "#ff77c7";
      ctx.lineWidth = 3;
      ctx.setLineDash([7,4]);
      for (const {box:[x,y,r,b]} of scene.guides) {
        ctx.strokeRect(x*canvas.width/w, y*canvas.height/h,
          (r-x)*canvas.width/w, (b-y)*canvas.height/h);
      }
      ctx.restore();
    }
    const issues = errorToggle.checked && errors();
    if (scene && (editor.open || issues)) {
      ctx.lineWidth = 3;
      let number = 0;
      for (const [x, y, r, b] of scene.boxes) {
        ctx.strokeStyle = issues && issues.missed.includes(number+1) ? "#ffad43" : "#28f5d1";
        ctx.strokeRect(x * canvas.width / 10000, y * canvas.height / 10000,
          (r-x) * canvas.width / 10000, (b-y) * canvas.height / 10000);
        const left = Math.min(canvas.width-24, x * canvas.width / 10000);
        const top = Math.min(canvas.height-24, y * canvas.height / 10000);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fillRect(left, top, 24, 24);
        ctx.fillStyle = "#12241b";
        ctx.font = "bold 17px sans-serif";
        ctx.fillText(String(++number), left+6, top+18);

      }
    }
    if (issues) {
      const [w,h] = scene.frame_size;
      ctx.save();
      for (const [boxes,color,dashes] of [[issues.unmatched,"white",[8,4]],[issues.merges,"#cb91ff",[4,8]]]) {
        ctx.setLineDash(dashes);
        for (const [x,y,r,b] of boxes) {
          for (const [stroke,width] of [["#15121a",5],[color,3]]) {
            ctx.strokeStyle = stroke;
            ctx.lineWidth = width;
            ctx.strokeRect(x*canvas.width/w,y*canvas.height/h,(r-x)*canvas.width/w,(b-y)*canvas.height/h);
          }
        }
      }
      ctx.restore();
    }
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

  let linkedDrafts;
  async function draftBatch() {
    const matches = new Map();
    let offset = 0;
    for (let n=0; n<12; n++) {
      const {data} = await get("/api/stills?mode=drafts&offset="+offset,
        {signal: AbortSignal.timeout(4000)});
      if (data.mode !== "drafts") throw Error("Draft filter unavailable");
      for (const item of data.items) {
        const key = item.session.slice(0,16);
        if (!item.draft || item.scene !== "unreviewed" || !linkedDrafts.includes(key)) continue;
        if (matches.has(key) && matches.get(key).id !== item.id) throw Error("Ambiguous draft");
        matches.set(key,item);
      }
      if (!data.more || matches.size === linkedDrafts.length) break;
      offset += data.items.length;
    }
    return {data:{mode:"drafts",previous:0,more:false,
      items:linkedDrafts.map(key=>matches.get(key)).filter(Boolean)}};
  }

  async function load(page) {
    if (busy) return;
    busy = true;
    canvas.hidden = true;
    magnify(1);
    source = scene = undefined;
    dirty = false;
    reset();
    message.textContent = "Loading saved still…";
    try {
      if (page !== undefined) {
        select.replaceChildren();
        more = canGoBack = false;
        const {data} = linkedDrafts ? await draftBatch() : await get("/api/stills?offset=" + page + "&mode=" + filter.value, {signal: AbortSignal.timeout(4000)});
        if (filter.value !== "all" && filter.value !== data.mode) throw new Error("Filter unavailable");
        select.replaceChildren(...data.items.map(item =>
          new Option(new Date(item.received).toLocaleString() + " · Channel " + item.channel +
            (item.draft ? " · Draft available" : item.scene !== "unreviewed" ? " · " + item.scene : ""), item.id)));
        previous = data.previous;
        canGoBack = page > 0;
        more = data.more;
        next = page + data.items.length;
      }
      if (linkedDrafts && !select.length) {
        message.textContent = "No linked drafts available. They may be reviewed, expired or outside the first 12 pages.";
        return;
      }
      if (!select.length) {
        if (validating()) {
          message.textContent = filter.value === "hourly" ?
            "No pending hourly samples on this page. Choose Unreviewed validation stills for all remaining scenes." :
            "No unreviewed validation stills on this page.";
          return;
        }
        if (filter.value === "errors") {
          message.textContent = "No reviewed training stills with saved detector errors on this page.";
          return;
        }
        if (filter.value === "omissions") {
          message.textContent = "No named crops outside saved training boxes on this page.";
          return;
        }
        message.textContent = filter.value === "drafts" ? "No more drafts on this page. Refresh to revisit skipped scenes." : filter.value === "misses" ? "No unreviewed training stills with zero detections on this page." : "No saved stills on this page.";
        return;
      }
      const image = new Image();
      image.src = endpoint();
      await image.decode();
      try {
        scene = (await get(endpoint() + "/scene", {signal: AbortSignal.timeout(4000)})).data;
      } catch {
        scene = undefined;
      }
      source = image;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      canvas.hidden = false;
      draw();
      message.textContent = validating() ?
        (filter.value === "hourly" ? "Latest eligible receipt per UTC hour. " : "") +
        "Validation · Mark every visible goat or confirm an empty scene. Detector suggestions are hidden." :
        filter.value === "errors" ?
        (scene?.errors ? "Compare saved predictions with the numbered review boxes." : "Refresh to check the latest review.") :
        filter.value === "omissions" ?
        (scene?.guides ? "Check the outlined area before editing." : "Refresh to check the latest review.") :
        filter.value === "drafts" ?
        (scene?.draft ? "Load the draft to inspect its boxes." : "Draft unavailable. Skip or refresh the list.") :
        filter.value === "misses" ?
        "No detections. Check behind mesh and along both edges before confirming an empty scene." :
        "Saved still · Dell receipt time shown above. Select one goat at a time.";
      if (linkedDrafts) message.textContent = "Linked drafts · " + select.length + " remaining. " + message.textContent;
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
  byId("still-add").addEventListener("click", () => {
    if (box) openTarget({box: normalized()});
  });

  async function openTarget(target) {
    if (busy || !source || drag) return;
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
          ...target,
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
      openForReview(result.id);
    } catch {
      message.textContent = "Save unconfirmed. Retry the same box to reopen a saved crop.";
    } finally {
      busy = false;
      buttons();
    }
  }

  editor.addEventListener("toggle", draw);
  errorToggle.addEventListener("change", draw);
  byId("scene-draft").onclick = () => {
    scene.boxes = scene.draft.map(rect => rect.slice());
    scene.assisted = true;
    dirty = true;
    reset();
    message.textContent = "Draft loaded. Check each numbered box and add any missing goats before saving.";
  };
  byId("scene-add").onclick = () => {
    scene.boxes.push(normalized());
    dirty = true;
    reset();
  };
  byId("scene-undo").onclick = () => {
    scene.boxes.pop();
    dirty = true;
    reset();
  };
  byId("scene-reload").onclick = () => load();
  function advance() {
    if (busy || !select.length) return;
    select.remove(select.selectedIndex);
    if (select.length) {
      select.selectedIndex = 0;
      load();
    } else if (more) {
      load(next);
    } else {
      source = scene = undefined;
      canvas.hidden = true;
      dirty = false;
      reset();
      message.textContent = "End of this page. Refresh to revisit skipped scenes or load remaining drafts.";
    }
  }
  byId("draft-load").onclick = () => {
    editor.open = true;
    byId("scene-draft").click();
  };
  byId("draft-skip").onclick = advance;
  byId("draft-save").onclick = async () => { if (await saveScene("complete", true)) advance(); };
  async function saveScene(state, proceed = false) {
    if (busy || !source || !scene) return;
    busy = true;
    buttons();
    try {
      const outlines = state === "complete" ?
        Object.fromEntries(scene.boxes.filter(r => outlineSources.has(r)).map(r => outlineSources.get(r))) : {};
      const response = await fetch(endpoint() + "/scene", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({revision: scene.revision, ...(Object.keys(outlines).length ? {outlines} : {}), assisted: !!scene.assisted, boxes: state === "complete" ? scene.boxes : [], state}),
        signal: AbortSignal.timeout(5000),
      });
      const data = await response.json();
      if (!response.ok) {
        message.textContent = data.error;
        return;
      }
      if (filter.value === "drafts" && scene.revision === 0) next--;
      if (filter.value === "omissions") next += Number(!!data.guides) - Number(!!scene.guides);
      if (filter.value === "errors") next += Number(!!data.errors) - Number(!!scene.errors);
      // Both queries count only unreviewed receipts. A save removes one
      // from the current page and withdrawing that review restores it.
      if (["misses","validation","hourly"].includes(filter.value)) {
        next += Number(state === "unreviewed") - Number(scene.state === "unreviewed");
      }
      scene = data;
      const choice = select.selectedOptions[0];
      choice.text = choice.text.replace(/ · (Draft available|complete|empty)$/, "") +
        (state === "unreviewed" ? "" : " · " + state);
      loadSummary();
      dirty = false;
      reset();
      if (data.guides?.length) {
        editor.open = true;
        message.textContent = "Scene saved. A named crop falls outside the boxes. Check the pink outlines before fitting.";
        return false;
      }
      if (proceed) {
        return true;
      }
      message.textContent = ["misses","validation","hourly"].includes(filter.value) && state !== "unreviewed" ?
        "Scene saved. Refresh to remove reviewed stills from this list." :
        "Scene saved. Identity reviews are unchanged.";
    } catch {
      message.textContent = "Save unconfirmed. Reload the scene to verify.";
    } finally {
      busy = false;
      buttons();
    }
  }
  byId("scene-save").onclick = () => saveScene("complete");
  byId("scene-empty").onclick = () => saveScene("empty");
  byId("scene-clear").onclick = () => saveScene("unreviewed");

  filter.addEventListener("change", () => {
    linkedDrafts = undefined;
    if (filter.value !== "all") editor.open = true;
    load(0);
  });
  byId("still-refresh").addEventListener("click", () => load(0));
  byId("still-newer").addEventListener("click", () => load(previous));
  byId("still-older").addEventListener("click", () => load(next));
  byId("still-reset").addEventListener("click", reset);
  select.addEventListener("change", () => load());
  browser.addEventListener("toggle", () => { if (browser.open && !source) load(0); });
  function openLink() {
    if (location.hash === "#stills") browser.open = true;
    const batch = /^#drafts=([a-f0-9]{16}(?:,[a-f0-9]{16}){0,11})$/.exec(location.hash);
    if (!batch && !["#misses","#drafts","#omissions","#errors","#validation","#hourly"].includes(location.hash)) return;
    browser.open = true;
    browser.scrollIntoView();
    if (filter.disabled || busy || dirty || drag || box) return;
    linkedDrafts = batch ? [...new Set(batch[1].split(","))] : undefined;
    filter.value = batch ? "drafts" : location.hash.slice(1);
    editor.open = true;
    load(0);
  }
  window.addEventListener("hashchange", openLink);
  openLink();
})();
