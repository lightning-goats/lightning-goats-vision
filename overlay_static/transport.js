"use strict";

async function poll() {
  try {
    const response = await fetch(preview ? "/preview-snapshot" : "/snapshot",
                                 {signal: AbortSignal.timeout(400)});
    if (response.status === 204) clear();
    else if (response.ok) accept(await response.json());
  } catch {
    // The local deadline also clears the most recent frame if transport stalls.
  }
  setTimeout(poll, 100);
}

fetch("/geometry").then((response) => response.json()).then((configured) => {
  if (!rect(configured.crop) || !rect(configured.scene) || typeof configured.mirror !== "boolean" ||
      (configured.require_dynamic !== undefined && typeof configured.require_dynamic !== "boolean") ||
      !Array.isArray(configured.reserved) || !configured.reserved.every(rect)) return;
  geometry = configured;
  poll();
}).catch(clear);
requestAnimationFrame(draw);
