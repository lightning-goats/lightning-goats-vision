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

function subscribe() {
  const path = preview ? "/preview-stream" : "/stream";
  const socket = new WebSocket("ws://" + location.host + path);
  socket.onmessage = event => {
    try {
      const packet = JSON.parse(event.data);
      if (packet === null) clear();
      else accept(packet);
    } catch { clear(); }
  };
  socket.onclose = () => {
    clear();
    setTimeout(start, 500);
  };
}

async function start() {
  try {
    const response = await fetch("/geometry", {signal: AbortSignal.timeout(1500)});
    if (!response.ok) throw Error();
    const configured = await response.json();
    if (!rect(configured.crop) || !rect(configured.scene) || typeof configured.mirror !== "boolean" ||
        (configured.track_expiry_ms !== undefined && (!configured.five_hz_guard ||
          ![200,300].includes(configured.track_expiry_ms))) ||
        (configured.motion_limit !== undefined && (typeof configured.motion_limit !== "boolean" ||
          (configured.motion_limit && !configured.five_hz_guard))) ||
        (configured.five_hz_guard !== undefined && typeof configured.five_hz_guard !== "boolean") ||
        (configured.require_dynamic !== undefined && typeof configured.require_dynamic !== "boolean") ||
        !Array.isArray(configured.reserved) || !configured.reserved.every(rect)) return;
    geometry = configured;
    if (response.headers.get("X-Overlay-Updates") === "websocket") subscribe();
    else poll();
  } catch {
    clear();
    setTimeout(start, 1000);
  }
}
start();
requestAnimationFrame(draw);
