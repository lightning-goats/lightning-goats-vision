"use strict";

const canvas = document.querySelector("canvas");
const ctx = canvas.getContext("2d");
const preview = location.pathname === "/preview";
const palette = new Map([
  ["Cosmo", "#c598fa"], ["Nova", "#a7d9ff"], ["Newton", "#f7ce83"],
  ["Rowan", "#faafab"], ["Dexter", "#b5e789"],
]);
let geometry;
let ordering;
let active;
let positions = new Map();

function clear() {
  active = undefined;
  positions.clear();
}

function rect(value) {
  return Array.isArray(value) && value.length === 4 &&
    value.every((part) => Number.isFinite(part) && part >= 0 && part <= 1) &&
    value[2] > 0 && value[3] > 0 &&
    value[0] + value[2] <= 1.000001 && value[1] + value[3] <= 1.000001;
}

function accept(packet) {
  const now = Date.now();
  if (!packet || packet.version !== 1 || packet.simulated !== preview ||
      typeof packet.epoch !== "string" || !packet.epoch || packet.epoch.length > 64 ||
      ![packet.epoch_ms, packet.seq, packet.frame_ms, packet.expires_ms]
        .every((value) => Number.isSafeInteger(value) && value >= 0) ||
      packet.epoch_ms > packet.frame_ms || packet.frame_ms > now + 100 ||
      packet.expires_ms <= now || packet.expires_ms <= packet.frame_ms ||
      packet.expires_ms - packet.frame_ms > 850 ||
      !Array.isArray(packet.tracks) || packet.tracks.length > 5) return;
  const ids = new Set();
  const names = new Set();
  for (const track of packet.tracks) {
    if (!track || typeof track.id !== "string" || !track.id || track.id.length > 64 ||
        !palette.has(track.name) || !rect(track.box) || ids.has(track.id) || names.has(track.name)) return;
    ids.add(track.id);
    names.add(track.name);
  }
  if (ordering && packet.epoch === ordering.epoch) {
    if (packet.epoch_ms !== ordering.epoch_ms || packet.seq <= ordering.seq ||
        packet.frame_ms < ordering.frame_ms) return;
  } else {
    if (ordering && packet.epoch_ms <= ordering.epoch_ms) return;
    clear();
  }
  ordering = packet;
  active = {...packet, deadline: performance.now() + Math.min(850, packet.expires_ms - now)};
  if (!packet.tracks.length) positions.clear();
}

function anchor(box) {
  const [cx, cy, cw, ch] = geometry.crop;
  const [sx, sy, sw, sh] = geometry.scene;
  let x = (box[0] + box[2] / 2 - cx) / cw;
  const y = (box[1] - cy) / ch;
  if (x < 0 || x > 1 || y < 0 || y > 1) return;
  if (geometry.mirror) x = 1 - x;
  return [sx + x * sw, sy + y * sh];
}

function overlaps(a, b) {
  return a[0] < b[0] + b[2] && a[0] + a[2] > b[0] &&
    a[1] < b[1] + b[3] && a[1] + a[3] > b[1];
}

function draw(timestamp) {
  const scale = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
  }
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (active && (timestamp >= active.deadline || Date.now() >= active.expires_ms)) clear();
  if (geometry && width && height) {
    const blocked = geometry.reserved.map(([x, y, w, h]) => [x * width, y * height, w * width, h * height]);
    const size = Math.max(12, Math.min(28, Math.round(width / 70)));
    const occupied = new Map();
    ctx.font = `bold ${size}px system-ui`;
    ctx.textAlign = "center";
    const heightTag = size + 12;
    for (const track of active?.tracks ?? []) {
      const target = anchor(track.box);
      if (!target) continue;
      const previous = positions.get(track.id) ?? target;
      const x = previous[0] * 0.78 + target[0] * 0.22;
      const y = previous[1] * 0.78 + target[1] * 0.22;
      occupied.set(track.id, [x, y]);
      const w = ctx.measureText(track.name).width + 18;
      const left = Math.max(1, Math.min(width - w - 1, x * width - w / 2));
      const pointer = 6;
      for (const row of [0, 1, 2]) {
        const top = y * height - (row + 1) * (heightTag + pointer);
        const bounds = [left, top, w, heightTag + pointer];
        if (top < 0 || left + w > width || top + heightTag + pointer > height ||
            blocked.some((other) => overlaps(other, bounds))) continue;
        blocked.push(bounds);
        ctx.fillStyle = "#172019";
        ctx.fillRect(left, top, w, heightTag);
        ctx.fillStyle = palette.get(track.name);
        ctx.fillRect(left, top + heightTag - 2, w, 2);
        const tip = Math.max(left + pointer, Math.min(left + w - pointer, x * width));
        ctx.beginPath();
        ctx.moveTo(tip - pointer, top + heightTag);
        ctx.lineTo(tip + pointer, top + heightTag);
        ctx.lineTo(tip, top + heightTag + pointer);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.fillText(track.name, left + w / 2, top + heightTag - 7);
        break;
      }
    }
    positions = occupied;
    if (preview) {
      ctx.fillStyle = "#172019";
      ctx.fillRect(6, 6, 175, 26);
      ctx.fillStyle = "#fff0a6";
      ctx.font = "bold 13px system-ui";
      ctx.textAlign = "left";
      ctx.fillText("SIMULATION · PRIVATE", 13, 24);
    }
  }
  requestAnimationFrame(draw);
}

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
      !Array.isArray(configured.reserved) || !configured.reserved.every(rect)) return;
  geometry = configured;
  poll();
}).catch(clear);
requestAnimationFrame(draw);
