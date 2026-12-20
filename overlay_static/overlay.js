"use strict";

const canvas = document.querySelector("canvas");
const ctx = canvas.getContext("2d");
const preview = location.protocol === "file:" || location.pathname === "/preview";
const palette = new Map([
  ["Cosmo", "#c598fa"], ["Nova", "#a7d9ff"], ["Newton", "#f7ce83"],
  ["Rowan", "#faafab"], ["Dexter", "#b5e789"],
]);
let geometry;
let ordering;
let active;
let expiryTimer;
let positions = new Map();

const goatNames = new Map([...palette.keys()].map(name => [name.toLowerCase(),name]));
let latestScores;

function previewScores(data, now) {
  // The real output has no score input until upstream reconciliation and sign-off.
  if (!preview || data?.version !== 1 ||
      ![data.revision,data.start_ms,data.generated_ms,data.expires_ms]
        .every(v => Number.isSafeInteger(v) && v >= 0) ||
      data.start_ms > data.generated_ms || data.generated_ms > now ||
      data.expires_ms <= now || data.expires_ms - data.generated_ms > 60000 ||
      !data.sats || typeof data.sats !== "object" || Array.isArray(data.sats) ||
      !Object.entries(data.sats).every(([id,v]) => goatNames.has(id) &&
        (v === null || (Number.isSafeInteger(v) && v >= 0)))) return;
  if (latestScores && data.revision <= latestScores.revision) {
    if (data.revision === latestScores.revision &&
        JSON.stringify(data) !== JSON.stringify(latestScores)) return;
    return latestScores.expires_ms > now ? latestScores : undefined;
  }
  latestScores = data;
  return data;
}

// Place every name before considering extra text. Expansion preserves the pointer
// and fits around all other name tags, previous expansions and protected graphics.
function expandTag(tag, blocked, width, scores) {
  const {track,bounds} = tag;
  if (!scores || goatNames.get(track.goat_id) !== track.name) return track.name;
  const amount = scores.sats[track.goat_id];
  if (amount == null) return track.name;
  const label = track.name + " · ⚡ " + amount.toLocaleString("en-US") + " sats";
  const w = ctx.measureText(label).width + 18;
  const [x,y,base,h] = bounds;
  let left = 1, right = width - 1;
  for (const other of blocked) {
    if (other === bounds || other[1] >= y+h || other[1]+other[3] <= y) continue;
    if (other[0] >= x+base) right = Math.min(right,other[0]-1);
    else left = Math.max(left,other[0]+other[2]+1);
  }
  if (right-left < w) return track.name;
  bounds[0] = Math.max(left,Math.min(right-w,x+(base-w)/2));
  bounds[2] = w;
  return label;
}

function clear() {
  clearTimeout(expiryTimer);
  active = undefined;
  positions.clear();
}

function rect(value) {
  return Array.isArray(value) && value.length === 4 &&
    value.every((part) => Number.isFinite(part) && part >= 0 && part <= 1) &&
    value[2] > 0 && value[3] > 0 &&
    value[0] + value[2] <= 1.000001 && value[1] + value[3] <= 1.000001;
}

// Nearby goats share the earliest deadline, including chains of neighbors.
function trackExpiries(packet, previous) {
  if (!geometry?.five_hz_guard) return packet.tracks.map(()=>packet.expires_ms);
  const dt = packet.frame_ms - previous?.frame_ms;
  const ends = packet.tracks.map(track => {
    let budget = geometry.track_expiry_ms ?? 300;
    if (geometry.motion_limit && previous?.epoch === packet.epoch && dt >= 150 && dt <= 250 &&
        Array.isArray(previous.tracks)) {
      const prior = previous.tracks.find(p => p?.id === track.id && p.name === track.name && rect(p.box));
      if (prior) {
        const [x,y,w,h] = track.box, [a,b,c,d] = prior.box;
        const travel = Math.max(Math.abs(x+w/2-a-c/2)/w,Math.abs(y-b)/h);
        if (travel > 0) budget = Math.min(budget,Math.max(1,Math.floor(.45*dt/travel)));
      }
    }
    return Math.min(packet.expires_ms,packet.frame_ms+budget);
  });
  const pairs = [];
  packet.tracks.forEach(({box:[x,y,w,h]},i) => {
    for (let j=i+1;j<ends.length;j++) {
      const [a,b,c,d] = packet.tracks[j].box;
      if (Math.abs(x+w/2-a-c/2) <= .75*(w+c) && Math.abs(y+h/2-b-d/2) <= .75*(h+d))
        pairs.push([i,j]);
    }
  });
  for (let pass=1;pass<ends.length;pass++) {
    for (const [i,j] of pairs) ends[i]=ends[j]=Math.min(ends[i],ends[j],packet.frame_ms+200);
  }
  return geometry.track_expiry_ms ? ends : ends.map(()=>Math.min(...ends));
}

function scheduleExpiry(accepted) {
  if (active!==accepted || !accepted.tracks.length) return;
  const next=Math.min(...accepted.tracks.map(t=>t.deadline));
  expiryTimer=setTimeout(()=>{
    if (active!==accepted) return;
    renderFrame(performance.now());
    scheduleExpiry(accepted);
  }, Math.max(1,Math.ceil(next-performance.now())));
}

function accept(packet) {
  const now = Date.now();
  if (!packet || packet.version !== 1 || packet.simulated !== preview ||
      typeof packet.epoch !== "string" || !packet.epoch || packet.epoch.length > 64 ||
      ![packet.epoch_ms, packet.seq, packet.frame_ms, packet.expires_ms]
        .every((value) => Number.isSafeInteger(value) && value >= 0) ||
      packet.epoch_ms > packet.frame_ms || packet.frame_ms > now + 100 ||
      packet.expires_ms <= now || packet.expires_ms <= packet.frame_ms ||
      packet.expires_ms - packet.frame_ms > 850) return;
  if (ordering && packet.epoch === ordering.epoch) {
    if (packet.epoch_ms !== ordering.epoch_ms || packet.seq <= ordering.seq ||
        packet.frame_ms < ordering.frame_ms) return;
  } else {
    if (ordering && packet.epoch_ms <= ordering.epoch_ms) return;
    clear();
    latestScores = undefined;
  }
  const previousPacket = ordering;
  ordering = packet;
  // Consume this sequence even if its transient exclusions are unusable.
  // A delayed packet must not restore a label over an animation.
  const reserved = packet.reserved === undefined && !geometry?.require_dynamic ? [] : packet.reserved;
  if (!Array.isArray(reserved) || reserved.length > 16 || !reserved.every(rect)) return clear();
  if (!Array.isArray(packet.tracks) || packet.tracks.length > 5) return clear();
  const ids = new Set();
  const names = new Set();
  for (const track of packet.tracks) {
    if (!track || typeof track.id !== "string" || !track.id || track.id.length > 64 ||
        !palette.has(track.name) || !rect(track.box) || ids.has(track.id) || names.has(track.name)) return clear();
    ids.add(track.id);
    names.add(track.name);
  }
  const ends = trackExpiries(packet,previousPacket);
  const received = performance.now();
  const deadline = end => received + Math.min(850,end-now);
  const tracks = packet.tracks.map((t,i)=>({...t,until:ends[i],deadline:deadline(ends[i])}))
    .filter(t=>t.until>now);
  if (packet.tracks.length && !tracks.length) return clear();
  const expiry = ends.length ? Math.max(...ends) : packet.expires_ms;
  active = {...packet, tracks, expires_ms:expiry, reserved, scores: previewScores(packet.scores, now),
    deadline: deadline(expiry)};
  clearTimeout(expiryTimer);
  if (!tracks.length) positions.clear();
  else scheduleExpiry(active);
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

function renderFrame(timestamp) {
  const scale = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
  }
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const now = Date.now();
  if (active && (timestamp >= active.deadline || now >= active.expires_ms)) clear();
  if (active?.tracks.length) {
    active.tracks=active.tracks.filter(t=>timestamp<t.deadline && now<t.until);
    if (!active.tracks.length) clear();
  }
  if (geometry && width && height) {
    // Allow for antialiasing where a normalized boundary falls between device pixels.
    const blocked = geometry.reserved.concat(active?.reserved ?? []).map(([x, y, w, h]) =>
      [x * width - 2, y * height - 2, w * width + 4, h * height + 4]);
    const size = Math.max(12, Math.min(28, Math.round(width / 70)));
    const occupied = new Map();
    const tags = [];
    const pointer = 6;
    if (preview) blocked.push([4,4,179,30]);
    ctx.font = `bold ${size}px system-ui`;
    ctx.textAlign = "center";
    const heightTag = size + 12;
    for (const track of active?.tracks ?? []) {
      const target = anchor(track.box);
      if (!target) continue;
      const previous = positions.get(track.id) ?? target;
      // Limit smoothing lag during crossings. A tag must follow its own current box.
      const dx = previous[0] - target[0], dy = previous[1] - target[1];
      const distance = Math.hypot(dx * width, dy * height);
      const bodyWidth = track.box[2] * geometry.scene[2] / geometry.crop[2] * width;
      const bodyHeight = track.box[3] * geometry.scene[3] / geometry.crop[3] * height;
      const lag = Math.min(0.78, Math.min(18, width * 0.01, bodyWidth/4, bodyHeight/4) / (distance || 1));
      const x = target[0] + dx * lag;
      const y = target[1] + dy * lag;
      occupied.set(track.id, [x, y]);
      const w = ctx.measureText(track.name).width + 18;
      const preferred = Math.max(1, Math.min(width - w - 1, x * width - w / 2));
      const tolerance = Math.min(32, bodyWidth / 4);
      // Raise only enough to clear an actual edge. Don't point from beyond one body height.
      const maxRise = Math.min(bodyHeight, 2 * (heightTag + pointer));
      const desired = Math.min(y, target[1]) * height;
      const levels = [desired];
      for (const [,by] of blocked) {
        if (by <= desired && by >= target[1] * height - maxRise) levels.push(by);
      }
      levels.sort((a,b) => b-a);
      for (const level of levels) {
        const top = level - heightTag - pointer;
        if (top < 0 || level > height) continue;
        // Try the closest clear edge of a blocker before raising the tag.
        const edges = [preferred];
        for (const [bx, by, bw, bh] of blocked) {
          if (top < by + bh && top + heightTag + pointer > by) edges.push(bx - w - 1, bx + bw + 1);
        }
        edges.sort((a,b) => Math.abs(a-preferred) - Math.abs(b-preferred));
        const tipAt = left => Math.max(left + pointer, Math.min(left + w - pointer, x * width));
        const left = edges.find(candidate => candidate >= 1 && candidate + w < width &&
          Math.abs(tipAt(candidate) - target[0]*width) <= Math.max(pointer + 1,tolerance) &&
          !blocked.some(other => overlaps(other, [candidate, top, w, heightTag + pointer])));
        if (left === undefined) continue;
        const bounds = [left, top, w, heightTag + pointer];
        blocked.push(bounds);
        tags.push({track,bounds,tip:tipAt(left)});
        break;
      }
    }
    const scores = active?.scores?.expires_ms > Date.now() ? active.scores : undefined;
    for (const tag of tags) {
      const label = expandTag(tag,blocked,width,scores);
      const {track,tip,bounds:[left,top,w]} = tag;
      ctx.fillStyle = "#172019";
      ctx.fillRect(left, top, w, heightTag);
      ctx.fillStyle = palette.get(track.name);
      ctx.fillRect(left, top + heightTag - 2, w, 2);
      ctx.beginPath();
      ctx.moveTo(tip - pointer, top + heightTag);
      ctx.lineTo(tip + pointer, top + heightTag);
      ctx.lineTo(tip, top + heightTag + pointer);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, left + w / 2, top + heightTag - 7);
    }
    positions = occupied;
    if (preview) {
      // Permit local measurement of the packet actually painted, including empty frames.
      if (active) canvas.dataset.sample = JSON.stringify([active.epoch,active.seq,active.frame_ms]);
      else delete canvas.dataset.sample;
      ctx.fillStyle = "#172019";
      ctx.fillRect(6, 6, 175, 26);
      ctx.fillStyle = "#fff0a6";
      ctx.font = "bold 13px system-ui";
      ctx.textAlign = "left";
      ctx.fillText("SIMULATION · PRIVATE", 13, 24);
    }
  }
}

function draw(timestamp) {
  renderFrame(timestamp);
  requestAnimationFrame(draw);
}
