# Lightning Goats Vision · Master goal v1.2

**Mission for the Dell coding agent**  
Build, test and operate a local service that places a stable, readable name above each confidently identified goat in the Lightning Goats livestream. A viewer should be able to follow Cosmo, Nova, Newton, Rowan and Dexter around the pen. When evidence is weak, leave the goat unnamed. Protect the broadcast above all else.

**Operator workflow** — Host the dashboard on the Dell. Make it usable from the development laptop in a standard browser for labeling goats and comparing training results. This is a core deliverable starting in M0, independent of optional HOME integration.

**First action** — Read this goal, inspect the checkout and host without changing the stream, then build a runnable local dashboard and replay demonstration with synthetic tracks. Establish a measured OBS-only baseline before adding live inference. Continue through the milestones below, recording evidence as you go. A plan alone does not complete a milestone.

## 1. Scope and operating rules

- Keep this project independent of the Lightning Goats payment application. Vision may read a camera stream, consume a display-only goat score snapshot and supply a transparent browser source. It has no authority over payments, balances, QR codes, feeding decisions, motors or other actuators.
- Preserve the current camera configuration, OBS source, output resolution, NVENC settings, audio, existing overlays and broadcast destinations. Never restart OBS, interrupt a broadcast or change production scenes as an experiment. Test with replay and an isolated preview. Coordinate the first public enablement with the operator.
- Run locally without cloud inference, paid APIs or a dependency on HOME. The operator must be able to disable vision immediately and keep streaming. Failure of any vision component must leave the original program usable.
- Start with reversible work in this repository and an isolated environment. Keep moving on independent tasks when camera access, verified labels or a deployment decision is missing. Record the exact dependency and the smallest action needed. Never mark unrun hardware tests as passed.
- Keep local-only information out of this public repository. Use placeholders for addresses and secrets. Exclude footage, crops, labels, models, databases, local configuration, logs and machine-specific reports from Git. Use synthetic fixtures or explicitly approved samples for public tests.

## 2. Deployment context and design

The intended host is a Dell XPS 15 9570 running Ubuntu with an i7-8750H, 16 GB RAM, GTX 1050 Ti and 256 GB SSD. OBS uses NVENC. The INSTAR IN-9408 2K offers independent RTSP profiles. Treat profile assignments, available disk, GPU memory, driver compatibility and spare capacity as facts to measure on site.

| Component | Starting design | What to verify |
| --- | --- | --- |
| Camera reader | FFmpeg, independent RTSP input, no audio | Probe configured profiles privately. Prefer 720p if adequate. Check framing, latency, reconnects and camera load. |
| Detection | Small goat-capable detector, initially around 640 px input at 5 inferences/s | Benchmark accuracy, latency and resource use on the Dell. Check actual model classes. |
| Tracking | Compare a simple motion tracker with BoT-SORT or equivalent | Measure crossings, occlusion recovery and identity switches. |
| Recognition | Small classifier or embedding model over individual crops | Compare to a simple baseline. Calibrate rejection of unfamiliar and ambiguous animals. |
| Local application | Python virtual environment, SQLite, FastAPI, WebSocket | Pin a reproducible stack and keep operator actions separate from the read-only overlay. |
| Rendering | Transparent HTML/CSS/JS OBS browser source, 1920 × 1080 starting canvas | Match actual scene transform and output. Target 30 fps animation independently of inference. |
| Operation | User-level systemd services where practical | Bounded restarts, clean shutdown, resource limits and reproducible rollback. |

Use the simplest stack that passes the tests. Verify runtime support for the actual Pascal GPU with a real inference smoke test before choosing CUDA packages. Check CPU inference and hardware-assisted decode alternatives, including Intel Quick Sync if available. Avoid host driver changes in the initial deployment. Check licensing for code, model weights and distribution before adopting dependencies. Document exact working versions and fallbacks.

**Data flow** — Keep the existing camera → OBS → livestream path intact. A second camera connection feeds decode → latest frame → detection → tracking → identity decision → local WebSocket → transparent OBS layer. Run training outside broadcast hours or on a separate suitable machine. Import versioned models locally. Keep raw frames off the overlay channel.

## 3. Deliver in verifiable milestones

### M0 · Make progress visible

Create a README with one-command local startup, an example configuration, ignore rules, dependency lock, tests and a Dell-hosted dashboard with private access from the development laptop as described in section 4. Provide a deterministic replay with synthetic tracks for all five names, crossings, missing data and a disconnected renderer. Label simulation prominently and keep it isolated from live output.

**Exit** — A fresh checkout can run tests and display a moving preview without a camera, GPU, OBS or credentials. The dashboard shows the current milestone, next experiment and which results are still unknown. Demonstrate a remote review with a synthetic crop and sample experiment from the development laptop. Track an unavailable second device as pending verification.

### M1 · Establish the broadcast budget

Record Ubuntu, CPU and GPU capabilities, OBS version and actual encoder, decode paths, available memory, storage and thermal behavior. Use existing read-only OBS statistics or operator-exported stats. Avoid enabling new remote control interfaces. Measure normal streaming first, then add the camera reader alone, then inference, tracking and rendering incrementally. Use the same scene, output settings and comparable activity. Include warm-up and sustained operation.

Probe only the supplied camera and configured profiles. INSTAR documents paths `/livestream/11`, `/livestream/12` and `/livestream/13`. Verify their actual dimensions, codec, frame rate, field of view and availability. Do not assume a particular mapping. Compare the chosen feed against the OBS image using fixed landmarks.

**Exit** — Publish a local comparison of the baseline and each tested stage, including unavailable measurements, the selected profile and a safe initial operating rate. If live access is blocked, continue with replay and leave live validation pending.

### M2 · Detect goats and collect useful examples

Test pretrained detection on representative footage. Confirm that goats are detected at the shed, fence, feeder and far end of the pen. Measure misses, false detections and merged boxes in crowded scenes. Fine-tune a goat detector if needed. Sample empty scenes and difficult negatives as well as goats.

Build an operator review queue with crop, optional context, timestamp, track history, keyboard shortcuts, correction, undo, skip and bulk review of coherent track segments. Split mixed tracks before applying a label. Offer **Cosmo, Nova, Newton, Rowan, Dexter, Unknown, Not a goat** and an ambiguous/defer action.

- Nova has white markings on his ears and face. Cosmo appeared solid black in the initial view. Treat these as clues. A hidden face is insufficient evidence for Cosmo.
- Obtain verified examples for Newton, Rowan and Dexter. Never infer identity from the order of names, position in the pen or elimination.
- Aim initially for 200–500 diverse verified crops per goat, adjusting based on measured learning curves. Prefer different days, poses, distances, lighting, fence shadows, partial views and group feedings over adjacent frames.
- Prioritize novel, uncertain and conflicting cases while sampling confident predictions for audit. Deduplicate near-identical frames. If using high-resolution snapshots, verify time and spatial correspondence before attaching a label.
- Record provenance, label revisions and dataset versions. Keep model suggestions distinct from verified labels. Bound storage by bytes and age, reserve disk space for OBS, and stop collection before exhausting it. Preserve reviewed data and flag retention decisions to the operator.

**Exit** — From the development laptop, review a sample, correct its identity, undo and reapply the correction, then verify that the Dell exports the intended label in the next dataset version. Demonstrate duplicate suppression, disk limits and recoverable labels. Show verified counts and remaining gaps for every goat.

### M3 · Identify individuals and test generalization

Split by recording session and day before extracting training and test examples. Keep related tracks and near-duplicates together. Reserve untouched evaluation days and challenging clips. Never train on the final holdout or use it to tune thresholds. Test unknown rejection with genuinely ambiguous examples and a leave-one-goat-out experiment where feasible.

Train reproducibly. Log dataset manifest, code revision, model checksum, random seed, configuration, runtime, metrics and comparison to the current best model. Evaluate per-goat confusion, precision, coverage, detection recall and abstention. Check for shortcuts such as background, camera location or time of day. Inspect the worst mistakes. Allow a reviewed training job to be queued, paused or cancelled. Promote models explicitly and keep the previous working version.

**Exit** — Open two runs side by side on the development laptop and inspect a misclassification with its source crop. Provide a reproducible comparison on unseen sessions, including failures and support counts for each goat. Only identities that pass the release criteria may appear in a public candidate.

### M4 · Keep names attached to the right animals

Separate temporary track IDs from persistent goat IDs. Require consistent evidence over multiple observations before displaying a name. Use confidence margins and hysteresis to reduce flicker. Enforce one visible instance of each name. Suppress conflicting assignments. Never force all five names into a scene.

On overlap, track loss, a camera cut, reconnect or prolonged occlusion, drop unreliable identities and require fresh evidence. Re-evaluate active tracks periodically. Test two similar goats crossing, goats turning away, animals entering together, a single goat leaving and returning, and all five crowding the feeder.

**Exit** — Replay annotated scenarios and report identity switches, incorrect name duration, duplicate names, time to reacquire and time spent unnamed. Save local links to representative failures.

### M5 · Render and synchronize the overlay

Expose a read-only local overlay URL independently of the dashboard. Publish versioned complete snapshots with stream epoch, increasing sequence, frame timestamp, expiry, normalized boxes, track IDs and approved display names. Specify time units, coordinate origin and clock mapping. Reject late packets and clear state on epoch change. Send empty snapshots when appropriate. A browser-side watchdog must clear labels even when the producer stops sending.

Undo detector padding and resizing before converting to normalized camera coordinates. Map through measured crop, scale, mirror and offsets into the OBS scene. Compare movement in both streams using recorded reference events. Measure end-to-end timing, compensate stable offsets in the vision path, discard queued old frames and hide late labels. Leave the primary camera path unchanged.

Render compact, legible, high-contrast tags above the upper center of each goat with a small pointer. Use stable colors, smooth short movements, clamp to frame edges, resolve collisions and reserve configurable regions for Lightning and Cashu QR codes, the top banner, bottom bar and payment animations. Suppress a tag if no clear placement exists. Keep all other pixels transparent.

**Exit** — Inspect a private composite at stream resolution and mobile size. Verify placement during motion, crossings and scene changes. Test disconnection, service termination, reload, missing heartbeats, out-of-order messages and restart. No stale or simulated name may remain on air.

Reserve an optional score beside the name in the tag layout and replay tests (M8). Use the persistent goat ID as the join key. Ship name-only tags while score tracking is unavailable.

### M6 · Shadow operation, release and rollback

Run live inference privately with public tags disabled. Compare matched OBS-only and vision-enabled windows. Record at least two representative sessions on different days, including one sustained run of at least an hour and a busy feeding period. Test fault recovery using replay or an isolated preview. Avoid injecting faults into the live broadcast.

Use bounded buffers, latest-frame processing, backoff on reconnect and a resource governor. Reduce sampling first, stop optional capture next, then suspend inference and clear labels if pressure continues. Resume only after a stable recovery interval. Show the cause and current mode. A manual disable must persist across restarts.

Provide an operator runbook covering installation, private preview, adding a separate browser source, switching on labels, immediate disable, log inspection, model rollback, service removal and restoring the original scene. Rehearse rollback. Obtain operator sign-off for first public activation, monitor the first live session and record results.

**Exit** — The operator can disable tags in one action. Stopping vision leaves OBS, payments and the feeder working independently. Record release revision, model, configuration, report links and rollback outcome. Distinguish preview-ready, approved and live-verified states.

### M7 · Optional HOME integration and analytics

After the overlay is stable, offer opt-in MQTT publication for openHAB. Document a versioned topic and payload contract for availability, last seen, confident presence, observation time and feeder-zone visits. Use expiry and distinguish unknown or offline from confirmed absence. Publish no images by default. Test broker outage and recovery without affecting the overlay. Treat zone visits as observations only. They cannot establish feed consumption or authorize a feeding. Keep this extension outside the core release decision.

### M8 · Show each goat’s wallet score in its tag

**Future feature** — A viewer should see a tag such as `Nova · ⚡ 1,250 sats` when Nova is confidently identified and his score is current. The number here is illustrative. Score tracking is pending. Build layout support and synthetic tests during M5. Deliver the live feature when the payment service supplies verified scores, independently of M7 and the core name-tag release.

**Proposed scoring rule** — Confirm the definition and start date with the operator before publishing scores. Start with cumulative whole sats credited to each goat’s address since the agreed start. Feeding and payouts leave this total unchanged. Label it as support received in the dashboard. Keep it distinct from spendable balances, shared feeder progress, CyberHerd member points and recognition confidence.

**Payment-side handoff**

- [Lightning Goats address registry](https://github.com/lightning-goats/lightning-goats/blob/main/docs/architecture/lightning-address-registry.md) describes a shared feeder pool. The [credit ledger](https://github.com/lightning-goats/lightning-goats/blob/main/src/ledger/credit.rs) preserves the paid address and links verified receipts to credits. Have Lightning Goats own the aggregate for `cosmo`, `nova`, `newton`, `rowan` and `dexter`. Count each eligible posted contribution once using its durable receipt identity. Include zaps and Cashu only where the credited payment has explicit goat attribution. Exclude generic herd payments, unrelated credits, pending requests and ambiguous records. Never infer a recipient from camera activity.
- [Cashu Address Server payment state](https://github.com/lightning-goats/cashu-address-server/blob/main/docs/payment-state.md) documents address routing and settlement. If CAS handles a goat address in future, reconcile its payment with the corresponding Lightning Goats credit upstream. A zap receipt, proof delivery, retry or second observation of the same payment adds no extra score. Test two distinct equal payments as well as duplicate delivery. Do not assume five separate CAS wallets exist.
- Audit historical coverage before any backfill. If only partial history is reliable, use a documented common start date. Rebuild totals from authoritative records after corrections. Keep existing payment routing, feeder accounting and wallet behavior unchanged. Record the upstream dependency and proposed contract in the dashboard. No payment-service change is required to launch names.

**Display contract** — Request a versioned, read-only snapshot with a revision, generation time, expiry, scoring start and per-goat integer sats or null. Publish only approved aggregate data. Keep payment journals, wallet keys, proofs, payer information and transaction identifiers outside vision. Fetch asynchronously on the Dell with bounded retries. Replace totals from snapshots, ignore older revisions and never sum updates in the renderer.

Show a verified zero only when explicitly supplied. For disabled, missing, stale, invalid or unavailable scores, display the name alone. Remove both name and score immediately when identity becomes uncertain. Rebind on track changes and never transfer a cached score between goats. Prioritize the name when space is tight. Protect QR codes and payment graphics. A score outage must never delay tracking or interrupt OBS.

**Exit** — Verify all five mappings against upstream totals. Replay crossings, score changes, reconnects, stale and out-of-order data, missing versus zero values and a source outage. Confirm names remain usable and no score follows the wrong goat. Check readability on mobile and in OBS preview. Record the agreed rule, coverage dates and reconciliation results before enabling live scores.

## 4. Dell-hosted dashboard and remote review

Serve a canonical operator page on an available loopback port and document the URL. Use local assets, persistent state, UTC timestamps with local display and stable links to runs. The page must work with the camera offline. Refresh from actual service state, test results and recorded experiments. Distinguish measured, estimated, simulated, stale and unavailable values.

### Access from the development laptop

Use an SSH local port forward over an existing authorized network route as the default. The dashboard stays bound to Dell loopback. Give the operator a single command or launcher and a bookmarkable URL. For example, with dashboard port 8790 on the Dell and an existing SSH alias named `dell`, run this on the development laptop.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8791:127.0.0.1:8790 dell
```

Open `http://127.0.0.1:8791/` on that laptop. Substitute verified available ports and the configured SSH destination in the private handoff. Document how to start, stop and reconnect, resolve port conflicts and verify access. If SSH or routing is unavailable, report the missing prerequisite and continue local work. Do not expose a public endpoint or change firewall, router or SSH settings as a workaround.

- Keep the review UI, images, reports, API and live updates on the same browser origin using relative links. Verify WebSocket or event-stream updates through the tunnel. Do not require a checkout, mounted filesystem, camera credentials or training runtime on the laptop.
- Separate the review service from the OBS overlay and administrative controls. Permit annotation edits and read-only experiment inspection through the review service. Keep model promotion, deployment, training controls and broadcast changes on the Dell. Enforce this separation server-side.
- The Dell owns the dataset and run history. Acknowledge a saved label only after durable storage. Show pending, saved, failed and conflicting edits. Use revision checks to avoid overwriting another review. After a disconnect, mark data stale, refresh authoritative state and resume the queue without silently dropping or duplicating edits.
- Show the crop and optional context with keyboard labeling for all five goats, Unknown, Not a goat and defer. Support filtering by identity, uncertainty and review status. Show progress and corrections. For each run, include learning curves where available, per-goat support, precision, coverage, confusion matrix, failure examples and comparison with the active model. Flag different evaluation sets.
- Serve bounded thumbnails and load full context on demand. Test remote browsing during shadow operation. Closing the browser or tunnel must leave inference, OBS, training jobs and saved work intact.

### Project record

| View | Questions it must answer |
| --- | --- |
| Overview | What works today? What changed, what is blocked, what comes next and when was the last update? |
| Roadmap | Which exit tests passed, failed or remain unrun? Where are the supporting commits and reports? |
| Wallet scores | Which totals are verified, what period do they cover, when did they refresh and why is a score hidden? Distinguish untracked from zero. |
| Live preview | Which goats are visible, which labels were withheld and why? How old is the current frame? |
| Dataset | Who needs more examples? Which conditions are missing? What is awaiting review and how much disk remains? |
| Experiments | What hypothesis was tested? Which model, dataset and settings ran? Did accuracy, coverage, latency or power improve? |
| Broadcast health | What changed versus baseline? Show rendering and encoding lag separately from network drops, resource use, temperature, throttling and reconnects. |
| Operations | Is the system in replay, shadow, preview, live or disabled mode? Which model is active? How can the operator stop it or recover? |

Persist each run with status, command or reproducible recipe, revision, timestamps, input manifest, outputs, decision and next step. Preserve failed and interrupted runs. Separate local operator controls from public output, require deliberate actions for model changes and keep the read-only overlay unable to change state. Test restart persistence and stale indicators.

## 5. Initial acceptance criteria

These are engineering targets to validate on the Dell. Report deviations explicitly. Record a rationale and operator decision for any material relaxation before release. Never count an empty overlay as recognition success.

| Measure | Initial target and test |
| --- | --- |
| Displayed identity precision | At least 98% overall and per goat on held-out sessions. Count correct named observations divided by all named observations, including spurious tags as errors. |
| Useful coverage | Initially aim for at least 70% of human-identifiable goat observations correctly named per goat. Report all visible goat observations separately. Improve coverage without sacrificing precision. |
| Evaluation quality | Preselect a fixed sampling cadence and match tags to annotated animals one-to-one. Report counts, independent encounters, days and uncertainty by goat. Audit every crossing and wrong-name episode separately. Sparse evidence stays provisional. |
| Tracking | Zero duplicate simultaneous names. Report switches per goat-hour, longest error and recovery delays. Investigate every sustained swap before promotion. |
| Rendering | Start at 5 inference updates/s and 30 fps animation. Measure median and p95 frame age and tag displacement. Clear disconnected or stale tags within one second. No overlap with reserved regions. |
| Broadcast | No vision-caused interruption, encoder overload, sustained thermal throttling or visible degradation. Initially allow at most 0.1 percentage point increase in each of rendering and encoding lag over matched baseline. Report raw counts and durations. |
| Resource budget | Aim for ≤2 GiB incremental VRAM, ≤3 GiB incremental RAM and ≤20 W average incremental laptop power. Measure matched wall power when possible. GPU telemetry alone cannot establish total consumption. |
| Remote review | Verify on the development laptop that a saved correction survives reconnect, conflicting edits are flagged, two runs and their images load, and results remain available with the camera offline. Confirm the OBS layer remains independent. Record evidence and the access instructions. |
| Resilience | Demonstrate camera loss, decoder failure, GPU unavailability, full collection quota, service restart, malformed events and manual disable. Output must clear safely and original streaming must continue. |

## 6. Handoff and completion

Maintain small, reviewable commits. Provide a clean setup guide, architecture and interface notes, configuration reference, automated tests without hardware, replay suite, dataset and training guide, local benchmark reports, model comparison, deployment checklist and rollback runbook. Keep private evidence local and commit only sanitized summaries. Include camera documentation in the setup guide using the [INSTAR streaming reference](https://wiki.instar.com/en/Outdoor_Cameras/IN-9408_WQHD/Video_Streaming/) and [OBS Browser Source guide](https://obsproject.com/kb/Browser-Source).

At the end of each work session, update the dashboard with completed changes, test evidence, unresolved risks and the next executable step. On resumption, read the goal, inspect the working tree and latest run, then continue from the earliest unmet dependency. Do not repeat successful work without a reason.

**Core completion** requires remote labeling and training review verified on the development laptop, verified recognition for all five goats, a tested transparent overlay, demonstrated broadcast stability, working operator controls, reproducible setup and rollback, and a documented live verification. Report partial readiness honestly if any goat lacks evidence or public activation is pending. Track live wallet scores separately until M8 passes. Neither upstream score availability nor optional analytics blocks the core release.
