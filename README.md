# Lightning Goats Vision

**Stop vision on the Dell** with `python3 vision_control.py disable`
from the checkout. This leaves the original broadcast and saved reviews
available. See the [operator runbook](M6.md) for recovery and rollback.

See the [Earthship herd record](https://github.com/santyr/earthship/blob/main/ecology/README.md) for animal names and household context.

## When streaming from Android TV

[Lightning Goats Stream](https://github.com/lightning-goats/lightning-goats-stream)
encodes the camera and HTML overlay on the Shield. The Dell can stay off
for that broadcast. Vision jobs and the dashboard still need their own
running host. Turning off the Dell also stops any jobs running there.

| Check | What it tells you during a Shield broadcast |
|---|---|
| [Broadcast window](broadcast_window.py) | Counters describe local OBS only. Offline or unavailable cannot establish whether the Shield is live. |
| [Program guard](program_guard.py) | The scene check requires OBS. Leave the OBS scene-dependent overlay producer disabled on the Shield path. |
| [Fit guard](fit_guard.py) | A fit requiring healthy OBS counters can stop when they are missing. Preserve the guard and schedule that work separately. |

Use the [station checks](https://github.com/lightning-goats/lightning-goats-stream/blob/main/docs/station.md)
for broadcast health. The camera and Wi-Fi can still be shared even when
encoding runs elsewhere. Prefer saved frames for analysis during a show.
When returning to OBS, verify the scene and counters before enabling the
live overlay producer.

## Replay dashboard

Run the replay dashboard on the Dell with `python3 dashboard.py`. Open
http://127.0.0.1:8790/ on the Dell after the server prints its URL. Stop it
with Ctrl+C. Run the hardware-free tests with
`python3 -m unittest discover -s tests -v`.

The dashboard and synthetic replay use the Python standard library and
were tested with CPython 3.14.4. The [camera collector](CAMERA.md)
and [offline detector](M2.md) use isolated environments. The detector
defaults to [CUDA](GPU.md). Scheduled detection during OBS uses guarded GPU processing
of saved stills. The Dell also supports a [bounded CPU identity
fit](M3.md#guarded-identity-fit-during-a-broadcast) during healthy streaming. Copy
`config.example.json` to `config.json` for local settings and start with
`python3 dashboard.py --config config.json`. The dashboard persists synthetic
and recorded reviews in SQLite. Keep local data under `local/`.

## Laptop access

Use an existing authorized SSH route. Substitute the Dell SSH alias if it
differs from `dell`.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8791:127.0.0.1:8790 dell
```

Open http://127.0.0.1:8791/ on the laptop. Stop or reconnect the tunnel with
Ctrl+C and rerun the command. For a port conflict, choose a free laptop
port and add it to the Dell configuration's `browser_ports` along with the
Dell port, then restart the dashboard. Verify preview updates, save a
synthetic label, reopen the tunnel and confirm its revision persists.
Open two tabs at the same revision and confirm a stale edit reports a
conflict. Direct LAN access was confirmed on the development laptop.
Open **Laptop check** (`/laptop`) on the development laptop and select
**Run review check**. The check uses the shared synthetic fixture,
two imported [demo runs](M3.md), their stored source tiles and a new
event-stream connection. It never edits recording labels. Look for
the final revision and examine the Nova → Cosmo example beside the
second run. Record which device was used and whether images appeared.
The check closes and opens the browser replay connection. A separate
network outage test is needed to verify recovery from unexpected loss.

### Lost save acknowledgement

With Firefox and geckodriver installed, run
`python3 browser_reconnect.py` on the Dell. This optional test opens
an isolated loopback dashboard and temporary synthetic crop database.
After the Nova edit commits, the test child exits before returning
the HTTP response. Firefox must show stale state with edits disabled.
A new child serves the same database. The browser must recover the
selected crop and Nova at revision one. The test leaves production
services alone. A successful Dell run still leaves unexpected network
loss on the development laptop unverified.

## Broadcast baseline

See [M1.md](M1.md) for the broadcast measurements. The replay preview is
synthetic. Dataset review shows recorded and synthetic crops with explicit
source labels.

- [INSTAR camera streaming reference](https://wiki.instar.com/en/Outdoor_Cameras/IN-9408_WQHD/Video_Streaming/)
- [OBS Browser Source guide](https://obsproject.com/kb/Browser-Source)

## Synthetic review export

Save an identity, correct it, choose **Undo last edit**, then reapply the
correction. Undo appends a revision and uses the same conflict checks as
a label edit. Run `python3 dashboard.py --export-fixture` on the Dell
with the dashboard's configuration to inspect the exported snapshot.
The manifest includes fixture provenance, label revision and a content
version. It is explicitly ineligible for training.

## Running dashboard on the Dell

The separate [OBS statistics reader](M1.md#read-existing-obs-counters-on-the-dell)
supplies **Broadcast health** with rolling rendering, encoding and
network counters. The dashboard remains usable when the reader is absent.

The Dell currently runs the dashboard as the user service
`lightning-goats-vision-dashboard.service`. Inspect with
`systemctl --user status lightning-goats-vision-dashboard.service`
and view logs with
`journalctl --user -u lightning-goats-vision-dashboard.service`.
Start or stop it with `systemctl --user start` or
`systemctl --user stop` followed by the unit name. The unit runs from
this checkout, with a 25% CPU quota, 160 MiB memory limit and bounded
restart attempts. The [unit file](deploy/lightning-goats-vision-dashboard.service)
requires the local `config.json` above. The two camera timers have
independent [stop and recovery commands](CAMERA.md).

### Direct access on a private LAN

The default configuration exposes loopback only. To enable direct LAN
access, add a `lan` object to the ignored `config.json`, with `bind`
set to the Dell's LAN IPv4 address and `network` set to the authorized
IPv4 CIDR. For example, use `10.20.30.40` and `10.20.30.0/24`. Start the
service with `--config config.json` and open the configured IP and port
in the browser. Keep any firewall rule scoped to the selected interface,
source subnet, destination IP and TCP port. The SSH tunnel URL remains
available. Any host in the allowed subnet can view the crops and submit reviews.
If DHCP changes the Dell address, update the bind address and the
firewall rule.

## Import and review crops

See the [offline detector guide](M2.md) to collect proposals from a
recording. The [recognition baseline](M3.md), [tracking replay](M4.md)
and [private overlay](M5.md) have independent entry points.

Prepare a PNG thumbnail at most 512 pixels on each edge and 256 KiB.
For each crop, provide a provenance JSON file with `source` set to
`synthetic` or `approved-recording`, a recording `session`, a `track`
identifier and a `captured_utc` timestamp. Optional `conditions` tags
are near, far, side, front, shadow, group, partial and feeding.
Keep images and manifests
under `local/`. Only use approved footage for real-data imports.

```sh
python3 dashboard.py --config config.json --import-crop local/crop.png local/provenance.json
python3 dashboard.py --config config.json --export-crops
```

Import is Dell-local. The dashboard permits review and correction from the
configured browser origins. See Dataset review to select a crop, filter by
source, review state, identity or detector score. Use keys 1–8 to label
a selected crop and the right arrow to skip. The wider view, when
available, comes from the same recorded frame. The detector score is
for the reported object class. Only manual labels count toward each
goat's dataset. Coverage gaps reflect missing condition tags.
Use [Camera stills](CAMERA.md#review-while-the-broadcaster-is-running)
to draw a crop on a saved frame even when automatic detection is paused.
Open [Training clips](M4.md#review-a-training-clip-on-the-laptop)
at `/clips` to annotate individual frames for tracking evaluation.
The manifest includes sample IDs,
provenance and label revisions. Synthetic crops are ineligible for
training. The sample ID also identifies the image in the database.

Collection defaults to 256 MiB of image payloads and a 10 GiB free disk
reserve. Set `crop_quota_bytes` and `reserve_bytes` in local configuration
to adjust. Imports at the limit fail without evicting reviewed samples.
The recording sampler filters nearby frames and SQLite rejects identical
crop bytes. The [camera collector](CAMERA.md) handles age-based cleanup
of raw stills and untouched camera proposals.

Open **Review track segment** for a chronological strip. Select the first
crop after a change of animal and choose **Split before selected crop**.
Splits persist. Inspect every crop before using **Apply to segment**.
Segments with conflicting identities or over 16 members require a split
first. **Undo segment edit** restores the prior label for every member of
the current batch. A concurrent edit invalidates the open segment, so the
dashboard can show the new labels before another attempt.

For historical experiment notes, [published revisions](published-revisions.csv)
maps original commit IDs to the corresponding public revisions after
a private dashboard link was replaced with a placeholder. Search the
first column by prefix. The dashboard experiment catalog uses the
published revisions for these runs.

## License

Original project material is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE), identifier `LicenseRef-MITNC-1.0`. Third-party material remains subject to its original license and attribution notices. This change does not revoke permissions granted for previously released versions.
