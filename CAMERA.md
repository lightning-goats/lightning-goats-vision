# INSTAR snapshot collection

The Dell takes a single JPEG on a ten-minute user timer. Camera access is
a GET to `/snap.cgi?chn=N` on the configured private IPv4 address. Only
channels 11, 12 and 13 are accepted. The collector sends HTTP Basic
authorization in a header and does not follow redirects. The password is
kept in a user-only file outside the checkout. Plain HTTP sends Basic
credentials without encryption. For HTTPS, enter the camera's configured
web port and a certificate hostname that validates for that camera.
The TCP connection still goes to the selected local IP.

[INSTAR IN-9408 streaming and snapshot paths](https://wiki.instar.com/en/Outdoor_Cameras/IN-9408_WQHD/Video_Streaming/) ·
[INSTAR web access encryption](https://wiki.instar.com/en/Web_User_Interface/1440p_Series/Network/IP_Configuration/)

## Measured profile comparison

One JPEG was sampled per channel using the existing settings. The views
were taken at different instants. The platform, tires and shed lined up
visually. The figures describe those stills and exclude any RTSP or OBS
synchronization claim.

| Channel | Dimensions | Size | Fetch and decode | Animal proposals at 0.40, tiled |
| --- | --- | ---: | ---: | ---: |
| 11 | 2560 × 1440 | 392 KiB | 473 ms | 3 |
| 12 | 1920 × 1080 | 244 KiB | 267 ms | 3 |
| 13 | 1280 × 720 | 122 KiB | 208 ms | 3 |

Channel 13 kept all three visible goats at the smallest tested size.
The higher threshold removes the oversized false proposals observed at
0.20. This choice is provisional and needs further checks in low light,
crowded scenes and at the far end. At the observed size, 144 captures
per day would consume about 17 MiB per day before cleanup. Actual JPEG
size depends on the scene.

## Set up or recover

Install the [snapshot environment and model](M2.md) and the separate
[GPU detector environment](GPU.md#reproduce-the-isolated-runtime) first. From the checkout on
the Dell, put the following fields into `local/instar.json`, using the
actual LAN address, web protocol, channel and account. The sample address
is a placeholder. The example uses the default HTTP port. For certificate
validation on HTTPS, add `certificate_hostname` when the certificate uses
a DNS name.

```json
{
  "host": "192.168.1.100",
  "port": 80,
  "channel": 13,
  "user": "camera-user",
  "protocol": "http",
  "snapshot_days": 7,
  "snapshot_quota_bytes": 536870912,
  "unreviewed_days": 7
}
```

Enter the password from an interactive terminal on the Dell, including
over SSH. Authentication refusal pauses scheduled requests until the
password file is updated. Test one request before installing the timers.
The units expect a checkout under `~/lightning-goats-vision`.

```sh
python3 camera_password.py
.venv/bin/python instar.py
mkdir -p ~/.config/systemd/user
install -m 0644 deploy/lightning-goats-snapshots.* deploy/lightning-goats-review-import.* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now lightning-goats-snapshots.timer lightning-goats-review-import.timer
systemctl --user list-timers 'lightning-goats-*'
```

The timers run in the Dell user manager. Scheduled snapshot requests
wait up to 45 seconds for five seconds of readings with no CPU throttle
counter increase and temperature more than 8 °C below the host's critical
threshold. Missing readings or sustained pressure defer that capture.
After the service exits, the next opportunity is ten minutes later.
An early timer event within ten minutes of a successful receipt runs
expiry and skips the request. The foreground command deliberately makes
one request immediately if collection is permitted.

The separate review importer checks every ten minutes. It takes the newest
pending image first. With OBS running, it processes one saved image per
invocation on the GPU. A scheduled wakeup during OBS within ten
minutes of a completed import retains the previous status and skips
inference. With OBS closed, it can process up to six.
The importer uses the isolated GPU environment
and verifies CUDA convolution events in the first pass. Failure leaves
the image pending for a later attempt. See **Roadmap and operations** for
the timestamped importer state. The [GPU guide](GPU.md) lists resource
checks. It crops each proposal and its
surroundings from exactly the same JPEG, with no identity suggestion.
The capture timestamp is the Dell receipt time. The camera's own exposure
time is unknown. Each still is independent. No track ID is carried across
the ten-minute gap. It uses the [MegaDetector weights and license](M2.md).

## Review while the broadcaster is running

Open **Camera stills** on the dashboard. This browser reads the Dell's
saved JPEGs. Select a receipt time, drag a box around one animal and
optionally mark visible conditions. Choose **Open crop for review**.
Use the larger surrounding view to check the highlighted target. Save a
label only when confident. Use **Unknown** for a visible animal without
enough identity clues and **Defer** to revisit a difficult view.

The page lists 24 receipts at a time and requests one preview up to
960 × 540 pixels on demand. The Dell checks the selected original's
checksum and maps the rectangle back to full source pixels for the crop
and context. It never substitutes a later frame. A crop is a new,
unlabelled item until someone saves an edit. A near-identical box on the
same JPEG (intersection over union of 0.85 or higher) reopens the
existing item with its original details. This can also match an earlier
detector proposal. Verify the target before editing.

This workflow needs Pillow in the dashboard's Python environment. The
tested Dell interpreter has Pillow 12.1.1. The [detector environment](M2.md)
also pins it. Use that interpreter to launch the dashboard if needed.
The replay and previously stored crop review still work without Pillow.

## Storage and status

- Inspect **Broadcast health → INSTAR snapshots** on the operator dashboard.
  A single replaceable JPEG preview is served on demand for a fresh
  matching receipt. It expires from view after 20 minutes. Raw camera
  files remain on the Dell under `local/recordings/instar/`.
- By default the collector removes its own checksum-matching originals after seven
  days and reclaims the SQLite pages of unattended camera proposals after
  seven days in the queue. It keeps edited samples, label history, saved
  track splits and reviewed contexts. Original operator recordings,
  operator-drawn boxes and manual imports are outside this cleanup.
  They still count toward the crop limit when imported. SQLite may reuse released pages
  on the next insert without shrinking the database file.
- The default caps are 512 MiB of raw stills and 256 MiB of crop and
  context payloads. The default disk reserve is 10 GiB. Adjust
  `reserve_bytes` and `crop_quota_bytes` in the private dashboard
  configuration. At the limits, collection stops before spending the
  reserve. Review archived data before raising limits.
- Run `.venv/bin/python instar.py --prune` to perform one cleanup pass
  without contacting the camera or replacing its last receipt. It reports
  the count and size of removed originals and the remaining inventory.
  The collector expires up to 16 unreviewed crops per pass, bounding the
  size of a cleanup transaction. Scheduled cleanup runs before checking
  the password, camera availability or CPU temperature. Leave the timer
  and its settings file in place for unattended expiry.

### Reviewed detector originals

The dashboard reports counts, bytes and the first scheduled expiry at
the last cleanup. It flags images due within 48 hours. Changes to reviews
appear at the next cleanup. These figures concern full detector images.
Reviewed identity crops and scene annotations have separate lifetimes.

With operator approval, place exactly
`{"reviewed_days":30,"reviewed_bytes":134217728}` in the private
`local/scene-retention.json`. This requires a seven-day base policy.
The collector keeps the same files in place. No copy is created.
The newest complete or explicitly empty reviews get first claim on
128 MiB within the existing snapshot quota. All retained bytes still
count toward the ordinary quota and disk reserve. Withdrawn reviews
revert to the base lifetime. Overflow immediately loses dataset access.
The next cleanup removes displaced originals even within seven days.
Thirty days from receipt is an upper limit on dataset
access. Physical cleanup runs on the next collector pass and skips
modified files whose checksums no longer match.

The still browser and automatic drafts keep their seven-day window.
Only the reviewed detector dataset reader uses the longer window.
Removing the policy file restores seven-day access and makes older
originals eligible for deletion at the next cleanup. Do this only
when finished with them. Age and quota checks continue even if capture
is paused via vision controls. Leave scheduled maintenance running.

Use `python3 vision_control.py disable` on the Dell to suspend capture,
automatic proposals and overlay output while keeping expiry active.
See the [operator runbook](M6.md) to recover. To inspect the user logs
or stop the timers entirely, including unattended expiry, use

```sh
journalctl --user -u lightning-goats-snapshots.service -u lightning-goats-review-import.service -n 30
systemctl --user disable --now lightning-goats-snapshots.timer lightning-goats-review-import.timer
systemctl --user stop lightning-goats-snapshots.service lightning-goats-review-import.service
```

The independent dashboard remains available for reviewing saved data.
Resume by enabling the timers again. For full service removal, delete
the four matching unit files from the user unit directory and reload the
user manager. The account password file is
`~/.config/lightning-goats-vision/instar-password`.
