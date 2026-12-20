"""Compare additional arrival holds on two fixed private training encounters."""
import json
from pathlib import Path

import motion_audit
import shadow_replay

LOCAL = Path(__file__).resolve().parent/"local"
MARGINS = (0., .10, 1.)


def crossing():
    raw = (LOCAL/"reader-20261218T201342187399Z.json").read_bytes()
    reference = json.loads((LOCAL/"reader-20261218T201342187399Z.foreground.json").read_text())
    days = json.loads((LOCAL/"recording-days.json").read_text())
    shadow_replay.audit(raw,reference,days)
    rows = shadow_replay.verify(json.loads(raw),days)
    for threshold in (.4,.2):
        for margin in MARGINS:
            r = shadow_replay.replay(rows,threshold,arrival_margin=margin)
            scored = shadow_replay.score(r["events"],reference["samples"])
            print("crossing",threshold,margin,r["counts"]["blocked"],scored["counts"])


def platform():
    anchors = json.loads((LOCAL/"platform-anchors.json").read_text())
    for path in sorted(LOCAL.glob("motion-20261215T*.json")):
        report = json.loads(path.read_text())
        source = motion_audit.compare(report,anchors)["observed"]
        for method in motion_audit.METHODS:
            values = []
            for margin in MARGINS:
                r = motion_audit.replay(report["frames"], anchors["boxes"], method,
                                        arrival_margin=margin)
                if r["sequence"] != source[method]["sequence"]:
                    raise ValueError("Changed anonymous association")
                values.append((r["blocked"],r["scripted_gate"]["180"]["visible_ms"]))
            print(path.stem,method,values)


if __name__ == "__main__":
    crossing()
    platform()
