"""Offline faults on indexed training images with controlled detections and votes."""
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import patch

from identity import IdentityGate, Observation
from reader_trial import Feed
from shadow_detection import Consumer


def trial(images, enabled=True, *, near_freeze=False):
    feed = Feed()
    worker = Consumer(feed,None,5,track=True,geometry=True,visual_guard=enabled,near_freeze=near_freeze)
    gate = IdentityGate(["Nova"])
    box = (120,130,290,340)
    detector = SimpleNamespace(detect=lambda *a,**kw:[SimpleNamespace(score=.9,box=box)])
    rows = []
    with patch("shadow_detection.collection_allowed",return_value=True), \
            patch.object(worker.gate,"allows_output",return_value=True):
        for i,image in enumerate(images):
            now = 10+i*.2
            worker.checked = now
            feed.accept(SimpleNamespace(to_image=lambda:image),now,i*.2)
            with patch("shadow_detection.time.monotonic",return_value=now):
                worker.process(detector)
            record = worker.records[-1]
            votes = [Observation(t["id"],{"Nova":1.},t["blocked"],box=box) for t in record["tracks"]]
            shown = gate.update("test",record["geometry"]["tick"],votes)
            rows.append(dict(interruption=record.get("interruption"),named=bool(shown),
                             ids=list(shown),published=worker.last_result is not None))
    from shadow_replay import replay
    replay(worker.records)
    return rows


def faults(images):
    from PIL import Image, ImageOps
    for fault in ("continuous","freeze","black","mirror","inverted","local","brightness"):
        altered = list(images)
        for i in range(6,len(images)):
            image = images[i]
            if fault=="freeze" and i<9:
                altered[i] = images[5]
            elif fault=="black" and i<9:
                altered[i] = Image.new("RGB",image.size)
            elif fault=="mirror":
                altered[i] = ImageOps.mirror(image)
            elif fault=="inverted":
                altered[i] = ImageOps.invert(image)
            elif fault=="local" and i<9:
                altered[i] = image.copy()
                altered[i].paste((0,0,0),(120,130,290,340))
            elif fault=="brightness":
                altered[i] = image.point(lambda x:min(x+40,255))
        rows = trial(altered)
        print(json.dumps(dict(fault=fault,signals=[(i,r["interruption"]) for i,r in enumerate(rows)
                                                    if r["interruption"]],
                              named=[i for i,r in enumerate(rows) if r["named"]])))


def training_images():
    from PIL import Image
    from dashboard import Store
    import clip_review
    store = Store("local/dashboard.sqlite3")
    entry = clip_review.listing(store)[0]
    images = []
    for i in range(entry["frames"]):
        raw = clip_review.frame(store,entry["session"],i,image=True)
        with Image.open(BytesIO(raw)) as source:
            images.append(source.convert("RGB"))
    if not 12<=len(images)<=30:
        raise ValueError("Expected a complete training clip")
    return images


def main():
    images = training_images()
    print("Frames",len(images),"unguarded named",sum(r["named"] for r in trial(images,False)))
    faults(images)


if __name__=="__main__":
    main()
