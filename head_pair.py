"""Test head versus rump discrimination with a second detector on other training days."""
from collections import Counter
from hashlib import sha256

from head_location import CONFIG, fit, overlaps, windows
from head_region_probe import run, selection
from recognition import digest

PAIR = dict(config=CONFIG, separation=.25, penalty=.25)


def rank(regions, width, head, rear):
    """Prefer heads with stronger rump evidence on the other side than here."""
    import numpy as np
    x = (regions[:,0]+regions[:,2])/(2*width)
    side = x>=.5
    left, right = (rear[side==value].max(initial=0.) for value in (False,True))
    contrast = np.where(side, left-right, right-left)
    return dict(baseline=head, suppress=head-PAIR["penalty"]*np.maximum(rear-.5,0),
                paired=head+PAIR["penalty"]*np.clip(contrast,-1,0))


def direction(head, rear, width):
    if head is None or rear is None:
        return None
    offset = (head[0]+head[2]-rear[0]-rear[2])/(2*width)
    if abs(offset)<PAIR["separation"]:
        return None
    return offset>0


def compare(gallery, boxes, read, check, *, rumps):
    import numpy as np
    rows = selection(gallery)
    if not rows or set(boxes)!={r["id"] for r in rows} or set(rumps)!=set(boxes):
        raise ValueError("Need paired annotations for every training crop")
    data = []
    for i,row in enumerate(rows):
        if i%8==0:
            check()
        key = row["id"]
        raw = read(key)
        if not raw or sha256(raw).hexdigest()!=key:
            raise ValueError("Changed crop")
        size = (int.from_bytes(raw[16:20],"big"),int.from_bytes(raw[20:24],"big"))
        regions,location,patch = windows(raw)
        data.append((regions,size[0],np.hstack([location,patch]),
                     overlaps(regions,boxes[key],size),overlaps(regions,rumps[key],size)))
    predictions,models = [],{}
    totals = {}
    for day in sorted({r["day"] for r in rows}):
        check()
        train = [i for i,r in enumerate(rows) if r["day"]!=day]
        if not train:
            raise ValueError("Need multiple training days")
        x = np.vstack([data[i][2] for i in train])
        hw,hb = fit(x,np.concatenate([data[i][3] for i in train]))
        check()
        rw,rb = fit(x,np.concatenate([data[i][4] for i in train]))
        models[day] = digest(dict(config=PAIR,train=[rows[i]["id"] for i in train],
                                  head=[hw.tolist(),hb],rear=[rw.tolist(),rb]))
        for row,(regions,width,vectors,truth,rear) in zip(rows,data,strict=True):
            if row["day"]!=day:
                continue
            key = row["id"]
            outputs = rank(regions,width,vectors@hw+hb,vectors@rw+rb)
            for name,scores in outputs.items():
                j = int(scores.argmax())
                candidate = regions[j].tolist()
                accepted = bool(scores[j]>=CONFIG["minimum"])
                hit = bool(truth[j]>=CONFIG["positive"])
                target = direction(boxes[key],rumps[key],width)
                right = candidate[0]+candidate[2]>=width
                counts = totals.setdefault(name,Counter())
                counts["hits"]+=int(hit)
                counts["accepted_hits"]+=int(accepted and hit)
                counts["misplaced"]+=int(accepted and not hit and boxes[key] is not None)
                counts["unclear_accepted"]+=int(accepted and boxes[key] is None)
                counts["rear_overlap"]+=int(rear[j]>=.3)
                counts["accepted_rear_overlap"]+=int(accepted and rear[j]>=.3)
                counts["profile"]+=int(target is not None)
                counts["correct_side"]+=int(target is not None and right==target)
                predictions.append(dict(id=key,day=day,method=name,box=candidate,score=float(scores[j]),
                                        iou=float(truth[j]),rear_iou=float(rear[j]),direction=target))
    return dict(config=PAIR,selection=digest(boxes),rump_selection=digest(rumps),
                models=models,summary=totals,predictions=predictions)


if __name__ == "__main__":
    run(compare,"head-pair.json",__doc__,paired=True)
