"""Cross-day identity retrieval from predicted head sides and manual reference profiles."""
from collections import Counter
from hashlib import sha256
from io import BytesIO

from coat_probe import coat_features, consensus, describe
from head_pair import PAIR, direction
from head_region_probe import run, selection
from recognition import NAMES, digest, score_predictions


def sides(raw):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        rgb = np.asarray(image.convert("RGB").resize((96,48),Image.Resampling.BOX),float)
    return [coat_features(half)["combined"] for half in np.split(rgb,2,axis=1)]


def predict(rows, refs, scores):
    """Exclude the query day even when its own crop is in the profile gallery."""
    import numpy as np
    if (any(r["split"]!="train" for r in rows+refs) or scores.shape!=(len(rows),len(refs))
            or not np.isfinite(scores).all()):
        raise ValueError("Need finite training comparisons")
    other = np.array([[r["day"]!=ref["day"] for ref in refs] for r in rows])
    values = np.where(other,scores,-np.inf)
    labels = np.array([r["label"] for r in refs])
    sessions = np.array([r["session"] for r in refs])
    best = np.stack([values[:,labels==name].max(axis=1,initial=-np.inf) for name in NAMES],axis=1)
    if not np.isfinite(best).all():
        raise ValueError("Need other-day profiles of all five goats")
    guesses = np.array(NAMES)[best.argmax(axis=1)]
    margin = np.diff(np.sort(best,axis=1)[:,-2:],axis=1).ravel()
    accepted = (margin>.02)&consensus(values,labels,sessions,guesses,3)
    return np.where(margin>0,guesses,"Abstain"),np.where(accepted,guesses,"Abstain")


def compare(gallery, boxes, read, check, *, rumps, locator, version):
    import numpy as np
    rows = selection(gallery)
    keys = {r["id"] for r in rows}
    outputs = [r for r in locator["predictions"] if r["method"]=="baseline"]
    by_id = {r["id"]:r for r in outputs}
    if (not keys or set(boxes)!=keys or set(rumps)!=keys or set(by_id)!=keys or len(outputs)!=len(keys)
            or locator["version"]!=version or locator["selection"]!=digest(boxes)
            or locator["rump_selection"]!=digest(rumps) or locator["config"]!=PAIR):
        raise ValueError("Need matching out-of-day locator report")
    whole,query,reference,indices = [],[],[],[]
    for i,r in enumerate(rows):
        if i%6==0:
            check()
        key = r["id"]
        raw = read(key)
        if not raw or sha256(raw).hexdigest()!=key:
            raise ValueError("Changed training image")
        width = int.from_bytes(raw[16:20],"big")
        output = by_id[key]
        if output.get("day")!=r["day"]:
            raise ValueError("Changed recording day")
        x,_,end,_ = output["box"]
        predicted = x+end>=width
        halves = sides(raw)
        whole.append(describe(raw)["combined"])
        query.append(halves[predicted])
        # References never use a prediction fitted on another query's day.
        manual = direction(boxes[key],rumps[key],width)
        if manual is not None:
            indices.append(i)
            reference.append(halves[manual])
    check()
    refs = [rows[i] for i in indices]
    body = np.stack(whole)
    standard = body@body[indices].T
    half = np.stack(query)@np.stack(reference).T
    summary, reports = {},{}
    profile = set(indices)
    for method,values in (("whole",standard),("half",half),("combined",(standard+half)/2)):
        check()
        first,guarded = predict(rows,refs,values)
        summary[method],reports[method] = {},{}
        for mode,guesses in (("first",first),("guarded",guarded)):
            report = score_predictions([(r,str(g),True) for r,g in zip(rows,guesses,strict=True)])
            for entry in report["per_goat"].values():
                entry["detection_recall"] = None
            reports[method][mode] = report
            summary[method][mode] = dict(
                correct=sum(int(g==r["label"]) for g,r in zip(guesses,rows,strict=True)),
                profiles=sum(int(guesses[i]==rows[i]["label"]) for i in profile),
                withheld=int((guesses=="Abstain").sum()))
    return dict(locator=digest(locator),support=dict(Counter(r["label"] for r in refs)),
                scores=reports,summary=summary)


if __name__ == "__main__":
    run(compare,"head-side.json",__doc__,paired=True,locator=True)
