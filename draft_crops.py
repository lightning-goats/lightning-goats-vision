"""Queue explicitly inspected, unmatched training boxes for independent identity review."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from crop_queue import assignments, recording_role, CONDITIONS, MAX_IMAGE
from crop_similarity import SimilarityAudit, signature
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES
from regions import padded_box, thumbnail
from snapshot_archive import draft_targets, review_listing, MAX_JPEG
from tracking import covers


def validate(request,boxes,existing):
    b = request["box"]
    if b not in boxes or any(covers(x,b,.35) or covers(b,x,.35) for x in existing):
        raise ValueError("Not a distinct draft target")
    if any(c not in CONDITIONS for c in request.get("conditions",[])):
        raise ValueError("Unknown conditions")
    if request.get("name") is not None:
        cue = request.get("cue")
        if request["name"] not in NAMES or not isinstance(cue,str) or not 1<=len(cue.strip())<=240:
            raise ValueError("Invalid hint")


def candidates(store):
    result = {}
    for offset in range(0,96,24):
        page = review_listing(store,offset,"drafts")
        result.update((s["session"],s) for s in page["items"] if s["draft"])
        if not page["more"]:
            break
    return result


def existing_boxes(db,key):
    return [json.loads(r[0])["box"] for r in db.execute(
        "SELECT provenance FROM crops WHERE json_extract(provenance,'$.session')=?",(key,))]


def run(store,requests,check,apply=False):
    from PIL import Image
    from snapshot_archive import review_image
    if not 1<=len(requests)<=12:
        raise ValueError("Expected one to twelve inspected targets")
    check()
    available = candidates(store)
    audit = SimilarityAudit()
    with store.connect() as db:
        drafts = draft_targets(db,store.path.parent)
        roles = assignments(db)
        history = []
        for row in db.execute("""SELECT id,provenance FROM crops JOIN dataset_roles
            ON kind='session' AND identifier=json_extract(provenance,'$.session')
            WHERE split='train' AND json_extract(provenance,'$.source')='approved-recording'"""):
            item = dict(id=row[0],provenance=json.loads(row[1]))
            if recording_role(item,roles)[0]=="train":
                history.append(dict(id=row[0],session=item["provenance"]["session"],split="train"))
        if len(history)>320:
            raise ValueError("Training screening budget exceeded")
        for i,r in enumerate(history):
            if i%12==0:
                check()
            data = db.execute("SELECT image FROM crops WHERE id=?",(r["id"],)).fetchone()[0]
            with Image.open(BytesIO(data),formats=["PNG"]) as im:
                audit.add(r,signature(im))
    proposed = []
    for request in requests:
        check()
        key = request["source"]
        s = available[key]
        b = request["box"]
        with store.connect() as db:
            validate(request,drafts[key],existing_boxes(db,key)+[x["box"] for x,_,_ in proposed if x["source"]==key])
        path = store.path.parent/"recordings"/"instar"/s["id"]
        if path.is_symlink() or path.stat().st_size>MAX_JPEG:
            raise ValueError("Invalid source")
        raw = path.read_bytes()
        if sha256(raw).hexdigest()!=key:
            raise ValueError("Source changed")
        with Image.open(BytesIO(raw),formats=["JPEG"]) as im:
            if im.size!=(1280,720):
                raise ValueError("Unexpected dimensions")
            data = thumbnail(im.crop(padded_box(b,im.size,.08)),320,MAX_IMAGE)
        crop = sha256(data).hexdigest()
        if recording_role(dict(id=crop,provenance=dict(source="approved-recording",session=key,
                track="manual-"+sha256(str(tuple(b)).encode()).hexdigest()[:10],captured_utc=s["received"])),roles)[0]!="train":
            raise ValueError("Reserved crop")
        prior = sum(audit.counts.values())
        with Image.open(BytesIO(data),formats=["PNG"]) as im:
            audit.add(dict(id=crop,session=key,split="train"),signature(im))
        if sum(audit.counts.values())>prior:
            print("Repeat skipped",key[:8],b)
            continue
        proposed.append((request,s,crop))
        print("Distinct",key[:8],b,crop[:8])
    if not apply:
        return
    for request,s,crop in proposed:
        check()
        key = request["source"]
        if candidates(store).get(key)!=s:
            raise ValueError("Draft no longer pending")
        with store.connect() as db:
            validate(request,draft_targets(db,store.path.parent)[key],existing_boxes(db,key))
        rect = [round(n*10000/edge) for n,edge in zip(request["box"],(1280,720)*2)]
        result = review_image(store,s["id"],dict(box=rect,conditions=request.get("conditions",[])),proposed=True)
        if result["id"]!=crop or not result["added"]:
            raise ValueError("Crop changed or already queued")
        if request.get("name"):
            store.crops.suggest(crop,request["name"],request["cue"])
        print("Queued",crop[:8],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests",type=Path)
    parser.add_argument("--guarded",action="store_true")
    parser.add_argument("--apply",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),json.loads(args.requests.read_text()),check,args.apply)
