"""Test the fixed proposal replay after excluding similar training views."""
import argparse
from datetime import UTC, datetime
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from coat_probe import describe
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from proposal_identity import measure, receipts, score_boxes
from recognition import digest
from recurring_views import CONFIG, similarities, unchanged
from replay_inputs import cached_matrix, check_budget, read_crops
from reviewed_dataset import save, snapshot


def partition_scores(scores, boundary):
    """Drop a reference if it matches any proposal, even an unclaimed duplicate."""
    import numpy as np
    if scores.ndim != 2 or not 0 < boundary < len(scores) or scores.shape[1] != len(scores):
        raise ValueError("Invalid similarity matrix")
    cross = scores[:boundary,boundary:] >= CONFIG["correlation"]
    within = np.triu(scores[boundary:,boundary:],1) >= CONFIG["correlation"]
    return dict(keep=np.flatnonzero(~cross.any(axis=1)).tolist(),
                pairs=np.argwhere(cross).tolist(), related=np.argwhere(within).tolist())


def run(store, folder, check, stage):
    import numpy as np
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest = load("manifest")
    gallery,queries = partition(manifest,load("similarity"))
    prior = load("proposal-identity")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed reviews")
        rows,reports = receipts(store,queries)
        check_budget(len(gallery),len(rows))
        if (prior["version"] != manifest["dataset_version"] or
                prior["selection"] != digest([gallery,rows,reports])):
            raise ValueError("Changed validation inputs")
        return rows
    rows = verify()
    meta = dict(config=CONFIG, version=manifest["dataset_version"], prior=digest(prior),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    if stage == "scan":
        from PIL import Image
        images, aspects = [], []
        for _, raw in read_crops(store,gallery+rows,check):
            with Image.open(BytesIO(raw),formats=["PNG"]) as image:
                aspects.append(image.width/image.height)
                images.append(np.asarray(image.convert("L").resize((CONFIG["width"],)*2,
                                                                    Image.Resampling.BILINEAR)))
        scores = similarities(np.stack(images),aspects,check)
        result = partition_scores(scores,len(gallery))
        print("cross pairs",len(result["pairs"]),"kept",len(result["keep"]),
              "within validation",len(result["related"]))
    else:
        scan = load("recurring-validation-scan")
        if scan.pop("checksum") != digest(scan) or scan["metadata"] != meta:
            raise ValueError("Changed scan")
        with (folder/"proposal-gallery.f64").open("rb") as source:
            train = cached_matrix(source.read(320*630*8+1),len(gallery),prior["gallery_sha256"])
        scores = np.stack([describe(raw)["combined"] for _,raw in read_crops(store,rows,check)]) @ train.T
        result = dict(scan=digest(scan))
        for key,indices in (("baseline",list(range(len(gallery)))),("exclude",scan["keep"])):
            check()
            _,_,raw,_,held = score_boxes([gallery[i] for i in indices],rows,scores[:,indices])
            metrics = dict(all_boxes=measure(rows,raw),guarded=measure(rows,held))
            if key == "baseline" and any(prior[k]!=v for k,v in metrics.items()):
                raise ValueError("Failed to reproduce original scores")
            result[key] = dict(**metrics, decisions=held)
            print(key,metrics["guarded"])
    verify()
    result.update(metadata=meta, stage=stage, timestamp=datetime.now(UTC).isoformat(),
                  elapsed_s=round(time.monotonic()-start,3))
    save(folder/("recurring-validation-"+stage+".json"),result|dict(checksum=digest(result)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("stage",choices=("scan","score"))
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check,args.stage)
