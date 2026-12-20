"""Exercise a full-length generated clip in an isolated store under the Dell guard."""
from datetime import UTC,datetime,timedelta
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from clip_review import frame,listing
from clip_store import commit
from crop_queue import DEFAULT_RESERVE
from dashboard import ROOT,Store
from fit_guard import diagnostic
from prepare_clip import prepare
from training_clip import admit,remux


def fixture(check):
    # Keep camera access, stream settings and production recording roles out of this test.
    check()
    import av
    from PIL import Image
    raw=BytesIO()
    gray=Image.new("RGB",(1280,720),"gray")
    dark=gray.copy()
    dark.paste("black",(0,200,100,400))
    frames=[av.VideoFrame.from_image(im).reformat(format="yuv420p") for im in (gray,dark)]
    with av.open(raw,mode="w",format="mpegts") as stream:
        video=stream.add_stream("libx264",rate=30)
        video.width,video.height=1280,720
        video.pix_fmt="yuv420p"
        video.codec_context.thread_count=1
        video.options={"preset":"ultrafast","tune":"zerolatency","bf":"0","g":"30"}
        for n in range(183):
            if n%15==0:
                check()
            f=frames[int(14<=n<=20)]
            f.pts=n
            stream.mux(video.encode(f))
        stream.mux(video.encode())
    check()
    return raw.getvalue()


def exercise(root,raw,reserve,check,*,cuda=False):
    import av
    day=datetime(2026,1,1,18,tzinfo=UTC)
    (root/"recording-days.json").write_text(json.dumps({"2026-01-01":"train"}))
    store=Store(root/"fixture.db",dict(reserve_bytes=reserve))
    admit(store,day,reserve)
    last=0.
    def monitor():
        nonlocal last
        if time.monotonic()-last>=1:
            check()
            last=time.monotonic()
    with av.open(BytesIO(raw),format="mpegts") as source:
        clip,n=remux(source,monitor)
    path=commit(store,clip,day,day+timedelta(seconds=6),reserve,check)
    result=dict(synthetic=True,packets=n,clip_bytes=len(clip),cuda=False)
    if cuda:
        prepare(store,path,check)
        key=path.stem[-64:]
        item,=listing(store)
        if item["frames"]!=30 or item["session"]!=key or item["reviewed"]:
            raise ValueError("Invalid clip list")
        size=0
        for i in range(30):
            monitor()
            size+=len(frame(store,key,i,image=True))
        with store.connect() as db:
            report,=db.execute("SELECT report FROM experiments WHERE id LIKE 'clip-motion-%'").fetchall()
            events=json.loads(report[0])["clip_events"]["events"]
        if events!=[dict(kind="motion_left",frame=2,ms=500)]:
            raise ValueError("Unexpected boundary cue")
        result.update(cuda=True,frames=30,review_bytes=size,events=events)
    check()
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda",action="store_true")
    args=parser.parse_args()
    start=time.monotonic()
    from vision_control import OverlayGate
    session=OverlayGate()
    with diagnostic(True) as guard:
        if args.cuda:
            from pascal_probe import check_headroom,telemetry
            check_headroom(telemetry())
        raw=fixture(guard)
        guard()
    print("Generated fixture",round(time.monotonic()-start,3),flush=True)
    with diagnostic(True) as guard:
        if not session.allows_output():
            raise SystemExit("Vision control changed between stages")
        if args.cuda:
            from pascal_probe import check_headroom,telemetry
            check_headroom(telemetry())
        config=json.loads((ROOT/"config.json").read_text())
        with TemporaryDirectory(dir=ROOT/"local") as tmp:
            result=exercise(Path(tmp),raw,config.get("reserve_bytes",DEFAULT_RESERVE),
                            guard,cuda=args.cuda)
    print(json.dumps(result|dict(elapsed_s=round(time.monotonic()-start,3))))
