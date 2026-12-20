"""Guarded single training-day clip. Copy compressed video packets only."""
from datetime import UTC,datetime,timedelta
from io import BytesIO
import json
import time

from clip_store import LIMIT,available,calendar,commit
from crop_queue import DEFAULT_RESERVE
from dashboard import ROOT,Store
from fit_guard import diagnostic
from profile_trial import StopTrial,profile_url
from vision_control import collection_allowed


def remux(source,check):
    import av
    if len(source.streams.video)!=1:
        raise ValueError("Missing video")
    stream=source.streams.video[0]
    codec=stream.codec_context
    if (codec.name,codec.width,codec.height)!=("h264",1280,720):
        raise ValueError("Unexpected video profile")
    buffer=BytesIO()
    total=count=0
    origin=last=None
    with av.open(buffer,mode="w",format="matroska") as output:
        dest=output.add_stream_from_template(stream)
        dest.metadata.clear()
        for index,packet in enumerate(source.demux(stream)):
            check()
            total+=packet.size
            if total>LIMIT-65536 or index>=360:
                raise ValueError("Packet budget exceeded")
            if not packet.size:
                continue
            if origin is None:
                if not packet.is_keyframe or packet.pts is None:
                    continue
                origin=packet.pts
            if packet.pts is None or packet.is_corrupt or not packet.time_base:
                raise ValueError("Invalid video packet")
            relative=float((packet.pts-origin)*packet.time_base)
            if last is not None and not 0<relative-last<=.1:
                raise ValueError("Discontinuous timestamps")
            if packet.dts is not None and packet.dts!=packet.pts:
                raise ValueError("Unexpected frame reordering")
            if relative>=6:
                break
            packet.pts=packet.dts=packet.pts-origin
            packet.stream=dest
            output.mux(packet)
            count+=1
            last=relative
    if not 174<=count<=186 or not 5.95<=last<6 or len(buffer.getbuffer())>LIMIT:
        raise ValueError("Incomplete clip")
    buffer.seek(0)
    with av.open(buffer,format="matroska",options={"protocol_whitelist":"file"}) as saved:
        if len(saved.streams)!=1 or len(saved.streams.video)!=1:
            raise ValueError("Unexpected output streams")
        packets=[(p.is_keyframe,float(p.pts*p.time_base)) for p in saved.demux(video=0) if p.size]
        if (len(packets)!=count or packets[0]!=(True,0.) or abs(packets[-1][1]-last)>.001
                or any(not 0<b[1]-a[1]<=.101 for a,b in zip(packets,packets[1:]))):
            raise ValueError("Invalid output timestamps")
    return buffer.getvalue(),count


def admit(store,now,reserve):
    root=store.path.parent
    _,day=calendar(root,now)
    if calendar(root,now+timedelta(seconds=30))[1]!=day:
        raise ValueError("Recording date boundary")
    with store.connect() as db:
        from reviewed_dataset import ensure_roles
        ensure_roles(db)
        previous=db.execute("SELECT split FROM dataset_roles WHERE kind='day' AND identifier=?",(day,)).fetchone()
        if previous and previous[0]!="train":
            raise ValueError("Reserved date")
    available(root,reserve,now.timestamp(),with_review=True)
    return day


def collect(store,reserve,guard,*,before_open=None):
    from instar import SETTINGS,PASSWORD
    guard()
    start=datetime.now(UTC)
    day=admit(store,start,reserve)
    import av
    from obs_stats import connection,sample
    from profile_trial import check as check_obs
    av.logging.set_level(av.logging.PANIC)
    deadline=time.monotonic()+18
    with connection() as ws:
        baseline=sample(ws)
        check_obs(baseline)
        last=0.
        def check(force=False):
            nonlocal last
            if not collection_allowed() or time.monotonic()>deadline:
                raise StopTrial("Capture stopped")
            if force or time.monotonic()-last>=1:
                guard()
                check_obs(sample(ws),baseline)
                if time.monotonic()>deadline or calendar(store.path.parent,datetime.now(UTC))[1]!=day:
                    raise StopTrial("Capture window ended")
                last=time.monotonic()
        check(True)
        url=profile_url(json.loads(SETTINGS.read_text()),13,PASSWORD)
        options=dict(rtsp_transport="tcp",allowed_media_types="video",analyzeduration="900000",
                     probesize="2000000",protocol_whitelist="rtsp,tcp")
        if before_open is not None:
            before_open()
        with av.open(url,format="rtsp",timeout=(3.,2.),options=options) as source:
            if source.streams.audio:
                raise StopTrial("Unexpected audio")
            data,count=remux(source,check)
        check(True)
        path=commit(store,data,start,datetime.now(UTC),reserve,lambda:check(True))
        return dict(day=day,packets=count,bytes=len(data),clip=path.name)


if __name__=="__main__":
    try:
        config=json.loads((ROOT/"config.json").read_text())
        store=Store(ROOT/config["database"],config)
        try:
            calendar(store.path.parent,datetime.now(UTC))
        except ValueError:
            raise SystemExit("No clip requested outside a training day") from None
        with diagnostic(True) as guard:
            print(json.dumps(collect(store,config.get("reserve_bytes",DEFAULT_RESERVE),guard)))
    except Exception as error:
        # Do not print camera URLs or credential-bearing library errors.
        raise SystemExit("Clip not saved ("+type(error).__name__+")") from None
