from datetime import UTC,datetime,timedelta
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
from unittest import TestCase,skipUnless
from unittest.mock import patch
from importlib.util import find_spec

from clip_store import AGE,LIMIT,QUOTA,available,commit,inventory
from dashboard import Store
from training_clip import admit,collect,remux


class ClipStorageTest(TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.store=Store(self.root/"dashboard.db")
        self.now=datetime(2026,12,21,18,tzinfo=UTC)
        self.days=self.root/"recording-days.json"
        self.days.write_text(json.dumps({"2026-12-21":"train","2026-12-22":"validation"}))

    def save(self,check=lambda:None):
        return commit(self.store,b"synthetic",self.now,self.now+timedelta(seconds=8),0,check)

    def test_reserved_days_and_midnight(self):
        self.assertEqual(admit(self.store,self.now,0),"2026-12-21")
        for d in (self.now+timedelta(days=1),self.now+timedelta(hours=12,minutes=59,seconds=45)):
            with self.assertRaises(ValueError):
                admit(self.store,d,0)
        self.days.write_text(json.dumps({"2026-12-21":"holdout"}))
        with patch("training_clip.datetime") as clock,patch("training_clip.profile_url") as url:
            clock.now.return_value=self.now
            with self.assertRaises(ValueError):
                collect(self.store,0,lambda:None)
            url.assert_not_called()

    def test_freeze_and_expiry(self):
        p=self.save()
        self.assertEqual(p.stat().st_mode&0o777,0o600)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT split FROM dataset_roles WHERE kind='session' AND identifier=?",
                                        (p.stem[-64:],)).fetchone()[0],"train")
        folder=p.parent
        other=folder/"operator.mkv"
        other.write_bytes(b"keep")
        link=folder/p.name.replace("180000","180001")
        link.symlink_to(other)
        changed=folder/p.name.replace("180000","180002")
        changed.write_bytes(b"changed")
        now=p.stat().st_mtime
        self.assertEqual(inventory(folder,now+AGE-1)["expired_clips"],0)
        self.assertEqual(inventory(folder,now+AGE+10)["expired_clips"],1)
        self.assertFalse(p.exists())
        self.assertTrue(link.is_symlink() and other.exists() and changed.exists())

    def test_scheduled_cleanup(self):
        from instar import cleanup
        p=self.save()
        os.utime(p,(1,1))
        result=cleanup(self.root/"recordings"/"instar",{},self.root/"missing.sqlite3")
        self.assertEqual(result["expired_clips"],1)
        self.assertFalse(p.exists())

    def test_quota_and_cancellation(self):
        folder=available(self.root,0,self.now.timestamp())
        with self.assertRaises(ValueError):
            available(self.root,2**62,self.now.timestamp())
        calls=[]
        def stop():
            calls.append(True)
            if len(calls)==2:
                raise RuntimeError("Stopped")
        with self.assertRaises(RuntimeError):
            self.save(stop)
        self.assertEqual(list(folder.iterdir()),[])
        with (folder/"unmanaged").open("wb") as out:
            out.truncate(QUOTA-LIMIT+1)
        with self.assertRaises(ValueError):
            self.save()

    def test_space_for_preview_before_camera_and_commit(self):
        folder=available(self.root,0,self.now.timestamp())
        other=folder/"operator.mkv"
        with other.open("wb") as out:
            out.truncate(QUOTA-2*LIMIT+1)
        self.assertEqual(available(self.root,0,self.now.timestamp()),folder)
        with self.assertRaises(ValueError):
            admit(self.store,self.now,0)
        with self.assertRaises(ValueError):
            self.save()
        other.unlink()
        with patch("clip_store.shutil.disk_usage") as usage:
            usage.return_value.free=2*LIMIT+99
            with self.assertRaises(ValueError):
                admit(self.store,self.now,100)
            usage.return_value.free=2*LIMIT+100
            self.assertEqual(admit(self.store,self.now,100),"2026-12-21")
            def shrink():
                usage.return_value.free=LIMIT+99
            with self.assertRaises(ValueError):
                commit(self.store,b"test",self.now,self.now,100,shrink)
            self.assertEqual(list(folder.iterdir()),[])

    def test_frozen_role_blocks_capture(self):
        self.save()
        with self.store.connect() as db:
            db.execute("UPDATE dataset_roles SET split='validation' WHERE kind='day'")
        with self.assertRaises(ValueError):
            admit(self.store,self.now,0)


@skipUnless(find_spec("av") and shutil.which("ffmpeg"),"optional private PyAV reader")
class ClipMediaTest(TestCase):
    def test_video_only_roundtrip(self):
        import av
        data=subprocess.check_output(["ffmpeg","-v","error","-threads","1","-filter_threads","1",
            "-f","lavfi","-i","color=blue:size=1280x720:rate=30:duration=7",
            "-f","lavfi","-i","anullsrc=d=7","-c:v","libx264","-preset","ultrafast",
            "-threads","1","-bf","0","-g","30","-c:a","aac","-f","matroska","pipe:1"],timeout=40)
        with av.open(BytesIO(data)) as source:
            self.assertTrue(source.streams.audio)
            clip,count=remux(source,lambda:None)
        self.assertEqual(count,180)
        with av.open(BytesIO(clip)) as output:
            self.assertEqual(len(output.streams),1)
            output.streams.video[0].codec_context.thread_count=1
            self.assertEqual(sum(1 for _ in output.decode(video=0)),180)

    def test_guarded_video_path_with_synthetic_transport(self):
        import av
        from contextlib import nullcontext
        from profile_trial import StopTrial
        data=subprocess.check_output(["ffmpeg","-v","error","-threads","1","-filter_threads","1",
            "-f","lavfi","-i","color=green:size=1280x720:rate=30:duration=7",
            "-c:v","libx264","-preset","ultrafast","-threads","1","-bf","0","-g","30",
            "-f","mpegts","pipe:1"],timeout=40)
        original=av.open
        claimed=[]
        def open_media(file,*args,**kwargs):
            if isinstance(file,str):
                self.assertEqual(file,"synthetic")
                self.assertTrue(claimed)
                return original(BytesIO(data),format="mpegts")
            return original(file,*args,**kwargs)
        reading=dict(active=True,reconnecting=False,fps=30,settings_id="demo",duration_ms=9000,
                     rendering_missed=0,encoding_skipped=0,network_dropped=0)
        with tempfile.TemporaryDirectory() as tmp, patch("av.open",side_effect=open_media), \
                patch("training_clip.profile_url",return_value="synthetic"), \
                patch("training_clip.collection_allowed",return_value=True), \
                patch("training_clip.datetime") as clock,patch("obs_stats.connection",return_value=nullcontext(None)), \
                patch("obs_stats.sample",return_value=reading) as sample,patch("instar.SETTINGS",Path(tmp)/"fake.json"):
            root=Path(tmp)
            (root/"fake.json").write_text("{}")
            (root/"recording-days.json").write_text('{"2026-12-21":"train"}')
            clock.now.return_value=datetime(2026,12,21,18,tzinfo=UTC)
            store=Store(root/"dashboard.db")
            record=collect(store,0,lambda:None,before_open=lambda:claimed.append(True))
            self.assertEqual(claimed,[True])
            self.assertEqual(record["packets"],180)
            path=root/"recordings"/"sequences"/record["clip"]
            with original(str(path)) as output:
                output.streams.video[0].codec_context.thread_count=1
                self.assertEqual(sum(1 for _ in output.decode(video=0)),180)
            path.unlink()
            sample.side_effect=[reading,reading,reading|dict(network_dropped=1)]
            with self.assertRaises(StopTrial):
                collect(store,0,lambda:None)
            self.assertEqual(list(path.parent.iterdir()),[])
