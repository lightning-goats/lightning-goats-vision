from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
from unittest.mock import patch

from clip_rehearsal import exercise,fixture


@skipUnless(find_spec("av"),"Optional PyAV reader")
class RehearsalTests(TestCase):
    def test_complete_synthetic_review_without_hardware(self):
        import av
        def software_fixture(stream,size,check):
            with av.open(stream,format="matroska") as container:
                container.streams.video[0].codec_context.thread_count=1
                for n,f in enumerate(container.decode(video=0)):
                    if n%6==3:
                        yield round(f.time*1000),f.to_image(width=960,height=540)
        checks=[]
        def check():
            checks.append(True)
        with TemporaryDirectory() as tmp,patch("prepare_clip.extract",software_fixture):
            result=exercise(Path(tmp),fixture(check),0,check,cuda=True)
            self.assertEqual((result["packets"],result["frames"]),(180,30))
            self.assertEqual(result["events"],[dict(kind="motion_left",frame=2,ms=500)])
            self.assertGreater(len(checks),12)

    def test_generation_can_stop(self):
        checks=[]
        def check():
            checks.append(True)
            if len(checks)==2:
                raise RuntimeError("Stopped")
        with self.assertRaisesRegex(RuntimeError,"Stopped"):
            fixture(check)
