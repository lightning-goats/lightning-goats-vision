import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from profile_trial import check_workers,StopTrial


class ProbeWorkers(TestCase):
    def test_clip_admission_and_preparation(self):
        day="2026-12-23"
        root=Path(self.enterContext(TemporaryDirectory()))
        folder=root/("clip-request-"+day)
        run=self.enterContext(patch("profile_trial.subprocess.check_output"))
        self.enterContext(patch("profile_trial.time.time_ns",return_value=1000000000))
        run.return_value="inactive\n\ninactive"
        check_workers(root,day)
        folder.mkdir()
        with self.assertRaises(StopTrial):
            check_workers(root,day)
        idle="inactive\ninactive\ninactive"
        unit="lightning-goats-clip@"+day
        for phase in ("request","captured"):
            (folder/phase).touch()
            for stamp in (None,0,91000000):
                run.side_effect=[idle,json.dumps([dict(unit=unit+".timer",next=stamp)])]
                with self.assertRaises(StopTrial):
                    check_workers(root,day)
            run.side_effect=[idle,json.dumps([dict(unit=unit+".timer",next=91000001)])]
            check_workers(root,day)
        (folder/"ready").touch()
        run.side_effect=["inactive inactive activating",idle]
        with self.assertRaises(StopTrial):
            check_workers(root,day)
        check_workers(root,day)
        self.assertIn(unit+".service",run.call_args.args[0])
