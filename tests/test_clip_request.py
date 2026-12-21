from contextlib import nullcontext
from datetime import UTC,datetime,timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from clip_request import arm,folder,phase,tick
from clip_store import commit


class RequestTests(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.root=self.base/"local"
        self.root.mkdir()
        (self.base/"config.json").write_text('{"database":"local/app.db","reserve_bytes":0}')
        self.day="2026-12-21"
        self.now=datetime(2026,12,21,17,tzinfo=UTC)
        (self.root/"recording-days.json").write_text(json.dumps({self.day:"train","2026-12-22":"holdout"}))
        self.receipt()
        self.state=self.enterContext(patch("clip_request.state",return_value=dict(mode="collection",generation="abc")))
        self.enterContext(patch("clip_request.pause_optional",return_value=False))
        self.guard=self.enterContext(patch("clip_request.diagnostic",return_value=nullcontext(lambda:None)))
        self.info=self.enterContext(patch("clip_request.inspect",return_value=dict(capture_holds=[],gpu_headroom=True)))
        self.collect=self.enterContext(patch("clip_request.collect"))
        self.prepare=self.enterContext(patch("clip_request.prepare"))
        self.path=folder(self.root,self.day)
        self.early=self.now-timedelta(days=1)
        arm(self.root,self.day,self.early)

    def receipt(self,age=0):
        (self.root/"instar-status.json").write_text(json.dumps(dict(state="received",channel=13,
            width=1280,height=720,received_utc=(self.now-timedelta(seconds=age)).isoformat())))

    def tick(self):
        return tick(self.base,self.day,lambda:self.now)

    def test_no_repeat_after_interruption(self):
        def fault(*args,before_open):
            before_open()
            raise TimeoutError
        self.collect.side_effect=fault
        with self.assertRaises(TimeoutError):
            self.tick()
        self.assertEqual(self.tick(),"attempted")
        self.collect.assert_called_once()
        self.prepare.assert_not_called()
        with self.assertRaises(FileExistsError):
            arm(self.root,self.day,self.early)

    def test_date_disable_and_receipt_holds(self):
        with self.assertRaises(ValueError):
            arm(self.root,"2026-12-22",self.early)
        for delta in (-24,-3):
            self.assertIn("outside",tick(self.base,self.day,lambda:self.now+timedelta(hours=delta)))
        for age in (-1,600):
            self.receipt(age)
            self.assertIn("receipt",self.tick())
        self.receipt()
        self.state.return_value=dict(mode="collection",generation="new")
        self.assertIn("disabled",self.tick())
        self.info.assert_not_called()
        self.collect.assert_not_called()

    def test_every_preflight_hold_blocks_camera(self):
        for reason in ("training_date","collection","timer_gap","reader","workers_idle",
                       "clip_storage","cpu_sample","local_camera_settings","broadcast"):
            self.info.return_value["capture_holds"]=[reason]
            self.assertIn(reason,self.tick())
        self.guard.assert_not_called()
        self.collect.assert_not_called()

    def test_guard_rejection_leaves_request_pending(self):
        self.guard.side_effect=SystemExit("hot")
        with self.assertRaises(SystemExit):
            self.tick()
        self.assertEqual(phase(self.path),"request")
        self.collect.assert_not_called()

    def test_single_capture_and_separate_review(self):
        def capture(store,reserve,check,*,before_open):
            before_open()
            path=commit(store,b"test",self.now,self.now+timedelta(seconds=7),0,check)
            return dict(day=self.day,clip=path.name)
        self.collect.side_effect=capture
        self.info.return_value["gpu_headroom"]=False
        self.assertEqual(self.tick(),"captured")
        self.receipt(700)
        self.assertIn("GPU",self.tick())
        self.prepare.assert_not_called()
        self.info.return_value["gpu_headroom"]=True
        self.assertEqual(self.tick(),"ready")
        self.assertEqual(self.tick(),"ready")
        self.collect.assert_called_once()
        self.prepare.assert_called_once()

    def test_private_reports_are_idempotent_and_redacted(self):
        from clip_request import record,report
        from dashboard import Store
        store=Store(self.root/"app.db")
        record(self.path/"attempted",{"private":"do-not-disclose"})
        for _ in range(2):
            report(store.path,self.day)
        item=store.experiments("training-window-"+self.day+"-attempted")
        self.assertEqual(item["status"],"Stopped")
        self.assertNotIn("do-not-disclose",str(item))

    def test_disable_between_admission_and_open(self):
        def interrupted(*args,before_open):
            self.state.return_value=dict(mode="disabled",generation="stop")
            before_open()
            self.fail("Should have stopped before opening")
        self.collect.side_effect=interrupted
        with self.assertRaises(ValueError):
            self.tick()
        self.assertEqual(phase(self.path),"request")

    def test_window_closes_without_capture_or_catchup(self):
        self.assertEqual(tick(self.base,self.day,lambda:self.now+timedelta(hours=7)),"expired")
        self.assertEqual(self.tick(),"expired")
        self.collect.assert_not_called()
        self.info.assert_not_called()

    def test_current_report_tracks_capture_holds_and_ready(self):
        from clip_request import report,run_tick
        from dashboard import Store
        store=Store(self.root/"app.db")
        prefix="training-window-"+self.day+"-"
        def current():
            return store.experiments(prefix+"request")["clip_window"]
        def run():
            return run_tick(self.base,self.day,lambda:self.now)
        report(store.path,self.day,now=self.early)
        self.assertIsNone(current()["checked"])
        self.assertEqual(current()["start"],"2026-12-21T08:00:00-07:00")
        self.info.return_value["capture_holds"]=["broadcast","cpu_sample"]
        run()
        self.assertIn("stream health",current()["note"])
        self.info.return_value["capture_holds"]=[]
        def capture(store,reserve,check,*,before_open):
            before_open()
            path=commit(store,b"test",self.now,self.now+timedelta(seconds=7),0,check)
            return dict(day=self.day,clip=path.name)
        self.collect.side_effect=capture
        run()
        self.assertEqual(current()["phase"],"captured")
        self.assertNotIn("note",current())
        first=store.experiments(prefix+"captured")
        self.now+=timedelta(minutes=7)
        self.info.return_value["gpu_headroom"]=False
        run()
        self.assertIn("GPU",current()["note"])
        self.assertNotIn("session",current())
        self.assertEqual(first,store.experiments(prefix+"captured"))
        self.info.return_value["gpu_headroom"]=True
        run()
        self.assertEqual(current()["phase"],"ready")
        self.assertRegex(current()["session"],"^[0-9a-f]{64}$")
        previous=current()
        self.now+=timedelta(minutes=7)
        run()
        self.assertEqual(previous,current())
        self.assertEqual(store.experiments(prefix+"armed")["timestamp"],self.early.isoformat())

    def test_untrusted_holds_and_errors_are_private(self):
        from clip_request import run_tick
        from dashboard import Store
        store=Store(self.root/"app.db")
        self.info.return_value["capture_holds"]=["secret"]
        run_tick(self.base,self.day,lambda:self.now)
        self.info.side_effect=SystemExit("secret")
        with self.assertRaises(SystemExit):
            run_tick(self.base,self.day,lambda:self.now)
        item=store.experiments("training-window-"+self.day+"-request")
        self.assertIn("interrupted",item["clip_window"]["note"])
        self.assertNotIn("secret",str(item))
        self.collect.assert_not_called()

    def test_delayed_opening_enforced_before_admission_and_displayed(self):
        from dashboard import Store
        from clip_request import report,opening
        for invalid in (True,7,17,"13",13.5):
            with self.assertRaises(ValueError):
                opening(invalid)
        store=Store(self.root/"app.db")
        report(store.path,self.day)
        path=self.path/"request"
        original=json.loads(path.read_text())
        path.write_text(json.dumps(original|dict(start_hour=13)))
        report(store.path,self.day)
        current=store.experiments("training-window-"+self.day+"-request")
        self.assertEqual(current["clip_window"]["start"],"2026-12-21T13:00:00-07:00")
        self.assertIn("13:00",current["result"])
        self.now+=timedelta(hours=2,minutes=59)
        self.receipt()
        self.assertIn("outside",self.tick())
        self.info.assert_not_called()
        self.now+=timedelta(minutes=1)
        self.info.return_value["capture_holds"]=["broadcast"]
        self.assertEqual(self.tick(),"waiting for broadcast")
        self.collect.assert_not_called()
