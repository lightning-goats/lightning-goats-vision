from contextlib import nullcontext
import json
from unittest import TestCase
from unittest.mock import Mock, patch
from program_guard import ProgramGuard, fingerprint
from obs_stats import identify

SCENE = {"sceneUuid": "12345678-1234-1234-1234-123456789abc"}


class GuardTest(TestCase):
    def test_subscription(self):
        ws = Mock()
        ws.recv.side_effect = [json.dumps(dict(op=0,d=dict(rpcVersion=1,
            authentication=dict(salt="s",challenge="c")))), '{"op":2,"d":{"negotiatedRpcVersion":1}}']
        identify(ws, "fixture", scene_events=True)
        self.assertEqual(json.loads(ws.send.call_args.args[0])["d"]["eventSubscriptions"],22)

    def test_event_and_disconnect(self):
        for event in ('{"op":5}', ConnectionError()):
            guard = ProgramGuard(fingerprint(SCENE["sceneUuid"]))
            self.assertFalse(guard.allows(101))
            ws = Mock()
            def receive(timeout):
                with patch("program_guard.time.time_ns",return_value=102000000):
                    self.assertTrue(guard.allows(101))
                    for bad in (100,99,None,101.5,103):
                        self.assertFalse(guard.allows(bad))
                    with patch("program_guard.time.monotonic",return_value=guard.deadline):
                        self.assertFalse(guard.allows(101))
                if isinstance(event,Exception):
                    raise event
                return event
            ws.recv.side_effect = receive
            with patch("obs_stats.read",return_value=SCENE), patch("program_guard.time.time_ns",return_value=100000000):
                if isinstance(event,Exception):
                    with self.assertRaises(ConnectionError):
                        guard.monitor(ws)
                else:
                    guard.monitor(ws)
            self.assertTrue(guard.closed.is_set())
            self.assertFalse(guard.allows(101))

    def test_mismatch_timeout_and_event_during_read(self):
        for pin,times in (("other",[0,.01]),(fingerprint(SCENE["sceneUuid"]),[0,.26])):
            guard = ProgramGuard(pin)
            with patch("obs_stats.read",return_value=SCENE),patch("program_guard.time.monotonic",side_effect=times):
                guard.monitor(Mock())
            self.assertIsNone(guard.armed_ms)
            self.assertTrue(guard.closed.is_set())
        guard = ProgramGuard(fingerprint(SCENE["sceneUuid"]))
        ws = Mock()
        ws.recv.return_value = '{"op":5,"d":{"eventType":"CurrentProgramSceneChanged"}}'
        with patch("obs_stats.connection",return_value=nullcontext(ws)),patch("builtins.print"):
            guard.run()
        self.assertTrue(guard.closed.is_set())
        self.assertIsNone(guard.armed_ms)
