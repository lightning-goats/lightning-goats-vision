import json
import sqlite3
import unittest

from import_resources import match_costs,gpu_runs


class ImportResourceTests(unittest.TestCase):
    def test_only_confirmed_unique_cuda_imports(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE snapshot_runs(report)")
        trace = {"convolutions":{"CUDAExecutionProvider":230}}
        for backend,when,profile in [("cpu",1,trace),("cuda",11,{}),("cuda",21,trace)]:
            db.execute("INSERT INTO snapshot_runs VALUES (?)",(json.dumps(dict(
                backend=backend,processed=f"1970-01-01T00:00:{when:02}+00:00",provider_trace=profile)),))
        self.assertEqual(gpu_runs(db),[21])
        def event(t,ram=600):
            return dict(__REALTIME_TIMESTAMP=str(t*10**6),CPU_USAGE_NSEC="4500000000",
                        MEMORY_PEAK=str(ram*2**20),unrelated="private")
        r = match_costs([event(22),event(44,640),event(61)],[21,40])
        self.assertEqual((r["matched"],r["accounting_records"]),(2,3))
        self.assertEqual(r["ram_mib"],dict(min=600,median=620,max=640))
        self.assertEqual(r["cpu_s"]["median"],4.5)
        self.assertNotIn("private",json.dumps(r))
        for times,events in [([20,21],[event(22)]),([20],[event(21),event(22)]),
                             ([20],[event(26)]),([21],[event(20)])]:
            self.assertEqual(match_costs(events,times)["matched"],0)
        with self.assertRaises(ValueError):
            match_costs([event(21,0)],[20])
