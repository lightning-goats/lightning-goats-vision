from datetime import datetime,UTC,timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from budget_report import analyze,evidence,latest_report,stage_totals,LIMIT
from dashboard import Store,dispatch


def recording(count=60):
    start = datetime.now(UTC)-timedelta(seconds=5*(count-1))
    return [dict(utc=(start+timedelta(seconds=5*i)).isoformat(),tick=i,
                 obs_start=["private"],settings_id="private",active=True,reconnecting=False,
                 duration_ms=i*5000,rendering_missed=2 if i>=18 else 0,rendering_total=150*i,
                 encoding_skipped=1 if i>=45 else 0,encoding_total=150*i,
                 network_dropped=3 if i>=48 else 0,network_total=150*i,
                 cpu=dict(cpu_c=84,throttle_total=i//2),gpu=dict(gpu_c=74,free_mib=3520),
                 snapshots="activating" if i==15 else "inactive",
                 **{"review-import":"activating" if 45<=i<50 else "inactive"})
            for i in range(count)]


class BudgetTest(unittest.TestCase):
    def test_confirmed_disjoint_pairs_retain_a_single_failed_window(self):
        rows = recording(94)
        rows[78]["snapshots"]="activating"
        rows[12]["gpu"]["free_mib"]=3600
        rows[16]["gpu"]["free_mib"]=3350
        rows[75]["cpu"]["throttle_total"]=None
        result = analyze(rows)
        self.assertIsNone(result["observed"]["longest_rise"])
        pairs = result["pairs"]
        self.assertEqual(len(pairs),3)
        self.assertEqual(stage_totals(pairs),[])
        pairs[0]["corroborated"]=pairs[2]["corroborated"]=True
        total, = stage_totals(pairs)
        self.assertEqual((total["pairs"],total["lag_exceeded"],total["max_free_drop_mib"]),(2,1,250))
        self.assertEqual(total["during"]["metrics"]["rendering_lag"],dict(count=2,total=3600))
        self.assertEqual(total["during"]["duration_s"],120)
        self.assertIsNone(total["before"]["throttle_intervals"])
        self.assertEqual(total["during"]["throttle_intervals"],12)
        self.assertEqual(pairs[0]["before"]["longest_rise"],1)
        for i,row in enumerate(rows):
            row["cpu"]["throttle_total"]=min(i,8)+max(0,i-90)
        self.assertEqual(analyze(rows)["observed"]["longest_rise"],8)
        rows[4]["snapshots"]="activating"
        self.assertEqual(analyze(rows)["observed"]["longest_idle_rise"],3)

    def test_pair_evidence_needs_one_timed_receipt_or_profiled_cuda_result(self):
        with TemporaryDirectory() as tmp:
            store = Store(Path(tmp)/"demo.sqlite3")
            rows = recording()
            def flags():
                result = evidence(store,analyze(rows))
                self.assertNotIn("private",json.dumps(result))
                return [p["corroborated"] for p in result["pairs"]]
            self.assertEqual(flags(),[False,False])
            receipt = rows[15]["utc"]
            Path(tmp,"instar-status.json").write_text(json.dumps(dict(state="received",received_utc=receipt)))
            self.assertEqual(flags(),[True,False])
            record = dict(received=receipt,processed=rows[48]["utc"],backend="cuda",private="private")
            with store.connect() as db:
                db.execute("CREATE TABLE snapshot_runs(report)")
                db.execute("INSERT INTO snapshot_runs VALUES (?)",(json.dumps(record),))
            self.assertEqual(flags(),[True,False])
            record["provider_trace"] = dict(convolutions=dict(CUDAExecutionProvider=230))
            with store.connect() as db:
                db.execute("UPDATE snapshot_runs SET report=?",(json.dumps(record),))
            self.assertEqual(flags(),[True,True])
            with store.connect() as db:
                db.execute("INSERT INTO snapshot_runs VALUES (?)",(json.dumps(record | dict(
                    received=rows[16]["utc"],processed=rows[47]["utc"])),))
            self.assertEqual(flags(),[False,False])

    def test_counts_nonoverlapping_pairs_and_limits(self):
        result = analyze(recording())
        self.assertNotIn("private",json.dumps(result))
        self.assertEqual(result["observed"]["metrics"]["network_drops"],dict(count=3,total=8850))
        self.assertEqual(result["observed"]["throttle_intervals"],29)
        first,second = result["pairs"]
        self.assertEqual(first["stage"],"snapshots")
        self.assertFalse(first["lag_target_met"])
        self.assertAlmostEqual(first["change_pp"]["rendering_lag"],100*2/1800)
        self.assertEqual(second["stage"],"review-import")
        self.assertTrue(second["lag_target_met"])
        self.assertEqual(second["before"]["metrics"]["rendering_lag"]["count"],0)
        self.assertEqual(second["during"]["metrics"]["network_drops"]["count"],3)

    def test_rejects_gaps_resets_and_reconnects(self):
        for change in (dict(tick=12),dict(settings_id="new"),dict(obs_start=[]),
                       dict(reconnecting=True),dict(cpu=dict(cpu_c=85,throttle_total=0)),
                       dict(gpu=dict(gpu_c=float("nan"),free_mib=35))):
            rows = recording()
            rows[31].update(change)
            with self.assertRaises(ValueError):
                analyze(rows)

    def test_incomplete_mixed_repeated_and_overlapping_windows(self):
        for tick,worker in ((10,"snapshots"),(17,"review-import"),(18,"snapshots"),(26,"snapshots")):
            rows = recording(30)
            rows[tick][worker]="activating"
            self.assertFalse(analyze(rows)["pairs"])
        self.assertFalse(analyze(recording(25))["pairs"])
        rows = recording(51)
        for i,row in enumerate(rows):
            row["review-import"]="activating" if i==37 else "inactive"
        self.assertEqual(len(analyze(rows)["pairs"]),1)

    def test_dashboard_recent_historical_invalid_and_partial_lines(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root/"demo.sqlite3")
            url = "/api/observation"
            def read():
                return json.loads(dispatch(store,"GET",url)[2])
            self.assertEqual(read()["state"],"unavailable")
            self.assertNotEqual(dispatch(store,"POST",url)[0],200)
            path = root/"obs-window-20261215T215614Z.jsonl"
            rows = recording()
            lines = [json.dumps(r)+"\n" for r in rows]
            path.write_text(lines[0])
            self.assertEqual(read()["state"],"insufficient samples")
            path.write_text("".join(lines)+"{")
            self.assertEqual(read()["state"],"recent")
            path.write_text("".join(lines[:-6]))
            self.assertEqual(read()["state"],"historical")
            path.write_text("".join(lines)+"{\n")
            self.assertEqual(read()["state"],"invalid or interrupted")
            path.write_bytes(b" "*(LIMIT+1))
            self.assertEqual(latest_report(root)["state"],"invalid or interrupted")
            path.unlink()
            path.symlink_to(store.path)
            self.assertEqual(read()["state"],"invalid or interrupted")


class CompleteObservationTest(unittest.TestCase):
    def test_exact_61_minutes_including_statement_of_lag(self):
        from verify_observation import complete
        rows = recording(733)
        for i,r in enumerate(rows):
            r.update(offset=5*i,fps=30,render_ms=3.)
        def encoded():
            return b"".join(json.dumps(r).encode()+b"\n" for r in rows)
        data = encoded()
        result = complete(data)
        self.assertEqual(result["samples"],733)
        self.assertEqual(result["observed"]["metrics"]["encoding_lag"]["count"],1)
        self.assertNotIn("private",json.dumps(result))
        for partial in (data[:-1],data+data[:10],data.split(b"\n",1)[1]):
            with self.assertRaises(ValueError):
                complete(partial)
        for change in (dict(offset=0),dict(fps=25),dict(render_ms=float("nan")),
                       dict(settings_id="other"),dict(reconnecting=True)):
            saved = rows[350]
            rows[350] = saved | change
            with self.assertRaises(ValueError):
                complete(encoded())
            rows[350] = saved
        rows[-1]["network_total"] += 40
        with self.assertRaises(ValueError):
            complete(encoded())

    def test_thermal_activity_attributes_boundaries_once(self):
        from verify_observation import thermal_activity
        rows = recording()
        rows[15]["review-import"] = "activating"
        rows[14]["cpu"]["throttle_total"] = None
        rows[49]["cpu"]["cpu_c"] = 99
        groups = thermal_activity(rows)
        self.assertEqual(sum(g["intervals"] for g in groups.values()), 59)
        self.assertEqual(groups["both_inactive"]["intervals"], 51)
        self.assertEqual(groups["both_inactive"]["missing"], 1)
        self.assertEqual(groups["snapshots+review-import"]["missing"], 1)
        self.assertEqual(groups["review-import"],
                         dict(intervals=6, rising=3, missing=0, peak_cpu_c=99))
