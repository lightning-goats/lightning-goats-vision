"""Exercise training drafts, correction, skip and export in a disposable Firefox session."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from PIL import Image

from browser_reconnect import port, process, request, wait_for
from dashboard import Store
from detector_dataset import examples, export
from reviewed_dataset import ensure_roles, freeze_receipt


def fixture(folder, server_port):
    config = dict(database=str(folder/"demo.sqlite3"), port=server_port, reserve_bytes=1024)
    (folder/"config.json").write_text(json.dumps(config))
    store = Store(config["database"],config)
    archive = folder/"recordings/instar"
    archive.mkdir(parents=True)
    drafts, days = [], {}
    zone = ZoneInfo("America/Denver")
    now = (datetime.now(zone)-timedelta(days=1)).replace(hour=12).astimezone(UTC)
    with store.connect() as db:
        ensure_roles(db)
        db.execute("CREATE TABLE snapshot_runs(checksum TEXT PRIMARY KEY, report TEXT)")
        for i,color in enumerate(("green","blue","red","yellow","purple","orange")):
            instant = now - timedelta(days=3 if i==5 else i if i < 3 else 1, minutes=i)
            days[instant.astimezone(zone).date().isoformat()] = {2:"holdout",5:"validation"}.get(i,"train")
            stream = BytesIO()
            Image.new("RGB",(1280,720),color).save(stream, "JPEG")
            data = stream.getvalue()
            key = sha256(data).hexdigest()
            freeze_receipt(db,days,zone,key,instant.isoformat())
            (archive/f"instar-{instant:%Y%m%dT%H%M%S%fZ}-13-{key}.jpg").write_bytes(data)
            db.execute("INSERT INTO snapshot_runs VALUES (?,?)", (key,json.dumps(
                dict(channel=13,received=instant.isoformat(),proposals=0))))
            if i < 3:
                drafts.append(dict(source=key,state="complete",targets=[[128,72,640,360]]))
    (folder/"scene-drafts.json").write_text(json.dumps(drafts))
    return store, days, drafts


def check(folder):
    server_port, driver_port = port(), port()
    app = f"http://127.0.0.1:{server_port}"
    driver = f"http://127.0.0.1:{driver_port}"
    store,days,drafts = fixture(folder,server_port)
    command = ["geckodriver","--port",str(driver_port)]
    snap = Path.home()/"snap/firefox/common"
    if snap.is_dir():
        command.extend(["--profile-root",str(snap)])
    server = "import dashboard, snapshot_archive; snapshot_archive.PAGE_SIZE=2; dashboard.main()"
    with process([sys.executable,"-c",server,"--config",str(folder/"config.json")]), process(command):
        wait_for(lambda:request(app+"/api/stills?mode=drafts"),"No dashboard")
        wait_for(lambda:request(driver+"/status"),"No Firefox driver")
        caps = {"browserName":"firefox","moz:firefoxOptions":{"args":["-headless"]}}
        session = request(driver+"/session","POST",{"capabilities":{"alwaysMatch":caps}})
        base = driver+"/session/"+session["value"]["sessionId"]

        def js(code):
            return request(base+"/execute/sync","POST",{"args":[],
                "script":"const el=id=>document.getElementById(id);"+code})["value"]

        def ready(count):
            wait_for(lambda:js(f"return el('still-choice').length==={count} && !el('draft-load').disabled"),
                     "Draft not ready")

        try:
            order = ",".join(drafts[i]["source"][:16] for i in (2,1,0,1))
            request(base+"/url","POST",{"url":app+"/#drafts="+order})
            ready(2)
            if drafts[1]["source"] not in js("return el('still-choice').value"):
                raise RuntimeError("Linked order lost")
            js("el('draft-skip').click()")
            ready(1)
            js("location.hash='drafts'")
            ready(2)
            js("el('draft-load').click(); el('draft-skip').click()")
            ready(1)
            if export(store,days)["samples"]:
                raise RuntimeError("Skipped scene leaked into export")
            js("""
              el('draft-load').click();
              const zoom=el('still-zoom');
              zoom.value='2';
              zoom.dispatchEvent(new Event('change'));
              const c=el('still-canvas'), r=c.getBoundingClientRect();
              if (el('still-window').scrollLeft < 1 || r.width < 1.9*el('still-window').clientWidth)
                throw Error("Zoom failed");
              c.setPointerCapture=()=>{};
              for (const [type,d] of [['pointerdown',.25],['pointerup',.75]])
                c.dispatchEvent(new PointerEvent(type,{pointerId:1,clientX:r.x+d*r.width,clientY:r.y+d*r.height}));
              const replace=[...el('scene-boxes').querySelectorAll('button')].find(b=>b.textContent==='Replace 1');
              if (!replace || !el('draft-save').disabled) throw Error("Bad pending selection");
              replace.click();
              el('draft-save').click();
            """)
            wait_for(lambda:js("return !el('still-choice').length && el('still-canvas').hidden"),"No advance")
            request(base+"/refresh","POST",{})
            ready(1)
            if drafts[0]["source"] not in js("return el('still-choice').value"):
                raise RuntimeError("Skipped draft did not return")
            manifest = export(store,days)
            sample, = manifest["samples"]
            (raw,labels), = examples(store,manifest,"train")
            if (sample["session"] != drafts[1]["source"] or sample["revision"] != 1
                    or sha256(raw).hexdigest() != sample["session"] or labels != [[0,.5,.5,.5,.5]]
                    or store.crops.page() or export(store,days) != manifest):
                raise RuntimeError("Incorrect or unstable export")
            print("Two training drafts, one held out. Skip survived refresh. One corrected scene "
                  "exported twice with identical version, JPEG digest and labels. No identity crops.")
            js("location.hash='misses'")
            wait_for(lambda:js("return el('still-filter').value==='misses' && !el('still-older').disabled"),
                     "Missing first page of zero detections")
            first = js("return Array.from(el('still-choice').options,o=>o.value)")
            if len(first) != 2 or drafts[0]["source"] not in first[0]:
                raise RuntimeError("Unexpected initial misses")
            for revision,control in enumerate(("scene-empty","scene-clear","scene-empty"),1):
                js(f"el('{control}').click()")
                wait_for(lambda:js(f"return !el('still-older').disabled && el('scene-state').textContent.includes('revision {revision}')"),
                         "Empty review failed to advance revision")
                negatives = [s for s in export(store,days)["samples"] if not s["labels"]]
                if [s["session"] for s in negatives] != ([] if revision==2 else [drafts[0]["source"]]):
                    raise RuntimeError("Incorrect negative after save or withdrawal")
            js("el('still-older').click()")
            wait_for(lambda:js("return !el('still-newer').disabled && !el('scene-empty').disabled"),
                     "Saving an empty scene skipped the last receipt")
            last = js("return el('still-choice').value")
            if last in first or drafts[2]["source"] in last:
                raise RuntimeError("Repeated receipt or holdout in misses")
            print("Zero detections across two pages. Save, withdraw and resave verified in export. "
                  "Last unreviewed receipt remained reachable.")
            from recognition_demo import png
            for index in (0,2):
                key = drafts[index]["source"]
                with store.connect() as db:
                    report = json.loads(db.execute("SELECT report FROM snapshot_runs WHERE checksum=?",
                                                   (key,)).fetchone()[0])
                meta = dict(source="approved-recording", session=key, track="1", captured_utc=report["received"])
                store.crops.add(png((40,index,80)),meta,100000,0)
            request(base+"/refresh","POST",{})
            wait_for(lambda:js("return el('split-rows').rows.length===8 && !el('queue-split').disabled"),
                     "Missing recording split totals")
            if js("return [...el('split-rows').rows[7].cells].map(c=>c.textContent)") != [
                    "Pending","1","0","1","0"]:
                raise RuntimeError("Wrong split counts")
            for split,title in (("holdout","Final holdout"),("train","Training")):
                js(f"const s=el('queue-split'); s.value='{split}'; s.dispatchEvent(new Event('change'))")
                wait_for(lambda:js(f"return el('queue-item').length===1 && el('crop-time').textContent.includes('{title} · Denver day')"),
                         "Wrong split in crop review")
            print("Separate training and holdout choices matched the recording-day totals.")
            from snapshot_archive import review_image
            crop = review_image(store,first[0],{"box":[1000,1000,5000,5000]})["id"]
            store.crops.edit(crop,"Nova",0,datetime.now(UTC).isoformat())
            js("location.hash='omissions'")
            wait_for(lambda:js("return !el('scene-guides').hidden && !el('guide-links').firstChild.disabled"),
                     "Missing outline for named crop in empty scene")
            saved = export(store,days)
            js("el('guide-links').firstChild.click()")
            wait_for(lambda:js(f"return el('queue-item').value==='{crop}' && el('review-status').textContent.includes('Nova')"),
                     "Wrong guide crop")
            if export(store,days)!=saved:
                raise RuntimeError("Opening crop changed the scene")
            js("""
              const stage = () => [...el("guide-links").children].find(b=>b.textContent==="Stage outline 1");
              stage().click();
              if (el("scene-save").disabled || !el("guide-links").lastChild.disabled)
                throw Error("Stage or duplicate prevention failed");
              el("scene-undo").click();
              if (!stage() || !el("scene-save").disabled) throw Error("Staged undo failed");
              stage().click();
            """)
            if export(store,days)!=saved:
                raise RuntimeError("Staging an outline changed the saved scene")
            js("el('scene-save').click()")
            wait_for(lambda:js("return el('scene-guides').hidden && el('scene-state').textContent.includes('complete · revision 4')"),
                     "Guide did not clear after correction")
            if request(app+"/api/stills?mode=omissions")["items"] or store.crops.review(crop)["revision"]!=1:
                raise RuntimeError("Scene correction changed crop or left a stale omission")
            if not js("return el('scene-state').textContent.includes('draft-assisted')"):
                raise RuntimeError("Outline assistance not recorded")
            print("Omission inspection preserved the scene. Corrected scene left the queue without changing the crop.")
            stats = dict(frames=1,targets=2,small=1,larger=1,small_hits=0,larger_hits=1,
                         hits=1,group_hits=0,group_targets=0,empty=0,empty_flagged=0,
                         unmatched=1,possible_merges=0,overlap_hits=1,overlap_targets=2,disjoint_predictions=0,
                         clear_hits=0,blocked_boxes=2,over_capacity=0)
            pair = dict(gained=1,lost=1,both=0,neither=0,baseline=stats,
                        candidate=stats | dict(small_hits=1,larger_hits=0,unmatched=0,clear_hits=1,blocked_boxes=0))
            jobs = folder/"training"
            jobs.mkdir(exist_ok=True)
            (jobs/"fixture.json").write_text(json.dumps(dict(kind="goat-head",state="completed",
                updated=datetime.now(UTC).isoformat(),validation=dict(full=pair,tiled=pair))))
            request(base+"/refresh","POST",{})
            wait_for(lambda:js("return el('validation-comparison').children.length===6"),
                     "Detector comparison missing")
            lines = js("return [...el('validation-comparison').children].map(n=>n.textContent)")
            if not all(text in lines[i] for i,text in enumerate((
                    "1 newly matched · 1 lost","small 0/1","small 1/1",
                    "plus four tiles","empty frames flagged untested","0 unmatched boxes"))):
                raise RuntimeError("Misleading paired validation counts")
            if "≥10% IoU 1/2" not in lines[1] or "remaining goats untested" not in lines[2]:
                raise RuntimeError("Missing overlap support or empty stratum")
            if "at most 0 matches" not in lines[1] or "at most 1 match before" not in lines[2]:
                raise RuntimeError("Missing tracker bounds")
            print("Paired detector comparison retained a gain and a loss. Missing negatives marked untested.")
            key = drafts[0]["source"]
            with store.connect() as db:
                received = json.loads(db.execute("SELECT report FROM snapshot_runs WHERE checksum=?",
                                                  (key,)).fetchone()[0])["received"]
            ids = set()
            for i,box in enumerate(([800,200,950,360],[820,220,916,336])):
                meta = dict(source="approved-recording",session=key,track=str(i+10),captured_utc=received,
                            origin="instar-snapshot",timestamp_basis="received",channel=13,
                            frame_size=[1280,720],box=box)
                item,_ = store.crops.add(png((90,i,40)),meta,100000,0)
                store.crops.edit(item,"Rowan",0,datetime.now(UTC).isoformat())
                ids.add(item)
            def eligible():
                return {s["id"] for s in store.crops.export()["samples"]
                        if s["id"] in ids and s["training_eligible"]}
            request(base+"/refresh","POST",{})
            ready = "return !!el('conflicts').querySelector('select') && !el('queue-item').disabled"
            wait_for(lambda:js(ready),"No duplicate selection")
            selected = js("""
                const s=el('conflicts').querySelector('select');
                s.selectedIndex=1;
                s.dispatchEvent(new Event('change'));
                s.nextElementSibling.click();
                return s.value;
            """)
            wait_for(lambda:js("return el('conflicts').textContent.includes('Undo duplicate decision')"),
                     "Pair confirmation failed")
            if eligible()!={selected}:
                raise RuntimeError("Incorrect duplicate selection")
            js("[...el('conflicts').querySelectorAll('button')].find(b=>b.textContent==='Undo duplicate decision').click()")
            wait_for(lambda:js(ready),"Duplicate undo failed")
            if eligible() or any(store.crops.review(k)["revision"]!=1 for k in ids):
                raise RuntimeError("Undo changed labels or retained a duplicate")
            print("One duplicate selected and then withdrawn. Both original reviews preserved.")
            from regions import views
            logs = [dict(region=r,truncated=False,predictions=[]) for r in views(1280,720,tiled=True)]
            prediction = dict(box=[800,200,950,360],score=.7)
            logs[3]["predictions"].append(prediction)
            with store.connect() as db:
                db.execute("UPDATE snapshot_runs SET report=? WHERE checksum=?",(json.dumps(dict(
                    detector="fixture",channel=13,received=received,threshold=.4,proposals=1,
                    views=logs,detections=[prediction])),key))
            js("loadSummary()")
            wait_for(lambda:js("return el('scene-results').textContent.includes('Five-view replay · 1 usable scene · 0 rejected') && el('scene-results').textContent.includes('unmatched 0 → 1')"),
                     "Incorrect five-view comparison")
            before = export(store,days)
            js("location.hash='errors'")
            wait_for(lambda:js("return !el('error-guide').hidden && !el('still-refresh').disabled"),
                     "Missing detector error guide")
            if not js("return el('error-counts').textContent.includes('missed goats 1 · 1 unmatched')"):
                raise RuntimeError("Wrong saved detector error counts")
            colors = js("""
                const c=el('still-canvas'), ctx=c.getContext('2d');
                function sample() {
                  return Array.from(ctx.getImageData(Math.round(.1*c.width)+2,Math.round(.1*c.height)+2,1,1).data);
                }
                const on=sample();
                el('show-errors').click();
                return [on,sample()];
            """)
            if colors!=[[255,173,67,255],[40,245,209,255]] or export(store,days)!=before:
                raise RuntimeError(f"Detector toggle changed review or failed to redraw {colors}")
            print("Missed goat highlighted and prediction layer toggled without changing the export.")
            js("location.hash='hourly'")
            wait_for(lambda:js("return el('still-message').textContent.includes('per UTC hour') && !el('scene-empty').disabled"),
                     "Hourly validation filter unavailable")
            if not js("return el('scene-suggestion').hidden && el('error-guide').hidden && el('scene-guides').hidden"):
                raise RuntimeError("Hourly sample exposed training hints")
            js("location.hash='validation'")
            wait_for(lambda:js("return el('still-choice').length===1 && !el('scene-empty').disabled && el('still-message').textContent.startsWith('Validation ·')"),
                     "Missing independent validation scene")
            if not js("return el('scene-suggestion').hidden && el('error-guide').hidden && el('scene-guides').hidden"):
                raise RuntimeError("Validation scene exposed guidance")
            js("el('scene-empty').click()")
            wait_for(lambda:js("return el('scene-state').textContent.includes('revision 1') && !el('still-refresh').disabled"),
                     "Validation save failed")
            held = [s for s in export(store,days)["samples"] if s["split"]=="validation"]
            if len(held)!=1 or held[0]["labels"]:
                raise RuntimeError("Incorrect validation export")
            js("el('still-refresh').click()")
            wait_for(lambda:js("return el('still-message').textContent.includes('No unreviewed validation')"),
                     "Saved validation scene remained in queue")
            print("Validation review exported separately and left the queue.")
            pending = review_image(store,last,{"box":[3500,3200,4500,4200]})["id"]
            store.crops.suggest(pending,"Nova","White ears")
            request(base+"/url","POST",{"url":app+"/#priority"})
            wait_for(lambda:js(f"""return el('queue-filter').value==='priority' &&
                el('queue-split').value==='train' && el('queue-item').value==='{pending}' &&
                el('queue-item').textContent.includes('stills reviewed that day') &&
                !el('priority-refresh').disabled && !el('priority-refresh').hidden"""),
                "Training priority link did not open the expected crop")
            wait_for(lambda:js("return !el('visual-suggestion').hidden && !el('visual-suggestion').open"),
                     "Assistant hint missing or automatically revealed")
            js("el('visual-suggestion').open=true")
            if not js("return el('suggestion-cue').textContent.includes('Nova')") or store.crops.review(pending)["label"]:
                raise RuntimeError("Hint missing or changed the review")
            store.crops.edit(pending,"Unknown",0,datetime.now(UTC).isoformat())
            js("el('priority-refresh').click()")
            wait_for(lambda:js("return !el('priority-refresh').disabled && !el('queue-item').length"),
                     "Training refresh left reviewed crops in the queue")
            if not js("return el('visual-suggestion').hidden && !el('suggestion-cue').textContent"):
                raise RuntimeError("Hint remained after review")
            print("Priority link opened training only. Refresh removed the externally reviewed crop.")
            store.crops.edit(pending,"Newton",1,datetime.now(UTC).isoformat())
            key = store.crops.review(pending)["provenance"]["session"]
            (folder/"scene-drafts.json").write_text(json.dumps([
                dict(source=key,state="complete",targets=[[900,100,1200,600]])]))
            js("location.hash='drafts'")
            wait_for(lambda:js("return el('still-filter').value==='drafts' && !el('draft-load').disabled"),
                     "No conflicting draft")
            js("el('draft-load').click(); el('draft-save').click()")
            wait_for(lambda:js("return !el('scene-guides').hidden && el('still-message').textContent.includes('pink outlines')"),
                     "Draft advanced past a named crop outside the boxes")
            if js("return el('still-choice').value")!=last or store.crops.review(pending)["revision"]!=2:
                raise RuntimeError("Omission warning changed the selection or crop")
            print("Conflicting draft stayed open after save with the named crop outlined.")
            js("""
              const port=el('still-window'), c=el('still-canvas');
              if (el('still-zoom').value!=='1') throw Error('Previous zoom carried over');
              [...el('guide-links').children].find(b=>b.textContent==='Zoom to outline 1').click();
              if (document.activeElement!==port || el('still-zoom').value!=='3')
                throw Error('Outline button did not magnify the still');
              const center=c.clientWidth*.4-port.scrollLeft;
              if (Math.abs(center-port.clientWidth/2)>2) throw Error('Outline not centered');
              const zoom=el('still-zoom');
              zoom.value='3';
              zoom.dispatchEvent(new Event('change'));
              if (port.scrollLeft<1 || c.clientWidth<2.9*port.clientWidth) throw Error('No zoom');
              zoom.value='1';
              zoom.dispatchEvent(new Event('change'));
              if (port.scrollLeft || port.scrollTop || c.clientWidth!==port.clientWidth)
                throw Error('Failed to restore full still');
            """)
            print("Zoomed correction exported in source coordinates. Fit restored the complete still.")
        finally:
            request(base,"DELETE")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
