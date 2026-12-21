"""Local layout stress test. Only reviewed training rectangles, no names or pixels."""
import json
from dashboard import Store, ROOT
from detector_dataset import latest,labels
from snapshot_archive import training_scene,outside_targets
from recognition import digest


def scenes(store):
    result=[]
    with store.connect() as db:
        db.execute("BEGIN")
        for key,raw,role in latest(db):
            if role!="train":
                continue
            row=json.loads(raw)
            if (row["kind"]!="operator scene review" or row["state"]!="complete"
                    or not training_scene(db,dict(session=key,received=row["received"]),row)
                    or outside_targets(db,row) or len(row["targets"])<2):
                continue
            w,h=row["frame_size"]
            labels(row["targets"],(w,h))
            result.append([[x*960/w,y*540/h,r*960/w,b*540/h] for x,y,r,b in row["targets"]])
    return result


def check(js):
    config=json.loads((ROOT/"config.json").read_text())
    rows=scenes(Store(ROOT/config["database"],config))
    if not rows:
        raise ValueError("No reviewed groups")
    script="""
    const rows=DATA;
    const counts={};
    for(const w of [80,100,120]){
      let shown=0,full=0,common=0,jumps=0,after=0,max=0,peak=0;
      let entering=0,entryPeak=0;
      for(const boxes of rows){
        const items=boxes.map((box,i)=>({box,name:String(i+1)}));
        const tags=placeTags(items,()=>w);
        for(const removed of items){
          const remaining=items.filter(i=>i!==removed);
          const raw=placeTags(remaining,()=>w);
          const returned=settle(items,tags,raw);
          const returning=boxes.slice();
          for(const t of returned){
            if(returning.some(([a,b,c,d])=>t.left<c && t.left+t.width>a && t.top<d && t.top+45>b))
              throw Error("Entry collision");
            returning.push([t.left,t.top,t.left+t.width,t.top+45]);
            const old=raw.find(p=>p.name===t.name);
            if(old){
              const delta=Math.abs(t.left-old.left);
              entering+=Number(delta>4);
              entryPeak=Math.max(entryPeak,delta);
            }
          }
          const stable=settle(remaining,raw,tags);
          if(stable.length!==raw.length)throw Error("Tag count changed");
          const blocked=remaining.map(i=>i.box);
          for(const tag of stable){
            const {left,top,width,anchor,name}=tag;
            if(name===removed.name || left<0 || left+width>960 || anchor<left || anchor>left+width ||
               blocked.some(([a,b,c,d])=>left<c && left+width>a && top<d && top+45>b))
              throw Error("Invalid adjusted label");
            blocked.push([left,top,left+width,top+45]);
            const old=tags.find(t=>t.name===name);
            if(!old)continue;
            common++;
            const before=Math.abs(raw.find(t=>t.name===name).left-old.left);
            const delta=Math.abs(left-old.left);
            jumps+=Number(before>4);
            after+=Number(delta>4);
            max=Math.max(max,before);
            peak=Math.max(peak,delta);
          }
        }
        shown+=tags.length;
        full+=Number(tags.length===boxes.length);
        const used=boxes.slice();
        for(const {left,top,width,anchor,name} of tags){
          const right=left+width,bottom=top+45;
          const [x,y,r]=items[Number(name)-1].box;
          if(left<0 || right>960 || top<0 || bottom>540 ||
             Math.abs(anchor-(x+r)/2)>.001 || Math.abs(bottom-y+4)>.001 ||
             anchor<left || anchor>right ||
             used.some(([a,b,c,d])=>left<c && right>a && top<d && bottom>b))
            throw Error("Layout conflict");
          used.push([left,top,right,bottom]);
        }
      }
      counts[w+20]={shown,full,common,jumps,after,max,peak,entering,entryPeak};
    }
    return counts;
    """
    print("Geometry",digest(rows)[:12],len(rows),sum(map(len,rows)),js(script.replace("DATA",json.dumps(rows))))
