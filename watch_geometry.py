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
      let shown=0,full=0;
      for(const boxes of rows){
        const items=boxes.map((box,i)=>({box,name:String(i+1)}));
        const tags=placeTags(items,()=>w);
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
      counts[w+20]={shown,full};
    }
    return counts;
    """
    print("Geometry",digest(rows)[:12],len(rows),sum(map(len,rows)),js(script.replace("DATA",json.dumps(rows))))
