"""Measure private canvas drawing against archived detector anchors."""
from math import hypot,ceil


def motion(clip,draws):
    width,height=clip["size"]
    prior={}
    steps=[]
    offsets=[]
    hidden=0
    for frame,draw in zip(clip["frames"],draws,strict=True):
        current={}
        detections=[p for p in frame["detections"] if p.get("name")]
        for (name,left,top),(tip_x,tip_y) in zip(draw["text"],draw["tips"],strict=True):
            matches=[p["box"] for p in detections if p["name"]==name]
            if len(matches)!=1 or name in current:
                raise ValueError("Stale or duplicate replay tag")
            x,y,r,_=matches[0]
            anchor=(x+r)*480/width
            above=y*540/height
            if hypot(tip_x-anchor,tip_y+4-above)>.001 or abs(top+22-above)>.001:
                raise ValueError("Pointer displaced from detection")
            current[name]=(left,top,anchor)
            if name in prior:
                a,b,c=prior[name]
                steps.append(hypot(left-a,top-b))
                offsets.append(abs((left-a)-(anchor-c)))
        hidden+=len(detections)-len(current)
        if ("Some tags hidden" in draw["status"])!=(len(detections)>len(current)):
            raise ValueError("Incorrect suppression notice")
        prior=current
    def stats(values):
        if not values:
            return None
        values=sorted(values)
        return dict(median=(values[(len(values)-1)//2]+values[len(values)//2])/2,
                    p95=values[ceil(.95*len(values))-1])
    return dict(pairs=len(steps),hidden=hidden,movement=stats(steps),offset_change=stats(offsets))


def capture(js):
    return js("""
        const seek=by("seek"),calls=[],pen=by("video").getContext("2d");
        const text=pen.fillText,line=pen.lineTo;
        try{
          for(let i=0;i<=Number(seek.max);i++){
            const row={text:[],tips:[]};
            let first=true;
            pen.fillText=function(...args){row.text.push(args);return text.apply(this,args);};
            pen.lineTo=function(...args){
              if(first)row.tips.push(args);
              first=!first;
              return line.apply(this,args);
            };
            seek.value=i;
            seek.dispatchEvent(new Event("input"));
            row.status=by("prediction").textContent;
            calls.push(row);
          }
        }finally{pen.fillText=text;pen.lineTo=line;}
        return calls;
    """)
