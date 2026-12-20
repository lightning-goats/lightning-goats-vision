// Exercise the regular canvas renderer at 30 Hz between 5 Hz observations.
// The scripted motion is linear except at camera cuts and visibility changes.
window.motionGaps = function(clips,width,height,delay,drops,limit,fast,shift) {
  const now=Date.now, origin=now(), line=ctx.lineTo, text=ctx.fillText;
  canvas.style.width=width+"px";
  canvas.style.height=height+"px";
  geometry={crop:[0,0,1,1],scene:[0,0,1,1],mirror:false,reserved:[]};
  geometry.motion_limit=limit==="motion";
  geometry.five_hz_guard=limit==="guard" || geometry.motion_limit;
  if(geometry.five_hz_guard)limit=650;
  const results={};
  try {
    for(const clip of clips) {
      clear();
      ordering=undefined;
      const rows=clip.frames, gap=Math.ceil((clip.encounter==="crowd"?6:9)/(fast?2:1))+shift;
      const stats={visible:0,drawn:0,wrong:0,absent:0,outside:0,unsupported:0,duplicate:0,
                   expired:0,ages:[],distances:[]};
      let next=0, epoch, start, painted, tip;
      ctx.lineTo=function(x,y){tip=[x,y];return line.call(this,x,y);};
      ctx.fillText=function(label,...args) {
        if(label!=="SIMULATION · PRIVATE")painted.push({name:label,tip});
        return text.call(this,label,...args);
      };
      for(let tick=0;tick<rows.length*6;tick++) {
        const t=Math.round(tick*1000/30),i=Math.floor(tick/6);
        Date.now=()=>origin+t;
        while(next<rows.length && rows[next].ms+delay<=t) {
          const seq=next++, f=rows[seq];
          if(seq>=gap && seq<gap+drops)continue;
          if(epoch!==f.epoch){epoch=f.epoch;start=origin+f.ms;}
          accept({version:1,simulated:true,epoch:String(epoch),epoch_ms:start,seq,
            frame_ms:origin+f.ms,expires_ms:origin+f.ms+limit,reserved:[],
            tracks:f.tags.map(({id,name,box:[x,y,r,b]})=>({id,name,box:[x,y,r-x,b-y]}))});
        }
        const current=rows[i],after=rows[i+1];
        const animals=current.animals.map(a=>{
          const peer=after?.epoch===current.epoch && after.animals.find(b=>b.name===a.name);
          const [x,y,r]=a.box.map((v,k)=>peer?v+(peer.box[k]-v)*(t-current.ms)/200:v);
          return {name:a.name,x:(x+r)*width/2,y:y*height,half:(r-x)*width/2};
        });
        painted=[];
        renderFrame(0);
        stats.visible+=animals.length;
        if(new Set(painted.map(p=>p.name)).size!==painted.length)stats.duplicate++;
        for(const {name,tip:[px,py]} of painted) {
          stats.drawn++;
          const age=Date.now()-active.frame_ms;
          stats.ages.push(age);
          if(age>=limit || Date.now()>=active.expires_ms)stats.expired++;
          if(!current.tags.some(tag=>tag.name===name))stats.unsupported++;
          const own=animals.find(a=>a.name===name);
          const distance=a=>Math.hypot(a.x-px,a.y-py);
          if(!own)stats.absent++;
          else {
            stats.distances.push(distance(own));
            if(Math.abs(px-own.x)>own.half)stats.outside++;
          }
          if(animals.some(a=>a!==own && Math.abs(px-a.x)<=a.half &&
             distance(a)<=Math.hypot(a.half,a.half) && (!own || distance(a)+.01<distance(own))))stats.wrong++;
        }
      }
      results[clip.encounter]=stats;
    }
    return results;
  } finally {
    Date.now=now;ctx.lineTo=line;ctx.fillText=text;clear();ordering=undefined;
  }
};
