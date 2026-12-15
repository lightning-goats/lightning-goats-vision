// Capture only name draws. Use the detector box associated with each painted tag.
window.displayReplay = function(clips,width,height) {
  const original = ctx.fillText, now = Date.now;
  const origin = now();
  canvas.style.width=width+"px";
  canvas.style.height=height+"px";
  geometry={crop:[0,0,1,1],scene:[0,0,1,1],mirror:false,reserved:[]};
  try {
    for (const clip of clips) {
      clear();
      ordering=undefined;
      let epoch, start;
      for (const frame of clip.frames) {
        Date.now=()=>origin+frame.ms;
        if (epoch!==frame.epoch) {
          epoch=frame.epoch;
          start=Date.now();
        }
        const painted=[];
        ctx.fillText=function(label,...args) {
          original.call(ctx,label,...args);
          if (label==="SIMULATION · PRIVATE") return;
          const tag=frame.tags.find(t=>t.name===label);
          if (!tag) throw Error("Unattributed display");
          painted.push(tag);
        };
        accept({version:1,simulated:true,epoch:String(epoch),epoch_ms:start,seq:frame.ms/200,
          frame_ms:Date.now(),expires_ms:Date.now()+650,reserved:[],
          tracks:frame.tags.map(({id,name,box:[x,y,r,b]})=>({id,name,box:[x,y,r-x,b-y]}))});
        renderFrame(0);
        for (const tag of frame.tags) {
          if (!painted.includes(tag)) {
            const target=frame.animals.find(a=>a.box.every((v,i)=>v===tag.box[i]));
            if (!target || target.withheld) throw Error("Unexpected suppressed track");
            target.withheld="layout";
          }
        }
        frame.tags=painted;
      }
    }
    return clips;
  } finally {
    ctx.fillText=original;
    Date.now=now;
    clear();
  }
};
