"use strict";
const el=id=>document.getElementById(id);
const ctx=el("video").getContext("2d");
let recordings=[], clip, images=[], index=0, timer=null, ready=false;

function draw(){
  if(!ready)return;
  const f=clip.frames[index], [width,height]=clip.size;
  ctx.drawImage(images[index],0,0);
  const names=[];
  for(const {name,box} of f.detections){
    const [x,y,r,b]=box.map((n,i)=>n*(i%2?540/height:960/width));
    ctx.strokeStyle=name?"#85ffab":"#ffce6a";
    ctx.lineWidth=3;
    if(el("outlines").checked)ctx.strokeRect(x,y,r-x,b-y);
    if(!name)continue;
    names.push(name);
    ctx.font="bold 24px system-ui";
    const w=ctx.measureText(name).width+20, left=Math.min(x,960-w), top=Math.max(0,y-41);
    ctx.fillStyle="#0e2d21";
    ctx.fillRect(left,top,w,37);
    ctx.fillStyle="#85ffab";
    ctx.fillText(name,left+10,top+27);
  }
  el("seek").value=index;
  el("time").textContent=(f.ms/1000).toFixed(2)+" s · "+(index+1)+" / "+images.length;
  el("prediction").textContent=names.length?"Predicted · "+names.join(", "):
    f.detections.length?"Detection without a confident name":"No detection";
}
function pause(){
  clearTimeout(timer);timer=null;el("play").textContent="Play";
}
function play(){
  if(!ready)return;
  pause();
  el("play").textContent="Pause";
  const next=(index+1)%images.length;
  const delay=next?clip.frames[next].ms-clip.frames[index].ms:200;
  timer=setTimeout(()=>{index=next;draw();play();},delay/Number(el("rate").value));
}
async function load(){
  pause();ready=false;images=[];index=0;
  ctx.clearRect(0,0,960,540);
  el("time").textContent=el("prediction").textContent="";
  el("recording").disabled=el("play").disabled=el("seek").disabled=true;
  clip=recordings[el("recording").selectedIndex];
  try{
    for(let i=0;i<clip.frames.length;i++){
      el("message").textContent="Loading frame "+(i+1)+" of "+clip.frames.length+"…";
      const image=new Image();
      image.src="/api/clips/"+clip.session+"/"+i+"/image";
      await image.decode();
      if(image.naturalWidth!==960||image.naturalHeight!==540)throw Error();
      images.push(image);
    }
    ready=true;
    el("play").disabled=el("seek").disabled=false;
    el("seek").max=images.length-1;
    el("message").textContent=(clip.trial?"Experimental left crop · Unverified · ":"")+clip.frames.filter(f=>f.detections.some(d=>d.name)).length+
      " of "+images.length+" frames have a predicted name.";
    draw();
    if(!matchMedia("(prefers-reduced-motion: reduce)").matches)play();
  }catch{
    el("message").textContent="Recording unavailable or expired. Reload to refresh.";
  }finally{el("recording").disabled=false;}
}
el("recording").onchange=load;
el("play").onclick=()=>timer?pause():play();
el("seek").oninput=()=>{pause();index=Number(el("seek").value);draw();};
el("rate").onchange=()=>{if(timer)play();};
el("outlines").onchange=draw;
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
(async()=>{
  try{
    const response=await fetch("/api/clips/playback",{cache:"no-store"});
    if(!response.ok)throw Error();
    recordings=await response.json();
    if(!recordings.length){el("message").textContent="No scored training recordings available.";return;}
    for(const c of recordings){
      const count=c.frames.filter(f=>f.detections.some(d=>d.name)).length;
      el("recording").add(new Option(c.day+(c.trial?" · Left crop trial":"")+" · "+count+"/"+c.frames.length+" named · "+c.session.slice(0,8)));
    }
    const dated=recordings.findIndex(c=>"#day="+c.day+(c.trial?"&trial="+c.trial:"")===location.hash);
    if(location.hash && dated<0){
      el("message").textContent="Linked recording unavailable. Choose another recording.";
      el("recording").selectedIndex=-1;el("recording").disabled=false;
      return;
    }
    const named=recordings.findIndex(c=>c.frames.some(f=>f.detections.some(d=>d.name)));
    el("recording").selectedIndex=dated>=0?dated:Math.max(0,named);
    await load();
  }catch{el("message").textContent="Could not load predictions. Reload to retry.";}
})();
