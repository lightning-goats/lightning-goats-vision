"use strict";
const el=id=>document.getElementById(id);
const ctx=el("video").getContext("2d");
let recordings=[], clip, images=[], index=0, timer=null, ready=false;

// Native replay pixels. Keep the pointer over its own box and reserve its entire path.
function placeTags(items,measure){
  const centered=arrange(items,measure,false);
  if(centered.length===items.filter(p=>p.name).length)return centered;
  const compact=arrange(items,measure,true);
  return compact.length>centered.length?compact:centered;
}

function arrange(items,measure,compact){
  const tags=[];
  const occupied=items.map(item=>item.box);
  const unique=items.filter(item=>item.name && items.filter(p=>p.name===item.name).length===1);
  for(const {name,box:[x,y,r]} of unique.sort((a,b)=>a.box[0]-b.box[0])){
    const width=Math.ceil(measure(name))+20, anchor=(x+r)/2, top=y-49;
    if(top<0 || width>960)continue;
    const clamp=x=>Math.max(0,Math.min(960-width,x));
    const positions=[.5,.75,.25,.9,.1].map(bias=>clamp(anchor-width*bias));
    if(compact){
      // A left-to-right pass can free room for the next name without moving the pointer.
      const min=clamp(anchor-width+10), max=clamp(anchor-10);
      positions.push(min,...occupied.map(box=>box[2]+3).filter(x=>x>=min && x<=max));
      positions.sort((a,b)=>a-b);
    }
    for(const left of positions){
      const right=left+width;
      if(occupied.some(([a,b,c,d])=>left<c+3 && right>a-3 && top<d+3 && y-4>b-3))continue;
      tags.push({name,left,top,width,anchor});
      occupied.push([left,top,right,y-4]);
      break;
    }
  }
  return tags;
}

function draw(){
  if(!ready)return;
  const f=clip.frames[index], [width,height]=clip.size;
  ctx.drawImage(images[index],0,0);
  const items=f.detections.map(({name,box})=>({name,
    box:box.map((n,i)=>n*(i%2?540/height:960/width))}));
  const names=items.filter(item=>item.name).map(item=>item.name);
  if(el("outlines").checked){
    for(const {name,box:[x,y,r,b]} of items){
      ctx.strokeStyle=name?"#85ffab":"#ffce6a";
      ctx.lineWidth=3;
      ctx.strokeRect(x,y,r-x,b-y);
    }
  }
  ctx.font="bold 24px system-ui";
  const tags=placeTags(items,name=>ctx.measureText(name).width);
  for(const {name,left,top,width:w,anchor} of tags){
    ctx.fillStyle="#0e2d21";
    ctx.fillRect(left,top,w,37);
    const base=Math.min(left+w-8,Math.max(left+8,anchor));
    ctx.beginPath();
    ctx.moveTo(base-7,top+37);
    ctx.lineTo(anchor,top+45);
    ctx.lineTo(base+7,top+37);
    ctx.fill();
    ctx.fillStyle="#85ffab";
    ctx.fillText(name,left+10,top+27);
  }
  el("seek").value=index;
  el("time").textContent=(f.ms/1000).toFixed(2)+" s · "+(index+1)+" / "+images.length;
  el("prediction").textContent=names.length?"Predicted · "+names.join(", "):
    f.detections.length?"Detection without a confident name":"No detection";
  if(tags.length<names.length)el("prediction").textContent+=" · Some tags hidden for clarity";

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
let generation=0;
const namedFrame=f=>f.detections.some(d=>d.name);
const link=c=>"#day="+c.day+(c.trial?"&trial="+c.trial:"");
async function load(){
  const token=++generation;
  pause();ready=false;images=[];index=0;
  ctx.clearRect(0,0,960,540);
  el("time").textContent=el("prediction").textContent="";
  el("next-name").disabled=true;
  el("seek").value=0;
  el("recording").disabled=el("play").disabled=el("seek").disabled=true;
  clip=recordings[el("recording").selectedIndex];
  if(!clip){
    el("message").textContent="Linked recording unavailable. Choose another recording.";
    el("recording").disabled=false;
    return;
  }
  try{
    for(let i=0;i<clip.frames.length;i++){
      el("message").textContent="Loading frame "+(i+1)+" of "+clip.frames.length+"…";
      const image=new Image();
      image.src="/api/clips/"+clip.session+"/"+i+"/image";
      await image.decode();
      if(token!==generation)return;
      if(image.naturalWidth!==960||image.naturalHeight!==540)throw Error();
      images.push(image);
    }
    ready=true;
    el("next-name").disabled=!clip.frames.some(namedFrame);
    el("play").disabled=el("seek").disabled=false;
    el("seek").max=images.length-1;
    el("message").textContent=(clip.trial?"Experimental left crop · Unverified · ":"")+clip.frames.filter(f=>f.detections.some(d=>d.name)).length+
      " of "+images.length+" frames have a predicted name.";
    draw();
    if(!document.hidden && !matchMedia("(prefers-reduced-motion: reduce)").matches)play();
  }catch{
    if(token!==generation)return;
    images=[];
    el("message").textContent="Recording unavailable or expired. Reload to refresh.";
  }finally{if(token===generation)el("recording").disabled=false;}
}
function followLink(){
  const named=recordings.findIndex(c=>c.frames.some(namedFrame));
  el("recording").selectedIndex=location.hash ?
    recordings.findIndex(c=>link(c)===location.hash) : Math.max(0,named);
  return load();
}
el("recording").onchange=()=>{
  history.replaceState(null,"",link(recordings[el("recording").selectedIndex]));
  load();
};
el("next-name").onclick=()=>{
  if(!ready)return;
  pause();
  for(let step=1;step<=images.length;step++){
    const next=(index+step)%images.length;
    if(namedFrame(clip.frames[next])){
      index=next;
      draw();
      return;
    }
  }
};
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
    window.addEventListener("hashchange",followLink);
    await followLink();
  }catch{el("message").textContent="Could not load predictions. Reload to retry.";}
})();
