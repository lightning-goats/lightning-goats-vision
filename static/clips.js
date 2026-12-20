"use strict";
const el=id=>document.getElementById(id);
const canvas=el("frame"), ctx=canvas.getContext("2d");
const names=["Unknown","Cosmo","Nova","Newton","Rowan","Dexter","Defer"];
for (const name of names) el("name").add(new Option(name));
let clips=[],clip=null,index=0,frame=null,image=null,boxes=[],start=null;
let busy=false,dirty=false,stale=false;
const route=()=>"/api/clips/"+clip.session+"/"+index;
function status(text,alert=false) {
  el("status").textContent=text;
  el("status").classList.toggle("alert",alert);
}
function controls() {
  const locked=busy||stale||!image||!!start;
  el("clip").disabled=busy||dirty||!!start||!clips.length;
  el("position").disabled=locked||dirty;
  el("prev").disabled=locked||dirty||index===0;
  el("next").disabled=locked||dirty||index>=clip.frames-1;
  el("name").disabled=locked;
  el("crossing").disabled=locked||!boxes.length;
  el("pending").disabled=locked||dirty;
  el("save").disabled=locked||!dirty||!boxes.length||!el("crossing").value;
  el("empty").disabled=locked||!!boxes.length;
  el("reload").disabled=busy||!!start;
  el("reload").textContent=dirty?"Discard and reload":"Reload";
  el("boxes").replaceChildren();
  boxes.forEach((b,i)=>{
    const button=document.createElement("button");
    button.textContent="Remove "+(i+1)+" · "+b.name;
    button.disabled=locked;
    button.onclick=()=>{boxes.splice(i,1);changed();};
    const row=document.createElement("div");
    row.className="queue-bar";
    row.append(button);
    for(const [key,title,choices] of [
      ["motion","Motion",{still:"Still",moving:"Moving"}],
      ["visibility","Visibility",{clear:"Clear",occluded:"Partly hidden"}]
    ]) {
      const label=document.createElement("label"),pick=document.createElement("select");
      pick.add(new Option("Unsure","unsure"));
      for(const [value,text] of Object.entries(choices)) pick.add(new Option(text,value));
      pick.value=b[key]??"unsure";
      pick.disabled=locked;
      pick.setAttribute("aria-label",title+" for outline "+(i+1));
      pick.onchange=()=>{
        b[key]=pick.value;
        changed();
        el("boxes").querySelectorAll("select")[2*i+Number(key==="visibility")].focus();
      };
      label.append(title+" ",pick);
      row.append(label);
    }
    el("boxes").append(row);
  });
}
function draw(end) {
  ctx.clearRect(0,0,960,540);
  if (!image) return;
  ctx.drawImage(image,0,0);
  const [w,h]=frame.size;
  const targets=boxes.slice();
  if (start && end) targets.push({name:el("name").value,box:rectangle(end)});
  targets.forEach(({name,box},i)=>{
    const [x,y,r,b]=box.map((v,j)=>v*(j%2?540/h:960/w));
    const color=i===boxes.length?"#fff":"#ffdf75";
    ctx.lineWidth=3;ctx.strokeStyle=color;ctx.strokeRect(x,y,r-x,b-y);
    const text=(i+1)+" "+name;
    ctx.font="bold 18px sans-serif";
    const width=ctx.measureText(text).width+10, left=Math.min(x,960-width),top=Math.max(0,y-25);
    ctx.fillStyle="#11201e";ctx.fillRect(left,top,width,25);
    ctx.fillStyle=color;ctx.fillText(text,left+5,top+19);
  });
}
el("crossing").onchange=changed;
function changed() {
  if (!boxes.length) el("crossing").value="";
  dirty=true;status("Unsaved changes · save or discard before moving on.",true);
  draw();controls();
}
function point(event) {
  const r=canvas.getBoundingClientRect();
  return [(event.clientX-r.left)/r.width,(event.clientY-r.top)/r.height].map(
    (v,i)=>Math.round(Math.max(0,Math.min(1,v))*frame.size[i]));
}
function rectangle(end) {
  return [Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])];
}
canvas.onpointerdown=e=>{
  if (!e.isPrimary||e.button!==0||el("name").disabled) return;
  const name=el("name").value;
  if (boxes.length>=8 || (!["Unknown","Defer"].includes(name)&&boxes.some(b=>b.name===name))) {
    status("Choose another identity or remove the previous outline.",true);return;
  }
  canvas.setPointerCapture(e.pointerId);
  start=point(e);controls();
};
canvas.onpointermove=e=>{if(start&&e.isPrimary)draw(point(e));};
canvas.onpointerup=e=>{
  if (!start||!e.isPrimary) return;
  const box=rectangle(point(e));
  start=null;
  if (stale||box[2]-box[0]<4||box[3]-box[1]<4) {draw();controls();return;}
  boxes.push({box,name:el("name").value});changed();
};
canvas.onlostpointercapture=()=>{if(start){start=null;draw();controls();}};
function saved() {
  status((frame.revision?"Saved · revision "+frame.revision:"Unreviewed")+" · "+clip.reviewed+" of "+clip.frames+" frames reviewed");
}
let reportRequest=0;
function resetMetrics() {
  reportRequest++;
  el("progress").textContent="";
  el("scores").replaceChildren();el("pending").hidden=true;
}
async function metrics() {
  resetMetrics();
  const token=reportRequest;
  try {
    const response=await fetch("/api/clips/"+clip.session+"/metrics");
    if(!response.ok) throw Error();
    const {pending,total,has_run,metrics:m,ambiguous}=await response.json();
    if(reportRequest!==token)return;
    el("progress").textContent=(total-pending.length)+" / "+total+" frames complete. "+
      (!has_run?"Waiting for detector and identity replay.":ambiguous?"Overlapping boxes make the match ambiguous. Review the outlines.":m?"Confirmed names before overlay layout.":"Predictions ready.");
    if(pending.length) {
      el("pending").hidden=false;
      el("pending").onclick=()=>load(pending.find(i=>i>index)??pending[0]);
    }
    if(!m)return;
    const table=document.createElement("table");
    table.className="motion-table";
    const header=table.insertRow();
    for(const label of ["Goat","Correct","Named","Identifiable","Precision","Coverage"]) {
      const th=document.createElement("th");th.textContent=label;header.append(th);
    }
    const pct=n=>n===null?"—":(100*n).toFixed(1)+"%";
    for(const [name,s] of Object.entries({Overall:m.overall,...m.goats})) {
      const row=table.insertRow();
      for(const value of [name,s.correct,s.named,s.identifiable,pct(s.precision),pct(s.coverage)]) row.insertCell().textContent=value;
    }
    const p=document.createElement("p");
    p.textContent="Detections "+m.detections.hits+" / "+m.overall.visible+" · Extra "+m.detections.extra+
      " · Duplicate name frames "+m.duplicate_frames.length+" · Switches "+m.overall.switches+
      " · Longest error "+m.longest_error_ms+" ms · Unnamed "+m.overall.unnamed*200+" ms across goats";
    el("scores").append(table,p);
    for(const [key,title] of [["identifiable","Identifiable"],["unresolved","Unknown or deferred"]]) {
      const counts=m.breakdown?.[key];
      if(!counts?.visible)continue;
      const line=document.createElement("p");
      line.textContent=title+" · "+counts.visible+" observations · "+counts.missed+" missed · "+
        counts.withheld+" detected without a name · "+counts.named+" named";
      el("scores").append(line);
    }
    const labels={clear_still:"Clear and still",clear_moving:"Clear and moving",
      motion_still:"Still",motion_moving:"Moving",motion_unsure:"Motion unsure",
      visibility_clear:"Clear",visibility_occluded:"Partly hidden",visibility_unsure:"Visibility unsure"};
    if (Object.keys(m.conditions||{}).length) {
      const heading=document.createElement("h3"),note=document.createElement("p");
      heading.textContent="Motion and visibility";
      note.textContent="Groups overlap. Each count refers to one goat in one frame. Extra tags count only in overall results.";
      el("scores").append(heading,note);
      for(const [key,label] of Object.entries(labels)) {
        const c=m.conditions[key];
        if(!c)continue;
        const line=document.createElement("p"),jump=document.createElement("button");
        jump.textContent=label+" · "+c.visible;
        jump.onclick=()=>{
          if(busy||dirty||start||stale)return;
          load(c.frames.find(n=>n>index)??c.frames[0]);
          canvas.scrollIntoView();
        };
        line.append(jump," · "+c.correct+" correct · "+c.wrong+" wrong · "+c.missed+
          " missed · "+c.withheld+" withheld · "+c.unresolved_named+" named without verified identity");
        el("scores").append(line);
      }
    }
    const gaps=(m.gaps||[]).filter((g,i,list)=>list.findIndex(x=>x.ms===g.ms&&x.state===g.state)===i);
    for(const [label,events] of [["Error",m.errors],["Crossing",m.crossings],["Recovery",m.recoveries],["Duplicate",m.duplicate_frames],["Gap",gaps]]) {
      for(const event of events) {
        const b=document.createElement("button"), i=(event.start_ms??event.ms)/200;
        b.textContent=(label==="Gap"?(event.state==="missed"?"Missed":"Withheld"):label)+" · frame "+(i+1)+(event.shown?" · "+event.expected+" → "+event.shown:"")+
          (label==="Recovery"?" · "+event.name+" · "+(event.delay_ms===null?"Not recovered":event.delay_ms+" ms"):"");
        b.onclick=()=>{if(!busy&&!dirty&&!start&&!stale){load(i);canvas.scrollIntoView();}};
        el("scores").append(b);
      }
    }
  } catch {if(reportRequest===token)el("progress").textContent="Metrics unavailable. Reload to refresh.";}
}
function neighbors() {
  const group=el("context");
  group.replaceChildren();
  if (!image || stale || !el("neighbors").open) return;
  for (const offset of [-1,1]) {
    const n=index+offset;
    if(n<0 || n>=clip.frames)continue;
    const figure=document.createElement("div"), img=new Image();
    figure.style.flex="1 1 260px";
    img.style.width="100%";
    img.alt="Frame "+(n+1);
    img.onerror=()=>figure.replaceChildren(img.alt+" unavailable");
    img.src="/api/clips/"+clip.session+"/"+n+"/image";
    figure.append((offset<0?"Previous":"Next")+" · frame "+(n+1),img);
    group.append(figure);
  }
}
el("neighbors").ontoggle=neighbors;
async function load(target,refresh=false,link=null) {
  if (busy||start) return;
  resetMetrics();busy=true;dirty=false;stale=false;boxes=[];image=null;frame=null;neighbors();draw();controls();
  status("Loading…");
  try {
    if (refresh) {
      const response=await fetch("/api/clips");
      if (!response.ok) throw Error();
      clips=await response.json();
      const previous=link?.session??clip?.session;
      el("clip").replaceChildren();
      clips.forEach((c,i)=>el("clip").add(new Option(c.day+" · "+c.frames+" frames · "+c.session.slice(0,8),String(i))));
      if (!clips.length) {status("No training clips available.");return;}
      const match=clips.findIndex(c=>c.session===previous);
      if (link && (match<0 || target>=clips[match].frames)) {
        el("clip").selectedIndex=-1;
        status("Linked training frame unavailable or expired. Choose another recording.",true);
        return;
      }
      if (match<0) target=0;
      el("clip").selectedIndex=Math.max(0,match);
    }
    clip=clips[el("clip").selectedIndex];index=target;
    el("position").max=clip.frames-1;el("position").value=index;
    const response=await fetch(route());
    if (!response.ok) throw Error();
    frame=await response.json();
    if (link && (frame.hash!==link.hash || frame.frame!==target)) {
      frame=null;clip=null;stale=true;
      el("clip").selectedIndex=-1;
      status("Linked frame has changed. Choose a recording to continue.",true);
      return;
    }
    const img=new Image();img.src=route()+"/image";await img.decode();
    if (img.naturalWidth!==960||img.naturalHeight!==540) throw Error();
    image=img;boxes=frame.boxes.slice();
    el("crossing").value=frame.crossing===null?"":frame.crossing?"yes":"no";
    metrics();
    el("counter").textContent=(index+1)+" / "+clip.frames+" · "+(frame.ms/1000).toFixed(2)+" s";
    draw();saved();neighbors();
  } catch {stale=true;status("Frame unavailable. Reload to refresh the clip list.",true);}
  finally {busy=false;controls();}
}
async function save() {
  if (busy||stale||!frame||start) return;
  busy=true;controls();status("Saving…");
  const edit={revision:frame.revision,hash:frame.hash,boxes,crossing:!!boxes.length && el("crossing").value==="yes"};
  try {
    const response=await fetch(route(),{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(edit)});
    if (response.status===409) {resetMetrics();stale=true;status("Conflict · another review was saved. Reload before editing.",true);return;}
    if (!response.ok) throw Error();
    const updated=await response.json();
    if (updated.hash!==frame.hash||updated.revision!==frame.revision+1) throw Error();
    if (!frame.revision) clip.reviewed++;
    frame=updated;dirty=false;saved();metrics();
  } catch {resetMetrics();stale=true;status("Save unconfirmed. Reload to check the stored revision.",true);}
  finally {busy=false;controls();}
}
el("prev").onclick=()=>load(index-1);
el("next").onclick=()=>load(index+1);
el("position").onchange=()=>load(Number(el("position").value));
el("clip").onchange=()=>load(0);
el("reload").onclick=()=>load(index,true);
el("empty").onclick=el("save").onclick=save;
window.addEventListener("offline",()=>{stale=true;controls();status("Offline · frame stale.",true);});
window.addEventListener("online",()=>{if (!dirty&&!busy)load(index,true);});
window.addEventListener("beforeunload",e=>{if(dirty||busy){e.preventDefault();e.returnValue="";}});
window.addEventListener("keydown",e=>{
  if (["INPUT","SELECT"].includes(e.target.tagName)) return;
  if(e.key==="ArrowLeft")el("prev").click();
  if(e.key==="ArrowRight")el("next").click();
});
const linked=/^#clip=([a-f0-9]{64})&frame=(\d{1,2})&hash=([a-f0-9]{64})$/.exec(location.hash);
if (linked) load(Number(linked[2]),true,{session:linked[1],hash:linked[3]});
else if (location.hash) status("Invalid training frame link. Reload the clip list to continue.",true);
else load(0,true);
