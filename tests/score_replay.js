window.scoreReplay = function(width,height) {
  clear();
  ordering = undefined;
  canvas.style.width = width+"px";
  canvas.style.height = height+"px";
  geometry = {crop:[0,0,1,1],scene:[0,0,1,1],mirror:false,reserved:[]};
  const clock = Date.now, paint = ctx.fillText;
  let now = clock(), seq = 0, epoch = now, labels = [];
  const nova = {name:"Nova",goat_id:"nova",id:"a",box:[.45,.64,.1,.2]};
  const cosmo = {...nova,name:"Cosmo",goat_id:"cosmo"};
  const data = {version:1,revision:4,start_ms:now-500,generated_ms:now,expires_ms:now+500,
    sats:{nova:1250,cosmo:0,newton:3,rowan:4,dexter:5}};
  function drawTest(scores,tracks=[nova],reserved=[]) {
    labels = [];
    accept({version:1,epoch:String(epoch),epoch_ms:epoch,seq:++seq,simulated:true,
      frame_ms:now,expires_ms:now+650,tracks,reserved,scores});
    renderFrame(performance.now());
    return labels;
  }
  function expect(expected,actual) {
    if (JSON.stringify(expected)!==JSON.stringify(actual))
      throw Error("Score frame "+seq+" expected "+JSON.stringify(expected)+" got "+JSON.stringify(actual));
  }
  try {
    Date.now = () => now;
    ctx.fillText = function(text,...args) {
      if (!text.includes("SIMULATION")) labels.push(text);
      paint.call(this,text,...args);
    };
    const full = "Nova · ⚡ 1,250 sats";
    for (const [goat_id,name] of goatNames) {
      expect([name+" · ⚡ "+data.sats[goat_id].toLocaleString("en-US")+" sats"],
        drawTest(data,[{...nova,goat_id,name}]));
    }
    expect(["Cosmo · ⚡ 0 sats"],drawTest(data,[cosmo]));
    expect(["Cosmo"],drawTest(data,[{...cosmo,goat_id:"nova"}]));
    expect([],drawTest(data,[]));
    expect([full],drawTest(data,[{...nova,id:"new-track"}]));
    for (const sats of [null,{}, {nova:null},{nova:-1},{nova:1.5},{nova:"20"},{unknown:4}])
      expect(["Nova"],drawTest({...data,sats,revision:latestScores.revision+1}));
    expect(["Nova"],drawTest(undefined));
    expect([full],drawTest({...data,revision:8}));
    const changed = {...data,revision:9,sats:{nova:8}};
    expect(["Nova · ⚡ 8 sats"],drawTest(changed));
    expect(["Nova · ⚡ 8 sats"],drawTest(data));
    expect(["Nova"],drawTest({...changed,sats:{nova:7}}));
    expect(["Nova · ⚡ 8 sats"],drawTest(changed));
    now += 500;
    labels = [];
    renderFrame(performance.now());
    expect(["Nova"],labels);
    expect(["Nova"],drawTest(changed));
    epoch = now;
    const fresh = {...data,revision:1,generated_ms:now,expires_ms:now+500};
    expect([full],drawTest(fresh));
    const gap = width === 512 ? .07 : .04;
    const zones = [[0,.3,.5-gap,.5],[.5+gap,.3,.5-gap,.5]];
    expect(["Nova"],drawTest(fresh,[nova],zones));
    for (const [x,y,w,h] of zones) {
      if (ctx.getImageData(x*canvas.width,y*canvas.height,w*canvas.width,h*canvas.height)
          .data.some((v,i) => i%4===3 && v)) throw Error("Score crossed reservation");
    }
    let names=0, totals=0;
    for (let i=0;i<21;i++) {
      const x=.15+.03*i;
      const tracks=[{...nova,box:[x,.64,.1,.2]},{...cosmo,id:"b",box:[.9-x,.64,.1,.2]}];
      const previous=positions;
      const baseline=drawTest(undefined,tracks);
      positions=previous;
      const scored=drawTest(fresh,tracks);
      expect(baseline,scored.map(label=>label.split(" · ")[0]));
      for (const label of scored) {
        names++;
        if (label.includes(" · ")) {
          if (![full,"Cosmo · ⚡ 0 sats"].includes(label)) throw Error("Incorrect association");
          totals++;
        }
      }
    }
    if (names<38 || totals<10) throw Error("Low coverage "+names+" names "+totals+" scores");
    clear();
    const sample = [...goatNames].map(([goat_id,name],i) => ({
      id:String(i),goat_id,name,box:[.15+(i%3)*.3,.44+Math.floor(i/3)*.36,.1,.14]
    }));
    drawTest({...fresh,revision:2,sats:{...fresh.sats,newton:null}},sample);
    expect(sample.map(t=>t.name),labels.map(label=>label.split(" · ")[0]));
    return {width,height,names,totals,possible:42,example:labels};
  } finally {
    Date.now = clock;
    ctx.fillText = paint;
    clear();
  }
};
