const { chromium } = require('playwright'); const path=require('path'); const fs=require('fs');
(async()=>{ const [page,out,linef]=process.argv.slice(2); const LINE=JSON.parse(fs.readFileSync(linef));
const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
const p=await b.newPage({viewport:{width:900,height:700},deviceScaleFactor:1}); const H=JSON.parse(fs.readFileSync(linef)); const both=H.concat(H.map(h=>h.map(q=>[-q[0],q[1],q[2]]))); await p.addInitScript(h=>{window.__browHairs=h;}, both); p.on('pageerror',e=>console.log('pageerror',e.message));
await p.goto('file://'+path.resolve(page)); const idle=()=>document.getElementById('busy').hidden;
await p.waitForFunction(idle,null,{timeout:300000});
await p.click('button[data-face="Warden"]'); await p.waitForTimeout(500); await p.waitForFunction(idle,null,{timeout:300000});
await p.evaluate(()=>{__fc.P.hair=false; __fc.update();}); await p.waitForTimeout(1000); await p.waitForFunction(idle,null,{timeout:300000});

const shots=[['front','front'],['three','three'],['profile','profile']];
for (const [n,v] of shots) { await p.evaluate(v=>__fc.setView(v,true),v); await p.waitForTimeout(1500); await p.locator('#view').screenshot({path:`${out}/${n}.png`}); }
for (const [n,az,el,dist] of [['c_front',0,0,10],['c_three',45,5,10],['c_side',85,0,10],['c_above',0,40,10]]) {
  await p.evaluate(([az,el,dist])=>{ const ms=__fc.eyeMeshes.map(m=>{m.geometry.computeBoundingSphere(); const c=m.geometry.boundingSphere.center.clone(); m.localToWorld(c); return [c, m.geometry.boundingSphere.center.x];}); const c=ms.find(q=>q[1]<0)[0];
    const cam=__fc.camera, ctl=__fc.controls, a=az*Math.PI/180, e=el*Math.PI/180, sx=-1; const tg=c.clone(); tg.y+=0.6;
    ctl.target.copy(tg); cam.position.set(tg.x+sx*dist*Math.sin(a)*Math.cos(e), tg.y+dist*Math.sin(e), tg.z+dist*Math.cos(a)*Math.cos(e)); cam.lookAt(tg); ctl.update(); },[az,el,dist]);
  await p.waitForTimeout(1200); await p.locator('#view').screenshot({path:`${out}/${n}.png`}); }
await b.close();})();
