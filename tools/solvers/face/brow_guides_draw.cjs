const { chromium } = require('playwright'); const path=require('path'); const fs=require('fs');
(async()=>{ const [page,out,linef]=process.argv.slice(2); const LINE=JSON.parse(fs.readFileSync(linef));
const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
const p=await b.newPage({viewport:{width:900,height:700},deviceScaleFactor:1}); p.on('pageerror',e=>console.log('pageerror',e.message));
await p.goto('file://'+path.resolve(page)); const idle=()=>document.getElementById('busy').hidden;
await p.waitForFunction(idle,null,{timeout:300000});
await p.click('button[data-face="Warden"]'); await p.waitForTimeout(500); await p.waitForFunction(idle,null,{timeout:300000});
await p.evaluate(()=>{__fc.P.hair=false; __fc.P.browDensity=0.0001; __fc.update();}); await p.waitForTimeout(1000); await p.waitForFunction(idle,null,{timeout:300000});
await p.evaluate((L)=>{
  const head=__fc.head, Mesh=head.constructor, Geo=head.geometry.constructor, Attr=head.geometry.attributes.position.constructor, Mat=__fc.hairMesh.material.constructor;
  function tube(pts, r, col){ const n=pts.length, S=10, P=new Float32Array(n*S*3), I=[];
    for(let i=0;i<n;i++){ const a=pts[Math.max(0,i-1)], c=pts[Math.min(n-1,i+1)]; let t=[c[0]-a[0],c[1]-a[1],c[2]-a[2]]; let l=Math.hypot(...t); t=t.map(v=>v/l);
      let u=[t[1]*0-t[2]*1, t[2]*0-t[0]*0, t[0]*1-t[1]*0]; l=Math.hypot(...u)||1; u=u.map(v=>v/l); const w=[t[1]*u[2]-t[2]*u[1], t[2]*u[0]-t[0]*u[2], t[0]*u[1]-t[1]*u[0]];
      for(let k=0;k<S;k++){ const q=2*Math.PI*k/S; for(let e=0;e<3;e++) P[(i*S+k)*3+e]=pts[i][e]+r*(Math.cos(q)*u[e]+Math.sin(q)*w[e]); }
      if(i<n-1) for(let k=0;k<S;k++){ const a0=i*S+k, a1=i*S+(k+1)%S, b0=a0+S, b1=a1+S; I.push(a0,b0,a1,a1,b0,b1); } }
    const g=new Geo(); g.setAttribute('position',new Attr(P,3)); g.setIndex(I); g.computeVertexNormals();
    const m=new Mesh(g,new Mat({color:col, emissive:col, emissiveIntensity:0.6, roughness:1})); head.add(m); }
  const mir=a=>a.map(p=>[-p[0],p[1],p[2]]), r=0.35*0.0392694;
  const C={head:0xffd400, body:0xff7a00, upper:0x2f7dff, lower:0xe0201a, tail:0x9b30ff};
  for (const k of ['top','bottom','head','tail']) { tube(L[k],r,0x18c040); tube(mir(L[k]),r,0x18c040); }
  tube(L.part,r*0.7,0xffffff); tube(mir(L.part),r*0.7,0xffffff);
  for (const h of L.guides) { tube(h.p,r*0.6,C[h.lock]); tube(mir(h.p),r*0.6,C[h.lock]); }
},LINE);
const shots=[['front','front'],['three','three'],['profile','profile']];
for (const [n,v] of shots) { await p.evaluate(v=>__fc.setView(v,true),v); await p.waitForTimeout(1500); await p.locator('#view').screenshot({path:`${out}/${n}.png`}); }
for (const [n,az,el,dist] of [['c_front',0,0,7],['c_three',45,5,7],['c_side',85,0,7],['c_above',0,40,7]]) {
  await p.evaluate(([az,el,dist])=>{ const ms=__fc.eyeMeshes.map(m=>{m.geometry.computeBoundingSphere(); const c=m.geometry.boundingSphere.center.clone(); m.localToWorld(c); return [c, m.geometry.boundingSphere.center.x];}); const c=ms.find(q=>q[1]<0)[0];
    const cam=__fc.camera, ctl=__fc.controls, a=az*Math.PI/180, e=el*Math.PI/180, sx=-1; const tg=c.clone(); tg.y+=0.6;
    ctl.target.copy(tg); cam.position.set(tg.x+sx*dist*Math.sin(a)*Math.cos(e), tg.y+dist*Math.sin(e), tg.z+dist*Math.cos(a)*Math.cos(e)); cam.lookAt(tg); ctl.update(); },[az,el,dist]);
  await p.waitForTimeout(1200); await p.locator('#view').screenshot({path:`${out}/${n}.png`}); }
await b.close();})();
