const {chromium}=require('playwright');
(async()=>{
 const uid=process.argv[2], tag=process.argv[3], d0=+process.argv[4], step=+process.argv[5], n=+process.argv[6], W=+(process.argv[7]||800);
 const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
 const p=await b.newPage({viewport:{width:W,height:W}});
 await p.goto('https://sketchfab.com/models/'+uid+'/embed?autostart=1&ui_controls=0&ui_infos=0&ui_watermark=0&ui_hint=0&ui_stop=0&ui_inspector=0&ui_settings=0&ui_help=0&ui_vr=0&ui_fullscreen=0&ui_annotations=0',{timeout:60000});
 await p.waitForTimeout(45000);
 async function drag(px){ if(!px) return; await p.mouse.move(100,W/2);await p.mouse.down();
   for(let s=1;s<=20;s++){await p.mouse.move(100+s*px/20,W/2);await p.waitForTimeout(20);} await p.mouse.up(); await p.waitForTimeout(1800);}
 await drag(d0);
 for(let k=0;k<n;k++){ await p.screenshot({path:`${tag}-${k}.png`}); if(k<n-1) await drag(step); }
 await b.close();
})();
