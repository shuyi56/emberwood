// node js/check_wasm.mjs face_rs.wasm case.json: the WASM build against the native module's answers (check.py wasm)
import fs from 'fs';
import { loadFaceRs } from './face_rs.mjs';
const [wasm, casef] = process.argv.slice(2);
const C = JSON.parse(fs.readFileSync(casef, 'utf8'));
const FR = await loadFaceRs(fs.readFileSync(wasm));
let t = performance.now();
const S = FR.spd(C.n, C.indptr, C.indices); S.factor(C.data); const x = S.solve(C.b, 1); S.free();
const ts = performance.now() - t; let e = 0, m = 0;
for (let i = 0; i < x.length; i++) { e = Math.max(e, Math.abs(x[i] - C.x[i])); m = Math.max(m, Math.abs(C.x[i])); }
t = performance.now();
const hits = FR.rays(C.V, C.F, C.O, C.dir, false); const tr = performance.now() - t;
let eh = 0; const same = hits.length === C.hits.length;
if (same) hits.forEach((h, i) => { const r = C.hits[i]; if (h.ray !== r[0] || h.tri !== r[1]) eh = Infinity; eh = Math.max(eh, Math.abs(h.x - r[2]), Math.abs(h.y - r[3]), Math.abs(h.z - r[4])); });
console.log(JSON.stringify({ spd_rel_err: e / m, spd_ms: Math.round(ts), hits: hits.length, native_hits: C.hits.length, hit_max_err: eh, rays_ms: Math.round(tr) }));
