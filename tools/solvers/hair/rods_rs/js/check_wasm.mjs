// node check_wasm.mjs CASE_DIR WASM: runs the case check.py wasm-case wrote (case.json + .f64 files) and writes
// CASE_DIR/wasm-out.f64 and wasm-rep.json.
import fs from 'node:fs';
import path from 'node:path';
import { loadHairRods } from './hair_rods.mjs';

const [dir, wasm] = process.argv.slice(2);
const meta = JSON.parse(fs.readFileSync(path.join(dir, 'case.json')));
const rd = (k) => {
  if (!meta.files[k]) return null;
  const b = fs.readFileSync(path.join(dir, meta.files[k]));    // (a Buffer may sit inside a larger pooled buffer)
  return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const rods = await loadHairRods(fs.readFileSync(wasm));
const t = performance.now();
const r = rods.solve({ x0: rd('x0'), s: meta.s, nmax: meta.nmax, n: rd('n'), sdf: rd('sdf'), shape: meta.shape,
  lo: meta.lo, voxel: meta.voxel, hairs: rd('hairs'), underP: rd('under_p'), underW: rd('under_w'), kr: rd('kr'),
  styledT: rd('styled_t'), styledW: rd('styled_w'), params: meta.params });
const secs = (performance.now() - t) / 1000;
fs.writeFileSync(path.join(dir, 'wasm-out.f64'), Buffer.from(r.X.buffer));
fs.writeFileSync(path.join(dir, 'wasm-rep.json'), JSON.stringify({ passes: r.passes, moved_mm: r.movedMm, fill_max: r.fillMax, seconds: secs }));
console.log(JSON.stringify({ passes: r.passes, moved_mm: r.movedMm, seconds: secs }));
