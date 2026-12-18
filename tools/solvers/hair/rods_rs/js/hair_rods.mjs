// The rod hang in the browser or node: the Rust solver (../src) built for wasm32-unknown-unknown.
//   cargo build --release --target wasm32-unknown-unknown   (from tools/solvers/hair/rods_rs)
//   const rods = await loadHairRods(bytes);   // bytes: the .wasm file's contents (fetch or fs)
//   const { X, passes, movedMm, fillMax } = rods.solve({ x0, s, nmax, n, sdf, shape, lo, voxel, hairs, underP,
//                                                        underW, kr, styledT, styledW, params });
// Arrays are Float64Array (sdf too: it is rounded to float32 inside, as the Python side stores it); n per strand.
// params: { seg, passes, gravity, kappa, clear, friction, damp, fillRest, fillVoxel, fillPush, fillEvery, mm, tolMm,
// stick }, the same as clamped_rods.solve's (kappa = gravity (bend_len / seg)^3). Single-threaded.
export async function loadHairRods(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const ex = instance.exports;
  const put = (arr) => {
    if (!arr) return [0, 0];
    const p = ex.hr_alloc(arr.length);
    new Float64Array(ex.memory.buffer, p, arr.length).set(arr);
    return [p, arr.length];
  };
  return {
    solve(a) {
      const P = a.params;
      const pr = Float64Array.from([P.seg, P.passes, P.gravity, P.kappa, P.clear, P.friction, P.damp, P.fillRest,
        P.fillVoxel, P.fillPush, P.fillEvery, P.mm, P.tolMm, P.stick]);
      const size = a.s * a.nmax * 3;
      const bufs = [a.x0, Float64Array.from(a.n), a.sdf, Float64Array.from(a.lo), a.hairs,
        a.underP && a.underP.length ? a.underP : null, a.underW && a.underW.length ? a.underW : null,
        a.kr || null, a.styledT || null, a.styledW || null, pr, new Float64Array(size), new Float64Array(3)];
      const ptr = bufs.map(put);
      const nu = a.underW ? a.underW.length : 0;
      const [x0, n, sdf, lo, hairs, up, uw, kr, st, sw, prm, out, rep] = ptr.map((q) => q[0]);
      const code = ex.hr_solve(x0, a.s, a.nmax, n, sdf, a.shape[0], a.shape[1], a.shape[2], lo, a.voxel, hairs, up, nu,
        uw, kr, st, sw, prm, out, rep);
      if (code !== 0) throw new Error('hr_solve failed: ' + code);
      const X = new Float64Array(ex.memory.buffer, out, size).slice();
      const R = new Float64Array(ex.memory.buffer, rep, 3).slice();
      ptr.forEach(([p, len]) => { if (p) ex.hr_free(p, len); });
      return { X, passes: R[0], movedMm: R[1], fillMax: Number.isNaN(R[2]) ? null : R[2] };
    },
  };
}
