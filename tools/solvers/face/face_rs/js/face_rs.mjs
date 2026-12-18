// The face_rs WASM module in the browser or Node: Spd (sparse Cholesky, pattern analysed once) and rays (parallel
// ray casts). Build: cargo build --release --target wasm32-unknown-unknown (no rayon: one thread).
//   const FR = await loadFaceRs(bytes);      // bytes: the .wasm file's contents
//   const S = FR.spd(n, indptr, indices); S.factor(data); const x = S.solve(b, k); S.free();
//   const hits = FR.rays(V, F, origins, dir, first);      // [{ray, tri, x, y, z}]
export async function loadFaceRs(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const E = instance.exports;
  const put = (arr) => { const n = arr.length, p = E.fr_alloc(n); new Float64Array(E.memory.buffer, p, Math.max(n, 1)).set(arr); return [p, n]; };
  const free = ([p, n]) => E.fr_free(p, n);
  return {
    spd(n, indptr, indices) {
      const a = put(Float64Array.from(indptr)), b = put(Float64Array.from(indices));
      const h = E.fr_spd_new(n, a[0], indices.length, b[0]); free(a); free(b);
      if (!h) throw new Error('fr_spd_new failed');
      return {
        factor(data) { const d = put(Float64Array.from(data)); const r = E.fr_spd_factor(h, d[0], data.length); free(d); if (r) throw new Error('not positive definite'); },
        solve(bv, k = 1) { const d = put(Float64Array.from(bv)); const r = E.fr_spd_solve(h, d[0], k); const out = new Float64Array(E.memory.buffer, d[0], n * k).slice(); free(d); if (r) throw new Error('solve failed'); return out; },
        free() { E.fr_spd_drop(h); },
      };
    },
    rays(V, F, O, dir, first = false) {
      const v = put(Float64Array.from(V)), f = put(Float64Array.from(F)), o = put(Float64Array.from(O)), d = put(Float64Array.from(dir));
      const h = E.fr_rays(v[0], V.length / 3, f[0], F.length / 3, o[0], O.length / 3, d[0], first ? 1 : 0);
      [v, f, o, d].forEach(free);
      const H = new Float64Array(E.memory.buffer, E.fr_hits(), h * 5), out = [];
      for (let i = 0; i < h; i++) out.push({ ray: H[i * 5], tri: H[i * 5 + 1], x: H[i * 5 + 2], y: H[i * 5 + 3], z: H[i * 5 + 4] });
      return out;
    },
  };
}
