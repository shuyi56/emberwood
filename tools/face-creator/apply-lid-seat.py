#!/usr/bin/env python3
"""The lids as a shell on the eyeball, with the model's free parameters as the creator's lid controls (John
2026-12-14: "the goal should be a nearly fully connected eyeball"; "update the eye creator with the new params that
matter and remove the rest"). EXPERIMENTAL preview.

tools/solvers/face/lid_seat.py reads a face's eyes once (the wet line, the lash line and each lid point's place across
the lid, in the eyeball's own coordinates) and fits the model's free parameters to them. This patch puts that reading
in the page and the placement formula beside it (lidSeatAdd is lid_seat.place, line for line), run as the last step of
the drawn head's blend-shape warp (newTopoShape), so the parameters are live and no shape setting crosses the bounds.
The older head mesh under it (the one the exports and Blender read) is not changed yet. The old lid sliders (openness, corner angles, arch, peak) are taken off the
panel: on the Blender head the lid carve they drove is off, so they moved nothing. Each new slider's range is its
bound, so no setting leaves them.

    python3 apply-lid-seat.py face-creator.html LID_SEAT.json

The reading belongs to one face (the Warden). A face whose lid points are not where the reading found them (over
0.3 mm mean) is left as it is, with a console warning.
"""
import json, sys
MARK = '/* lid seat (apply-lid-seat.py) */'
LABELS = [('lidUp', 'Upper lid down the eyeball (mm)'), ('lidLo', 'Lower lid up the eyeball (mm)'), ('lidShowUp', 'Upper lid platform (mm)'), ('lidShowLo', 'Lower lid on the eyeball (mm)'),
          ('lidThick', 'Lid thickness at the crease (mm)'), ('lidFold', 'Fold fullness above the crease'), ('lidLip', 'Lid edge rounding (mm)')]
JS = r'''
function lidSeatAdd(pos) {
  var T = LID_SEAT; if (!P.lidSeat) return;
  if (T.n * 3 !== pos.length) { console.warn('lid seat: the head has ' + pos.length / 3 + ' points, the reading ' + T.n + '; not applied'); return; }
  function dec(s, C) { var b = atob(s), a = new Uint8Array(b.length); for (var j = 0; j < b.length; j++) a[j] = b.charCodeAt(j); return new C(a.buffer); }
  function sm(e0, e1, x) { var t = (x - e0) / (e1 - e0); t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * t * (t * (t * 6 - 15) + 10); }
  var K = T.mm, C = T.const, MARGIN = C.MARGIN, FILM = C.FILM, NOSE = C.NOSE, SL = C.SLIDE, nS = SL.length, B = T.bounds;
  function par(k) { var v = +P[k]; return Math.min(B[k][1], Math.max(B[k][0], isFinite(v) ? v : T.fit[k])); }      // (never outside the bounds)
  var SUP = par('lidShowUp'), SLO = par('lidShowLo'), LIDT = par('lidThick'), FEXP = par('lidFold'), LIP = par('lidLip'), LUP = par('lidUp'), LLO = par('lidLo');
  var half = 0.25 * Math.PI * LIP, Lm = MARGIN - FILM - LIP + half;
  T.eyes.forEach(function (e) {
    if (!e.I) { e.I = dec(e.idx, Uint32Array); e.Wt = dec(e.W, Float32Array); e.Gt = dec(e.G, Float32Array); e.Rt = dec(e.ReA, Float32Array); e.Pt = dec(e.P, Float32Array); e.Ia = dec(e.ia, Uint16Array); e.Ww = dec(e.w, Float32Array); e.On = dec(e.onshelf, Uint8Array); e.Fs = dec(e.fsh, Float32Array); e.Ds = dec(e.dsh, Float32Array); e.Tt = dec(e.t, Float32Array); }
    var n = e.I.length, nT = e.nT, r = e.r, k, v, err = 0, o = [0, 0, 0];
    // (the reading is in the finished head's frame; the build may still shift the head after this step, so the lid
    // points' mean offset from the reading is taken as that shift and the formula runs in the reading's frame)
    for (k = 0; k < n; k++) { v = e.I[k] * 3; o[0] += pos[v] * K - e.Pt[k * 3]; o[1] += pos[v + 1] * K - e.Pt[k * 3 + 1]; o[2] += pos[v + 2] * K - e.Pt[k * 3 + 2]; }
    o[0] /= n; o[1] /= n; o[2] /= n; var c = [e.c[0] + o[0], e.c[1] + o[1], e.c[2] + o[2]];
    for (k = 0; k < n; k++) { v = e.I[k] * 3; err += Math.hypot(pos[v] * K - o[0] - e.Pt[k * 3], pos[v + 1] * K - o[1] - e.Pt[k * 3 + 1], pos[v + 2] * K - o[2] - e.Pt[k * 3 + 2]); }
    if (err / n > 0.3) { console.warn('lid seat: this face\'s lids stand ' + (err / n).toFixed(2) + ' mm from the reading (shift ' + o.map(function (x) { return x.toFixed(2); }) + '); not applied'); return; }
    for (k = 0; k < n; k++) {
      v = e.I[k] * 3; var ia = e.Ia[k], ib = (ia + 1) % nT, w = e.Ww[k], px = pos[v] * K, py = pos[v + 1] * K, pz = pos[v + 2] * K;
      var th = (ia * (360 / nT) + (360 / nT) * w) % 360, up = Math.sin(th * Math.PI / 180);
      var tip = sm(0, 20, Math.min(Math.abs((th + 180) % 360 - 180), Math.abs(th - 180))), wu = sm(-0.35, 0.35, up);
      var show = (SLO + (SUP - SLO) * wu) * (0.4 + 0.6 * tip), fold = C.FOLD_SIDE + (C.FOLD_LO + (SUP + C.BFS - C.FOLD_LO) * wu - C.FOLD_SIDE) * Math.abs(up);
      var wn = 1 - sm(NOSE[0], NOSE[1], th) * (1 - sm(NOSE[2], NOSE[3], th));
      var on = e.On[k], t = e.Tt[k], dsh = e.Ds[k]; if (!(on ? dsh < 4.0 : t < fold) || wn <= 0) continue;
      var W = [0, 0, 0], G = [0, 0, 0], j, lw = 0, lg = 0;
      for (j = 0; j < 3; j++) { W[j] = e.Wt[ia * 3 + j] * (1 - w) + e.Wt[ib * 3 + j] * w; G[j] = e.Gt[ia * 3 + j] * (1 - w) + e.Gt[ib * 3 + j] * w; lw += W[j] * W[j]; lg += G[j] * G[j]; }
      lw = Math.sqrt(lw); lg = Math.sqrt(lg); for (j = 0; j < 3; j++) { W[j] /= lw; G[j] /= lg; }
      var dl = (LUP * wu + LLO * (1 - wu)) * tip, cd = Math.cos(dl / r), sd = Math.sin(dl / r), W2 = [0, 0, 0], G2 = [0, 0, 0];
      for (j = 0; j < 3; j++) { W2[j] = cd * W[j] - sd * G[j]; G2[j] = sd * W[j] + cd * G[j]; }
      var fs = Math.min(nS - 1 - 1e-6, Math.max(0, (-dl - SL[0]) / (SL[1] - SL[0]))), js = Math.floor(fs), ws = fs - js;
      var Ra = function (i) { return e.Rt[i * nS + js] * (1 - ws) + e.Rt[i * nS + js + 1] * ws; }, Rf = Ra(ia) * (1 - w) + Ra(ib) * w;
      var sg = on ? -(1 - e.Fs[k]) * Lm : t, phi = Math.min(0.5 * Math.PI, Math.max(0, sg / LIP + 0.25 * Math.PI));
      var arc = LIP * (1 - Math.cos(phi)) + Math.max(sg - half, 0), hgt = MARGIN - LIP + LIP * Math.sin(phi) + Math.min(sg + half, 0);
      arc = arc <= show ? arc : show + 0.5 * (arc - show); var an = arc / (r + MARGIN), ca = Math.cos(an), sa = Math.sin(an);
      hgt += (LIDT - MARGIN) * Math.min(1, Math.max(0, arc / show)); var rad = r + (Rf - r) * Math.exp(-arc / 1.5) + Math.max(hgt, FILM);
      var su = Math.min(1, Math.max(0, (sg - show) / (fold - show))), blu = 1 - Math.pow(1 - su, FEXP), bll = sm(0, 1, (sg - 0.4 * show) / (fold - 0.4 * show)), bl = bll + (blu - bll) * wu;
      if (on) bl = 1 - sm(4.0, 2.0, dsh);
      var p3 = [px, py, pz];
      for (j = 0; j < 3; j++) { var sh = c[j] + (ca * W2[j] + sa * G2[j]) * rad, x = sh + (p3[j] - sh) * bl; pos[v + j] = (p3[j] + (x - p3[j]) * wn) / K; }
    }
  });
}
'''


def main():
    path, table = sys.argv[1], sys.argv[2]; src = open(path).read(); T = json.load(open(table))
    if MARK in src: raise SystemExit('already applied')

    def put(anchor, text, before=False, replace=False):
        assert src.count(anchor) == 1, (src.count(anchor), anchor[:80]); i = src.index(anchor)
        if replace: return src[:i] + text + src[i + len(anchor):]
        return src[:i] + text + src[i:] if before else src[:i + len(anchor)] + text + src[i + len(anchor):]

    keys = [k for k, _ in LABELS]; dflt = dict(lidSeat=1, **{k: round(T['fit'][k], 3) for k in keys})
    src = put("MESH_KEYS.push('blenderHead');", " %s Object.assign(DEFAULTS, %s); if (typeof P !== 'undefined') Object.assign(P, %s);" % (MARK, json.dumps(dflt), json.dumps(dflt)))
    src = put("function buildHeadGeometry() {", "%s var LID_SEAT = %s;%s\n" % (MARK, json.dumps(T), JS), before=True)
    # the drawn head is the retopologized mesh: its points are V0 plus the sliders' blend shapes (newTopoShape). The lid
    # model runs as that warp's last step, so whatever the shapes do, the lids end inside the bounds
    assert T.get('mesh') == 'nt', 'the reading must be of the drawn (retopologized) head: lid_seat.py --mesh nt'
    kq = "var key = NT.shapes.map(function (S) { return P[S.k]; }).join('|');"
    src = put(kq, " %s key += '|' + [%s].map(function (k) { return P[k]; }).join('|');" % (MARK, ', '.join("'%s'" % k for k in ['lidSeat'] + keys)))
    h0 = src.index("function newTopoShape(dst) {"); h1 = src.index("  return true;\n}", h0)
    src = src[:h1] + "  %s lidSeatAdd(dst);\n" % MARK + src[h1:]
    a = src.index("    ['Lids', 'Changing the lids re-sculpts the head round the eyes.', ["); b = src.index("\n", a)
    rows = ', '.join("['%s', '%s', %.2f, %.2f, 0.01]" % (k, lab, T['bounds'][k][0], T['bounds'][k][1]) for k, lab in LABELS)
    src = src[:a] + "    %s ['Lids', 'The lids are a shell on the eyeball: its radius plus the lid\\'s thickness. Each range is the bound the eyeball or the anatomy sets.', [%s]]," % (MARK, rows) + src[b:]
    open(path, 'w').write(src); print('ok, reading', T['key'], sum(e['count'] for e in T['eyes']), 'points; controls', keys)


if __name__ == '__main__':
    main()
