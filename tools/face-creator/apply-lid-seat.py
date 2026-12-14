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
LABELS = [('mrd1', 'Upper lid edge above the pupil (mm)'), ('mrd2', 'Lower lid edge below the pupil (mm)'), ('openW', 'Eye opening, corner to corner (mm)'), ('enIn', 'Inner corner in from the pupil (mm)'),
          ('enDown', 'Inner corner below the pupil (mm)'), ('exUp', 'Outer corner above the inner (mm)'), ('lidShowUp', 'Upper lid platform, lashes to fold (mm)'), ('lidShowLo', 'Lower lid on the eyeball (mm)'),
          ('lidThick', 'Lid thickness at the crease (mm)'), ('foldThick', 'Fold over the crease, thickness (mm)'), ('hollowUp', 'Hollow under the brow (mm)'), ('hollowLo', 'Hollow under the lower lid (mm)'), ('lidLip', 'Lid edge rounding (mm)')]
JS = r'''
function lidSeatAdd(pos) {
  var T = LID_SEAT; if (!P.lidSeat) return;
  if (T.n * 3 !== pos.length) { console.warn('lid seat: the head has ' + pos.length / 3 + ' points, the reading ' + T.n + '; not applied'); return; }
  function dec(s, C) { var b = atob(s), a = new Uint8Array(b.length); for (var j = 0; j < b.length; j++) a[j] = b.charCodeAt(j); return new C(a.buffer); }
  function sm(e0, e1, x) { var t = (x - e0) / (e1 - e0); t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * t * (t * (t * 6 - 15) + 10); }
  var K = T.mm, C = T.const, MARGIN = C.MARGIN, FILM = C.FILM, NOSE = C.NOSE, SL = C.SLIDE, nS = SL.length, B = T.bounds;
  function par(k) { var v = +P[k]; return Math.min(B[k][1], Math.max(B[k][0], isFinite(v) ? v : T.fit[k])); }      // (never outside the bounds)
  var SUP = par('lidShowUp'), SLO = par('lidShowLo'), LIDT = par('lidThick'), FOLDT = par('foldThick'), HUP = par('hollowUp'), HLO = par('hollowLo'), LIP = par('lidLip');
  var OA = [], OR = []; (function () { var xen = -par('enIn'), yen = -par('enDown'), ow = par('openW'), xex = xen + ow, yex = yen + par('exUp'), xm = 0.5 * (xen + xex), hw = 0.5 * ow, s0 = -xm / hw, yl = function (q) { return yen + (yex - yen) * 0.5 * (q + 1); }, Hu = (par('mrd1') - yl(s0)) / (1 - s0 * s0), Hl = (par('mrd2') + yl(s0)) / (1 - s0 * s0), i, q, a, prev = null;
    for (i = 0; i < 129; i++) { var upL = i < 65; q = upL ? 1 - i / 32 : -1 + (i - 64) / 32; var x = xm + hw * q, y = upL ? yl(q) + Hu * (1 - q * q) : yl(q) - Hl * (1 - q * q); a = Math.atan2(y, x) * 180 / Math.PI; if (prev !== null) { while (a < prev - 180) a += 360; while (a > prev + 180) a -= 360; } prev = a; OA.push(a); OR.push(Math.hypot(x, y)); } })();
  function rhoT(t) { var a = ((t - OA[0]) % 360 + 360) % 360 + OA[0], lo = 0, hi = OA.length - 1; if (a >= OA[hi]) return OR[hi]; while (hi - lo > 1) { var m = (lo + hi) >> 1; if (OA[m] <= a) lo = m; else hi = m; } return OR[lo] + (OR[hi] - OR[lo]) * (a - OA[lo]) / (OA[hi] - OA[lo]); }
  var half = 0.25 * Math.PI * LIP, Lm = MARGIN - FILM - LIP + half;
  T.eyes.forEach(function (e) {
    if (!e.I) { e.I = dec(e.idx, Uint32Array); e.Wt = dec(e.W, Float32Array); e.Gt = dec(e.G, Float32Array); e.Rt = dec(e.ReA, Float32Array); e.Pt = dec(e.P, Float32Array); e.Ia = dec(e.ia, Uint16Array); e.Ww = dec(e.w, Float32Array); e.On = dec(e.onshelf, Uint8Array); e.Fs = dec(e.fsh, Float32Array); e.Ds = dec(e.dsh, Float32Array); e.Tt = dec(e.t, Float32Array); e.Et = dec(e.E, Float32Array); }
    var n = e.I.length, nT = e.nT, r = e.r, k, v, err = 0, o = [0, 0, 0], a0 = [0, 0, 0];
    for (k = 0; k < nT; k++) { a0[0] += e.Wt[k * 3]; a0[1] += e.Wt[k * 3 + 1]; a0[2] += e.Wt[k * 3 + 2]; } v = Math.hypot(a0[0], a0[1], a0[2]); a0[0] /= v; a0[1] /= v; a0[2] /= v;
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
      var show = (SLO + (SUP - SLO) * wu) * (0.4 + 0.6 * tip), send = C.END_SIDE + (C.END_LO + (C.END_UP - C.END_LO) * wu - C.END_SIDE) * Math.abs(up);
      var wn = 1;
      var on = e.On[k], t = e.Tt[k], dsh = e.Ds[k]; if (!(on || t < send) || wn <= 0) continue;
      var W = [0, 0, 0], G = [0, 0, 0], j, lw = 0, lg = 0;
      for (j = 0; j < 3; j++) { W[j] = e.Wt[ia * 3 + j] * (1 - w) + e.Wt[ib * 3 + j] * w; G[j] = e.Gt[ia * 3 + j] * (1 - w) + e.Gt[ib * 3 + j] * w; lw += W[j] * W[j]; lg += G[j] * G[j]; }
      lw = Math.sqrt(lw); lg = Math.sqrt(lg); for (j = 0; j < 3; j++) { W[j] /= lw; G[j] /= lg; }
      var rT = rhoT(Math.atan2(W[1], e.side * W[0]) * 180 / Math.PI), dl = r * (Math.acos(Math.min(1, Math.max(-1, W[2]))) - Math.asin(Math.min(rT / r, 1)) - Math.max(rT - r, 0) / r), cd = Math.cos(dl / r), sd = Math.sin(dl / r), W2 = [0, 0, 0], G2 = [0, 0, 0];
      for (j = 0; j < 3; j++) { W2[j] = cd * W[j] - sd * G[j]; G2[j] = sd * W[j] + cd * G[j]; }
      var fs = Math.min(nS - 1 - 1e-6, Math.max(0, (-dl - SL[0]) / (SL[1] - SL[0]))), js = Math.floor(fs), ws = fs - js;
      var Ra = function (i) { return e.Rt[i * nS + js] * (1 - ws) + e.Rt[i * nS + js + 1] * ws; }, Rf = Ra(ia) * (1 - w) + Ra(ib) * w;
      var nz = 1 - sm(NOSE[0] - 30, NOSE[0], th) * (1 - sm(NOSE[3], NOSE[3] + 30, th)), rf = Math.max(0.5 * FOLDT * wu * tip * nz, 1e-4), A1 = Math.max(show + rf, LIP + 0.2), sg1 = A1 - LIP + half;
      var bT = A1 / (r + MARGIN), RT = r + (Rf - r) * Math.exp(-A1 / 1.5) + LIDT + 2 * rf, Tp = RT * Math.cos(bT), Tq = RT * Math.sin(bT), tTp = -Math.sin(bT), tTq = Math.cos(bT);
      var El = [0, 0, 0, 0]; for (j = 0; j < 4; j++) El[j] = e.Et[ia * 4 + j] * (1 - w) + e.Et[ib * 4 + j] * w;
      var Ep = El[0] * cd - El[1] * sd, Eq = El[0] * sd + El[1] * cd, tEp = El[2] * cd - El[3] * sd, tEq = El[2] * sd + El[3] * cd;
      var chp = Ep - Tp, chq = Eq - Tq, Lc = Math.hypot(chp, chq), ap = W2[0] * a0[0] + W2[1] * a0[1] + W2[2] * a0[2], aq = G2[0] * a0[0] + G2[1] * a0[1] + G2[2] * a0[2], dt = (ap * chp + aq * chq) / Lc, np_ = -(ap - dt * chp / Lc), nq = -(aq - dt * chq / Lc);
      var D = (HLO + (HUP - HLO) * wu) * (0.4 + 0.6 * tip) * nz / 0.75;
      var B1p = Tp + 0.2 * Lc * tTp + np_ * D, B1q = Tq + 0.2 * Lc * tTq + nq * D, B2p = Ep - 0.35 * Lc * tEp + np_ * D, B2q = Eq - 0.35 * Lc * tEq + nq * D;
      var L3 = 0.5 * (Lc + Math.hypot(B1p - Tp, B1q - Tq) + Math.hypot(B2p - B1p, B2q - B1q) + Math.hypot(Ep - B2p, Eq - B2q)), Lt = sg1 + Math.PI * rf + L3;
      var sg = on ? -(1 - e.Fs[k]) * Lm : t * Lt / send, s1 = Math.min(sg, sg1), phi = Math.min(0.5 * Math.PI, Math.max(0, s1 / LIP + 0.25 * Math.PI));
      var arc = LIP * (1 - Math.cos(phi)) + Math.max(s1 - half, 0), hgt = MARGIN - LIP + LIP * Math.sin(phi) + Math.min(s1 + half, 0);
      hgt = Math.max(hgt + (LIDT - MARGIN) * Math.min(1, Math.max(0, arc / show)), FILM);
      var psi = Math.min(Math.PI, Math.max(0, (sg - sg1) / rf)); arc -= rf * Math.sin(psi); hgt += rf * (1 - Math.cos(psi));
      var rad = r + (Rf - r) * Math.exp(-arc / 1.5) + hgt, be = arc / (r + MARGIN), pp = rad * Math.cos(be), qq = rad * Math.sin(be);
      if (sg > sg1 + Math.PI * rf) {
        var u = Math.min(1, Math.max(0, (sg - sg1 - Math.PI * rf) / L3)), vv = 1 - u;
        var cp = vv * vv * vv * Tp + 3 * vv * vv * u * B1p + 3 * vv * u * u * B2p + u * u * u * Ep, cq = vv * vv * vv * Tq + 3 * vv * vv * u * B1q + 3 * vv * u * u * B2q + u * u * u * Eq;
        var cr = Math.hypot(cp, cq), rm = r + LIDT, kf = (0.5 * (cr + rm + Math.sqrt((cr - rm) * (cr - rm) + 0.25)) - 0.25 * Math.exp(-Math.max(cr - rm, 0))) / cr; pp = cp * kf; qq = cq * kf;
      }
      var bl = on ? sm(1.5, 2.5, dsh) : sm(C.EASE, 1.0, t / send);
      var p3 = [px, py, pz], bn = [W[1] * G[2] - W[2] * G[1], W[2] * G[0] - W[0] * G[2], W[0] * G[1] - W[1] * G[0]], off = on ? 0 : (px - c[0]) * bn[0] + (py - c[1]) * bn[1] + (pz - c[2]) * bn[2];
      for (j = 0; j < 3; j++) { var sh = c[j] + pp * W2[j] + qq * G2[j] + off * bn[j], x = sh + (p3[j] - sh) * bl; pos[v + j] = (p3[j] + (x - p3[j]) * wn) / K; }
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
    src = src[:a] + "    %s ['Lids', 'The whole eye region is one profile on the eyeball: lid, crease, fold, hollow and rim. Each range is the bound the eyeball or the anatomy sets.', [%s]]," % (MARK, rows) + src[b:]
    open(path, 'w').write(src); print('ok, reading', T['key'], sum(e['count'] for e in T['eyes']), 'points; controls', keys)


if __name__ == '__main__':
    main()
