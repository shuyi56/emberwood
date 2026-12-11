"""The Reference eye's two fixes carried onto the baseline lids (John 2026-12-11: "fix the caruncle and the folds under
the eye, both of which we fixed already for the reference eye, and import over those fixes; the eye should continue
through the caruncle").

Cuts through the Warden and through the Reference's built eye at the same ball (face-sculpt-study/eye-build, cuts in
caruncle_under_eye_cuts.png):

1. Caruncle. The builder put the baseline's medial corner at 0.25 pupil-distances from the midline (ORBIT_LIFE.medial,
   15.4 mm). The Reference's lacus sits 2.3 mm further out (17.7 mm, 0.287), and the caruncle there lies ON the eyeball and
   runs up its side (ref_plica_carve.py: the plica is the ball's own surface, the caruncle a low mound at its nose end).
   At 15.4 mm the caruncle sat in a pocket 3 mm behind the ball's side with a skin wall behind it, so the white stopped at
   a slot. At 0.287 the caruncle lies on the ball and the white runs through it into the corner. One parameter, for the
   sculpt base and every face blend-shaped from it; a built face keeps its own.
2. Under the eye. The Reference's lower lid below the tarsus is carried forward over the orbital fat: no deeper than the
   straight line from the lid's roll to the face (ref_lid_cage.py, PRESEPTAL: StatPearls, Lower eyelid anatomy; Collar,
   Lyford-Pike and Byrne, lower blepharoplasty review; the line is the shortest smooth surface between lid and cheek). The
   baseline's skin below its lower lid dropped 3 mm into a groove 12 mm under the margin before the cheek rose again.
   Here, in the base's own space and before any face's change is added, each column of skin under the opening is
   lifted to the line from the roll (4 mm under the margin: ORBIT_LIFE.tarsus_lo) to the cheek 20 mm under it, plus the
   fat's fullness (0.35 mm, EXPERIMENTAL, the Reference used 0.2); eased in over 3 mm at the roll and 4 mm at the cheek
   and out sideways over 8 mm past the lids' corners. Smoothed across columns (1.5 mm).
3. The Blender sculpt's structure (John 2026-12-11: "read how the blender new sculpt structures everything together and
   apply that to the face creator"; rejection 622: creases still there, lids not meeting at the outer corner, lashes off
   the edge). Its order: skull and tissue depths, the eyeball, the lids on the ball, then the surround as one surface
   from the lids' roll out to anatomical edges (below 24 mm: lower lid margin to lid-cheek junction 10.4 mm, Fezza and
   Massry; ref_periorbital_fuse.py, ref_lidcheek_fill.py). Its export table (built_v32) moves the cheek under the eye 0 to
   3 mm back, never forward; what differs is the eye's depth:
   a. Depth. The sculpt's cornea is 13.1 mm behind the brow (HEADT.eyes.apex_y, the sculpt's own). The baseline had been
      set to ORBIT_LIFE's 10 mm, 3 mm further forward, so the lower lid stood proud of the cheek (cheek 3.8 mm behind the
      cornea 17 mm under the eye; the sculpt: 1 mm) and the skin creased at its base. The base's globe now takes the
      sculpt's depth; the under-eye bridge runs to 24 mm, the sculpt's edge.
   b. Outer corner. ORBIT_LIFE.lateral 1.1 globe radii put it 13.4 mm out, past the ball's side (12.15), 2 mm in front of
      the ball with lining in the gap. The sculpt's corner lies on the ball at 11.8 mm: 0.97.
   c. Lashes. Rooted on the builder's own lash ring (orbitCarve's info.lash, the last skin ring before the margin), read in
      the painting's own look-up, in place of the drawn curve.
Apply to the page as apply-baseline-lids.py leaves it (not re-runnable over itself: restore that page first).

    python3 tools/face-creator/apply-undereye-carry.py tools/face-creator/face-creator.html
"""
import sys
MARK = '/* under-eye carry (apply-undereye-carry.py) */'
P = dict(MEDIAL=0.287, LATERAL=0.97, U0=4.0, U1=24.0, EASE0=3.0, EASE1=7.0, FULL=0.35, SIDE=8.0, UMAX=30.0)


def rep(src, a, b, name):
    assert src.count(a) == 1, 'anchor %s: %d' % (name, src.count(a))
    return src.replace(a, b)


def patch(src, P):
    src = '\n'.join(l for l in src.split('\n') if MARK not in l)
    src = src.replace(" L.medial = %r; /*medial*/" % P['MEDIAL'], '')
    src = rep(src, "if (P.sculpt) { L.brow_ahead = 10.000; L.cheek_behind = -3.500; }",
              "if (P.sculpt) { L.brow_ahead = 10.000; L.cheek_behind = -3.500; if (!P.builtFace) { L.medial = %r; L.lateral = %r; } /*medial*/ }" % (P['MEDIAL'], P['LATERAL']), 'medial')
    src = rep(src, "if (SCULPT_CARVE && HEADT.eyes) { S.cx = HEADT.eyes.x; S.cz = HEADT.eyes.z; }",
              "if (SCULPT_CARVE && HEADT.eyes) { S.cx = HEADT.eyes.x; S.cz = HEADT.eyes.z; S.cy = HEADT.eyes.apex_y + S.apex; /*the sculpt's own depth*/ }", 'depth')
    a = "var NB = LP.NB, top = new Float32Array(NB).fill(NaN), bot = new Float32Array(NB).fill(NaN), W = RX * E.k; for (i = 0; i < pa.count; i++) {"
    b = ("var NB = LP.NB, top = new Float32Array(NB).fill(NaN), bot = new Float32Array(NB).fill(NaN), W = RX * E.k; "
         "if (SCULPT_CARVE && window.__BL_LASH) { window.__BL_LASH.forEach(function (pt) { if (pt.side !== E.s) return; for (var q = 0; q < pt.idx.length; q++) { var k = pt.idx[q], xu = (ua.getX(k) - 0.5) * HH, zu = (ua.getY(k) * 1.13 - 0.13) * HH, u = (xu - E.ox) * E.s / W; if (u < -1 || u > 1) continue; var b = Math.round((u + 1) / 2 * (NB - 1)), dz = (zu - E.oz) / E.k - u * RX * P.tilt; if (!(dz <= top[b])) top[b] = dz; if (!(dz >= bot[b])) bot[b] = dz; } }); } /*lash ring*/ else for (i = 0; i < pa.count; i++) {")
    src = rep(src, a, b, 'lash ring read')
    src = rep(src, "var LM_ = SCULPT_CARVE ? null /*baseline lids: the builder's lids are the spec's own curves*/ : lashMargins(E),", "var LM_ = lashMargins(E),", 'lash on')
    a = "  %s if (SCULPT_CARVE && SOCK && SCULPT_SD) {" % '/* baseline lids (apply-baseline-lids.py) */'
    js = ("  %s if (SCULPT_CARVE && SOCK) { window.__BL_LASH = SOCK.parts.map(function (pt) { var o = []; for (var v = pt.C.info.lash; v < pt.C.info.rim; v++) o.push(pt.vi(v)); return { side: pt.side, idx: o }; }); var UQ = %r, ES_ = SOCK.S, mmU_ = HH / 219, bw_ = 1.0, medm_ = ES_.med / mmU_, latm_ = ES_.lat / mmU_, xlo = -(medm_ + %r + 8), xhi = latm_ + 8 + %r, NXb = Math.ceil((xhi - xlo) / bw_), NUb = Math.ceil(UQ.UMAX / 0.5), PF = new Float32Array(NXb * NUb).fill(-1e9); "
          "for (var qv = 0; qv < n; qv++) { var qx = Math.abs(pos[qv * 3]) / mmU_ - ES_.cx / mmU_, qz = pos[qv * 3 + 1], qf = pos[qv * 3 + 2]; if (qf < 1.5) continue; var qb = Math.floor((qx - xlo) / bw_); if (qb < 0 || qb >= NXb) continue; var qu = (orbitMarginZ(ES_, qx * mmU_, false) - qz) / mmU_; if (qu < 0 || qu >= UQ.UMAX) continue; var qk = qb * NUb + Math.floor(qu / 0.5); if (qf > PF[qk]) PF[qk] = qf; } "
          "var FL = new Float32Array(NXb * NUb); for (var cb = 0; cb < NXb; cb++) { var pr = new Float32Array(NUb), okc = 0; for (var ub = 0; ub < NUb; ub++) { pr[ub] = PF[cb * NUb + ub]; if (pr[ub] > -1e8) okc++; } if (okc < NUb * 0.5) continue; for (ub = 0; ub < NUb; ub++) if (pr[ub] < -1e8) { var l_ = ub - 1, r_ = ub + 1; while (l_ >= 0 && pr[l_] < -1e8) l_--; while (r_ < NUb && pr[r_] < -1e8) r_++; pr[ub] = l_ < 0 ? pr[r_] : r_ >= NUb ? pr[l_] : pr[l_] + (pr[r_] - pr[l_]) * (ub - l_) / (r_ - l_); } "
          "var ps_ = new Float32Array(NUb); for (ub = 0; ub < NUb; ub++) { var sa2 = 0, sw2 = 0; for (var dq2 = -4; dq2 <= 4; dq2++) { var u2 = ub + dq2; if (u2 < 0 || u2 >= NUb) continue; var wq2 = Math.exp(-dq2 * dq2 / (2 * 2 * 2)); sa2 += wq2 * pr[u2]; sw2 += wq2; } ps_[ub] = sa2 / sw2; } pr = ps_; var yA = pr[Math.round(UQ.U0 / 0.5)], yB = pr[Math.round(UQ.U1 / 0.5)], xc_ = xlo + (cb + 0.5) * bw_, lw = osm(latm_ + %r, latm_, xc_) * osm(-medm_ - %r, -medm_, xc_); for (ub = 0; ub < NUb; ub++) { var u_ = (ub + 0.5) * 0.5; if (u_ < UQ.U0 || u_ > UQ.U1) continue; var t_ = (u_ - UQ.U0) / (UQ.U1 - UQ.U0), br = yA + (yB - yA) * t_ + UQ.FULL * mmU_ * Math.sin(Math.PI * t_), ew = osm(UQ.U0, UQ.U0 + UQ.EASE0, u_) * osm(UQ.U1, UQ.U1 - UQ.EASE1, u_); FL[cb * NUb + ub] = lw * ew * Math.max(0, br - pr[ub]); } } "
          "var FS = new Float32Array(NXb * NUb); var FT = new Float32Array(NXb * NUb); for (cb = 0; cb < NXb; cb++) for (ub = 0; ub < NUb; ub++) { var sa = 0, sw = 0; for (var dq = -3; dq <= 3; dq++) { var c2 = cb + dq; if (c2 < 0 || c2 >= NXb) continue; var wq = Math.exp(-dq * dq / (2 * 1.5 * 1.5)); sa += wq * FL[c2 * NUb + ub]; sw += wq; } FT[cb * NUb + ub] = sa / sw; } for (cb = 0; cb < NXb; cb++) for (ub = 0; ub < NUb; ub++) { var sa3 = 0, sw3 = 0; for (var dq3 = -6; dq3 <= 6; dq3++) { var u3 = ub + dq3; if (u3 < 0 || u3 >= NUb) continue; var wq3 = Math.exp(-dq3 * dq3 / (2 * 3 * 3)); sa3 += wq3 * FT[cb * NUb + u3]; sw3 += wq3; } FS[cb * NUb + ub] = sa3 / sw3; } "
          "for (qv = 0; qv < n; qv++) { var qx2 = Math.abs(pos[qv * 3]) / mmU_ - ES_.cx / mmU_, qb2 = (qx2 - xlo) / bw_ - 0.5; if (qb2 < 0 || qb2 >= NXb - 1) continue; var qu2 = (orbitMarginZ(ES_, qx2 * mmU_, false) - pos[qv * 3 + 1]) / mmU_; if (qu2 < 0 || qu2 >= UQ.UMAX - 0.5) continue; var qu3 = qu2 / 0.5 - 0.5, ua = Math.max(0, Math.floor(qu3)), tb = qb2 - Math.floor(qb2), tu = qu3 - ua, ba = Math.floor(qb2); pos[qv * 3 + 2] += ((FS[ba * NUb + ua] * (1 - tb) + FS[(ba + 1) * NUb + ua] * tb) * (1 - tu) + (FS[ba * NUb + Math.min(NUb - 1, ua + 1)] * (1 - tb) + FS[(ba + 1) * NUb + Math.min(NUb - 1, ua + 1)] * tb) * tu); } }      // (the lower lid carried forward over the orbital fat, in the base's own space: apply-undereye-carry.py)\n"
          % (MARK, {k: P[k] for k in ('U0', 'U1', 'UMAX', 'FULL', 'EASE0', 'EASE1')}, P['SIDE'], P['SIDE'], P['SIDE'], P['SIDE']))
    # JSON-ish object keys: UQ.U0 etc. work from a JS object literal
    src = rep(src, a, js + a, 'fill')
    return src


if __name__ == '__main__':
    s = open(sys.argv[1]).read(); open(sys.argv[1], 'w').write(patch(s, P)); print('patched', sys.argv[1])
