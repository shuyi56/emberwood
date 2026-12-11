"""The baseline's lids built once on the eyeball; every face blend-shaped from them.

John 2026-12-11, on the pockets at the eye corners: "Rebuild baseline lids on the eyeball". And his standing rule of
2026-12-08: every face's eyes are the baseline's eyes under one smooth warp, never carved per face.

Cause (clay close-ups and cuts, face-sculpt-study/corner_pockets_clay_*.png): the baseline's lids were the imported
sculpt's own lid pieces, modelled round the sculpt's 32 mm eyeball, standing over the creator's 24.3 mm globe
(ORBIT_LIFE.globe_r 12.15). The gap showed as a slot at the inner corner and a trough at the outer one. The creator's
lid builder (orbitCarve) lays the lids on the globe itself: margin 2 mm thick, apposed to the ball, the canthi closed
onto the caruncle and the lateral commissure.

What this does, in buildHeadGeometry:
1. The sculpt's grid is laid with the eye holes filled (HEADT.DGE) and the builder carves the BASE's sockets once, in
   the base's own space with every shape key at the base's value. The result is cached on HEADT (it is the same for
   every face), with the weights that carry the head's change onto its points.
2. The head's change (sculptDelta) is added after the carve, to grid and socket alike.
3. The eye warp (thin-plate spline, Bookstein 1989) now carries the builder's own lid line for the base (orbitSpec's
   almond, 25 points a lid) onto this face's almond, and moves the socket's points with the skin. The inner-corner
   floor term is off: the builder already lays that floor.
4. The eyes take this face's spec, centred on the base's carved globe plus the head's change.
Run after apply-sculpt-study.py. Removes the lines of apply-eye-seat.py and apply-medial-canthus.py (retired).

    python3 tools/face-creator/apply-baseline-lids.py tools/face-creator/face-creator.html
"""
import sys
MARK = '/* baseline lids (apply-baseline-lids.py) */'
OLD = ['/* eye seat (apply-eye-seat.py) */', '/* medial canthus (apply-medial-canthus.py) */']


def rep(src, a, b, name):
    assert src.count(a) == 1, 'anchor %s: %d' % (name, src.count(a))
    return src.replace(a, b)


def patch(src):
    if MARK in src:
        raise SystemExit('already patched: re-run apply-sculpt-study.py first')
    # the retired patches
    seat = " /* eye seat (apply-eye-seat.py) */ if (!P.builtFace) S.cy -= 3.0 * S.mm;"
    src = src.replace(seat, '')
    src = '\n'.join(l for l in src.split('\n') if not any(m in l for m in OLD))
    # 1. carve mode on for the sculpt base, whatever the face
    src = rep(src, "SCULPT_CARVE = !!(0 && P.sculpt && HEADT.full && HEADT.DGE && P.socket && SCULPT_EYEK.some(function (k) { return JSON.stringify(P[k]) !== JSON.stringify(DEFAULTS[k]); }));",
              "SCULPT_CARVE = !!(P.sculpt && HEADT.full && HEADT.DGE && P.socket && !P.builtFace); /*baseline lids: a built face brings its own lids*/", 'carve')
    # 1b. the base's globe where the sculpt's eyes are (John 2026-12-10: keep the old eye distance)
    a = "  var mid = NS >> 1, jc = 0, best = Infinity, dzs = [];\n"
    src = rep(src, a, "  %s if (SCULPT_CARVE && HEADT.eyes) { S.cx = HEADT.eyes.x; S.cz = HEADT.eyes.z; }      // (the base's globe centred where the sculpt's eyes are, pupils 62.0 mm apart; its depth from the brow and cheek, the cornea 10 mm behind the brow: ORBIT_LIFE)\n" % MARK + a, 'centre')
    # 2. the head's change held back until the base is carved
    a = "  var NOSE = P.noseMesh && !(P.sculpt && HEADT.nose) ? buildNose(pos) : null; /*sculpt nose*/\n"
    src = rep(src, a, "  %s if (SCULPT_SD && SCULPT_CARVE) for (var blk = 0; blk < NR * NS * 3; blk++) pos[blk] -= SCULPT_SD.d[blk]; var BL_G0 = SCULPT_SD && SCULPT_CARVE ? pos.slice(0, NR * NS * 3) : null;      // (the base's sockets are carved in the base's own space: the head's change goes on after; BL_G0: the base's grid before the sockets are cut, where the change is looked up for the lid patch)\n" % MARK + a, 'hold')
    # 3. the base carved once and cached
    a = "  var SOCK = P.socket ? buildSockets(pos, eyes, NOSE ? NOSE.plain : null) : null, patch = null;\n"
    b = ("  %s var SOCK = null, patch = null, BL_N0 = n, BL_SD = null; if (P.socket && SCULPT_CARVE) { var blKey = NR + ':' + NS + ':' + HH; if (!HEADT.BLSOCK || HEADT.BLSOCK.key !== blKey) { var BL_P = P; P = Object.assign({}, P); sculptShapeKeys().forEach(function (k) { P[k] = DEFAULTS[k]; }); try { var blS = buildSockets(pos, eyes, null); blS.parts.forEach(function (pt) { var Pq = pt.C.P, nbq = pt.C.info.nb; for (var rq = 1; rq <= 3; rq++) for (var itq = 0; itq < 30; itq++) { var Tq = Pq.slice(rq * nbq * 3, (rq + 1) * nbq * 3); for (var tq = 0; tq < nbq; tq++) { var aq = ((tq + nbq - 1) %% nbq) * 3, cq = ((tq + 1) %% nbq) * 3; for (var eq = 0; eq < 3; eq++) Pq[(rq * nbq + tq) * 3 + eq] = 0.5 * Tq[tq * 3 + eq] + 0.25 * (Tq[aq + eq] + Tq[cq + eq]); } } }); /* (the three rings that ease the lids' spokes onto the grid's border re-spaced along themselves, 30 Laplacian passes: below the outer corner three spokes lay 0.1 to 0.2 mm apart on rings 2 and 3, against 0.7 mm on average, and those sliver quads shaded as a fold line) */ blS.parts.forEach(function (pt) { var Pq = pt.C.P, nbq = pt.C.info.nb, RW = [0, 1, 1, 1, 1, 0.75, 0.5, 0.25]; for (var itq = 0; itq < 25; itq++) { var Tq = Pq.slice(0, 9 * nbq * 3); for (var rq = 1; rq <= 7; rq++) for (var tq = 0; tq < nbq; tq++) { var k0 = (rq * nbq + tq) * 3, kl = (rq * nbq + (tq + nbq - 1) %% nbq) * 3, kr = (rq * nbq + (tq + 1) %% nbq) * 3, ku = ((rq - 1) * nbq + tq) * 3, kd = ((rq + 1) * nbq + tq) * 3; for (var eq = 0; eq < 3; eq++) Pq[k0 + eq] = Tq[k0 + eq] + 0.5 * RW[rq] * (0.25 * (Tq[kl + eq] + Tq[kr + eq] + Tq[ku + eq] + Tq[kd + eq]) - Tq[k0 + eq]); } } }); /* (and the outer band of the surround, rings 1 to 7, low-passed as one sheet, 25 passes, the border ring and the lids held: the surround is one smooth surface from the lids out, as ref_periorbital_fuse.py solves it for the Blender sculpt; two shallow wrinkles lay below the outer corner where the builder's skin met the head's) */ HEADT.BLSOCK = { key: blKey, S: blS.S, parts: blS.parts, umed: OPEN_UMED, nb: null }; } finally { P = BL_P; } } SOCK = HEADT.BLSOCK; OPEN_UMED = SOCK.umed; eyes.forEach(function (E) { var S = SOCK.S; E.S = S; E.k = S.a / RX; E.ox = E.s * (S.cx + S.xc); E.oz = S.cz - S.lift + S.tilt * S.xc; }); } else if (P.socket) SOCK = buildSockets(pos, eyes, NOSE ? NOSE.plain : null);      // (the base's lids, built on its globe by the lid builder once and kept: apply-baseline-lids.py)\n" % MARK)
    src = rep(src, a, b, 'sock')
    # 4. the head's change added to grid and socket
    a = "  /* sculpt study (apply-sculpt-study.py) */ if (P.sculpt && HEADT.full) P.mouthLoops = 0;"
    b = ("  %s if (SCULPT_CARVE && SOCK && SCULPT_SD) { var blD = SCULPT_SD.d, blN = n - BL_N0; BL_SD = new Float32Array(blN * 3); if (!SOCK.nb) { var blK = 4, blI = new Int32Array(blN * blK).fill(-1), blW = new Float32Array(blN * blK), blG = function (jj, ii) { return (jj * NS + ((ii %% NS) + NS) %% NS) * 3; }; SOCK.parts.forEach(function (pt) { var cj0 = Math.max(1, pt.j0 - 6), cj1 = Math.min(NR - 2, pt.j1 + 6); for (var v = 0; v < pt.C.info.cap; v++) { var q = pt.base + v - BL_N0, k = pt.base + v, px = pos[k * 3], py = pos[k * 3 + 1], bj = -1, bi = 0, bd = 1e9; for (var cj = cj0; cj <= cj1; cj++) for (var ci = pt.i0 - 6; ci <= pt.i1 + 6; ci++) { var g = blG(cj, ci), dx = BL_G0[g] - px, dy = BL_G0[g + 1] - py, dd = dx * dx + dy * dy; if (dd < bd) { bd = dd; bj = cj; bi = ci; } } var g0 = blG(bj, bi), ga = blG(bj, bi + 1), gb = blG(bj, bi - 1), gc = blG(bj + 1, bi), gd = blG(bj - 1, bi), eix = (BL_G0[ga] - BL_G0[gb]) / 2, eiy = (BL_G0[ga + 1] - BL_G0[gb + 1]) / 2, ejx = (BL_G0[gc] - BL_G0[gd]) / 2, ejy = (BL_G0[gc + 1] - BL_G0[gd + 1]) / 2, rx = px - BL_G0[g0], ry = py - BL_G0[g0 + 1], det = eix * ejy - ejx * eiy, di = Math.abs(det) > 1e-12 ? clamp((rx * ejy - ejx * ry) / det, -1, 1) : 0, dj = Math.abs(det) > 1e-12 ? clamp((eix * ry - rx * eiy) / det, -1, 1) : 0, ia = di < 0 ? bi - 1 : bi, fi = di < 0 ? di + 1 : di, ja = dj < 0 ? bj - 1 : bj, fj = dj < 0 ? dj + 1 : dj, cs = [[ja, ia, (1 - fj) * (1 - fi)], [ja, ia + 1, (1 - fj) * fi], [ja + 1, ia, fj * (1 - fi)], [ja + 1, ia + 1, fj * fi]]; for (var e = 0; e < 4; e++) { blI[q * blK + e] = blG(cs[e][0], cs[e][1]) / 3; blW[q * blK + e] = cs[e][2]; } } }); SOCK.nb = { i: blI, w: blW, K: blK }; } for (var blq = 0; blq < blN; blq++) for (var ble = 0; ble < SOCK.nb.K; ble++) { var blg = SOCK.nb.i[blq * SOCK.nb.K + ble], blw = SOCK.nb.w[blq * SOCK.nb.K + ble]; if (blg < 0) continue; BL_SD[blq * 3] += blw * blD[blg * 3]; BL_SD[blq * 3 + 1] += blw * blD[blg * 3 + 1]; BL_SD[blq * 3 + 2] += blw * blD[blg * 3 + 2]; } for (blq = 0; blq < NR * NS * 3; blq++) pos[blq] += blD[blq]; for (blq = 0; blq < blN * 3; blq++) pos[BL_N0 * 3 + blq] += BL_SD[blq]; }      // (the head's change, now on the carved base. A socket point takes the change of its own place on the uncut grid: the change is a smooth field over the grid's rows and columns (sculptDelta, smoothed over 4 mm), so it is read at the point's place seen from the front, between the four grid points round it (John 2026-12-11, dark triangles at the cheeks: taken from the 16 nearest grid points in space, a point by the lid read the globe's wall behind it and its neighbour the hole's rim 20 mm away, and the Warden's cheekbone change, 1.3 mm at the rim, stepped across the patch's lower outer corner in a zigzag of creases over 15 degrees). Before that: the socket's points took it from the 16 nearest grid points, with weights that fall to nothing at the 16th, so two points 0.1 mm apart cannot take different changes: with four inverse-distance neighbours, bunched spokes below the outer corner took changes 0.3 mm apart and folded into a pleat; weights found once)\n" % MARK)
    src = rep(src, a, b + a, 'sd')
    # 5. the warp: from the builder's own lid line
    src = rep(src, "if (P.sculpt && HEADT.full && SCULPT_EO && !SCULPT_CARVE) { var F6 = sculptEyeFrame(),", "if (P.sculpt && HEADT.full && SCULPT_EO) { var F6 = sculptEyeFrame(),", 'warp on')
    a = "S1.cy = EG2.apex_y + S1.apex + SD6.ey; "
    src = rep(src, a, a + "if (SCULPT_CARVE && SOCK) { var BLS = SOCK.S; S0.cx = BLS.cx; S0.cz = BLS.cz; S0.cy = BLS.cy - BLS.apex + S0.apex; S1.cx = BLS.cx + SD6.ex; S1.cz = BLS.cz + SD6.ez; S1.cy = BLS.cy - BLS.apex + S1.apex + SD6.ey; } /*baseline lids*/ ", 'centres')
    a = "AC6 = -1 / MM; for (i6 = 0; i6 < EO.up.length; i6++) { src6.push(EO.up[i6]);"
    src = rep(src, a, "AC6 = -1 / MM; if (SCULPT_CARVE) EO = { up: alm6(S0, true), lo: alm6(S0, false) }; /*baseline lids: the builder's own lid line*/ for (i6 = 0; i6 < EO.up.length; i6++) { src6.push(EO.up[i6]);", 'src')
    for c, o in (('bx6', 'pos[v6 * 3]'), ('bz6', 'pos[v6 * 3 + 1]'), ('bf6', 'pos[v6 * 3 + 2]')):
        a = "%s = hb === -1 ? %s :" % (c, o)
        src = rep(src, a, "%s = hb === -1 ? %s - (BL_SD ? BL_SD[(v6 - BL_N0) * 3 + %d] : 0) :" % (c, o, ('bx6', 'bz6', 'bf6').index(c)), c)
    src = rep(src, "w6 = SCULPT_CARVE ? 0 : sm(1.35, 0.6,", "w6 = sm(1.35, 0.6,", 'w6')
    a = "pos[v6 * 3] += dx6; pos[v6 * 3 + 1] += dzz6; pos[v6 * 3 + 2] += dff6 - dy6; }"
    b = (" if (SCULPT_CARVE) { var xu6 = (uv[v6 * 2] - 0.5) * HH, zu6 = (uv[v6 * 2 + 1] * 1.13 - 0.13) * HH, su6 = xu6 < 0 ? -1 : 1, xlu = Math.abs(xu6) - S0.cx, zqu = zu6 - S0.cz, wu6 = sm(1.35, 0.6, Math.hypot((xlu - AC6) / AX6, zqu / AZ6)) * sm(3, 10, Math.abs(xu6) * MM); if (wu6 > 0) { var mu6 = tps6(xlu, zqu); xu6 += wu6 * (su6 * (S1.cx + mu6[0]) - xu6); zu6 += wu6 * (S1.cz + mu6[1] - zu6); uv[v6 * 2] = xu6 / HH + 0.5; uv[v6 * 2 + 1] = (zu6 / HH + 0.13) / 1.13; } } /*baseline lids: the painting's look-up goes by the same map, so the eye's paint (drawn on this face's opening) lies on the warped lids*/ ")
    src = rep(src, a, a[:-1] + b + "}", 'uv')
    a = "var LM_ = lashMargins(E),"
    src = rep(src, a, "var LM_ = SCULPT_CARVE ? null /*baseline lids: the builder's lids are the spec's own curves*/ : lashMargins(E),", 'lash')
    src = rep(src, "if (din6 === 0) { var d16 =", "if (din6 === 0 && !SCULPT_CARVE) { var d16 =", 'floor')
    # 6. the eyes on this face's spec
    a = "  /* sculpt study (apply-sculpt-study.py) */ if (P.sculpt && HEADT.full) { var CKm = 219 / HH,"
    b = ("  %s if (SCULPT_CARVE && SOCK && P.sculpt && HEADT.full && SCULPT_EO) { var BLE = Object.assign({}, S1, { measured: SOCK.S.measured }); eyes.forEach(function (E) { E.S = BLE; E.k = BLE.a / RX; E.ox = E.s * (BLE.cx + BLE.xc); E.oz = BLE.cz - BLE.lift + BLE.tilt * BLE.xc; }); OPEN_UMED = BLE.canthus_r_med > 0 ? clamp((orbitWetLine(BLE, 800).tipMed[0] - BLE.cx - BLE.xc) / BLE.a, -1, -0.5) : -1; window.__OPEN_UMED = OPEN_UMED; }      // (the globe, iris and paint on this face's own opening, centred on the base's carved globe moved with the head)\n" % MARK)
    src = rep(src, a, b + a, 'eyes')
    return src


if __name__ == '__main__':
    s = open(sys.argv[1]).read(); open(sys.argv[1], 'w').write(patch(s)); print('patched', sys.argv[1])
