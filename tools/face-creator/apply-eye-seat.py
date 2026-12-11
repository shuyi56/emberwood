"""The eyeballs seated in the lids (John 2026-12-10: "fix how you fit eyes into the sockets, get rid of these pockets").

Cuts through the Warden's eye (face-sculpt-study/warden_lid_radial_cuts.png): the sculpt base sets the globe by its own
apex (HEADT.eyes.apex_y), 3 mm deeper than the creator's own targets: the cornea 13.1 mm behind the brow's soft tissue
(target 10) and level with the cheek over the infraorbital rim (target 3 mm ahead; both from ORBIT_LIFE, after Plastic
Surgery Key, Infraorbital rim). The lids stood 3 to 4.5 mm proud of the globe at mid-lid (a lid margin is about 2 mm
thick: ORBIT_LIFE.margin_t, Wolff's Anatomy of the Eye), so they read as walls round a sunken ball, with dark pockets
at the corners.

1. FWD mm: the globe brought forward (the two targets give 2.9 and 3.1).
2. The lids laid on it: a skin vertex that lay outside the old globe and is now inside the new one is pushed out along
   the globe's radius to GAP mm over its surface (the tear film and the margin's clearance), if it is no deeper than
   DEPTH mm, so the lid's back rests on the ball instead of the ball showing through it. Points that were already
   inside the old globe (the socket's hidden floor and lining) stay where they are, hidden.
A built face (builtFace) brings its own globe and is left alone.

    python3 tools/face-creator/apply-eye-seat.py tools/face-creator/face-creator.html [--params JSON]
"""
import sys, json, argparse
MARK = '/* eye seat (apply-eye-seat.py) */'
P = dict(FWD=3.0, GAP=0.1, DEPTH=4.5)


def patch(src, P):
    src = '\n'.join(l for l in src.split('\n') if MARK not in l)
    a1 = "S.cy = EG.apex_y + S.apex + (SCULPT_SD ? SCULPT_SD.ey : 0); parts = []; }"
    assert src.count(a1) == 1, 'anchor 1'
    src = src.replace(a1, a1 + " %s if (!P.builtFace) S.cy -= %r * S.mm;" % (MARK, P['FWD']))
    a2 = "  /* built face (apply-built-face.py) */ if (P.builtFace) { var BFT = builtFaceOffsets(P.builtFace);"
    assert src.count(a2) == 1, 'anchor 2'
    js = ("  %s if (!P.builtFace && P.sculpt && HEADT.full && eyes[0] && eyes[0].S) { var ES = eyes[0].S, eR = ES.r, eG = %r * ES.mm, eD = %r * ES.mm, eF = %r * ES.mm; "
          "[-1, 1].forEach(function (s) { var cx = s * ES.cx, cy = ES.cz, cz = -ES.cy; for (var ev = 0; ev < pos.length / 3; ev++) { var dx = pos[ev * 3] - cx, dy = pos[ev * 3 + 1] - cy, dz = pos[ev * 3 + 2] - cz; if (Math.abs(dx) > eR || Math.abs(dy) > eR) continue; "
          "var dn = Math.sqrt(dx * dx + dy * dy + dz * dz), d0 = Math.sqrt(dx * dx + dy * dy + (dz + eF) * (dz + eF)); if (d0 < eR - 0.02 * ES.mm || dn >= eR + eG || eR + eG - dn > eD || dn < 1e-9) continue; "
          "var k = (eR + eG) / dn; pos[ev * 3] = cx + dx * k; pos[ev * 3 + 1] = cy + dy * k; pos[ev * 3 + 2] = cz + dz * k; } }); }      // (the lids laid on the globe brought forward: see apply-eye-seat.py)\n"
          % (MARK, P['GAP'], P['DEPTH'], P['FWD']))
    return src.replace(a2, js + a2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('html'); ap.add_argument('--params', default='{}'); a = ap.parse_args()
    Q = dict(P); Q.update(json.loads(a.params))
    s = open(a.html).read(); open(a.html, 'w').write(patch(s, Q)); print('patched', a.html, json.dumps(Q))
