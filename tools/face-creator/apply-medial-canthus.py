"""The inner eye corner set where the caruncle is (John 2026-12-10: "why is the inner eyelid touching the nose").

Section cuts through the Warden (face-sculpt-study/warden_inner_corner_cuts.png): the sculpt base's eye opening ran on
to about 12.7 mm from the midline, 19 mm medial of the pupil, ending at a wall beside the nose, while its caruncle lies
16 to 20 mm out. From the front a 3 to 4 mm slot of lid lining and socket floor showed between the caruncle and the
nose. In a face the lids meet at the medial canthus right at the caruncle's inner edge (the lacus lacrimalis is the
small triangle round it), and the intercanthal width is about 33 mm in women (Kunjur et al. 2006, 33.3 mm; Farkas en-en
31-33), so the corner is about 0.5 of the half pupil distance from the midline, as the creator's own eye spec has it
(ORBIT_LIFE.medial 0.25 of the IPD from the pupil: med = 0.5 px).

The change: a horizontal remap of the medial canthal region, in the front plane, both eyes, measured in units of px (the
half pupil distance) so it follows each face's spacing. With m the distance medial of the pupil, m -> f(m), a monotone
cubic (PCHIP, Fritsch-Carlson) through (M1, M1), (MC0, MC1), (M2, M2): the opening's part medial of M1 is drawn in so its
corner at MC0 lands on MC1, and the skin from the corner to M2 beside the nose is stretched to fill. Identity inside M1
(the ball and the lids over it) and outside M2. In height it acts round the corner line (DY under the eye centre),
fully within H0 mm and faded out by H1 mm. Only the creator's own lids: a built face (builtFace) brings its own corner.
MC0 0.60 measured on the Warden dump (corner 12.7 mm, px 31.75); MC1 0.50 the spec.
Only what lies in the eye's hollow moves: the weight falls from 1 at Z0 mm (in front of the cornea's apex, negative is
behind) to 0 at Z1, so the lid margins and the socket wall's foot move, the skin at the rim beside the nose stays, and
the wall between them turns into a slope from the rim down to the corner (round 2 moved the nose's side wall with them
and left a lump below the corner, cut at 104 mm).

    python3 tools/face-creator/apply-medial-canthus.py tools/face-creator/face-creator.html [--params JSON]
"""
import sys, json, argparse
MARK = '/* medial canthus (apply-medial-canthus.py) */'
P = dict(M1=0.33, MC0=0.60, MC1=0.50, M2=0.70, DY=-2.5, H0=5.0, H1=13.0, ZMIN=55.0, Z0=-2.0, Z1=2.5)


def patch(src, P):
    src = '\n'.join(l for l in src.split('\n') if MARK not in l)
    anchor = "  /* built face (apply-built-face.py) */ if (P.builtFace) { var BFT = builtFaceOffsets(P.builtFace);"
    assert src.count(anchor) == 1, 'anchor'
    js = ("  %s if (!P.builtFace && P.sculpt) { var MCm = HH / 219, MCp = %s, MCpx = P.eyeSpacing * HH, MCyc = 0.525 * HH + EYE_LIFT + MCp.DY * MCm, MCap = HEADT.eyes ? -HEADT.eyes.apex_y - (SCULPT_SD ? SCULPT_SD.ey : 0) : 3.2, "
          "MCx = [0, 0.5 * MCp.M1, MCp.M1, MCp.MC0, MCp.M2, MCp.M2 + 0.16, MCp.M2 + 0.32].map(function (v) { return v * MCpx; }), MCy = [0, 0.5 * MCp.M1, MCp.M1, MCp.MC1, MCp.M2, MCp.M2 + 0.16, MCp.M2 + 0.32].map(function (v) { return v * MCpx; }), "
          "MCd = [], MCs = [], MCn = MCx.length; for (var mi = 0; mi < MCn - 1; mi++) MCd.push((MCy[mi + 1] - MCy[mi]) / (MCx[mi + 1] - MCx[mi])); "
          "for (mi = 0; mi < MCn; mi++) { if (mi === 0) MCs.push(MCd[0]); else if (mi === MCn - 1) MCs.push(MCd[MCn - 2]); else { var d0 = MCd[mi - 1], d1 = MCd[mi]; if (d0 * d1 <= 0) MCs.push(0); else { var w1 = 2 * (MCx[mi + 1] - MCx[mi]) + (MCx[mi] - MCx[mi - 1]), w2 = (MCx[mi + 1] - MCx[mi]) + 2 * (MCx[mi] - MCx[mi - 1]); MCs.push((w1 + w2) / (w1 / d0 + w2 / d1)); } } } "
          "var MCf = function (m) { if (m <= 0 || m >= MCx[MCn - 1]) return m; var k = 0; while (m > MCx[k + 1]) k++; var hk = MCx[k + 1] - MCx[k], t = (m - MCx[k]) / hk, t2 = t * t, t3 = t2 * t; return (2 * t3 - 3 * t2 + 1) * MCy[k] + (t3 - 2 * t2 + t) * hk * MCs[k] + (-2 * t3 + 3 * t2) * MCy[k + 1] + (t3 - t2) * hk * MCs[k + 1]; }; "
          "for (var mv = 0; mv < pos.length / 3; mv++) { var mx = pos[mv * 3], mz = pos[mv * 3 + 2]; if (mz < MCp.ZMIN * MCm) continue; var mm_ = MCpx - Math.abs(mx); if (mm_ <= 0 || mm_ >= MCx[MCn - 1]) continue; "
          "var mzt = (mz - MCap) / MCm, mzw = mzt <= MCp.Z0 ? 1 : mzt >= MCp.Z1 ? 0 : 1 - (function (t) { return t * t * (3 - 2 * t); })((mzt - MCp.Z0) / (MCp.Z1 - MCp.Z0)); if (mzw <= 0) continue; var mdy = Math.abs(pos[mv * 3 + 1] - MCyc) / MCm, mt = mdy <= MCp.H0 ? 0 : mdy >= MCp.H1 ? 1 : (mdy - MCp.H0) / (MCp.H1 - MCp.H0), mw = (1 - mt * mt * (3 - 2 * mt)) * mzw; if (mw <= 0) continue; "
          "pos[mv * 3] -= (mx < 0 ? -1 : 1) * (MCf(mm_) - mm_) * mw; } }      // (the lids' inner corner drawn in to the caruncle: a front-plane remap of the medial canthal region, see apply-medial-canthus.py)\n"
          % (MARK, json.dumps(P)))
    return src.replace(anchor, js + anchor)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('html'); ap.add_argument('--params', default='{}'); a = ap.parse_args()
    Q = dict(P); Q.update(json.loads(a.params))
    s = open(a.html).read(); open(a.html, 'w').write(patch(s, Q)); print('patched', a.html, json.dumps(Q))
