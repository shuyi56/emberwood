"""EXPERIMENTAL. The lids as 3D curves on the ball: the skin's rings are lofted through guide curves that are all drawn
from the lid's own line, instead of being read off a front-view height field along straight spokes.

Why: cut in six eye shapes on the Warden, the line above the lid was the bottom of the head's fixed socket oval (at
+7.9 mm over the eye centre whatever the lid did, 1.5 mm over the lash at the nose and 5 to 6 mm at the temple), and
the lid lay on the ball for only 4 mm through the pupil and not at all toward the nose
(/mnt/project-files/eye-shape/lid-wrap-diagnosis.png). A height field cannot carry a fold, and its rings did not land
on the crease (rejections 314, 315).

The curves, per spoke (lash point toward the block's border):
1. the lash line (as before: the wet line a margin's thickness off the ball);
2. the plate: the lid lies on the ball, a lid's thickness out, for lid_show in the front view (as the reference was measured);
3. the fold line: the plate's end, its own ring of the mesh (the crease as one edge loop across all shapes: Petikam et
   al., Eyelid Fold Consistency in Facial Modeling, arXiv 2410.13760), parallel to the lash line;
4. above the fold line: the skin's own span, a cubic from the fold line (leaving it fold_k forward per unit) to the
   face at the block's border with the face's slope there. It replaces the Coons patch over the block's box, whose
   steepest rise sat at +8 mm over the eye centre in every shape (the line that did not follow the lid). Rounds 1-2,
   filling the old span's hollow, gave a sharp second ring (rejections 315, 316); this span has no ring.

Grounding:
- "The eyelids have thickness and wrap around that ball" (Life Drawing Academy, How to Sculpt Eyes); the lids apposed
  to the globe (Gray's).
- The crease "should parallel the lash line" (Pocketdentistry, Forehead, Eyebrows, and Eyes); it "should parallel the
  normal curvature of the eyelid margin" (EyeWiki, Asian Blepharoplasty).
- lid_show 4.5 mm: the band between lash and fold on John's reference, 3.8 to 5.1 mm, nearly constant along the lid
  (iris 267 px = 11.7 mm; /mnt/project-files/eye-shape/ref-wrap/). The anatomical crease is higher (margin to crease
  8-10 mm, Wolfort, Baker and Kanter; 9-11 mm, Putterman): with the eye open the fold hangs over it. The creator's
  reference wins over the cited height, as measured on the open eye.
- The lower plate 4 mm (Entokey: the lower tarsus about 4 mm), as before.
- EXPERIMENTAL, no source reached: fold_k 0.6 and the lower lid's fold_k_lo 0.8 (round 4: hollow under the lower
  lid 3.8 -> 3.6 mm, the last small gain, so iteration stopped); fold_r, fold_w and fold_r_lo are kept but unused, and the taper of lid_show to 0.55 at the canthi.

The rim (rebuild order steps 1 and 5, docs/faces/eye-shape.md section 9): the orbit's opening is 40 mm wide and 35 mm
high at the rims (Turvey and Golden 2012; Hu and Colley 2019), taken here as an ellipse about the ball's centre at the
head's own depth (EXPERIMENTAL: no source gives the ball's offset within the rim). The septum runs from the rim (arcus
marginalis) to the plate's edge (StatPearls NBK482304), so the sheet above the fold line ends on the rim, the rim has
its own ring, and outside it the head's surface is untouched.

Replaces the ring loop's height-field read and apply-tarsal-apposition.py's block. The old crease Gaussian is dropped.

    python3 tools/face-creator/apply-lid-loft.py [FILES...]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:] or [os.path.join(HERE, f) for f in ('main.js', 'face-creator.html')]
LIFE_A = " lid_t: 1.4,"
LIFE_B = " lid_t: 1.4, lid_show: 4.5, fold_r: 1.2, fold_k: 0.6, fold_w: 6.0, fold_r_lo: 1.5, fold_k_lo: 0.8, rim_w: 40.0, rim_h: 35.0,"
SPEC_A = "tarsus_up: L.tarsus_up * e,"
SPEC_B = "tarsus_up: L.tarsus_up * e, lid_show: L.lid_show * e, fold_r: L.fold_r * e, fold_k: L.fold_k, fold_w: L.fold_w * e, fold_r_lo: L.fold_r_lo * e, fold_k_lo: L.fold_k_lo, rim_w: L.rim_w * e, rim_h: L.rim_h * e,"
CR_A = "    var cr = wu[k] * S.crease_d *"
CR_B = "    var cr = (S.lid_show > 0 ? 0 : 1) * wu[k] * S.crease_d *"
LOOP_A = "  var skin = [];\n  for (k = 0; k < outRings; k++) {\n"
LOOP_END = "      if (wb > 0) y = y + (headY(side * x, z) - y) * wb;\n"
LOOP_B = """  var skin = [];
  // the lids as curves on the ball (apply-lid-loft.py, EXPERIMENTAL): per spoke, the plate's reach in the front view
  // (dC: lid_show from the lash line, or the lower plate's height), the fold
  // line's depth there (yC) and how far the corner's tie fades it (wC)
  var KP = 9, KF = 4, KR = 8, dRim = [], yBd = [], mB = [], Lsp = [], Ux = [], Uz = [], dC = [], yC = [], wC = [], off0 = [];
  function plateY(t, x, z, sT) {
    var thT = S.lid_t + (S.margin_t * (0.2 + 0.8 * osm(0, 0.22, fr0[t])) - S.lid_t) * (1 - osm(0, 2 * S.e, sT));
    return orbitBed(S, x, z) - S.film - thT;
  }
  for (t = 0; t < nb; t++) {
    var Lt0 = Math.max(1e-9, Math.hypot(B[t][0] - LA[t][0], B[t][1] - LA[t][2])), ux0 = (B[t][0] - LA[t][0]) / Lt0, uz0 = (B[t][1] - LA[t][2]) / Lt0;
    var uT0 = 2 * ((t % nh) / nh) - 1, up0 = t > 0 && t < nh;
    var cT = up0 ? S.lid_show * (0.55 + 0.45 * osm(0, 0.3, fr0[t])) : S.tarsus_lo * Math.sqrt(Math.max(0, 1 - uT0 * uT0));
    cT = 1.0 * S.e + (cT - 1.0 * S.e) * osm(0, 0.2, fr0[t]);      // (both lids' plates run down to the same 1 mm at the canthi, so the rings do not collapse or jump there)
    // (the band's height is taken in the front view along the spoke, as it was measured on the reference)
    var o0 = LA[t][1] - plateY(t, LA[t][0], LA[t][2], 0), d0 = Math.min(cT, 0.6 * Lt0);
    var yp = plateY(t, LA[t][0] + ux0 * d0, LA[t][2] + uz0 * d0, d0) + o0 * (1 - osm(0, 2.5 * S.e, d0));
    // (the bony rim: an ellipse rim_w by rim_h about the ball's centre, at the head's own depth there. The septum's
    // sheet runs from the plate's edge to it; outside it the head's surface is left as it is)
    var qx = (LA[t][0] - cx) / (0.5 * S.rim_w), qz = (LA[t][2] - cz) / (0.5 * S.rim_h), vx = ux0 / (0.5 * S.rim_w), vz = uz0 / (0.5 * S.rim_h);
    var qa = vx * vx + vz * vz, qb = 2 * (qx * vx + qz * vz), qc = qx * qx + qz * qz - 1, dR0 = Math.min(0.96 * Lt0, (-qb + Math.sqrt(Math.max(0, qb * qb - 4 * qa * qc))) / (2 * qa));
    dR0 = Math.max(dR0, d0 + 2 * S.e);
    var hB = 1.0 * S.e, xr = LA[t][0] + ux0 * dR0, zr = LA[t][2] + uz0 * dR0, yb0 = headY(side * xr, zr); yBd.push(yb0); mB.push((headY(side * (xr + ux0 * hB), zr + uz0 * hB) - headY(side * (xr - ux0 * hB), zr - uz0 * hB)) / (2 * hB)); dRim.push(dR0);
    var wc0 = osm(0.02, 0.2, fr0[t]), yf0 = field(LA[t][0] + ux0 * d0, LA[t][2] + uz0 * d0) + (LA[t][1] - field(LA[t][0], LA[t][2])) * (1 - osm(0, 2.5 * S.e, d0));       // (at the canthi the plate fades to the corner's own skin, and the sheet starts from that)
    Lsp.push(Lt0); Ux.push(ux0); Uz.push(uz0); dC.push(d0); yC.push(yp); wC.push(osm(0.02, 0.2, fr0[t])); off0.push(o0);
  }
  for (k = 0; k < outRings; k++) {
    var rk = k / outRings, wb = osm(0.94, 1.0, rk), ring = [];
    for (t = 0; t < nb; t++) {
      // (the rings: KP on the plate, the fold line on ring KP, KF round the fold's roll, the rest eased to the border)
      var upT = t > 0 && t < nh, fR = upT ? S.fold_r : S.fold_r_lo, fK = upT ? S.fold_k : S.fold_k_lo, dF = Math.min(2 * fR, 0.4 * (dRim[t] - dC[t])), D;
      if (k <= KP) D = dC[t] * k / KP;
      else if (k <= KP + KF) D = dC[t] + dF * (k - KP) / KF;
      else if (k <= KP + KF + KR) D = dC[t] + dF + (dRim[t] - dC[t] - dF) * (k - KP - KF) / KR;      // (the rim on its own ring)
      else D = dRim[t] + (Lsp[t] - dRim[t]) * (k - KP - KF - KR) / (outRings - KP - KF - KR);
      var x = LA[t][0] + Ux[t] * D, z = LA[t][2] + Uz[t] * D, y = field(x, z) + LAd[t] * (1 - osm(0, 2.5 * S.e, D)), nw;
      if (D <= dC[t]) nw = plateY(t, x, z, D) + off0[t] * (1 - osm(0, 2.5 * S.e, D));
      else {
        // (above the fold line the skin is the septum's sheet: a cubic from the plate's edge, leaving it fold_k forward
        // per unit, to the rim at the head's depth and slope there. The old span was a Coons patch over the block's box,
        // the same whatever the lid did. Outside the rim: the head's own surface)
        var Lr = Math.max(1e-6, dRim[t] - dC[t]), uF = (D - dC[t]) / Lr, u2 = uF * uF, u3 = u2 * uF;
        nw = D >= dRim[t] ? headY(side * x, z) : (2 * u3 - 3 * u2 + 1) * yC[t] + (u3 - 2 * u2 + uF) * Lr * (-fK * wC[t]) + (-2 * u3 + 3 * u2) * yBd[t] + (u3 - u2) * Lr * mB[t];
      }
      y = nw;      // (the plate all the way to the corners: mixing in the old skin field there put a 43 to 65 degree turn in the rings 2 mm inside each corner)
"""
for fn in FILES:
    s = open(fn).read()
    if 'apply-lid-loft.py' in s: print('already', fn); continue
    for a, b in ((LIFE_A, LIFE_B), (SPEC_A, SPEC_B), (CR_A, CR_B)):
        if s.count(a) != 1: sys.exit('%s: anchor found %d times: %r' % (fn, s.count(a), a[:60]))
        s = s.replace(a, b)
    if s.count(LOOP_A) != 1 or s.count(LOOP_END) != 1: sys.exit('%s: ring loop anchors not found once' % fn)
    i = s.index(LOOP_A); j = s.index(LOOP_END)
    s = s[:i] + LOOP_B + s[j:]
    open(fn, 'w').write(s); print('patched', fn)
