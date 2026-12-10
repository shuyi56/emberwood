"""Nose and eyes from the woman_face sculpt study (John 2026-12-07: "study this face sculpt and improve our current face
accordingly, look at how it sculpts the nose and eyes"). Measured first with tools/gauges/face/sculpt_compare/, the
sculpt and the creator's Warden at 219 mm head height, same cameras; the gap table, sources and results are in
docs/faces/sculpt-study.md.

    python3 tools/face-creator/apply-sculpt-study.py <face-creator.html> [--out FILE] [--params JSON] [--neutral]

Each change is one shared parameter, set from a measured target, and every one is scaled by the face's own setting
`sculpt` (1 in the Warden preset, 0 by default), so the other faces do not change:

1. MID_D (mm): the paranasal face set back. Our face 30 mm off the midline lay only 4.8 mm behind the subnasale (sculpt
   19.0), so the alar crease sat only 2.1 mm behind the subnasale and the Goode ratio was 0.48. Target: the crease 6-8 mm
   behind the subnasale, Goode 0.55-0.60 (Turner, via Suhk 2015), 50-60 % of the tip ahead of the lip line (Rohrich
   2020). The setback rises from MID_X0 to MID_X1 mm off the midline (the philtrum and subnasale stay), holds to
   MID_XC and falls off as a Gaussian (MID_SX mm) toward the cheekbone, and as a Gaussian in height round the alar
   crease (MID_ZC, MID_SZ warped head heights), so it is gone at the mouth and under the pupil. Past MID_XC that height
   band runs down and out with slope MID_TAN, along the nasolabial fold from the alar base toward the mouth corner
   (Farkas: al-al/2 = 15.7 mm, ch-ch/2 = 25 mm, sn-sto 19.6 mm); a level band (MID_TAN 0) shaded as one horizontal
   stripe across the cheek at the wing's height. 1.0 is the gentler of the two tried (1.8 drew a hard line to the
   mouth corner). In faceRelief, so the
   nose solid, the sockets and the mouth carve onto it. (Smoothstep bands were tried first: they shaded as horizontal
   stripes and pushed the mouth's corners through the lips.) The wing's thick base (W4.cf0, in wing half-widths) is carried
   back with it by WING_BACK x MID_D: with the face set back and the wing not, the wing stood free with an undercut
   behind it (section cut 4-7 mm over the subnasale) and the grid laid on it folded. The grid is laid on the nose along rays from a
   point 9 mm behind the subnasale; that point goes back with the face (9 + MID_D), or the rays to the set-back face
   beside the wing ran nearly along it and the skin there crumpled.
2. EYE_DEEP (mm): the globes, lids and sockets set back (ORBIT_LIFE.brow_ahead and cheek_behind both up by it), and
   RADIX (NOSE_LIFE.radix, left at 1.2 mm, so no parameter): the bridge's front over the plain face at the nasion. Target: the nasion 10 mm ahead of
   the corneal plane (Mowlavi 2003; 7 mm disliked), about 15 mm ahead of the medial canthus (Rohrich 2020). EYE_DEEP
   3.5 gives 9.7 and 16.5 mm. RADIX stays 1.2: raised to 3.2 it moved the measured nasion up and n-sn to 59 mm.
3. TILT (deg, added to W4.tilt): the nose floor's and columella's tilt up toward the tip, set so the measured
   nasolabial angle is about 100 (Farkas 99.1 +/- 8.7; Rohrich 95-110 for women). (NOSE_LIFE.rise, which claims a
   nasolabial angle of about 105, no longer drives the solid nose's floor: the wedge's tanB does, so it measured 89.)
   7 deg, nasolabial 93 (inside Farkas's one sd, a little under Rohrich's 95): 13.5 deg gave 99 in the gauge, but in
   the textured render the floor faced the camera as a flat shelf with a long dark slit under the tip and the tip
   came to a point in profile.
4. SCOOP (mm): the dorsum's scoop behind its straight line, from the radix to the supratip (4.2 before), set so the
   deepest point of the dorsum lies about 2 mm behind the radix-to-tip line, as in women (Rohrich 2020). The supratip
   break (NOSE_LIFE.supratip) is left at 1.3 mm.
5. The subnasale's height on the plain face (warpInv(0.345)), proposed raised 2 mm so sn-sto goes from 17.5
   to 19.5 (Farkas 19.6 +/- 2.4) and n-sn from 55 toward the Farkas 48.9. NOT APPLIED, so no parameter: 0.3525 did not
   move the measured subnasale (sn-sto stayed 17.5, since the nose solid sets it) and pushed the nasolabial angle to
   114. The long nose (n-sn 55) is upstream, in the eye line and nose length, and is left for its own change.
7. GRADE_TOP (head heights, every face: the mesh is shared): the face's rings are twice as dense from the mouth to
   0.375 of the head and went back to the plain spacing by 0.39, so the ring spacing jumped from 0.9 to 1.7 mm in
   about two rings across the cheek, and the textured render showed a hard horizontal tone line there (in every face,
   much plainer once the setback curved the cheek). Graded out to 0.47, so neighbouring rings differ by a few per
   cent, inside the usual 1.2 growth-rate limit for mesh gradation (Gmsh, ANSYS meshing defaults); a test with the
   jump kept and the shading terms switched off one by one found the line only with the jump.
6. LID_K (top, bottom): the Warden's traced lid tables (LID_TABLES.Warden, apply-warden-lids.py) scaled in height
   over the corner line so MRD1 goes from 2.85 to 4.0 and MRD2 from 4.95 to 5.4 (Rana 2023, Vaca 2021; the
   opening 9.4 against 9.5 +/- 1.3). The preset's 'open' does not reach a traced table, so it is the table's scale.

8. TIP (EXPERIMENTAL, off in FINAL): the tip rebuilt from a straight sn-prn line, a columella-lobule break
   (StatPearls / PMC4656173: 30-45 degrees in women) and a dome radius from the envelope, so the profile is round
   (tip radius 2.5 -> 7.2 mm). Rejected in clay (N7): the nostrils opened toward the camera.
9. LOFT (EXPERIMENTAL, off in FINAL, needs TIP): the whole nose as a lofted height field (nose-loft/loft.js),
   bridge a flat bell fitted to the sculpt's measured half-widths (3.8 / 5.8 mm at 1 / 3 mm below the ridge),
   nostril an ellipsoid in a base plane parallel to the columella (10.8 x 6 mm, PMC3139855). Stopped after four
   rounds: the face grid is laid on the solid along rays from one point C, so only a surface star-shaped from C
   meshes, and the nostrils and alar crease are not. See docs/faces/sculpt-study.md.

FINAL is the set applied to the Warden (John chose all six, 2026-12-07); the measured results are in
docs/faces/sculpt-study.md.

Idempotent: every patched line carries MARK and is rebuilt from the original text.
"""
import argparse
import json
import re

DEFAULTS = {'MID_D': 0.0, 'MID_X0': 4.0, 'MID_X1': 14.0, 'MID_XC': 17.0, 'MID_SX': 16.0, 'MID_ZC': 0.37, 'MID_SZ': 0.045, 'MID_TAN': 0.0,
            'WING_BACK': 1.0, 'EYE_DEEP': 0.0, 'TILT': 0.0, 'SCOOP': 4.2, 'LID_K': [1.0, 1.0], 'GRADE_TOP': 0.39, 'TIP': 0, 'TIP_SNPRN': 19.0, 'TIP_COL': 15.0, 'TIP_CL': 40.0, 'TIP_LOB': 0.3333, 'TIP_R': 0.0, 'LOFT': 0, 'FACE': 0, 'FACE_ORB': [10.0, -3.5], 'PRESET': 'Warden'}
FINAL = dict(DEFAULTS, HEAD=True, GRADE_TOP=0.47, MID_D=8.0, MID_TAN=1.0, EYE_DEEP=3.5, TILT=7.0, SCOOP=0.0, LID_K=[1.174, 1.235])
LOFT = {'radix': 1.2, 'supratip': 1.5, 'scoop': 0.0, 'kbreak': 1.5, 'ksupra': 3.0, 'w1': [3.8, 4.2], 'w3': [5.8, 6.8],
        'colw': 3.0, 'show': 3.0, 'foot': 1.0, 'tipw': 0, 'fab': 2.0, 'ala': [3.6, 9.5, 4.6], 'alau': 5.6, 'alaf': 0.55,
        'kala': 1.5, 'kparts': 2.5, 'kface': 2.5, 'radfade': 6.0, 'colgap': 0.8, 'wall': 1.8, 'nback': 2.0, 'nwall': 2.5,
        'nlen': 10.8, 'nwid': 6.0, 'naxis': 25.0, 'nup': 4.5, 'hfk': 0.8, 'sidefall': 3.0, 'kbase': 1.0,
        'npatch': 0, 'wingp': 0.5, 'alaout': 0.0, 'fabface': 0, 'alawo': 0, 'lower': 0}
MARK = '/* sculpt study (apply-sculpt-study.py) */'
SK = '(P.sculpt || 0)'      # the preset's own switch: 1 in the Warden, 0 (no change) in every other face


def patch(src, P):
    """Rebuild every sculpt-study line from the original text, then lay them in with P's values."""
    src = '\n'.join(l for l in src.split('\n') if MARK not in l or 'var C = [0, ySn' in l or '/*sculpt' in l)
    src = re.sub(re.escape(MARK) + r' var C = \[0, ySn \+ \(9 \+ \(P\.sculpt \|\| 0\) \* -?[0-9.]+\) \* mm', 'var C = [0, ySn + 9 * mm', src)
    src = re.sub(r'\+ \(4\.2 \+ \(P\.sculpt \|\| 0\) \* -?[0-9.]+\) \* mm \* Math.sin\(Math.PI \* tc\) \* Math.pow\(tc, 1.5\) /\*sculpt scoop\*/', '+ 4.2 * mm * Math.sin(Math.PI * tc) * Math.pow(tc, 1.5)', src)
    src = re.sub(r', sculpt: 1 /\*sculpt\*/', '', src)
    src = src.replace('  var NOSE = P.noseMesh && !(P.sculpt && HEADT.nose) ? buildNose(pos) : null; /*sculpt nose*/', '  var NOSE = P.noseMesh ? buildNose(pos) : null;')
    src = re.sub(r'      if \(P\.sculpt\) \{ HEADT\.jj = j; HEADT\.ii = i; \} headPoint\(z, THS\[i\]\);.*?/\*sculpt grid\*/', '      headPoint(z, THS[i]);', src)
    src = src.replace(' + (HP ? HP.T.length : 0)), q = 0; /*sculpt hp*/', '), q = 0;')
    src = src.replace('bz0 - (SCULPT_CARVE ? 0 : dzL) /*sculpt carve box*/', 'bz0 - dzL')
    # the brows ride on the eyes (John 2026-12-08: "eyebrows also need to move with the eyes"). The brow table (BROWT) was
    # traced on the sculpt with its eyes at lift 0.183 and tilt 0.0975, and the brows were then placed in the head's frame,
    # so a face's eye height and tilt left them where they were. Now the brow moves with the eye's centre (the change of
    # lift, as the iris does: icz = P.lift - ...) and turns with the corner line about the eye's centre (the change of tilt
    # times u RX). Every face keeps the base's brow-to-eye gap (sculpt: 0.75 mm over the rim at the head, 3 mm at the apex)
    BR0 = "  return [zc - EYE_LIFT - u * RX * P.tilt, r];\n}"
    BR1 = "  return [zc - EYE_LIFT - u * RX * P.tilt + (P.sculpt ? (P.lift - 0.183) + u * RX * (P.tilt - 0.0975) : 0) /*sculpt brow follow*/, r];\n}"
    src = src.replace(BR1, BR0)
    # the waterline's paint held to the wet back strip of the lid margin (John 2026-12-08: "the flesh part is too big"). It was
    # laid on any skin more than 0.03 inside the opening line, with no far limit: right on the creator's carved lids, whose
    # skin stops 0.05 in, but on the sculpt the lids' lining shows beside the ball at the inner corner and all of it was
    # painted wet pink (Ranger: 24 mm2 of pink at the corner, 13 of it this paint). The margin is 2 mm thick (Entokey) and
    # its wet part is the back strip behind the gland openings, taken here as 1 mm (0.075 of the half width, EXPERIMENTAL)
    WL0 = "WASH.wl = sd > 0 ? sm(WASH.up ? 0.022 : 0.014, WASH.up ? 0.04 : 0.03, sd) * cf : 0;"
    WL1 = WL0 + " WASH.wl *= sm(0.075, 0.045, sd); /*sculpt waterline*/"
    src = src.replace(WL1, WL0)
    assert src.count(WL0) == 1, 'waterline anchor'
    src = src.replace(WL0, WL1)
    # the lower lid's depth and low point as settings (John 2026-12-08, on the Reference face: "bottom lid needs to curve up
    # more"). Traced on his photo, from the line joining the corners: the upper lid rises 0.30 of the eye's length and the
    # lower dips only 0.063, lowest just medial of centre (u -0.05), so it lies close to the corner line and sweeps up to
    # the outer corner. The creator's fixed split was 0.62 to 0.32 of the opening, lowest at u 0.30 (temporal).
    for o_, n_ in (("var key = [top, P.open, P.peakPos, P.innerAngle, P.innerRun, P.archFull, P.outerAngle].join(',');",
                    "var key = [top, P.open, P.peakPos, P.innerAngle, P.innerRun, P.archFull, P.outerAngle, P.lidTop, P.lidLow, P.lowShift, P.lowFull, P.lowInner].join(','); /*sculpt lid split*/"),
                   ("var ai = (top ? P.innerAngle : P.innerAngle * 0.26) * Math.PI / 180;",
                    "var ai = (top ? P.innerAngle : (P.lowInner || P.innerAngle * 0.26)) * Math.PI / 180; /*sculpt lid split*/"),
                   ("var pf = top ? P.archFull : P.archFull * 0.96,",
                    "var pf = top ? P.archFull : (P.lowFull || P.archFull * 0.96), /*sculpt lid split*/"),
                   ("var pu = top ? P.peakPos : -P.peakPos * 1.67, ph = (top ? 0.62 : 0.32) * P.open;",
                    "var pu = top ? P.peakPos : -P.peakPos * 1.67 + (P.lowShift || 0), ph = (top ? (P.lidTop || 0.62) : (P.lidLow || 0.32)) * P.open; /*sculpt lid split*/")):
        src = src.replace(n_, o_)
        # an older bake of this line (fewer settings) is put back to the creator's own first
        src = re.sub(re.escape(o_.split(' = ')[0] + ' = ') + r'[^\n]*?/\*sculpt lid split\*/', lambda m_: o_, src)
        assert src.count(o_) == 1, 'lid split anchor'
        src = src.replace(o_, n_)
    src = re.sub(r'sm\([0-9.]+, 0\.375, z\)\) / dens; /\*sculpt grade\*/', 'sm(0.39, 0.375, z)) / dens;', src)

    def put(anchor, text, before=False, name=''):
        nonlocal src
        assert src.count(anchor) == 1, name + ' anchor'
        src = src.replace(anchor, text + anchor if before else anchor + text)

    # the switch: a mesh setting, 0 by default, 1 in the preset
    put("var P = JSON.parse(JSON.stringify(DEFAULTS));\n", "%s Object.assign(DEFAULTS, { sculpt: 0 });      // (the sculpt study's nose and eyes: apply-sculpt-study.py; 1 in the %s preset)\n" % (MARK, P['PRESET']), before=True, name='defaults')
    put("function gauss(x, z, x0, z0, sx, sz, amp)", "%s MESH_KEYS.push('sculpt');\n" % MARK, before=True, name='mesh keys')
    put("var P = JSON.parse(JSON.stringify(DEFAULTS));\n", "%s Object.assign(DEFAULTS, { lidTop: 0.62, lidLow: 0.32, lowShift: 0, lowFull: 0, lowInner: 0, medial: 0, eyeScale: 0, carWidth: 0 });      // (the lids' split of the opening, the lower lid's low point and its fullness: 0.62 0.32 0 0 is the creator's own)\n" % MARK, before=True, name='lid split defaults')
    put("function gauss(x, z, x0, z0, sx, sz, amp)", "%s MESH_KEYS.push('lidTop', 'lidLow', 'lowShift', 'lowFull', 'lowInner', 'medial', 'eyeScale', 'carWidth');\n" % MARK, before=True, name='lid split keys')
    put("function applyFace(nm) {\n", "%s FACE_KEYS.push('sculpt');      // (back to 0 in a face that leaves it out)\n" % MARK, before=True, name='face keys')
    # a new face built from John's second reference photo (2026-12-08: "build a new face from this reference, begin with
    # the eyes"). Starts as the Warden's head; the eyes from the photo's ratios, pupils as the unit: eye height over length
    # 0.38 (ours 0.28 at open 0.64), corner tilt 7.8 degrees after the head's 2.1 degree roll is taken out (Hanada's white
    # mean is 4.6, so hers are upturned; Sorceress's tilt 0.13 measures 7.4), pupil spacing over face width 0.48 (ours
    # 0.50). EXPERIMENTAL: open, tilt and spacing are set from the ratios and checked on the render, not from a table.
    # medial 0.29 (John 2026-12-09, "Get the ratio of eyeball to caruncle correct"): his photo puts the inner corner 0.23 pupil
    # spacings from the pupil (13.5 mm at 59.4), as the intercanthal 32.9 mm does; at the creator's 0.25 it sat 16.5 mm out
    # on the built head. 0.29 puts it at 14.1 mm.
    # eyeScale 1.17, medial 0.26, carWidth 0.5 (John 2026-12-09, "Photo's size, all scaled together"): the iris 13.7 mm, the
    # photo's 0.50 of the opening's 2.15 iris widths, and the ball, cornea, corners and lids scaled with it from one eye scale;
    # medial 0.26 puts the inner corner 0.96 iris widths from the pupil (photo 0.97). At that size the warp stretched the
    # caruncle and fold 1.4 times sideways and the fold's edge ran 0.5 mm onto the iris; carWidth keeps the caruncle's first
    # 3.5 mm (photo: the nub 0.13 of the opening) and halves the rest, so the fold, about 2 mm (its cul-de-sac 2 mm deep,
    # Snell and Lemp via entokey 'Conjunctiva'), ends 1 to 2.5 mm from the iris on the white.
    REF = P.get('REFERENCE_FACE', {'eyeSpacing': 0.139, 'medial': 0.26, 'eyeScale': 1.17, 'carWidth': 0.5, 'tilt': 0.135, 'open': 0.95, 'lowInner': 30, 'innerRun': 0.02, 'lift': 0.11, 'lidTab': '', 'ramp': 'reference', 'irisSize': 0.35,
                                   'shadow': '#c46f7c', 'lower': 0.8, 'lashLen': 1.2,
                                   'lipUpper': 1.0, 'lipLower': 1.0, 'lipstickAmt': 0, 'shadowStrength': 0.5, 'liner': 0.8, 'wing': 0.3, 'contour': 0, 'blush': 0.15,
                                   'freckles': 1.4, 'browThick': 0.9, 'browArch': 0.8, 'browHeight': -0.05, 'browLen': 1.1})
    if REF:
        put("var FACE_KEYS = MESH_KEYS.concat(", "%s FACES.Reference = Object.assign({}, FACES.Warden, %s);      // (a face from John's reference photo)\n" % (MARK, json.dumps(REF)) + "%s IRIS_RAMPS.reference = [[40, 36, 24], [70, 66, 40], [100, 94, 56], [134, 120, 72], [168, 148, 94]];      // (hazel: an olive rim, amber toward the pupil)\n" % MARK, before=True, name="reference face")
    tab = "lidTab: '%s'," % P['PRESET']
    put(tab, " sculpt: 1 /*sculpt*/,", name='preset')
    # 7. the mesh's ring spacing graded over the cheek (every face: the mesh is shared)
    r = 'sm(0.39, 0.375, z)) / dens;'
    assert src.count(r) == 1, 'ring grade anchor'
    src = src.replace(r, 'sm(%.3f, 0.375, z)) / dens; /*sculpt grade*/' % P['GRADE_TOP'])
    # 8. the tip rebuilt in profile: a dome on an infratip lobule, on a columella
    if P['TIP']:
        put("  zPrn = nSmin(zPrn, zSn + rT + 2.0 * mm + 0.11 * aH0 * (Tp - rT) / clamp(Tp - rEnv, 0.55 * Tp, 0.75 * Tp), 1.0 * mm);\n",
            "  %s var TIPP = null, scT = NL.scale || 1, tcl = Math.tan(%.3f * Math.PI / 180); if (P.sculpt) { var aT = (1 - %.4f) * tcl + %.4f * Math.tan(%.3f * Math.PI / 180), qa = 1 + aT * aT, qb = 2 * mm * aT, qc = mm * mm - Math.pow(%.3f * mm, 2), Tq = (-qb + Math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa); Tp = Tq / scT; zPrn = zSn + 1.0 * mm + Tq * aT; yPrn = ySn - Tp; domeY = yPrn + rT; }      // (the tip's protrusion sn-prn and its height from the columella and the lobule's slopes, as the face shows them)\n"
            % (MARK, P['TIP_COL'], P['TIP_LOB'], P['TIP_LOB'], P['TIP_COL'] + P['TIP_CL'], P['TIP_SNPRN']), name='tip protrusion')
        put("  var fBr = vBr, uBr = W4.off * mm + fBr * tanB;\n",
            "  %s if (P.sculpt) { tanB = scT * tcl; var tR = %s, tA = %.3f * Math.PI / 180, tcf = Tp * scT - tR, tcu = zPrn - zSn, tTf = tcf + tR * Math.sin(tA), tTu = tcu - tR * Math.cos(tA), tt = (tTu - W4.off * mm - tTf * tcl) / (Math.sin(tA) - Math.cos(tA) * tcl); TIPP = { R: tR, a: tA, cf: tcf, cu: tcu, Tu: tTu, fBk: tTf - tt * Math.cos(tA), uBk: tTu - tt * Math.sin(tA), sc: scT }; fBr = TIPP.fBk / scT; uBr = W4.off * mm + fBr * tanB; }      // (the dome, the lobule's line tangent to it, and the break where that line meets the columella)\n"
            % (MARK, ('%.3f * mm' % P['TIP_R']) if P['TIP_R'] else 'rEnv', P['TIP_COL'] + P['TIP_CL']), name='tip profile')
        put("    var q = clamp((hP - u) / Math.max(1e-6, hP - uBr), 0, 1.6), fF = Tp - (Tp - fBr) * Math.pow(q, W4.pf);\n",
            "    %s if (TIPP) { var tdu = u - TIPP.cu; fF = (u <= TIPP.uBk ? TIPP.fBk : u < TIPP.Tu ? TIPP.fBk + (u - TIPP.uBk) / Math.tan(TIPP.a) : TIPP.cf + Math.sqrt(Math.max(0, TIPP.R * TIPP.R - tdu * tdu))) / TIPP.sc; }      // (the lobule's front in profile: the columella's break, the lobule, the dome)\n"
            % MARK, name='tip front')
        put("    dL = -nSmin(-dL, -(u - (hP + W4.top * rEnv)), 3 * mm);\n",
            "    %s if (TIPP) dL = -nSmin(-(-nSmin(-eS, -eF, W4.kball * rEnv)), -eB, W4.kbase * mm), dL = -nSmin(-dL, -(u - (hP + TIPP.R)), 3 * mm);      // (the lower wedge capped at the dome's top, not just over the tip, so the dome rounds the tip in profile)\n"
            % MARK, before=False, name='tip cap')
        put("    var w = (tc < 0.5 ? lerp(NL.ridge[1], NL.ridge[0], sm(0.5, 1, tc))",
            "    %s if (TIPP && t < 0) yl = ySup;      // (the bridge stops at the supratip: run on below it, its line came out past the dome and made the tip a wedge's corner)\n" % MARK,
            before=True, name='bridge end')
    # 9. the whole nose as a loft (nose-loft/loft.js), on the tip of step 8
    if P['LOFT'] and P['TIP']:
        import os, json as _j
        js = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nose-loft', 'loft.js')).read().rstrip('\n').split('\n')
        lp = dict(LOFT); lp.update(P.get('LOFT_P', {}))
        put("function noseSolid(zSn, zN, ySn, yN, faceY) {\n", "%s var LOFT = %s;\n" % (MARK, _j.dumps(lp)), before=True, name='loft params')
        put("  S.D = D; S.parts = partsS; S.nR = nR;\n", ''.join('%s %s\n' % (MARK, l) for l in js), before=True, name='loft')
    # 10. the midface fitted to the sculpt's (face-structure/warden-midface.json, midface_fit.py): her plain face, nose and lips
    # masked out and filled on both heads, laid onto the sculpt's warped into her landmark frame
    if P.get('MIDFACE'):
        import os, json as _j
        mf = P['MIDFACE'] if isinstance(P['MIDFACE'], str) else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face-structure', 'warden-midface.json')
        T = _j.load(open(mf)); s_ = T['mm_per_unit']; snU = T.get('snU', 2.643883)
        flat = [v for row in T['d'] for v in row]
        put("function faceRelief(x, z) {\n", "%s var MIDFACE = { x0: %g, z0: %g, g: %g, nx: %d, nz: %d, s: %.5f, snU: %.6f, d: new Float32Array(%s) };\n%s function midfaceD(x, z) { var M = MIDFACE, fx = (Math.abs(x) * HH * M.s - M.x0) / M.g, fz = (z * HH - M.snU) * M.s; fz = (fz - M.z0) / M.g; if (fx < 0 || fz < 0 || fx > M.nx - 1.001 || fz > M.nz - 1.001) return 0; var i = Math.floor(fx), j = Math.floor(fz), tx = fx - i, tz = fz - j, o = j * M.nx + i, D = M.d; return (D[o] * (1 - tx) * (1 - tz) + D[o + 1] * tx * (1 - tz) + D[o + M.nx] * (1 - tx) * tz + D[o + M.nx + 1] * tx * tz) / (HH * M.s); }\n"
            % (MARK, T['x0'], T['z0'], T['g'], T['nx'], T['nz'], s_, snU, _j.dumps(flat, separators=(',', ':')), MARK), before=True, name='midface table')
        put("function faceRelief(x, z) {\n", "  %s var zRaw = z;\n" % MARK, name='midface zraw')
        put("  if (P.sex) d += P.sex * maleRelief(x, z);\n  return d;\n", "  %s if (P.sculpt) d += (P.sculpt || 0) * midfaceD(x, zRaw);      // (the midface laid onto the sculpt's, in mm forward)\n" % MARK, before=True, name='midface term')
    # 11. the face rebuilt from scratch (face-structure/warden-face.json, build_table.py): the plain face from brow to chin as
    # one absolute surface in the frame of her eyes, laid in place of faceRelief's bumps. The base head's grid moves along
    # its normals onto that surface; the lips' relief (mouthRelief) rides on it; outside it the head is the base head.
    if P.get('FACE'):
        import os, json as _j
        ff = P['FACE'] if isinstance(P['FACE'], str) else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face-structure', 'warden-face.json')
        T = _j.load(open(ff))
        flat = [v for row in T['y'] for v in row]; wflat = [v for row in T['w'] for v in row]
        put("function headPoint(z, th) {\n",
            "%s var FACEB = { x0: %g, z0: %g, g: %g, nx: %d, nz: %d, zsn: 0, y: new Float32Array(%s), w: new Float32Array(%s) };\n"
            "%s function faceBAt(A, x, z) { var M = FACEB; if (!M.zsn) M.zsn = warpInv(0.345); var fx = (Math.abs(x) * 219 - M.x0) / M.g, fz = ((z - M.zsn) * 219 - M.z0) / M.g; fx = clamp(fx, 0, M.nx - 1.001); fz = clamp(fz, 0, M.nz - 1.001); var i = Math.floor(fx), j = Math.floor(fz), tx = fx - i, tz = fz - j, o = j * M.nx + i; return A[o] * (1 - tx) * (1 - tz) + A[o + 1] * tx * (1 - tz) + A[o + M.nx] * (1 - tx) * tz + A[o + M.nx + 1] * tx * tz; }\n"
            "%s function faceBD(x, y, z, nx, ny, nz, f) { function g(d) { return -(y + ny * d) * 219 - faceBAt(FACEB.y, x + nx * d, z + nz * d); } var d0 = 0, g0 = g(0), d1 = -g0 / (219 * Math.max(f, 0.25)), g1, k; for (k = 0; k < 8; k++) { g1 = g(d1); var den = g1 - g0; if (Math.abs(den) < 1e-6) break; var d2 = clamp(d1 - g1 * (d1 - d0) / den, d1 - 6 / 219, d1 + 6 / 219); d0 = d1; g0 = g1; d1 = d2; } return clamp(d1, -30 / 219, 25 / 219); }      // (how far along the normal the face's surface lies: secant steps)\n"
            % (MARK, T['x0'], T['z0'], T['g'], T['nx'], T['nz'], _j.dumps(flat, separators=(',', ':')), _j.dumps(wflat, separators=(',', ':')), MARK, MARK), before=True, name='face table')
        put("  var d = (f > 0 && u > 0 ? faceRelief(x, z) * f * u * u * (3 - 2 * u) : 0) + jawRelief(y, z);\n",
            "  %s if (P.sculpt && f > 0.2 && z > 0.01 && z < 0.72) { var wF = sm(0.2, 0.5, f), tw = faceBAt(FACEB.w, x, z), uu = u * u * (3 - 2 * u); d = wF * (faceBD(x, y, z, nx, ny, nz, f) + tw * mouthRelief(x / P.mouthWidth, FACE_WARP(z)) * f * uu) + (1 - wF * tw) * jawRelief(y, z); } else if (P.sculpt) d = jawRelief(y, z);      // (the rebuilt face: the grid laid on its surface, the lips on top; the old relief is not used)\n"
            % MARK, name='face term')
        put("  var L = Object.assign({}, ORBIT_LIFE, o.life || {}), scale = o.scale || 1, tilt = o.tilt === undefined ? 0.092 : o.tilt;\n",
            "  %s if (P.sculpt) { L.brow_ahead = %.3f; L.cheek_behind = %.3f; }      // (the cornea 10 mm behind the brow's soft tissue and 3 mm ahead of the infraorbital rim's: Plastic Surgery Key, Infraorbital rim)\n" % (MARK, P['FACE_ORB'][0], P['FACE_ORB'][1]), name='orbit norms')
    # 12. the standard sculpt retopologized (face-structure/warden-head.json, scripts/retopo.py): the whole head, skull, jaw and
    # neck, as the creator's own ring grid moved along its normals onto the sculpt (its nose, lips and eye openings filled, so
    # the creator lays its own on it), and the ears as the creator's ear layout laid on the sculpt's ears.
    if P.get('HEAD'):
        import os, json as _j
        hf = P['HEAD'] if isinstance(P['HEAD'], str) else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face-structure', 'warden-head-canthus.json' if P.get('CANTHUS', 0) else 'warden-head.json')      # (CANTHUS: the sculpt's inner eye corner re-cut, canthus.py; EXPERIMENTAL, off)
        T = _j.load(open(hf))
        ears = ','.join("{ side: %d, NT: %d, NC: %d, P: '%s', FL: '%s', SH: '%s' }" % (e['side'], e['NT'], e['NC'], e['P'], e['FL'], e['SH']) for e in T['ears'])
        put("function headPoint(z, th) {\n",
            "%s var HEADT = { jj: -1, ii: 0, dge: %s, sv: %s, dg: '%s', gnr: %d, gns: %d, patch: %s, full: %d, eyes: %s, nose: %d, z0: %r, z1: %r, nz: %d, na: %d, dq: %r, d: '%s', lw: '%s', ears: [%s] };\n"
            "%s (function () { function u8(b) { var s = atob(b), a = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; } var H = HEADT, q = new Int16Array(u8(H.d).buffer), d = new Float32Array(q.length); for (var i = 0; i < q.length; i++) d[i] = q[i] * H.dq / 219; H.d = d; var l = u8(H.lw), lw = new Float32Array(l.length); for (i = 0; i < l.length; i++) lw[i] = l[i] / 255; H.lw = lw; H.DGE = null; if (H.dge) { var gi = new Int32Array(u8(H.dge.i).buffer), gq = new Int16Array(u8(H.dge.v).buffer); H.DGE = {}; for (var k3 = 0; k3 < gi.length; k3++) H.DGE[gi[k3]] = gq[k3] * H.dq / 219; } H.SV = null; if (H.sv) { var si = new Int32Array(u8(H.sv.i).buffer), sq = new Int16Array(u8(H.sv.v).buffer); H.SV = {}; for (var k2 = 0; k2 < si.length; k2++) H.SV[si[k2]] = [sq[k2 * 3] * H.dq / 219, sq[k2 * 3 + 1] * H.dq / 219, sq[k2 * 3 + 2] * H.dq / 219]; } if (H.dg) { var qg = new Int16Array(u8(H.dg).buffer); H.dg = new Float32Array(qg.length); for (i = 0; i < qg.length; i++) H.dg[i] = qg[i] * H.dq / 219; } if (H.patch) H.patch = { th: new Float32Array(u8(H.patch.th).buffer), cells: u8(H.patch.cells), tl: H.patch.tl ? u8(H.patch.tl) : null, P: new Float32Array(u8(H.patch.P).buffer), T: new Int32Array(u8(H.patch.T).buffer) }; H.ears = H.ears.map(function (e) { var f = u8(e.FL), sh = u8(e.SH), FL = new Float32Array(f.length), SH = new Float32Array(sh.length); for (var k = 0; k < f.length; k++) { FL[k] = f[k] / 255; SH[k] = sh[k] / 255; } return { side: e.side, NT: e.NT, NC: e.NC, P: new Float32Array(u8(e.P).buffer), FL: FL, SH: SH }; }); })();\n"
            "%s function headTAt(A, z, th) { var H = HEADT, fz = clamp((z - H.z0) / (H.z1 - H.z0) * (H.nz - 1), 0, H.nz - 1.001), t = th / (2 * Math.PI) + 0.5; t -= Math.floor(t); var fa = t * H.na, j = Math.floor(fz), i = Math.floor(fa) %% H.na, i1 = (i + 1) %% H.na, tz = fz - j, ta = fa - Math.floor(fa), o = j * H.na; return (A[o + i] * (1 - ta) + A[o + i1] * ta) * (1 - tz) + (A[o + H.na + i] * (1 - ta) + A[o + H.na + i1] * ta) * tz; }\n"
            % (MARK, ("{ i: '%s', v: '%s' }" % (T['dge']['i'], T['dge']['v'])) if T.get('dge') else 'null', ("{ i: '%s', v: '%s' }" % (T['sv']['i'], T['sv']['v'])) if T.get('sv') else 'null', T.get('dg', ''), T.get('grid', [0, 0])[0], T.get('grid', [0, 0])[1], ("{ th: '%s', cells: '%s', tl: '%s', P: '%s', T: '%s' }" % (T['patch']['th'], T['patch']['cells'], T['patch'].get('tl', ''), T['patch']['P'], T['patch']['T'])) if T.get('patch') else 'null', T.get('full', 0), _j.dumps(T.get('eyes', {})), T.get('nose', 0), T['z0'], T['z1'], T['nz'], T['na'], T['dq'], T['d'], T['lw'], ears, MARK, MARK), before=True, name='head table')
        put("  var d = (f > 0 && u > 0 ? faceRelief(x, z) * f * u * u * (3 - 2 * u) : 0) + jawRelief(y, z);\n",
            "  %s if (P.sculpt) { var uu = u * u * (3 - 2 * u), lwt = headTAt(HEADT.lw, z, th); d = (HEADT.jj >= 0 && HEADT.dg && HEADT.gnr === NR && HEADT.gns === NS ? (SCULPT_CARVE && HEADT.DGE[HEADT.jj * NS + HEADT.ii] !== undefined ? HEADT.DGE[HEADT.jj * NS + HEADT.ii] : HEADT.dg[HEADT.jj * NS + HEADT.ii]) : headTAt(HEADT.d, z, th)) + (lwt > 0 && f > 0 ? lwt * mouthRelief(x / P.mouthWidth, FACE_WARP(z)) * f * uu : 0); }      // (the retopologized sculpt: the grid moved onto it, the creator's lips on top; the old relief and jaw are not used)\n"
            % MARK, name='head term')
        # 13. the sculpt as the base of every face (John 2026-12-08, "Base for every face"): the sliders act as changes from it.
        # Every face's mesh is the sculpt plus (the plain creator head for that face's sliders - the plain head for the base's
        # sliders), vertex by vertex on the shared grid (a delta transfer, as shape keys are relative to their basis), so at the
        # base's values the sculpt comes back exactly and each slider moves it as it moved the old head. The sculpt's own nose
        # and eye pieces take the change of their four nearest grid points. The base's values are the Warden's, now the
        # creator's defaults; every other face keeps the values it had, written out in full, so it keeps its own look.
        EO_ = _j.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face-structure', 'warden-eye-opening-canthus.json' if P.get('CANTHUS', 0) else 'warden-eye-opening.json')))
        if P.get('BASE', 1):
            put("function headPoint(z, th) {\n",
                "%s var SCULPT_SD = null, SCULPT_CARVE = false, SCULPT_EYEK = ['eyeSpacing', 'medial', 'eyeScale', 'carWidth', 'lidTop', 'lidLow', 'lowShift', 'lowFull', 'lowInner', 'open', 'tilt', 'peakPos', 'innerAngle', 'innerRun', 'archFull', 'outerAngle', 'lidTab', 'lift', 'sockets', 'browRidge'], SCULPT_PG = {}, SCULPT_SKIP = ['sculpt', 'socket', 'mouthLoops', 'noseMesh', 'jawShade0', 'jawShadeRange', 'jawShadeAmt'];\n"
                "%s var SCULPT_EO = %s;      // (the base's own lid line on the sculpt: face-structure/warden-eye-opening.json, scripts/eye_opening.py)\n"
                "%s function sculptEyeFrame() { var Pk = P, Q = Object.assign({}, P), f0 = function () { return 0; }, sp = function () { var px = P.eyeSpacing * HH; return orbitSpec(HH, 2 * px, 0.525 * HH + EYE_LIFT + P.lift, f0, lidCurve(true).slice(), lidCurve(false).slice(), { tilt: P.tilt, almond: { liftRatio: P.lift / RX } }); }; sculptShapeKeys().forEach(function (k) { Q[k] = DEFAULTS[k]; }); var S0, S1; try { P = Q; S0 = sp(); P = Pk; S1 = sp(); } finally { P = Pk; } var EO = SCULPT_EO, F = { S0: S0, S1: S1, EO: EO }; F.MA0 = (EO.xl - EO.xm) / 2; F.MC0 = (EO.xl + EO.xm) / 2; F.MZ0 = (EO.zl + EO.zm) / 2; F.MT0 = (EO.zl - EO.zm) / (2 * F.MA0); F.MK = F.MA0 / S0.a; F.MA1 = F.MA0 * S1.a / S0.a; F.MC1 = F.MC0 + F.MK * (S1.xc - S0.xc); F.MZ1 = F.MZ0 + F.MK * ((S1.tilt * S1.xc - S1.lift) - (S0.tilt * S0.xc - S0.lift)); F.MT1 = F.MT0 + S1.tilt - S0.tilt; return F; }      // (the eye's opening as a blend shape of the base's: the base's measured lid line (half-width MA0, centre MC0 and height MZ0 from the globe's centre, tilt MT0) and this face's, the creator's change of width as a ratio, its changes of centre, corner line and lid heights scaled to the base's size (MK, the measured half-width over the creator's) and its change of tilt added)\n"
                "%s function sculptShapeKeys() { return MESH_KEYS.filter(function (k) { return SCULPT_SKIP.indexOf(k) < 0; }); }\n"
                "%s function sculptPlainGrid(Q) { var key = JSON.stringify(MESH_KEYS.map(function (k) { return Q[k]; })); if (SCULPT_PG[key]) return SCULPT_PG[key]; var P_ = P, n = NR * NS, pos = new Float32Array(n * 3), eyes; P = Object.assign({}, Q, { sculpt: 0 }); try { buildFrontGrid(); eyes = eyeCentres(); for (var j = 0; j < NR; j++) for (var i = 0; i < NS; i++) { headPoint(ZS[j], THS[i]); var x = OUT[0] * HH, y = OUT[1] * HH, zz = OUT[2] * HH, k = j * NS + i; if (y < 0 && OUT[3] > 0.05 && !P.socket) y -= eyeReliefAt(x, zz, eyes); pos[k * 3] = x; pos[k * 3 + 1] = zz; pos[k * 3 + 2] = -y; } if (P.noseMesh) buildNose(pos); } finally { P = P_; buildFrontGrid(); } var r = { pos: pos, eyes: eyes }, ks = Object.keys(SCULPT_PG); if (ks.length > 3) delete SCULPT_PG[ks[0]]; SCULPT_PG[key] = r; return r; }      // (the plain creator head on the shared grid, for the sliders of Q)\n"
                "%s function sculptDelta() { var K = sculptShapeKeys(); if (K.every(function (k) { return P[k] === DEFAULTS[k]; })) return null; var Q0 = Object.assign({}, P); K.forEach(function (k) { Q0[k] = DEFAULTS[k]; }); var PA = Object.assign({}, P, { sockets: DEFAULTS.sockets }), A = sculptPlainGrid(PA), B = sculptPlainGrid(Q0),      /* (the old head's socket depth left out of the change: on the sculpt the skin round the eye goes with the globe, and the old relief (Ranger 0.8 against the base's 1.35) pushed that skin 5.5 mm forward while the globe, set from brow and cheek, went 1.8 mm back) */  d = new Float32Array(A.pos.length); for (var k = 0; k < d.length; k++) d[k] = A.pos[k] - B.pos[k]; var sg = 2.5, R = 7, ker = [], ks = 0; for (var q = -R; q <= R; q++) { ker.push(Math.exp(-q * q / (2 * sg * sg))); ks += ker[q + R]; } ker = ker.map(function (v) { return v / ks; }); var tmp = new Float32Array(d.length); for (var j = 0; j < NR; j++) for (var i = 0; i < NS; i++) for (var c = 0; c < 3; c++) { var acc = 0; for (q = -R; q <= R; q++) acc += ker[q + R] * d[(j * NS + (i + q + NS) %% NS) * 3 + c]; tmp[(j * NS + i) * 3 + c] = acc; } for (j = 0; j < NR; j++) for (i = 0; i < NS; i++) for (c = 0; c < 3; c++) { acc = 0; for (q = -R; q <= R; q++) acc += ker[q + R] * tmp[(Math.min(NR - 1, Math.max(0, j + q)) * NS + i) * 3 + c]; d[(j * NS + i) * 3 + c] = acc; }      /* (smoothed over 2.5 grid cells, about 4 mm: the sliders carry the proportions, the sculpt the detail; unsmoothed, the old nose's block edge and the old lips' parting printed onto the sculpt as ridges) */ var ea = A.eyes[1], eb = B.eyes[1]; var fy = function (G) { return function (x, z) { var p = G.pos, best = 1e9, y = 0; for (var k = 0; k < NR * NS; k++) { if (p[k * 3 + 2] <= 0) continue; var dx = p[k * 3] - x, dz = p[k * 3 + 1] - z, dd = dx * dx + dz * dz; if (dd < best) { best = dd; y = -p[k * 3 + 2]; } } return y; }; }, spec = function (Q, G) { var P_ = P; P = Q; try { var px = P.eyeSpacing * HH; return orbitSpec(HH, 2 * px, 0.525 * HH + EYE_LIFT + P.lift, fy(G), lidCurve(true).slice(), lidCurve(false).slice(), { tilt: P.tilt, almond: { liftRatio: P.lift / RX } }); } finally { P = P_; } }, sa = spec(PA, A), sb = spec(Q0, B);      /* (the globe's move, as the creator itself sets a globe: from the plain head's brow and cheek over and under the pupil (orbitSpec), for this face's head and the base's. Taken from the plain heads' flat eye points instead, the Ranger's globe came 5 mm forward with the skin of its shallower orbit and stood out of the lids) */ return { d: d, ex: sa.cx - sb.cx, ez: sa.cz - sb.cz, ey: sa.cy - sb.cy, eA: ea, eB: eb }; } if (typeof window !== 'undefined') window.__sculpt = { delta: sculptDelta, plain: sculptPlainGrid, H: HEADT, ev: function (c) { return eval(c); } };      // (this face's sliders against the base's: what each grid point moves)\n"
                % (MARK, MARK, _j.dumps({k: EO_[k] for k in ('xm', 'xl', 'zm', 'zl', 'top', 'bot', 'up', 'lo')}), MARK, MARK, MARK, MARK), before=True, name='sculpt delta')
        if P.get('BASE', 1):
            put("  var eyes = eyeCentres();\n",
                "  %s SCULPT_CARVE = !!(%d && P.sculpt && HEADT.full && HEADT.DGE && P.socket && SCULPT_EYEK.some(function (k) { return JSON.stringify(P[k]) !== JSON.stringify(DEFAULTS[k]); })); var P_keep = P; if (P.sculpt && HEADT.full) { P = Object.assign({}, P); sculptShapeKeys().forEach(function (k) { P[k] = DEFAULTS[k]; }); }      // (the sculpt's grid laid from the base's own head: the old head's sliders would move it a second time)\n" % (MARK, 1 if P.get('CARVE', 0) else 0),
                name='sculpt grid base')
            put("  // the sockets: each eye's block of the grid re-laid as concentric loops", "  %s P = P_keep;\n" % MARK, before=True, name='sculpt grid base end')
        if P.get('BASE', 1):
            put("var FACE_NOTES = ",
                "%s (function () { var K = sculptShapeKeys(), W = Object.assign({}, DEFAULTS, FACES.%s), OLD = {}; K.forEach(function (k) { OLD[k] = DEFAULTS[k]; }); Object.keys(FACES).forEach(function (f) { K.forEach(function (k) { if (!(k in FACES[f])) FACES[f][k] = OLD[k]; }); }); K.forEach(function (k) { DEFAULTS[k] = W[k]; P[k] = W[k]; }); DEFAULTS.sculpt = 1; P.sculpt = 1; var FX = %s; Object.keys(FX).forEach(function (k) { FACES.%s[k] = FX[k]; P[k] = FX[k]; }); })();      // (the sculpt is every face's base: the defaults are the base's values, every other face's values written out in full so it keeps its look. FX: what the preset's own face changes on the base, as shape keys like any other face. The Warden's jaw runs in to the chin more than the sculpt's, chinTaper 0 against -0.2: the sculpt held its width 25 mm below the mouth, 82.4 mm wide midway from mouth to chin against the Ranger's 78.3, which made the cheek read long. 0.15 matched the Ranger there but left the chin 61.2 mm wide, sharper than the Ranger's 63.2 (John 2026-12-08: less sharp); at 0 it is 80.3 and 62.8. Since then the taper is off again and the fix is her eye height: lift 0.11, the Ranger's and every other face's, against the sculpt's 0.183, which set her eyes 1.9 mm higher over the same mouth and made the cheek under them read long (John 2026-12-08: the Ranger looks more balanced because the eyes are lower). Then the slant (John 2026-12-08: too slanted, try a different eye shape): tilt 0.08, a corner line of 4.6 degrees, the white mean (Hanada et al., via PMC3482776; it was 5.6), and the creator's drawn lids (lidTab '') in place of the traced Warden table, the Ranger's lid shape at her own opening 0.64. Then the spacing (John 2026-12-10: eyes too close to the nose): eyeSpacing 0.152 against 0.145, 1.5 mm further out each side, pupils 62.0 to 65.0 mm, inside the adult female IPD range, mean 61.7 SD 3.6 (Dodgson 2004))\n" % (MARK, P['PRESET'], json.dumps(P.get('PRESET_FIX', {'lift': 0.11, 'tilt': 0.08, 'lidTab': '', 'lipUpper': 1.0, 'lipLower': 1.0, 'browThick': 0.6, 'cheekbones': 1.0, 'browArch': 1.0, 'browLen': 1.25, 'open': 0.76, 'eyeSpacing': 0.152})), P['PRESET']),
                before=True, name='base defaults')
        if T.get('brow'):
            B = T['brow']
            put("function browCentre(u) {\n",
                "%s var BROWT = { ub0: %r, ub1: %r, zc: [%s] };      // (the brows on the sculpt's brow ridge: retopo.py brow_table, 0.75 mm over the rim at the head, 3 mm at the apex)\n" % (MARK, B['ub0'], B['ub1'], ','.join('%r' % q for q in B['zc'])), before=True, name='brow table')
            put("  return [zc - EYE_LIFT - u * RX * P.tilt, r];\n",
                "  %s if (P.sculpt) { var bq = clamp((ub - BROWT.ub0) / (BROWT.ub1 - BROWT.ub0), 0, 1) * (BROWT.zc.length - 1), bi = Math.min(BROWT.zc.length - 2, Math.floor(bq)); zc = lerp(BROWT.zc[bi], BROWT.zc[bi + 1], bq - bi) + P.browHeight; }\n" % MARK, before=True, name='brow ridge')
        n_ = "  var NOSE = P.noseMesh ? buildNose(pos) : null;\n"
        assert src.count(n_) == 1, 'nose anchor'
        src = src.replace(n_, "  var NOSE = P.noseMesh && !(P.sculpt && HEADT.nose) ? buildNose(pos) : null; /*sculpt nose*/\n")      # (the sculpt's own nose kept: the creator's solid nose not built, so the grid is not laid on it either)
        if P.get('BASE', 1):
            put("  var NOSE = P.noseMesh && !(P.sculpt && HEADT.nose) ? buildNose(pos) : null; /*sculpt nose*/\n",
                "  %s SCULPT_SD = P.sculpt && HEADT.full ? sculptDelta() : null; if (SCULPT_SD) for (var sdk = 0; sdk < NR * NS * 3; sdk++) pos[sdk] += SCULPT_SD.d[sdk]; if (SCULPT_SD && HEADT.ears) SCULPT_SD.ear = HEADT.ears.map(function (e) { var cx = 0, cy = 0, cz = 0, m = 0, sd = [0, 0, 0], w = 0; for (var i = 0; i < e.NT; i++) { cx += e.P[(i * e.NC) * 3]; cy += e.P[(i * e.NC) * 3 + 1]; cz += e.P[(i * e.NC) * 3 + 2]; m++; } cx = cx / m * HH; cy = cy / m * HH; cz = cz / m * HH; for (var g = 0; g < NR * NS; g++) { var dx = pos[g * 3] - SCULPT_SD.d[g * 3] - cx, dy = pos[g * 3 + 1] - SCULPT_SD.d[g * 3 + 1] - cz, dz = pos[g * 3 + 2] - SCULPT_SD.d[g * 3 + 2] + cy, r2 = dx * dx + dy * dy + dz * dz; if (r2 < 0.25) { var ww = 1 - r2 / 0.25; for (var c = 0; c < 3; c++) sd[c] += ww * SCULPT_SD.d[g * 3 + c]; w += ww; } } return w > 0 ? [sd[0] / w, sd[1] / w, sd[2] / w] : [0, 0, 0]; });      /* (each ear moved whole with the head round its root: the mean change of the grid within 13 mm (0.5 model units) of the root's centre) */      // (the sliders' change from the base, on the sculpt)\n" % MARK,
                before=True, name='sculpt delta grid')
        put("  eyes.forEach(function (E) { E.S = S; E.k = S.a / RX; E.ox = E.s * (S.cx + S.xc); E.oz = S.cz - S.lift + S.tilt * S.xc; });\n",
            "  %s if (P.sculpt && HEADT.full && !SCULPT_CARVE) { var EG = HEADT.eyes; S.cx = EG.x + (SCULPT_SD ? SCULPT_SD.ex : 0); S.cz = EG.z + (SCULPT_SD ? SCULPT_SD.ez : 0); S.cy = EG.apex_y + S.apex + (SCULPT_SD ? SCULPT_SD.ey : 0); parts = []; }      // (full import: the globe set in the sculpt's own opening, its apex just behind the lids; the sockets not carved)\n" % MARK, before=True, name='eyes full')
        put("  var MOUTH = P.mouthLoops ? carveMouth(", "  %s if (P.sculpt && HEADT.full) P.mouthLoops = 0;      // (full import: the sculpt's own mouth, not carved)\n" % MARK, before=True, name='mouth full')
        put("  var idx = new Uint32Array((NR - 1) * NS * 6 + (MOUTH ?",
            "  %s var HP = P.sculpt && HEADT.patch ? HEADT.patch : null, HPn0 = n;\n"
            "  %s if (HP) { var hpn = HP.P.length / 3, gr = function (arr, w) { var o2 = new Float32Array((n + hpn) * w); o2.set(arr); return o2; }; pos = gr(pos, 3); uv = gr(uv, 2); uv1 = gr(uv1, 2); front = gr(front, 1); if (patch) patch = gr(patch, 1); if (mpatch) mpatch = gr(mpatch, 1); for (var hq = 0; hq < hpn; hq++) { var hk = n + hq, hx = HP.P[hq * 3] * HH, hy = HP.P[hq * 3 + 1] * HH, hz = HP.P[hq * 3 + 2] * HH; pos[hk * 3] = hx; pos[hk * 3 + 1] = hz; pos[hk * 3 + 2] = -hy; uv[hk * 2] = hx / HH + 0.5; uv[hk * 2 + 1] = (hz / HH + 0.13) / 1.13; uv1[hk * 2] = HP.th[hq] * 0.36 + 0.5; uv1[hk * 2 + 1] = uv[hk * 2 + 1]; front[hk] = 1; } n += hpn; }      // (the sculpt's nose and eyes: patches cut from its surface, retopo.py stage 5)\n" % (MARK, MARK), before=True, name='patch points')
        if P.get('BASE', 1):
            put("  var idx = new Uint32Array((NR - 1) * NS * 6 + (MOUTH ?",
                "  %s if (HP && SCULPT_SD) { var hpn2 = HP.P.length / 3, SD = SCULPT_SD.d; if (!HEADT.HPNB) { var cand = [], seen = {}; for (var cj = 0; cj < NR - 1; cj++) for (var ci = 0; ci < NS; ci++) if (HP.cells[cj * NS + ci]) [cj * NS + ci, cj * NS + (ci + 1) %% NS, (cj + 1) * NS + ci, (cj + 1) * NS + (ci + 1) %% NS].forEach(function (g) { if (!seen[g]) { seen[g] = 1; cand.push(g); } }); var NBi = new Int32Array(hpn2 * 4), NBw = new Float32Array(hpn2 * 4); for (var pq = 0; pq < hpn2; pq++) { var pk = HPn0 + pq, px = pos[pk * 3], py = pos[pk * 3 + 1], pz = pos[pk * 3 + 2], bi = [-1, -1, -1, -1], bd = [1e9, 1e9, 1e9, 1e9]; for (var cc = 0; cc < cand.length; cc++) { var g = cand[cc], dx = pos[g * 3] - SD[g * 3] - px, dy = pos[g * 3 + 1] - SD[g * 3 + 1] - py, dz = pos[g * 3 + 2] - SD[g * 3 + 2] - pz, dd = dx * dx + dy * dy + dz * dz; if (dd < bd[3]) { var e = 3; while (e > 0 && dd < bd[e - 1]) { bd[e] = bd[e - 1]; bi[e] = bi[e - 1]; e--; } bd[e] = dd; bi[e] = g; } } var ws = 0; for (var e2 = 0; e2 < 4; e2++) { var w = 1 / (Math.sqrt(bd[e2]) + 1e-3 * HH); NBi[pq * 4 + e2] = bi[e2]; NBw[pq * 4 + e2] = w; ws += w; } for (e2 = 0; e2 < 4; e2++) NBw[pq * 4 + e2] /= ws; } HEADT.HPNB = { i: NBi, w: NBw }; } var NB = HEADT.HPNB, I = new Float32Array(hpn2 * 3); for (var hq2 = 0; hq2 < hpn2; hq2++) for (var e3 = 0; e3 < 4; e3++) { var g2 = NB.i[hq2 * 4 + e3], w2 = NB.w[hq2 * 4 + e3]; I[hq2 * 3] += w2 * SD[g2 * 3]; I[hq2 * 3 + 1] += w2 * SD[g2 * 3 + 1]; I[hq2 * 3 + 2] += w2 * SD[g2 * 3 + 2]; } if (!HEADT.HPADJ) { var adj = []; for (var a0 = 0; a0 < hpn2; a0++) adj.push([]); var link = function (u, v) { if (u >= 0 && adj[u].indexOf(v) < 0) adj[u].push(v); }; for (var t3 = 0; t3 < HP.T.length; t3 += 3) for (var e4 = 0; e4 < 3; e4++) { var u4 = HP.T[t3 + e4], v4 = HP.T[t3 + (e4 + 1) %% 3]; link(u4, v4); link(v4, u4); } HEADT.HPADJ = adj; } var ADJ = HEADT.HPADJ, X = new Float32Array(I); for (var it4 = 0; it4 < 300; it4++) for (var q4 = 0; q4 < hpn2; q4++) { var L4 = ADJ[q4], m4 = L4.length; if (!m4) continue; for (var c4 = 0; c4 < 3; c4++) { var acc4 = 0; for (var e5 = 0; e5 < m4; e5++) { var v5 = L4[e5]; acc4 += v5 < 0 ? SD[(-1 - v5) * 3 + c4] : X[v5 * 3 + c4] + I[q4 * 3 + c4] - I[v5 * 3 + c4]; } X[q4 * 3 + c4] = acc4 / m4; } } for (q4 = 0; q4 < hpn2; q4++) { var hk4 = HPn0 + q4; pos[hk4 * 3] += X[q4 * 3]; pos[hk4 * 3 + 1] += X[q4 * 3 + 1]; pos[hk4 * 3 + 2] += X[q4 * 3 + 2]; } }      // (the sculpt's nose and eye pieces moved with the four nearest grid points (inverse-distance weights, found once), then a Poisson solve on the pieces that keeps those changes' gradients and meets the grid's own change exactly at the seam)\n" % MARK,
                before=True, name='patch delta')
        # 14. the sockets and the nose fitted to each face's eyes (John 2026-12-08): the sculpt's eye openings re-shaped in the
        # eye's own frame (u across the opening, dz up from the corner line, as eyeRelief) from the base's lid curves to this
        # face's, with the opening moved as the globe moves; and the nose narrowed or widened with the inner corners, on the
        # orbitonasal canon (Farkas: the nose's width al-al equals the intercanthal width en-en), so the bridge's side walls
        # and the wings follow the eyes.
        if P.get('BASE', 1):
            put("  var idx = new Uint32Array((NR - 1) * NS * 6 + (MOUTH ?",
                "  %s if (P.sculpt && HEADT.full && SCULPT_EO && !SCULPT_CARVE) { var F6 = sculptEyeFrame(), S0 = F6.S0, S1 = F6.S1, EG2 = HEADT.eyes, EO = SCULPT_EO, SD6 = SCULPT_SD || { ex: 0, ez: 0, ey: 0, d: null, eA: null, eB: null }, SDd = SD6.d; S0.cx = EG2.x; S0.cz = EG2.z; S0.cy = EG2.apex_y + S0.apex; S1.cx = EG2.x + SD6.ex; S1.cz = EG2.z + SD6.ez; S1.cy = EG2.apex_y + S1.apex + SD6.ey; "
                "var EA = SD6.eA, EB = SD6.eB, kN = EA ? (Math.abs(EA.x) - RX) / (Math.abs(EB.x) - RX) : 1, MM = 219 / HH, zsn = 0.31876 * 219; "
                "var rs6 = function (Q, m) { var sl = [0], o = [], a, b; for (a = 1; a < Q.length; a++) sl.push(sl[a - 1] + Math.hypot(Q[a][0] - Q[a - 1][0], Q[a][1] - Q[a - 1][1])); for (b = 0, a = 0; b < m; b++) { var t = sl[sl.length - 1] * b / (m - 1); while (a < Q.length - 2 && sl[a + 1] < t) a++; var f = (t - sl[a]) / Math.max(1e-12, sl[a + 1] - sl[a]); o.push([Q[a][0] + (Q[a + 1][0] - Q[a][0]) * f, Q[a][1] + (Q[a + 1][1] - Q[a][1]) * f]); } return o; }, "
                "alm6 = function (S, top) { var o = []; for (var i = 0; i <= 40; i++) { var u = -1 + i / 20, X = S.xc + u * S.a; o.push([X, -S.lift + S.tilt * X + (top ? 1 : -1) * S.a * otab(top ? S.tabTop : S.tabBot, u)]); } return rs6(o, EO.up.length); }, "
                "tu6 = alm6(S1, true), tl6 = alm6(S1, false), src6 = [], dst6 = [], i6, AX6 = 25 / MM, AZ6 = 18 / MM, AC6 = -1 / MM; "
                "for (i6 = 0; i6 < EO.up.length; i6++) { src6.push(EO.up[i6]); dst6.push(tu6[i6]); } for (i6 = 1; i6 < EO.lo.length - 1; i6++) { src6.push(EO.lo[i6]); dst6.push(tl6[i6]); } for (i6 = 0; i6 < 28; i6++) { var t6 = 2 * Math.PI * i6 / 28, ap6 = [AC6 + AX6 * Math.cos(t6), AZ6 * Math.sin(t6)]; src6.push(ap6); dst6.push(ap6); } "
                "var n6 = src6.length, U6 = function (r2) { return r2 > 0 ? 0.5 * r2 * Math.log(r2) : 0; }, A6 = [], r6, c6; for (r6 = 0; r6 < n6 + 3; r6++) { var row6 = new Float64Array(n6 + 5); if (r6 < n6) { for (c6 = 0; c6 < n6; c6++) row6[c6] = U6(Math.pow(src6[r6][0] - src6[c6][0], 2) + Math.pow(src6[r6][1] - src6[c6][1], 2)); row6[n6] = 1; row6[n6 + 1] = src6[r6][0]; row6[n6 + 2] = src6[r6][1]; row6[n6 + 3] = dst6[r6][0]; row6[n6 + 4] = dst6[r6][1]; } else for (c6 = 0; c6 < n6; c6++) row6[c6] = r6 === n6 ? 1 : src6[c6][r6 - n6 - 1]; A6.push(row6); } "
                "for (c6 = 0; c6 < n6 + 3; c6++) { var pv6 = c6; for (r6 = c6 + 1; r6 < n6 + 3; r6++) if (Math.abs(A6[r6][c6]) > Math.abs(A6[pv6][c6])) pv6 = r6; var tm6 = A6[c6]; A6[c6] = A6[pv6]; A6[pv6] = tm6; for (r6 = 0; r6 < n6 + 3; r6++) { if (r6 === c6) continue; var f6 = A6[r6][c6] / A6[c6][c6]; if (f6) for (var e6 = c6; e6 < n6 + 5; e6++) A6[r6][e6] -= f6 * A6[c6][e6]; } } var W6 = A6.map(function (rw, k) { return [rw[n6 + 3] / rw[k], rw[n6 + 4] / rw[k]]; }); "
                "var tps6 = function (x, z) { var ox = W6[n6][0] + W6[n6 + 1][0] * x + W6[n6 + 2][0] * z, oz = W6[n6][1] + W6[n6 + 1][1] * x + W6[n6 + 2][1] * z; for (var k = 0; k < n6; k++) { var dx = x - src6[k][0], dz = z - src6[k][1], u = U6(dx * dx + dz * dz); ox += u * W6[k][0]; oz += u * W6[k][1]; } return [ox, oz]; }, PL6 = EO.up.concat(EO.lo.slice(1, -1).reverse()), "
                "in6 = function (x, z) { var ins = false, dm = 1e9; for (var a = 0, b = PL6.length - 1; a < PL6.length; b = a++) { var pa = PL6[a], pb = PL6[b]; if ((pa[1] > z) !== (pb[1] > z) && x < (pb[0] - pa[0]) * (z - pa[1]) / (pb[1] - pa[1]) + pa[0]) ins = !ins; var ex = pb[0] - pa[0], ez = pb[1] - pa[1], tt = clamp(((x - pa[0]) * ex + (z - pa[1]) * ez) / (ex * ex + ez * ez), 0, 1), dd = Math.hypot(x - pa[0] - tt * ex, z - pa[1] - tt * ez); if (dd < dm) dm = dd; } return ins ? 0 : dm; }; if (typeof window !== 'undefined') window.__eyewarp = { tps: tps6, src: src6, dst: dst6 }; "
                "var NG6 = NR * NS, gyS = S1.cy - S0.cy, wd6 = 0.35 * S0.a, qm6 = 0.25 * S0.r * S0.r; for (var v6 = 0; v6 < n; v6++) { if (pos[v6 * 3 + 2] < 1.5) continue; var hb = v6 < NG6 ? null : (HP && v6 >= HPn0 ? v6 - HPn0 : -1); if (hb === -1 && !SCULPT_CARVE) continue; var bx6 = hb === -1 ? pos[v6 * 3] : hb === null ? pos[v6 * 3] - (SDd ? SDd[v6 * 3] : 0) : HP.P[hb * 3] * HH, bz6 = hb === -1 ? pos[v6 * 3 + 1] : hb === null ? pos[v6 * 3 + 1] - (SDd ? SDd[v6 * 3 + 1] : 0) : HP.P[hb * 3 + 2] * HH, bf6 = hb === -1 ? pos[v6 * 3 + 2] : hb === null ? pos[v6 * 3 + 2] - (SDd ? SDd[v6 * 3 + 2] : 0) : -HP.P[hb * 3 + 1] * HH; var x6 = bx6, z6 = bz6, sg6 = x6 < 0 ? -1 : 1, ax6 = Math.abs(x6); "
                "var xl0 = ax6 - S0.cx, zq6 = z6 - S0.cz, w6 = SCULPT_CARVE ? 0 : sm(1.35, 0.6, Math.hypot((xl0 - AC6) / AX6, zq6 / AZ6)) * sm(3, 10, ax6 * MM), cx6 = pos[v6 * 3], cz6 = pos[v6 * 3 + 1], cf6 = pos[v6 * 3 + 2], dx6 = 0, dzz6 = 0, dff6 = 0, dy6 = 0; "
                # (the lids' depth carry onto this face's ball eased out over the lid's own height, 11.8 eye-mm from the margin (upper lid
                # margin to brow, women, Van den Bosch et al. 1999, Br J Ophthalmol): over a 2.6 mm gaussian the lids came up to 3.3 mm
                # forward onto the Reference's ball and stopped 4 mm out, a step that read as extra creases, John 2026-12-09)
                "if (w6 > 0) { var m6 = tps6(xl0, zq6), din6 = in6(xl0, zq6), inn = sm(11.8 * S1.e, 0, din6); dx6 = w6 * (sg6 * (S1.cx + m6[0]) - cx6); dzz6 = w6 * (S1.cz + m6[1] - cz6); dff6 = w6 * ((bf6 - gyS) - cf6); var b06 = S0.cy - orbitBed(S0, S0.cx + xl0, S0.cz + zq6), b16 = S1.cy - orbitBed(S1, S1.cx + m6[0], S1.cz + m6[1]); dy6 = inn * w6 * (b06 - b16); @@WF@@ } "
                "var xm6 = ax6 * MM, zm6 = z6 * MM - zsn, wn6 = sm(26, 16, xm6) * sm(-12, -3, zm6) * sm(56, 46, zm6); dx6 += cx6 * (kN - 1) * wn6; "
                "pos[v6 * 3] += dx6; pos[v6 * 3 + 1] += dzz6; pos[v6 * 3 + 2] += dff6 - dy6; } }      // (each face's eyes: the base's eyes under one smooth warp (John 2026-12-08). In the front plane, from the globe's centre: a thin-plate spline (Bookstein 1989) that carries the base's measured lid line (SCULPT_EO, 25 points a lid, evenly along it) onto this face's own almond (orbitSpec's opening, the same count evenly along each lid) and leaves a ring 25 by 18 mm round the opening where it is; the skin, lids and lining all go by that one map, so the lid line is the almond's own curve and the map cannot kink. It is checked not to fold (least area factor 0.39, at the inner corner, where the opening grows 8.5 mm toward the nose). Depth: the skin goes with the globe, and under and at the lids a point keeps its place over the creator's own bed for the lids as it slides (orbitBed: the ball, and past where the lid leaves it the straight sling to the canthal anchors, so ball and lid share a tangent; held to the sphere's own curve instead, the lid dived 8 mm down the ball's side at the inner corner and the ball's edge stood bare in a pit). Past the ball's edge on the nose side the lining under the opening is brought up to the floor the caruncle lies on (orbitBed's floor), so nothing shows behind the ball. The base's own face goes through the same warp, onto its own almond. All eased into the head's own change between 0.6 and 1.35 of the ring (over 0.85 to 1.15 the join showed as a pale ring round each eye), and to nothing within 3 mm of the midline, where the two sides meet. The nose: x scaled by the inner corners' ratio, full within 16 mm of the midline from the subnasale to the radix)\n" % MARK,
                before=True, name='sockets and nose')
            src = src.replace('@@WF@@', "{ var d16 = Math.hypot(m6[0], m6[1]), wf6 = Math.exp(-Math.pow(din6 / (0.1 * wd6), 2)) * osm(S1.r - 2 * S1.e, S1.r, d16) * osm(0, 0.3 * S1.r, -m6[0]); if (wf6 > 0) { var fl6 = -orbitBed(S1, S1.cx + m6[0], S1.cz + m6[1], 'floor') - 0.3 * S1.e, nf6 = cf6 + dff6 - dy6, mx6 = m6[0] + ax6 * (kN - 1) * sm(26, 16, ax6 * MM) * sm(-12, -3, z6 * MM - zsn) * sm(56, 46, z6 * MM - zsn), dq6 = S1.r * S1.r - mx6 * mx6 - m6[1] * m6[1]; if (dq6 > 0) fl6 = Math.min(fl6, Math.sqrt(dq6) - S1.cy - 0.3 * S1.e); dy6 -= w6 * wf6 * Math.max(0, fl6 - nf6); } var wb6 = din6 === 0 ? osm(0, 0.3 * S1.r, -m6[0]) * @@CARTOP@@ : 0; if (wb6 > 0) { var mb6 = m6[0] + ax6 * (kN - 1) * sm(26, 16, ax6 * MM) * sm(-12, -3, z6 * MM - zsn) * sm(56, 46, z6 * MM - zsn), qb6 = S1.r * S1.r - mb6 * mb6 - m6[1] * m6[1]; if (qb6 > 0) { var lb6 = Math.sqrt(qb6) - S1.cy - 0.3 * S1.e, nb6 = cf6 + dff6 - dy6, eb6 = osm(S1.r - 0.3 * S1.e, S1.r - 1.5 * S1.e, Math.sqrt(mb6 * mb6 + m6[1] * m6[1])); if (nb6 > lb6) dy6 += w6 * wb6 * eb6 * Math.min(nb6 - lb6, 1.5 * S1.e); } } }" if P.get('CANTHUS', 0) else "if (din6 === 0) { var d16 = Math.hypot(m6[0], m6[1]), wf6 = osm(S1.r - 2 * S1.e, S1.r, d16) * osm(0, 0.3 * S1.r, -m6[0]); if (wf6 > 0) { var fl6 = -orbitBed(S1, S1.cx + m6[0], S1.cz + m6[1], 'floor') - 0.3 * S1.e, nf6 = cf6 + dff6 - dy6; dy6 -= w6 * wf6 * (fl6 - nf6); } }")      # (CANTHUS: the floor lift raised only, never pushed back, and eased in over 0.45 mm of the outline: as an in-or-out step that also pushed points back it tore the re-cut corner's lid edges, which lie on the outline. 2026-12-08)
            if '@@CARTOP@@' in src:      # (the lining kept behind the ball only up to the caruncle's top, plus 0.5 mm: above it the push
                # stretched the upper lid's inner corner into streaks, 2026-12-09)
                import base64 as b64_
                import numpy as np_
                ztop = float((np_.frombuffer(b64_.b64decode(T['car']['P']), np_.float32).reshape(-1, 3)[:, 2] * 219).max()) if T.get('car') else None
                src = src.replace('@@CARTOP@@', 'sm(%.3f, %.3f, z6 * MM)' % (ztop + 1.0, ztop) if ztop is not None else '1')

            if P.get('CANTHUS', 0) and P.get('CARUNCLE', 0) and T.get('car'):      # (CARUNCLE: the Blender caruncle carried; on with CANTHUS for review, 2026-12-09)
                # (the caruncle modelled in Blender with the corner (canthus_model.caruncle_cage; John 2026-12-09: "Model the
                # caruncle properly in blender first"): its points are the base's, carried by the same eye warp as the lining,
                # with the lining's own floor lift under each point, so the two cannot part as the creator's own sheet did,
                # laid in another eye frame: on the Reference face the lining stood 0.5 to 1.0 mm in front of its skirt)
                C_ = T['car']
                # (the plica's horns melted into the ball: points of the plica within 1.5 mm of the patch's open edge are drawn
                # onto the ball like its free edge, so its top and bottom do not end in a cut edge standing on the white; the
                # plica runs on into the fornices under the lids as a fold of the bulbar conjunctiva, Gray's. 2026-12-09)
                import base64 as b64e
                import numpy as npe
                from scipy.spatial import cKDTree as KDe
                Pe = npe.frombuffer(b64e.b64decode(C_['P']), npe.float32).reshape(-1, 3) * 219; Te = npe.frombuffer(b64e.b64decode(C_['T']), npe.int32).reshape(-1, 3); Ue = npe.frombuffer(b64e.b64decode(C_['U']), npe.float32)
                Ee = npe.sort(npe.r_[Te[:, [0, 1]], Te[:, [1, 2]], Te[:, [2, 0]]], 1); ue_, ce_ = npe.unique(Ee, axis=0, return_counts=True); bd = npe.unique(ue_[ce_ == 1]); bd = bd[Ue[bd] > 0.75]
                de = KDe(Pe[bd]).query(Pe)[0] if len(bd) else npe.full(len(Pe), 9.0); te = npe.clip(1 - de / 1.5, 0, 1); Ed = (te * te * (3 - 2 * te)).astype(npe.float32)
                Eb64 = b64e.b64encode(Ed.tobytes()).decode()
                # (2026-12-09: placed rigidly from the inner corner the caruncle and plica slid onto the front of the white when the
                # corner moved toward the ball, and the plica lay flat across it; they go by the eye's warp again, which squeezes them
                # into the room between the corner and the ball, rejection logged)
                a_ = "function orbitCaruncle(S, side, n, m) {\n"; assert src.count(a_) == 1
                src = src.replace(a_, "%s var SCULPT_CAR = (function () { function u8(b) { var s = atob(b), a = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; } return { P: new Float32Array(u8('%s').buffer), T: new Int32Array(u8('%s').buffer), U: new Float32Array(u8('%s').buffer), B: new Float32Array(u8('%s').buffer), E: new Float32Array(u8('%s').buffer) }; })(), SCULPT_CARW = null, SCULPT_PL = 0, SCULPT_CARK = null;\n" % (MARK, C_['P'], C_['T'], C_['U'], C_['B'], Eb64) + a_)
                a_ = "  for (i = 0; i <= n; i++) for (j = 0; j <= m; j++) {\n    var u = i / n, v = j / m, we = w * (0.8 + 0.4 * Math.pow(Math.sin(Math.PI * v), 0.8));\n"; assert src.count(a_) == 1
                src = src.replace(a_, "  %s if (SCULPT_CAR && SCULPT_CARW) { var cp_ = SCULPT_CAR.P, nc_ = cp_.length / 3; for (i = 0; i < nc_; i++) { var q_ = SCULPT_CARW(Math.abs(cp_[i * 3]) * HH, cp_[i * 3 + 2] * HH, -cp_[i * 3 + 1] * HH, SCULPT_CAR.B[i] * HH, SCULPT_CAR.U[i], SCULPT_CAR.E[i]); P.push([side * q_[0], -q_[2], q_[1]]); U.push(SCULPT_CAR.U[i]); V.push(osm(0.8, 1, SCULPT_CAR.U[i])); } for (i = 0; i < SCULPT_CAR.T.length; i += 3) F.push([SCULPT_CAR.T[i], SCULPT_CAR.T[i + 1], SCULPT_CAR.T[i + 2]]); n = 0; m = 0; } else\n" % MARK + a_)
                a_ = "  for (i = 0; i < n; i++) for (j = 0; j < m; j++) { var a = i * (m + 1) + j; F.push([a, a + m + 1, a + m + 2]); F.push([a, a + m + 2, a + 1]); }\n"; assert src.count(a_) == 1
                a_ = "if (typeof window !== 'undefined') window.__eyewarp = { tps: tps6, src: src6, dst: dst6 }; "; assert src.count(a_) == 1
                # (carWidth, a face's own, 0 = off (John 2026-12-09): the caruncle's lateral offset from its warped inner tip kept
                # to 3.0 eye-mm and scaled by carWidth past it, eased over 1 eye-mm; with it the fold lies on the ball from U 0.45
                # (not 0.6) and is laid on it in depth at its own x and z, not pulled along the radius: from the caruncle's
                # height in front of the bigger ball the radial pull dragged the fold's edge 1.5 mm toward the iris and its
                # middle stood as a 2.5 mm ridge. Off, every face keeps the round-6 join)
                src = src.replace(a_, a_ + "SCULPT_CARK = null; if (SCULPT_CAR) { var kc_ = SCULPT_CAR.P, ik_ = 0; for (var jk_ = 0; jk_ < kc_.length; jk_ += 3) if (Math.abs(kc_[jk_]) < Math.abs(kc_[ik_])) ik_ = jk_; var ak_ = Math.abs(kc_[ik_]) * HH, zk_ = kc_[ik_ + 2] * HH; SCULPT_CARK = tps6(ak_ - S0.cx, zk_ - S0.cz)[0] + ak_ * (kN - 1) * sm(26, 16, ak_ * MM) * sm(-12, -3, zk_ * MM - zsn) * sm(56, 46, zk_ * MM - zsn); } SCULPT_CARW = function (ax, z, f, bl, cu, ed) { var xl = ax - S0.cx, zq = z - S0.cz, mm = tps6(xl, zq), dn = in6(xl, zq), nn = sm(11.8 * S1.e, 0, dn), dy = nn * ((S0.cy - orbitBed(S0, S0.cx + xl, S0.cz + zq)) - (S1.cy - orbitBed(S1, S1.cx + mm[0], S1.cz + mm[1]))), wf = Math.exp(-Math.pow(dn / (0.1 * wd6), 2)) * osm(S1.r - 2 * S1.e, S1.r, Math.hypot(mm[0], mm[1])) * osm(0, 0.3 * S1.r, -mm[0]); if (wf > 0) dy -= wf * Math.max(0, -orbitBed(S1, S1.cx + mm[0], S1.cz + mm[1], 'floor') - 0.3 * S1.e - (bl - gyS - dy)); var fo = f - gyS - dy, wp = osm(0.5, 0.8, cu); if (wp > 0) { var dq = S1.r * S1.r - mm[0] * mm[0] - mm[1] * mm[1], tg = Math.max(-orbitBed(S1, S1.cx + mm[0], S1.cz + mm[1], 'floor'), dq > 0 ? Math.sqrt(dq) - S1.cy : -1e9, bl - gyS - dy + 0.15 * S1.e) + S1.film; fo += wp * (tg - fo); } var wnC = sm(26, 16, ax * MM) * sm(-12, -3, z * MM - zsn) * sm(56, 46, z * MM - zsn), xC = mm[0] + ax * (kN - 1) * wnC, zC = mm[1], xK = SCULPT_CARK; if (SCULPT_PL && xK !== null) { var dK = xC - xK, d0K = 3.0 * S1.e, hK = S1.e, gK = dK < d0K - hK ? dK : dK > d0K + hK ? d0K + SCULPT_PL * (dK - d0K) : dK - (1 - SCULPT_PL) * (dK - d0K + hK) * (dK - d0K + hK) / (4 * hK); xC = xK + gK; } var yC = fo + S1.cy, dqF = S1.r * S1.r - xC * xC - zC * zC; if (dqF > 0) { var we = Math.max(SCULPT_PL ? osm(0.45, 0.8, cu) : osm(0.6, 1, cu), (ed || 0) * osm(0.7, 0.85, cu)), bF = Math.sqrt(dqF) + S1.film + (SCULPT_PL ? (1 - we) * Math.min(Math.max(0, f - bl), 1.5 * S1.e) : Math.max(0, f - bl)); if (bF > yC) yC = bF; } else var we = Math.max(SCULPT_PL ? osm(0.45, 0.8, cu) : osm(0.6, 1, cu), (ed || 0) * osm(0.7, 0.85, cu)); var rC = Math.sqrt(xC * xC + zC * zC + yC * yC); if (we > 0 && rC > 0) { var rT = S1.r + S1.film - 0.1 * S1.e * Math.max(osm(0.9, 1, cu), osm(0.6, 1, ed || 0)), dT = rT * rT - xC * xC - zC * zC; if (SCULPT_PL && dT > 0.25 * rT * rT) yC += we * (Math.sqrt(dT) - yC); else { var kC = 1 + we * (rT / rC - 1); xC *= kC; zC *= kC; yC *= kC; } } return [S1.cx + xC, S1.cz + zC, yC - S1.cy]; }; ")      # (and the nose's widening, x scaled by the inner corners' ratio near the midline, as the head's own points get it: without it the corner's lining stood 1.1 mm further toward the nose than the caruncle, 2026-12-09; the plica, cu over 0.5, laid on this face's own ball and floor, and never under the lining: carried rigidly its free edge hung 2.4 mm in front of the Reference face's ball)
                a_ = "if (P.sculpt && HEADT.full && SCULPT_EO && !SCULPT_CARVE) { var F6 = sculptEyeFrame(),"; assert src.count(a_) == 1
                src = src.replace(a_, "SCULPT_CARW = null; SCULPT_PL = P.carWidth || 0; " + a_)
                # (the join with the eyeball, John 2026-12-09 "Figure how to properly join it with the eyeball": the plica semilunaris is a
                # fold of the bulbar conjunctiva (Gray's; Wikipedia, Plica semilunaris of conjunctiva), so the conjunctiva runs on
                # from the sclera into the fold with no seam, and the fold's free, lateral edge lies on the globe. Cuts showed the
                # free edge 0.7 to 0.8 mm off the ball, with the lining in the crack behind it lifted to the floor. Now the plica
                # (tint 0.6 to 1, eased across it) is drawn along the ball's radius onto the ball, its very edge 0.04 mm into the ball so the ball cuts it off with no lip
                # or shadow line (by depth it
                # made a 2.5 mm cliff, because the ball's side is steep there), and with CANTHUS the floor lift never
                # raises the lining past 0.3 mm behind the ball where the ball is, and no lining inside the opening on the nose side
                # stands in front of that, so the white runs right up to the fold; at most 1.5 mm and eased out over the last 1.5 mm to the
                # ball's rim, where its front turns back and the push ran to 10 mm and tore the lining into slivers)
                # (the lining tucked under the caruncle, John 2026-12-09 "Fix the issue now with the caruncle": on the Reference
                # face 52% of the carried caruncle was hidden, and where hidden the lining stood only 0.3 to 0.5 mm in front of
                # it (p25 and median; p75 1.06 mm), so the flat lining read as a skin-coloured flap over the caruncle and a
                # wedge beside it. The caruncle is a raised mound of the conjunctiva on the lacus lacrimalis, 5 by 3 mm (Eye
                # 2008, eye2008316), so the lining under its footprint lies behind it: inside the opening, under the base's
                # caruncle footprint, the lining goes back CAR_LINING_TUCK, full 0.6 mm inside the footprint's edge and none
                # at the edge, after the floor lift so the lift cannot undo it; and under the footprint never in front of the ball, out to
                # its rim, where the plica now lies on the ball: up to 2 mm)
                import base64
                import numpy as np
                CAR_LINING_TUCK = 1.0      # mm, EXPERIMENTAL: clears the measured p75 (1.06) of the hidden band
                HHc = 8.6; MMc = 219 / HHc
                cP = np.frombuffer(base64.b64decode(C_['P']), np.float32).reshape(-1, 3); cT = np.frombuffer(base64.b64decode(C_['T']), np.int32).reshape(-1, 3)
                cx_, cz_ = np.abs(cP[:, 0]) * HHc * MMc, cP[:, 2] * HHc * MMc      # (mm, the base's frame)
                res_ = 0.1; gx0, gz0 = cx_.min() - 1.0, cz_.min() - 1.0; nx_ = int((cx_.max() + 1.0 - gx0) / res_) + 1; nz_ = int((cz_.max() + 1.0 - gz0) / res_) + 1
                from matplotlib.path import Path
                from scipy.ndimage import distance_transform_edt
                GX_, GZ_ = np.meshgrid(gx0 + res_ * np.arange(nx_), gz0 + res_ * np.arange(nz_)); Q_ = np.stack([GX_.ravel(), GZ_.ravel()], 1); ins_ = np.zeros(len(Q_), bool)
                for t_ in cT:
                    ins_ |= Path(np.stack([cx_[t_], cz_[t_]], 1)).contains_points(Q_)
                ins_ = ins_.reshape(nz_, nx_); dI = distance_transform_edt(ins_) * res_
                tk = np.clip(dI / 0.6, 0, 1); tk = CAR_LINING_TUCK * tk * tk * (3 - 2 * tk)
                tab_ = base64.b64encode(np.round(tk / CAR_LINING_TUCK * 255).astype(np.uint8).tobytes()).decode()
                dO = distance_transform_edt(~ins_) * res_; tw = np.clip((2.0 - dO) / 1.0, 0, 1); tw = tw * tw * (3 - 2 * tw)      # (the ball cap's reach: the footprint and 1 mm round it, eased out by 2 mm (1.2 left a dark gap over the plica's upper horn), so the lining round the plica's horns goes behind the ball too and does not cut through the fold in teeth)
                tabw_ = base64.b64encode(np.round(tw * 255).astype(np.uint8).tobytes()).decode()
                a_ = "if (nb6 > lb6) dy6 += w6 * wb6 * eb6 * Math.min(nb6 - lb6, 1.5 * S1.e); } } }"; assert src.count(a_) == 1
                src = src.replace(a_, a_ + " if (din6 === 0 && SCULPT_CART) { var gi6 = (ax6 * MM - SCULPT_CART.x0) / SCULPT_CART.r, gj6 = (z6 * MM - SCULPT_CART.z0) / SCULPT_CART.r; if (gi6 >= 0 && gj6 >= 0 && gi6 < SCULPT_CART.nx - 1 && gj6 < SCULPT_CART.nz - 1) { var i0t = gi6 | 0, j0t = gj6 | 0, ft = gi6 - i0t, gt = gj6 - j0t, vt = SCULPT_CART.v, kt = j0t * SCULPT_CART.nx + i0t; var tv6 = ((vt[kt] * (1 - ft) + vt[kt + 1] * ft) * (1 - gt) + (vt[kt + SCULPT_CART.nx] * (1 - ft) + vt[kt + SCULPT_CART.nx + 1] * ft) * gt) / 255; dy6 += w6 * SCULPT_CART.k / MM * tv6; var mt6 = m6[0] + ax6 * (kN - 1) * sm(26, 16, ax6 * MM) * sm(-12, -3, z6 * MM - zsn) * sm(56, 46, z6 * MM - zsn), qt6 = S1.r * S1.r - mt6 * mt6 - m6[1] * m6[1]; var vw = SCULPT_CART.w, tw6 = ((vw[kt] * (1 - ft) + vw[kt + 1] * ft) * (1 - gt) + (vw[kt + SCULPT_CART.nx] * (1 - ft) + vw[kt + SCULPT_CART.nx + 1] * ft) * gt) / 255; if (tw6 > 0 && qt6 > 0) { var lt6 = Math.sqrt(qt6) - S1.cy - 0.3 * S1.e, nt6 = cf6 + dff6 - dy6; if (nt6 > lt6) dy6 += w6 * tw6 * Math.min(nt6 - lt6, 2.0 * S1.e); } } }")
                a_ = "function orbitCaruncle(S, side, n, m) {\n"; assert src.count(a_) == 1
                src = src.replace(a_, "%s var SCULPT_CART = (function () { var s = atob('%s'), a = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); var t = atob('%s'), b = new Uint8Array(t.length); for (i = 0; i < t.length; i++) b[i] = t.charCodeAt(i); return { x0: %.4f, z0: %.4f, r: %.3f, nx: %d, nz: %d, k: %.3f, v: a, w: b }; })();      // (the lining's tuck under the caruncle, mm, 0 to 255 of k, on the base's front plane)\n" % (MARK, tab_, tabw_, gx0, gz0, res_, nx_, nz_, CAR_LINING_TUCK) + a_)
        if P.get('WIDTH', 0):      # (off: John 2026-12-08 saw the narrowed head and kept the old cheeks; the long look was the Warden's high eyes)
            # step 16: the head's sides moved in to published face widths, with a straight cheek and a jaw corner (John 2026-12-08:
            # "faces look too oval"; chose "narrow the base and add a jaw corner"). One field on the base, by height and by how
            # far out a point lies: nothing nearer the midline than 0.62 of the outline moves (eyes, nose, mouth keep place
            # and size), the outline moves by the table, what lies outside it (ears, skull) moves with it. Under the
            # cheekbones the back of the head and the neck are left (by depth). face-structure/base-width.json, scripts/face_width.py
            FW_ = _j.load(open(P.get('WIDTH_TABLE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face-structure', 'base-width.json')))
            put("  var idx = new Uint32Array((NR - 1) * NS * 6 + (MOUTH ?",
                "  %s if (P.sculpt && HEADT.full) { var FW = %s, MW = 219 / HH; for (var vw = 0; vw < n; vw++) { var hw = pos[vw * 3 + 1] * MW - FW.me, qw = (hw - FW.h0) / FW.dh, iw = Math.floor(qw); if (iw < 0 || iw >= FW.d.length - 1) continue; var fw = qw - iw, wfw = FW.wf[iw] + (FW.wf[iw + 1] - FW.wf[iw]) * fw, dw = FW.d[iw] + (FW.d[iw + 1] - FW.d[iw]) * fw; if (wfw < 5 || dw === 0) continue; var xw = pos[vw * 3], tw = (Math.abs(xw) * MW / wfw - 0.62) / 0.38; if (tw <= 0) continue; tw = tw >= 1 ? 1 : tw * tw * (3 - 2 * tw); var bw = hw >= 95 ? 1 : hw <= 75 ? 0 : (hw - 75) / 20, gw = (pos[vw * 3 + 2] * MW + 45) / 30; gw = gw <= 0 ? 0 : gw >= 1 ? 1 : gw * gw * (3 - 2 * gw); pos[vw * 3] = xw - (xw < 0 ? -1 : 1) * dw * tw * (gw + (1 - gw) * bw) / MW; } }\n" % (MARK, _j.dumps(dict(me=FW_['me'], h0=FW_['h0'], dh=FW_['dh'], wf=FW_['wf'], d=FW_['d']))), before=True, name='face width')
        if P.get('CHEEK', 1):
            # step 17: the cheek's mass and the fold that bounds it (John 2026-12-08, lines drawn from the nose wings down past the
            # mouth corners: "model the proper cheek bones that create the triangle recesses"). Measured first (sections from
            # above at 62, 52 and 42 mm over the chin): from lip to cheek the base was one convex sweep, 0 to 0.9 mm under the
            # chord, so the mouth's triangle and the cheek were one surface. Three forms, forward only, in the base's frame:
            #  - the cheekbone's prominence, where Wilkinson puts it: on the plumb line from the outer eye corner (44 mm out),
            #    a third of the way down to the jaw's edge, a little lateral (plasticsurgerykey.com/malar): 46 mm out, 76 mm
            #    over the chin, raised CK_H;
            #  - the fold: from beside the nose wing (18, 66) past the mouth corner (corner at 23; the fold 8 mm outside it:
            #    31, 41) to beside the chin (36, 28), where it fades; a soft valley CK_D deep, wide toward the mouth
            #    (the triangle), tight toward the cheek;
            #  - the cheek's edge rolling over the fold, CK_R, 6 mm outside it.
            # No norm for the fold's depth in the young was found (the papers grade it by eye, WSRS): the depths are EXPERIMENTAL.
            CK = P.get('CHEEK_FORM', {'H': 0, 'D': 0.4, 'R': 0, 'S': 1.5})
            put("  var idx = new Uint32Array((NR - 1) * NS * 6 + (MOUTH ?",
                "  %s if (P.sculpt && HEADT.full) { var CKm = 219 / HH, CKme = 7.826, CKl = [[18, 66], [31, 41], [36, 28]], CKH = %s, CKD = %s, CKR = %s, CKS = %s; for (var vc = 0; vc < n; vc++) { var fc = pos[vc * 3 + 2] * CKm; if (fc < 25) continue; var xc_ = Math.abs(pos[vc * 3]) * CKm, hc = pos[vc * 3 + 1] * CKm - CKme; if (hc < 15 || hc > 110 || xc_ > 75) continue; "
                "var bs = 1e9, bt = 0; for (var sc = 0; sc < 2; sc++) { var ax_ = CKl[sc][0], ah = CKl[sc][1], bx_ = CKl[sc + 1][0] - ax_, bh = CKl[sc + 1][1] - ah, L2 = bx_ * bx_ + bh * bh, tc_ = ((xc_ - ax_) * bx_ + (hc - ah) * bh) / L2; tc_ = tc_ < 0 ? 0 : tc_ > 1 ? 1 : tc_; var qx = xc_ - ax_ - bx_ * tc_, qh = hc - ah - bh * tc_, dc = Math.hypot(qx, qh), sd_ = (bx_ * qh - bh * qx) > 0 ? -dc : dc; if (dc < Math.abs(bs)) { bs = sd_; bt = (sc + tc_) / 2; } } "
                "var wt_ = (bt < 0.12 ? bt / 0.12 : 1) * (bt > 0.5 ? 1 - (bt - 0.5) / 0.5 : 1); wt_ = wt_ * wt_ * (3 - 2 * wt_); var wv = bs < 0 ? 6 : 3, dfc = -CKD * wt_ * Math.exp(-bs * bs / (wv * wv)) + CKR * wt_ * Math.exp(-(bs - 6) * (bs - 6) / 25) * (bs > -2 ? 1 : 0) + CKH * Math.exp(-(xc_ - 46) * (xc_ - 46) / 169 - (hc - 76) * (hc - 76) / 121) - CKS * Math.exp(-(xc_ - 48) * (xc_ - 48) / 128 - (hc - 54) * (hc - 54) / 200); var gf = (fc - 25) / 15; gf = gf >= 1 ? 1 : gf * gf * (3 - 2 * gf); pos[vc * 3 + 2] += dfc * gf / CKm; } }\n" % (MARK, CK['H'], CK['D'], CK['R'], CK.get('S', 0)), before=True, name='cheek form')
        if P.get('JAW', 1):
            # step 18: the jaw rebuilt to a measured outline (John 2026-12-08: "rebuild the facial shape from scratch, a shape more
            # like this than our oval", with a photo). The base head was a wedge: widest just behind the cheek's front and back
            # to the neck's width by the ear. One field by height and depth widens the head toward the
            # jaw corner under the ear, stops at the jaw's lower edge (the neck is kept), and lowers the chin 2 mm. Only what lies
            # in the outer part of each section moves, so the mouth keeps its size. face-structure/base-jaw.json, scripts/face_jaw.py
            JW_ = _j.load(open(P.get('JAW_TABLE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face-structure', 'base-jaw.json')))
            put("  var idx = new Uint32Array((NR - 1) * NS * 6 + (MOUTH ?",
                "  %s if (P.sculpt && HEADT.full) { var JW = %s, JM = 219 / HH, jsm = function (t) { return t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t); }, jlk = function (T, qh, qf) { var ih = Math.floor(qh), jf = Math.floor(qf); if (ih < 0 || jf < 0 || ih >= JW.nh - 1 || jf >= JW.nf - 1) return 0; var a = qh - ih, b = qf - jf, o = ih * JW.nf + jf; return (T[o] * (1 - b) + T[o + 1] * b) * (1 - a) + (T[o + JW.nf] * (1 - b) + T[o + JW.nf + 1] * b) * a; }; "
                "var JD = new Float32Array(n * 3), VX = 3, X0 = -84, H0v = -30, F0v = -60, NXv = 57, NHv = 42, NFv = 60, NV = NXv * NHv * NFv, SV = new Float32Array(NV * 4), vid = function (i, j, k) { return ((k * NHv) + j) * NXv + i; }; "
                "for (var vj = 0; vj < n; vj++) { var xm = pos[vj * 3] * JM, hj = pos[vj * 3 + 1] * JM - JW.me, fj = pos[vj * 3 + 2] * JM, qh = (hj - JW.h0) / JW.dh, qf = (fj - JW.f0) / JW.df, dj = jlk(JW.d, qh, qf), ex = 0, ey = 0; if (dj > 0.01) { var wj = jlk(JW.wb, qh, qf), rj = wj > 5 ? Math.abs(xm) / wj : 0; ex = (xm < 0 ? -1 : 1) * dj * jsm((rj - 0.55) / 0.45); } "
                "if (hj < JW.hs && fj > 0) ey = -JW.drop * jsm((JW.hs - hj) / (JW.hs - 4)) * jsm(fj / 40) * jsm((hj + 45) / 40); JD[vj * 3] = ex; JD[vj * 3 + 1] = ey; "
                "var gi = Math.round((xm - X0) / VX), gj = Math.round((hj - H0v) / VX), gk = Math.round((fj - F0v) / VX); if (gi >= 0 && gj >= 0 && gk >= 0 && gi < NXv && gj < NHv && gk < NFv) { var o4 = vid(gi, gj, gk) * 4; SV[o4] += ex; SV[o4 + 1] += ey; SV[o4 + 3] += 1; } } "
                "var TV = new Float32Array(NV * 4), bl = function (A, B, st, len) { for (var c = 0; c < NV; c++) { var ax = st === 1 ? c %% NXv : st === NXv ? Math.floor(c / NXv) %% NHv : Math.floor(c / (NXv * NHv)); for (var ch = 0; ch < 4; ch++) { var sm_ = 0, cn = 0; for (var dd = -2; dd <= 2; dd++) { var a2 = ax + dd; if (a2 < 0 || a2 >= len) continue; sm_ += A[(c + dd * st) * 4 + ch]; cn++; } B[c * 4 + ch] = sm_ / 5; } } }; "
                "for (var it = 0; it < 2; it++) { bl(SV, TV, 1, NXv); bl(TV, SV, NXv, NHv); bl(SV, TV, NXv * NHv, NFv); SV.set(TV); } "
                "for (var vj = 0; vj < n; vj++) { var xm = pos[vj * 3] * JM, hj = pos[vj * 3 + 1] * JM - JW.me, fj = pos[vj * 3 + 2] * JM, qi = (xm - X0) / VX, qj = (hj - H0v) / VX, qk = (fj - F0v) / VX, i0 = Math.floor(qi), j0 = Math.floor(qj), k0 = Math.floor(qk); var ex = JD[vj * 3], ey = JD[vj * 3 + 1]; "
                "if (i0 >= 0 && j0 >= 0 && k0 >= 0 && i0 < NXv - 1 && j0 < NHv - 1 && k0 < NFv - 1) { var ti = qi - i0, tj2 = qj - j0, tk = qk - k0, sx = 0, sy = 0, sw = 0; for (var c8 = 0; c8 < 8; c8++) { var di = c8 & 1, dj2 = (c8 >> 1) & 1, dk = c8 >> 2, w8 = (di ? ti : 1 - ti) * (dj2 ? tj2 : 1 - tj2) * (dk ? tk : 1 - tk), o8 = vid(i0 + di, j0 + dj2, k0 + dk) * 4; sx += w8 * SV[o8]; sy += w8 * SV[o8 + 1]; sw += w8 * SV[o8 + 3]; } if (sw > 1e-4) { ex = sx / sw; ey = sy / sw; } } "
                "pos[vj * 3] += ex / JM; pos[vj * 3 + 1] += ey / JM; } }\n" % (MARK, _j.dumps({k: JW_[k] for k in ('me', 'drop', 'hs', 'h0', 'dh', 'nh', 'f0', 'df', 'nf', 'wb', 'd', 'amp', 'wn') if k in JW_})), before=True, name='jaw form')
        if P.get('FEATURES', 1):      # (John 2026-12-08: the nose looked too big and window edges drew lines, so the nose is 1 and the mouth fades over the whole cheek; then chose bigger eyes and mouth, same spacing)
            # step 19: the nose and the mouth sized to the rebuilt face (John 2026-12-08: "you will have to rebuild all the features as
            # well from the new face shape"). Measured on the same grid as the outline, pupils 62 mm apart: the nose's wings 24 mm
            # across against the photo's 28 (smiling; Farkas al-al for women 31.4), the mouth 47.6 mm against Farkas's ch-ch 50.2
            # and the photo's about 53 at rest. The width sliders move the sculpt under 0.5 mm, so both are scaled here, sideways
            # only, inside a window that fades into the cheek: the wings to 28 mm (x 1.167), the mouth to 51 mm (x 1.07).
            FT = P.get('FEATURE_FIT', {'nose': 1.0, 'mouth': 1.055})
            put("  var idx = new Uint32Array((NR - 1) * NS * 6 + (MOUTH ?",
                "  %s if (P.sculpt && HEADT.full) { var FM = 219 / HH, fsm = function (a, b, x) { var t = (x - a) / (b - a); return t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t); }; for (var vf = 0; vf < n; vf++) { var ff = pos[vf * 3 + 2] * FM; if (ff < 30) continue; var xf = Math.abs(pos[vf * 3]) * FM, hf = pos[vf * 3 + 1] * FM - 7.826; "
                "var sx_ = xf < 0.01 ? 0 : (xf <= 25 ? xf : 25 * (1 - fsm(25, 62, xf))) / xf, vm_ = Math.exp(-Math.pow((hf - 43) / 12, 2)) * fsm(30, 55, ff), vn_ = Math.exp(-Math.pow((hf - 70) / 14, 2)) * fsm(40, 65, ff) * (1 - fsm(14, 30, xf)); pos[vf * 3] *= 1 + (%s - 1) * vn_ + (%s - 1) * vm_ * sx_; } }\n" % (MARK, FT['nose'], FT['mouth']), before=True, name='feature fit')
        # 15. the creator's carved sockets on the sculpt (John 2026-12-08, "Creator's carved sockets"): a face whose eye
        # settings differ from the base's has its sockets carved by the creator's own builder from its lids, on the sculpt
        # with the eye holes filled (retopo.py stage 5b). The builder's span (a Coons patch replacing the head inside the
        # block, made for the old head's relief) is not used: the sculpt with its holes filled is already the skin there,
        # and the span's 6 mm blend left a 1.2 mm ridge along the block's edge.
        if P.get('BASE', 1):
            put("  span = oBlur(span, ny, nx, nb25);\n", "  %s if (SCULPT_CARVE) span = Float64Array.from(Hh);      // (on the sculpt: the head itself, no span)\n" % MARK, name='carve span')
            put("  var Yb = oBlur(Y, ny, nx, nb25), r = S.r;\n", "  %s if (SCULPT_CARVE) { var YbD = oBlur(Y.map(function (v, kd) { return v - Hh[kd]; }), ny, nx, nb25); for (var kb = 0; kb < N; kb++) Yb[kb] = Hh[kb] + YbD[kb]; }      // (on the sculpt: the 2.5 mm blur smooths only the carve's change to the skin, not the sculpt's own surface; blurred whole, the block lost the sculpt's fine relief and showed as a smoother, paler rectangle)\n" % MARK, name='carve blur')
            assert src.count('[bx0, bx1, bz0 - dzL, bz1]') == 1, 'carve box anchor'
            src = src.replace('[bx0, bx1, bz0 - dzL, bz1]', '[bx0, bx1, bz0 - (SCULPT_CARVE ? 0 : dzL) /*sculpt carve box*/, bz1]')
        s_ = "(SOCK ? SOCK.parts.reduce(function (acc, pt) { return acc + pt.C.quads.length / 4 * 6; }, 0) : 0)), q = 0;"
        assert src.count(s_) == 1, 'idx size anchor'
        src = src.replace(s_, "(SOCK ? SOCK.parts.reduce(function (acc, pt) { return acc + pt.C.quads.length / 4 * 6; }, 0) : 0) + (HP ? HP.T.length : 0)), q = 0; /*sculpt hp*/")
        put("    if (MOUTH && j >= MOUTH.j0 && j < MOUTH.j1 && i >= MOUTH.i0 && i < MOUTH.i1) continue;\n", "    %s if (HP && HP.cells[j * NS + i] && !(SCULPT_CARVE && HP.cells[j * NS + i] >= 2)) continue;\n" % MARK, name='patch cells')
        put("  idx = idx.slice(0, q);\n", "  %s if (HP) for (var ht = 0; ht < HP.T.length; ht++) { if (SCULPT_CARVE && HP.tl && HP.tl[(ht / 3) | 0] >= 2) continue; var hv = HP.T[ht]; idx[q++] = hv < 0 ? -1 - hv : HPn0 + hv; }\n" % MARK, before=True, name='patch tris')
        put("  // the layered skin's lookups (bakeSkinLayers)", "  %s if (HP) for (var hk2 = HPn0; hk2 < n; hk2++) { var hk3 = clamp(CAV[hk2] * 1.3, 0, 1); sss[hk2] = 0; col[hk2 * 3] = 1 - 0.32 * hk3; col[hk2 * 3 + 1] = 1 - 0.37 * hk3; col[hk2 * 3 + 2] = 1 - 0.37 * hk3; }\n" % MARK, before=True, name='patch colour')
        g_ = "      headPoint(z, THS[i]);\n"
        assert src.count(g_) == 1, 'grid loop anchor'
        src = src.replace(g_, "      if (P.sculpt) { HEADT.jj = j; HEADT.ii = i; } headPoint(z, THS[i]); HEADT.jj = -1; if (P.sculpt && HEADT.SV && NR === HEADT.gnr) { var sv_ = HEADT.SV[j * NS + i]; if (sv_) { OUT[0] += sv_[0]; OUT[1] += sv_[1]; OUT[2] += sv_[2]; } } /*sculpt grid*/\n")
        put("  EARS = EAR.grids(200, 44, 16);\n", "  %s if (P.sculpt) EARS = SCULPT_SD && SCULPT_SD.ear ? HEADT.ears.map(function (e, k) { var o = SCULPT_SD.ear[k], Pn = new Float32Array(e.P); for (var q = 0; q < Pn.length; q += 3) { Pn[q] += o[0] / HH; Pn[q + 1] -= o[2] / HH; Pn[q + 2] += o[1] / HH; } return Object.assign({}, e, { P: Pn }); }) : HEADT.ears;      // (the sculpt's ears, retopologized onto the creator's ear layout)\n" % MARK, name='ears')
        put("  var L = Object.assign({}, ORBIT_LIFE, o.life || {}), scale = o.scale || 1, tilt = o.tilt === undefined ? 0.092 : o.tilt;\n",
            "  %s if (P.sculpt) { L.brow_ahead = %.3f; L.cheek_behind = %.3f; }      // (the cornea 10 mm behind the brow's soft tissue and 3 mm ahead of the infraorbital rim's: Plastic Surgery Key, Infraorbital rim)\n" % (MARK, P['FACE_ORB'][0], P['FACE_ORB'][1]), name='orbit norms (head)')
    # 1. the paranasal face set back (faceRelief)
    put('    d += gauss(x, z, s * 0.235 * es, 0.53, 0.035, 0.085, 0.016);\n',
        '    %s if (x * s > 0 && %s) d -= %s * %.4f / 219 * sm(%.5f, %.5f, x * s) * Math.exp(-Math.pow(Math.max(0, x * s - %.5f) / %.5f, 2) - Math.pow((z - %.4f + %.4f * Math.max(0, x * s - %.5f)) / %.4f, 2));'
        '      // (the paranasal face set back: the alar crease behind the lip line, the band along the nasolabial fold)\n'
        % (MARK, SK, SK, P['MID_D'], P['MID_X0'] / 219, P['MID_X1'] / 219, P['MID_XC'] / 219, P['MID_SX'] / 219, P['MID_ZC'], P['MID_TAN'], P['MID_XC'] / 219, P['MID_SZ']), name='faceRelief')
    # 1 and 3. the wing's base back with the face; the floor and columella tilted up (the solid nose's W4)
    put('  var hP = zPrn - zSn, tanB = ',
        '  %s W4.cf0 -= %s * %.4f * %.3f * mm / alarHalf; W4.tilt += %s * %.3f;      // (the wing attached along the alar groove, never free behind; the floor tilted up)\n'
        % (MARK, SK, P['WING_BACK'], P['MID_D'], SK, P['TILT']), before=True, name='W4')
    g = '  var C = [0, ySn + 9 * mm, zSn + 15 * mm]'
    assert src.count(g) == 1, 'ray centre anchor'
    src = src.replace(g, '  %s var C = [0, ySn + (9 + %s * %.3f) * mm, zSn + 15 * mm]' % (MARK, SK, P['MID_D']))
    # 4. the dorsum's scoop
    k = '+ 4.2 * mm * Math.sin(Math.PI * tc) * Math.pow(tc, 1.5)'
    assert src.count(k) == 1, 'scoop anchor'
    src = src.replace(k, '+ (4.2 + %s * %.3f) * mm * Math.sin(Math.PI * tc) * Math.pow(tc, 1.5) /*sculpt scoop*/' % (SK, P['SCOOP'] - 4.2))
    # 2. the eye set deeper in the orbit
    put("  var L = Object.assign({}, ORBIT_LIFE, o.life || {}), scale = o.scale || 1, tilt = o.tilt === undefined ? 0.092 : o.tilt;\n",
        '  %s L.brow_ahead += %s * %.3f; L.cheek_behind += %s * %.3f;      // (the eye set deeper in the orbit)\n' % (MARK, SK, P['EYE_DEEP'], SK, P['EYE_DEEP']) + '  %s if (P.eyeScale) scale = P.eyeScale;      // (the whole eye scaled as one: ball, cornea, iris, both corners and so the lids, which take the opening\'s half-width)\n' % MARK + '  %s if (P.medial) L.medial = P.medial;      // (the inner corner set per face: its distance from the pupil is (0.5 - medial) of the pupils\' spacing; 0 keeps ORBIT_LIFE\'s 0.25)\n' % MARK, name='orbitSpec')
    # 6. the traced lids opened
    put('  if (P.lidTab && LID_TABLES[P.lidTab]) return LID_TABLES[P.lidTab][top ? 0 : 1];\n',
        '  %s if (%s && P.lidTab && LID_TABLES[P.lidTab]) { var kL = top ? %.4f : %.4f; if (kL !== 1) { var cK = P.lidTab + top + kL; if (!LID_CACHE[cK]) LID_CACHE[cK] = LID_TABLES[P.lidTab][top ? 0 : 1].map(function (v) { return v * kL; }); return LID_CACHE[cK]; } }      // (the traced lids opened to the norms\' MRD1 and MRD2)\n'
        % (MARK, SK, P['LID_K'][0], P['LID_K'][1]), before=True, name='lid table')
    if P.get('BROW_FOLLOW', 1):
        assert src.count(BR0) == 1, 'brow anchor'
        src = src.replace(BR0, BR1)
    return src


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('file'); ap.add_argument('--out'); ap.add_argument('--params', default='{}'); ap.add_argument('--neutral', action='store_true', help='start from DEFAULTS (no change) instead of FINAL')
    a = ap.parse_args()
    P = dict(DEFAULTS if a.neutral else FINAL); P.update(json.loads(a.params))
    s = open(a.file).read()
    out = patch(s, P)      # (patched first, so a failed anchor leaves the file as it was)
    open(a.out or a.file, 'w').write(out)
