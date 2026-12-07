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
            'WING_BACK': 1.0, 'EYE_DEEP': 0.0, 'TILT': 0.0, 'SCOOP': 4.2, 'LID_K': [1.0, 1.0], 'GRADE_TOP': 0.39, 'TIP': 0, 'TIP_SNPRN': 19.0, 'TIP_COL': 15.0, 'TIP_CL': 40.0, 'TIP_LOB': 0.3333, 'TIP_R': 0.0, 'LOFT': 0, 'PRESET': 'Warden'}
FINAL = dict(DEFAULTS, GRADE_TOP=0.47, MID_D=8.0, MID_TAN=1.0, EYE_DEEP=3.5, TILT=7.0, SCOOP=0.0, LID_K=[1.174, 1.235])
LOFT = {'radix': 1.2, 'supratip': 1.5, 'scoop': 0.0, 'kbreak': 1.5, 'ksupra': 3.0, 'w1': [3.8, 4.2], 'w3': [5.8, 6.8],
        'colw': 3.0, 'show': 3.0, 'foot': 1.0, 'tipw': 0, 'fab': 2.0, 'ala': [3.6, 9.5, 4.6], 'alau': 5.6, 'alaf': 0.55,
        'kala': 1.5, 'kparts': 2.5, 'kface': 2.5, 'radfade': 6.0, 'colgap': 0.8, 'wall': 1.8, 'nback': 2.0, 'nwall': 2.5,
        'nlen': 10.8, 'nwid': 6.0, 'naxis': 25.0, 'nup': 4.5, 'hfk': 0.8, 'sidefall': 3.0, 'kbase': 1.0}
MARK = '/* sculpt study (apply-sculpt-study.py) */'
SK = '(P.sculpt || 0)'      # the preset's own switch: 1 in the Warden, 0 (no change) in every other face


def patch(src, P):
    """Rebuild every sculpt-study line from the original text, then lay them in with P's values."""
    src = '\n'.join(l for l in src.split('\n') if MARK not in l or 'var C = [0, ySn' in l or '/*sculpt' in l)
    src = re.sub(re.escape(MARK) + r' var C = \[0, ySn \+ \(9 \+ \(P\.sculpt \|\| 0\) \* -?[0-9.]+\) \* mm', 'var C = [0, ySn + 9 * mm', src)
    src = re.sub(r'\+ \(4\.2 \+ \(P\.sculpt \|\| 0\) \* -?[0-9.]+\) \* mm \* Math.sin\(Math.PI \* tc\) \* Math.pow\(tc, 1.5\) /\*sculpt scoop\*/', '+ 4.2 * mm * Math.sin(Math.PI * tc) * Math.pow(tc, 1.5)', src)
    src = re.sub(r', sculpt: 1 /\*sculpt\*/', '', src)
    src = re.sub(r'sm\([0-9.]+, 0\.375, z\)\) / dens; /\*sculpt grade\*/', 'sm(0.39, 0.375, z)) / dens;', src)

    def put(anchor, text, before=False, name=''):
        nonlocal src
        assert src.count(anchor) == 1, name + ' anchor'
        src = src.replace(anchor, text + anchor if before else anchor + text)

    # the switch: a mesh setting, 0 by default, 1 in the preset
    put("var P = JSON.parse(JSON.stringify(DEFAULTS));\n", "%s Object.assign(DEFAULTS, { sculpt: 0 });      // (the sculpt study's nose and eyes: apply-sculpt-study.py; 1 in the %s preset)\n" % (MARK, P['PRESET']), before=True, name='defaults')
    put("function gauss(x, z, x0, z0, sx, sz, amp)", "%s MESH_KEYS.push('sculpt');\n" % MARK, before=True, name='mesh keys')
    put("function applyFace(nm) {\n", "%s FACE_KEYS.push('sculpt');      // (back to 0 in a face that leaves it out)\n" % MARK, before=True, name='face keys')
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
        '  %s L.brow_ahead += %s * %.3f; L.cheek_behind += %s * %.3f;      // (the eye set deeper in the orbit)\n' % (MARK, SK, P['EYE_DEEP'], SK, P['EYE_DEEP']), name='orbitSpec')
    # 6. the traced lids opened
    put('  if (P.lidTab && LID_TABLES[P.lidTab]) return LID_TABLES[P.lidTab][top ? 0 : 1];\n',
        '  %s if (%s && P.lidTab && LID_TABLES[P.lidTab]) { var kL = top ? %.4f : %.4f; if (kL !== 1) { var cK = P.lidTab + top + kL; if (!LID_CACHE[cK]) LID_CACHE[cK] = LID_TABLES[P.lidTab][top ? 0 : 1].map(function (v) { return v * kL; }); return LID_CACHE[cK]; } }      // (the traced lids opened to the norms\' MRD1 and MRD2)\n'
        % (MARK, SK, P['LID_K'][0], P['LID_K'][1]), before=True, name='lid table')
    return src


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('file'); ap.add_argument('--out'); ap.add_argument('--params', default='{}'); ap.add_argument('--neutral', action='store_true', help='start from DEFAULTS (no change) instead of FINAL')
    a = ap.parse_args()
    P = dict(DEFAULTS if a.neutral else FINAL); P.update(json.loads(a.params))
    s = open(a.file).read()
    open(a.out or a.file, 'w').write(patch(s, P))
