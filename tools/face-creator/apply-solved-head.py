#!/usr/bin/env python3
"""The accepted solved face drawn in the Face Creator page (John 2026-12-18: "This is old face again", "now our new
one", "Yes"). Writes a SEPARATE page; the page it reads is not changed.

The accepted Warden is the whole-face solve (eye_mould -> face_outline -> face_planes -> perioral_fat -> face_solve,
docs/clothing-solvers/face-midface-constraints-retrospective.md), baked as a mesh: mould_geo_final.json (`nt`: the
re-cut head, 71,677 points; `eyes`: both eyeballs, 6,543 points each, set 1.7 mm further forward). It is in the page's
own frame and units (it was solved from the page's dump-geo.cjs output). No page loaded it: the page drew the
retopologized head from its blend shapes (apply-new-topology.py, 52,896 points) and its own eyes.

Here the new-topology machinery carries it. The baked head replaces the new mesh's rest shape (NT.v0, no blend shapes,
so the sliders do not move it: it is the Warden's solve), its triangles replace the index, and every baked point is
bound to the old head's surface as the page binds its new topology: the solve kept the page's points in order and
added the eye's re-cut rings after them, so the kept points keep the page's own binding and the added ones take their
nearest kept point's, so the skin shader's per-vertex layers (uv, paint, light bake, masks) are carried onto it the way they are
carried onto the new topology. The eyeballs take the baked positions (same vertex order, matched by side).

The lashes and brows are grown on the solved face itself (solvedStrands) by the page's own rules: lidLines finds
the solved lids' wet line and lash line, growBrowStrands lays the brow field on the solved skin, and the liner and the
lower margin's texture are measured on the solved lids too.

    python3 apply-solved-head.py PAGE.html SOLVED_GEO.json OUT.html
"""
import base64, json, sys
import numpy as np


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


CONJ_TINT, CAR_TINT = [0.98, 0.32, 0.22], [0.63, 0.39, 0.31]      # PROVISIONAL, linear, lining over lit lid skin, measured on John's photo of 2026-12-18 (medians of 10 px patches): caruncle (186, 112, 81) and lower-lid skin (229, 172, 140) in the light; the plica (136, 50, 33) lies in shade, corrected by the white beside it in the same shade (86, 60, 45) against the lit white (146, 119, 89). Were [0.95, 0.80, 0.82] and [0.82, 0.52, 0.54], which left the caruncle the lid's grey (149 against 152)
LID_EDGE_TINT = 0.35      # PROVISIONAL: the lining's share in the lid edge's back rows away from the corner
MARGIN_SHEEN = (0.45, 0.45, 0.45, 0.45, 0.25, 0.0)      # PROVISIONAL: the wet-finish weight on the lid margin's six rows, back edge to front edge. The margin carries the meibomian glands' openings and their oil (Knop 2011, PMC3077527), so it is smoother than lid skin and takes a soft highlight that stops at its front edge; the weights are by eye, no measured gloss was found
WET_ROUGH = 0.03      # the lining is under the same tear film as the eyeball: the page's eye material's roughness
OCC_RAD, OCC_DIRS, OCC_FLOOR = 4.0, 96, 0.2      # PROVISIONAL: rays shorter than this many mm shade a point (the lacus is about 4 x 5 mm); directions over the sphere; the darkest a point goes


KEY_DIR, KEY_CONE, KEY_N, SHADE_AMB = [-9.8, 16.2 - 0.5 * 8.6, 18.4], 4.0, 12, 0.3      # the page's key light as the Warden's rig sets it (read off the running page: position (-9.8, 16.2, 18.4) less its target at half the head's height, page units); PROVISIONAL: the cone of rays round it in degrees (a soft edge) and their count; the share of light left in the lid's shadow (John's photo: the white under the lid is 0.24 to 0.32 of the white in the light)


def corner_occlusion(V, Fi, eyes, o, vn, cache, tag=''):
    """the shade the lids' and the corner's curves give: for each point o (mm) with normal vn, (the share of its sky
    hemisphere, cosine weighted, open within OCC_RAD mm; the share of the key light's cone that reaches it). Ambient
    occlusion as Landis 2002 ("Production-Ready Global Illumination", SIGGRAPH course 16), and a traced shadow for the
    key. The page draws without tracing rays and its shadow map's bias (0.76 mm) is wider than a lid's overhang, so the
    lining under the lid and the iris under the lid's edge were lit like the open cheek (John 2026-12-18, with a
    photo). Traced once here against the skin and the eyeballs round the eyes, stored per point; cached on the geometry"""
    import hashlib, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'face')); import fast as _fast
    KP = 219 / 8.6; key = hashlib.sha1(V.tobytes() + Fi.tobytes() + b''.join(e.tobytes() for e, _ in eyes) + np.asarray(o).tobytes() + repr((OCC_RAD, OCC_DIRS, KEY_DIR, KEY_CONE, KEY_N)).encode()).hexdigest()[:16]
    fn = os.path.join(cache, 'occ-%s%s.npy' % (tag, key)) if cache else None
    if fn and os.path.exists(fn): return np.load(fn)
    P = V.astype(float) * KP; F = Fi.reshape(-1, 3).astype(np.int64); cs = [e.astype(float).mean(0) * KP for e, _ in eyes] or [np.asarray(o, float).mean(0)]
    near = np.zeros(len(P), bool)
    for c in cs: near |= np.linalg.norm(P - c, axis=1) < 45.0
    Fl = F[near[F].all(1)]; off = len(P); Vs = [P]; Fs = [Fl]
    for e, f in eyes: Vs.append(e.astype(float) * KP); Fs.append(np.asarray(f).reshape(-1, 3).astype(np.int64) + off); off += len(e)
    Va = np.concatenate(Vs); Fa = np.concatenate(Fs); o = np.asarray(o, float) + vn * 0.03

    def open_share(D, far, floor_cos):
        num = np.zeros(len(o)); den = np.zeros(len(o))
        for d in D:
            cw = vn @ d; m = cw > floor_cos
            if not m.any(): continue
            loc, ri, _ = _fast.rays(Va, Fa, o[m], d, multiple_hits=True); hit = np.zeros(int(m.sum()), bool)
            if len(ri): t = (loc - o[m][ri]) @ d; ok = (t > 1e-4) & (t < far); hit[ri[ok]] = True
            w_ = np.maximum(cw[m], 0.05) if floor_cos < 0 else cw[m]; den[m] += w_; num[m] += w_ * ~hit
        return np.where(den > 0, num / np.maximum(den, 1e-9), 1.0)
    k = np.arange(OCC_DIRS) + 0.5; ph = np.arccos(1 - 2 * k / OCC_DIRS); th = np.pi * (1 + 5 ** 0.5) * k; D = np.c_[np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)]
    ao = open_share(D, OCC_RAD, 0.05)
    L = np.array(KEY_DIR, float); L /= np.linalg.norm(L); a_ = np.cross(L, [0, 1., 0]); a_ /= np.linalg.norm(a_); b_ = np.cross(L, a_); rc = np.tan(np.radians(KEY_CONE))
    kk = np.arange(KEY_N) + 0.5; rr = rc * np.sqrt(kk / KEY_N); tt = np.pi * (1 + 5 ** 0.5) * kk; DL = L + rr[:, None] * (np.cos(tt)[:, None] * a_ + np.sin(tt)[:, None] * b_); DL /= np.linalg.norm(DL, axis=1)[:, None]
    kv = open_share(DL, 60.0, -2.0)      # (a point turned from the key is the page's own to darken: only what stands in the way counts here)
    out = np.stack([ao, kv], 1)
    if fn: os.makedirs(cache, exist_ok=True); np.save(fn, out)
    return out


def main(page, solved, out, nt_table='tools/face-creator/blender-head/new_topology_shapes.json'):
    S = json.load(open(solved))
    LACRIMAL = float(((S.get('info') or {}).get('params') or {}).get('lacrimal', 0) or 0) > 0      # (the head was built with the margin's lacrimal part: eye_region lacrimal=1)
    V = np.array(S['nt']['v'], np.float32).reshape(-1, 3); Fi = np.array(S['nt']['f'], np.uint32)
    # the solve kept the new topology's points in order (its first n points are the page's own, moved) and added the
    # eye's re-cut rings after them. The page's own points keep the page's own binding, so each layer (the lip red, the
    # light bake) moves with its point: a nearest-point binding left the lip paint where the lips used to be (John,
    # "Mouth is messed up"). The added points take the binding of the nearest kept point.
    NTJ = json.load(open(nt_table)); n = NTJ['n']; dec = lambda k, T: np.frombuffer(base64.b64decode(NTJ[k]), T)
    t = np.zeros(len(V), np.uint32); w = np.zeros((len(V), 2), np.float32)
    t[:n] = dec('f', '<u4'); w[:n] = dec('w', '<f4').reshape(-1, 2)
    from scipy.spatial import cKDTree
    dd, k = cKDTree(V[:n]).query(V[n:]); t[n:] = t[k]; w[n:] = w[k]
    print('solved head', len(V), 'points', len(Fi) // 3, 'triangles:', n, 'keep the page binding;', len(V) - n, 'added points take their nearest kept point (median %.2f, max %.2f mm away)' % (np.median(dd) * 25.07, dd.max() * 25.07))
    eyes = [np.array(e['v'], np.float32).reshape(-1, 3) for e in S['eyes']]
    # the caruncle's body stood on the lacus's floor as the whole chain left it (eye_region carBody=1 lays the eye mesh's
    # caruncle grid as the plica and a sunk floor, and names the body in info.corner_parts; face_solve then lifts the
    # skin's floor there about 1.3 mm). The floor is the median height of the conjunctiva's sheet under the body
    KP = 219 / 8.6
    for cp in (S.get('info') or {}).get('corner_parts') or []:
        ev = [e for e in eyes if np.sign(e[:, 0].mean()) == np.sign(cp['c'][0])][0]; lt = [t for t in (S.get('info') or {}).get('lid_tag') or [] if np.sign(V[t['i0'] + t['wet'] * t['nth'], 0]) == np.sign(cp['c'][0])][0]
        cc, e_, v_ = (np.array(cp[k]) for k in 'cev'); a_, b_, h_ = cp['ax']; Sh = V[lt['i0']:lt['i0'] + lt['wet'] * lt['nth']].astype(float) * KP; dS = np.hypot((Sh - cc) @ e_, (Sh - cc) @ v_)
        zs0 = float(np.median(Sh[dS < max(0.6 * min(a_, b_), 0.8), 2])); G = ev[-cp['n']:].astype(float) * KP; q = 1 - (((G - cc) @ e_) / a_) ** 2 - (((G - cc) @ v_) / b_) ** 2
        G[:, 2] = np.where(q > 0, np.maximum(G[:, 2], zs0 - cp['sink'] + (h_ + cp['sink']) * np.sqrt(np.clip(q, 0, 1))), G[:, 2]); ev[-cp['n']:] = (G / KP).astype(np.float32)
        print('caruncle side %+d stood on the floor at %.2f mm over its laid plane' % (cp['side'], zs0 - cc[2]))
    eord = list(np.argsort([e[:, 0].mean() for e in eyes])); eyes = sorted(eyes, key=lambda e: e[:, 0].mean())      # (left of the page first: x < 0)
    J = dict(n=len(V), v0=b64(V), index=b64(Fi), f=b64(t), w=b64(w), eyeL=b64(eyes[0]), eyeR=b64(eyes[1]), ne=len(eyes[0]))
    lids = (S.get('info') or {}).get('lid_tag') or []
    tags = (S.get('info') or {}).get('conj_tag') or []
    if tags:      # (the conjunctiva's sheet and the caruncle, tagged by eye_region: a tint per point)
        cj = np.zeros(len(V), np.float32); cr = np.zeros(len(V), np.float32)
        for t in tags:
            # the lining shows only at the inner corner, where the lid's edge stands off the eyeball over the lacus. Along
            # the rest of the lid the sheet's first 0.3 mm is the tear meniscus on the cornea, clear, and the rest lies
            # under the ball: tinted and wet it showed as a red strip over the iris. Weight by column: how far the wet
            # row stands off the eyeball's sphere (0 at 0.4 mm, 1 at 1.2 mm)
            nth = 180; rows = t['n'] // nth; wet = V[t['i0'] + (rows - 1) * nth:t['i0'] + rows * nth].astype(float) * (219 / 8.6)
            ev = [e for e in eyes if np.sign(e[:, 0].mean()) == np.sign(wet[:, 0].mean())][0].astype(float) * (219 / 8.6); bk = ev[ev[:, 2] < np.median(ev[:, 2])]
            x_ = np.linalg.lstsq(np.c_[2 * bk, np.ones(len(bk))], (bk ** 2).sum(1), rcond=None)[0]; ce = x_[:3]; re = np.sqrt(x_[3] + ce @ ce)
            import trimesh; ei_ = [k_ for k_, e in enumerate(eyes) if np.sign(e[:, 0].mean()) == np.sign(wet[:, 0].mean())][0]; em_ = trimesh.Trimesh(ev, np.array(S['eyes'][eord[ei_]]['f']).reshape(-1, 3), process=False)
            u_ = (trimesh.proximity.closest_point(em_, wet)[1] > 0.6).astype(float);      # (off the eyeball itself, cornea and all: against the plain sphere the lid's edge over the cornea counted as the corner and the lining showed red over the iris)
            u_ = u_; u_ = np.max([np.roll(u_, k_) for k_ in range(-8, 9)], 0); u_ = np.mean([np.roll(u_, k_) for k_ in range(-2, 3)], 0); wc_ = np.tile(u_, rows)      # (the corner's columns, and 16 degrees to each side: the lining's flanks are the same tissue. Fading by the stand-off itself left the flanks skin coloured, the white John circled)
            cj[t['i0']:t['i0'] + t['n']] = np.array(t['conj']) * wc_; cr[t['i0']:t['i0'] + t['n']] = np.array(t['car']) * wc_
        for t_ in lids:      # (the lid edge's back part is lining too, wet and red all along both lids: the skin ends at the mucocutaneous junction, behind the gland openings on the margin (Knop 2011, PMC3077527). The wet row whole, the margin's middle row half)
            sl0 = slice(t_['i0'] + t_['wet'] * t_['nth'], t_['i0'] + (t_['wet'] + 1) * t_['nth']); sl1 = slice(t_['i0'] + (t_['wet'] + 1) * t_['nth'], t_['i0'] + (t_['wet'] + 2) * t_['nth'])
            cj[sl0] = np.maximum(cj[sl0], LID_EDGE_TINT); cj[sl1] = np.maximum(cj[sl1], 0.5 * LID_EDGE_TINT)      # (kept light: at full weight the upper edge showed as red stripes over the iris; John 2026-12-18 on the pale band there: "in a good way it feels real")
        J['conj'] = b64(cj); J['car'] = b64(cr)
        shn = np.zeros(len(V), np.float32)
        for t_ in lids:
            for k_, w_ in enumerate(MARGIN_SHEEN): shn[t_['i0'] + (t_['wet'] + k_) * t_['nth']:t_['i0'] + (t_['wet'] + k_ + 1) * t_['nth']] = w_
        J['sheen'] = b64(shn)
        if '--dump-tags' in sys.argv: np.savez(out + '.tags.npz', conj=cj, car=cr)      # (for the traced reference: tools/face-creator/eye_truth.py)
    if lids: J['lid'] = lids      # (the lid margins' own rows, tagged by eye_region: the wet row, the lash row and the corners' columns)
    occ = np.array(S['nt']['occ'], np.float32) if 'occ' in S['nt'] else None      # (shut-in shade for added cavities, the nostrils: nose_patch.py)
    if lids:      # (and the inner corners: the lining and the lid margins shade themselves, corner_occlusion)
        import os, time; t0 = time.time()
        sel = np.zeros(len(V), bool)
        for t_ in lids: sel[t_['i0']:t_['i0'] + (t_['lash'] + 1) * t_['nth']] = True
        import trimesh
        pts = np.flatnonzero(sel); eraw = [(np.array(e['v'], np.float32).reshape(-1, 3), np.array(e['f'])) for e in S['eyes']]; KPm = 219 / 8.6; cdir = os.path.join(os.path.dirname(os.path.abspath(out)), 'cache')
        vnA = trimesh.Trimesh(V.astype(float) * KPm, Fi.reshape(-1, 3), process=False).vertex_normals[pts]
        sh = corner_occlusion(V, Fi, eraw, V[pts].astype(float) * KPm, vnA, cdir); ao = sh[:, 0]; lit = SHADE_AMB * ao + (1 - SHADE_AMB) * sh[:, 1]
        aoA = np.ones(len(V), np.float32); aoA[pts] = ao; J['ao'] = b64(aoA)      # (the open share itself, for the baked ambient light: the added points take their nearest kept point's bake, which is the open cheek's or lid's)
        occ = np.ones(len(V), np.float32) if occ is None else occ; occ[pts] *= np.maximum(lit, OCC_FLOOR * 0.5).astype(np.float32)
        print('lining and lid edges: %d points, open share median %.2f, key reaches median %.2f, least %.2f, %.1f s' % (len(pts), np.median(ao), np.median(sh[:, 1]), sh[:, 1].min(), time.time() - t0))
        # the eyeballs under the lids' curves: the same two shares on each eyeball point (against the skin only: the ball
        # is convex), into its colour. The page's own shadow on the eyes is switched off below, so it is not laid twice
        t0 = time.time(); esh = []; enr = []
        for e_, f_ in eraw:
            me = trimesh.Trimesh(e_.astype(float) * KPm, np.asarray(f_).reshape(-1, 3), process=False); ce = me.vertices.mean(0); ne = me.vertex_normals.copy(); ne[((me.vertices - ce) * ne).sum(1) < 0] *= -1
            she = corner_occlusion(V, Fi, [], me.vertices, ne, cdir, 'eye-'); ls_ = SHADE_AMB * she[:, 0] + (1 - SHADE_AMB) * she[:, 1]; ed_ = me.edges_unique
            for _ in range(3):      # (the shade is traced per point of a mesh about 0.4 mm apart: its edge stepped like a saw along the lid. Three passes of the neighbours' mean, a blur of about one edge)
                acc = np.zeros(len(ls_)); cnt = np.zeros(len(ls_)); np.add.at(acc, ed_[:, 0], ls_[ed_[:, 1]]); np.add.at(acc, ed_[:, 1], ls_[ed_[:, 0]]); np.add.at(cnt, ed_[:, 0], 1); np.add.at(cnt, ed_[:, 1], 1); ls_ = 0.5 * ls_ + 0.5 * acc / np.maximum(cnt, 1)
            esh.append(ls_.astype(np.float32)); enr.append(ne)
        order = np.argsort([e_[:, 0].mean() for e_, _ in eraw]); J['eyeShadeL'] = b64(esh[order[0]]); J['eyeShadeR'] = b64(esh[order[1]])
        print('eyeballs: lit share over the front (within 30 degrees of forward) median %.2f, least %.2f, %.1f s' % (np.median(np.concatenate([x[n_[:, 2] > 0.87] for x, n_ in zip(esh, enr)])), min(x[n_[:, 2] > 0.87].min() for x, n_ in zip(esh, enr)), time.time() - t0))
    if occ is not None: J['occ'] = b64(occ)
    s = open(page).read(); MARK = '/* @@SOLVED_HEAD@@ */'
    assert MARK not in s, 'already applied'
    a = "window.__nt = { NT: NT, mesh: ntMesh, sync: newTopoSync, shape: newTopoShape };\n"
    assert s.count(a) == 1, 'needs apply-new-topology.py first'
    s = s.replace(a, a + """%s var SOLVED = %s;
(function () { var dec = function (b, T) { var s = atob(b), u = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };
  NT.f = dec(SOLVED.f, Uint32Array); NT.w = dec(SOLVED.w, Float32Array); NT.v0 = dec(SOLVED.v0, Float32Array); NT.shapes = []; NT.sk = null;
  ntMesh.geometry = new THREE.BufferGeometry(); ntMesh.geometry.setIndex(new THREE.BufferAttribute(dec(SOLVED.index, Uint32Array), 1));
  SOLVED.eyes = [dec(SOLVED.eyeL, Float32Array), dec(SOLVED.eyeR, Float32Array)]; if (SOLVED.occ) NT.occ = dec(SOLVED.occ, Float32Array); if (SOLVED.ao) NT.ao = dec(SOLVED.ao, Float32Array); if (SOLVED.conj) { NT.conj = dec(SOLVED.conj, Float32Array); NT.car = dec(SOLVED.car, Float32Array); } if (SOLVED.sheen) NT.sheen = dec(SOLVED.sheen, Float32Array); window.__solved = SOLVED; })();      // (the accepted solved Warden: apply-solved-head.py)
function solvedEyes() {      // the eyeballs where the solve set them (same vertex order; matched by side). The bake holds them in the world frame (dump-geo applies each mesh's matrixWorld), so they are taken back into the mesh's own frame
  var Mi = new THREE.Matrix4(), v = new THREE.Vector3();
  eyeMeshes.forEach(function (m) { var g = m.geometry, pa = g.attributes.position; if (!pa || pa.count !== SOLVED.ne || g.userData.solved) return; var sx = 0; for (var j = 0; j < pa.count; j++) sx += pa.getX(j);
    m.updateWorldMatrix(true, false); Mi.copy(m.matrixWorld).invert(); var E = SOLVED.eyes[sx < 0 ? 0 : 1];
    for (var i = 0; i < pa.count; i++) { v.set(E[i * 3], E[i * 3 + 1], E[i * 3 + 2]).applyMatrix4(Mi); pa.setXYZ(i, v.x, v.y, v.z); }
    if (SOLVED.eyeShadeL) { var SHd = (function (b) { var q = atob(b), u = new Uint8Array(q.length); for (var z = 0; z < q.length; z++) u[z] = q.charCodeAt(z); return new Float32Array(u.buffer); })(sx < 0 ? SOLVED.eyeShadeL : SOLVED.eyeShadeR), ca = g.attributes.color; if (ca && SHd.length === ca.count) { for (var i2 = 0; i2 < ca.count; i2++) ca.setXYZ(i2, ca.getX(i2) * SHd[i2], ca.getY(i2) * SHd[i2], ca.getZ(i2) * SHd[i2]); ca.needsUpdate = true; m.receiveShadow = false; } }      /* @@SOLVED_HEAD@@ the lids' traced shade on the eyeball (corner_occlusion); the page's own shadow off, so it is not laid twice */
    pa.needsUpdate = true; g.computeVertexNormals(); g.computeBoundingSphere(); g.userData.solved = true; }); }
""" % (MARK, json.dumps(J)))
    b = "eyeMeshes.forEach(function (m, k) { m.geometry = M.eyeGeos[k]; });"
    n = s.count(b); assert n == 2, n
    s = s.replace(b, b + " solvedEyes();")
    c = "  growLashStrands(geo, S, EF, list); growBrowStrands(S, list);\n"
    assert s.count(c) == 1, 'strand anchor'
    s = s.replace(c, c + "  solvedStrands(list);      /* @@SOLVED_HEAD@@: the hairs set on the solved face */\n")
    s = s.replace("function solvedEyes() {", """function solvedStrands(list) {      // the lashes and brows grown on the solved face itself, by the page's own rules: lidLines finds the solved lids' wet line and lash line, growBrowStrands lays the brow field on the solved skin. Moving the old head's hairs by the skin's move left the upper lashes a median 2.7 mm off the new lid, because the solve re-cut the lid edge and no kept point follows it
  var ng = ntMesh.geometry; if (!NT.ok || !ng.attributes.position || !ng.attributes.uv) { window.__solvedStrands = { grown: false }; return; }
  solvedEyes(); if (!ng.attributes.normal) ng.computeVertexNormals();
  // (the solved lids go on past the margin as the lining tucked behind the ball, up to 2.6 mm inside it; the page's skin
  // finder averages the points near a spot, so at the thin margin it mixed the lid's front with that lining and set
  // the upper lashes' roots up to 2 mm off the skin. The hairs see only the skin outside the ball: points more than
  // 0.5 mm inside it, the wet line's own limit in lidLines, are moved out of the finder's reach)
  // (and the solve's re-cut dropped the old lid-edge points from its triangles but kept them in the point list, where
  // they stayed about 2 mm above the new lid: the lateral upper lash line was read off them. Points no triangle uses are
  // moved out of reach too)
  var EF = strandEyeFits(), MM0 = BLENDER_HEAD.scale, src = ng.attributes.position.array, pos = new Float32Array(src), hid = 0, used = new Uint8Array(src.length / 3), ix = ng.index.array;
  for (var u = 0; u < ix.length; u++) used[ix[u]] = 1;
  for (u = 0; u < used.length; u++) if (!used[u]) { pos[u * 3 + 1] = -1e3; hid++; }
  // (where eye_region tagged its rows the hairs go by the tags, not by the gap: the conjunctiva's sheet is hidden by
  // its tag, and the margin's rows, wet line to lash line, are never hidden. The gap is measured from the eye mesh's
  // mean point in 2 deg bins, good to about 0.2 mm at the limbus, where the lower lid's wet row (0.15 mm off the
  // ball) read as inside it: 56 of the lower lid's 76 columns were hidden and its lashes grew from 20)
  var prot = new Uint8Array(pos.length / 3); (SOLVED.lid || []).forEach(function (t) { for (var q = (t.i0 + t.wet * t.nth); q < t.i0 + (t.lash + 1) * t.nth; q++) prot[q] = 1; });
  if (NT.conj && SOLVED.lid) for (u = 0; u < prot.length; u++) if (NT.conj[u] >= 1 && !prot[u] && pos[u * 3 + 1] > -100) { pos[u * 3 + 1] = -1e3; hid++; }
  for (var i = 0; i < pos.length / 3; i++) if (!prot[i]) EF.forEach(function (E) { var d = [pos[i * 3] - E.c[0], pos[i * 3 + 1] - E.c[1], pos[i * 3 + 2] - E.c[2]], r = Math.hypot(d[0], d[1], d[2]);
    if (r > 1e-9 && r < 20 * MM0 && r < E.radius([d[0] / r, d[1] / r, d[2] / r]) + 0.08 * MM0) { pos[i * 3 + 1] = -1e3; hid++; } });      // (was 0.5 mm inside the ball. With the conjunctiva's sheet solved in (eye_region sleeve=1) the lid runs on from its wet row onto the ball, within 0.06 mm of it; the wet row itself stands 0.15 mm off (lid_seat.FILM), so 0.08 mm keeps the wet row and hides the sheet)
  var g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); ['normal', 'uv'].forEach(function (k) { g.setAttribute(k, ng.attributes[k]); });
  // (the skin finder fits a plane to the points round a spot with a 0.88 mm Gaussian; the solved upper lid's lateral
  // third is a thin margin, about 1 mm from wet line to front, so that kernel took in the lid's front and threw the
  // lash line 2 mm out into the air there. The lashes use a kernel well inside the margin's width (the margin is
  // about 2 mm, Wolff's Anatomy of the Eye and Orbit): 0.3 mm, PROVISIONAL. The brows keep the page's own.)
  var S = strandSurface(g), SL = strandSurface(g, 0.012), L = [];
  LID_TAG = SOLVED.lid || null; growLashStrands(g, SL, EF, L); LID_TAG = null; growBrowStrands(S, L);
  list.length = 0; L.forEach(function (h) { list.push(h); });
  NT.keep = NT.keep || {}; ['aMarg', 'aLiner'].forEach(function (k) { ng.setAttribute(k, g.attributes[k]); NT.keep[k] = 1; });      // (the liner and the lower margin's texture measured on the solved lids too: the sync no longer copies the old head's)
  window.__solvedStrands = { grown: true, hidden: hid, lids: window.__lidLines }; }
function solvedEyes() {""")
    o = "if (k === 'normal' || k === 'position' || NT.ver[k] === a.version) return;"
    assert s.count(o) == 1, 'sync anchor'
    s = s.replace(o, "if (k === 'normal' || k === 'position' || NT.ver[k] === a.version || (NT.keep && NT.keep[k])) return;")
    o = "      for (var c = 0; c < sz; c++) dst[o + c] = w0 * src[p0 + c] + w1 * src[p1 + c] + w2 * src[p2 + c]; }\n"
    assert s.count(o) == 1, 'sync colour anchor'
    s = s.replace(o, o + "    if (k === 'color' && NT.occ) for (var i = 0; i < n; i++) { dst[i * 3] *= NT.occ[i]; dst[i * 3 + 1] *= NT.occ[i]; dst[i * 3 + 2] *= NT.occ[i]; }      // (cavities the solve added shade themselves)\n"
                  + "    if (k === 'skinAmb' && NT.ao) for (var i = 0; i < n; i++) { dst[i * 3] *= NT.ao[i]; dst[i * 3 + 1] *= NT.ao[i]; dst[i * 3 + 2] *= NT.ao[i]; }      // (the baked ambient light reaches a point by its open share of the sky: corner_occlusion, apply-solved-head.py)\n"
                  + "    if (k === 'color' && NT.conj) for (var i = 0; i < n; i++) { var wc = NT.conj[i], wk = NT.car[i]; if (!wc && !wk) continue; for (var c = 0; c < 3; c++) { var m = 1 + (CONJ_TINT[c] - 1) * wc; m = m + (CAR_TINT[c] - m) * wk; dst[i * 3 + c] *= m; } }      // (the conjunctiva and the caruncle: the skin's colour times a tint, apply-solved-head.py)\n")
    s = s.replace("function solvedEyes() {", "var LID_TAG = null; var CONJ_TINT = %s, CAR_TINT = %s;      /* @@SOLVED_HEAD@@ tints over the skin's colour: conjunctiva [0.74, 0.50, 0.46] and caruncle [0.62, 0.30, 0.28] (eye_face.CORNER) over the skin's mean; PROVISIONAL until the swatch check */\nfunction solvedEyes() {" % (json.dumps(CONJ_TINT), json.dumps(CAR_TINT)), 1)
    # the solved lids meet at the corners along a short upright wall (the re-cut rings), where the page's corner pick,
    # the single most medial and most lateral wet point, lands at the wall's top or bottom by chance: the lower lash
    # line then climbed the wall and its lashes grew into the eye (31% of lash points under the skin, 117 in the ball).
    # Here each corner is the middle of the wall (the wet points within CORNER_BAND of the extreme), and each lid's
    # path stops where the wet line turns steeper than WALL_DEG: the canthal wall is no lid margin, and lashes grow
    # only on the margin (Aumond and Bitton 2018). Both numbers PROVISIONAL, set from the measured solved corners.
    # the wet line and the lash line are the solve's own rows where eye_region tagged them (info.lid_tag). The page's
    # search takes, bin by bin, the lid point nearest the eye's axis within 0.9 mm of the ball, then walks out until the
    # skin faces forward. Measured on the coupled lids (sleeve=1): the "wet line" it found stood 0.5 mm off the ball,
    # half way up the margin, and the walk stopped at once on the upper lid (margin 0.1 mm against the 2 mm built), so
    # the upper lashes grew out of the middle of the margin; on the lower lid it found 0.5 mm of margin, on both heads.
    # With the tag each column gives its wet point, its lash point (the margin's front lip) and the rows between.
    t0 = "  pts.sort(function (a, b) { return a.ph - b.ph; });"
    assert s.count(t0) == 1, 'pts anchor'
    s = s.replace(t0, """  var TG = null; if (LID_TAG) LID_TAG.forEach(function (t) { var j0 = (t.i0 + t.wet * t.nth) * 3, cx = 0; for (var j = 0; j < t.nth; j++) cx += pa[j0 + j * 3] - E.c[0]; if (Math.abs(cx / t.nth) < 8 * MM) TG = t; });      /* @@SOLVED_HEAD@@ the solve's own margin rows (eye_region lid_tag) */
  if (TG) { pts = []; for (var tj = 0; tj < TG.nth; tj++) { var wk = [], wl = 0, bad = false;
      for (var rw = TG.wet; rw <= TG.lash; rw++) { var to = (TG.i0 + rw * TG.nth + tj) * 3, tp = [pa[to], pa[to + 1], pa[to + 2]]; if (tp[1] < -100) bad = true; if (wk.length) wl += Math.hypot(tp[0] - wk[wk.length - 1][0], tp[1] - wk[wk.length - 1][1], tp[2] - wk[wk.length - 1][2]); wk.push(tp); }
      if (bad) continue; var tw = wk[0], tq = wk[wk.length - 1], td = [tw[0] - E.c[0], tw[1] - E.c[1], tw[2] - E.c[2]], tr = Math.hypot(td[0], td[1], td[2]), tn = [td[0] / tr, td[1] / tr, td[2] / tr];
      pts.push({ ph: Math.atan2(tn[1], tn[0] * sx), th: Math.acos(tn[2]), w: tw, dn: tn, width: wl, lash: tq, out: sNorm([tq[0] - tw[0], tq[1] - tw[1], tq[2] - tw[2]]), walk: wk, col: tj }); } }
""" + t0)
    c0 = "var iL = 0, iM = 0; pts.forEach(function (p, j) { if (p.w[0] * sx > pts[iL].w[0] * sx) iL = j; if (p.w[0] * sx < pts[iM].w[0] * sx) iM = j; });"
    assert s.count(c0) == 1, 'corner anchor'
    s = s.replace(c0, """var CORNER_BAND = 0.6 * MM, WALL_DEG = 55;      /* @@SOLVED_HEAD@@ corners at the wall's middle (apply-solved-head.py) */
  function cornerAt(sg) { var ex = -1e9; pts.forEach(function (p) { ex = Math.max(ex, sg * p.w[0] * sx); });
    var band = []; pts.forEach(function (p, j) { if (sg * p.w[0] * sx > ex - CORNER_BAND) band.push(j); });
    band.sort(function (a, b) { return pts[a].w[1] - pts[b].w[1]; }); return band[band.length >> 1]; }
  var iL = cornerAt(1), iM = cornerAt(-1);
  if (TG) pts.forEach(function (p, j) { if (p.col === TG.ex) iL = j; if (p.col === TG.en) iM = j; });      // (the solve's own corners)""")
    c1 = "  smooth(up); smooth(lo);"
    assert s.count(c1) == 1, 'smooth anchor'
    s = s.replace(c1, """  function trimWall(path) { var tw = Math.tan(WALL_DEG * Math.PI / 180), steep = function (a, b) { return Math.abs(b.w[1] - a.w[1]) > tw * Math.abs(b.w[0] - a.w[0]); };
    while (path.length > 4 && steep(path[0], path[1])) path.shift(); while (path.length > 4 && steep(path[path.length - 2], path[path.length - 1])) path.pop(); }
  trimWall(up); trimWall(lo);
""" + ("""  function trimLacrimal(path) { var m = pts[iM].w, dd = function (a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1], (a[2] || 0) - (b[2] || 0)); }, head = dd(path[0].w, m) < dd(path[path.length - 1].w, m), acc = Math.min(dd(path[0].w, m), dd(path[path.length - 1].w, m));
    while (path.length > 4 && acc < LAC_LEN) { var n = path.length; acc += head ? dd(path[0].w, path[1].w) : dd(path[n - 1].w, path[n - 2].w); if (head) path.shift(); else path.pop(); } }
  var LAC_LEN = 5.0 * MM; trimLacrimal(up); trimLacrimal(lo);      /* @@SOLVED_HEAD@@ the margin's lacrimal part, from the medial angle to the papilla (about 5 mm), bears no lashes: they run from the lateral angle to the papilla (eye_region lacrimal=1) */
""" if LACRIMAL else "") + c1)
    # a lash's root is set back from the lash line into the margin (its rows); on the solved lids the ball lies closer
    # under the margin, so that set-back put 104 roots up to 0.62 mm inside the ball. The root keeps the clearance the
    # page already gives every other point of a lash (the ball's radius + 0.15 mm).
    r0 = "var pr0 = S.project(sAdd(A.lash, A.out, -row * Math.min(A.width, 2 * MM))), p0 = pr0 ? pr0.q : A.lash;"
    assert s.count(r0) == 1, 'root anchor'
    s = s.replace(r0, r0 + """ (function () { var dv = [p0[0] - E.c[0], p0[1] - E.c[1], p0[2] - E.c[2]], dl = Math.hypot(dv[0], dv[1], dv[2]), dn = [dv[0] / dl, dv[1] / dl, dv[2] / dl], rr = E.radius(dn) + 0.15 * MM; if (dl < rr) p0 = [E.c[0] + dn[0] * rr, E.c[1] + dn[1] * rr, E.c[2] + dn[2] * rr]; })();      /* @@SOLVED_HEAD@@ root clear of the ball */""")
    k0 = "function strandSurface(geo) {"; assert s.count(k0) == 1, 'surface anchor'
    s = s.replace(k0, "function strandSurface(geo, hk) {      /* @@SOLVED_HEAD@@ hk: the kernel, for the solved lids' thin margin */")
    k1 = "    var h = 0.035;"; assert s.count(k1) == 1, 'kernel anchor'
    s = s.replace(k1, "    var h = hk || 0.035;")
    # the wet line is the lid's edge nearest the ball, taken within 0.35 mm of it on the old head. The solved upper lid
    # stands 0.5 to 0.8 mm off the ball along its middle (measured: nearest lid point per 20 deg round the eye), so
    # that window found the upper lid in only 16 of its bins. Here the window reaches 0.9 mm, PROVISIONAL. (A real lid
    # rests on the tear film, meniscus 0.27 mm (Wang 2008): the stand-off is the solve's, flagged to John.)
    g0 = "var gap = r - E.radius(dn); if (gap < -0.5 * MM || gap > 0.35 * MM) continue;"
    assert s.count(g0) == 1, 'gap anchor'
    s = s.replace(g0, "var gap = r - E.radius(dn); if (gap < -0.5 * MM || gap > 0.9 * MM) continue;      /* @@SOLVED_HEAD@@ the solved upper lid stands off the ball */")
    # the lining's wet finish: the skin's material is dry (roughness 0.62); where the solve tagged the conjunctiva the
    # roughness falls to the eyeball's (the same tear film covers both), by a per-point weight aWet on the solved mesh
    w0 = "sh.vertexShader = 'attribute float sssMask;\\nvarying float vSss;\\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\\n  vSss = sssMask;');"
    assert s.count(w0) == 1, 'wet vertex anchor'
    s = s.replace(w0, "sh.vertexShader = 'attribute float sssMask;\\nattribute float aWet;\\nvarying float vWet;\\nvarying float vSss;\\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\\n  vSss = sssMask; vWet = aWet;');      /* @@SOLVED_HEAD@@ wet lining */\n  sh.fragmentShader = 'varying float vWet;\\n' + sh.fragmentShader.replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\\n  roughnessFactor = mix( roughnessFactor, %s, clamp( vWet, 0.0, 1.0 ) );');" % WET_ROUGH)
    w1 = "  window.__solvedStrands = { grown: true,"
    assert s.count(w1) == 1, 'wet attr anchor'
    s = s.replace(w1, "  if (NT.conj) { ng.setAttribute('aWet', new THREE.BufferAttribute(Float32Array.from(NT.conj, function (v, q) { return Math.max(v > 0.5 ? v : 0, NT.car[q], NT.sheen ? NT.sheen[q] : 0); }), 1)); NT.keep.aWet = 1; }      // (wet where the lining is: the sheet's own rows, not the lid's wet row)\n" + w1)
    s = s.replace('<title>', '<title>Solved Warden: ', 1)
    open(out, 'w').write(s); print('wrote', out)


if __name__ == '__main__':
    main(*[a_ for a_ in sys.argv[1:] if not a_.startswith('--')][:3])
