"""Clay render of a solved blink: the eyeball and both lids, pose by pose. EXPERIMENTAL.

    python3 tools/solvers/face/blink_render.py POSES.json OUTDIR [--full]

POSES.json is blink_elastic's output (the lids' tarsal plates as grids on the ball, centred on its centre). Each plate
is made solid: its back on the ball, its front 2 mm out (the lid margin is about 2 mm thick, MEASURED), closed at the
margin. Above the upper plate and below the lower one the lid's skin runs on to the orbital rim; it is not solved:
it is a bridge from the plate's far row to a rim row held where it is in the open eye (6 mm past the upper plate,
6 mm past the lower), interpolated on the ball. The eyeball is clay with the iris and pupil one and two grey steps
darker so the gaze reads (iris 11.7 mm across, pupil 4 mm). Stages: one image per pose and view, cached on disk keyed
on the pose's points, the view and this file. Quick mode (default) draws the front; --full adds the three-quarter.
Writes frame_<view>_<pose>.png, a strip per view and blink_<view>.gif.

    python3 tools/solvers/face/blink_render.py POSES.json OUTDIR --face GEO.json [--lashes LASHES.npz] [--full]

puts the blink on the face itself instead (see FaceBind).
"""
import hashlib, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lashes import raster      # (the clay z-buffer the lash views use)

THICK, RIM_UP, RIM_LO, NB = 2.0, 6.0, 6.0, 6
FOLD_FIT = os.environ.get('FOLD_FIT', '')      # a run dir whose shut solve the fold's rows are cut to (the fitting); empty for the crease-length cut
FOLD_FIT_FROM = 0.5      # the fitting averages the poses from this share of the closure to shut (E)
ROLL_TAPE, ROLL_TAPE_K = 0.0, 10.0      # (off: at 3 % and x10 the 75 % frame had 98 edges over 20 % against 12 without, in the brow skin at both of the tape's free ends, and the lateral crease still stretched +5 %. a bridle tape along the crease row of the rolled columns, cut this share shorter than the row and this many times stiffer. Tailoring: the roll-line tape is cut 1/4 in (6.4 mm) shorter than the cloth along the roll line and the cloth eased onto it (Cabrera, Classic Tailoring Techniques; gksagenda 2015, taping the roll line); over a 20 to 25 cm roll line that is 2.5 to 3.2 %: 3 %. The crease row in FU3 stretched +2 to +5 % in its lateral half while closing, so the roll had no line to hold to partway down. Stiffness: cotton twill tape against skin, EXPERIMENTAL 10)
FOLD_UNROLLED = 1      # the fold's tucked rows at their unrolled length along the lid (see where skin.json is written)
ROLL_ELASTICA, ELASTICA_SLACK = 0, 0.1      # (off: starts curled outward everywhere (+5 to +12) and every column outward at 6 of 8 poses, but columns 48 to 57 still turned in at shut and the 75 % frame tore wider laterally) the fold's start per column and pose: the strip's own least-bending shape (strip_start); the far end slides down where the strip would be taut, leaving 10 % of its length to spare (E)
ROLL_BRANCH = 1      # the fold's start in each pose: its outward loop sized by the strip's own rest length (see roll_start)
FAT_CANVAS, FAT_ABOVE, FAT_REACH = 0, 0.5, 1.0      # (off: no change to the turnover, -3.4 mid-lid at shut; the pocket's fat points reach above the crease in only 1 to 57 places, and a radial floor would push skin out through the front, not down out of the fat) the fat above the crease (by more than FAT_ABOVE mm) a floor for the fold's turn, underside and roll, found by direction within FAT_REACH mm (both E)
PAD_STITCH = 0.0      # (off: at 1.0 the polish stalled after 36 to 140 steps, edges over 20 % went 34 to 777, and the roll still turned over, -4.2 mid-lid at shut: the projections, which see only the struts, turn it before the polish starts) the fold's skin bends about its rest curl with a signed hinge at the skin's own bending stiffness (lid_skin padstitch), as pad stitching sets a lapel's roll: the distance struts alone let the roll turn inside out mid-lid (EXPERIMENTAL strength)
ROLL_BRIDLE = 0.15      # (EXPERIMENTAL: with ROLL_BRANCH, the least loop kept where the strip is taut. In columns 39 to 59 the pose asks up to 2.6 mm more skin than the strip holds, the length-matched start is the bare chord, with no side, and the solve turned the roll in there) the starting roll never flattens below this share of its loop (EXPERIMENTAL), as a bridle tape holds a roll line: flattened to its chord at shut, the start had no side to curl to
LASH_ON_PLATE, LASH_FIT_PTS = 1, 24      # the lashes carried by the solved plate round each root (a rigid fit to its 24 nearest plate points, E), not by the prescribed margin path
CANAL_SHORTEN = 1      # (EXPERIMENTAL: cleaned the corner knot, edges over 20 % 52 to 34, but the lash row there now squashes up to 68 % and the tent above the corner stayed) the medial end of the band's move spread evenly over the lacrimal part of the lid, canthus to punctum (see solve_skin_pencil)
CANTH_HOLD = (0.5, 3.0)      # mm along the margin from each canthus over which the band's move fades in (E: the canthal tendons' width at the corner, about 2 to 3 mm)
PENCIL_ROLL = 2      # --pencil: 2 starts the skin solve of the fold from the rolled shape and relaxes it as one sheet; 1 moves the fold above the crease as a rolling diaphragm on the band's motion (lid_pencil.roll); 0 leaves it to the skin solve, where it stood as a lip over the turned band
SKIN_SLACK = 1      # --pencil: 1 lets the skin shorten for free by its in vivo pre-stretch, 9 % along the lid and 5 % across (lid_skin's slack): at shut the rows by the crease shorten up to 9.4 % along the lid (parallels of a lash line that flattens onto the ball's great circle), and with none the fold buckled into a tent and a sawtooth
CREASE_RIDES, FIBRE_K = 2, 100.0      # --pencil with TARSUS_SEAM: 2 ties each crease point to the tarsus's top edge by stiff struts that fan to the top-edge points of its own and the next columns each side (the aponeurosis's fibres, FIBRE_K times the skin's stiffness, E: collagen fibres against skin), so the crease rides with the solved plate; 1 held the crease row where the carry takes it, which fought the solved plate (stretch to +263 %, 75 to 65 edges over 20 %). The crease is where the levator aponeurosis's distal fibres fan out and insert into the pretarsal orbicularis and the skin, so the levator drags that line of skin with it (EyeWiki, Single fold/double fold lid surgery; PMC4536062): the line moves with the lid's lifter, not as free skin. Left free, it was one more row the solve had to find, and at shut the fold turned 450 to 580 degrees in columns 87 to 90 against 14 at 93 (EXPERIMENTAL: the carry stands in for the solved plate)
CREASE_BAND = 0      # --pencil: rows past the crease held with the tarsus (the crease's attachment as a band, about 0.9 mm: the levator's dermal fibres, PMC4536062, give no width) (E)
FAT_RIDES = 2      # --pencil: 2 the fat as an incompressible pocket between the orbital rim (held) and the septum's fusion with the levator (carried with the tarsus, 3.7 mm above it: PMC4536062), thinning as it lengthens (INFERRED from incompressibility; the fat moves with the aponeurosis: it is found migrated up into the orbit when the aponeurosis recedes, EyeRounds, levator advancement in a deep superior sulcus). With 1 it rode down at full thickness and, once the fold unrolled, domed the skin over it 10 to 16 % at the crease's inner end and set a slanted ridge across the lid; 1 carries the fat under the fold's front down with the lid (the septum fuses with the levator); 0 holds it where the open eye has it
DEEP_LAYER = 2      # --pencil: 2 as 1 with the lid skin's floor riding on the solved lid (lid_skin layer_*); 1 gives the fold's skin the tissue under it as a floor (deep_floor in solve_skin_pencil)
FAT_BASE = 1.0      # mm over the ball under the fat at shut: the levator aponeurosis, Mueller's muscle and conjunctiva (INFERRED: Mueller's muscle is about 0.5 mm thick, the aponeurosis a sheet)
FRONT_THICK, SKIN_UPPER = 1, 0.57      # (the fold's front kept GAP_SKIN + 2 x SKIN_UPPER off the lid: see deep_floor)
GAP_SKIN = 0.2      # mm, the fold's underside off the lid skin it lies on (eye_region's POCKET_GAP, E)
SOOC = 0.57      # mm, the skin-orbicularis complex at the crease (ultrasound, double eyelids, 0.57 +- 0.08: PMID 26914446)
DEEP_REACH = 0.5      # mm, how far across the ball a point looks for the layer under it (E: about an edge)
CONTACT_SKIP = 2      # rows past the crease left out of the contact: the turn, held to the crease by its own short edges; with them in, the contact could not be met even at the first pose (energy rising with every stiffening round) (E)
PENCIL_CONTACT = 0      # --pencil: 1 keeps the fold's skin off the lid skin under it (lid_skin contact, GAP 0.2 mm): without it the solved fold passed through the band up to 1.6 mm and the crease read ragged, with holes
TARSUS_SEAM = 1      # --pencil: 1 frees the upper band from the lash row to the crease (the pretarsal lid, over the tarsus: 10 mm high centrally against a crease 8 to 10 mm up, AAO) as a stiff plate that keeps its length (TARSUS_K) on the true eye surface (sclera and cornea), instead of carrying its rows on the ball, where they shortened up to 11 % along the lid and left the crease a dart; 0 carries them as before
ROLL_LEVATOR = 1      # --pencil: 1 scales the fold's rolled starting shape by the levator's pull, 1 - closure: the crease is "most notable when the eyelid opens and the levator contracts" (EyeWiki, Single Fold/Double Fold Lid Surgery), and "the tonic activity of the levator muscle is inhibited during the blink down-phase" (PMC3885353). Linear in closure is INFERRED. Started rolled at every pose, the solve kept a 1.3 mm loop on the crease at shut, a ledge. 0: rolled at every pose
TARSUS_H = 10.0      # mm, the upper tarsus's height at the centre of the lid, from the margin: "of a semilunar form, about 10 mm in breadth at the center, and gradually narrowing toward its extremities" (Gray's, via Wikipedia, Tarsus (eyelids)). As a rectangle out to the corners, every row of it kept its length, and the rows by the crease, which the shut lid needs 11 % shorter, bowed the plate 2 mm off the cornea and left a ledge at the crease
BROW_VISIBLE = 1      # (with SKIN_REACH 40: alone it freed 261 points and changed nothing, because the patch edge at 30 mm held the skin 14 to 15 mm of visible skin from the lash row mid-medially) BROW_SKIN measured on the visible skin, the tucked pocket not counted
BROW_SKIN = 21.0      # (21: "at least 21 mm" between the brow and the lid margin, PMC7413808, pinched with the eye closed) mm of skin from the upper lash line that is free to move: surgeons "leave at least 20 mm of skin between the eyelid margin and the thicker brow skin" (EyeWiki, Upper Eyelid Blepharoplasty), or the lid cannot close (lagophthalmos), and cutting the skin too far toward the nose leaves medial canthal webbing (same page): a garment cut without its ease. 0: the old 21 mm ball round the eye held all skin beyond it
SKIN_REACH = 40.0      # mm round the eye's centre taken into the skin solve (was 24), so the free skin above can reach BROW_SKIN at the inner end
TARSUS_FEATHER = 2.0      # mm over which the tarsus's stiffness fades into the skin's at its top edge, centred on it, evenly in log stiffness (EXPERIMENTAL width: a tailor grades a canvas's edge in layers cut smaller and smaller so it does not show through; anatomically the levator aponeurosis and Mueller's muscle carry on above the tarsus, so its edge is no free step). As a step, the half-moon edge, crossing the rows at the inner end, set a shear of 0.7 between the plate (travelling 13 mm) and the skin (4.5 mm): the crumple at the crease's inner end and the diagonal fold
TARSUS_KB = 1714      # the tarsus's bending stiffness over the skin's: D = E h^3 / 12, 1.5 MPa at about 1 mm against 0.007 MPa at 0.5 mm (1.5 x 1 / (0.007 x 0.125) = 1714; PMC6900964 for the tarsus). With the skin's bending only, any push on the plate (the fold riding on it) dented it into vertical pleats (rejection 802)
TARSUS_K = 430      # the tarsus's membrane stiffness over the skin's: tarsus 1.5 MPa in its toe region under 5 % strain (cadaver tension tests, PMC6900964) at about 1 mm thick, against lid_skin's skin, 0.007 MPa at 0.5 mm (1.5 x 1 / (0.007 x 0.5) = 429). Bending: TARSUS_KB
FOLD_BASTE, BASTE_K, BASTE_REACH = 1, 10.0, 2.5      # (BASTE_REACH mm: only layers the open eye has within this of each other are basted, the stacked zone by the roll (E; basting out to 21.6 mm tied the front's far rows and edges past 20 % at 75 % rose to 140). the fold made one layered piece: each front point basted to the underside point the same arc from the roll's bottom, in its column and the next each side, by a strut at its open-eye length, BASTE_K times the skin's stiffness (E: thread against skin). Contact makes the fold a sandwich of known thickness, so its front is an offset of its underside, not a free sheet; tailors keep facing and forepart "exactly even for about 1/2 in above and below the roll line" (historical-tailoring.com masterclass, Nov 2019) and the outer layer longer by the turn of cloth, "some of its width is taken up by the fold" (Threads). Replaces the contact search: with contact only in the polish the front crossed the underside in 45 to 88 points at 75 % (rejections 819, 820))
FOLD_SELF, SOOC_SELF = 0, 0.57      # (off: 2 in the polish only at full stiffness made 75 % edges over 20 % 13 to 299 and the polish stalled in 30 to 140 steps; it needs to be a projection in the PD step. 2: lid_skin's self contact, each front point off its underside's own tangent plane, sided from the open eye (selfgap = 2 x SOOC_SELF); 1, off: paired by direction from the eye's centre the front found the wrong underside points; at 75 % edges over 20 % rose 13 to 102 and the crossings stayed (45 to 51). the fold's front kept off its own underside, at least 2 x SOOC_SELF apart: the skin-orbicularis complex 0.57 mm at the crease, PMID 26914446; see deep_floor)
FOLD_TENSE = 1.0      # (the fold's skin carries its pre-stretch as tension, not as free slack: lid_skin tense=. Excised skin shrinks 9 % along Langer's lines and 5 % across (Ridge and Wright, via Destrade et al.), which lie along the path of greatest tension; on the upper lid they run along the lid. As free slack the fold went limp at 75 % and its skin lay flush on the lid in holes (John, 2026-12-19: tenser skin where it breaks))
SKIN_PD = ('pd=3e-3', 'polish=2000', 'predict=1', 'predpolish=800', 'selfgap=%g' % (2 * SOOC_SELF if FOLD_SELF == 2 else 0), 'tense=%g' % FOLD_TENSE, 'padstitch=%g' % PAD_STITCH)      # (predict: from the third pose on each pose starts on the line through the last two, 0.05 mm from its answer where the rolled shape was 1.65 mm; it then needs 800 steps, not 2,000, and a looser 3 micrometre stop for the projections. Same lid, 101 s to 43 s, shut energy 0.112 against 0.119. Before: --pencil: lid_skin's projective dynamics (blink_rs/src/pd.rs): the struts and floors as projections, one matrix factored per pose, iterated until no point moves 1 micrometre, then 2,000 L-BFGS steps to settle the fine shape; () for the plain L-BFGS, which ran every pose to its 20,000-step cap (60 s a pose)
PIN_ROWS = 1      # 1: the skin on the plate is chosen by the eye build's rows (lid_tag), not by distance
FOLD_BEND = 0.1      # the fold's skin bends this much more easily than the solver's default struts (INFERRED: 0.5 mm skin, D = E h^3 / 12, flattens a 1 mm roll for about 8 % stretch over 10 mm; the struts, at 0.13 of the membrane's stiffness, hold it like a hoop, about ten times stiffer). 1: as before
ROLL_DEPTH = 2.5      # mm (E): --roll moves a column's fold as a rolling loop only where its pocket is at least this deep; toward the corners the fold thins and leaves the slice, and the solve takes it
CLAY, IRIS, PUPIL, BALL = (0.80, 0.76, 0.72), (0.62, 0.62, 0.62), (0.30, 0.30, 0.30), (0.88, 0.88, 0.88)


def sphere(r, n=48):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing='ij')
    V = r * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3); m = 2 * n; F = []
    for i in range(n - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j; F += [[a, b, c], [a, c, d]]
    return V, np.array(F)


def grid_faces(nv, ns, o=0):
    F = []
    for j in range(nv - 1):
        for i in range(ns - 1):
            a, b, c, d = o + j * ns + i, o + j * ns + i + 1, o + (j + 1) * ns + i + 1, o + (j + 1) * ns + i; F += [[a, b, c], [a, c, d]]
    return F


def lid_solid(G, rim, r):
    """the plate G (rows from the margin out) and its skin bridge to the fixed rim row, made a 2 mm thick solid"""
    top = G[-1]; br = [top + (rim - top) * k / NB for k in range(1, NB + 1)]; S = np.concatenate([G, np.array(br)])
    S = S / np.linalg.norm(S, axis=2, keepdims=True) * (r + 0.05); nv, ns = S.shape[:2]
    out = S / np.linalg.norm(S, axis=2, keepdims=True) * (r + THICK); V = np.concatenate([S.reshape(-1, 3), out.reshape(-1, 3)]); n = nv * ns
    F = grid_faces(nv, ns) + [f[::-1] for f in grid_faces(nv, ns, n)]
    for i in range(ns - 1): F += [[i, n + i, n + i + 1], [i, n + i + 1, i + 1]]      # (the margin's face)
    for j in range(nv - 1):
        for i in (0, ns - 1): F += [[j * ns + i, (j + 1) * ns + i, n + (j + 1) * ns + i], [j * ns + i, n + (j + 1) * ns + i, n + j * ns + i]]      # (the ends)
    return V, np.array(F)


def rim_row(G0, past, r):
    """the open plate's far row carried `past` mm further along the ball, away from the margin"""
    top, prev = G0[-1], G0[-2]; d = top - prev; d -= (d * top).sum(1, keepdims=True) * top / r ** 2; d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = top / r; ang = past / r; return r * (np.cos(ang) * q + np.sin(ang) * d)


def render(f, rims, r, view):
    deg = {'front': 0.0, 'three': 35.0}[view]; th = np.radians(deg); R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    import trimesh
    ax = np.array([0.034, -0.083, 0.996]); ax /= np.linalg.norm(ax); sv, sf = sphere(r); cosang = sv @ ax / r
    sc = np.where(cosang[sf].mean(1) > np.cos(np.arcsin(2.0 / r)), 0, np.where(cosang[sf].mean(1) > np.cos(np.arcsin(5.85 / r)), 1, 2))
    parts = [(sv, sf, np.array([PUPIL, IRIS, BALL])[sc])]
    for nm in ('upper', 'lower'):
        V, F = lid_solid(np.array(f['lids'][nm]['grid']), rims[nm], r); parts.append((V, F, np.tile(CLAY, (len(F), 1))))
    Vs, Fs, Cs, Ns, o = [], [], [], [], 0
    for V, F, col in parts:
        Vr = V @ R.T; m = trimesh.Trimesh(Vr, F, process=False); Vs.append(Vr); Fs.append(F + o); Ns.append(m.vertex_normals); Cs.append(col); o += len(V)
    return raster(np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ns), np.concatenate(Cs), 900, 640, 900 / 36.0, 0.0, 0.0)


def frames_of(G):
    """each plate point's frame: along the edge, across it on the ball, and out of the ball"""
    n = G / np.linalg.norm(G, axis=2, keepdims=True); u = np.gradient(G, axis=1); u -= (u * n).sum(2, keepdims=True) * n; u /= np.linalg.norm(u, axis=2, keepdims=True)
    return u, np.cross(n, u), n


class FaceBind:
    """--face: the face's own lids ride the solved plates. Each face vertex near the eye is tied to its nearest plate
    point in the open eye, in that point's frame (along the edge, across, out of the ball); in a pose it is rebuilt in
    the moved point's frame. Past the plate the tie fades to nothing over FADE mm (the skin up to the orbital rim,
    not solved), blended by direction from the ball's centre so the skin keeps its height over the ball. Lashes are
    tied the same way, fully."""
    FADE = 6.0      # (10 mm, or freeing the skin by the plates' inner ends, made it worse: steps in the brow and a tear at the inner corner)

    def __init__(s, sc, f0):
        from scipy.spatial import cKDTree
        s.c = sc['c']; s.G0 = np.concatenate([np.array(f0['lids'][nm]['grid']) for nm in ('upper', 'lower')], axis=1); s.P0 = s.G0.reshape(-1, 3)
        s.tree = cKDTree(s.P0); s.F0 = [x.reshape(-1, 3) for x in frames_of(s.G0)]

    K = 8

    def tie(s, X):
        """each point tied to its K nearest plate points (inverse distance weights), so the skin moves smoothly"""
        Xl = X - s.c; d, j = s.tree.query(Xl, k=s.K); wk = 1.0 / np.maximum(d, 0.05) ** 2; wk /= wk.sum(1, keepdims=True)
        o = Xl[:, None] - s.P0[j]; u, v, n = (F[j] for F in s.F0)
        return dict(j=j, wk=wk, a=(o * u).sum(2), b=(o * v).sum(2), h=(o * n).sum(2), w=np.clip(1 - (d[:, 0] - 1.0) / s.FADE, 0, 1), Xl=Xl)

    def move(s, t, f, full=False):
        G = np.concatenate([np.array(f['lids'][nm]['grid']) for nm in ('upper', 'lower')], axis=1); P = G.reshape(-1, 3); u, v, n = (x.reshape(-1, 3) for x in frames_of(G)); j = t['j']
        Y = (t['wk'][..., None] * (P[j] + t['a'][..., None] * u[j] + t['b'][..., None] * v[j] + t['h'][..., None] * n[j])).sum(1)
        if full: return Y + s.c
        w = t['w'][:, None]; X = t['Xl']; dirn = (1 - w) * X / np.linalg.norm(X, axis=1, keepdims=True) + w * Y / np.linalg.norm(Y, axis=1, keepdims=True)
        rad = (1 - w) * np.linalg.norm(X, axis=1, keepdims=True) + w * np.linalg.norm(Y, axis=1, keepdims=True)
        return dirn / np.linalg.norm(dirn, axis=1, keepdims=True) * rad + s.c


def solve_skin(sc, B, frames, out, roll=False):
    """--skin: the skin solved (Rust, blink_rs/lid_skin) instead of tied. Skin over a plate (within 3 mm of it, not past
    its far row or its ends) is held to the plate; skin more than 9 mm from the plates, or 21 mm from the ball's centre,
    is held still (the orbital rim); the rest is free. Returns (indices, positions per pose)."""
    import subprocess
    V = sc['V']; c = sc['c']; idx = np.flatnonzero(np.linalg.norm(V - c, axis=1) < 24.0); t = B.tie(V[idx]); j = t['j'][:, 0]
    d = np.linalg.norm((V[idx] - c) - B.P0[j], axis=1); nv, ns2 = B.G0.shape[:2]; row, st = j // ns2, j % ns2 % (ns2 // 2)
    pin = (d < 3.0) & (row < nv - 1) & (st > 0) & (st < ns2 // 2 - 1)
    lt = sc.get('lid_tag') or {}
    if lt.get('pocket'):      # (the eye built with its fold, eye_region pocket=1: only the pretarsal skin, up to the crease, is held to the plate; the fold's underside and roll lie near the plate but are the fold's own skin, free to unroll)
        g = sc['gi'][idx] - lt['i0']; n_ = lt['nth']; gr, gc = g // n_, g % n_; p0, pn = lt['pocket']; inside = (g >= 0) & (gr < p0 + pn)
        fold = inside & (gr >= p0) & (gr > np.array(lt['crease'])[np.clip(gc, 0, n_ - 1)]); pin &= ~fold
        if PIN_ROWS:      # (the pretarsal skin held by the eye build's own rows, from the wet line to the crease, across the full width: picked by distance to the plate with its ends cut off, the held panel's outline tore through the skin as the plate turned, a lip and holes at its top corners, rejection 790)
            tars = inside & (gr >= lt['wet']) & (gr <= np.array(lt['crease'])[np.clip(gc, 0, n_ - 1)]); pin = (pin & ~inside) | (pin & inside & (gr < lt['wet'])) | tars
            print('skin: %d points held by the eye build\'s rows (wet line to crease)' % int(tars.sum()))
        print('skin: %d points of the fold freed from the plate' % int(fold.sum()))
    rolled = None
    if roll and lt.get('pocket'):      # (--roll: the fold moved as a rolling loop, lid_fold.py, and held there; the skin around it is solved as before)
        import lid_fold
        cr = np.array(lt['crease']); n_ = lt['nth']; p0, pn = lt['pocket']; k0 = int(cr.min()); rows_ = np.arange(k0, p0 + pn)
        gidx = lt['i0'] + rows_[:, None] * n_ + np.arange(n_)[None]; loc = -np.ones(int(sc['gi'].max()) + 1, int); loc[sc['gi']] = np.arange(len(sc['gi']))
        G = sc['V'][loc[gidx]]; Fd = lid_fold.Fold(G, c, float(frames[0]['r']), len(rows_) - 1); okc = Fd.depth > ROLL_DEPTH
        sel = (rows_[:, None] > cr[None]) & okc[None] & (loc[gidx] >= 0); ip = -np.ones(len(V), int); ip[idx] = np.arange(len(idx)); pidx = ip[loc[gidx][sel]]; keep = pidx >= 0
        ct = B.tie(G[0]); rolled = (pidx[keep], [Fd.pose(B.move(ct, f, full=True).reshape(-1, 3))[0][sel][keep] for f in frames])
        pin[rolled[0]] = True
        print('roll: %d points of the fold placed by the rolling loop in %d columns; at the last pose the pocket runs out by up to %.2f mm' % (len(rolled[0]), int(okc.sum()), float(Fd.pose(B.move(ct, frames[-1], full=True).reshape(-1, 3))[1][okc].max())))
    fix = ~pin & ((d > 9.0) | (np.linalg.norm(V[idx] - c, axis=1) > 21.0))
    re = -np.ones(len(V), int); re[idx] = np.arange(len(idx)); Fk = sc['F'][(re[sc['F']] >= 0).all(1)]; Fl = re[Fk]
    if rolled is not None: fix[rolled[0]] = False
    tp = B.tie(V[idx][pin]); poses = [B.move(tp, f, full=True) for f in frames]
    if rolled is not None:
        wh = np.searchsorted(np.flatnonzero(pin), rolled[0])
        for k_, P_ in enumerate(poses): P_[wh] = rolled[1][k_]
    poses = [dict(pinned=P_.tolist()) for P_ in poses]
    js = os.path.join(out, 'skin.json'); json.dump(dict(V=V[idx].tolist(), F=Fl.tolist(), pinned=np.flatnonzero(pin).tolist(), fixed=np.flatnonzero(fix).tolist(), fold=(np.flatnonzero(fold).tolist() if lt.get('pocket') else []), c=c.tolist(), r=float(frames[0]['r']), poses=poses), open(js, 'w'))
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blink_rs', 'target', 'release', 'lid_skin')
    if not os.path.exists(exe): subprocess.run(['cargo', 'build', '--release', '--manifest-path', os.path.join(os.path.dirname(exe), '..', '..', 'Cargo.toml')], check=True)
    o = os.path.join(out, 'skin_out.json'); subprocess.run([exe, js, o, 'cache=' + os.path.join(out, 'cache_skin')] + ['foldbend=%g' % FOLD_BEND] if FOLD_BEND != 1 else [exe, js, o, 'cache=' + os.path.join(out, 'cache_skin')], check=True)
    return idx, np.array(json.load(open(o))['V'])


def solve_skin_pencil(sc, frames, out):
    """--pencil: the blink driven by the face's own lid rows (lid_pencil.py), not by blink_elastic's plates. The upper
    band, the sleeve under it through the crease, turns with its margin on the circles through both corners; the lower
    band stays (it only slides toward the nose, not modelled yet); the fold above the crease and the skin round it are
    solved (lid_skin), the skin past 21 mm from the ball's centre held. Returns (indices, positions per pose) and a
    function that carries any points (the lashes) with the band."""
    import subprocess
    import lid_pencil as LP
    V = sc['V']; c = sc['c']; r = float(frames[0]['r']); lt = sc['lid_tag']; n_ = lt['nth']; cr = np.array(lt['crease'])
    idx = np.flatnonzero(np.linalg.norm(V - c, axis=1) < SKIN_REACH); g = sc['gi'][idx] - lt['i0']; gr, gc = g // n_, g % n_; ing = (g >= 0) & (gr <= cr.max() + 40)
    loc = -np.ones(int(sc['gi'].max()) + 1, int); loc[sc['gi']] = np.arange(len(sc['gi'])); nrow = (lt['pocket'][0] + lt['pocket'][1]) if lt.get('pocket') else int(cr.max()) + 1
    G = sc['V'][loc[lt['i0'] + np.arange(nrow)[:, None] * n_ + np.arange(n_)[None]]]
    bs = [f['b'] for f in frames]; P, up, Ms = LP.blink(G, lt['wet'], lt['en'], lt['ex'], c, r, bs); isup = np.zeros(n_, bool); isup[up] = True
    W0_ = G[lt['wet']]; sa = np.zeros(n_); seg_ = np.linalg.norm(np.diff(W0_[up], axis=0), axis=1); sa[up] = np.r_[0, np.cumsum(seg_)]; dca = np.minimum(sa, sa[up].max() - sa)
    wcol = np.where(isup, np.clip((dca - CANTH_HOLD[0]) / (CANTH_HOLD[1] - CANTH_HOLD[0]), 0, 1), 0.0); wcol = wcol * wcol * (3 - 2 * wcol)
    if CANAL_SHORTEN:      # (the medial end: the band's move grows evenly from the canthus to the punctum, so the lacrimal part of the lid (no tarsus, the canaliculi inside it) shortens evenly as the lid closes. Blinking contracts the orbicularis, "closing the puncta, shortening the canaliculi, and moving them medially" (Entokey, Tearing and the lacrimal system); the punctum is 6 to 7 mm from the canthus. Faded over CANTH_HOLD's 2.5 mm instead, the lash row there squashed 51 % and stretched 113 % at shut and the skin above it tented)
        dmd_ = sa if up[0] == lt['en'] else sa[up].max() - sa; med_ = isup & (dmd_ < 0.5 * sa[up].max())
        wcol = np.where(med_, np.clip(dmd_ / LP.MEDIAL_HOLD, 0, 1), wcol)      # (the band's move faded to nothing at the corners, where the canthal tendons hold it: carried by the margin's frame there, a corner's sleeve swung 11 mm on the first pose, the margin turning a corner)
    carry_w = lambda X, j, M1: X + wcol[j][:, None] * (LP.carry_points(X, j, W0_, M1, c, r) - X)
    band = ing & (gr <= cr[np.clip(gc, 0, n_ - 1)])      # (the band: the sleeve and the lid from the fornix to the crease, every column)
    pin = band.copy(); rad_ = np.linalg.norm(V[idx] - c, axis=1); fix = ~pin & (rad_ > 21.0)
    if BROW_SKIN:      # (the skin held still only past BROW_SKIN of skin from the upper lash line, measured along the skin: the 21 mm ball round the eye's centre cut in close by the nose, leaving 11 to 16 mm of skin at the lid's inner end where the rest of the lid had 21 to 27)
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import dijkstra
        re_ = -np.ones(len(V), int); re_[idx] = np.arange(len(idx)); Fi = re_[sc['F']]; Fi = Fi[(Fi >= 0).all(1)]
        E_ = np.r_[Fi[:, [0, 1]], Fi[:, [1, 2]], Fi[:, [2, 0]]]; w_ = np.linalg.norm(V[idx][E_[:, 0]] - V[idx][E_[:, 1]], axis=1)
        if BROW_VISIBLE and lt.get('pocket'):      # (the 20 mm is skin as the surgeon sees it, lid edge to brow on the lid's surface: the fold's tucked pocket (crease to the pocket's end, about 14 mm of skin) does not count. Counted through it, the skin was held from 1 to 3 mm above the fold, and in columns 48 to 66 the closing lid ran up to 2.6 mm short of skin and pulled the roll inside out)
            rr_ = gr[E_]; cc_ = np.clip(gc[E_], 0, n_ - 1); hid = ((rr_ > cr[cc_]) & (rr_ < nrow) & (gr[E_] >= 0)).all(1); w_ = np.where(hid, 0.0, w_)
        Gm = coo_matrix((np.r_[w_, w_], (np.r_[E_[:, 0], E_[:, 1]], np.r_[E_[:, 1], E_[:, 0]])), shape=(len(idx),) * 2).tocsr()
        src = np.flatnonzero((gr == lt['lash']) & isup[np.clip(gc, 0, n_ - 1)] & (g >= 0)); geo_ = dijkstra(Gm, indices=src, min_only=True)
        fix = ~pin & (((rad_ > 21.0) & (geo_ > BROW_SKIN)) | (rad_ > SKIN_REACH - 1.5))      # (the mesh's own edge always held)
    dmed_ = sa if up[0] == lt['en'] else sa[up].max() - sa      # (each column's distance along the margin from the medial canthus)
    tcol = isup & (wcol >= 1.0) & (dmed_ >= LP.MEDIAL_HOLD)      # (the tarsus's columns: it ends at the punctum medially, the lacrimal part of the lid has none, and laterally where the lateral canthal tendon takes over (CANTH_HOLD); run into the corners, the stiff plate pulled the pinned lash row's edges to +77 %)
    arc_ = np.zeros(G.shape[:2]); arc_[lt['lash'] + 1:] = np.cumsum(np.linalg.norm(np.diff(G[lt['lash']:], axis=0), axis=2), axis=0)      # (each grid point's distance up its column from the lash row)
    s_t = sa[tcol]; mid_, half_ = 0.5 * (s_t.min() + s_t.max()), 0.5 * (s_t.max() - s_t.min())
    h_t = np.where(tcol, TARSUS_H * np.sqrt(np.clip(1 - ((sa - mid_) / half_) ** 2, 0, 1)), 0.0)      # (the tarsus's height over each column: semilunar, TARSUS_H at the centre, narrowing to nothing at its ends)
    in_t = np.zeros(len(idx), bool); ok_ = (gr >= 0) & (gr < G.shape[0]); in_t[ok_] = arc_[gr[ok_], np.clip(gc[ok_], 0, n_ - 1)] <= h_t[np.clip(gc[ok_], 0, n_ - 1)]
    hin = np.full(len(idx), -1e9); hin[ok_] = h_t[np.clip(gc[ok_], 0, n_ - 1)] - arc_[gr[ok_], np.clip(gc[ok_], 0, n_ - 1)]      # (how far each point lies inside the tarsus's top edge, mm)
    in_t = in_t | (hin > -0.5 * TARSUS_FEATHER)
    tw_ = np.clip((hin + 0.5 * TARSUS_FEATHER) / max(TARSUS_FEATHER, 1e-9), 0, 1); tw_ = tw_ * tw_ * (3 - 2 * tw_); tw_[gr <= lt['lash']] = 1.0      # (the plate's share at each point: full inside, fading to the skin's over TARSUS_FEATHER centred on the edge)
    tars = band & tcol[np.clip(gc, 0, n_ - 1)] & (gr >= lt['wet']) & ((gr <= lt['lash']) | in_t) if TARSUS_SEAM else np.zeros(len(idx), bool)      # (the plate: the lid from the wet row up to the tarsus's semilunar top edge; past the lash row it goes free, and the skin above that edge, out to the crease, is plain skin)
    if TARSUS_SEAM: pin &= ~(band & isup[np.clip(gc, 0, n_ - 1)] & (gr > lt['lash']))      # (the whole upper lid past the lash row goes free: over the tarsus as the plate, beyond it (the lacrimal part, the lateral corner) as plain skin. Held there by the carry, whose fade is set by arc length along the margin, the corner's columns, which fan in toward the canthus, were pulled apart up to +467 % at the lateral corner and gathered to -60 % in the lacrimal part)
    if TARSUS_SEAM and CREASE_RIDES == 1: pin |= band & tcol[np.clip(gc, 0, n_ - 1)] & (gr == cr[np.clip(gc, 0, n_ - 1)]); print('crease rides with the levator: %d crease points held' % int((band & tcol[np.clip(gc, 0, n_ - 1)] & (gr == cr[np.clip(gc, 0, n_ - 1)])).sum()))
    rolled = {}      # (column: its rows past the crease, placed by the rolling fold, lid_pencil.roll, per pose)
    if PENCIL_ROLL and lt.get('pocket'):
        R1 = nrow; tng = lambda a, b: (lambda a_, t: (t - (t @ a_) * a_) / np.linalg.norm(t - (t @ a_) * a_))((a - c) / np.linalg.norm(a - c), b - a)
        short = np.zeros(n_); es = np.zeros((len(Ms), n_))
        for j in up:
            k = int(cr[j]); col = G[k:R1, j]; u_ = tng(G[k - 3, j], G[k, j]); Pc = col[0]
            if wcol[j] <= 0 or -float(np.min((col - Pc) @ u_)) < LP.ROLL_DEPTH: continue
            rolled[j] = []
            for q, M1 in enumerate(Ms):
                X, es[q, j], sh, fr_ = LP.roll(col, u_, j, W0_, M1, c, r, wcol[j]); X = X.copy()
                if PENCIL_ROLL == 1: X[fr_] = np.nan
                rolled[j].append(X); short[j] = max(short[j], sh)
        loose = {j: np.isnan(np.array(v)).any(axis=(0, 2)) for j, v in rolled.items()}      # (the front's foot where the underside ran short, in any pose: left to the skin solve)
        rr_ = ing & np.isin(gc, list(rolled)) & (gr > cr[np.clip(gc, 0, n_ - 1)]) & (gr < R1)
        rr_ &= np.array([not (c_ in loose and cr[c_] < r_ < R1 and loose[c_][r_ - cr[c_]]) for r_, c_ in zip(gr, gc)]); fix &= ~rr_
        if PENCIL_ROLL == 1: pin |= rr_
        elif CREASE_BAND:      # (the crease held over a band, not a row: the levator's dermal extension fibres insert through the orbicularis into the skin (PMC4536062), so the skin just past the crease turns with the tarsus; held by one row, the fold met the lid at any angle, a crack and a curled edge)
            pin |= rr_ & (gr <= cr[np.clip(gc, 0, n_ - 1)] + CREASE_BAND)
        guess_i = np.flatnonzero(rr_ & ~pin)      # (PENCIL_ROLL 2: the rolled fold is the solve's starting shape, not held)
        kb_ = {j: int(np.argmin((G[int(cr[j]):R1, j] - G[int(cr[j]), j]) @ tng(G[int(cr[j]) - 3, j], G[int(cr[j]), j]))) for j in rolled}      # (each rolled column's roll bottom: the fold's front starts there)
        print('pencil roll: the fold rolled in %d columns; skin passed round its edge at shut %.2f mm median, %.2f most; the pocket runs short in %d columns by up to %.2f mm' % (len(rolled), float(np.median(es[-1, list(rolled)])), float(es[-1].max()), int((short > 0).sum()), float(short.max())))
    deep_floor = None
    fold = ing & (gr > cr[np.clip(gc, 0, n_ - 1)]) & (gr < lt['pocket'][0] + lt['pocket'][1]) if lt.get('pocket') else np.zeros(len(idx), bool)
    if DEEP_LAYER and PENCIL_ROLL == 2 and rolled:
        # The tissue under the fold, as a floor for its skin (each point's least distance from the ball's centre, in its
        # direction): the lid's own skin, carried with the tarsus, under the fold's underside, kept GAP off it as the
        # pocket is built; and, under the fold's front, the orbicularis, septum and preaponeurotic fat (the fat lies
        # down to the tarsus's top, the septum fuses with the levator 3.7 mm above it: PMC4536062), held where the open
        # eye has them, SOOC below the front's skin (the skin-orbicularis complex 0.57 mm at the crease, ultrasound:
        # PMID 26914446). The fat held still is INFERRED. Without these the solve's only floor was the ball, 12 mm down,
        # and the fold sank through the lid skin up to 1.5 mm.
        from scipy.spatial import cKDTree
        bandm = band & isup[np.clip(gc, 0, n_ - 1)] & (gr >= lt['wet']); bi = np.flatnonzero(bandm)
        fold_free = np.flatnonzero(fold & ~pin & ~fix); Vi = V[idx]
        front = np.array([c_ in kb_ and r_ >= cr[c_] + kb_[c_] for r_, c_ in zip(gr, gc)]) & fold
        fi_ = np.flatnonzero(front); uf = (Vi[fi_] - c) / np.linalg.norm(Vi[fi_] - c, axis=1)[:, None]; rf_ = np.linalg.norm(Vi[fi_] - c, axis=1) - SOOC; tf = cKDTree(uf)
        ufo = (Vi[fold_free] - c) / np.linalg.norm(Vi[fold_free] - c, axis=1)[:, None]; rfo = np.linalg.norm(Vi[fold_free] - c, axis=1)
        ub0 = (Vi[bi] - c) / np.linalg.norm(Vi[bi] - c, axis=1)[:, None]; d0, j0 = cKDTree(ub0).query(ufo); rb0 = np.linalg.norm(Vi[bi[j0]] - c, axis=1)
        gap_ = np.where(d0 * r < DEEP_REACH, np.minimum(GAP_SKIN, rfo - rb0 - 0.01), GAP_SKIN)      # (each point's own gap: less where the open eye already lies closer, the pocket flattened toward the corners)
        u_f = np.array([(r_ - (cr[c_] + kb_[c_])) / max(R1 - 1 - (cr[c_] + kb_[c_]), 1) for r_, c_ in zip(gr[fi_], gc[fi_])]).clip(0, 1)      # (each fat point's share of the way from the septum's fusion (the front's foot) to the rim (the front's held top))
        ploc = {(int(r_), int(c_)): q for q, (r_, c_) in enumerate(zip(gr[fi_], gc[fi_]))}
        foot_f = np.array([ploc.get((int(cr[c_] + kb_[c_]), int(c_)), q) for q, c_ in enumerate(gc[fi_])]); top_f = np.array([ploc.get((R1 - 1, int(c_)), q) for q, c_ in enumerate(gc[fi_])])
        L0_f = np.linalg.norm(Vi[fi_][foot_f] - Vi[fi_][top_f], axis=1)      # (each column's pocket length, open: fusion to rim)
        isfront = front[fold_free]; pidx = {int(i_): q for q, i_ in enumerate(np.flatnonzero(band))}
        if FRONT_THICK: gap_ = np.where(isfront & (d0 * r < DEEP_REACH), np.minimum(GAP_SKIN + 2 * SKIN_UPPER, rfo - rb0 - 0.01), gap_)      # (the fold's front over the lid lies the fold's thickness off it, not the skin gap: under it are the underside's skin and its own, 2 x 0.57 mm (upper lid skin 573.5 um, high-frequency ultrasound, PMC12693017; the skin-orbicularis complex 0.57 mm at the crease, PMID 26914446). At the 0.2 mm skin gap about 1,200 fold points lay within 0.02 mm of the lid, which a depth buffer cannot separate (z-fighting), and the shadowed lid showed through as holes)
        def deep_floor(k, T):
            Xb = np.array([T[pidx[int(i_)]] for i_ in bi]); ub = (Xb - c) / np.linalg.norm(Xb - c, axis=1)[:, None]; rb = np.linalg.norm(Xb - c, axis=1)
            gpos = {int(i_): np.array(x_) for i_, x_ in zip(poses_guess[k][0], poses_guess[k][1])} if poses_guess[k] else {}
            X = np.array([gpos.get(int(i_), Vi[i_]) for i_ in fold_free]); u = (X - c) / np.linalg.norm(X - c, axis=1)[:, None]
            d, j = cKDTree(ub).query(u); near_ = d * r < DEEP_REACH
            lay = dict(layer_i=fold_free[near_].tolist(), layer_b=bi[j[near_]].tolist(), layer_g=gap_[near_].tolist()) if DEEP_LAYER == 2 else {}      # (2: the lid skin under the fold as a floor that rides on the solved lid, not on its planned (carried) place: the plate, free since TARSUS_SEAM, bows up to 1 mm off its carried place, and the fold's skin, floored on the carried place, passed 1 mm under the plate's top edge at the inner end and crumpled there)
            if FOLD_SELF == 1 and DEEP_LAYER == 2 and isfront.any():      # (the fold's front rides on its own underside, not on the lid under both: a fold is skin and orbicularis turned on itself, so its front and underside are kept at least two skin-orbicularis layers apart (2 x 0.57 mm at the crease, ultrasound: PMID 26914446), or less where the open eye has them closer. With the lid as its only floor the front passed behind the underside in columns 10 to 40 at 75 % (45 to 57 points) and the render showed holes; as a lapel's facing and forepart lie with the canvas between them, never through each other)
                und_ = np.flatnonzero(~isfront); U0 = (Vi[fold_free[und_]] - c) / np.linalg.norm(Vi[fold_free[und_]] - c, axis=1)[:, None]
                fq = np.flatnonzero(isfront); ds_, js_ = cKDTree(u[und_]).query(u[fq]); ok_ = ds_ * r < DEEP_REACH
                r0f = np.linalg.norm(Vi[fold_free[fq]] - c, axis=1); r0u = np.linalg.norm(Vi[fold_free[und_[js_]]] - c, axis=1)
                gs_ = np.minimum(2 * SOOC_SELF, r0f - r0u - 0.01)
                li_, lb_, lg_ = dict(zip(lay['layer_i'], zip(lay['layer_b'], lay['layer_g']))), None, None
                for q_, jj_, g_, o_ in zip(fq, js_, gs_, ok_):
                    if o_ and g_ > 0: li_[int(fold_free[q_])] = (int(fold_free[und_[jj_]]), float(g_))
                lay = dict(layer_i=list(li_.keys()), layer_b=[v_[0] for v_ in li_.values()], layer_g=[v_[1] for v_ in li_.values()])
            fl = np.where(near_ & (DEEP_LAYER != 2), rb[j] + gap_, 0.0)
            if FAT_RIDES == 2:      # (the fat as a pocket: its top held at the orbital rim, its foot at the septum's fusion with the levator carried with the tarsus, each point in between moved by its share of the way; the fat is incompressible, so as the pocket lengthens its layer thins by L0 / L over the tissue beneath (the levator, Mueller's muscle and conjunctiva over the ball, FAT_BASE))
                Xc = LP.carry_points(Vi[fi_], gc[fi_], W0_, Ms[k], c, r); Xf = Vi[fi_] + (wcol[gc[fi_]] * (1 - u_f))[:, None] * (Xc - Vi[fi_])
                rb_ = r + FAT_BASE; rk = rb_ + (np.linalg.norm(Vi[fi_] - c, axis=1) - SOOC - rb_) * np.clip(L0_f / np.maximum(np.linalg.norm(Xc[foot_f] - Vi[fi_][top_f], axis=1), 1e-6), 0, 1)
                uk = (Xf - c) / np.linalg.norm(Xf - c, axis=1)[:, None]; tk = cKDTree(uk)
            elif FAT_RIDES:      # (the fat carried down with the lid: the septum fuses with the levator 3.7 mm above the tarsus (PMC4536062), and the levator rides with the tarsus. Held still, it kept the fold puffed while the lid skin was pulled down under it, and the fold bunched (rejection 796))
                Xf = Vi[fi_] + wcol[gc[fi_]][:, None] * (LP.carry_points(Vi[fi_], gc[fi_], W0_, Ms[k], c, r) - Vi[fi_]); uk = (Xf - c) / np.linalg.norm(Xf - c, axis=1)[:, None]; rk = np.linalg.norm(Xf - c, axis=1) - SOOC; tk = cKDTree(uk)
            else: tk, rk = tf, rf_
            d2, j2 = tk.query(u); fl = np.where(isfront & (d2 * r < DEEP_REACH), np.maximum(fl, rk[j2]), fl)
            if FAT_CANVAS and FAT_RIDES == 2:      # (the fat as the fold's canvas: the fat above the carried crease, as a floor for the rest of the fold's skin (the turn, the underside, the roll), looked up by each point's current direction inside the solve (lid_skin fat_*), so the spare skin at shut can only fold outward. Surgeons: removing the central fat risks a hollow sulcus and multiple creases (PMC5330792; PMC6188243). Without it the roll turned inside out across columns 30 to 57 at shut)
                ycr = {int(c_): T[pidx[int(i_)]][1] for i_, r_, c_ in zip(np.flatnonzero(band), gr[band], gc[band]) if r_ == cr[c_]}
                sel = np.array([Xf[q][1] > ycr.get(int(c_), 1e9) + FAT_ABOVE for q, c_ in enumerate(gc[fi_])])
                rows_ = gr[fold_free]; cols_ = np.clip(gc[fold_free], 0, n_ - 1); el_ = ~isfront & (rows_ > cr[cols_])
                lay.update(fat_u=uk[sel].tolist(), fat_r=rk[sel].tolist(), fat_i=fold_free[el_].tolist(), fat_reach=FAT_REACH / r)
            m = fl > 0; return dict(floor_i=fold_free[m].tolist(), floor_r=fl[m].tolist(), **lay)
    poses_guess = []
    poses = []
    tfree = np.flatnonzero(band & ~pin & isup[np.clip(gc, 0, n_ - 1)]) if TARSUS_SEAM else np.zeros(0, int)
    lev = [1.0 - float(np.clip(b_, 0, 1)) if ROLL_LEVATOR else 1.0 for b_ in bs]      # (the levator's pull per pose: full open, none at shut)
    def side(j, P_):      # (the loop's signed area in its column's own plane, measured as the open eye's fold is: along the lid's up direction and out from the eye's centre, the lid's along direction t taken from the open eye's crease)
        t = G[int(cr[(j + 1) % n_]), (j + 1) % n_] - G[int(cr[j - 1]), j - 1]; q = (P_[0] - c) / np.linalg.norm(P_[0] - c); t = t - q * (t @ q); t = t / max(np.linalg.norm(t), 1e-12); u_ = np.cross(t, q)
        y_, z_ = (P_ - P_[0]) @ u_, (P_ - P_[0]) @ q; return 0.5 * float(np.sum(y_[:-1] * z_[1:] - y_[1:] * z_[:-1])), u_, q
    def mirror_to_rest(j, P_):      # (a strip of fixed length between two fixed ends has two mirror shapes, curled to either side of its chord, of the same length: keep the one curled as the open eye's fold is. The closed-form roll turned in at shut in columns 57 to 75)
        a0_ = side(j, G[int(cr[j]):R1, j])[0]; a1_, u_, q = side(j, P_)
        if a0_ * a1_ >= 0: return P_
        ch = P_[-1] - P_[0]; e1 = (ch @ u_) * u_ + (ch @ q) * q; e1 = e1 / max(np.linalg.norm(e1), 1e-12); e2 = np.cross(np.cross(u_, q), e1); e2 = e2 / max(np.linalg.norm(e2), 1e-12)
        d_ = P_ - P_[0]; return P_ - 2.0 * (d_ @ e2)[:, None] * e2[None]
    el_cache, el_prev = {}, {}
    def strip_start(j, k, X):      # (ROLL_ELASTICA: the column's fold as a strip of fixed length between two ends the pose sets (the crease, carried, and the pocket's end), with the least bending: a few shapes only, and the one carried on from the last pose, starting from the open eye's, keeps its outward curl. Each segment keeps its rest length; the unknowns are the segments' angles in the column's plane (the eye's radial and the lid's up direction at the crease). Where the ends stand further apart than the strip is long, the far end slides down toward the crease until the strip has ELASTICA_SLACK of its length to spare: the skin above it comes down, as a closed lid's skin does to the brow)
        if (j, k) in el_cache: return el_cache[(j, k)]
        from scipy.optimize import least_squares
        R_ = G[int(cr[j]):R1, j]; l_ = np.linalg.norm(np.diff(R_, axis=0), axis=1); Lr = float(l_.sum())
        A_, B_ = X[0], X[-1].copy(); a0_, u_, q_ = side(j, X); tt = np.cross(u_, q_)
        dAB = B_ - A_; dd = np.array([dAB @ u_, dAB @ q_])
        if np.linalg.norm(dd) > (1 - ELASTICA_SLACK) * Lr: dd = dd * (1 - ELASTICA_SLACK) * Lr / np.linalg.norm(dd)
        if j in el_prev: th0 = el_prev[j]
        else:
            _, ur, qr = side(j, R_); dR = np.diff(R_, axis=0); th0 = np.unwrap(np.arctan2(dR @ qr, dR @ ur))
        wb = 1.0 / np.sqrt(0.5 * (l_[:-1] + l_[1:]))
        def res(th): return np.r_[50.0 * (np.array([np.sum(l_ * np.cos(th)), np.sum(l_ * np.sin(th))]) - dd), wb * np.diff(th)]
        th = least_squares(res, th0, method='lm', max_nfev=400).x; el_prev[j] = th
        yz = np.r_[[[0.0, 0.0]], np.cumsum(np.c_[l_ * np.cos(th), l_ * np.sin(th)], axis=0)]; fr = np.r_[0, np.cumsum(l_)] / Lr
        P_ = A_[None] + yz[:, :1] * u_[None] + yz[:, 1:] * q_[None] + (fr * (dAB @ tt))[:, None] * tt[None]
        el_cache[(j, k)] = P_; return P_
    def roll_start(j, k):      # (the fold's starting shape in pose k: the rolled loop times the levator's pull, laid flat along its chord from the crease to the front's end where the pull is gone)
        X = rolled[j][k]; a_ = max(lev[k], ROLL_BRIDLE)
        if ROLL_ELASTICA: return strip_start(j, k, X)
        rest = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[int(cr[j]):R1, j], axis=0), axis=1))]; t_ = (rest / max(rest[-1], 1e-9))[:, None]
        blend = lambda a: a * X + (1 - a) * (X[0] + t_ * (X[-1] - X[0]))
        if ROLL_BRANCH:      # (the column's fold is a strip of fixed length between two ends the pose fixes (the crease, carried; the front's top, held), so it has few shapes: curled out, as at rest, or in. Its start is the outward loop sized by its own length, not by the levator: the blend whose arc length is the strip's rest length, found by bisection. Flattened toward its chord by the levator alone, the start lost its side at shut and the roll turned in across columns 30 to 57)
            L_ = lambda a: float(np.linalg.norm(np.diff(blend(a), axis=0), axis=1).sum()); lo_, hi_ = 0.0, 1.0
            if L_(hi_) <= rest[-1]: return mirror_to_rest(j, X)
            for _ in range(30):
                mid = 0.5 * (lo_ + hi_)
                if L_(mid) < rest[-1]: lo_ = mid
                else: hi_ = mid
            return mirror_to_rest(j, blend(max(hi_, ROLL_BRIDLE)))
        if a_ >= 1.0: return X
        return blend(a_)
    for k, M1 in enumerate(Ms):
        Tb = V[idx][band].copy(); mb = isup[gc[band]]; Tb[mb] = carry_w(V[idx][band][mb], gc[band][mb], M1)      # (the whole band carried: held where pinned, the tarsus's start where free)
        bpos = -np.ones(len(idx), int); bpos[band] = np.arange(int(band.sum()))
        T = V[idx][pin].copy(); m = band[pin]; T[m] = Tb[bpos[np.flatnonzero(pin)[m]]]
        for i_, (r_, c_) in enumerate(zip(gr[pin], gc[pin])):
            if c_ in rolled and r_ > cr[c_]: T[i_] = rolled[c_][k][r_ - cr[c_]]
        pz = dict(pinned=T.tolist())
        gi_, gx_ = [], []
        if PENCIL_ROLL == 2 and rolled:
            gi_ = guess_i.tolist(); gx_ = [roll_start(gc[i_], k)[gr[i_] - cr[gc[i_]]].tolist() for i_ in guess_i]
        if len(tfree): gi_ += tfree.tolist(); gx_ += Tb[bpos[tfree]].tolist()
        if gi_: pz['guess_i'] = gi_; pz['guess_x'] = gx_
        if ROLL_BRANCH and PENCIL_ROLL == 2 and rolled: pz['guess_hard'] = guess_i.tolist()      # (the fold's points keep this start even when the solver predicts the rest from the last two poses: the prediction carries a turnover on)
        poses_guess.append((pz.get('guess_i'), pz.get('guess_x')))
        if DEEP_LAYER and rolled and k > 0: pz.update(deep_floor(k, Tb))
        poses.append(pz)
    print('pencil: %d points of the band held to it (%d on the upper lid), %d free, %d still' % (int(pin.sum()), int((pin & isup[np.clip(gc, 0, n_ - 1)]).sum()), int((~pin & ~fix).sum()), int(fix.sum())))
    re = -np.ones(len(V), int); re[idx] = np.arange(len(idx)); Fk = sc['F'][(re[sc['F']] >= 0).all(1)]; Fl = re[Fk]
    if SKIN_SLACK:      # (the skin's tension lines run along the lid: each grid point's row direction, for lid_skin's slack)
        nb_ = lambda dj: loc[np.clip(lt['i0'] + gr * n_ + (gc + dj) % n_, 0, len(loc) - 1)]
        okg = (g >= 0) & (nb_(1) >= 0) & (nb_(-1) >= 0); ld = np.zeros((len(idx), 3)); ld[okg] = sc['V'][nb_(1)[okg]] - sc['V'][nb_(-1)[okg]]
        ld /= np.maximum(np.linalg.norm(ld, axis=1, keepdims=True), 1e-12); ld[~okg] = 0
    con = dict(lid_dir=ld.tolist()) if SKIN_SLACK else {}
    con.update(dict(contact=np.flatnonzero(fold & ~pin & (gr > cr[np.clip(gc, 0, n_ - 1)] + CONTACT_SKIP)).tolist(), contact_on=np.flatnonzero(band & isup[np.clip(gc, 0, n_ - 1)] & (gr >= lt['wet'])).tolist()) if (PENCIL_CONTACT and lt.get('pocket')) else {})
    if TARSUS_SEAM:      # (the eye's front for the plate to ride on: the cornea, a sphere fitted to the eye build's points standing proud of the ball (for the Warden: radius 7.80 mm, Gullstrand's 7.7; limbus 11.7 mm across))
        ev = sc['ev']; P_ = ev[np.linalg.norm(ev - c, axis=1) > r + 0.15]; xs_ = np.linalg.lstsq(np.c_[2 * P_, np.ones(len(P_))], (P_ ** 2).sum(1), rcond=None)[0]
        con.update(stiff=np.flatnonzero(tars).tolist(), stiff_w=tw_[tars].tolist(), stiff_k=TARSUS_K, stiff_kb=TARSUS_KB, cornea=list(xs_[:3]) + [float(np.sqrt(xs_[3] + xs_[:3] @ xs_[:3]))])
        print('tarsus seam: %d points in the plate (x%g), %d upper lid points free, cornea radius %.2f mm' % (int((tars & ~pin).sum()), TARSUS_K, len(tfree), con['cornea'][3]))
    if TARSUS_SEAM and CREASE_RIDES == 2:      # (the levator's fibres: from each crease point in the tarsus's columns to the plate's top-edge point two rows in, in its own column and two columns either side, a fan)
        pm_ = {(int(r_), int(c_)): q for q, (r_, c_) in enumerate(zip(gr, gc)) if r_ >= 0}; top_ = {}
        for q in np.flatnonzero(tars & (tw_ >= 0.999)): top_[int(gc[q])] = max(top_.get(int(gc[q]), -1), int(gr[q]))
        ties = []
        for j in sorted(top_):
            a_ = pm_.get((int(cr[j]), j))
            if a_ is None or not tcol[j]: continue
            for dj in (-2, 0, 2):
                jj = (j + dj) % n_; b_ = pm_.get((top_.get(jj, -9), jj))
                if b_ is None: continue
                l_ = float(np.linalg.norm(V[idx][a_] - V[idx][b_]))
                if l_ > 0.3: ties.append([int(a_), int(b_), l_, FIBRE_K])
        con['ties'] = ties; print('levator fibres: %d ties from %d crease points, %.1f to %.1f mm long' % (len(ties), len({t[0] for t in ties}), min(t[2] for t in ties), max(t[2] for t in ties)))
    if FOLD_BASTE and rolled:      # (the basting: front row kb + m to underside row kb - m, the two layers mirrored about the roll's bottom, from m = 2 out to the underside's length)
        pm3 = {(int(r_), int(c_)): q for q, (r_, c_) in enumerate(zip(gr, gc)) if r_ >= 0}; bt_ = []
        for j in rolled:
            k0 = int(cr[j]); kb3 = k0 + kb_[j]
            for m_ in range(2, kb3 - k0):
                a_ = pm3.get((kb3 + m_, j))
                if a_ is None: continue
                for dj in (-1, 0, 1):
                    jj = (j + dj) % n_
                    if jj not in rolled: continue
                    b_ = pm3.get((int(cr[jj]) + kb_[jj] - m_, jj))
                    if b_ is None or int(cr[jj]) + kb_[jj] - m_ <= int(cr[jj]): continue
                    l_ = float(np.linalg.norm(V[idx][a_] - V[idx][b_]))
                    if l_ <= BASTE_REACH: bt_.append([int(a_), int(b_), l_, BASTE_K])
        con['ties'] = con.get('ties', []) + bt_; print('fold basted: %d struts, %.2f to %.2f mm' % (len(bt_), min(t[2] for t in bt_), max(t[2] for t in bt_)))
    if FOLD_SELF == 2 and rolled:      # (the fold on itself: its front, from three rows past the roll's bottom out to a dozen rows past the pocket, kept off its underside, the crease's next row to three rows short of the roll's bottom; the roll itself joins them and is left out)
        pm2 = {(int(r_), int(c_)): q for q, (r_, c_) in enumerate(zip(gr, gc)) if r_ >= 0}; si_, so_ = [], []
        for j in rolled:
            k0 = int(cr[j]); kb2 = k0 + kb_[j]
            so_ += [pm2[(r_, j)] for r_ in range(k0 + 1, kb2 - 2) if (r_, j) in pm2]; si_ += [pm2[(r_, j)] for r_ in range(kb2 + 3, R1 + 12) if (r_, j) in pm2]
        con.update(self_i=[int(q) for q in si_], self_on=[int(q) for q in so_]); print('fold self contact: %d front points over %d underside points, gap %.2f mm' % (len(si_), len(so_), 2 * SOOC_SELF))
    if FOLD_UNROLLED and rolled:      # (the fold's rows cut to the length they lie at unrolled: the tucked skin is the skin that lies smooth on the shut lid, so each tucked row's rest length along the lid is the crease row's; it fades to the front's own length at the pocket's end (E: linearly). Read off the tucked mesh, the rows by the roll were 10 to 16 % shorter than the crease row, at shut asked +13 to 15 % in the outer third, and twisted)
        pmap = {(int(r_), int(c_)): q for q, (r_, c_) in enumerate(zip(gr, gc)) if r_ >= 0}; rl = []
        fit_ = None
        if FOLD_FIT and os.path.exists(os.path.join(FOLD_FIT, 'skin_out.json')):      # (FOLD_FIT: a run dir of the same face whose shut pose is the fitting; edges by their vertex ids, the same mesh)
            Xa_ = np.array(json.load(open(os.path.join(FOLD_FIT, 'skin_out.json')))['V']); Ff_ = np.array(json.load(open(os.path.join(FOLD_FIT, 'skin.json')))['F'])
            k0_ = int(FOLD_FIT_FROM * (len(Xa_) - 1)); Ef_ = np.unique(np.sort(np.r_[Ff_[:, [0, 1]], Ff_[:, [1, 2]], Ff_[:, [2, 0]]], 1), axis=0)
            Lf_ = np.mean([np.linalg.norm(Xa_[k][Ef_[:, 0]] - Xa_[k][Ef_[:, 1]], axis=1) for k in range(k0_, len(Xa_))], axis=0); fit_ = {(int(a), int(b)): float(l) for (a, b), l in zip(Ef_, Lf_)}      # (each edge's mean length over the closing poses from FOLD_FIT_FROM of the way on: shut alone left the rows the wrong length partway down, and the 75 % frame tore)
        for j in range(n_):
            j2 = (j + 1) % n_
            if j not in kb_ or j2 not in kb_: continue
            a0, b0 = pmap.get((int(cr[j]), j)), pmap.get((int(cr[j2]), j2))
            if a0 is None or b0 is None: continue
            lc = float(np.linalg.norm(V[idx][a0] - V[idx][b0])); kf = int(cr[j]) + kb_[j]
            for r_ in range(int(cr[j]) + 1, R1):
                a_, b_ = pmap.get((r_, j)), pmap.get((r_ - int(cr[j]) + int(cr[j2]), j2))
                if a_ is None or b_ is None: continue
                lo_ = float(np.linalg.norm(V[idx][a_] - V[idx][b_])); w_ = 1.0 if r_ <= kf else max(0.0, (R1 - 1 - r_) / max(R1 - 1 - kf, 1))
                lt_ = lo_ + w_ * (lc - lo_)
                if fit_ is not None: lt_ = float(np.clip(fit_.get((min(a_, b_), max(a_, b_)), lt_), lo_, lt_))      # (a fitting: the row cut to the length it lies at in the last shut solve, never shorter than the mesh, never longer than the crease row)
                if lt_ > lo_: rl.append([int(a_), int(b_), lt_])
        if ROLL_TAPE > 0:      # (the bridle: the crease row's along-lid edges in the rolled columns cut short and stiffened, as a tape is sewn to the roll line with the cloth eased in)
            nt_ = 0
            for j in range(n_):
                j2 = (j + 1) % n_
                if j not in kb_ or j2 not in kb_: continue
                a0, b0 = pmap.get((int(cr[j]), j)), pmap.get((int(cr[j2]), j2))
                if a0 is None or b0 is None: continue
                rl.append([int(a0), int(b0), (1 - ROLL_TAPE) * float(np.linalg.norm(V[idx][a0] - V[idx][b0])), ROLL_TAPE_K]); nt_ += 1
            print('roll tape: %d crease edges, cut %.0f %% short, x%g' % (nt_, 100 * ROLL_TAPE, ROLL_TAPE_K))
        con['rest_len'] = rl; print('fold rows cut unrolled: %d edges, lengthened up to %.0f %%' % (len(rl), 100 * max([e[2] / np.linalg.norm(V[idx][e[0]] - V[idx][e[1]]) - 1 for e in rl if len(e) == 3] or [0])))
    js = os.path.join(out, 'skin.json'); json.dump(dict(V=V[idx].tolist(), F=Fl.tolist(), pinned=np.flatnonzero(pin).tolist(), fixed=np.flatnonzero(fix).tolist(), fold=np.flatnonzero(fold).tolist(), c=c.tolist(), r=r, poses=poses, **con), open(js, 'w'))
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blink_rs', 'target', 'release', 'lid_skin')
    o = os.path.join(out, 'skin_out.json'); subprocess.run([exe, js, o, 'cache=' + os.path.join(out, 'cache_skin'), 'foldbend=%g' % FOLD_BEND] + list(SKIN_PD), check=True)
    W0 = G[lt['wet']]
    def lash(X, k, per=1):      # (each lash riding whole with the margin column nearest its root, `per` points a lash; the lower lid's stay. Each point by its own nearest column, a lash near the inner corner took two columns' frames and kinked)
        from scipy.spatial import cKDTree
        j = np.repeat(cKDTree(W0).query(X[::per])[1], per); Y = X.copy(); m = isup[j]; Y[m] = carry_w(X[m], j[m], Ms[k]); return Y
    VS = np.array(json.load(open(o))['V'])
    if LASH_ON_PLATE:      # (each lash a rigid rod set in the tarsal plate: its follicle sits in the lid's front lamella just in front of the tarsus, so the plate's solved motion carries it. Per lash the rotation and shift that best map the plate's rest points round its root onto their solved places, a least-squares rigid fit in closed form (Kabsch 1976, one 3 x 3 SVD a lash), replace the prescribed margin path, which the free plate no longer follows)
        from scipy.spatial import cKDTree
        V0_ = V[idx]; pl_ = np.flatnonzero(band & (gr >= lt['wet']) & (gr <= lt['lash'] + 6) & isup[np.clip(gc, 0, n_ - 1)]); tr_ = cKDTree(V0_[pl_])
        def lash(X, k, per=1):
            Y = X.copy(); R0 = X[::per]; j = np.repeat(cKDTree(W0).query(R0)[1], per); m = isup[j]
            nb = tr_.query(R0, k=LASH_FIT_PTS)[1]
            for q in np.flatnonzero(isup[j[::per]]):
                A = V0_[pl_[nb[q]]]; B_ = VS[k][pl_[nb[q]]]; ca, cb = A.mean(0), B_.mean(0); U, _, Wt = np.linalg.svd((A - ca).T @ (B_ - cb)); d_ = np.sign(np.linalg.det(Wt.T @ U.T))
                Rm = Wt.T @ np.diag([1, 1, d_]) @ U.T; sl = slice(q * per, (q + 1) * per); Y[sl] = (X[sl] - ca) @ Rm.T + cb
            return Y
    return (idx, VS), lash


def main_face(a):
    """POSES.json OUTDIR --face GEO.json [--lashes LASHES.npz] [--full | --quick]: the blink on the Warden's own face"""
    from PIL import Image
    from lashes import scene, clay
    frames = json.load(open(a[0])); out = a[1]; os.makedirs(os.path.join(out, 'cache'), exist_ok=True); geo = a[a.index('--face') + 1]
    sc = scene(geo, -1); B = FaceBind(sc, frames[0]); near = np.linalg.norm(sc['V'] - sc['c'], axis=1) < 22.0; tV = B.tie(sc['V'][near])
    L = np.load(a[a.index('--lashes') + 1])['lashes'] if '--lashes' in a else np.zeros((0, 12, 3)); tL = B.tie(L.reshape(-1, 3)) if len(L) else None
    views = [('front', 0.0), ('three', 30.0)] if '--full' in a else [('front', 0.0)]; code = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()[:10]
    lashmove = None
    if '--pencil' in a: skinV, lashmove = solve_skin_pencil(sc, frames, out)
    else: skinV = solve_skin(sc, B, frames, out, roll='--roll' in a) if '--skin' in a else None
    if '--quick' in a: views = [('three', 30.0)]      # (--quick: the 3/4 view at 75 % and shut only, the frames the fold is judged on; the skin solve still runs every pose, as the predictor needs them)
    for v, deg in views:
        ims = []
        for f in frames:
            if '--quick' in a and f['b'] < 0.7: continue
            k = hashlib.sha1(json.dumps([f['lids']['upper']['grid'], f['lids']['lower']['grid'], v, geo, a, code, None if skinV is None else float(skinV[1].sum())]).encode()).hexdigest()[:14]; p = os.path.join(out, 'cache', 'face_' + k + '.png')
            if not os.path.exists(p):
                s2 = dict(sc); V = sc['V'].copy()
                if skinV is not None: V[skinV[0]] = skinV[1][frames.index(f)]
                else: V[near] = B.move(tV, f)
                s2['V'] = V
                Lm = (lashmove(L.reshape(-1, 3), frames.index(f), L.shape[1]).reshape(L.shape) if lashmove else B.move(tL, f, full=True).reshape(L.shape)) if tL is not None else L
                Image.fromarray(clay(s2, list(Lm), 0.035, v, deg)).save(p)
            im = Image.open(p).convert('RGB'); im.save(os.path.join(out, 'face_%s_%03d.png' % (v, round(100 * f['b'])))); ims.append(im)
        if '--quick' in a: print('face view', v, ':', len(ims), 'poses (quick)'); continue
        sm = [i.resize((i.width // 2, i.height // 2)) for i in ims]; seq = sm + sm[-2:0:-1]
        seq[0].save(os.path.join(out, 'face_blink_%s.gif' % v), save_all=True, append_images=seq[1:], duration=[500] + [80] * (len(seq) - 1), loop=0)
        pick = [ims[i] for i in np.linspace(0, len(ims) - 1, 5).round().astype(int)]; w_ = pick[0].width // 2; h_ = pick[0].height // 2
        strip = Image.new('RGB', (w_ * 5, h_), 'white')
        for q, i in enumerate(pick): strip.paste(i.resize((w_, h_)), (q * w_, 0))
        strip.save(os.path.join(out, 'face_strip_%s.png' % v)); print('face view', v, ':', len(ims), 'poses')


def main(a):
    if '--face' in a: return main_face(a)
    from PIL import Image
    frames = json.load(open(a[0])); out = a[1]; os.makedirs(os.path.join(out, 'cache'), exist_ok=True); r = frames[0]['r']
    views = ['front', 'three'] if '--full' in a else ['front']; code = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()[:10]
    G0 = {nm: np.array(frames[0]['lids'][nm]['grid']) for nm in ('upper', 'lower')}; rims = {'upper': rim_row(G0['upper'], RIM_UP, r), 'lower': rim_row(G0['lower'], RIM_LO, r)}
    for v in views:
        ims = []
        for f in frames:
            k = hashlib.sha1(json.dumps([f['lids']['upper']['grid'], f['lids']['lower']['grid'], v, code]).encode()).hexdigest()[:14]; p = os.path.join(out, 'cache', k + '.png')
            if not os.path.exists(p): Image.fromarray(render(f, rims, r, v)).save(p)
            im = Image.open(p).convert('RGB'); im.save(os.path.join(out, 'frame_%s_%03d.png' % (v, round(100 * f['b'])))); ims.append(im)
        seq = ims + ims[-2:0:-1]; seq[0].save(os.path.join(out, 'blink_%s.gif' % v), save_all=True, append_images=seq[1:], duration=[400] + [90] * (len(seq) - 2) + [90], loop=0)
        pick = [ims[i] for i in np.linspace(0, len(ims) - 1, 5).round().astype(int)]; W = sum(i.width for i in pick) // 2
        strip = Image.new('RGB', (W, pick[0].height // 2), 'white'); x = 0
        for i in pick: j = i.resize((i.width // 2, i.height // 2)); strip.paste(j, (x, 0)); x += j.width
        strip.save(os.path.join(out, 'strip_%s.png' % v)); print('view', v, ':', len(ims), 'poses')


if __name__ == '__main__':
    main(sys.argv[1:])
