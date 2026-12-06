"""Roll sandbox: iterate on panel 2's topsy rolls alone, in seconds.

Panel 2 of the Warden's nine-panel tutorial (ref9/steps-john-9.png): the gathered top section, tied at the nape, has
its tail passed up and through a hole split above the elastic, so each half of the section turns over into a roll
along one side of a V, the hole left open as a dark hollow over the join.

Inputs come from the full build (tools/hair/half_up.py ... --topsy --second --snapshot INPUTS.npz): every top hair
combed to its slot in the tie, with the tie, the grip and the head. Only the roll is run here; nothing is solved.

    python3 tools/hair/roll_sandbox.py INPUTS.npz OUT.png [--model rope|try32] [--set KEY=VALUE ...] [--ref PANELS.png] [--clay [--field-cache DIR]]

Each run draws, on one sheet at panel 2's scale (mm from the tie, 1.84 mm per panel pixel, hair 162 mm across):
panel 2 cropped round the join, our rolls seen from behind and from the side (each strand shaded by depth, the left
half blue and the right red), and the numbers that matter: the roll's thickness across at five stations from its
outer end to the tie, the hairs at each station, the hair crossing the hollow over the join, how far the roll stands
off the skin, and the sharpest turn of any hair over 15 mm. The same numbers go to OUT.json.

The roll stage is cached on disk keyed on the inputs, the model's parameters and this file's source (stage_cache), so
re-drawing the same roll costs nothing.
"""
import inspect
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import half_up as HU  # noqa: E402
import stage_cache as SC  # noqa: E402

MM = HU.MM
PANEL_MM = 1.84                       # MEASURED: the hair's width in panel 1 (88 px) over head-v14's (0.74 u = 162 mm)
P2_ORIGIN = (137, 0)                  # panel 2's top-left corner in steps-john-9.png (panels 137 px)
P2_TIE_PX = (70.0, 79.0)              # MEASURED panel 2 (5x grid, p2zoom): the join's middle, in the panel's own pixels
REF = '/mnt/attach/project-files/hair-rebuild/messy-low-bun/ref9/steps-john-9.png'

# panel 2's numbers the rolls are judged against (5x grid, earlier tries' measurements)
P2 = dict(roll_deg=36.0, roll_len_mm=63.0, thick_mm=(16.0, 22.0), join_mm=50.0)

# the model's parameters (each one settable with --set KEY=VALUE)
P = dict(
    PHI_ROLL=0.5,        # the rope's packing (PHI_GRIP: a twisted section packs as the tie's bundle); with all of a half's hair
                         # this gives the rope's radius at the tie, checked against panel 2's 16 to 22 mm across
    FLOOR=0.35,          # the rope's radius at its outer end at least this fraction of the tie's (DRAFT: the sheet's own thickness)
    PSI0=0.0,            # the top layer lands on the rope's outside (0, away from the skin; pi/2 = its top, up the V) ...
    V0=0.0,              # ... the layers centred on PSI0 when 0.5, starting there when 0
    ROLL_SENSE=1.0,      # the twist's sense: -1 rolls the hair from the rope's top over its outside and under (r10)
    SENSE_SG=1,          # 1: the sense mirrored left and right by sign (r02 to r09); 0: one sense in each rope's own frame,
                         # whose up side is forced up the V on both, so it is mirrored already (r10)
    SPREAD=1.0,          # ... and the layers under it round the rim through SPREAD*180 deg toward the skin
    ALPHA_DEG=17.0,      # MEASURED panel 2 (John's 1179 px screenshot, 0.49 mm/px): the strands on the rolls' surface run 15 to
                         # 20 deg off the roll's line. The twist rate follows from Hearle's idealised helical yarn (Hearle, Grosberg
                         # and Backer 1969, ch. 4; lock_rods.py): tan(alpha) = 2 pi r T at the rim r, so T = tan(alpha) / (2 pi R_tie)
    RIDE=1.0,            # 1: the rope rides at the combed hair's depth, its inner side a radius under it (r07); 0: on the skin
    PROUD=0.0,           # the rope's axis this many of its radii out past RIDE's depth: the ridge it makes over the hair above (r10)
    DIVE=1.0,            # the hair joining near the tie (the crown's middle) lands on the rope's skin side, under it, so the
                         # hollow over the join is recessed (panel 2's dark V): 0 off, 1 full (r06)
    ROLL_DEG=36.0,       # the curl's line off the level, from panel 2
    ROLL_LEN_MM=63.0,    # its length from panel 2
    GAP_MM=0.0,          # extra opening between the two curls' inner ends at the tie (the hole), beyond touching
    STANDOFF_MM=1.5,     # the curl's skin side off the skin (PILE_MM[0])
    ARRIVE=0.35,         # handle of the arrival curve, as a fraction of the distance to the rope
    TAIL_OPEN_MM=40.0,   # the tail opens to its width over this length below the rope ends (r11)
    TAIL_W=0.0,          # 1: to the grip's own slots across; 0: kept at the rope ends' width (r02 to r10)
    HOLE_T=0.8,          # hair joining the rope past this far along it goes into the hole instead (r08)
    HOLE_W=0.8,          # how far across the hole's floor it spreads, in rope radii from the rope end inward
    EXIT_MM=15.0,        # the hair leaves the rope's end and is in the tail column this far below it (r06)
    BEND=0.6,            # how far the rope turns down into the tie (0 a straight rope, as tries 23 to 32; r04)
    ARRIVE_MM=30.0,      # the arrival curve starts this far up the comb from where the comb meets the rope's line (r03)
    SPLIT='root',        # how the section splits in two: by root x ('root') or by where it reaches the tie ('tie')
)


def turns_15mm(q):
    """The sharpest 3D turn of a strand over 15 mm, in degrees."""
    q = HU.resample(q, 5 * MM)
    if len(q) < 5:
        return 0.0
    d = np.diff(q, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    c = (d[:-3] * d[3:]).sum(1)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))).max())


def rope_rolls(S, p, sdf, HR, log):
    """Accreting rope. The section splits in two at the hole (Lulus "Topsy Ponytail": the hair above the elastic parted
    in two and the tail passed through between), and EVERY hair of each half goes into its roll; none runs straight to
    the tie. Along each half the rope gathers its hair from the outer end in: a hair joins where its comb, seen from
    behind, comes down onto the rope's line, and lies on the rope's rim there (its area grows with the hair joined, at
    PHI_ROLL packing), at an angle round the rim set by its layer in the combed stack (the top layer outside, away from
    the skin; the layer under it toward the skin). The whole rope then turns through the half twist to the tie, so
    each hair is carried round from where it landed."""
    starts, clamp, slots, tie = list(S['starts']), S['clamp'], S['slots'], S['tie']
    n = len(starts); M = 32; w = np.asarray(S['wt'], float)
    out, cl, info = [None] * n, np.zeros(n, int), {}
    gx = np.array([r[0, 0] for r in starts]) if p['SPLIT'] == 'root' else np.array([r[c, 0] for r, c in zip(starts, clamp)])
    left = gx < tie[0]
    for sd in (True, False):
        idx = np.where(left == sd)[0]; sg = -1.0 if sd else 1.0
        Rt = float(np.sqrt(w[idx].sum() * HU.A_HAIR_MM2 / p['PHI_ROLL'] / np.pi)) * MM     # the rope's radius at the tie
        th = np.radians(p['ROLL_DEG']); t = np.linspace(0, 1, M)
        E = tie + np.array([sg * (Rt + 0.5 * p['GAP_MM'] * MM), 0, 0])
        A = E + p['ROLL_LEN_MM'] * MM * np.array([sg * np.cos(th), 0, np.sin(th)])
        d2 = np.array([sg * np.cos(th), np.sin(th)]); nup = np.array([-sg * np.sin(th), np.cos(th)])
        # where each hair comes onto the rope's line (seen from behind), from above
        tj, kj = np.zeros(len(idx)), np.zeros(len(idx), int)
        for m, i in enumerate(idx):
            q = starts[i][:clamp[i] + 1, [0, 2]] - E[[0, 2]]
            o = q @ nup
            k = np.where(o < 0.5 * Rt)[0]; k = int(k[0]) if len(k) else len(q) - 1
            k = int(np.clip(k, 1, len(q) - 2)); kj[m] = k
            tj[m] = 1 - np.clip((q[k] @ d2) / (p['ROLL_LEN_MM'] * MM), 0, 1)
        # the rope's radius along it: the hair joined by then, at PHI_ROLL (a floor of FLOOR of the tie's radius)
        o_ = np.argsort(tj); cum = np.cumsum(w[idx][o_]) / w[idx].sum()
        Rj = np.empty(len(idx)); Rj[o_] = Rt * np.sqrt(np.maximum(cum, p['FLOOR'] ** 2))
        Rs = Rt * np.sqrt(np.maximum(np.interp(t, np.sort(tj), cum, left=0.0), p['FLOOR'] ** 2))
        # the rope's line: from its outer end along panel 2's 36 deg, turning down into the tie so it meets the tail
        # going straight down (a quadratic whose middle handle stands BEND of the rope's rise over the tie, r04)
        Cc = E + np.array([0, 0, p['BEND'] * (A[2] - E[2])])
        X = (1 - t) ** 2 * A[0] + 2 * (1 - t) * t * Cc[0] + t ** 2 * E[0]; Z = (1 - t) ** 2 * A[2] + 2 * (1 - t) * t * Cc[2] + t ** 2 * E[2]
        Y = np.array([HU.back_y(X[k:k + 1], Z[k:k + 1], Rs[k] + p['STANDOFF_MM'] * MM, sdf, HR, tie[1])[0] for k in range(M)])
        if p['RIDE']:
            # (r07) the rope lies where its hair already is, not down on the skin: at each station its axis is at the depth of
            # the combed hair crossing there (the median, a rope radius over the layer under it). r02 to r06 laid it on the
            # skin, 15 to 25 mm under the combed stack, and every hair stepped forward onto it: the shelf in the side view
            Q = np.concatenate([starts[i][:clamp[i] + 1] for i in idx]); Wq = np.concatenate([np.full(clamp[i] + 1, w[i]) for i in idx])
            for k in range(M):
                m_ = np.hypot(Q[:, 0] - X[k], Q[:, 2] - Z[k]) < max(Rs[k], 4 * MM)
                if m_.sum() > 5:
                    Y[k] = max(Y[k], float(np.median(Q[m_, 1])) - p['RIDE'] * Rs[k] + p['PROUD'] * Rs[k])
            from scipy.ndimage import gaussian_filter1d
            Y = gaussian_filter1d(Y, 2.0, mode='nearest')
        Y = Y + (E[1] - Y) * np.clip((t - 0.7) / 0.3, 0, 1) ** 2
        AX = np.stack([X, Y, Z], 1)
        T = np.gradient(AX, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        _, g = HR._sample(sdf, AX); b2 = g - (g * T).sum(1, keepdims=True) * T; b2 /= np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-9)
        b1 = np.cross(T, b2); b1 *= np.sign((b1[:, 2]).mean() or 1.0)          # b2 out of the skin, b1 up the V's side
        # its angle on the rim: its layer in the stack (height off the skin where it joins), outermost layer outside
        hgt = np.array([HR._sample(sdf, starts[i][kj[m]:kj[m] + 1])[0][0] for m, i in enumerate(idx)])
        v = np.argsort(np.argsort(-hgt)) / max(len(idx) - 1, 1)                   # 0 the top layer .. 1 against the skin
        psi = p['PSI0'] + np.pi * p['SPREAD'] * (v - p['V0'])
        g_ = np.clip((tj - 0.5) / 0.4, 0, 1); g_ = g_ * g_ * (3 - 2 * g_) * p['DIVE']
        psi = psi + (np.pi - psi) * g_                                             # (late joiners under the rope)
        Tr = np.tan(np.radians(p['ALPHA_DEG'])) / (2 * np.pi * Rt)                 # turns per unit length (Hearle)
        sax = np.r_[0, np.cumsum(np.linalg.norm(np.diff(AX, axis=0), axis=1))]     # arc length along the rope
        for m, i in enumerate(idx):
            r = starts[i]; c = clamp[i]; L = HU.arclen(r)[-1]
            tt = np.linspace(tj[m], 1, max(int((1 - tj[m]) * p['ROLL_LEN_MM'] / 3.0), 3))
            ph = psi[m] + p['ROLL_SENSE'] * (sg if p['SENSE_SG'] else 1.0) * 2 * np.pi * Tr * (np.interp(tt, t, sax) - np.interp(tj[m], t, sax))
            rho = Rj[m] * np.ones_like(tt)
            ax = np.stack([np.interp(tt, t, AX[:, k]) for k in range(3)], 1)
            B1 = np.stack([np.interp(tt, t, b1[:, k]) for k in range(3)], 1); B2 = np.stack([np.interp(tt, t, b2[:, k]) for k in range(3)], 1)
            roll = ax + rho[:, None] * (np.cos(ph)[:, None] * B2 + np.sin(ph)[:, None] * B1)
            sa = HU.arclen(r[:kj[m] + 1]); k0 = int(np.searchsorted(sa, sa[-1] - p['ARRIVE_MM'] * MM)); k0 = int(np.clip(k0, 1, kj[m]))
            P0 = r[k0]; J = roll[0]                              # (the arrival starts ARRIVE_MM up the comb from the rope's line)
            t0 = r[k0] - r[k0 - 1]; t0 /= max(np.linalg.norm(t0), 1e-12)
            t1 = roll[1] - roll[0]; t1 /= max(np.linalg.norm(t1), 1e-12)
            dl = np.linalg.norm(J - P0); h = p['ARRIVE'] * dl
            b = np.linspace(0, 1, max(int(dl / (3 * MM)), 2) + 1)[1:-1, None]
            arr = (1 - b) ** 3 * P0 + 3 * (1 - b) ** 2 * b * (P0 + t0 * h) + 3 * (1 - b) * b ** 2 * (J - t1 * h) + b ** 3 * J
            tail = HU.col_tail(r[c:] - r[c])
            e = slots[i] - tie
            # (r06) out of the rope's end straight down into the tail, keeping its place across and in depth (the tail
            # column the rope ends make), not back out to a slot in the grip: r02 to r05 sent it out again and it knotted
            e = roll[-1] + np.array([0, 0, -p['EXIT_MM'] * MM])
            # (r11) below the join the tail opens out to its own width (the grip's slots, panel 2's tail about 40 mm across 20 mm
            # down), over TAIL_OPEN_MM, so the two rope ends do not pinch the tail into a 20 mm funnel (r09, r10)
            sl_ = HU.arclen(tail) / MM; ra = np.clip(sl_ / max(p['TAIL_OPEN_MM'], 1e-6), 0, 1); ra = ra * ra * (3 - 2 * ra)
            xt = tie[0] + sg * abs(slots[i][0] - tie[0])                      # (r13: on its own side; r12's left hair took right slots and the tails crossed)
            tail = tail + np.outer(ra, [(xt - e[0]) * p['TAIL_W'], 0, 0])
            Te = roll[-1] - roll[-2]; Te /= max(np.linalg.norm(Te), 1e-12)
            d0 = tail[1] - tail[0] if len(tail) > 1 else np.array([0, 0, -1.0]); d0 /= max(np.linalg.norm(d0), 1e-12)
            he = 0.5 * max(np.linalg.norm(roll[-1] - e), 0.5 * Rt); bb = np.linspace(0, 1, 8)[1:-1, None]
            bz = (1 - bb) ** 3 * roll[-1] + 3 * (1 - bb) ** 2 * bb * (roll[-1] + Te * he) + 3 * (1 - bb) * bb ** 2 * (e - d0 * he) + bb ** 3 * e
            if tj[m] > p['HOLE_T']:
                # (r08) the hair that reaches the rope only at its last stretch (the crown's middle) does not go round it: it
                # goes down into the hole between the rope ends, under them, straight into the tail (Lulus: the tail is
                # pulled through the gap above the elastic, so the middle of the section is the hole's floor). r06 and r07
                # put it on the rope for its last few mm and it knotted there
                e = np.array([E[0] - sg * Rt * p['HOLE_W'] * (1 - v[m]), ax[-1][1] - 0.6 * Rt, E[2] - p['EXIT_MM'] * MM])
                dl = np.linalg.norm(e - P0); h = 0.4 * dl; dn = np.array([0, 0, -1.0])
                b = np.linspace(0, 1, max(int(dl / (3 * MM)), 2) + 1)[1:, None]
                arr = (1 - b) ** 3 * P0 + 3 * (1 - b) ** 2 * b * (P0 + t0 * h) + 3 * (1 - b) * b ** 2 * (e - dn * h) + b ** 3 * e
                full = HU.fit_length(HU.resample(np.vstack([r[:k0 + 1], arr, e + tail[1:]]), HU.SEG_MM * MM), L)
                out[i] = full; cl[i] = int(np.argmin(np.linalg.norm(full - e, axis=1))); continue
            full = HU.fit_length(HU.resample(np.vstack([r[:k0 + 1], arr, roll, bz, e + tail]), HU.SEG_MM * MM), L)
            out[i] = full; cl[i] = int(np.argmin(np.linalg.norm(full - e, axis=1)))
        log('rope %s: %d strands, radius at the tie %.1f mm, join t p10/50/90 %s' % ('left' if sd else 'right', len(idx), Rt / MM, np.percentile(tj, [10, 50, 90]).round(2)))
        info['left' if sd else 'right'] = dict(strands=int(len(idx)), R_tie_mm=round(Rt / MM, 1), join_t_p10_50_90=np.percentile(tj, [10, 50, 90]).round(2).tolist(),
                                               axis=AX.tolist(), E=E.tolist())
    return out, cl, info


def try32_rolls(S, p, sdf, HR, log):
    """The full build's rolls as they are (half_up.topsy_rolls, try 32), unsettled: the baseline."""
    out, cl = HU.topsy_rolls(list(S['starts']), S['clamp'], S['slots'], S['tie'], S['r_grip'], sdf, HR, log)
    info = {}
    R = HU.ROLL_THICK_MM * 0.5 * MM; th = np.radians(HU.ROLL_DEG); t = np.linspace(0, 1, 32)
    for nm, sg in (('left', -1.0), ('right', 1.0)):
        E = S['tie'] + np.array([sg * R, 0, 0]); A = E + HU.ROLL_LEN_MM * MM * np.array([sg * np.cos(th), 0, np.sin(th)])
        AX = A + np.outer(t, E - A); AX[:, 1] = HU.back_y(AX[:, 0], AX[:, 2], R, sdf, HR, S['tie'][1])
        info[nm] = dict(axis=AX.tolist(), E=E.tolist())
    return out, cl, info


def topsy_hand(S, p, sdf, HR, log):
    """Panel 2 as a hand move in the rope solver (tools/hair/topsy_move.py)."""
    import topsy_move as TM
    return TM.run(S, p, sdf, HR, log, CACHE)


MODELS = dict(rope=rope_rolls, try32=try32_rolls, topsy=topsy_hand)


def measure(paths, w, S, info, p):
    """The numbers against panel 2."""
    tie = S['tie']; rep = {}
    th = np.radians(p.get('ROLL_DEG', HU.ROLL_DEG)); RL = p.get('ROLL_LEN_MM', HU.ROLL_LEN_MM); R = 10 * MM
    for name, sg in (('left', -1.0), ('right', 1.0)):
        E = np.array(info[name]['E'])[[0, 2]]; d = np.array([sg * np.cos(th), np.sin(th)]); nn = np.array([-d[1], d[0]])
        AX = np.array(info[name]['axis'])
        st = []
        for f in (0.1, 0.3, 0.5, 0.7, 0.9):                      # stations from the outer end (0) to the tie (1)
            ai_ = int(round(f * (len(AX) - 1)))                  # (the station on the rope's own line, curved or straight)
            c = AX[ai_][[0, 2]]; tg_ = AX[min(ai_ + 1, len(AX) - 1)][[0, 2]] - AX[max(ai_ - 1, 0)][[0, 2]]; d = tg_ / max(np.linalg.norm(tg_), 1e-12); nn = np.array([-d[1], d[0]])
            offs, hs, n_, sk = [], [], 0.0, []
            for q, w_ in zip(paths, w):
                qq = q[:, [0, 2]] - c; s = qq @ d; o = qq @ nn
                k = np.where((s[:-1] * s[1:] <= 0) & (np.abs(o[:-1]) < 2.0 * R) & (q[:-1, 2] > tie[2] - 0.02))[0]
                for j in k:
                    offs.append(o[j] / MM); n_ += w_
            offs = np.array(offs)
            th_ = float(np.percentile(offs, 95) - np.percentile(offs, 5)) if len(offs) > 8 else 0.0
            ai = int(round(f * (len(AX) - 1)))
            dsk, _ = HU.RS.HR._sample(SDF, AX[ai:ai + 1])
            st.append(dict(at=f, thick_mm=round(th_, 1), hairs=int(n_), axis_off_skin_mm=round(float(dsk[0]) / MM, 1)))
        rep[name] = st
    # the hollow over the join: hair crossing the box 5 to 25 mm over the tie, within 8 mm of the midline, seen from behind
    hol = 0.0
    for q, w_ in zip(paths, w):
        x = (q[:, 0] - tie[0]) / MM; z = (q[:, 2] - tie[2]) / MM
        if ((np.abs(x) < 8) & (z > 5) & (z < 25)).any():
            hol += w_
    rep['hollow_hairs'] = int(hol)
    hs = []
    for q in paths:
        x = (q[:, 0] - tie[0]) / MM; z = (q[:, 2] - tie[2]) / MM; m_ = (np.abs(x) < 8) & (z > 5) & (z < 25)
        if m_.any():
            hs.append(np.median(HU.RS.HR._sample(SDF, q[m_])[0]) / MM)
    tops = []
    for name in ('left', 'right'):
        AX = np.array(info[name]['axis']); k = int(0.7 * (len(AX) - 1))
        tops.append(HU.RS.HR._sample(SDF, AX[k:k + 1])[0][0] / MM + info[name].get('R_tie_mm', 10.0))
    rep['hollow_recess_mm'] = round(float(np.mean(tops) - (np.median(hs) if hs else 0.0)), 1)
    tb = np.array([turns_15mm(q[:max(c_, 3) + 1]) for q, c_ in zip(paths, CL)])
    rep['turn_15mm_deg_p50_p90_max'] = np.percentile(tb, [50, 90, 100]).round(0).tolist()
    return rep


def draw(paths, left, S, rep, p, out, label, ref):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from PIL import Image
    tie = S['tie']
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.6), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    xl, zl = (-90, 90), (-40, 90)
    if os.path.exists(ref):
        im = np.asarray(Image.open(ref).convert('RGB'))
        ox, oy = P2_ORIGIN; cx, cy = ox + P2_TIE_PX[0], oy + P2_TIE_PX[1]
        ax[0].imshow(im, extent=[(-cx) * PANEL_MM, (im.shape[1] - cx) * PANEL_MM, (cy - im.shape[0]) * PANEL_MM, cy * PANEL_MM])
    ax[0].set_title('panel 2 (mm from the join, 1.84 mm/px)')
    H = HEAD
    hb = H[(H[:, 1] > tie[1] - 0.25)]
    ax[1].scatter((hb[:, 0] - tie[0]) / MM, (hb[:, 2] - tie[2]) / MM, s=0.3, c='#e8d8c8', zorder=0)
    ax[2].scatter(-(H[:, 1] - tie[1]) / MM, (H[:, 2] - tie[2]) / MM, s=0.3, c='#e8d8c8', zorder=0)
    ys = np.concatenate([q[:, 1] for q in paths]); y0, y1 = np.percentile(ys, [5, 99.5])
    order = np.argsort([np.median(q[:, 1]) for q in paths])
    for i in order:
        q = paths[i]; base = np.array([0.15, 0.35, 0.85]) if left[i] else np.array([0.85, 0.2, 0.15])
        k = float(np.clip((np.median(q[:, 1]) - y0) / max(y1 - y0, 1e-9), 0, 1))
        col = base * (0.35 + 0.65 * k)
        ax[1].plot((q[:, 0] - tie[0]) / MM, (q[:, 2] - tie[2]) / MM, c=col, lw=0.35, alpha=0.6)
        ax[2].plot(-(q[:, 1] - tie[1]) / MM, (q[:, 2] - tie[2]) / MM, c=col, lw=0.35, alpha=0.4)
    for a_, t_ in zip(ax, ('', 'back view (mm from the tie; lighter = nearer the viewer)', 'side view (mm; back to the left)')):
        a_.set_xlim(*xl if a_ is not ax[2] else (-70, 60)); a_.set_ylim(*zl); a_.set_aspect('equal'); a_.grid(alpha=0.3)
        if t_:
            a_.set_title(t_)
    lines = []
    for nm in ('left', 'right'):
        lines.append('%s roll thick mm (outer..tie): %s   hairs: %s' % (nm, ' '.join('%.0f' % s['thick_mm'] for s in rep[nm]), ' '.join('%d' % (s['hairs'] / 1000) + 'k' for s in rep[nm])))
    lines.append('hollow over the join: %d hairs, %.0f mm below the rolls\' tops   sharpest turn in 15 mm p50/p90/max: %s deg   panel 2: thick %d-%d mm, %d deg, %d mm long'
                 % (rep['hollow_hairs'], rep['hollow_recess_mm'], '/'.join('%.0f' % v for v in rep['turn_15mm_deg_p50_p90_max']), P2['thick_mm'][0], P2['thick_mm'][1], P2['roll_deg'], P2['roll_len_mm']))
    fig.suptitle(label + '\n' + '\n'.join(lines), fontsize=9, ha='left', x=0.01)
    fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(out, dpi=110); plt.close(fig)


def clay(paths, w, head, field_cache, out, size=520):
    """A quick clay view of the roll area alone (the top section's hair on the head, nothing else): from behind, from
    the back 3/4 and from the side, boxes round the tie. Uses the build's own renderer (bun_wind.render's pipeline)."""
    import gzip
    import ponytail_flow as PF, part_lift as PL, front_locks as FL, render as RD, ponytail_render as PR, scalp_field as SF
    from PIL import Image, ImageDraw
    PF.HEAD = head; PF.CACHE = field_cache; FL.install(); PL.install()
    B = PF.build(head)
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    Pd = np.array([PR.resample(q, n=150) for q in paths])
    PL.with_depth(RD, B['surf'])
    tiles = []
    for az, label, box in ((180, 'back', (-0.62, 0.62, 0.05, 1.0)), (135, 'back 3/4', (-0.62, 0.62, 0.05, 1.0)), (90, 'side', (-0.62, 0.62, 0.05, 1.0))):
        cv = RD.Canvas(size, az, box); PL.DEPTH['px'] = cv.px
        bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
        img = RD.render_hair(cv, Pd, 'clay', bg, zb, np.asarray(w, float))
        tiles.append((Image.fromarray((RD.to_srgb(img) * 255).astype(np.uint8)), label))
    sheet = Image.new('RGB', (sum(t.width for t, _ in tiles), max(t.height for t, _ in tiles) + 22), 'white'); x = 0; dr = ImageDraw.Draw(sheet)
    for t, label in tiles:
        sheet.paste(t, (x, 22)); dr.text((x + 6, 5), label, fill=0); x += t.width
    sheet.save(out)


def main():
    a = sys.argv[1:]
    inp, out = a[:2]
    model = a[a.index('--model') + 1] if '--model' in a else 'rope'
    ref = a[a.index('--ref') + 1] if '--ref' in a else REF
    p = dict(P)
    for i, x in enumerate(a):
        if x == '--set':
            k, v = a[i + 1].split('=', 1)
            if k in P:
                p[k] = type(P[k])(v) if not isinstance(P[k], str) else v
            else:
                import topsy_move as TM
                p[k] = type(TM.P[k])(v)
    t0 = time.time()
    S = dict(np.load(inp, allow_pickle=True))
    for k in ('tie', 'slots', 'clamp'):
        S[k] = np.asarray(S[k])
    for k in ('r_grip', 'grip_aspect', 'hairs_per_top'):
        S[k] = float(S[k])
    head, cache = str(S['head']), str(S['cache'])
    global SDF, HEAD, CL, CACHE
    CACHE = str(S['cache'])
    import scalp_field as SF
    HR = HU.RS.HR if hasattr(HU, 'RS') else None
    import root_solve as RS
    HU.RS = RS; HR = RS.HR
    SDF = HU.body_sdf(head, cache); HEAD = SF.load_head(head)
    t1 = time.time()
    key = (SC.arr_key(np.concatenate(list(S['starts']))), SC.arr_key(S['tie']), model, tuple(sorted(p.items())), SC.src_key(inspect.getsource(sys.modules[__name__])), SC.src_key(inspect.getsource(HU.back_y)), SC.src_key(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'topsy_move.py')).read()))
    paths, CL, info = SC.cached(cache, 'roll-sandbox', key, lambda: MODELS[model](S, p, SDF, HR, lambda m: print(m, file=sys.stderr)), keep=12)
    t2 = time.time()
    w = np.asarray(S['wt'], float)
    tie = S['tie']
    left = np.array([q[0, 0] < tie[0] for q in S['starts']])
    rep = measure(paths, w, S, info, p)
    t3 = time.time()
    rep['params'] = p; rep['model'] = model
    rep['timing_s'] = dict(load=round(t1 - t0, 1), roll=round(t2 - t1, 1), measure=round(t3 - t2, 1))
    draw(paths, left, S, rep, p, out, '%s  model %s  %s' % (os.path.basename(out), model, ' '.join('%s=%s' % kv for kv in p.items())), ref)
    rep['timing_s']['draw'] = round(time.time() - t3, 1)
    json.dump(rep, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1, default=float)
    np.savez_compressed(os.path.splitext(out)[0] + '.npz', paths=np.array(paths, dtype=object), clamp=CL)
    if '--clay' in a:
        t4 = time.time()
        fc = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(os.path.dirname(cache), 'field')
        clay(paths, w, head, fc, os.path.splitext(out)[0] + '-clay.png')
        rep['timing_s']['clay'] = round(time.time() - t4, 1)
        json.dump(rep, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ('left', 'right', 'hollow_hairs', 'hollow_recess_mm', 'turn_15mm_deg_p50_p90_max', 'timing_s')}, default=float))


if __name__ == '__main__':
    main()
