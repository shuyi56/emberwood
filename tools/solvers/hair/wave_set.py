"""Wave set: loose long hair cut, sectioned, curled, sprayed and combed out as a stylist does it, on strands already hung
at rest (a gravity solve), then hung again under gravity with the curl as each strand's rest shape.

    import wave_set as WS
    sec = WS.sections(R, front_d_mm, keys)                 # roots -> sections (rows from the nape up, face frame first)
    n2, rep = WS.cut(X, n, R, sg, keys, WS.is_frame(R, front_d_mm))   # the layered cut (over-directed to the face guide)
    Y, n3, rest, groups, w_coh, rep = WS.curl(X, n2, R, sec, sg, keys)   # the curl and comb-out: the rest shape
    then hang_rods.solve(Y, n3, ..., rest=rest, cohere=(groups, w_coh))

John 2026-12-02: "Read a real stylists guide to wavy hair", "the proper sectioning and curling and hair spraying",
"Do everything properly now". What the guides say (read 2026-12-02), step by step, and how each is done here:

  CUT (Sam Villa "Long Layering and Face Framing", "V-shaped face framing layers"; Behind the Chair "Dry-cutting long
  layers"; SalonToday "10 tips for cutting and blow drying long layered hair"):
    - the face frame's shortest point is "between the cheekbone and the jawline" (Sam Villa): FACE_GUIDE_Z;
    - every section is over-directed forward to that stationary guide ("pulled all the way forward" so the slices
      "wrap around the head shape"), so a hair's length is its way from its root to the guide, and the further from
      the face a root is, the longer it ends; the perimeter (PERIM_Z) caps it. Higher roots come out shorter and lie
      outside: the layers. Lengths are point cut, not a ruled line (POINT_MM).
  SECTION (Sam Villa "6 ways to curl"; Behind the Chair "top 10 wave tips"; Aveda "loose beachy waves"):
    - 1.5 to 2 in sections for a loose flat-wrap wave, sizes varied "for a natural look" (SalonCentric): SEC_MM;
    - rows from the nape up, the crown last; the face frame taken first, from the corner of the eye (ROW_MM rows);
  CURL:
    - lifted, wrapped flat round a 1 in barrel; the curl starts close to the scalp (root to mid-shaft), so here just
      past the raised root's set (CURL_FROM_MM);
    - the face frame curled away from the face, then the direction alternates section to section (BTC top 10 wave
      tips; SalonCentric): each section's helix hand;
    - about 2 in of the ends left out (Sam Villa: "don't curl the last 2 inches or so"): ENDS_OUT_MM;
    - "leave small untouched sections out for an undone look" (BTC): SKIP share of sections uncurled;
  SPRAY AND COOL:
    - caught in the palm so it does not drop and stretch, two shots of firm hold, pressed and left to cool ("heat breaks
      the bonds and cooling sets them"): the curl is the strand's REST shape (hang_rods `rest`), and the section's
      hairs move as one (hang_rods `cohere`);
  COMB OUT:
    - once cool, each curl is combed with a wide-tooth comb or finger-raked, which breaks it into smaller pieces:
      each section split in SUB pieces, each a little out of step (SUB_PHASE) and of its own size (SUB_AMP).

Wave size: the photo's settled wave (photo_waves.WAVE, traced on the reference: wavelength 0.43 HH = 94 mm, 0.045 HH
= 10 mm high). The rest wave is larger and shorter (REST_LAM_MM, REST_AMP_MM) because gravity draws it out;
CALIBRATED against the settled wave measured on the solve (report: wave_lam_mm, wave_amp_mm).
"""
import numpy as np

MM = 1.0 / 219.0
CENTRE = np.array([0.0, 0.06, 0.56])
AXIS = (0.0, 0.04)
# cut
FACE_GUIDE_Z = 0.22         # between the cheekbone (z 0.45) and the jaw (0.05): Sam Villa's shortest point
FACE_GUIDE_TH = 0.95        # its place round the head: the face's edge in front of the ear
WRAP = 1.05                 # DRAFT: a pulled section stands a little off the head on its way (the lift)
HEAD_R = 0.45               # the skull's sphere (HH) the way over the head is measured on
LAYER_GUIDE_Z = -0.25       # the long layers' guide: the base of the neck
PERIM_Z = -0.70             # the perimeter (the hem the gravity solve was hung to)
POINT_MM = 20.0             # DRAFT: point cut depth
# sections
ROW_MM = 25.0               # DRAFT: one row's depth (a 1 in parting)
SEC_MM = (38.0, 50.0)       # 1.5 to 2 in, varied
FRAME_MM = 25.0             # the face frame: roots this near the front hairline, in front of the ear
FRAME_TH = 1.3
CROWN_EL = 1.15             # roots above this elevation (rad) are the crown, curled last
FRAME_HAND = 1             # the face frame's hand against the side (1: as hang_locks reads +1, toward the back first)
SKIP = 0.08                 # DRAFT: share of sections left uncurled
# curl
CURL_FROM_MM = 60.0         # past the raised root's set (raised_roots HELD 35, GONE 80)
CURL_IN_MM = 50.0
ENDS_OUT_MM = 50.0          # 2 in
REST_LAM_MM, REST_AMP_MM = 80.0, 14.0     # CALIBRATED (see the module's note)
SUB = 3                     # pieces a combed-out section breaks into
SUB_PHASE = 0.10            # of a wave, each piece out of step by up to this
SUB_AMP = (0.8, 1.15)
COHERE = 0.25               # the spray's hold


def _hash(keys, salt):
    import stage_cache as SC
    return SC.unit_hash(keys, salt)


def _sm(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def head_coords(R):
    U = R - CENTRE; r = np.linalg.norm(U, axis=1)
    el = np.arcsin(np.clip(U[:, 2] / r, -1, 1))
    th = np.arctan2(R[:, 0] - AXIS[0], -(R[:, 1] - AXIS[1]))
    return th, el, r


def is_frame(R, front_d_mm):
    th = head_coords(R)[0]
    return (front_d_mm < FRAME_MM) & (np.abs(th) < FRAME_TH)


def sections(R, front_d_mm, keys):
    """Section id per root, with: row (0 the nape), hand (+1/-1, the helix's sense: away from the face is +side),
    frame (face frame), skip (left uncurled), order (the order a stylist takes them: face frame, rows up, crown)."""
    th, el, r = head_coords(R)
    side = np.where(th >= 0, 1, -1)
    sec = np.full(len(R), -1); info = []
    frame = is_frame(R, front_d_mm)
    # the face frame: two sections a side along the hairline
    for s in (1, -1):
        m = np.where(frame & (side == s))[0]
        if len(m) == 0:
            continue
        cut = np.median(np.abs(th[m]))
        for k, mm_ in enumerate((m[np.abs(th[m]) < cut], m[np.abs(th[m]) >= cut])):
            sec[mm_] = len(info); info.append(dict(row=-1, hand=s * FRAME_HAND, frame=True, skip=False, side=s))
    rest = np.where(~frame)[0]
    elmin = el[rest].min()
    rr = np.median(r[rest]) / MM
    row = np.floor((el - elmin) * rr / ROW_MM).astype(int)
    crown = el >= CROWN_EL
    nrow = int(row[rest][~crown[rest]].max()) + 1 if (~crown[rest]).any() else 0
    for s in (1, -1):
        for rw in range(nrow + 1):
            m = rest[(side[rest] == s) & ((row[rest] == rw) & ~crown[rest] if rw < nrow else crown[rest])]
            if len(m) == 0:
                continue
            arc = np.abs(th[m]) * r[m] * np.cos(el[m]) / MM if rw < nrow else np.abs(th[m]) * rr * 0.6
            o = np.argsort(arc); a0 = arc[o[0]]; k = 0; edge = a0
            bounds = []
            while edge <= arc[o[-1]]:
                w = SEC_MM[0] + (SEC_MM[1] - SEC_MM[0]) * _hash(np.array([rw * 1000 + k * 2 + (s > 0)]), 7)[0]
                bounds.append(edge + w); edge += w; k += 1
            bi = np.searchsorted(np.array(bounds), arc)
            if len(bounds) > 1 and (arc > bounds[-2]).sum() < 0.4 * (arc <= bounds[0]).sum():
                bi = np.minimum(bi, len(bounds) - 2)                    # (a sliver at the row's end joins its neighbour)
            for j in np.unique(bi):
                mm_ = m[bi == j]
                hand = s * (1 if (j + rw) % 2 == 0 else -1)              # alternating, bricked row to row
                sk = bool(_hash(np.array([len(info) * 7919 + rw]), 11)[0] < SKIP)
                sec[mm_] = len(info); info.append(dict(row=int(rw), hand=int(hand), frame=False, skip=sk, side=s))
    return sec, info


def cut(X, n, R, sg, keys, frame):
    """The layered cut: each hair over-directed forward to the face guide on its side and cut there, capped by the
    perimeter. Returns new node counts and a report."""
    th, el, r = head_coords(R)
    side = np.where(th >= 0, 1, -1)
    # the way a pulled section takes: over the head (a great circle on the skull's sphere) to the face's edge at the
    # guide's angle, then down to the guide. The face frame goes to the face guide; every other section to the long
    # layers' guide at the base of the neck (Sam Villa: the first piece beside the face cut "to about the base of the neck")
    U = (R - CENTRE) / r[:, None]
    C = np.stack([np.sin(FACE_GUIDE_TH * side), -np.cos(FACE_GUIDE_TH * side), np.zeros(len(R))], 1)
    ang = np.arccos(np.clip((U * C).sum(1), -1, 1))
    gz = np.where(frame, FACE_GUIDE_Z, LAYER_GUIDE_Z)
    L_face = WRAP * (HEAD_R * ang + (CENTRE[2] - gz))
    n2 = n.copy(); Ls = np.zeros(len(n)); zend = np.zeros(len(n)); by = np.zeros(len(n), int)
    pc = _hash(keys, 23) * POINT_MM * MM
    for k in range(len(n)):
        p = X[k, :n[k]]
        below = np.where(p[:, 2] <= PERIM_Z)[0]
        L_per = (below[0] if len(below) else n[k] - 1) * sg
        L = min(L_face[k], L_per) - pc[k]
        by[k] = int(L_face[k] < L_per)
        n2[k] = max(4, min(n[k], int(L / sg) + 1))
        Ls[k] = (n2[k] - 1) * sg / MM; zend[k] = p[n2[k] - 1, 2]
    rep = dict(cut_len_mm_p10_50_90=[round(float(v)) for v in np.percentile(Ls, [10, 50, 90])],
               end_z_p10_50_90=[round(float(v), 2) for v in np.percentile(zend, [10, 50, 90])],
               layered_share=round(float(by.mean()), 2))
    return n2, rep


def _frame(m):
    """Along a section's mean path m [N, 3]: tangent, out from the head's axis, and round the head (+theta)."""
    T = np.gradient(m, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    o = m.copy(); o[:, 0] -= AXIS[0]; o[:, 1] -= AXIS[1]; o[:, 2] = 0
    o = o - (o * T).sum(1, keepdims=True) * T; o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
    b = np.cross(T, o)
    th = np.arctan2(m[:, 0] - AXIS[0], -(m[:, 1] - AXIS[1]))
    et = np.stack([np.cos(th), np.sin(th), 0 * th], 1)               # d(position)/d(theta) direction, horizontal
    b *= np.sign((b * et).sum(1, keepdims=True) + 1e-12)
    return T, o, b


def curl(X, n, R, sec, info, sg, keys):
    """The curl set and comb-out. Returns (start Y [S, N, 3] resampled at sg, node counts, rest = Y, group per strand
    (the combed-out piece), cohere weight [S, N], report)."""
    from scipy.cluster.vq import kmeans2
    S, N, _ = X.shape
    s_mm = np.arange(N) * sg / MM
    Y = X.copy(); groups = np.zeros(S, int); g = 0
    amp_of = np.zeros(S); ph_of = np.zeros(S)
    for si, inf in enumerate(info):
        m = np.where(sec == si)[0]
        if len(m) == 0:
            continue
        sub = np.zeros(len(m), int)
        if len(m) >= 2 * SUB:
            _, sub = kmeans2(R[m] / MM, SUB, seed=int(si) + 1, minit='++')
        for j in np.unique(sub):
            groups[m[sub == j]] = g; g += 1
        if inf['skip']:
            continue
        live = np.arange(N)[None] < n[m][:, None]
        cnt = np.maximum(live.sum(0), 1)
        mpath = (X[m] * live[..., None]).sum(0) / cnt[:, None]
        nm = int((cnt >= max(1, 0.5 * len(m))).sum())
        mpath[nm:] = mpath[nm - 1] + (mpath[nm - 1] - mpath[nm - 2]) * np.arange(1, N - nm + 1)[:, None] if nm >= 2 else mpath[nm:]
        T, o, b = _frame(mpath)
        ph0 = 2 * np.pi * _hash(np.array([si * 31 + 5]), 29)[0]
        for j in np.unique(sub):
            mj = m[sub == j]
            dph = 2 * np.pi * SUB_PHASE * (2 * _hash(np.array([si * 97 + int(j)]), 31)[0] - 1)
            ga = SUB_AMP[0] + (SUB_AMP[1] - SUB_AMP[0]) * _hash(np.array([si * 89 + int(j)]), 37)[0]
            for k in mj:
                L = (n[k] - 1) * sg / MM
                A = REST_AMP_MM * MM * ga * _sm(CURL_FROM_MM, CURL_FROM_MM + CURL_IN_MM, s_mm) * (1 - _sm(L - ENDS_OUT_MM - 20, L - ENDS_OUT_MM, s_mm))
                phi = 2 * np.pi * (s_mm - CURL_FROM_MM) / REST_LAM_MM + ph0 + dph
                Y[k] = X[k] + A[:, None] * (np.cos(phi)[:, None] * o + inf['hand'] * np.sin(phi)[:, None] * b)
                amp_of[k] = ga
    # each strand resampled at its step (the curl takes up length: a curled hair ends higher, as a real one does)
    Z = np.zeros_like(Y)
    for k in range(S):
        p = Y[k, :max(n[k], 2)]
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        ss = np.arange(n[k]) * sg
        Z[k, :n[k]] = np.stack([np.interp(ss, a, p[:, c]) for c in range(3)], 1)
        Z[k, n[k]:] = Z[k, n[k] - 1]
    w = COHERE * _sm(CURL_FROM_MM, CURL_FROM_MM + CURL_IN_MM, s_mm)[None] * np.ones((S, 1))
    rep = dict(sections=len(info), frame_sections=sum(1 for i in info if i['frame']), skipped=sum(1 for i in info if i['skip']),
               pieces=int(g), strands_per_section_p50=float(np.median(np.bincount(sec[sec >= 0]))))
    return Z, n, Z.copy(), groups, w, rep


def wave_measure(X, n, sg, from_mm=120.0):
    """The settled wave: per strand, past from_mm, the strand's sideways wander off its own smoothed line (half the
    peak to peak) and its wavelength (twice the mean spacing of the wander's zero crossings)."""
    amps, lams = [], []
    for k in range(len(n)):
        i0 = int(from_mm * MM / sg); p = X[k, i0:n[k]]
        if len(p) < 40:
            continue
        from scipy.ndimage import uniform_filter1d
        w = max(3, int(round(120 * MM / sg)))
        base = uniform_filter1d(p, w, axis=0, mode='nearest')
        d = p - base; d = d[w // 2:-w // 2]
        if len(d) < 20:
            continue
        u, sv, vt = np.linalg.svd(d - d.mean(0), full_matrices=False)
        y = d @ vt[0]
        amps.append((np.percentile(y, 95) - np.percentile(y, 5)) / 2 / MM)
        zc = np.where(np.diff(np.sign(y)) != 0)[0]
        if len(zc) >= 3:
            lams.append(2 * np.mean(np.diff(zc)) * sg / MM)
    return dict(wave_amp_mm_p50=round(float(np.median(amps)), 1) if amps else None,
                wave_lam_mm_p50=round(float(np.median(lams)), 1) if lams else None)
