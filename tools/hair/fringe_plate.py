"""The bangs as plates: each piece drawn as one solid surface from its roots to its ends (John 2026-12-02: "show the
shape of the bangs as a plate"), on the clay head, with the bend and the roll per 10 mm along it from the root.

    python3 plate.py NAME OUT.png        (NAME-raw.npy, NAME-pid.npy, NAME-across.npy from swept_fringe.py)
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, json, gzip
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import numpy as np
from PIL import Image, ImageDraw
import part_lift as PL, ponytail_flow as PF, scalp_field as SF, root_solve as RS, loose_hang as LH, stage_cache as SC
import render as RD
MM = SF.MM; L = __import__('os').environ.get('FRINGE_SCRATCH', '/tmp/claude-0/-home-user/f494d1aa-4f09-545a-a714-77e6aafe2d25/scratchpad') + '/lift'
head = L + '/warden-head.json.gz'; PF.HEAD = head; PF.CACHE = L + '/field'
import front_locks as FL; FL.install(); PL.install()
B = PF.build(head); body = MQ.body_table()
name, out = sys.argv[1], sys.argv[2]
P = [np.asarray(p, float) for p in np.load(name + '-raw.npy', allow_pickle=True)]
ac = np.load(name + '-across.npy'); pid, acr = ac[:, 0].astype(int), ac[:, 1]
NB, NS = 9, 60
COL = [(0.80, 0.36, 0.25), (0.88, 0.62, 0.22), (0.45, 0.62, 0.30), (0.25, 0.55, 0.70), (0.55, 0.40, 0.70)]
plates = []; rates = {}
for p_ in np.unique(pid):
    ii = np.where(pid == p_)[0]
    # rows across the piece (bands of its hairs by their place across it), stations by share of length from the root
    q = np.quantile(acr[ii], np.linspace(0, 1, NB + 1)); G = np.zeros((NB, NS, 3))
    for b in range(NB):
        mb = ii[(acr[ii] >= q[b]) & (acr[ii] <= q[b + 1])]
        if len(mb) == 0: mb = ii
        R = []
        for i in mb:
            y = P[i]; a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(y, axis=0), axis=1))]
            R.append(np.stack([np.interp(np.linspace(0, a[-1], NS), a, y[:, c]) for c in range(3)], 1))
        G[b] = np.mean(R, 0)
    for _ in range(2):
        G[1:-1] = 0.5 * G[1:-1] + 0.25 * (G[:-2] + G[2:])
    plates.append((p_, G))
    # the plate's bend and roll per 10 mm from the root: the middle row's turn, and the turn of the across direction
    mid = G[NB // 2]; arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))] / MM
    T = np.gradient(mid, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    W = G[-1] - G[0]; W -= (W * T).sum(1, keepdims=True) * T; W /= np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    st = np.arange(0, arc[-1] - 10, 10); bend = []; roll = []
    for s0 in st:
        k0, k1 = np.searchsorted(arc, s0), min(np.searchsorted(arc, s0 + 10), NS - 1)
        bend.append(np.degrees(np.arccos(np.clip(T[k0] @ T[k1], -1, 1))))
        # roll: the across direction carried from k0 to k1 without spin, against the across direction there
        w0 = W[k0] - (W[k0] @ T[k1]) * T[k1]; w0 /= np.linalg.norm(w0)
        roll.append(np.degrees(np.arccos(np.clip(w0 @ W[k1], -1, 1))))
    rates[int(p_)] = (st, np.array(bend), np.array(roll), float(np.linalg.norm(G[-1, NS // 2] - G[0, NS // 2]) / MM))
def splat(cv, col, zb, G, c):
    up = 6; upb = 48
    bi = np.linspace(0, NB - 1, (NB - 1) * upb + 1); si = np.linspace(0, NS - 1, (NS - 1) * up + 1)
    b0 = np.minimum(bi.astype(int), NB - 2); fb = bi - b0; s0 = np.minimum(si.astype(int), NS - 2); fs = si - s0
    A = G[b0][:, s0] * (1 - fs)[None, :, None] + G[b0][:, s0 + 1] * fs[None, :, None]
    Bq = G[b0 + 1][:, s0] * (1 - fs)[None, :, None] + G[b0 + 1][:, s0 + 1] * fs[None, :, None]
    S = A * (1 - fb)[:, None, None] + Bq * fb[:, None, None]
    N = np.cross(np.gradient(S, axis=0), np.gradient(S, axis=1)); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    Lg = RD.unit(RD.LIGHT); sh = 0.35 + 0.65 * np.abs(N @ Lg)
    # station lines every 10 mm of the middle row, so the bend and roll can be read off the plate
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[NB // 2], axis=0), axis=1))] / MM
    arcs = np.interp(si, np.arange(NS), arc); line = (np.abs((arcs + 0.6) % 10 - 0.6) < 0.6)
    edge = np.zeros(len(bi), bool); edge[:6] = edge[-6:] = True
    colr = np.array(c)[None, None] * sh[..., None]
    colr[:, line] *= 0.45; colr[edge] *= 0.45
    X = S.reshape(-1, 3); C = colr.reshape(-1, 3)
    i, j, z, ok = cv.project(X)
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1, 2):
            ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
            order = np.argsort(-z)                         # far first, so the nearest lands last
            w = ok[order] & (z[order] <= zb[jj[order], ii[order]] + 1e-9)
            o = order[w]; col[jj[o], ii[o]] = C[o]; np.minimum.at(zb, (jj[o], ii[o]), z[o])
    return col, zb
RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = None
views = []
for az, box in ((0, (-0.5, 0.5, 0.36, 1.12)), (35, (-0.5, 0.5, 0.36, 1.12)), (90, (-0.5, 0.5, 0.36, 1.12)), (180, (-0.5, 0.5, 0.36, 1.12))):
    cv = RD.Canvas(750, az, box); col, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
    for p_, G in plates:
        col, zb = splat(cv, col, zb, G, COL[(abs(p_) - 1) % len(COL)])
    views.append((RD.to_srgb(col) * 255).astype(np.uint8))
# a top view: the head seen from above (z down the screen's depth): rotate the plates and the head so up faces the camera
img = Image.fromarray(np.concatenate(views[:3], 1))
W_, H_ = img.size; canvas = Image.new('RGB', (W_, H_ + 250), 'white'); canvas.paste(img, (0, 0))
d = ImageDraw.Draw(canvas); y = H_ + 8
d.text((10, y), 'Each coloured plate is one bangs piece from its roots to its ends. Dark lines cross it every 10 mm. Per 10 mm from the root: bend / roll in degrees', fill=(0, 0, 0)); y += 18
for p_ in sorted(rates, key=lambda k: (np.sign(k), abs(k))):
    st, bend, roll, wd = rates[p_]
    c = tuple(int(255 * v) for v in COL[(abs(p_) - 1) % len(COL)])
    d.rectangle((10, y + 2, 22, y + 12), fill=c)
    d.text((28, y), '%s piece %d (%.0f mm wide): ' % ('left ' if p_ > 0 else 'right', abs(p_), wd) + '  '.join('%d:%.0f/%.0f' % (s, b, r) for s, b, r in zip(st[::2], bend[::2], roll[::2])), fill=(0, 0, 0)); y += 18
canvas.save(out)
for p_ in sorted(rates):
    st, bend, roll, wd = rates[p_]
    print(p_, 'width %.0f mm' % wd, 'bend first 30 mm %.0f, 30-60 %.0f, rest %.0f deg per 10 mm; roll first 30 mm %.0f, 30-60 %.0f, rest %.0f' % (bend[:3].mean(), bend[3:6].mean(), bend[6:].mean(), roll[:3].mean(), roll[3:6].mean(), roll[6:].mean()))
