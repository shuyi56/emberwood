"""Bevel the hem over the shoulders, so the lock ends stop flipping out (John 2026-12-18: "explain what stylists call
these flare outs and how its fixed", then "yes" to the bevel).

    python3 tools/hair/curly_roots/bevel.py FIBRES.npz SDF.pkl OUT.npz [--map OUT.png]

Stylists call the flare a flip or kick-out: hair cut to the shoulder lands on it, and the shoulder pushes the ends up
and out (Brit + Co, "How to stop your lob from flipping out"; Hairfinder, "Flipped layers"). The cures are a length off
the shoulder or a bevelled hem: the under layer cut shorter than the top so the top's ends lie over it and turn in.

Measured on the base solve (base_fibres.npz, 1061 rods): 324 locks touch the shoulder top (body field within 6 mm,
surface normal more than 0.35 up, below z -40 mm), almost all of them more than 60 mm out from the midline, at
z -81 mm (median), and run on 32 mm past the first contact (median; p90 108). A bevel of 10 to 15 mm alone leaves
most of those ends on the shoulder, so the bevel is placed at the shoulder: each shoulder lock now ends at its first
contact, minus UNDER_CLEAR_MM for the lowest-rooted (under) locks and plus (BEVEL_MM - UNDER_CLEAR_MM) for the
highest-rooted (top) ones, graded by root height between them. The top layer stays BEVEL_MM longer than the under
layer, so it lies over the under layer's ends as a bevel does. Locks that never touch the shoulder (the back, the
bangs) are not cut. This is a cut on the solved rods; their hang above the cut is kept (EXPERIMENTAL: a re-solve
would let the shorter locks lift a little and the top layer's ends settle onto the under layer).
"""
import os, sys, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'solvers', 'hair'))
import hang_rods as HR  # noqa: E402

MM = 1 / 219.0
CONTACT_MM = 6.0         # TOOL: a node this close to the body counts as lying on it (the lock radius is about 3 mm)
UP = 0.35                # TOOL: the surface faces up (normal z) more than this: the shoulder top, not the neck side
BELOW_MM = -40.0         # TOOL: below the jaw; above it the field is the head and neck
OUT_MM = 60.0            # MEASURED: shoulder contacts lie more than 60 mm from the midline (324 of 331)
UNDER_CLEAR_MM = 10.0    # EXPERIMENTAL: the under layer ends this far above its shoulder contact
BEVEL_MM = 15.0          # STYLE: the top layer is this much longer than the under layer (a 10 to 15 mm bevel)


def contacts(X, n, sdf):
    first = np.full(len(X), -1)
    for g in range(len(X)):
        q = X[g, :n[g]]; d, gr = HR._sample(sdf, q)
        gr = gr / np.maximum(np.linalg.norm(gr, axis=1, keepdims=True), 1e-12)
        c = (d / MM < CONTACT_MM) & (gr[:, 2] > UP) & (q[:, 2] / MM < BELOW_MM) & (np.abs(q[:, 0]) / MM > OUT_MM)
        if c.any():
            first[g] = int(np.argmax(c))
    return first


def bevel(fibres, sdf):
    F = dict(np.load(fibres)); X = F['paths'].astype(float); n = (~np.isnan(X[..., 0])).sum(1)
    seg = np.array([np.linalg.norm(np.diff(X[g, :n[g]], axis=0), axis=1).mean() for g in range(len(X))]) / MM
    first = contacts(X, n, sdf); on = np.where(first >= 0)[0]
    z = X[on, 0, 2]; t = (np.argsort(np.argsort(z)) / max(len(on) - 1, 1))      # 0 the lowest root, 1 the highest
    end_mm = first[on] * seg[on] - UNDER_CLEAR_MM + BEVEL_MM * t
    keep = np.clip(np.floor(end_mm / seg[on]).astype(int) + 1, 2, n[on])
    cut_mm = (n[on] - keep) * seg[on]
    P = X.copy()
    for g, k in zip(on, keep):
        P[g, k:] = np.nan
    F['paths'] = P.astype(np.float32)
    rep = dict(locks=int(len(on)), cut_mm_p10_50_90=np.percentile(cut_mm, [10, 50, 90]).round(1).tolist(),
               uncut=int((cut_mm <= 0).sum()))
    return F, rep, on


if __name__ == '__main__':
    a = sys.argv[1:]
    sdf = pickle.load(open(a[1], 'rb'))
    F, rep, on = bevel(a[0], sdf)
    np.savez_compressed(a[2], **F); print(rep)
