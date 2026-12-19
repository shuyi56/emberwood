"""The fill field: the hair that guides stand for, as a volume the guides lie in.

Why (docs/hair/curly-lifted-roots.md, sections 3 and 6): 1,061 lifted roots hold each other up 28 to 34 mm off the
scalp in a full rod solve, while 128 guides hung alone fall to 6 to 8 mm. The gap grows with the lift (9 mm axis error
at natural lift, 32 mm at 90 deg). The guides get the wave right and miss only the hair underneath them. So a guide
has to carry the volume of the hair it stands for, and push off the hair beside and below it as that hair would.

The model is the density term of the hair statics literature, as hang_rods.py already uses it for the standard
profile: hair volume per volume on a grid, and where the smoothed fill is over a rest packing, each node is pushed down
the gradient of the excess (Stuyck et al. 2024, "Quaffure", arXiv 2412.10061, a penalty on density over a rest value;
after Bando, Chen and Nishita 2003, hair as SPH particles; Petrovic, Henne and Anderson 2005, "Volumetric methods for
simulation and rendering of hair", the hair-on-hair pressure from a fill grid). Here:

  - Each guide node deposits the fibre volume of all the hairs the guide stands for: hairs x pi (d/2)^2 x segment
    length (d 70 um, Robbins ch. 9).
  - The deposit is blurred by a Gaussian of SIGMA_MM (TOOL). A first version spread it over half the guide spacing
    in 3D: that thinned it into the air and into the head, its peak (0.035) never reached the rest, and nothing
    pushed (smoke test, 2026-12-18).
  - The rest is the fill of LOOSE hair, not of a packed lock. Measured on the 90 deg full solve (1,061 rods, creator
    wave with noise) on this grid: fibre share median 0.016, 90th percentile 0.033; the same field from 128 guides:
    median 0.089. Lifted hair is about 98% air. The standard profile's 0.165 is the packing INSIDE a lock (it sizes the
    lock's radius), so it is the wrong rest here. REST_LOOSE 0.02 is CALIBRATED on that solve, to be checked on the
    natural lift (full: 9 to 10 mm root height).
  - The push on a node is K x (excess fill) along -grad(fill), in newtons, so it adds into the rod solver's forces.
    K is CALIBRATED on one full solve (the 90 deg lift with the creator's wave: root height 28 to 34 mm, front area
    544 cm2) and CHECKED on a second (natural lift: 9 to 10 mm, 366 cm2). Until that is run, K_DRAFT is a guess at
    the scale of the head contact (tail_lock_rods HEAD_K, 6e-4 N per mm).
  - The field is rebuilt every EVERY iterations (the hair moves little between them), and only the guides' own nodes
    feel it, so the grid sees the guides as the whole head of hair.

Use it in place of the head contact of tools/solvers/hair/tail_lock_rods.py (it calls the head and adds the push to
what the head returns, so the solver needs no change):

    ff = FillField(sdf_head, lo_mm, hi_mm, hairs_per_node_mm3)
    out = TR.solve(..., head=ff)
    ff.report()          # fill max, share of nodes over rest, mean push

Trouble looks like: fill_max far above rest at the end (K too low), the hair standing as a smooth shell (SIGMA_MM too
high), roots pushed off the scalp (the clamp holds node 0; node 1 then bends hard: lower K near the root).
"""
import numpy as np
from scipy import ndimage as ndi

HAIR_AREA_MM2 = np.pi * 0.035 ** 2      # Robbins ch. 9: 70 um hair
PACKING = 0.165                          # standard_profile: fibre share of a packed lock
SIGMA_MM = 2.0                           # TOOL: blur of the deposit
REST_LOOSE = 0.02                        # CALIBRATED (see the note): fibre share of loose lifted hair
VOXEL_MM = 4.0                           # TOOL
# The rest along the hair (CALIBRATED, 2026-12-18): in the 90 deg full solve, loose hair packs about twice as densely
# at mid-length as at the root (median fibre share by arc length, mm: ratio to the root). With one rest for the whole
# hair, 128 guides matched the root height but came out 20 to 50% too wide at the sides and chin, so the rest follows
# this profile (the natural-lift full solve rises 1 -> 2.8, steeper: the check case)
REST_PROFILE_S = np.array([0, 28, 56, 84, 112, 140, 168, 196, 224, 252, 280], float)
REST_PROFILE = np.array([1.0, 1.1, 1.4, 1.7, 1.9, 2.1, 1.9, 1.8, 1.9, 2.1, 2.1])
K_PROFILE = 5e-2                         # CALIBRATED with the profile (90 deg: 24 / 25 / 26 mm against 28 / 30 / 32;
#                                          natural check: 10.6 / 11.0 / 11.3 against 9.4 / 9.6 / 10.0)
EVERY = 8                                # TOOL: rebuild the field every this many solver iterations
K_DRAFT = 2e-2                           # CALIBRATED on the 90 deg full solve (root height 28 / 30 / 32 mm at 10 / 20 /
#                                          40 mm; 128 guides in the field 27 / 29 / 32), from K 3e-3, 6e-3, 1.2e-2, 2e-2,
#                                          2.4e-2. CHECKED unchanged on natural lift: 12 / 13 / 15 mm against the full
#                                          solve's 9 / 10 / 10 (guides alone 0). See curly-lifted-roots.md section 7


class FillField:
    def __init__(self, head, lo_mm, hi_mm, vol_per_node_mm3, spacing_mm=None, k=K_DRAFT, rest=REST_LOOSE, sigma_mm=SIGMA_MM,
                 voxel_mm=VOXEL_MM, every=EVERY, head_k=6e-4, ramp_mm=0.0, seg_s=None, profile=False):
        """head: the solver's head contact, f(points mm, rad) -> (depth mm, normal); vol_per_node_mm3: fibre volume
        at each node (scalar or per node, the solver's flat order); spacing_mm: unused (kept for callers);
        head_k: the solver's HEAD_K, so the push is returned as an equivalent depth along a direction; ramp_mm with
        seg_s (arc length per node, flat order): the push grows in over the first ramp_mm from the root."""
        self.head, self.k, self.rest, self.every, self.head_k = head, k, rest, int(every), head_k
        self.lo = np.asarray(lo_mm, float); self.vox = float(voxel_mm)
        self.shape = tuple(np.maximum(((np.asarray(hi_mm, float) - self.lo) / self.vox).astype(int) + 1, 2))
        self.vol = vol_per_node_mm3
        self.sig = sigma_mm / self.vox
        self.ramp = None
        self.rest_node = None
        if seg_s is not None and profile:
            self.rest_node = rest * np.interp(np.asarray(seg_s, float), REST_PROFILE_S, REST_PROFILE)
        if ramp_mm and seg_s is not None:
            u = np.clip(np.asarray(seg_s, float) / ramp_mm, 0, 1)
            self.ramp = u * u * (3 - 2 * u)
        self.calls = 0; self.F = None; self.G = None
        self.stats = dict(fill_max=0.0, over_share=0.0, push_mean_N=0.0)

    def _build(self, X):
        q = (X - self.lo) / self.vox
        ix = np.clip(np.rint(q).astype(int), 0, np.array(self.shape) - 1)
        g = np.zeros(self.shape)
        v = np.broadcast_to(np.asarray(self.vol, float), (len(X),))
        np.add.at(g, (ix[:, 0], ix[:, 1], ix[:, 2]), v)
        g = ndi.gaussian_filter(g / self.vox ** 3, max(self.sig, 0.5))
        self.F = g
        if self.rest_node is None:
            ex = np.maximum(g - self.rest, 0.0)
        else:                                   # (per-node rest: the excess is taken at the node, the direction from the fill)
            ex = g
        self.G = [a.astype(np.float32) for a in np.gradient(ex, self.vox)]
        self.ex = ex.astype(np.float32)
        self.stats['fill_max'] = float(g.max())

    def push(self, X):
        """The push on each node (N, 3 per node), from the current field."""
        if self.calls % self.every == 0 or self.F is None:
            self._build(X)
        self.calls += 1
        q = ((X - self.lo) / self.vox).T
        e = ndi.map_coordinates(self.ex, q, order=1, mode='nearest')
        if self.rest_node is not None:
            e = np.maximum(e - self.rest_node, 0.0)
        gr = np.stack([ndi.map_coordinates(a, q, order=1, mode='nearest') for a in self.G], 1)
        n = np.linalg.norm(gr, axis=1, keepdims=True)
        f = -self.k * e[:, None] * gr / np.maximum(n, 1e-12)
        if self.ramp is not None:
            f *= self.ramp[:, None]
        self.stats['over_share'] = float((e > 0).mean())
        self.stats['push_mean_N'] = float(np.linalg.norm(f, axis=1).mean())
        return f

    def __call__(self, pts_mm, rad):
        dep, nrm = self.head(pts_mm, rad)
        v = np.maximum(dep, 0.0)[:, None] * nrm + self.push(pts_mm) / self.head_k
        d = np.linalg.norm(v, axis=1)
        return d, v / np.maximum(d, 1e-12)[:, None]

    def report(self):
        return {k: round(v, 6) for k, v in self.stats.items()}


def draw_slices(settles, labels, out, rest=REST_LOOSE, sigma_mm=SIGMA_MM, voxel_mm=VOXEL_MM):
    """The fill field (fibre share) of each settle, in the side section through the midline and the front section
    through the ears, with the rest's contour. settles: list of (X [S, N, 3] in HH, hairs per strand, length mm)."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MM = 1.0 / 219.0
    lo = np.array([-150.0, -150.0, -120.0]); hi = np.array([150.0, 170.0, 260.0])
    fig, axs = plt.subplots(2, len(settles), figsize=(4.0 * len(settles), 8.2), squeeze=False)
    for c, ((X, hairs, L), lab) in enumerate(zip(settles, labels)):
        P = X.reshape(-1, 3) / MM
        ff = FillField(lambda p, r: (np.zeros(len(p)), np.zeros((len(p), 3))), lo, hi,
                       hairs * HAIR_AREA_MM2 * L / (X.shape[1] - 1), sigma_mm=sigma_mm, voxel_mm=voxel_mm, rest=rest)
        ff._build(P)
        F = ff.F
        ix = int(round((0 - lo[0]) / voxel_mm)); iy = int(round((0.06 / MM - lo[1]) / voxel_mm))
        for r, (sl, ext, ttl) in enumerate(((F[ix].T, [lo[1], hi[1], lo[2], hi[2]], 'side section, midline'),
                                            (F[:, iy].T, [lo[0], hi[0], lo[2], hi[2]], 'front section, through the ears'))):
            ax = axs[r, c]
            im = ax.imshow(sl, origin='lower', extent=ext, cmap='magma', vmin=0, vmax=0.12)
            ax.contour(sl, levels=[rest], colors='c', linewidths=0.8, origin='lower', extent=ext)
            ax.set_title('%s\n%s' % (lab, ttl), fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axs, shrink=0.6, label='fibre share of the volume (cyan: the loose-hair rest %.3f)' % rest)
    fig.savefig(out, dpi=90); plt.close(fig)


if __name__ == '__main__':
    import pickle
    import sys
    # python3 fill_field.py OUT.png HAIRS_TOTAL LENGTH_MM SETTLE.pkl LABEL [SETTLE.pkl LABEL ...]
    out, total, L = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    pairs = sys.argv[4:]
    st, lab = [], []
    for f, l in zip(pairs[::2], pairs[1::2]):
        X = pickle.load(open(f, 'rb'))[0]
        st.append((X, total / len(X), L)); lab.append(l)
    draw_slices(st, lab, out)
