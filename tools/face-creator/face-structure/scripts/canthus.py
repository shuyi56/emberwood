"""Stage 5c of the retopology: the sculpt's inner eye corner re-cut (John 2026-12-08: "what's wrong with our facial shape,
we can't make tight cusps like that"; chose "Re-cut the sculpt's inner corner").

Measured on the sculpt's eye piece (front view, 0.05 mm raster, section cuts every 1 mm): the lid margins are squared
walls only from x 22 to 24 mm out from the midline (wall drop 2.5 to 4 mm over 0.5 mm). Toward the nose they fade into
a shallow groove (drop 0.6 to 1.2 mm) that runs out near x 17. So the opening's crisp end sits at x 22, which puts the
inner corners 44 mm apart. The norm is 32.9 +- 3.4 mm in women (inner intercanthal distance, PMC10371930). The face
creator's eye warp then pulled that soft end 6.7 mm toward the nose, which stretched the groove into a cone 4 mm long.

The re-cut: each lid margin is carried on along its own tangent at x 24 (where both walls are crisp) until the two meet.
Measured: the upper margin falls 0.65 mm for each mm toward the nose, and the lower one rises 0.20 mm. They meet at x 15.7,
z 44.3 (sculpt mm), so the inner corners are 31.4 mm apart, inside the norm. The angle between the lids there is 44
degrees (the medial canthal angle: 35.8 +- 5.9 in Caucasian faces, 41.3 +- 4.6 in Asian faces, PMC5432423), with a steep
upper lid and a lower lid that bends gently up into the point. Inside the new outline the skin is pushed back to the
opening's floor, so the margins stay square walls right to the corner. Under the new lower margin and over the upper one the sculpt's groove left
the skin low, so there the skin is raised to a margin's height for 2.5 mm out (raised only). The floor eases from the existing one at x 24
(5.3 mm behind the lids) to 1.5 mm behind the skin at the corner: the lids meet there, and the caruncle lies just inside.
Where the eyeball lies under the new opening the floor goes
behind it (0.5 mm), or the floor would stand up to 6 mm in front of the white and hide it. Only points in front of that floor move. The sculpt is mirror-symmetric here (the left side measures within 0.05 mm),
so one outline serves both eyes, by |x|.

    canthus(PP, PT, flat) -> PP with the corner re-cut (sculpt mm: x, up, forward), info
"""
import numpy as np

X0 = 24.0          # where both lid walls are crisp (drop over 0.5 mm: upper 4.1, lower 2.7)
SU, SL = 0.65, 0.20  # the margins' own slopes there, toward the nose (mm per mm): upper falls, lower rises
TIP_D = 1.5        # floor at the corner, mm behind the skin there
EDGE = 0.35        # the wall's width, mm (about half the sculpt's 0.67 mm edge)
SNAP = 0.4         # points this near a new margin are moved onto it (the sculpt's edges are 0.67 mm)
GAP = 3.0          # the floor this far behind the eyeball's front where the ball lies under the opening
BAND = 2.5         # the margins' ledge, mm out from the outline, raised to the lip's height
FADE = 1.5         # past X0 toward the temple the carve fades out over this, into the existing opening


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _front(P, T, x0, x1, z0, z1, res):
    """the frontmost forward depth on a front-view raster (rows from z1 down)"""
    W = int((x1 - x0) / res); H = int((z1 - z0) / res); dep = np.full((H, W), -1e9)
    A = P[T]
    m = (A[:, :, 0].max(1) >= x0) & (A[:, :, 0].min(1) <= x1) & (A[:, :, 1].max(1) >= z0) & (A[:, :, 1].min(1) <= z1)
    for a, b, c in A[m]:
        xa = (np.array([a[0], b[0], c[0]]) - x0) / res; za = (z1 - np.array([a[1], b[1], c[1]])) / res
        i0, i1 = max(0, int(np.floor(xa.min()))), min(W - 1, int(np.ceil(xa.max())))
        j0, j1 = max(0, int(np.floor(za.min()))), min(H - 1, int(np.ceil(za.max())))
        if i1 < i0 or j1 < j0: continue
        gx, gz = np.meshgrid(np.arange(i0, i1 + 1) + 0.5, np.arange(j0, j1 + 1) + 0.5)
        d = (za[1] - za[2]) * (xa[0] - xa[2]) + (xa[2] - xa[1]) * (za[0] - za[2])
        if abs(d) < 1e-12: continue
        l1 = ((za[1] - za[2]) * (gx - xa[2]) + (xa[2] - xa[1]) * (gz - za[2])) / d
        l2 = ((za[2] - za[0]) * (gx - xa[2]) + (xa[0] - xa[2]) * (gz - za[2])) / d; l3 = 1 - l1 - l2
        ok = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6); f = l1 * a[2] + l2 * b[2] + l3 * c[2]
        sub = dep[j0:j1 + 1, i0:i1 + 1]; w = ok & (f > sub); sub[w] = f[w]
    dep[dep < -1e8] = np.nan
    return x0 + (np.arange(W) + 0.5) * res, z1 - (np.arange(H) + 0.5) * res, dep


def walls(xs, zs, dep, x, zc=45.5, k=10):
    """the upper and lower lid margins in one column: the steepest drop into the opening over k rows, above and below zc"""
    i = np.argmin(abs(xs - x)); c = dep[:, i]; res = abs(zs[1] - zs[0])
    dn = np.full(len(c), np.nan); dn[:-k] = c[:-k] - c[k:]; up = np.full(len(c), np.nan); up[k:] = c[k:] - c[:-k]
    a = (zs > zc) & (zs < zc + 8); b = (zs < zc) & (zs > zc - 7)
    ju = np.nanargmax(np.where(a, dn, -9)); jl = np.nanargmax(np.where(b, up, -9))
    return zs[ju] - k * res / 2, dn[ju], zs[jl] + k * res / 2, up[jl], np.nanmin(c[(zs > zc - 7) & (zs < zc + 8)])


def canthus(PP, PT, flat, globe=None):
    P = np.vstack([PP, flat]); T = np.where(PT < 0, len(PP) + (-1 - PT), PT)
    xs, zs, dep = _front(P, T, X0 - 12, X0 + 4, 36, 56, 0.05)
    zu0, du0, zl0, dl0, F0 = walls(xs, zs, dep, X0)
    xE = X0 - (zu0 - zl0) / (SU + SL); zE = zu0 - SU * (X0 - xE)
    surfE = np.nanmax(dep[np.abs(zs - zE) < 0.3][:, np.abs(xs - xE) < 0.3])
    FE = surfE - TIP_D
    au, al = np.arctan(SU), np.arctan(SL)
    ax = np.abs(PP[:, 0]); z = PP[:, 1]; f = PP[:, 2]
    zu = zu0 - SU * (X0 - ax); zl = zl0 + SL * (X0 - ax)
    su, sl_ = (zu - z) * np.cos(au), (z - zl) * np.cos(al)
    # (the sculpt's edges do not run along the new margins, so a carve through them left a saw-tooth edge a triangle deep:
    # points within SNAP of a margin are moved onto it, square to it in the front view, so the wall stands on the line)
    near_u = (np.abs(su) < SNAP) & (np.abs(su) <= np.abs(sl_)); near_l = (np.abs(sl_) < SNAP) & ~near_u
    zone = sm(X0 + FADE, X0, ax) * (ax > xE + 0.6)
    dz_snap = np.where(near_u, su * np.cos(au), 0) + np.where(near_l, -sl_ * np.cos(al), 0)
    dx_snap = np.where(near_u, -su * np.sin(au), 0) + np.where(near_l, -sl_ * np.sin(al), 0)
    inside0 = np.where(near_u, su >= 0, np.where(near_l, sl_ >= 0, True))
    z = z + dz_snap * zone; axn = ax + dx_snap * zone
    zu = zu0 - SU * (X0 - axn); zl = zl0 + SL * (X0 - axn)
    su, sl_ = (zu - z) * np.cos(au), (z - zl) * np.cos(al)
    snapped = (near_u | near_l) & (zone > 0.5)
    s = np.minimum(su, sl_)      # (distance inside the outline, square to each margin)
    s = np.where(snapped, np.where(inside0, EDGE, -1e-3), s)      # (a snapped point is on the line: in the floor if it came from inside, on the lip if not)
    t = np.clip((X0 - ax) / (X0 - xE), 0, 1); floor = F0 + (FE - F0) * t
    if globe is not None:      # (and behind the eyeball wherever it lies under the opening, so the white shows up to its own edge)
        gx, gz, gf, gr = globe; q = gr * gr - (ax - gx) ** 2 - (z - gz) ** 2
        floor = np.where(q > 0, np.minimum(floor, gf + np.sqrt(np.maximum(q, 0)) - GAP), floor)
    w = sm(0, EDGE, s) * sm(X0 + FADE, X0, ax) * (ax > xE - 1)
    push = w * np.maximum(0, f - floor)
    # the lids' own margins, outside the outline: the sculpt's groove ran under the new lower margin and over the upper one,
    # so the skin there is raised to a margin's height (the lip at X0, easing to the skin at the corner), blending back to the
    # lid's own skin BAND mm out. Raised only, never cut.
    lipU = np.nanmax(dep[(zs > zu0) & (zs < zu0 + 1.5)][:, np.abs(xs - X0) < 0.1]); lipL = np.nanmax(dep[(zs < zl0) & (zs > zl0 - 1.5)][:, np.abs(xs - X0) < 0.1])
    def look(xq, zq):
        i = np.clip(np.round((xq - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1); j = np.clip(np.round((zq - zs[0]) / (zs[1] - zs[0])).astype(int), 0, len(zs) - 1)
        return dep[j, i]
    raise_ = np.zeros(len(PP))
    for lip, dist, zline, nz in ((lipU, (z - zu) * np.cos(au), zu, np.cos(au)), (lipL, (zl - z) * np.cos(al), zl, -np.cos(al))):
        L = lip + (surfE - lip) * t
        ref = look(np.clip(ax, xs[0], xs[-1]), zline + np.sign(nz) * BAND / abs(nz))
        q = np.clip(dist / BAND, 0, 1); tgt = L + (ref - L) * sm(0, 1, q)
        wb = (dist >= 0) * (dist < BAND) * sm(X0 + FADE, X0, ax) * (ax > xE - 0.5) * sm(xE - 0.5, xE + 0.5, ax)
        raise_ = np.maximum(raise_, wb * np.maximum(0, np.nan_to_num(tgt, nan=-1e9) - f))
    out = PP.copy(); out[:, 2] = f - push + raise_; out[:, 1] = z; out[:, 0] = np.sign(PP[:, 0]) * axn
    info = dict(x_corner=round(float(xE), 2), z_corner=round(float(zE), 2), en_en=round(2 * float(xE), 1),
                angle=round(float(np.degrees(au + al)), 1), margins_at_X0=[round(float(zu0), 2), round(float(zl0), 2)],
                wall_drops_at_X0=[round(float(du0), 2), round(float(dl0), 2)], floor_X0=round(float(F0), 2), floor_tip=round(float(FE), 2),
                moved=int((push > 0.01).sum()), max_push=round(float(push.max()), 2), snapped=int(snapped.sum()), raised=int((raise_ > 0.01).sum()), max_raise=round(float(raise_.max()), 2), lips_X0=[round(float(lipU), 2), round(float(lipL), 2)])
    return out, info
