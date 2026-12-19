"""Trace the poster's iris: camera rays refract at the tear film/cornea (one sphere, Gullstrand: radius 7.8 mm, aqueous index 1.336),
land on the recessed iris plane, and are lit by the key light refracted the same way. The tear film mirrors a window at 2.1 %.
Composited into the raster poster through the cornea mask (lids already cut it)."""
import sys, json, numpy as np
from PIL import Image
base, mask, out = sys.argv[1:4]
info = json.load(open('/home/user/pub/geo2/eye-parts.json')); apexZ = info['apexZ']
W, H = 2400, 1800; az, el, D, tx, ty, fov = np.radians(-12), np.radians(8), 82.0, 3.0, -1.0, 22.0
RC, QC, N_AQ, R_LIMB, R_PUP = 7.568, -0.25, 1.336, 5.85, 1.45   # eye_rt: conicoid cornea fitted to the build (Q from Nishino and Nayar 2006); pupil 2.90 mm at 100 cd/m2 (Watson and Yellott 2012)
cz = apexZ - RC; iz = apexZ - 3.6
C = np.array([tx + D*np.sin(az)*np.cos(el), ty + D*np.sin(el), 4 + D*np.cos(az)*np.cos(el)]); tgt = np.array([tx, ty, 4.0])
fw = tgt - C; fw /= np.linalg.norm(fw); rt = np.cross(fw, [0, 1, 0]); rt /= np.linalg.norm(rt); up = np.cross(rt, fw)
B = np.asarray(Image.open(base).convert('RGB'), np.float32) / 255; M = np.asarray(Image.open(mask).convert('L'), np.float32) / 255
ys, xs = np.nonzero(M > 0.02); t = np.tan(np.radians(fov) / 2)
KG = float(sys.argv[4]) if len(sys.argv) > 4 else 2.2
SS = 3; acc = np.zeros((len(ys), 3), np.float32)
Z = np.load('/tmp/irisnew/iris.npz'); alb = Z['albedo'][::-1].astype(np.float32)            # eye_rt's own iris (linear), row 0 at +y
hg = Z['height'][::-1].astype(np.float32) * 0.25; px = 2 * 6.2 / (hg.shape[0] - 1)                 # relief 0.25 mm (eye_rt, guessed there)
gy, gx = np.gradient(hg, px); nrm = np.stack([-gx, gy, np.ones_like(hg)], 2); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True); nrm = (nrm + 1) / 2
def tex(img, u, v):                                           # bilinear; u right, v up
    h, w = img.shape[:2]; x = np.clip(u * (w - 1), 0, w - 1.001); y = np.clip((1 - v) * (h - 1), 0, h - 1.001)
    x0 = x.astype(int); y0 = y.astype(int); fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy
def refract(d, n, eta):
    c = -(d * n).sum(1, keepdims=True); k = 1 - eta * eta * (1 - c * c); return eta * d + (eta * c - np.sqrt(np.maximum(k, 0))) * n
Lk = np.array([-80, 34, 26.0]); Lk /= np.linalg.norm(Lk)      # the poster's key
Lf = np.array([60, -20, 40.0]); Lf /= np.linalg.norm(Lf)
th = np.radians(40); cp = np.array([-np.sin(th), np.cos(th)]) * 0.52 * R_LIMB
Pc = np.array([cp[0], cp[1], apexZ - RC + np.sqrt(RC * RC - cp @ cp)]); nc = (Pc - np.array([0, 0, apexZ - RC])) / RC; vc = Pc - C; vc /= np.linalg.norm(vc)
Lw = vc - 2 * (vc @ nc) * nc                                  # the window's direction: the camera ray mirrored at that point
a1 = np.cross(Lw, [0, 1, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(a1, Lw)
th2 = np.radians(130); cp2 = np.array([np.sin(th2), np.cos(th2)]) * 0.62 * R_LIMB       # a small kicker low on the other side, at about 4:20
Pk = np.array([cp2[0], cp2[1], apexZ - RC + np.sqrt(RC * RC - cp2 @ cp2)]); nk = (Pk - np.array([0, 0, apexZ - RC])) / RC; vk = Pk - C; vk /= np.linalg.norm(vk); Lq = vk - 2 * (vk @ nk) * nk
ctr = np.array([0, 0, cz])
def photon_map(L, n_side=2600, G=420, half=6.4):
    """Irradiance on the iris plane from a distant light, traced forward through the cornea. Side light crosses the chamber and
    piles up on the far limbus (peripheral light focusing, Coroneo 1991). Returned relative to the light's own irradiance."""
    b1 = np.cross(L, [0, 1, 0]); b1 /= np.linalg.norm(b1); b2 = np.cross(b1, L); g = (np.arange(n_side) + .5) / n_side * 2 - 1
    U, V = np.meshgrid(g * RC, g * RC); o = ctr + U.ravel()[:, None] * b1 + V.ravel()[:, None] * b2 + 30 * L; d = np.broadcast_to(-L, o.shape)
    oc = o - ctr; b = (d * oc).sum(1); disc = b * b - ((oc * oc).sum(1) - RC * RC); ok = disc > 0
    P = o + (-b - np.sqrt(np.maximum(disc, 0)))[:, None] * d; ok &= np.hypot(P[:, 0], P[:, 1]) < R_LIMB; ok &= P[:, 2] > cz
    P = P[ok]; n = (P - ctr) / RC; ci = np.clip((L * n).sum(1), 0, 1); T = 1 - (0.021 + .979 * (1 - ci) ** 5)
    dr = refract(np.broadcast_to(-L, P.shape), n, 1 / N_AQ); ti = (iz - P[:, 2]) / dr[:, 2]; X = P + ti[:, None] * dr
    Hh, _, _ = np.histogram2d(X[:, 1], X[:, 0], bins=G, range=[[-half, half], [-half, half]], weights=T)
    E = Hh * ((2 * RC / n_side) ** 2) / ((2 * half / G) ** 2)
    k = np.exp(-np.arange(-30, 31) ** 2 / (2 * 10.0 ** 2)); k /= k.sum()   # the window is 0.46 rad wide: a penumbra of about 1 mm on the iris
    E = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 0, E); E = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 1, E)
    Dm = np.stack([np.histogram2d(X[:, 1], X[:, 0], bins=G, range=[[-half, half], [-half, half]], weights=T * dr[:, i])[0] for i in range(3)], 2)
    for i in range(3): Dm[:, :, i] = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 1, np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 0, Dm[:, :, i]))
    mean = (T[:, None] * dr).sum(0); mean /= np.linalg.norm(mean); Dm += 1e-6 * mean; Dm /= np.linalg.norm(Dm, axis=2, keepdims=True)
    return E[::-1].astype(np.float32)[:, :, None], Dm[::-1].astype(np.float32)   # row 0 at +y, to read with tex(); the mean way the light travels            # row 0 at +y, to read with tex()
EK, DK = photon_map(Lk); print('key irradiance on the iris: mean %.2f, peak %.2f of the light' % (EK.mean(), EK.max()))
Image.fromarray((np.clip(EK[:, :, 0] / EK.max(), 0, 1) * 255).astype(np.uint8)).save('/tmp/trace/caustic.png')
for sy in range(SS):
  for sx in range(SS):
    px = (xs + (sx + .5) / SS) / W * 2 - 1; py = 1 - (ys + (sy + .5) / SS) / H * 2
    d = fw + px[:, None] * t * W / H * rt + py[:, None] * t * up; d /= np.linalg.norm(d, axis=1, keepdims=True)
    w0 = apexZ - C[2]; A = d[:, 0] ** 2 + d[:, 1] ** 2 + (1 + QC) * d[:, 2] ** 2; Bq = 2 * (C[0] * d[:, 0] + C[1] * d[:, 1]) - 2 * (1 + QC) * w0 * d[:, 2] + 2 * RC * d[:, 2]
    Cq = C[0] ** 2 + C[1] ** 2 + (1 + QC) * w0 ** 2 - 2 * RC * w0; disc = Bq * Bq - 4 * A * Cq; hit = disc > 0
    s = (-Bq - np.sqrt(np.maximum(disc, 0))) / (2 * A); P = C + s[:, None] * d; n = np.stack([P[:, 0], P[:, 1], RC - (1 + QC) * (apexZ - P[:, 2])], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); rhoP = np.hypot(P[:, 0], P[:, 1])
    cosi = np.clip(-(d * n).sum(1), 0, 1); F = 0.021 + (1 - 0.021) * (1 - cosi) ** 5      # tear film: 2.1 % at normal incidence
    # the mirror: a window around the key, 0.46 rad square (0.21 sr), four panes
    R = d + 2 * cosi[:, None] * n; u = R @ a1 / np.maximum(R @ Lw, 1e-3); v = R @ a2 / np.maximum(R @ Lw, 1e-3)
    sm = lambda x, w: np.clip(x / w + .5, 0, 1)
    win = sm(.19 - np.abs(u), .012) * sm(.26 - np.abs(v), .012) * (0.75 + 1.0 * np.clip(v / .26, -1, 1) * .35) * sm(np.abs(u) - .014, .008) * sm(np.abs(v - .04) - .014, .008) * (R @ Lw > 0)
    fillr = np.exp(-((1 - np.clip(R @ Lq, -1, 1)) / 0.0025))                               # a small second light
    spec = F[:, None] * (win[:, None] * np.array([34.0, 32.0, 29.5]) + fillr[:, None] * np.array([16, 17, 19.0]))
    # into the eye
    dr = refract(d, n, 1 / N_AQ); ti = (iz - P[:, 2]) / dr[:, 2]; Q = P + ti[:, None] * dr; rho = np.hypot(Q[:, 0], Q[:, 1])
    a = tex(alb, Q[:, 0] / (2 * 6.2) + .5, Q[:, 1] / (2 * 6.2) + .5)   # the map spans 6.2 mm half-width
    tn = tex(nrm, Q[:, 0] / (2 * 6.2) + .5, Q[:, 1] / (2 * 6.2) + .5) * 2 - 1; tn[:, :2] *= 1.6; tn /= np.linalg.norm(tn, axis=1, keepdims=True)
    def light(L, col, E=None):
        if E is not None:
            Li = -tex(DK, Q[:, 0] / 12.8 + .5, Q[:, 1] / 12.8 + .5); Li /= np.linalg.norm(Li, axis=1, keepdims=True)
            return (tex(E, Q[:, 0] / 12.8 + .5, Q[:, 1] / 12.8 + .5)[:, 0] * np.clip((tn * Li).sum(1) / np.maximum(Li[:, 2], .2), 0, 2.5))[:, None] * col                                         # the light refracts at the cornea above the point it lands on
        Pt = np.stack([Q[:, 0], Q[:, 1], cz + np.sqrt(np.maximum(RC * RC - rho * rho, 1e-6))], 1)
        for _ in range(2):                                     # walk the entry point back along the refracted light
            nn = (Pt - ctr) / RC; Li = -refract(np.broadcast_to(-L, Pt.shape), nn, 1 / N_AQ); tt = (Pt[:, 2] - iz) / Li[:, 2]; X = Q + tt[:, None] * Li
            Pt = np.stack([X[:, 0], X[:, 1], cz + np.sqrt(np.maximum(RC * RC - X[:, 0] ** 2 - X[:, 1] ** 2, 1e-6))], 1)
        rin = np.hypot(Pt[:, 0], Pt[:, 1]); vis = np.clip((R_LIMB + 1.0 - rin) / 2.0, 0, 1); vis = vis * vis * (3 - 2 * vis)          # the limbus shades the recessed iris
        return (np.clip((tn * Li).sum(1), 0, 1) * vis)[:, None] * col
    lit = light(Lk, np.array([3.3, 3.05, 2.8]) * KG, EK) + light(Lf, np.array([.55, .6, .7])) + np.array([.22, .215, .21])
    col = a * lit
    pup = np.clip((rho - R_PUP + .06) / .12, 0, 1)[:, None]; col = col * pup + np.array([.004, .004, .005]) * (1 - pup)
    lim = np.clip((np.maximum(rhoP, rho) - 5.15) / .7, 0, 1)[:, None]; lim = lim * lim * (3 - 2 * lim); col = col * (1 - lim) + np.array([.028, .026, .034]) * lim   # limbal ring
    col = (1 - F[:, None]) * col + spec
    acc += np.where(hit[:, None], col, 0).astype(np.float32); last_rho = rhoP
lin = acc / (SS * SS)
x = lin * 1.0; aces = np.clip((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0, 1) ** (1 / 2.2)   # the raster's tone curve
# blend to the raster outside the limbus so the sclera, lids and bands stay as rendered
edge = np.clip((6.2 - last_rho) / .4, 0, 1) * M[ys, xs]
O = B.copy(); O[ys, xs] = B[ys, xs] * (1 - edge[:, None]) + aces * edge[:, None]
# the catchlight also lies on the sclera's tear film beyond the limbus: keep any highlight
O[ys, xs] = np.maximum(O[ys, xs], np.minimum(aces, 1) * (M[ys, xs] * (aces.mean(1) > .8))[:, None])
Image.fromarray((O * 255 + .5).astype(np.uint8)).save(out, quality=92); print('pixels', len(ys))
