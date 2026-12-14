# usage: python3 tools/gauges/face/brow_ideal_ridge.py OUT.png   (an idealized brow ridge as terrain with the rest field; docs/faces/brow-solver-params.md)
# an idealized brow ridge drawn as a mountain (terrain, contours, crest line) with the brow's rest field on it.
# x: mm from the midline (medial canthus 14, lateral limbus 35, lateral canthus 44); y: mm above the medial canthi;
# z: how far the skin stands forward (the terrain's height), mm.
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy.ndimage import gaussian_filter
from scipy.interpolate import PchipInterpolator
def xi(xs, ys):
    f = PchipInterpolator(xs, ys, extrapolate=True)
    return lambda x: f(np.clip(x, xs[0], xs[-1]))
# brow top: Park 2017 young women, above the medial canthi (medial canthus, lateral limbus, lateral canthus, end)
X4 = [14, 35, 44, 62]
top = xi(X4, [26.4, 31.0, 28.4, 21.6])
# width: widest medially, tapering to the tail (Hall 2009); JCAS max 13 mm. EXPERIMENTAL values 9, 7, 6, 2
wid = xi(X4, [9.0, 7.0, 6.0, 2.0])
# brow lower edge over the rim: 0.5-1 mm medially, about 3 at the apex, 1-2 at the tail (Kashkouli, PMC5587258)
off = xi(X4, [0.75, 3.0, 2.5, 1.5])
low = lambda x: top(x) - wid(x)
_mg = xi([4, 9, 14, 24, 35, 44, 53, 62, 70], [13.0, 15.0, 16.6, 19.6, 21.0, 19.9, 18.9, 18.1, 17.0])      # the bony margin: low - off at the four stations, carried smoothly to the nose root and the temple
margin = _mg
# the skin's crest stands above the bony margin: 5.4 mm of tissue (De Greef 2006, supraorbital) over a margin that
# rounds from facing down to facing forward, so the skin's most forward line lies over the bone's front, not its edge.
# EXPERIMENTAL: the crest at 0.35 of the brow's width up from its lower edge
crest = (lambda g: (lambda x: margin(x) + g(x)))(xi([4, 14, 35, 44, 62, 70], [3.0, 3.9, 5.45, 4.6, 2.2, 2.0]))      # margin + off + 0.35 width at the four stations, smooth beyond them
rim = crest
# the ridge covers the medial half to two thirds of the orbit (Lemke 1982): the drop into the socket fades laterally
drop = xi([0, 14, 35, 48, 70], [6.0, 8.0, 8.0, 4.0, 1.5])      # EXPERIMENTAL depths, mm
x = np.linspace(4, 70, 331); y = np.linspace(0, 46, 231); XX, YY = np.meshgrid(x, y)
u = YY - rim(XX); sg = np.clip(rim(XX) - margin(XX), 2.0, None)
Z = np.where(u > 0, -0.18 * u, 0) \
    - drop(XX) * (1 - np.exp(-np.clip(-u, 0, None) ** 2 / (2 * sg ** 2)))      # EXPERIMENTAL: the steepest turn falls on the bony margin (a Gaussian shoulder whose sigma is the crest-to-margin distance)
Z -= 0.0025 * np.clip(XX - 10, 0, None) ** 2                           # the face turns back toward the temple
Z = gaussian_filter(Z, 1.2)
dy, dx = np.gradient(Z, y, x)
# the rest field (docs/faces/brow-solver-params.md): s along the brow, t across (-1 lower edge, +1 top)
x0, x1 = 14.0, 62.0
def theta(px, py):
    s = (px - x0) / (x1 - x0); t = np.clip(2 * (py - low(px)) / wid(px) - 1, -1, 1)
    head = np.interp(s, [0, 0.04, 0.12], [88, 60, 40])
    body = -9 * t + 3
    tail = body + np.interp(s, [0.62, 1.0], [0, -20]) - 6 * np.clip(t, 0, 1) * np.interp(s, [0.62, 1.0], [0, 1])
    a = np.where(s < 0.12, head * (1 - s / 0.12) + body * (s / 0.12), np.where(s < 0.62, body, tail))
    eps = 0.5; dl = (low(px + eps) - low(px - eps) + top(px + eps) - top(px - eps)) / (4 * eps)
    return np.radians(a) + np.arctan(dl)               # against the spine, then into the frame
def inside(px, py): return (px >= x0) & (px <= x1) & (py >= low(px) - 0.2) & (py <= top(px) + 0.2)
def hair(px, py, L=8.0, h=0.25):
    P = [(px, py)]
    for _ in range(int(L / h)):
        a = theta(px, py); px += h * np.cos(a); py += h * np.sin(a)
        if not inside(px, py): break
        P.append((px, py))
    return np.array(P)
rng = np.random.default_rng(3); hairs = []
for sx in np.arange(x0 + 0.3, x1, 1.1):
    sx = sx + 0.5 * rng.random()
    n = max(2, int(wid(sx) / 1.3))
    for k in range(n):
        py = low(sx) + wid(sx) * (k + 0.5 + 0.3 * rng.standard_normal()) / n
        if inside(sx, py): hairs.append(hair(sx, py, L=np.interp(sx, [x0, 20, 50, x1], [5, 8, 8, 6.5])))
zat = lambda P: np.array([Z[np.clip(np.searchsorted(y, q[1]), 0, len(y) - 1), np.clip(np.searchsorted(x, q[0]), 0, len(x) - 1)] for q in P])
ls = LightSource(azdeg=315, altdeg=35); shade = ls.hillshade(Z, vert_exag=1.0, dx=x[1] - x[0], dy=y[1] - y[0])
fig = plt.figure(figsize=(20, 14))
# 1. the map: hillshade, contours every 1 mm of height, the crest, the brow and its field
ax = fig.add_subplot(2, 2, 1)
ax.imshow(shade, extent=[x[0], x[-1], y[0], y[-1]], origin='lower', cmap='gray', vmin=0, vmax=1)
cs = ax.contour(XX, YY, Z, levels=np.arange(-12, 1, 1.0), colors='sienna', linewidths=0.5)
ax.clabel(cs, cs.levels[::3], fontsize=6, fmt='%d')
tilt = np.degrees(np.arctan(np.hypot(dx, dy)))
ax.contour(XX, YY, np.where(YY < rim(XX) - 0.3, tilt, 0), levels=[30], colors='orange', linewidths=1.6)
xs = np.linspace(4, 70, 200); ax.plot(xs, rim(xs), 'r-', lw=1.8, label='skin crest (most forward)'); ax.plot(xs, margin(xs), 'b--', lw=1.2, label='bony margin under the skin')
xb = np.linspace(x0, x1, 120); ax.plot(xb, top(xb), color='k', lw=0.8); ax.plot(xb, low(xb), color='k', lw=0.8, label='brow band')
for H in hairs: ax.plot(H[:, 0], H[:, 1], color='#2a1a10', lw=0.8)
ax.plot([], [], color='orange', lw=1.6, label='skin at 30 deg (both edges of the steep turn)')
for xx, nm in ((14, 'medial canthus'), (35, 'lateral limbus'), (44, 'lateral canthus')): ax.axvline(xx, color='steelblue', lw=0.5, ls=':'); ax.text(xx + 0.4, 1, nm, fontsize=7, color='steelblue')
ax.set_aspect('equal'); ax.set_title('Map: hillshade, 1 mm contours, crest in red, the rest field on the brow'); ax.legend(fontsize=7, loc='upper right'); ax.set_xlabel('mm from the midline'); ax.set_ylabel('mm above the medial canthi')
# 2. the mountain: oblique, lit from above
ax3 = fig.add_subplot(2, 2, 2, projection='3d', computed_zorder=False)
E = 2.0      # the height drawn twice its size, so the range reads as a mountain
rgb = ls.shade(Z, cmap=plt.cm.copper, vert_exag=E, blend_mode='soft')
st = 2; ax3.plot_surface(XX[::st, ::st], YY[::st, ::st], E * Z[::st, ::st], facecolors=rgb[::st, ::st], rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1)
ax3.contour(XX, YY, E * Z, levels=E * np.arange(-12, 1, 1.0), colors='sienna', linewidths=0.4, zorder=2)
ax3.plot(xs, rim(xs), E * zat(np.c_[xs, rim(xs)]) + 0.2, 'r-', lw=2, zorder=3)
for H in hairs: ax3.plot(H[:, 0], H[:, 1], E * zat(H) + 0.3, color='#1a0e08', lw=0.7, zorder=4)
ax3.view_init(elev=38, azim=-60); ax3.set_box_aspect((66, 46, 30)); ax3.set_title('The mountain (height x2): the crest in red, the field carried over it')
ax3.set_xlabel('mm from the midline'); ax3.set_ylabel('mm up'); ax3.set_zlabel('forward x2')
# 3. cross sections at the canthus, the limbus and the lateral canthus
ax2 = fig.add_subplot(2, 2, 3)
for xx, c in ((14, 'C0'), (35, 'C1'), (44, 'C2'), (55, 'C3')):
    j = np.argmin(abs(x - xx)); ax2.plot(Z[:, j] + 0 * xx, y, c, lw=1.4, label=f'x = {xx} mm')
    ax2.plot([Z[np.argmin(abs(y - low(xx))), j]] * 2, [low(xx), top(xx)], c, lw=6, alpha=0.35)
    ax2.plot(Z[np.argmin(abs(y - rim(xx))), j], rim(xx), 'o', color=c)
ax2.set_aspect('equal'); ax2.set_xlabel('forward (z), mm'); ax2.set_ylabel('mm above the medial canthi'); ax2.set_title('Sections: the brow band (thick) sits on the crest (dot) and wraps over it'); ax2.legend(fontsize=7)
# 4. the rest field flat, before the face bends it
ax4 = fig.add_subplot(2, 2, 4)
for H in hairs:
    s = (H[:, 0] - x0) / (x1 - x0); t = 2 * (H[:, 1] - low(H[:, 0])) / wid(H[:, 0]) - 1
    ax4.plot(s * 50, t * 4, color='#2a1a10', lw=0.8)
ax4.axhline(0, color='r', lw=0.6, ls='--'); [ax4.axvline(v * 50, color='gray', lw=0.5, ls=':') for v in (0.12, 0.62)]
ax4.text(1, 4.4, 'head', fontsize=8); ax4.text(17, 4.4, 'body: rows meet at the spine (red)', fontsize=8); ax4.text(33, 4.4, 'tail: turns down, closes in', fontsize=8)
ax4.set_aspect('equal'); ax4.set_ylim(-4.6, 5.2); ax4.set_title("The rest field, flat (the brow's own sheet, before the face bends it)"); ax4.set_xlabel('along the brow, mm'); ax4.set_yticks([])
plt.tight_layout(); plt.savefig(sys.argv[1] if len(sys.argv) > 1 else 'ideal-ridge.png', dpi=80)
# numbers: the turn's width and where the brow sits on the crest
for xx in (14, 35, 44):
    j = np.argmin(abs(x - xx)); col = tilt[:, j]; below = y < rim(xx) + 0.5
    y30 = y[below][np.argmin(abs(col[below] - 30))]; y60 = y[below][np.argmin(abs(col[below] - 60))]
    print(f'x {xx}: crest {rim(xx):.1f}, brow {low(xx):.1f}-{top(xx):.1f}, 30deg at {y30:.1f}, 60deg at {y60:.1f}, turn {y30 - y60:.1f} mm')
