"""The renderer's colour gauge: a thick swatch of hair of one known colour, rendered by render.py under the light a
driver uses, should come back at the colour it was given. A colour measured on a real hair swatch (the CIELAB values the
dye is fitted to, e.g. Cosmetics 11(5):150, 2024) is the swatch's whole look under diffuse light, highlights and the
light inside the hair included, so a renderer that is neutral keeps the swatch's chroma and hue and moves only its
lightness with the light's strength.

    python3 tools/hair/render_swatch.py OUT_DIR [--colours '#b3a196,#a08471,#36251c'] [--light -0.12,-0.65,0.75]
            [--floor 0.28] [--layers 8] [--size 300]

For each colour: the swatch rendered and measured over its middle (median L*, chroma, hue), against the colour itself,
for the shading in render.py as it stands (render.COLOUR_SHADOW on and off). The absorption sigma_a behind each colour
is solved from it (Chiang et al. 2016: c = exp(-sqrt(sigma) D(0.3)), with render's own fill scale), so the
single-scattering lobes see the same fibre. Writes OUT_DIR/swatch.png and OUT_DIR/swatch.json. Each render is cached
(stage_cache) on the colour, the settings and render.py's source.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_cache as SC
D03 = 5.889                                      # Chiang et al. 2016, D(beta_n = 0.3)
MM = 1 / 219.0


def s2l(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def l2s(l):
    l = np.clip(l, 0, 1)
    return 255 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * l ** (1 / 2.4) - 0.055)


def lab(lin):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    X = lin @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(X > 216 / 24389, np.cbrt(X), (24389 / 27 * X + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lch(lin):
    L = lab(lin)
    return np.array([L[..., 0], np.hypot(L[..., 1], L[..., 2]), np.degrees(np.arctan2(L[..., 2], L[..., 1]))])


def sheet(layers, n=260, w=0.42, h=0.55, depth_mm=12.0, seed=3):
    """Vertical fibres in layers one behind the other (toward +y, away from a camera at azimuth 0), a slight wave so
    the highlights fall as they do on hair, about 1 mm apart within a layer."""
    rng = np.random.default_rng(seed); out = []
    z = np.linspace(0.85, 0.85 - h, 60)
    for k in range(layers):
        y = -0.7 + k * depth_mm * MM / max(layers - 1, 1)
        for x in rng.uniform(-w / 2, w / 2, n):
            ph = rng.uniform(0, 2 * np.pi)
            xx = x + 2.5 * MM * np.sin(2 * np.pi * (0.85 - z) / (40 * MM) + ph)
            out.append(np.c_[xx, np.full_like(z, y + rng.normal(0, 0.6 * MM)), z])
    return np.array(out)


def render_one(RD, paths, hex_, size, colour_shadow):
    lin = s2l([int(hex_[i:i + 2], 16) for i in (1, 3, 5)])
    sig = (np.log(np.clip(lin, 1e-4, 1)) / D03) ** 2           # (render's fill is the colour itself; the lobes see sigma)
    RD.COLOUR_SHADOW = colour_shadow
    RD.DYE = lambda child, along: (np.tile(sig, (len(child), 1)), np.tile(lin, (len(child), 1)))
    RD.TOP_LAYER = None; RD.SCALP_F = None
    cv = RD.Canvas(size, 0, (-0.3, 0.3, 0.2, 0.9))
    bg = np.full((cv.H, cv.W, 3), 0.2); zb = np.full((cv.H, cv.W), np.inf)
    img, cov = RD.render_hair(cv, paths, 'full', bg, zb, np.full(len(paths), 3.0), return_cov=True)
    return img, cov, lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--colours', default='#b3a196,#a08471,#8d674c,#36251c')
    ap.add_argument('--light', default='-0.12,-0.65,0.75'); ap.add_argument('--floor', type=float, default=0.28)
    ap.add_argument('--layers', type=int, default=8); ap.add_argument('--size', type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'stages')
    import render as RD
    RD.LIGHT0 = np.array([float(v) for v in a.light.split(',')]); RD.DIFF_FLOOR = a.floor
    paths = SC.cached(cache, 'sheet', (a.layers,), lambda: sheet(a.layers))
    rk = SC.src_key(open(RD.__file__).read())
    rows, rep = [], []
    for hx in a.colours.split(','):
        row = []
        for cs in (False, True):
            img, cov, lin = SC.cached(cache, 'swatch', (rk, hx, cs, a.light, a.floor, a.layers, a.size),
                                      lambda: render_one(RD, paths, hx, a.size, cs))
            H, W = cov.shape; mid = (slice(H // 4, 3 * H // 4), slice(W // 4, 3 * W // 4))
            px = img[mid].reshape(-1, 3); px = px[cov[mid].reshape(-1) > 0.95]
            m = np.median(px, 0); got = lch(m); want = lch(lin)
            rep.append(dict(colour=hx, colour_shadow=cs, want_LCh=[round(float(v), 1) for v in want],
                            got_LCh=[round(float(v), 1) for v in got], chroma_ratio=round(float(got[1] / max(want[1], 1e-6)), 2),
                            hue_shift=round(float((got[2] - want[2] + 180) % 360 - 180), 1)))
            row.append((l2s(img)).astype(np.uint8))
        sw = np.zeros_like(row[0]); sw[:] = l2s(lin).astype(np.uint8)
        rows.append(np.concatenate([sw] + row, 1))
    from PIL import Image
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.out, 'swatch.png'))
    json.dump(rep, open(os.path.join(a.out, 'swatch.json'), 'w'), indent=1)
    for r in rep:
        print('%s %-5s want L %5.1f C %5.1f h %4.0f | got L %5.1f C %5.1f h %4.0f | chroma x%.2f hue %+.0f' % (
            r['colour'], 'tint' if r['colour_shadow'] else 'grey', *r['want_LCh'], *r['got_LCh'], r['chroma_ratio'], r['hue_shift']))


if __name__ == '__main__':
    main()
