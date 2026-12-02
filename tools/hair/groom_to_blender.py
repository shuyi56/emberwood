"""The creator's strand groom (a wavy_flow.py asset) for the Blender figures: blender/warden/warden.py's GROOM mode
draws it as Cycles hair curves on the head.

    python3 tools/hair/groom_to_blender.py ASSET.json OUT.npz [--tone '#36251c']

OUT.npz holds, in head heights in the creator's head space (x across, y back, z up from the chin, as the old
hair_creator.json.gz): `p` (n, 3) float16 strand points, `counts` per strand, `col` (n, 3) float16 linear colour per
point, `fine` per strand (1: a loose single hair, drawn thinner), `cap_p`, `cap_f` the scalp cap under the roots, and
`hairs` (hairs each strand stands for).

The colour is what the creator's shader paints before its light (hair-fidelity.js): the tone, varied per lock, per
dye piece and per strand by the asset's own look amounts, times the dye (look.dye lift and low per linear channel).
Light, shade and depth are not baked in: Cycles traces them.
"""
import base64
import json
import sys

import numpy as np


def _dec(s, dt):
    return np.frombuffer(base64.b64decode(s), dt)


def srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def convert(asset, tone='#36251c', seed=3):
    S, lk = asset['strands'], asset.get('look', {})
    counts = _dec(S['counts'], '<u2').astype(np.int64)
    P = _dec(S['pos'], '<i2').reshape(-1, 3).astype(np.float32) * S['q']
    n = len(counts)
    rng = np.random.default_rng(seed)
    ids = _dec(S['ids'], 'u1').reshape(-1, 2).astype(float) / 250 - 0.5 if 'ids' in S else np.zeros((n, 2))
    sT, lT, cT = lk.get('strand_tone', 0.32), lk.get('lock_tone', 0.2), lk.get('clump_tone', 0.1)
    b = (1 - sT + 2 * sT * rng.random(n)) * (1 + 2 * lT * ids[:, 0]) * (1 + 2 * cT * ids[:, 1])
    base = srgb_to_lin([int(tone[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    col = np.repeat(b, counts)[:, None] * base[None, :]
    if 'dye' in S:
        d = (_dec(S['dye'], 'u1').astype(float) - 128) / 127
        dy = lk.get('dye', {})
        lift, low = np.array(dy.get('lift', (1, 1, 1))), np.array(dy.get('low', (1, 1, 1)))
        g = np.where(d[:, None] > 0, lift[None, :], low[None, :])
        col = col * (1 + np.abs(d)[:, None] * (g - 1))
    fine = (rng.random(n) < 0.3).astype(np.uint8)
    tier = _dec(S['tier'], 'u1') if 'tier' in S else np.zeros(n, np.uint8)
    fine[tier > 0] = 0
    cap_p = _dec(asset['cap']['pos'], '<f4').reshape(-1, 3)
    cap_f = _dec(asset['cap']['idx'], '<u4').reshape(-1, 3)
    return dict(p=P.astype(np.float16), counts=counts.astype(np.int32), col=col.astype(np.float16), fine=fine,
                tier=tier.astype(np.uint8), cap_p=cap_p.astype(np.float32), cap_f=cap_f.astype(np.int32),
                hairs=np.float32(S.get('hairs_per_strand', 1.0)))


def main():
    a = sys.argv[1:]
    tone = a[a.index('--tone') + 1] if '--tone' in a else '#36251c'
    d = convert(json.load(open(a[0])), tone)
    np.savez_compressed(a[1], **d)
    print('%d strands, %d points' % (len(d['counts']), len(d['p'])))


if __name__ == '__main__':
    main()
