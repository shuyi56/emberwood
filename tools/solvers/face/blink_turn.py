"""A blink as a turn of each lid's stiff plate about the eye's centre. EXPERIMENTAL.

    node tools/solvers/face/eye_generative.mjs --blink 1 OPEN.json      # the open eye's plates (pose 0 is read)
    python3 tools/solvers/face/blink_turn.py OPEN.json POSES.json [steps=8] [lowerRise=1.0]
    python3 tools/gauges/face/blink_strain.py POSES.json OUT.png

One stage, under a second (nothing to cache). The geometry: a plate lying on a ball moves without strain only by
turning about the ball's centre. Each lid's plate (tarsus) is pinned at the outer corner, where the lids lie on the
globe ("the lateral fissure contacts the ocular globe", Turvey and Golden 2012) and the lateral tendon holds them,
so the only strain-free motion left is a turn about the line from the centre through the outer corner: one freedom,
the blink. Nasally the plate ends in its soft part, a straight band to the inner corner A that leaves the ball as a
tangent. Every tangent from A has one length t, and its touch points make a circle on the ball; the plate's end
travels on another circle, about the outer corner's line. The two circles cross twice: where the lid is open, and at
the first point's mirror image in the plane through the centre and both corners. Between the two the soft part is
off its tangent circle and must stretch or go slack: that is what a blink asks of it, and what this writes for the
gauge (the band's taut length, straight or wrapped on the ball, against t).
The upper lid is turned until the edges meet at the middle; the lower lid's rise (1 mm) is GUESSED.
"""
import json, sys
import numpy as np



def rot(w):
    t = np.linalg.norm(w)
    if t < 1e-12: return np.eye(3)
    k = w / t; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def band(P, A, r):
    """the taut band from A to the point P on the ball: straight if A sees P, else a tangent and a wrap (mm, wrapped mm)"""
    D = np.linalg.norm(A); t = np.sqrt(D * D - r * r)
    if P @ A >= r * r: return float(np.linalg.norm(P - A)), 0.0
    wrap = r * (np.arccos(np.clip(P @ A / r / D, -1, 1)) - np.arccos(r / D)); return float(t + wrap), float(wrap)


def main(a):
    kv = dict(x.split('=') for x in a[2:] if '=' in x); n = int(kv.get('steps', 8)); rise = float(kv.get('lowerRise', 1.0))
    f0 = json.load(open(a[0]))[0]; r = f0['r']; A = np.array(f0['corner']); G0 = {nm: np.array(f0['lids'][nm]['grid'], float) for nm in ('upper', 'lower')}
    E = G0['upper'][0, -1]; ax = E / np.linalg.norm(E); t = float(np.sqrt(A @ A - r * r)); mid = lambda G: float(np.interp(0.0, G[0, ::-1, 0], G[0, ::-1, 1]))
    nrm = np.cross(A, E); nrm /= np.linalg.norm(nrm); Tu = G0['upper'][0, 0]; Tl = G0['lower'][0, 0]; mirror = Tu - 2 * (Tu @ nrm) * nrm
    print('corners seen from the centre: %.1f deg apart; the upper plate\'s inner end mirrored in the corners\' plane lands %.2f mm from the lower plate\'s inner end' % (np.degrees(np.arccos(A @ E / np.linalg.norm(A) / r)), np.linalg.norm(mirror - Tl)))
    sg = {nm: np.sign((rot(ax * 0.01) @ G0[nm][0, G0[nm].shape[1] // 2])[1] - G0[nm][0, G0[nm].shape[1] // 2][1]) for nm in G0}      # (which way round lowers this lid's edge)
    lo_ang = lambda b: -sg['lower'] * rise * b / np.linalg.norm(np.cross(ax, G0['lower'][0, G0['lower'].shape[1] // 2]))
    gapmid = lambda ph: mid(G0['upper'] @ rot(ax * (-sg['upper'] * ph)).T) - mid(G0['lower'] @ rot(ax * lo_ang(1.0)).T)
    lo_, hi_ = 0.0, np.radians(80.0)
    for _ in range(50):
        m_ = 0.5 * (lo_ + hi_); lo_, hi_ = (m_, hi_) if gapmid(m_) > 0 else (lo_, m_)
    shut = 0.5 * (lo_ + hi_); out = []; print('the edges meet at the middle after a turn of %.1f deg' % np.degrees(shut))
    for i in range(n + 1):
        b = i / n; fr = dict(b=b, r=r, corner=A.tolist(), numbers=dict(f0['numbers']), lids={})
        for nm, ang in (('upper', -sg['upper'] * shut * b), ('lower', lo_ang(b))):
            l = f0['lids'][nm]; R = rot(ax * ang); Gn = G0[nm] @ R.T; Tn = Gn[0, 0]; L, wrap = band(Tn, A, r); soft = Tn - A; g_old = R @ np.array(l['direction'])
            line = np.r_[[A + soft * s for s in np.linspace(0, 1, 13)], Gn[0]]; P6 = A + soft / np.linalg.norm(soft) * (6.0 if nm == 'upper' else 6.5)
            fr['lids'][nm] = dict(grid=Gn.tolist(), edgeLength=l['edgeLength'], line=line.tolist(), touch=Tn.tolist(), direction=(soft / np.linalg.norm(soft)).tolist(), turn_deg=float(np.degrees(abs(ang))),
                                  band_length=L, band_strain_pct=100 * (L / t - 1), band_wrapped=wrap, inner_end_off_tangent_circle=float((Tn @ A - r * r) / np.linalg.norm(A)),
                                  bend_at_soft_part_deg=float(np.degrees(np.arccos(np.clip(soft @ g_old / np.linalg.norm(soft), -1, 1)))), inner_end_moved=float(np.linalg.norm(Tn - G0[nm][0, 0])), top_edge_moved=float(np.linalg.norm(Gn[-1] - G0[nm][-1], axis=1).max()))
            fr['numbers']['gapAt%sPunctum' % nm.capitalize()] = float(max(np.linalg.norm(P6) - r, 0.0))
        a_, b_ = (np.array(fr['lids'][k]['direction']) for k in ('upper', 'lower')); fr['numbers']['meetAngleSeen'] = float(np.degrees(np.arccos(np.clip(a_[:2] @ b_[:2] / np.linalg.norm(a_[:2]) / np.linalg.norm(b_[:2]), -1, 1))))
        fr['numbers']['edges_apart_mid'] = mid(np.array(fr['lids']['upper']['grid'])) - mid(np.array(fr['lids']['lower']['grid'])); fr['numbers']['inner_ends_apart'] = float(np.linalg.norm(np.array(fr['lids']['upper']['touch']) - np.array(fr['lids']['lower']['touch']))); out.append(fr)
        u, lw = fr['lids']['upper'], fr['lids']['lower']
        print('%3d %% shut: upper turned %4.1f deg (lower %.1f); edges %.2f mm apart at the middle; upper soft part %.2f mm (%+.1f %%, wrapped %.2f), lower %.2f (%+.1f %%); bend at the join %4.1f, %.1f deg; inner ends %.2f mm apart; lids seen to meet at %2.0f deg; plate top moved %.1f mm' % (
            100 * b, u['turn_deg'], lw['turn_deg'], fr['numbers']['edges_apart_mid'], u['band_length'], u['band_strain_pct'], u['band_wrapped'], lw['band_length'], lw['band_strain_pct'], u['bend_at_soft_part_deg'], lw['bend_at_soft_part_deg'], fr['numbers']['inner_ends_apart'], fr['numbers']['meetAngleSeen'], u['top_edge_moved']))
    U, Lw = np.array(out[-1]['lids']['upper']['grid'])[0], np.array(out[-1]['lids']['lower']['grid'])[0]; xs = np.linspace(max(U[:, 0].min(), Lw[:, 0].min()) + 0.3, min(U[:, 0].max(), Lw[:, 0].max()) - 0.3, 60)
    d = np.interp(xs, U[::-1, 0], U[::-1, 1]) - np.interp(xs, Lw[::-1, 0], Lw[::-1, 1]); out[-1]['numbers'].update(shut_misfit_open=float(d.max()), shut_misfit_overlap=float(-d.min()))
    print('shut: the two rigid edges do not fit each other: up to %.2f mm still open and %.2f mm overlapped along the line (they meet only where they were made to, at the middle)' % (d.max(), -d.min()))
    json.dump(out, open(a[1], 'w'))


if __name__ == '__main__':
    main(sys.argv[1:])
