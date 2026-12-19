"""Lash gauge: the grown lashes against the published numbers.

    python3 tools/gauges/face/lash_gauge.py OUTDIR/lashes.npz [--json OUT.json]

Reads what tools/solvers/face/lashes.py writes. Per lid: the count (upper 90 to 160, lower 75 to 80: PMC6147748), the
length at the middle third and at the ends (upper 7 to 8 mm typical, lower 5 to 6, longest at the middle: Wikipedia,
Eyelash; a third of the eye's width, Amador et al. 2015), lashes medial of the punctum (none: the lacrimal part has no
lashes), the nearest any lash comes to the eyeball (cornea included), the curl-up angle as Na et al. 2006 define it
(between the lash's root and its tip direction), and how many lashes had to be lifted to clear the eye. One stage.
"""
import json, sys
import numpy as np


def main(a):
    d = np.load(a[0]); L, M, c, ev = d['lashes'], d['meta'], d['c'], d['ev']; rows = []
    for lid, k, cnt, ln, pu in (('upper', 0, (90, 160), (7.0, 8.0), 6.0), ('lower', 1, (75, 80), (5.0, 6.0), 6.5)):
        m = M[:, 0] == k; Lk, Mk = L[m], M[m]; s = Mk[:, 1]; u = (s - s.min()) / max(np.ptp(s), 1e-9); length = np.linalg.norm(np.diff(Lk, axis=1), axis=2).sum(1)
        r0 = Lk[:, 1] - Lk[:, 0]; r1 = Lk[:, -1] - Lk[:, -2]; curl = np.degrees(np.arccos(np.clip((r0 * r1).sum(1) / np.linalg.norm(r0, axis=1) / np.linalg.norm(r1, axis=1), -1, 1)))
        row = dict(lid=lid, count=int(m.sum()), count_target=cnt, length_middle=float(length[(u > 1 / 3) & (u < 2 / 3)].mean()), length_ends=float(length[(u < 0.1) | (u > 0.9)].mean()), length_target=ln,
                   medial_of_punctum=int((s < pu).sum()), nearest_eye_mm=float(Mk[:, 8].min()), lifted_to_clear=int((Mk[:, 7] > 0).sum()), curl_up_deg_mean=float(curl.mean()), lift_deg_mean=float(Mk[:, 4].mean()))
        row['count_ok'] = cnt[0] <= row['count'] <= cnt[1]; row['length_ok'] = ln[0] - 0.5 <= row['length_middle'] <= ln[1] + 0.5; row['punctum_ok'] = row['medial_of_punctum'] == 0; row['clear_ok'] = row['nearest_eye_mm'] >= 0.3; rows.append(row)
        print('%-5s  count %3d (target %d to %d) %s | length middle %.1f mm, ends %.1f (target %.0f to %.0f, longest at the middle) %s | medial of the punctum %d %s | nearest the eye %.2f mm %s | lifted to clear %d | lift %.0f deg, curl-up %.0f deg (guessed; no published value found)' % (
            lid, row['count'], cnt[0], cnt[1], 'ok' if row['count_ok'] else 'FAIL', row['length_middle'], row['length_ends'], ln[0], ln[1], 'ok' if row['length_ok'] else 'FAIL', row['medial_of_punctum'], 'ok' if row['punctum_ok'] else 'FAIL',
            row['nearest_eye_mm'], 'ok' if row['clear_ok'] else 'FAIL', row['lifted_to_clear'], row['lift_deg_mean'], row['curl_up_deg_mean']))
    if '--json' in a: json.dump(rows, open(a[a.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
