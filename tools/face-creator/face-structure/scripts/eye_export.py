"""One eye of a Face Creator face, cut out for Blender (blender/face/eye_build.py; John 2026-12-09: "Build the reference
eye in blender"). Reads a dump of the creator's head and eye meshes (/tmp/wf/rt/dumpe.cjs: the head's local frame, head
heights) and writes the +x eye's region in mm, centred on the corneal apex: x out from the midline, up, forward.

    python3 eye_export.py DUMP.json OUT.npz [--w 30 --h 26 --back 22]

The skin is the head's triangles whose centroid lies in the box; the eye is the creator's ball with its caruncle sheet
(the last 493 points of the eye mesh); each ball point gets the iris and pupil drawn from its angle off the gaze axis
(limbus 5.85 mm and the cornea from the creator's own constants)."""
import argparse
import json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('dump'); ap.add_argument('out')
ap.add_argument('--w', type=float, default=46.0); ap.add_argument('--h', type=float, default=38.0); ap.add_argument('--back', type=float, default=30.0)
ap.add_argument('--ball-front', type=float, default=-16.0, help='keep the ball forward of this, mm from the apex: the socket hides the rest. (-8 cut the ball where it shows at the outer corner, John 2026-12-09)')
ap.add_argument('--caruncle', type=int, default=493)
ap.add_argument('--car-table', default=None, help='a head json with the Blender caruncle table (car): its tint U, 0 caruncle to 1 the plica\'s free edge, goes into carU')
a = ap.parse_args(); MM = 219 / 8.6
D = json.load(open(a.dump)); H = D[0]; P = np.array(H['pos']).reshape(-1, 3) * MM; T = np.array(H['idx']).reshape(-1, 3)
e = [m for m in D[1:] if np.array(m['pos'][0::3]).mean() > 0][0]; E = np.array(e['pos']).reshape(-1, 3) * MM; TE = np.array(e['idx']).reshape(-1, 3)
nb = len(E) - a.caruncle; ball = E[:nb]
apx = ball[np.argmax(ball[:, 2])]
Q = ball[ball[:, 2] < apx[2] - 3]; A = np.c_[2 * Q, np.ones(len(Q))]; c = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)[0]; C = c[:3]; R = float(np.sqrt(c[3] + C @ C))
o = apx.copy()
Cn = P[T].mean(1) - o; keep = ((Cn[:, 0] / (a.w / 2)) ** 2 + ((Cn[:, 1] - 1.0) / (a.h / 2)) ** 2 < 1) & (Cn[:, 2] > -a.back)      # (an oval, so the cut edge is smooth)
Tk = T[keep]; u, inv = np.unique(Tk, return_inverse=True); SV = P[u] - o; SF = inv.reshape(-1, 3)
EV = E - o; EB = TE[(TE < nb).all(1)]; EB = EB[(EV[EB][:, :, 2] > a.ball_front).any(1)]; EC = TE[(TE >= nb).all(1)] - nb
# iris and pupil: angle off the axis from the globe's centre through the apex
ax = (apx - C) / np.linalg.norm(apx - C); rv = ball - C; rv /= np.linalg.norm(rv, axis=1, keepdims=True)
ang = np.degrees(np.arccos(np.clip(rv @ ax, -1, 1)))      # (limbus 5.85 mm on a 12 mm ball: 29.2 degrees)
limb = np.degrees(np.arcsin(5.85 / 12.0)); pup = np.degrees(np.arcsin(1.9 / 12.0))      # (as angles: the iris and pupil scale with the ball, as the creator's eyeScale scales them)      # (pupil 3.8 mm across, ordinary room light)
carU = {}
if a.car_table:
    import base64
    U_ = np.frombuffer(base64.b64decode(json.load(open(a.car_table))['car']['U']), np.float32)
    if len(U_) == len(E) - nb: carU = dict(carU=U_.astype(np.float32))
np.savez_compressed(a.out, skinV=SV.astype(np.float32), skinF=SF.astype(np.int32), ballV=EV[:nb].astype(np.float32), ballF=EB.astype(np.int32),
                    carV=EV[nb:].astype(np.float32), carF=EC.astype(np.int32), ballAng=ang.astype(np.float32), limbus=limb, pupil=pup,
                    centre=(C - o).astype(np.float32), radius=R, source=a.dump, **carU)
print('skin %d points %d triangles; ball %d, caruncle %d; globe radius %.2f mm, centre %s from the apex; limbus at %.1f deg, pupil %.1f deg'
      % (len(SV), len(SF), nb, len(E) - nb, R, np.round(C - o, 2), limb, pup))
