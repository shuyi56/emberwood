"""The mannequin's light (blender/base/views.py, look_3d: the key, fill, rim and floor bounce area lights and the grey
world every mannequin and figure render is lit by), restated for the Face Creator's page, and the hair's baked light
re-baked toward it, so a groom can be judged in the creator under the same light as the mannequin renders.

    python3 tools/face-creator/mannequin_light.py rig OUT.json            # the rig in page space (for creator_shots.cjs)
    python3 tools/face-creator/mannequin_light.py bake ASSET.json OUT.json [--cache DIR]   # re-bake strands.light

The rig is read from views.py's own `area(...)` calls and female.py's HEAD_H and HEAD_Z, not typed here, so it follows
any change to the mannequin's lights. Each Blender area light becomes a directional light from its direction as seen
from the head's centre, at the irradiance it gives there: a Lambertian area light of power P on its axis gives
E = P cos(theta) / (pi d^2), theta the angle between its aim and the head. The world (uniform colour c, strength s)
gives E = pi c s on a surface facing out. The key keeps the creator's own key strength (2.6, the skin is calibrated to
it); the others are scaled by their irradiance against the key's. three.js (r155+, no legacy lights) gives a
directional light's irradiance as colour x intensity x N.L and a hemisphere light's as colour x intensity, so the
ratios carry over. The view transform is Blender's AgX, which three r160 also has (AgXToneMapping, 6).

Page space: x the character's left, y up from the chin, z toward the viewer; Blender: x, y back, z up. So
page = (bx, bz - HEAD_Z, -by), the head's centre at (0, HEAD_H / 2, 0).
"""
import argparse, base64, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
KEY_PAGE = 2.6                 # the creator's key (main.js), the anchor


def _num(s):
    return [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?', s)]


def rig():
    src = open(os.path.join(ROOT, 'blender', 'base', 'views.py')).read()
    fem = open(os.path.join(ROOT, 'blender', 'base', 'female.py')).read()
    hh, hz = _num(re.search(r'^HEAD_H, HEAD_Z = ([^#\n]+)', fem, re.M).group(1))[:2]
    i0 = src.index('\ndef look_3d'); body = src[i0:src.index('\ndef ', i0 + 5)]      # (to the next top-level def)
    bg = _num(re.search(r"bg\.inputs\['Color'\]\.default_value = \(([^)]*)\)", body).group(1))[:3]
    bs = _num(re.search(r"bg\.inputs\['Strength'\]\.default_value = ([\d.]+)", body).group(1))[0]
    head = np.array([0.0, 0.0, hz + 0.5 * hh])
    lights = []
    for m in re.finditer(r"area\('(\w+)', \(([^)]*)\), ([\d.]+), ([\d.]+)(?:, \(([^)]*)\))?(?:, aim=\(([^)]*)\))?\)", body):
        nm, loc, P, size, col, aim = m.groups()
        loc = np.array(_num(loc)); aim = np.array(_num(aim)) if aim else np.array([0.0, 0, 40])
        col = _num(col) if col else [1.0, 1.0, 1.0]
        to_head = head - loc; d = np.linalg.norm(to_head)
        a = (aim - loc) / np.linalg.norm(aim - loc)
        cos = float(max(0.0, a @ (to_head / d)))
        E = float(P) * cos / (math.pi * d * d)
        rel = loc - head
        lights.append(dict(name=nm, dir_page=[rel[0], rel[2], -rel[1]], E=E, colour=col, size=float(size)))
    Ek = next(L['E'] for L in lights if L['name'] == 'Key')
    for L in lights:
        L['intensity'] = round(KEY_PAGE * L['E'] / Ek, 4)
        L['dir_page'] = [round(v, 3) for v in L['dir_page']]
    Ew = math.pi * bs * float(np.mean(bg))
    return dict(source='blender/base/views.py look_3d', head_page=[0, 0.5 * hh, 0], lights=lights,
                world=dict(colour=[round(c / max(bg), 4) for c in bg], intensity=round(KEY_PAGE * Ew / Ek, 4), E=Ew),
                tone_mapping='AgX', exposure=1.0)


def bake(asset_path, out_path, cache=None):
    sys.path.insert(0, os.path.join(HERE, '..', 'hair'))
    import hair_light as HL, wavy_flow as WF, stage_cache as SC
    R = rig()
    dirs = {L['name'].lower(): L['dir_page'] for L in R['lights']}
    # (hair_light's LIGHTS_PAGE are directions toward each light from the head: its key's is given from the target)
    HL.LIGHTS_PAGE = dict(key=tuple(dirs['key']), rim=tuple(dirs['rim']), fill=tuple(dirs['fill']))
    A = json.load(open(asset_path)); S = A['strands']
    cnt = np.frombuffer(base64.b64decode(S['counts']), np.uint16).astype(int)
    P = np.frombuffer(base64.b64decode(S['pos']), np.int16).reshape(-1, 3) * S['q']
    ps = np.split(P, np.cumsum(cnt)[:-1])

    def make():
        lt = HL.light(ps, np.full(len(ps), S['hairs_per_strand']))
        occ = np.stack([lt['key'], lt['rim'], lt['fill'], lt['ambient']], 1)
        occ, rep = WF.smooth_light(P, cnt, occ)
        return occ
    key = (SC.arr_key(P, cnt), sorted(HL.LIGHTS_PAGE.items()), S['hairs_per_strand'],
           SC.src_key(open(HL.__file__).read()), SC.src_key(open(WF.__file__).read()))
    occ = SC.cached(cache, 'mq-light', key, make, keep=4) if cache else make()
    S['light'] = base64.b64encode(np.round(np.clip(occ, 0, 1) * 255).astype('u1').tobytes()).decode()
    S['light_order'] = 'key,rim,fill,ambient'
    A['light_rig'] = 'mannequin (blender/base/views.py look_3d; bounce drawn with the ambient channel)'
    json.dump(A, open(out_path, 'w'), separators=(',', ':'))
    print(out_path, SC.report())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['rig', 'bake']); ap.add_argument('args', nargs='+'); ap.add_argument('--cache')
    a = ap.parse_args()
    if a.cmd == 'rig':
        R = rig(); json.dump(R, open(a.args[0], 'w'), indent=1); print(json.dumps(R, indent=1))
    else:
        bake(a.args[0], a.args[1], a.cache)


if __name__ == '__main__':
    main()
