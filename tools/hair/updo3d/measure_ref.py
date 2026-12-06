"""Ratios of the 3D reference updo, in head heights H (hair top to chin, as seen), from refA.json's pixel landmarks.

    python3 tools/hair/updo3d/measure_ref.py tools/hair/updo3d/refA.json OUT.json

Reference measuring habit (project rule): one unit (H), every landmark as a ratio, saved with the build. The model is
measured the same way from the same cameras (compare.py) and every gap is listed.
"""
import json
import sys

HAIR_OVER_CROWN_MM = 7.0   # EXPERIMENTAL estimate: hair thickness over the vertex in a sleek pulled-back style
HH_MM = 219.0              # the creator's head height, chin to vertex (scalp_field.HH_MM)


def ratios(R):
    f, s, b = R['px']['front'], R['px']['side'], R['px']['back']
    Hf = f['chin'] - f['hair_top']; Hs = s['chin'] - s['hair_top']
    Hb = Hf * (b['hair_r'] - b['hair_l']) / (f['hair_r'] - f['hair_l'])   # back has no chin: scale by hair width
    mm = (HH_MM + HAIR_OVER_CROWN_MM)
    out = {
        'H_px': {'front': Hf, 'side': Hs, 'back_from_width': round(Hb, 1)},
        'hair_width_front': (f['hair_r'] - f['hair_l']) / Hf,
        'part_offset_from_centre': (f['part_x'] - 0.5 * (f['hair_l'] + f['hair_r'])) / Hf,
        'lock_bottom_above_chin': (f['chin'] - f['lock_bottom']) / Hf,
        'bun_width_back': (b['bun_r'] - b['bun_l']) / Hb,
        'bun_height_back': (b['bun_bottom'] - b['bun_top']) / Hb,
        'bun_lateral_offset_back': (b['bun_centre'][0] - 0.5 * (b['hair_l'] + b['hair_r'])) / Hb,
        'bun_depth_side': (s['bun_attach_x'] - s['bun_back_x']) / Hs,
        'bun_height_side': (s['bun_bottom'] - s['bun_top']) / Hs,
        'bun_centre_above_chin': (s['chin'] - s['bun_centre'][1]) / Hs,
        'bun_centre_behind_ear': (s['ear_canal'][0] - s['bun_centre'][0]) / Hs,
        'bun_bottom_above_chin': (s['chin'] - s['bun_bottom']) / Hs,
        'bun_back_behind_hair_back': (s['hair_back_x'] - s['bun_back_x']) / Hs,
        'ear_canal_below_top': (s['ear_canal'][1] - s['hair_top']) / Hs,
    }
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
    out['mm'] = {k: round(v * mm, 1) for k, v in out.items() if isinstance(v, float)}
    out['mm_note'] = 'mm = ratio x (%.0f mm head + %.0f mm hair over the crown)' % (HH_MM, HAIR_OVER_CROWN_MM)
    return out


if __name__ == '__main__':
    R = json.load(open(sys.argv[1]))
    o = ratios(R)
    json.dump(o, open(sys.argv[2], 'w'), indent=1)
    print(json.dumps(o, indent=1))
