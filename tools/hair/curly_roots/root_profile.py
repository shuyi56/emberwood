"""The curly study's root profile, saved and imported (John 2026-12-19: "save the root profile and import").

    python3 tools/hair/curly_roots/root_profile.py save HEAD OUT_DIR --cache CACHE [--pattern curtain_whorl]
                                                [--lift natural] [--curl creator_wave_noisy] [--shorten LENGTHS.npy]
    python3 tools/hair/curly_roots/root_profile.py show PROFILE.npz

    import root_profile as RPF; prof = RPF.load(PROFILE.npz, head=HEAD)      # in a script
    python3 tools/hair/curly_roots/curly_study.py HEAD OUT --root-profile PROFILE.npz ...   # in the study

A root profile is everything a groom takes from the scalp before any hair is hung: where each lock roots (the scalp
field's roots, by hair count), which way it leaves (the root pattern's comb, whorls included, at the lift's exit
angle), how long it is (the wave length with the root-length noise and the grown bevel's length field), and how many
hairs it carries. The accepted curly look (#573: the grown bevel, PR #139) was built on curtain_whorl roots, the
natural lift, creator_wave_noisy lengths and length_field.py's bevel. Saving it keeps that look's roots reproducible
when the study's code moves on; importing it into curly_study.py sets the pattern and the length field from the file
and checks that the head gives the same roots, so a later style starts from these roots instead of re-deriving them.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
VERSION = 1


def save(head, out_dir, cache, pattern='curtain_whorl', lift='natural', curl='creator_wave_noisy', shorten=None):
    import curly_study as CS
    import stage_cache as SC, scalp_field as SF
    RP = CS.RP
    CS.PATTERN = pattern
    hk = SC.arr_key(SF.load_head(head))
    F = SC.cached(cache, 'scalp', (hk, SC.file_key(SF.__file__)), lambda: RP.stage_scalp(head))
    R = SC.cached(cache, 'roots', (SC.arr_key(F['P'], F['density']), SC.fn_key(RP.stage_roots), RP.GUIDE_MM),
                  lambda: RP.stage_roots(F))
    fr = CS.root_frames(dict(P=R['P'], N=R['N'], exit=R['exit']), CS.LIFTS[lift])
    keys = SC.point_keys(R['P'])
    Lh = CS.length_of(curl)
    L = np.full(len(R['P']), float(Lh))
    if curl.endswith('_noisy') and CS.WAVE_NOISE.get('length', 0) > 0:
        L = Lh * (1 + CS.WAVE_NOISE['length'] * (2 * SC.unit_hash(keys, 36) - 1))
    sh = np.zeros(len(L)) if shorten is None else np.load(shorten).astype(float)
    L = np.maximum(L - sh, 16.0)
    hairs = np.full(len(L), CS.RP.HAIRS / len(L))
    meta = dict(version=VERSION, head=os.path.basename(head), head_key=str(hk), pattern=pattern,
                pattern_def=repr(RP.PATTERNS[pattern]), lift=lift, lift_deg=CS.LIFTS[lift], curl=curl,
                wave_noise=CS.WAVE_NOISE, length_mm_base=float(Lh), length_field=os.path.basename(shorten) if shorten else None,
                roots=int(len(L)), hairs=float(hairs.sum()), units='positions in HH (219 mm), lengths in mm',
                sources=dict(roots='scalp_field.py (LS20 density, P23/W25 exit angles)', pattern='root_patterns/study.py',
                             lengths='curly_study.WAVE_NOISE length (root-length noise) and length_field.py (grown bevel)'))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'root-profile-%s-%s.npz' % (pattern, lift))
    np.savez_compressed(out, P=R['P'], N=R['N'], exit=R['exit'], frames=fr, length_mm=L, shorten_mm=sh, hairs=hairs,
                        meta=json.dumps(meta))
    json.dump(meta, open(out.replace('.npz', '.json'), 'w'), indent=1)
    return out, meta


def load(path, head=None, cache=None):
    """The profile as a dict; with head (and the cache the study uses), checks that the head gives the same roots."""
    Z = np.load(path, allow_pickle=False)
    prof = {k: Z[k] for k in Z.files if k != 'meta'}; prof['meta'] = json.loads(str(Z['meta']))
    if prof['meta']['version'] != VERSION:
        raise SystemExit('root profile version %s, this code reads %d' % (prof['meta']['version'], VERSION))
    if head is not None:
        import stage_cache as SC, scalp_field as SF
        if str(SC.arr_key(SF.load_head(head))) != prof['meta']['head_key']:
            raise SystemExit('root profile %s was saved on another head (%s)' % (path, prof['meta']['head']))
    return prof


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'save':
        opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        out, meta = save(a[1], a[2], opt('--cache'), opt('--pattern', 'curtain_whorl'), opt('--lift', 'natural'),
                         opt('--curl', 'creator_wave_noisy'), opt('--shorten'))
        print(out); print(json.dumps(meta, indent=1))
    elif a[0] == 'show':
        p = load(a[1]); print(json.dumps(p['meta'], indent=1))
        print('length mm p10/50/90', np.percentile(p['length_mm'], [10, 50, 90]).round(1).tolist())
