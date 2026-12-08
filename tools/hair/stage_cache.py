"""Stage caches keyed on a stage's own inputs (ported from photo_waves.py, PR #99, where it was learned).

Three rules the wavy hair rebuild paid for:
  - Key a stage on what it is GIVEN (the arrays it reads, hashed by value), not on the run's whole state, so a change
    to a later stage's constant rebuilds nothing before it.
  - Key code on its syntax tree without comments, docstrings or layout (`src_key`): keyed on a file's whole text, every
    note added to hang_rods.py rebuilt a 9 minute hang.
  - Keep several versions of a slow stage (`keep`), so going between a coarse test and the final settings, or back to
    an earlier constant, rebuilds nothing.

    cached(cache_dir, 'rootsolve', key, lambda: solve(...), keep=8)
"""
import ast
import hashlib
import inspect
import os
import pickle
import sys
import textwrap
import time

import numpy as np

TIMES = {}                     # stage -> (seconds, 'built' | 'cached'), for the run's timing report


def src_key(src):
    """A source text as a cache key: its syntax tree without comments, docstrings and layout."""
    t = ast.parse(textwrap.dedent(src))
    for nd in ast.walk(t):
        b = getattr(nd, 'body', None)
        if isinstance(b, list) and b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], 'value', None), ast.Constant) \
                and isinstance(b[0].value.value, str):
            nd.body = b[1:] or [ast.Pass()]
    return hashlib.md5(ast.dump(t).encode()).hexdigest()


def file_key(path):
    """A module's code as a key (its syntax tree, see src_key)."""
    return src_key(open(path).read())


def module_key(*mods):
    return [file_key(m.__file__) for m in mods]


def fn_key(fn):
    """A function's own source and the module constants (UPPER case names) it reads."""
    g = fn.__globals__
    return [src_key(inspect.getsource(fn))] + [(k, repr(g[k])) for k in sorted(set(fn.__code__.co_names))
                                               if k.isupper() and k in g]


def arr_key(*arrays):
    """Arrays as a key, by value (floats rounded to 1e-6 of a head height, so a float's last bit does not rebuild)."""
    h = hashlib.md5()
    for a in arrays:
        if a is None:
            h.update(b'None'); continue
        a = np.asarray(a); h.update(repr((a.shape, a.dtype.kind)).encode())
        h.update((np.round(a, 6) if a.dtype.kind == 'f' else a).tobytes())
    return h.hexdigest()


def cached(cache, name, key, make, keep=2, log=None):
    """make() once per key, pickled under cache/name-<key>.pkl. cache None: no caching. keep: versions kept on disk."""
    log = log or (lambda m: print(m, file=sys.stderr))
    if cache is None:
        t = time.time(); v = make(); TIMES[name] = (time.time() - t, 'built'); return v
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, '%s-%s.pkl' % (name, hashlib.md5(repr(key).encode()).hexdigest()[:16]))
    if os.path.exists(f):
        t = time.time()
        os.utime(f)
        v = pickle.load(open(f, 'rb'))
        TIMES[name] = (time.time() - t, 'cached')
        log('cache: %s from disk' % name)
        return v
    old = sorted([g for g in os.listdir(cache) if g.startswith(name + '-') and g.endswith('.pkl')],
                 key=lambda g: os.path.getmtime(os.path.join(cache, g)))
    for g in old[:max(len(old) - (keep - 1), 0)]:
        os.remove(os.path.join(cache, g))
    t = time.time(); v = make()
    pickle.dump(v, open(f + '.tmp', 'wb'), protocol=4); os.replace(f + '.tmp', f)
    TIMES[name] = (time.time() - t, 'built')
    log('cache: built %s in %.0f s' % (name, time.time() - t))
    return v


def report():
    return {k: '%s %.1f s' % (w, s) for k, (s, w) in TIMES.items()}


def unit_hash(keys, salt=0):
    """A fixed number in [0, 1) for each integer key (splitmix64). For a random draw that must stay with its owner: a
    draw from a generator's stream belongs to a place in a list, so adding or dropping one item reshuffles every draw
    after it (the root solve's tilts did: moving 200 hairs changed all 22 thousand start shapes, and nothing was reused)."""
    with np.errstate(over='ignore'):
        x = np.asarray(keys).astype(np.uint64) + np.uint64(salt + 1) * np.uint64(0x9E3779B97F4A7C15)
        x ^= x >> np.uint64(30); x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27); x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def point_keys(P, step=1e-5):
    """An integer key for each point (its place on a grid of `step`), for unit_hash."""
    q = np.round(np.asarray(P, float) / step).astype(np.int64)
    return (q[..., 0] * 73856093) ^ (q[..., 1] * 19349663) ^ (q[..., 2] * 83492791)
