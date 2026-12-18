"""Write the one mannequin's radius table into the Face Creator (face-creator.html and main.js), in place of the old
MANNEQUIN line: the creator drapes long hair on it, and rq_hair_export.cjs reads it from the page. The old table was the
same Blender body taken to head heights by HEAD_H 8.6 instead of the head's measured 9.39 on that body, so it stood
about 8% too large for the head and its shoulders about 38 mm too low.

    python3 tools/mannequin/apply_creator_table.py [MANNEQUIN_DIR]
"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mannequin as MQ  # noqa: E402

T = MQ.body_table(sys.argv[1] if len(sys.argv) > 1 else MQ.OUT)
line = 'var MANNEQUIN = { z0: %s, dz: %s, na: %d, r: [%s] };' % (T['z0'], T['dz'], T['na'], ','.join(map(str, T['r'])))
for f in ('face-creator.html', 'main.js'):
    p = os.path.join(HERE, '..', 'face-creator', f); s = open(p).read()
    s2, n = re.subn(r'var MANNEQUIN = \{[^}]*\};?', lambda m: line, s)
    assert n == 1, (f, n)
    s2 = re.sub(r'/\* The one mannequin \(tools/mannequin: written by apply_creator_table.py;.*?as the hair meets it:',
                lambda m: '/* The one mannequin (tools/mannequin: written by apply_creator_table.py; the one skin, MakeHuman\'s whole body wrapped\n   onto this head above the occiput and onto the Blender body below the neck base, face-sculpt-study/wrap/whole-body),\n   as the hair meets it:', s2, count=1, flags=re.S)
    s2 = s2.replace('/* The new mannequin\'s body (anatomy/mannequin-v14.blend: skin, neck and hands), as the hair meets it:',
                    '/* The one mannequin (tools/mannequin: written by apply_creator_table.py; the Blender body, anatomy/mannequin-v14.blend,\n   skin, neck and hands, fitted to this head by its measured height), as the hair meets it:', 1)
    open(p, 'w').write(s2); print('wrote', f)
