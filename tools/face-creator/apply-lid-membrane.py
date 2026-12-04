"""EXPERIMENTAL (John 2026-12-03: chose "Socket first, lids only on the lid", then "Fill the skin between fold and rim
with one stretched surface").

After the field-line spokes (apply-lid-harmonic.py) a faint line ran from the outer corner's upper lid toward the temple.
The skin from the fold's crest to the bony rim was a cubic along each spoke, from the crest to the spoke's own rim crossing
at the field's depth and slope there. Where the spokes fan (the outer corner) neighbouring cubics took different lengths
and slopes and drew lines. Every recurring line in this thread (the corner hooks, the brow scratches, this one) was a
spoke or ring showing outside the lid itself.

Sculptors build the socket as one continuous cavity and wrap the lids on the ball last (Bridgman, Constructive Anatomy;
Novedge ZBrush orbital and brow plane guides: "the socket should feel like a continuous cavity rather than a line carved
around the eye"). Anatomically the preseptal skin lies stretched over the orbital septum from the fold to the arcus
marginalis on the rim (Plastic Surgery Key, Applied Anatomy 2; Turvey and Golden 2012, Oral Maxillofac Surg Clin North Am
24:525). So the lid's own plate and fold roll end at the fold's crest, and past it the skin is one surface: depth solves
Laplace's equation on a 0.4 mm grid (a membrane under even tension) with the crest ring fixed inside and the skin field
fixed outside the rim (and at the block's edge where the rim's ellipse runs past it). Its offset from the field is then
multiplied by a 4 mm ramp to nothing at the rim, so it leaves the rim flat instead of drawing the rim's outline.

The loft runs twice: the first pass builds the crest ring, the membrane is solved on it, and the second pass reads the
skin past the crest from the membrane.

Tried first and rejected (3 rounds): handing the skin past the fold to the skin field itself. Inside the crease the field
still carries the old lid model, so it put a hollow band above the fold and moved the upper sections from 1.4 to 2.5 mm
off live.

Known limits: a membrane cannot dip below both its edges, so it does not make the 4.5 mm hollow the live face has under
the outer brow (45 deg section, 13 mm out). A young upper-outer lid is full over the retro-orbicularis oculi fat, so the
hollow is not taken as a target. The straight edge under the brow where the eye block meets the forehead was there before.

    python3 tools/face-creator/apply-lid-membrane.py FILES...      (after apply-lid-harmonic.py)"""
import sys
FILES = sys.argv[1:]
REPL = [('\n/* the skin\'s spokes on a harmonic field (apply-lid-harmonic.py, EXPERIMENTAL; John 2026-12-03: "Rebuild the lid skin\n', '\n/* the skin from the upper and lower folds\' crests to the bony rim as one stretched surface (apply-lid-membrane.py, EXPERIMENTAL;\n   John 2026-12-03: "Fill the skin between fold and rim with one stretched surface"). The preseptal skin lies stretched over\n   the orbital septum, which runs from the tarsus and fold to the arcus marginalis on the rim (Plastic Surgery Key, Applied\n   Anatomy 2; Turvey and Golden 2012, Orbital Anatomy for the Surgeon). Laid as a cubic along each spoke it took each spoke\'s\n   own rim crossing and slope, and where the spokes fan (the outer corner) neighbouring cubics disagreed and drew lines.\n   Here it is one surface: the depth solves Laplace\'s equation (a membrane under even tension, the least-area surface for\n   small slopes) with the fold\'s crest ring fixed inside and the skin field fixed outside the rim, then eased into the rim\n   so the slope carries on. crest: [x, z, y] in the loft\'s frame; field(x, z) outside. */\nfunction orbitMembrane(S, crest, field, cx, cz, B) {\n  var e = S.e, h = 0.4 * e, x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity, i, j, k;\n  B.forEach(function (p) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); z0 = Math.min(z0, p[1]); z1 = Math.max(z1, p[1]); });\n  var nx = Math.ceil((x1 - x0) / h) + 1, nz = Math.ceil((z1 - z0) / h) + 1, N = nx * nz, Y = new Float64Array(N), fix = new Uint8Array(N), rd = new Float64Array(N);\n  var ra = 0.5 * S.rim_w, rb = 0.5 * S.rim_h, rm = Math.min(ra, rb), nc = crest.length;\n  function inside(x, z) { var c = false; for (var a = 0, b = nc - 1; a < nc; b = a++) { var pa = crest[a], pb = crest[b]; if ((pa[1] > z) !== (pb[1] > z) && x < (pb[0] - pa[0]) * (z - pa[1]) / (pb[1] - pa[1]) + pa[0]) c = !c; } return c; }\n  for (j = 0; j < nz; j++) for (i = 0; i < nx; i++) {\n    var x = x0 + i * h, z = z0 + j * h, eq = Math.sqrt(Math.pow((x - cx) / ra, 2) + Math.pow((z - cz) / rb, 2)); k = j * nx + i; rd[k] = (eq - 1) * rm;\n    var ed = Math.min(x - x0, x1 - x, z - z0, z1 - z); rd[k] = Math.max(rd[k], -ed);      // (the block\'s edge counts as rim where the rim\'s ellipse runs past it)\n    if (rd[k] >= 0) { Y[k] = field(x, z); fix[k] = 1; }\n    else if (inside(x, z)) { var bd = Infinity, by = 0; for (var q = 0; q < nc; q++) { var d2 = Math.pow(x - crest[q][0], 2) + Math.pow(z - crest[q][1], 2); if (d2 < bd) { bd = d2; by = crest[q][2]; } } Y[k] = by; fix[k] = 2; }\n    else Y[k] = field(x, z);\n  }\n  var fx1 = new Uint8Array(N); for (k = 0; k < N; k++) fx1[k] = fix[k] ? 1 : 0;\n  Y = oHarmonic(Y, fx1, nz, nx);\n  // (eased across the rim: the membrane meets the field at an angle, so a blur over 2.5 mm either side of the rim, outside\n  // the crest, carries the slope through instead of leaving a line along the rim)\n  // (eased into the rim: the membrane\'s offset from the field falls linearly to nothing at the rim, so it meets the field at\n  // an angle and draws the rim\'s outline; times a ramp that also falls to nothing there, the offset leaves the rim flat, so the\n  // slope carries on)\n  for (k = 0; k < N; k++) if (fix[k] === 0) { var fq = field(x0 + (k % nx) * h, z0 + Math.floor(k / nx) * h); Y[k] = fq + (Y[k] - fq) * osm(0, 4 * e, -rd[k]); }\n  function at(x, z) {\n    var fx = (x - x0) / h, fz = (z - z0) / h;\n    if (fx < 0 || fz < 0 || fx > nx - 1.001 || fz > nz - 1.001) return field(x, z);\n    var ii = Math.floor(fx), jj = Math.floor(fz), tx = fx - ii, tz = fz - jj, o = jj * nx + ii;\n    return Y[o] * (1 - tx) * (1 - tz) + Y[o + 1] * tx * (1 - tz) + Y[o + nx] * (1 - tx) * tz + Y[o + nx + 1] * tx * tz;\n  }\n  return at;\n}\n\n/* the skin\'s spokes on a harmonic field (apply-lid-harmonic.py, EXPERIMENTAL; John 2026-12-03: "Rebuild the lid skin\n'), ('  }\n  for (k = 0; k < outRings; k++) {\n', '  }\n  var MEM = null;\n  for (var pass = 0; pass < 2; pass++) {\n  skin = [];\n  for (k = 0; k < outRings; k++) {\n'), ('      }\n      y = nw;      // (the plate all the way to the corners: mixing in the old skin field there put a 43 to 65 degree turn in the rings 2 mm inside each corner)\n', "      }\n      if (MEM && k > KP + KF) nw = MEM(x, z);      // (past the fold's crest: the stretched surface, orbitMembrane)\n      y = nw;      // (the plate all the way to the corners: mixing in the old skin field there put a 43 to 65 degree turn in the rings 2 mm inside each corner)\n"), ('    skin.push(ring);\n  }\n', '    skin.push(ring);\n  }\n  if (pass === 0) MEM = orbitMembrane(S, skin[KP + KF].map(function (p) { return [side * p[0], p[2], p[1]]; }), field, cx, cz, B);\n  }\n')]
for f in FILES:
    s = open(f).read()
    for a, b in REPL:
        if b in s and a not in s: continue
        assert s.count(a) == 1, (f, a[:80])
        s = s.replace(a, b)
    open(f, 'w').write(s)
    print(f, 'ok')
