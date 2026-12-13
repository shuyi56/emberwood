#!/usr/bin/env python3
"""Faster warps, a loading spinner, and saving the current look as a face preset (John 2026-12-13: "Add a save button so I
can change presets, change warden to these, add a loading animation for warps and optimize it so it doesn't take forever").

Measured first (tools/gauges/face: a timing copy of the page, Warden, one shape slider step, headless Chromium):
about 17 s a step, of which the hair's rebuild 5.9 s, the head's 4.3 s (the orbit carve 1.6 s of it), the eyes' repaint
2.2 s, the face paint 1.0 s, hair shade 0.3 s, strands 0.3 s. Two of those were rebuilt for nothing:

1. The hair. Its key held the geometry's version, so any shape slider regrew it. A shape slider moves the face, not the
   scalp: from the Warden, jaw width moved the scalp and the back of the head (y over 0.72 head heights, or behind
   z -0.5) by at most 0.57 mm (at the nape), nose width by 0. Now the hair records the scalp's points when it is
   built and is kept while none of them has moved more than 1 mm (L1); past that it is regrown. Its shade on the head
   still follows every new head.
2. The eyes. Their paint was keyed on the geometry's version too, so any shape slider repainted both eyes; it is now
   keyed on the eyes' own placement (each eye's frame and socket record), so only a change that moves an eye repaints it.

Then the order: a shape change shows the new head first and fits the hair after it (two passes, the page drawn between),
and a spinner with the stage's name stays up until both are done (a CSS transform animation, which the browser runs off
the main thread, so it keeps turning while the page computes; still under prefers-reduced-motion).

Presets: "Save as <face>" stores every current setting as that face's preset, in this browser (localStorage, kept across
new versions of the page), so picking the face again opens with them; "Restore built-in" takes the stored one away.
To put a saved preset into the build for everyone, "Copy settings (JSON)" and send it: it becomes that face's entry in
FACES.

    python3 apply-presets-speed.py face-creator.html     (idempotent; anchored; writes nothing if an anchor is missing)
"""
import sys

MARK = '/* @@PRESETS_SPEED@@ */'
p = sys.argv[1]; s = open(p).read()
if MARK in s:
    print('already applied'); sys.exit(0)

HELP = MARK + r'''
/* (keep the hair while the scalp has not moved, apply-presets-speed.py) */
var HAIR_FIT = null;
function hairFitGv() {
  var g = head.geometry, A = g && g.attributes.position ? g.attributes.position.array : null, F = HAIR_FIT;
  if (!A || !F || F.n !== A.length) return state.geoVersion;
  for (var j = 0; j < F.idx.length; j++) { var i = F.idx[j] * 3; if (Math.abs(A[i] - F.ref[j * 3]) + Math.abs(A[i + 1] - F.ref[j * 3 + 1]) + Math.abs(A[i + 2] - F.ref[j * 3 + 2]) > 1 / 27) return state.geoVersion; }
  return F.gv;
}
function hairFitMark(gv) {
  var A = head.geometry.attributes.position.array, idx = [];
  for (var i = 0; i < A.length / 3; i++) if (A[i * 3 + 1] > 0.72 * HH || A[i * 3 + 2] < -0.5) idx.push(i);
  var ref = new Float32Array(idx.length * 3); idx.forEach(function (i, j) { ref[j * 3] = A[i * 3]; ref[j * 3 + 1] = A[i * 3 + 1]; ref[j * 3 + 2] = A[i * 3 + 2]; });
  HAIR_FIT = { gv: gv, idx: idx, ref: ref, n: A.length };
}
var EYE_SIG = { gv: -1, s: '' };
function eyeSig() {      // (the eyes' own placement: each eye's frame and its socket record, rounded)
  if (EYE_SIG.gv === state.geoVersion) return EYE_SIG.s;
  var t = JSON.stringify(state.eyes.map(function (E) { return [E.s, E.k, E.ox, E.oz, E.d, E.horiz, E.st, E.S]; }), function (k, v) { return typeof v === 'number' ? Math.round(v * 1e4) / 1e4 : v; }), h1 = 0, h2 = 0;
  for (var i = 0; i < t.length; i++) { var c = t.charCodeAt(i); h1 = (h1 * 31 + c) | 0; h2 = (h2 + c * (i % 97 + 1)) | 0; }
  EYE_SIG = { gv: state.geoVersion, s: t.length + ':' + h1 + ':' + h2 }; return EYE_SIG.s;
}
'''

edits = [
    ("function update() {", HELP + "function update() {"),
    ("  var hk = P.hairStyle + '|' + P.hairEnds + '|' + state.geoVersion;",
     "  var hfg = hairFitGv(), hk = P.hairStyle + '|' + P.hairEnds + '|' + hfg;      // (@@PRESETS_SPEED@@: the hair is kept while the scalp stays put)\n"
     "  if (state.hairKey !== hk && window.__deferHair) { state.hairPending = true; hk = state.hairKey; }      // (a shape change: the head first, the hair in a second pass)"),
    ("    state.hairKey = hk;",
     "    state.hairKey = hk; state.hairPending = false; if (hfg === state.geoVersion) hairFitMark(hfg);"),
    ("  var hsk = hk + '|' + P.hair;", "  var hsk = hk + '|' + P.hair + '|' + state.geoVersion;      // (the shade is written on the head: every new head)"),
    ("  var sk = keyFor(['vessels', 'tint', 'seed', 'milk'], state.geoVersion);", "  var sk = keyFor(['vessels', 'tint', 'seed', 'milk'], eyeSig());      // (@@PRESETS_SPEED@@: only when an eye moves)"),
    ("""  busyEl.hidden = false; busyEl.textContent = meshChange ? 'sculpting…' : 'painting…';
  clearTimeout(pending);
  pending = setTimeout(function () { requestAnimationFrame(function () { setTimeout(function () { try { update(); } finally { busyEl.hidden = true; } }, 0); }); }, meshChange ? 160 : 70);""",
     """  busyEl.hidden = false; busyEl.textContent = meshChange ? 'Sculpting the head' : 'Painting';      // (@@PRESETS_SPEED@@)
  clearTimeout(pending);
  function later(f) { requestAnimationFrame(function () { setTimeout(f, 0); }); }      // (one frame drawn first, so the spinner and the new head show)
  pending = setTimeout(function () { later(function () {
    var more = false;
    try { window.__deferHair = true; state.hairPending = false; update(); more = state.hairPending; } finally { window.__deferHair = false; if (!more) busyEl.hidden = true; }
    if (more) { busyEl.textContent = 'Fitting the hair'; later(function () { try { update(); } finally { busyEl.hidden = true; } }); }
  }); }, meshChange ? 160 : 70);"""),
    (".busy { position: absolute; right: 12px; top: 10px;",
     "@keyframes fcspin { to { transform: rotate(360deg); } }\n"
     ".busy::before { content: ''; display: inline-block; width: 11px; height: 11px; margin-right: 8px; vertical-align: -1px; border: 2px solid currentColor; border-right-color: transparent; border-radius: 50%; animation: fcspin 0.8s linear infinite; will-change: transform; }\n"
     "@media (prefers-reduced-motion: reduce) { .busy::before { animation: none; border-right-color: currentColor; opacity: 0.6; } }\n"
     ".busy:not([hidden]) { font-size: 13px !important; padding: 6px 12px !important; }\n"
     ".facesave { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; } .facesave .note { font-size: 13px; opacity: 0.8; }\n"
     ".busy { position: absolute; right: 12px; top: 10px;"),
    ('<div class="faces" id="faces"></div>',
     '<div class="faces" id="faces"></div>\n        <div class="facesave"><button type="button" id="savepreset" disabled>Pick a face to save over</button>'
     '<button type="button" id="restorepreset" hidden>Restore built-in</button><span class="note" id="presetmsg" role="status" aria-live="polite"></span></div>'),
    ("var LOOKS = {", r'''/* @@PRESETS_SPEED@@: save the current look as a face's preset, in this browser */
var PRESET_LS = 'fc-face-presets-v1', BUILT_FACES = JSON.parse(JSON.stringify(FACES));
function presetsGet() { try { return JSON.parse(localStorage.getItem(PRESET_LS) || '{}') || {}; } catch (e) { return {}; } }
function presetsPut(o) { try { localStorage.setItem(PRESET_LS, JSON.stringify(o)); return true; } catch (e) { return false; } }
(function () { var o = presetsGet(); Object.keys(o).forEach(function (nm) { if (FACES[nm] && o[nm] && typeof o[nm] === 'object') FACES[nm] = o[nm]; }); })();
function markSave() {
  var b = document.getElementById('savepreset'), r = document.getElementById('restorepreset'); if (!b) return;
  b.disabled = !CUR_FACE; b.textContent = CUR_FACE ? 'Save as ' + CUR_FACE : 'Pick a face to save over';
  r.hidden = !(CUR_FACE && presetsGet()[CUR_FACE]);
}
(function () { var mf = markFace; markFace = function () { mf(); markSave(); }; })();
document.getElementById('savepreset').addEventListener('click', function () {
  if (!CUR_FACE) return;
  var snap = JSON.parse(JSON.stringify(P)), o = presetsGet(); o[CUR_FACE] = snap; FACES[CUR_FACE] = snap;
  var ok = presetsPut(o), msg = document.getElementById('presetmsg');
  msg.textContent = ok ? CUR_FACE + ' saved in this browser. To put it in the build, use Copy settings (JSON) and send it.' : 'Could not save here (this browser blocks storage). Use Copy settings (JSON) and send it instead.';
  markSave();
});
document.getElementById('restorepreset').addEventListener('click', function () {
  if (!CUR_FACE) return;
  var nm = CUR_FACE, o = presetsGet(); delete o[nm]; presetsPut(o); FACES[nm] = JSON.parse(JSON.stringify(BUILT_FACES[nm]));
  document.getElementById('presetmsg').textContent = nm + ' is back to the built-in preset.'; applyFace(nm);
});
markSave();
var LOOKS = {'''),
]
for a, b in edits:
    if s.count(a) != 1:
        print('anchor not found once:', a[:80]); sys.exit(1)
for a, b in edits:
    s = s.replace(a, b)
open(p, 'w').write(s); print('applied', len(edits))
