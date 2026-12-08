"""Adds the messy low bun to the face creator: the Blender groom (blender/hair/updo, from the reference model's cards)
drawn with the creator's own hair (its cap, and its clumps of strands over it), so the creator shows the same style.

usage: python3 apply-messy-low-bun.py FACE_CREATOR.html STRANDS.js
  STRANDS.js is tools/hair/updo3d/creator_strands.py's output; it is loaded by a classic <script> before the page's
  module (a file:// page cannot fetch it), so it must sit beside the page under the same name.

What it draws (HAIR_STYLES.messyLowBun):
- the cap: the creator's shell, standing for the groom's rooted inner layer. The hairline is the creator's natural
  one (the rogue's: arched over the ear, a sideburn in front of it), the depth sleek (9 mm, 1 cm more over the crown, as the bun), and its
  strand texture runs to the low bun: the flow is the knotted bun's (round the knot's axis, the seam down the back)
  with the axis pointed at the groom's bun centre, not the high knot's.
- the outer layer, the bun and the loose wisps: a share of the groom's own final strands (after the fit to the
  Warden's head, the bun settled, wisps brushed onto the neck, kinks relaxed and the strands over the eyes taken out),
  each drawn as a clump (hairClump) as wide as the spacing of the hairs it stands for.
- the bun's body: a dark ball at 0.8 of the bun's radius under its wraps, as the knotted bun's core, so the gaps
  between the wraps show hair in shade and not the neck.
"""
import sys

page, strands = sys.argv[1], sys.argv[2]
s = open(page).read()
if 'HAIR_STYLES.messyLowBun' in s:
    sys.exit('already applied')

tag = '<script src="%s"></script>\n' % strands.split('/')[-1]
anchor0 = '<script type="importmap">'
assert s.count(anchor0) == 1
s = s.replace(anchor0, tag + anchor0)

anchor = "    extras: function (mat) { return frenchTwist(Shell(HAIR_STYLES.twist), mat); } });\n"
assert s.count(anchor) == 1
block = r"""
  /* Messy low bun, from the Blender groom (tools/face-creator/apply-messy-low-bun.py, tools/hair/updo3d/creator_strands.py):
     the creator's cap for the rooted inner layer, and the groom's own strands over it as clumps. window.__UPDO_REF
     holds the strands (base64 Int16 x, y, z in 1e-4 head heights, our hair frame), each with its clump's half-width. */
  var UPDO = null;
  function updoData() {
    if (UPDO) return UPDO;
    var R = window.__UPDO_REF; if (!R) return null;
    function dec(b) {
      var str = atob(b), dv = new DataView(new ArrayBuffer(str.length)), out = [], i;
      for (i = 0; i < str.length; i++) dv.setUint8(i, str.charCodeAt(i));
      for (i = 0; i < str.length / 6; i++) out.push([dv.getInt16(6 * i, true) / 1e4, dv.getInt16(6 * i + 2, true) / 1e4, dv.getInt16(6 * i + 4, true) / 1e4]);
      return out;
    }
    UPDO = { R: R, L: {} };
    ['cap', 'bun', 'free'].forEach(function (k) { UPDO.L[k] = (R[k] || []).map(function (e) { return { P: dec(e[0]), w: e[1] }; }); });
    return UPDO;
  }
  // the pull toward the low bun: the knotted bun's flow (bunFlowAt) round the axis from the head's centre to the groom's bun
  function updoFlowAt(p) {
    var D = updoData(), BC = D ? D.R.bunCentre : [0, 0.39, 0.21], A = norm(sub(BC, RG.HC)), d = norm(sub(p, RG.HC)), ang = Math.acos(clamp(dot(d, A), -1, 1));
    var g = norm(sub([0, 0, -1], scl(A, -A[2]))), x = dot(d, [1, 0, 0]), y = -dot(d, g);
    return { az: Math.atan2(x, y), ang: ang, seam: Math.abs(x) < 1e-5 && y < 0 };
  }
  HAIR_STYLES.messyLowBun = { name: 'Messy low bun (from the Blender groom)',
    // (the natural hairline all round, the rogue's, arched over the ear with a sideburn: the knotted bun's lifts to
    // z 0.63 over the ear, where its combed sections cover the scalp; here the groom's rooted layer covers it, so
    // its hairline left bare scalp above and behind the ear)
    hairline: function (th) { return rogueEdge(th); },
    // (over the ear the groom's hair comes down over the top of the ear and is drawn back to the bun: the cap comes
    // down to the ear's middle there (EAR_MID, z 0.46) and its depth goes through overEars, so it lies over the ear
    // instead of stopping at the arch and leaving the scalp above the ear bare)
    edge: function (th) { var a = Math.abs(th); return Math.min(rogueEdge(th), lerp(1, 0.46, sm(1.15, 1.35, a) * (1 - sm(1.95, 2.2, a)))); },
    depth: function (z, th, edge) { return overEars(z, th, sleek(0.010, 0.004)(z, th, edge)); },
    drift: function (th) { return HAIR_STYLES.bun.drift(th); },
    flowUV: function (px, py, pz, i, NT) {
      var f = updoFlowAt([px, py, pz]), u = 0.5 + f.az / (2 * Math.PI);
      if (f.seam) u = i < NT / 2 ? 0 : 1;
      return [u * 1.15, 1 - clamp(f.ang * 0.5 / 3, 0, 1)];
    },
    softHairline: true,
    // (where the cap comes down over the ear its edge is the ends of hair drawn back past the ear, not a hairline:
    // a long fade there, 2.5 times the hairline's, so it does not end in a cut line)
    tipLen: function (th) { var a = Math.abs(th); return HAIR_STYLES.bun.tipLen(th) + 0.06 * sm(1.15, 1.35, a) * (1 - sm(1.95, 2.2, a)); },
    extras: function (mat) {
      var D = updoData(), list = []; if (!D) return list;
      var BC = D.R.bunCentre, BR = D.R.bunRadius, NSk = D.R.strandsPerClump || { cap: 3, bun: 3, free: 1 };
      // the bun's body: a dark ball under its wraps (the knotted bun's core), its axis along the head's front-back
      (function () {
        var B = [], BO = [], rx = [], ry = [], ax = norm(sub(BC, RG.HC));
        for (var i = 0; i <= 24; i++) { var t = i / 24, pr = Math.sqrt(Math.max(0, 1 - Math.pow(2 * t - 1, 2))) + 0.02; B.push(add(BC, scl(ax, lerp(-0.8, 0.8, t) * BR))); BO.push([0, 0, 1]); rx.push(0.8 * BR * pr); ry.push(0.8 * BR * pr); }
        var g = tint(tube(B, BO, rx, ry, 3051, 24), 0.55); g.userData.tipLen = 0.01; list.push(mesh(g, mat));
      })();
      ['cap', 'bun', 'free'].forEach(function (k, ki) {
        D.L[k].forEach(function (S, si) {
          var P = S.P, n = P.length; if (n < 3) return;
          if (n < 12) { P = resampleEven(P, 12); n = 12; }      // (hairClump draws at least 8 points along a strand)
          var O = [];
          for (var q = 0; q < n; q++) {
            var T = norm(sub(P[Math.min(n - 1, q + 1)], P[Math.max(0, q - 1)])), c = k === 'bun' && Math.hypot(P[q][0] - BC[0], P[q][1] - BC[1], P[q][2] - BC[2]) < 1.3 * BR ? BC : RG.HC;
            var nr = norm(sub(P[q], c)); O.push(norm(cross(norm(cross(T, nr)), T)));
          }
          var r = Math.sin(si * 12.9898 + ki * 7.1) * 43758.5453, tone = 0.92 + 0.16 * (r - Math.floor(r)), w = S.w;
          hairClump(P, O, function (u) { return w * (1 - 0.35 * sm(0.7, 1, u)); }, NSk[k] || 1, 4000 + ki * 20000 + si, tone, mat, list,
            { tipLen: k === 'free' ? 0.06 : 0.1, rootLen: k === 'cap' ? 0.06 : 0.02, stagger: 0.12, spread: 0.2, layer: 0.003, curl: false });
        });
      });
      return list;
    } };
"""
s = s.replace(anchor, anchor + block)
open(page, 'w').write(s)
print('applied: messyLowBun')
