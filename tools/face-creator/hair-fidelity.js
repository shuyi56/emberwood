// Hair fidelity: show a hairstyle as the creator sculpts it, or as the physics groom (tools/hair) baked for the game:
// cards at three levels of detail, or the strands themselves. Added to the page by apply-hair-fidelity.py, with each
// groomed style's asset (tools/hair/creator_asset.py) in a <script type="application/json" id="groom-asset-STYLE">
// (or beside the page as a file, with --files: see groomFiles at the end).
import * as THREE from 'three';

const HH = 8.6;                                   // the creator's units per head height (rq_hair_export.cjs)
const MODES = [['creator', 'Creator (sculpted locks)'], ['lod2', 'Groom: cards, LOD 2'], ['lod1', 'Groom: cards, LOD 1'],
  ['lod0', 'Groom: cards, LOD 0'], ['strands', 'Groom: strands']];
const LOD_INDEX = { lod0: 0, lod1: 1, lod2: 2 };
const CAP_FADE_MM = 10;                           // STYLE: the scalp cap fades into the skin over this width at the hairline
const SCALP_SHADE = 0.4;                          // STYLE: the scalp cap against the hair colour: the shade map's root (0.5) in
                                                  // the shadow of the hair over it (render.py: 0.35)

function bytes(b64) { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u.buffer; }
// head heights in the hair's frame (x across, y back, z up) to the page's units (x, y up, z toward the viewer)
function toPage(src, scale) {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i += 3) { out[i] = src[i] * scale * HH; out[i + 1] = src[i + 2] * scale * HH; out[i + 2] = -src[i + 1] * scale * HH; }
  return out;
}

// How the cards look: the creator's own hair surface, so the groom reads as the same hair. The strand lines, the dark
// partings between locks, the single light-catching strands and the rounded relief of each lock all come from the
// creator's hair texture and bump map (hairField and paintHair in the creator; hairCapMat.map and .bumpMap here),
// mapped onto each card where the card lies round the head, so neighbouring cards carry on the creator's locks.
// The cut-out (each lock of the card ending at its own length, the soft root) is this file's own map, on uv1.
// The shade map: one value along every hair, multiplied into its colour, shared by the cards, the strands and the
// scalp. It is the game hair "root" map (UE4 Photorealistic Character: "a mask which is used to change the color of
// the hair from the root to the tip"; inZOI's DIRO map: "Hair root color and gradient starting point"), with the
// per-strand ID (each strand a little lighter or darker) and the baked AO (creator_asset.py) beside it.
// Dark at the root: the root lies under all the hair over it, so it gets the least light (self-shadowing: Yuksel &
// Keyser, Deep Opacity Maps; Scheuermann 2004 stores it as per-vertex AO). Lighter toward the ends: scalp hair grows
// about 1 cm a month (Wikipedia, Human hair growth), so the end of a 45 cm length is nearly four years old, and its
// colour has been changed by that much sunlight, mainly UVA (Nogueira & Joekes 2004, via Nogueira et al. 2006), light
// hair more than dark (Signori 2004, same review). No measured root-to-tip lightness was found: the amounts are STYLE.
const ROOT_DARK = 0.85;                           // STYLE: the root against the mid-length. It was 0.5, on top of the baked
                                                  // self-shadowing that already darkens covered roots: exposed roots along the
                                                  // fringe boundary then drew a dark band across the head
const ROOT_CM = 4;                                // STYLE: how far from the root the darkening reaches
const TIP_LIGHT = 1.35;                           // STYLE: the very end against the mid-length
const TIP_FRAC = 0.45;                            // STYLE: the share of each hair's length that lightens toward its end
const sstep = x => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
// s: distance from the root (page units); t: the share of the hair's length (0 root, 1 end)
const shadeAt = (s, t) => (ROOT_DARK + (1 - ROOT_DARK) * sstep(s / (ROOT_CM * 10 * HH / HEAD_MM))) *
  (1 + (TIP_LIGHT - 1) * sstep((t - (1 - TIP_FRAC)) / TIP_FRAC));
const CLUMPS = 6;                                 // STYLE: locks across one card in the cut-out
const ROOT_FADE = 0.05;                           // STYLE: the cut-out fades in over this much of the card at the root
const TEX_V_HH = 1.6;                             // the creator's hair texture runs this many head heights down the hair
const HAIR_SHADE = 0.8;                           // the creator's own (HAIR_SHADE): its hair is drawn at 0.8 of its paint
const CENTRE = [0, 0.56 * HH, -0.06 * HH];        // the skull's centre in the page's units (scalp_field.CENTRE)
const HAIR_MM = 0.07;                             // SOURCED: a scalp hair is 50-100 um across (Robbins, Chemical and Physical
                                                  // Behavior of Human Hair, ch. 9); the middle of that range
const HEAD_MM = 219;                              // one head height in mm (scalp_field.HH_MM)
// The fuzzy look of real hair: a strand's edge is soft, not a cut line, and among the full strands lie fine single
// hairs. Each ribbon is drawn FUZZ_W wider than the hairs it stands for and its cover falls off across it (full in
// the middle, none at the edge: the hairs of a strand lie scattered across it, not side by side), dithered per pixel
// so it still sorts by depth; FINE_SHARE of the strands are drawn FINE_W wide, as the loose single hairs. STYLE.
const FUZZ_W = 2.0, FUZZ_A = 0.9, FINE_SHARE = 0.3, FINE_W = 0.35;
// Layers: hair is dressed in sections, the top combed over the sides, the sides over the nape (hair_volume.py), and the
// under layers are darker than the canopy over them: less light reaches them, and the outer hair is the weathered,
// sun-lightened hair (Robbins ch. 5, photochemical lightening). A strand takes its section's tone (the innermost at
// LAYER_DARK of the outermost), and any point buried under other hair (its baked ambient) goes down to INNER_DARK,
// so an under layer seen past the edge of an upper one reads as a separate, deeper layer. STYLE amounts.
const LAYER_DARK = 0.75, INNER_DARK = 0.65;   // (0.5 and 0.45 stacked with the mid and coverage tones to flat black on the lower side)
// Glints: a hair's section is an ellipse and the hair twists along its length, so the light it focuses back comes and
// goes along it: "glints", bright near-white streaks that sit at different places on neighbouring hairs
// (Marschner et al. 2003, "Light Scattering from Human Hair Fibers", sect. 5.2.3 and their fig. on eccentricity). Here:
// a tight white lobe (GLINT_EXP) on top of the two highlights, let through only where the strand's own slow wave
// along its length (GLINT_MM long cycles, phase and rate its own) is near its crest (GLINT_DUTY of the length).
// SOURCED: the effect and its cause. STYLE: the amounts. STRAND_TONE: each strand this much lighter or darker (STYLE).
const GLINT = 0.5, GLINT_EXP = 110, GLINT_MM = 24, GLINT_DUTY = 0.35, STRAND_TONE = 0.32;
// The coverage layer. Hair for games and film is built from the inside out: first an opaque base that blocks the
// overall shape so nothing shows through ("make sure you cannot see through the hair onto the skull", Verhoolen /
// Lithvall, 80.lv; "the bottom layer of hair is 100 opaque", Hindsbol Hansen, CGMA; Unreal's Hair Card Generator
// names it Coverage: "the core layer, meant for creating coverage"), then the layers that carry the detail, with
// gaps left in them "to give the hair depth". Without it the soft strands lie over skin and over each other's gaps
// and the eye sees speckle, not depth. Here: every strand drawn a second time under itself, COVER_IN mm in toward
// the head, COVER_W wider, opaque, with no highlights, and at COVER_DARK of its tone: the light that reaches the
// inner hair is what many hairs let through (Zinke et al. 2008, dual scattering: T = d a^n for n hairs in front,
// d 0.7 in Sadeghi and Tamstorf's implementation), dark and without a highlight of its own.
// SOURCED: the layer and its job. STYLE: the three amounts.
// (COVER_DARK 0.78 and COVER_SPEC 0.35 until the fringe's face was checked in debug colours: between its locks most of
// what shows is this layer, and at that tone it stood as black patches on a face the light reaches in full.)
// A loose hair is not a thin slice of the mass (strands.iso, tools/hair/strand_iso.py: 0 in a mass, 1 alone). The mass
// is dark because light is absorbed hair after hair on its way in and out (Zinke et al. 2008); one fibre passes most of
// the light that enters it, tinted by its pigment (the TT lobe, Marschner et al. 2003), and shows the lit skin behind it
// between and through its few hairs. So a loose strand has no coverage layer under it, is lifted toward the fibre's own
// lit colour (LOOSE_LIFT, STYLE: by eye against the skin), and where the ribbon was widened to a pixel it covers only
// its true share of that pixel, never under LOOSE_MIN.
const LOOSE_LIFT = 1.6, LOOSE_MIN = 0.3, LOOSE_SPEC = 0.5;
const COVER_IN = 2.8, COVER_W = 1.8, COVER_DARK = 0.92, COVER_SPEC = 0.8, COVER_END = 0.72;
// (0.6 with no highlight read as a flat black band wherever the layer shows past the top hair: under the fringe's
// edge, along the lower side. So it is hair there too: COVER_DARK of the tone, COVER_SPEC of the highlights, its
// ribbons' edges broken like the strands', and it stops short of each hair's end (fading out from COVER_END of the
// length), so a hem is the top hair's own tips, not a dark slab behind them.)
const THONG_MM = 3.2;                             // STYLE: the tie's leather thong, across
// The mid layer (hair_layers.py: the strands gathered into thick clumps): drawn MID_W wider than a top strand and
// opaque, MID_IN mm under the top layer, at MID_DARK of its tone and MID_SPEC of its highlights, so the loose top
// hair lies over solid clumps with gaps between them down to the coverage layer. STYLE amounts.
const MID_W = 1.5, MID_IN = 1.0, MID_DARK = 0.8, MID_SPEC = 0.5;
const STRAND_TWIST = 0.7;                         // STYLE: rad each strand's normal is turned round it, either way
const STRAND_LIGHT = 0.85;                        // STYLE: the strands' paint against the hair colour: less light, so the
                                                  // lit side does not wash the strands into one flat sheet (cards: 0.8)
// Depth and sheen of the strands, after Scheuermann 2004 ("Practical Real-Time Hair Rendering and Shading", SIGGRAPH
// sketch; the ATI Ruby hair): (diffuse + two Kajiya-Kay highlights) x base x baked ambient occlusion. The primary
// highlight takes the light's colour and sits toward the tip; the secondary takes the hair's own colour, sits toward
// the root and is broken up strand to strand ("sparkle"). The tangent is shifted along the normal, T' = T + s N, to
// place each. SOURCED: the model and its structure. STYLE: every amount below (the paper prints none); the lobe
// widths follow Marschner's 5-10 degrees for the primary, wider for the secondary (Gerard, arXiv 2302.06468).
const SPEC1 = 0.09, SPEC1_EXP = 90, SPEC1_SHIFT = 0.1;     // STYLE: primary: strength, tightness, shift toward the tip
const SPEC2 = 0.22, SPEC2_EXP = 22, SPEC2_SHIFT = -0.14;    // STYLE: secondary: strength (x hair colour), toward the root
const SPEC_JITTER = 0.12;                         // STYLE: each strand's own extra shift, so the band breaks into glints
const LOCK_TONE = 0.2, CLUMP_TONE = 0.2;          // STYLE: a whole lock, and a clump in it, this much lighter or darker
                                                  // (the ID map of card hair: big clumps, then subclumps; 80.lv / CGMA)
const LIGHT_FLOOR = 0.08;                         // STYLE: a small rest of direct light in deep hair. It was 0.3 and flat; the light
                                                  // that many scatterings carry inward is now the forward-scatter term below
// Light under other hair (dual scattering: Zinke et al. 2008; the artist's form, Sadeghi & Tamstorf 2010). Light that
// passes n hairs comes out forward-scattered with T_f = d_f * a_f^n: it is spread wide, so it lights a hair from all
// round its axis, not by a surface normal, and it has taken the hair's hue on the way (Karis 2016).
const SC_DF = 0.7;                                // forward-scatter density d_f (Sadeghi & Tamstorf 2010: 0.7)
const SC_AF = 0.75;                               // DRAFT: share of the light one hair passes on forward, a_f. No source
                                                  // gives it for dark hair; the baked transmittance is exp(-0.6 n), so
const SC_EXP = Math.log(1 / SC_AF) / 0.6;         // a_f^n = T^(ln(1/a_f) / 0.6)
const SCATTER = 8.0;                              // STYLE: strength of the scattered diffuse. At 1 (the albedo's own share) dark
                                                  // brown hair gains 1 level of 255 under the filmic toe; Sadeghi & Tamstorf
                                                  // make the forward- and back-scatter intensities artist controls for this
const SC_SPEC = 1.5;                              // STYLE: the highlight the scattered light makes, x hair colour
const SC_BF2 = 0.02;                              // DRAFT: its spread per hair passed, sigma_f^2 = beta_f^2 n (Zinke et al. 2008);
                                                  // beta_f about 8 degrees, no cited value for this lobe form
// The glow of the lit top layer. A directly lit hair also returns the light the hairs under it scatter back, a wide
// soft lobe round the highlight (local back scattering, d_b * f_back: Zinke et al. 2008; Sadeghi & Tamstorf 2010), and
// passes light straight through itself toward a viewer facing the lamp (the TT lobe, Marschner et al. 2003): the pale
// halo on the outline.
const GLOW_BACK = 0.0, GLOW_BACK_EXP = 5;        // STYLE: back-scatter glow: strength and width
const GLOW_TT = 0.0, GLOW_TT_EXP = 4;            // STYLE: transmitted glow: strength and tightness round the lamp's direction
const GLOW_WHITE = 0.8;                           // STYLE: the glow's colour, from the hair's hue (0) to the lamp's white (1)
const KK_GAIN = 3.0;                              // STYLE: strength of the fibre diffuse past the Lambert term
// Direct light on a hair is not a surface's: a fibre is lit from all round its axis, by sin(T, L) (Kajiya & Kay 1989),
// and what darkens it is other hair, which the baked transmittance already holds. Lambert on the head's outward normal
// put a second, solid terminator on top and left the hair that faces away from every lamp black.
const KK_WRAP = 0.5;                              // STYLE: how far the light wraps round the head (Scheuermann 2004 wraps
                                                  // N.L to 0.25..1; Karis 2016 wraps the scattered part)
const SC_SAT = 0.5;                               // STYLE: how far the scattered light takes the hair's hue (Karis: absorption along the path)
const STRAND_ROUGH = 0.6;                         // STYLE: a soft sheen along the lit strands (0.8 read matte and flat)
const END_ON = 0.35;                               // STYLE: a ribbon is at full width once sin(tangent, view) passes this
const SPEC_SOFT = 1.5;                            // STYLE: soft ceiling on the summed highlights (x / (1 + k luma)): a lone wide
                                                  // ribbon lying flat to the lamp lit up edge to edge as a pale band
const SPEC_EDGE = 0.6;                            // STYLE: the highlights fall off by this much toward a ribbon's edges
const PX_WORLD = { value: 0.002 };                // one pixel's width at unit depth: set each frame from the camera
function cutTexture() {
  const W = 256, H = 512, c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d'); g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const cw = W / CLUMPS;
  for (let j = 0; j < CLUMPS; j++) {
    const cx = (j + 0.5 + (rnd() - 0.5) * 0.3) * cw, len = H * (0.72 + 0.28 * rnd()), tipX = cx + (rnd() - 0.5) * cw * 0.4;
    const edge = Math.min(cx, W - cx) / (W * 0.5);              // the card's outer locks are thinner, so its edge is soft
    for (let k = 0; k < 90; k++) {
      const off = (rnd() - 0.5) * cw * 0.95, x0 = cx + off, end = len * (0.8 + 0.2 * rnd());
      const x1 = tipX + off * 0.25 * (end / len);                 // the lock narrows to its tip
      const centre = 1 - Math.abs(off) / (cw * 0.5);
      const a = Math.min(1, 0.45 + 0.9 * centre) * Math.min(1, 0.35 + 1.3 * edge) * (0.7 + 0.3 * rnd()), f = end / H;
      const grd = g.createLinearGradient(0, 0, 0, end);
      grd.addColorStop(0, 'rgba(255,255,255,0)'); grd.addColorStop(Math.min(0.5, ROOT_FADE / f), `rgba(255,255,255,${a})`);
      grd.addColorStop(0.92, `rgba(255,255,255,${a * 0.9})`); grd.addColorStop(1, 'rgba(255,255,255,0)');
      g.strokeStyle = grd; g.lineWidth = 1 + rnd() * 1.6; g.beginPath();
      g.moveTo(x0, 0); g.quadraticCurveTo(x0 + (rnd() - 0.5) * 4, end * 0.55, x1, end); g.stroke();
    }
  }
  const t = new THREE.CanvasTexture(c); t.flipY = false;          // canvas row y is v = y / H: the root at the top
  t.wrapS = THREE.ClampToEdgeWrapping; t.wrapT = THREE.ClampToEdgeWrapping; t.anisotropy = 8; t.channel = 1;
  return t;
}

// Per card vertex: the creator's texture coordinates (round the head from the card's root, down the hair by length),
// the shading normal (out from the head, as the creator's head of hair is lit: a flat card's own normal turned its
// underside black wherever it lifted off the head) and the colour (the baked light through the hair, darker roots).
function cardAttributes(P, UV, AO) {
  const n = P.length / 3, uv0 = new Float32Array(n * 2), N = new Float32Array(n * 3), C = new Float32Array(n * 3);
  let start = 0;
  for (let i = 0; i <= n; i += 2) {
    if (i < n && !(i > start && UV[2 * i + 1] === 0)) continue;
    // a card is the rows from `start` to i (two vertices a row, v 0 at its root)
    const mx = (P[3 * start] + P[3 * start + 3]) / 2, mz = (P[3 * start + 2] + P[3 * start + 5]) / 2 - CENTRE[2];
    const u0 = Math.atan2(mx, mz) / (2 * Math.PI) + 0.5, r = Math.max(1, Math.hypot(mx, mz));
    const w0 = Math.hypot(P[3 * start] - P[3 * start + 3], P[3 * start + 1] - P[3 * start + 4], P[3 * start + 2] - P[3 * start + 5]);
    const du = w0 / (2 * Math.PI * r);
    let s = 0, px = 0, py = 0, pz = 0;
    for (let j = start; j < i; j += 2) {
      const cx = (P[3 * j] + P[3 * j + 3]) / 2, cy = (P[3 * j + 1] + P[3 * j + 4]) / 2, cz = (P[3 * j + 2] + P[3 * j + 5]) / 2;
      if (j > start) s += Math.hypot(cx - px, cy - py, cz - pz);
      px = cx; py = cy; pz = cz;
      for (const q of [j, j + 1]) {
        uv0[2 * q] = u0 + (UV[2 * q] - 0.5) * du; uv0[2 * q + 1] = Math.min(1, s / (TEX_V_HH * HH));
        const ox = P[3 * q] - CENTRE[0], oy = P[3 * q + 1] - Math.min(P[3 * q + 1], CENTRE[1]), oz = P[3 * q + 2] - CENTRE[2];
        const l = Math.hypot(ox, oy, oz) || 1; N[3 * q] = ox / l; N[3 * q + 1] = oy / l; N[3 * q + 2] = oz / l;
        C[3 * q] = C[3 * q + 1] = C[3 * q + 2] = (AO ? AO[q] : 1) * shadeAt(s, UV[2 * q + 1]);
      }
    }
    start = i;
  }
  return { uv0, N, C };
}

// look.subpixel (John 2026-12-13, "too thick"): every strand covers only its true share of a pixel. The ribbon is
// never drawn under a pixel (wPx), so a 0.08 mm hair, about a fifth of a pixel at the head shots, was drawn five times
// its width. Stochastic transparency (Enderton, Sintorn, Shirley & Luebke 2010): the fragment is kept with probability
// vThin = true width / pixel, so many hairs over a pixel average to their real coverage, as Blender's samples do.
// The coverage layer stays solid: it stands for the hair under the drawn strands. Shots taken at 2x and scaled down (creator_shots.cjs SCALE=2) to average the dither. SUBPX_MIN: DRAFT floor.
const SUBPX_MIN = 0.08;
// Alpha to coverage (John 2026-12-13, "inner shading breaks for other colors like brown"): the random keep-or-drop of a
// sub-pixel hair (stochastic transparency, Enderton et al. 2010) needs many samples per pixel averaged. The live page
// has one, so at its own resolution the hair read as dots over the skin: speckle / brightness at the temple 0.18 for
// brown (0.09 auburn) against 0.08 in the 2x review shots. With A2C the hair's width share is written as alpha and the
// GPU turns it into a coverage mask over the canvas's MSAA samples (antialias: true), the usual method for hair cards
// and strands in real-time engines.
const A2C = false;   // off: tried 2026-12-13, see below and docs/clothing-solvers/creator-pony-render-retrospective.md
// The mask has only as many steps as the canvas has samples (4 with antialias: true on most GPUs), so a hair under 1/8
// of a pixel got no sample at all and vanished. Its alpha is dithered by up to half a step per pixel first (dithered
// alpha to coverage): the mean coverage is kept, and the dot left over is a quarter of the one-sample keep-or-drop.
const A2C_SAMPLES = 4;
// Strand level of detail (John 2026-12-13, "interpolate hair strands from the density map instead of trying to draw each
// strand"; Wu et al., EGSR 2025, real-time level-of-detail strand hair: where hairs are thinner than a pixel, draw fewer
// hairs each about a pixel wide, so the drawn coverage equals the real hairs' area). Each strand is kept or dropped as a
// whole, by its own random rank against its width share (vThin: the hair's width over a pixel), so the kept ones are
// continuous lines a pixel wide and their count follows the density; the random keep-or-drop per pixel (one sample)
// read as dots over the skin. STRAND_LOD_SOFT: a narrow per-pixel band where a strand's share crosses its rank, so it
// fades in and out along its length instead of ending on a pixel (DRAFT).
const STRAND_LOD = true, STRAND_LOD_SOFT = 0.08;
// A kept strand stands for n = 1 / its width share hairs (the ones the LoD dropped beside it). Their tangents differ, so
// the highlight of the bundle is wider and lower than one hair's: Wu et al. 2025 (EGSR, "Real-time level-of-detail
// strand-based hair", arXiv 2405.10565) widen each lobe's variance to beta + (n - 1) sigma^2, sigma the spread of the
// tangents in the bundle, and keep its energy. sigma^2 MEASURED on the low-ponytail groom (joint.npz, 20,109 hairs):
// the rms angle of the 4 to 12 nearest hairs' tangents about their mean is 0.058 to 0.079 rad (median), so 0.07^2.
// The lobe pow(sin, E) has variance 1 / E, so E' = 1 / (1 / E + (n - 1) sigma^2), scaled by sqrt(E' / E).
const LOD_SPREAD = STRAND_LOD, LOD_SIGMA2 = 0.0049;
// Coverage renderer (John 2026-12-13, "make the renderer change"). Every way above keeps a pixel all hair or no hair
// (one sample, opaque), so a strand thinner than a pixel can only be a dashed 1-pixel staircase or a random dot. Real-
// time hair renderers instead give each fragment the share of the pixel its hair covers and blend all the hairs over
// the pixel: Frostbite (Tafuri, EA SEED 2019), Scthe's WebGPU rasterizer (analytic coverage per pixel), AMD TressFX
// (per-pixel lists). WebGL 2 has no per-pixel lists, so the blend is order independent: weighted blended OIT (McGuire &
// Bavoil 2013, JCGT 2(2)). The covered share (1 - product of (1 - a)) is exact; only the colour mix is weighted, and the
// weight is the light left after the hair in front of the fragment: exp(-optical depth between it and the eye), so
// the blend is the ordered one (sum of colour x a x T over sum of a x T, and the sum of a x T is the covered share).
// That optical depth comes from a density volume, solved once per groom (John 2026-12-14, "solve the non speckled
// version once and then rotations are transforms"): every strand's width x length x its mean cover, splatted into a
// grid of OIT_VOX_MM voxels in the hair's own space (hair voxelized into a density volume and marched for the light
// lost through it: Petrovic, Henne & Anderson 2005, "Volumetric methods for simulation and rendering of hair", Pixar,
// for self-shadowing; Jansson, Chajdas, Lacroix & Ragnemalm, EGSR 2019, "Real-time hybrid hair rendering", for
// shadows and ambient occlusion. Here the same integral is taken toward the eye). Each strand vertex
// marches it toward the eye (OIT_STEPS steps, the first one voxel long, each next OIT_GROW longer, so the hair just in
// front is read finely and the march still crosses the whole groom). Nothing in it depends on the view, so turning
// the head is a transform and the strands are drawn once per frame, not four times.
// It replaced four depth layers behind the first hair (deep opacity maps, Yuksel & Keyser 2008) with fixed back
// edges 1, 2.5, 5.5 and 11.5 mm, set from the density at the pony's band (0.96 per mm). MEASURED 2026-12-14 on the
// low pony's tail from the side (tools/hair/coverage_lab.cjs probe): the optical depth in those layers was 0.09,
// 0.06, 0.20 and 10.6. The tail is about 40 mm deep and far thinner than at the band, so nearly all of its hair fell
// in the last layer and was weighted as if it lay within 11.5 mm: the weights summed to 0.31 of the covered share
// (1 when they are right), the outermost lit hairs alone made the colour, and the tail read pale and flat (linear
// luma 0.265 against 0.174 in the one-pass path, saturation 0.53 against 0.64). With edges 6, 18, 42, 90 the sum was
// 0.94 and the luma 0.179: the cause was the layers' reach, not the shading.
// OIT_VOX_MM: DRAFT, about the spacing of the locks (the tail's are 3 to 6 mm apart).
// a = the overlap of the pixel (a 1-pixel box) with the hair's true width across it, so a 0.04 mm hair over a 0.9 mm
// pixel writes 0.045 and a hundred of them build up the real coverage; the ribbon is drawn one pixel wider than the
// hair to hold that box. The coverage layer keeps its own share (it stands for the hair under the drawn strands, drawn
// solid before): its old keep-or-drop amount becomes its alpha. On only for looks with subpixel strands.
// Only when the coverage renderer is too slow to turn with (OIT_SLOW_MS below) are the strands drawn in the one-pass
// path (strand level of detail) while the view moves, and by the coverage renderer once the camera has been still
// for OIT_SETTLE_MS (John 2026-12-13, "optimize the renderer, rotation is too slow").
const OIT_SETTLE_MS = 180;
// Whole strands under the coverage renderer (John 2026-12-14, the speckle fix "turns the hair silky"). A strand at its
// true width is a small share of a pixel (MEASURED on the low pony at the page's 3/4 distance: 0.08 mm against a
// 1.1 mm pixel, 7%), so the exact blend averages about 14 strands a pixel and no single strand can be seen: the hair
// reads as one smooth cloth (strand-scale contrast 0.10 on the tail against 0.28 in the one-pass path shot at 2x and
// averaged down, the look the review shots had). Wu et al. 2025 (EGSR, arXiv 2405.10565, sect. 5.2) draw sub-pixel
// hair as fewer, thicker strands instead, "just below" a width threshold of 2 pixels, with the count cut so the
// covered area is kept. Here: a strand thinner than OIT_LOD_PX pixels is drawn OIT_LOD_PX wide and kept with
// probability (true width / drawn width), by its own fixed rank, so the mean coverage and the mean colour stay the
// exact blend's (MEASURED: tail luma 0.163 against the reference's 0.163; exact 0.176) and what is seen is whole
// strands with soft edges, not dots or dashes: each kept strand's alpha is still its drawn width's overlap with the
// pixel, blended in order. OIT_LOD_SOFT: a strand fades in as its share crosses its rank (over this fraction of the
// share), so zooming does not pop strands. OIT_LOD_PX: STYLE within Wu et al.'s bound (0 is the exact blend; 0.5 gave
// contrast 0.21, 1 gave 0.28, the reference's).
// Tried first and rejected: giving every strand the hairs of a real head (90,000 to 150,000 by hair colour, Flindt,
// Amazing Numbers in Biology 2006, table 4.2.2, via BioNumbers 101509; the groom draws about a sixth of that
// width). Strands read again, but the outer lit hairs then hide the depth and the tail is pale once more (luma 0.265).
// The switch is still there: window.__oitHairs.
// Coverage and colour split (John 2026-12-14, on the pixel-wide strands: "coverage is worse on new hair but colour is
// better ... I want the old coverage with new color"). Fewer, wider strands cover a pixel in lumps: 14 hairs of 7%
// leave 36% showing through evenly, one kept strand leaves a pixel 40% open and its neighbour fully open, and thin
// hair (the hairline, the tail's edge) reads patchy. So what shows through is again the product of (1 - a) over every
// strand at its true width, as the first coverage renderer had it, and the level of detail only weights the colour:
// a fragment's colour weight is its true alpha mixed OIT_LOD_MIX of the way to its kept-strand alpha (STYLE: 0 is the
// exact blend's colour, smooth; 1 leaves a pixel no kept strand crosses to the few true hairs in it).
const OIT_LOD_PX = 1.0, OIT_LOD_SOFT = 0.3, OIT_LOD_MIX = 0.85;
// The coverage renderer is drawn while the view moves too, now that it is one pass. If the frames come slower than
// OIT_SLOW_MS while the view turns (median of 8; 100 ms: under about 10 frames a second direct manipulation stops
// feeling continuous, Card, Robertson & Mackinlay 1991, "The information visualizer", the 0.1 s perceptual
// processing constant), the page falls back to the one-pass path while moving, as before.
const OIT_SLOW_MS = 100;
const OIT = true, OIT_LAYER = 5, OIT_VOX_MM = 2.5, OIT_VOX_MAX = 160, OIT_STEPS = 16, OIT_GROW = 1.25;
const OIT_U = { mode: { value: 0 }, tOp: { value: null }, res: { value: [1, 1] }, near: { value: 0.1 }, far: { value: 1000 }, tm: { value: 0 }, solid: { value: 0 }, flat: { value: 1 }, tauK: { value: 1 }, hairs: { value: 1 }, lodPx: { value: 0 }, lodMix: { value: 0 } };
// The density volume: extinction per unit length for a ray across the hair, sum of (width x length x cover) / voxel
// volume. `cover` is the fuzz's mean across a strand, FUZZ_A x 2/3 (the fragment's alpha is its width share x that).
// The strands are taken as square to the ray (a ribbon's projected area falls with the sine of the angle between
// the ray and the hair; the sine is left out, so hair seen end-on counts for a little more than it covers).
function densityVolume(P, cnt, wid, tier) {
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let i = 0; i < P.length; i++) { const d = i % 3; if (P[i] < lo[d]) lo[d] = P[i]; if (P[i] > hi[d]) hi[d] = P[i]; }
  let vox = OIT_VOX_MM * HH / HEAD_MM; vox = Math.max(vox, Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / (OIT_VOX_MAX - 4));
  const n = [0, 1, 2].map(d => Math.ceil((hi[d] - lo[d]) / vox) + 4), o = lo.map(v => v - 2 * vox);       // (two empty voxels all round: the edge reads zero)
  const D = new Float32Array(n[0] * n[1] * n[2]), k = 1 / (vox * vox * vox);
  let q = 0;
  cnt.forEach((c, si) => {
    const cov = tier && tier[si] ? 1 : FUZZ_A * 2 / 3;
    for (let j = 1; j < c; j++) {
      const a = 3 * (q + j - 1), b = a + 3, len = Math.hypot(P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]);
      const m = Math.max(1, Math.ceil(len / (0.5 * vox))), w = 0.5 * (wid[2 * (q + j - 1)] + wid[2 * (q + j)]) * len * cov * k / m;
      for (let e = 0; e < m; e++) {
        const t = (e + 0.5) / m, x = (P[a] + (P[b] - P[a]) * t - o[0]) / vox - 0.5, y = (P[a + 1] + (P[b + 1] - P[a + 1]) * t - o[1]) / vox - 0.5, z = (P[a + 2] + (P[b + 2] - P[a + 2]) * t - o[2]) / vox - 0.5;
        const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z), fx = x - ix, fy = y - iy, fz = z - iz;
        for (let c8 = 0; c8 < 8; c8++) { const dx = c8 & 1, dy = (c8 >> 1) & 1, dz = c8 >> 2;
          D[ix + dx + n[0] * (iy + dy + n[1] * (iz + dz))] += w * (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz); }
      }
    }
    q += c;
  });
  const H = new Uint16Array(D.length); for (let i = 0; i < D.length; i++) H[i] = THREE.DataUtils.toHalfFloat(Math.min(D[i], 60000));
  const tex = new THREE.Data3DTexture(H, n[0], n[1], n[2]); tex.format = THREE.RedFormat; tex.type = THREE.HalfFloatType;
  tex.minFilter = tex.magFilter = THREE.LinearFilter; tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping; tex.unpackAlignment = 1; tex.needsUpdate = true;
  return { tex, min: new THREE.Vector3(...o), size: new THREE.Vector3(n[0] * vox, n[1] * vox, n[2] * vox), vox, n, data: D };
}
// Children rebuilt from guides (strands.interp): stored strands [0, at) are guides, then come interp.n children, then the
// stored strands [at, n) (the frame locks). A child follows its first guide's points, each at that point's fraction of
// the guide's length; every guide is read at the same fraction (arc length), blended by the weights, and the child's
// root offset (interp.d) is added, fading out (smoothstep) over interp.fade of the length. The per-point bakes (ao,
// light, iso) are blended with the same weights.
function expandInterp(S) {
  const I = S.interp, cnt = new Uint16Array(bytes(S.counts)), pos = new Int16Array(bytes(S.pos)), K = I.k;
  const per = { ao: 1, light: 4, iso: 1 }, src = {};
  for (const k in per) if (S[k]) src[k] = new Uint8Array(bytes(S[k]));
  const g = new Uint16Array(bytes(I.g)), w = new Uint8Array(bytes(I.w)), dl = new Int16Array(bytes(I.d));
  const ns = cnt.length, off = new Uint32Array(ns + 1);
  for (let i = 0; i < ns; i++) off[i + 1] = off[i] + cnt[i];
  const arc = new Float32Array(off[ns]);
  for (let i = 0; i < ns; i++) {
    let L = 0; const a = off[i]; arc[a] = 0;
    for (let j = a + 1; j < off[i + 1]; j++) { L += Math.hypot(pos[3 * j] - pos[3 * j - 3], pos[3 * j + 1] - pos[3 * j - 2], pos[3 * j + 2] - pos[3 * j - 1]); arc[j] = L; }
    for (let j = a; j < off[i + 1]; j++) arc[j] /= L || 1;
  }
  let tot = off[ns]; for (let c = 0; c < I.n; c++) tot += cnt[g[K * c]];
  const nC = new Uint16Array(ns + I.n), nP = new Int16Array(3 * tot), out = {};
  for (const k in src) out[k] = new Uint8Array(per[k] * tot);
  let q = 0, si = 0;
  const copy = i => { const a = off[i], b = off[i + 1]; nC[si++] = b - a; nP.set(pos.subarray(3 * a, 3 * b), 3 * q);
    for (const k in src) out[k].set(src[k].subarray(per[k] * a, per[k] * b), per[k] * q); q += b - a; };
  for (let i = 0; i < I.at; i++) copy(i);
  const at = (i, t) => { let lo = off[i], hi = off[i + 1] - 1; if (t <= 0) return [lo, lo, 0]; if (t >= 1) return [hi, hi, 0];
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arc[m] <= t) lo = m; else hi = m; }
    return [lo, hi, (t - arc[lo]) / Math.max(arc[hi] - arc[lo], 1e-9)]; };
  const acc = new Float32Array(3), accA = {}; for (const k in src) accA[k] = new Float32Array(per[k]);
  for (let c = 0; c < I.n; c++) {
    const g0 = g[K * c]; let ws = 0; for (let k = 0; k < K; k++) ws += w[K * c + k]; ws = ws || 1;
    const n0 = cnt[g0]; nC[si++] = n0;
    for (let j = 0; j < n0; j++) {
      const t = arc[off[g0] + j]; acc.fill(0); for (const k in src) accA[k].fill(0);
      for (let k = 0; k < K; k++) {
        const wk = w[K * c + k] / ws; if (!wk) continue;
        const [a, b, f] = at(g[K * c + k], t);
        for (let d = 0; d < 3; d++) acc[d] += wk * (pos[3 * a + d] * (1 - f) + pos[3 * b + d] * f);
        for (const key in src) { const m = per[key], A = src[key]; for (let d = 0; d < m; d++) accA[key][d] += wk * (A[m * a + d] * (1 - f) + A[m * b + d] * f); }
      }
      const u = Math.min(1, t / (I.fade || 0.3)), fd = 1 - u * u * (3 - 2 * u);
      for (let d = 0; d < 3; d++) nP[3 * q + d] = Math.round(acc[d] + dl[3 * c + d] * fd);
      for (const key in src) { const m = per[key]; for (let d = 0; d < m; d++) out[key][m * q + d] = Math.round(accA[key][d]); }
      q++;
    }
  }
  for (let i = I.at; i < ns; i++) copy(i);
  const r = { counts: nC.buffer, pos: nP.buffer }; for (const k in out) r[k] = out[k].buffer; return r;
}

function buildStyle(asset, tone, creatorMat) {
  const group = new THREE.Group(), parts = {};
  const col = new THREE.Color(tone);
  const cardMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: creatorMat.map, bumpMap: creatorMat.bumpMap,
    bumpScale: creatorMat.bumpScale, alphaMap: cutTexture(), alphaTest: 0.35, side: THREE.DoubleSide, vertexColors: true,
    roughness: 1, metalness: 0, envMapIntensity: 0.25 });
  // the creator's shade, and no flipping of the normal on a card's far side: both sides are the hair's outer surface
  cardMat.onBeforeCompile = sh => {
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <color_fragment>', '#include <color_fragment>\n\tdiffuseColor.rgb *= ' + HAIR_SHADE.toFixed(3) + ';')
      .replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n\tnormal = normalize( vNormal );');
  };
  // the scalp under the hair in the root colour, as render.py draws it (SCALP_SHADE), so no skin shows between hairs
  const capShade = (asset.look || {}).cap_shade || SCALP_SHADE;   // (look.cap_shade: under hair combed flat the cap is the hair's own base layer, near its tone, so what shows between the strands is hair, not a dark gap)
  // (look.cap_col: a dyed groom's cap takes the dyed root zone's colour, not the natural tone: what shows between the
  // strands is more of the same hair, and at the natural tone under blonde it read as dark gaps on the crown)
  const capCol = (asset.look || {}).cap_col ? new THREE.Color((asset.look || {}).cap_col) : col;
  const capMat = new THREE.MeshStandardMaterial({ color: capCol.clone().multiplyScalar(capShade), roughness: 1, metalness: 0, vertexColors: true, transparent: true });   // (fully rough, as UE's scalp: no stray highlight)
  asset.lods.forEach((L, i) => {
    const g = new THREE.BufferGeometry(), P = toPage(new Float32Array(bytes(L.pos)), 1), UV = new Float32Array(bytes(L.uv));
    const A = cardAttributes(P, UV, L.ao ? new Float32Array(bytes(L.ao)) : null);
    g.setAttribute('position', new THREE.BufferAttribute(P, 3));
    g.setAttribute('uv', new THREE.BufferAttribute(A.uv0, 2));          // the creator's hair texture and relief
    g.setAttribute('uv1', new THREE.BufferAttribute(UV, 2));            // the card's own: the cut-out
    g.setAttribute('normal', new THREE.BufferAttribute(A.N, 3));
    g.setAttribute('color', new THREE.BufferAttribute(A.C, 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes(L.idx)), 1));
    const m = new THREE.Mesh(g, cardMat); m.castShadow = true; m.name = 'groom-cards-' + i;
    parts['lod' + i] = m; group.add(m);
  });
  const cg = new THREE.BufferGeometry();
  cg.setAttribute('position', new THREE.BufferAttribute(toPage(new Float32Array(bytes(asset.cap.pos)), 1), 3));
  cg.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes(asset.cap.idx)), 1)); cg.computeVertexNormals();
  // The cap fades into the skin at the hairline. Solid to its edge, it stood as a black band wherever the roots thin out:
  // behind the ear, under the nape hem, at the temple. (UE4 Photorealistic Character paints the scalp under the hair
  // and fades that paint out at the hairline; the width is STYLE.)
  { const cp = cg.getAttribute('position'), ci = cg.getIndex().array, nV = cp.count, eCount = new Map();
    const ek = (a, b) => a < b ? a * nV + b : b * nV + a;
    for (let t = 0; t < ci.length; t += 3) for (let k = 0; k < 3; k++) { const e = ek(ci[t + k], ci[t + (k + 1) % 3]); eCount.set(e, (eCount.get(e) || 0) + 1); }
    const edge = new Set(); eCount.forEach((n, e) => { if (n === 1) { edge.add(Math.floor(e / nV)); edge.add(e % nV); } });
    const eb = [...edge], fade = ((asset.look || {}).cap_fade_mm || CAP_FADE_MM) * HH / HEAD_MM, rgba = new Float32Array(nV * 4);   // (look.cap_fade_mm: hair combed flat back over the hairline covers the cap to near its edge)
    for (let v = 0; v < nV; v++) {
      let d2 = Infinity; const x = cp.getX(v), y = cp.getY(v), z = cp.getZ(v);
      for (const b of eb) { const dx = cp.getX(b) - x, dy = cp.getY(b) - y, dz = cp.getZ(b) - z; d2 = Math.min(d2, dx * dx + dy * dy + dz * dz); }
      const a = Math.min(1, Math.sqrt(d2) / fade);
      rgba[4 * v] = rgba[4 * v + 1] = rgba[4 * v + 2] = 1; rgba[4 * v + 3] = a * a * (3 - 2 * a);
    }
    // look.cap_lift_mm (over look.cap_lift_over_mm from the hairline): hair combed flat is a closed sheet a few mm off
    // the scalp. The drawn strands are too few to close it (about one per 10 mm2 on the front), so seen along the
    // dome from the front each strand stood alone against the dark cap far below it and the outline was a comb of
    // separate strands: a brush (John, 2026-12-01). The cap is raised to just under the combed top layer and toned
    // as hair (look.cap_shade), as a game's hair shell: it closes the sheet and gives the smooth outline, and the
    // strands lie on it as the detail.
    const capLift = ((asset.look || {}).cap_lift_mm || 0) * HH / HEAD_MM, capOver = ((asset.look || {}).cap_lift_over_mm || 15) * HH / HEAD_MM;
    if (capLift) { const cn = cg.getAttribute('normal');
      for (let v = 0; v < nV; v++) {
        let d2 = Infinity; const x = cp.getX(v), y = cp.getY(v), z = cp.getZ(v);
        for (const b of eb) { const dx = cp.getX(b) - x, dy = cp.getY(b) - y, dz = cp.getZ(b) - z; d2 = Math.min(d2, dx * dx + dy * dy + dz * dz); }
        const u = sstep(Math.sqrt(d2) / capOver) * capLift;
        rgba[4 * v] = u;      // (kept aside: the edge distances are of the unlifted cap)
      }
      for (let v = 0; v < nV; v++) { const u = rgba[4 * v]; cp.setXYZ(v, cp.getX(v) + cn.getX(v) * u, cp.getY(v) + cn.getY(v) * u, cp.getZ(v) + cn.getZ(v) * u); rgba[4 * v] = 1; }
      cp.needsUpdate = true; cg.computeVertexNormals(); }
    cg.setAttribute('color', new THREE.BufferAttribute(rgba, 4)); }
  // look.cap_streak, cap_band (with cap.flow, each vertex's place round the tie): the cap painted as combed hair, fine
  // streaks and broad bands that run with the flow to the tie, so under hair combed flat it reads as the hair's own
  // base layer and the drawn strands merge into it.
  if (asset.cap.flow && ((asset.look || {}).cap_streak || (asset.look || {}).cap_band)) {
    const L = asset.look, g = x => Number(x || 0).toFixed(3);
    cg.setAttribute('capFlow', new THREE.BufferAttribute(new Float32Array(bytes(asset.cap.flow)), 2));
    capMat.onBeforeCompile = sh => {
      sh.vertexShader = 'attribute vec2 capFlow;\nvarying vec2 vCapFlow;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n\tvCapFlow = capFlow;');
      sh.fragmentShader = 'varying vec2 vCapFlow;\nfloat capN( float x ) { float i = floor( x ), f = fract( x ); f = f * f * ( 3.0 - 2.0 * f ); return mix( fract( sin( i * 127.1 ) * 43758.5453 ), fract( sin( ( i + 1.0 ) * 127.1 ) * 43758.5453 ), f ); }\n' +
        sh.fragmentShader.replace('#include <color_fragment>', '#include <color_fragment>\n\t{ float cu = atan( vCapFlow.y, vCapFlow.x ) / 6.2832 + 0.5;\n' +
          '\t  diffuseColor.rgb *= 1.0 + ' + g(L.cap_streak) + ' * ( 2.0 * capN( cu * ' + g(L.cap_streak_n || 520) + ' ) - 1.0 ) + ' + g(L.cap_band) + ' * ( 2.0 * capN( cu * ' + g(L.cap_band_n || 40) + ' + 7.3 ) - 1.0 ); }');
    };
  }
  // look.part with cap.part (tools/hair/part_line.py, per vertex: how strongly the hair parts there): the parting line.
  // Raised roots stand up off the part and the cap showed between them in its dark root tone, a furrow 8 to 10 mm wide
  // (John 2026-12-01, "fix shading on parting line"). A part shows a line of scalp, the skin, a few mm wide, and either
  // side of it the hair's own base. look.part: skin_mm (half the line's width), fade_mm, skin and skin_shade (the skin in the
  // part, against the face's own tone: under the hair it gets less light), tone (the cap's shade toward the hair's
  // tone, against cap_shade) out to tone_mm. STYLE amounts. The distance is per pixel (the cap's triangles are 5 mm).
  let partSkin = null;
  if (asset.cap.part && (asset.look || {}).part) {
    const LP = asset.look.part, g = x => Number(x).toFixed(4), mmPU = HEAD_MM / HH;
    cg.setAttribute('capPart', new THREE.BufferAttribute(Float32Array.from(new Uint8Array(bytes(asset.cap.part)), v => v / 255), 1));
    partSkin = { value: new THREE.Color(LP.skin || 0xd9a68c), fixed: !!LP.skin };    // (look.part.skin: the skin as the creator draws it, the face's sRGB at the forehead; else the face's skinTone, which leaves out the blush and the light through the skin and read nearly white)
    const prev = capMat.onBeforeCompile;
    capMat.onBeforeCompile = sh => {
      if (prev) prev(sh);
      sh.uniforms.partSkin = partSkin;
      sh.vertexShader = 'attribute float capPart;\nvarying float vCapPart;\nvarying float vCapX;\nvarying float vCapZ;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n\tvCapPart = capPart; vCapX = transformed.x; vCapZ = transformed.z;');
      sh.fragmentShader = 'uniform vec3 partSkin;\nvarying float vCapPart;\nvarying float vCapX;\nvarying float vCapZ;\nfloat partN( float x ) { float i = floor( x ), f = fract( x ); f = f * f * ( 3.0 - 2.0 * f ); return mix( fract( sin( i * 91.7 ) * 43758.5453 ), fract( sin( ( i + 1.0 ) * 91.7 ) * 43758.5453 ), f ); }\n' + sh.fragmentShader.replace('#include <color_fragment>', '#include <color_fragment>\n' +
        // (look.part.zig_mm, zig_w: the line wanders by up to zig_mm off the midline and its width by zig_w, over about
        // zig_len mm along it, as the hairs either side lie over its edges unevenly. A ruled even stripe of skin read as
        // a bald strip, John 2026-12-01 "it's bald now")
        '\t{ float al = vCapZ * ' + g(mmPU) + ' / ' + g(LP.zig_len || 4) + ';\n' +
        '\t  float pd = abs( vCapX * ' + g(mmPU) + ' - ' + g(LP.zig_mm || 0) + ' * ( 2.0 * partN( al ) - 1.0 ) ) / max( vCapPart, 0.001 ) / ( 1.0 + ' + g(LP.zig_w || 0) + ' * ( 2.0 * partN( 1.7 * al + 5.1 ) - 1.0 ) );\n' +
        // (look.part.streak, band: beside the part the cap is painted as hair, as UE's Photorealistic Character paints a
        // hair texture on the scalp under thick hair: fine streaks (0.35 mm) and broad bands (3 mm) that run away from
        // the part with the hair, so what shows between the raised roots reads as more hair. Flat, at the hair's tone,
        // it read as pale skin between the strands up close: "it's bald now", John 2026-12-01)
        '\t  float ptw = 1.0 - smoothstep( ' + g(0.5 * (LP.tone_mm || 8)) + ', ' + g(LP.tone_mm || 8) + ', pd );\n' +
        '\t  float alm = vCapZ * ' + g(mmPU) + ';\n' +
        '\t  diffuseColor.rgb *= mix( 1.0, ' + g(LP.tone || 1) + ' * ( 1.0 + ' + g(LP.streak || 0) + ' * ( 2.0 * partN( alm / 0.35 + 3.3 ) - 1.0 ) + ' + g(LP.band || 0) + ' * ( 2.0 * partN( alm / 3.0 + 9.1 ) - 1.0 ) ), ptw );\n' +
        // (look.part.edge_ao: the scalp in a part lies in a groove between the two walls of hair and gets less light at
        // its edges than at its middle (the occlusion UE's scalp paint and depth texture stand in for); look.part.ragged:
        // its edge is broken hair by hair at about the hair-ribbon's width (0.5 mm cells), the hairs at the edge lying
        // over it unevenly, where a smooth fade read as a painted stripe. Both STYLE amounts.)
        '\t  float pc = floor( vCapX * ' + g(mmPU) + ' / 0.5 ) * 17.0 + floor( vCapZ * ' + g(mmPU) + ' / 0.5 );\n' +
        '\t  float rg = ' + g(LP.ragged || 0) + ' * ( fract( sin( pc * 12.9898 ) * 43758.5453 ) - 0.5 );\n' +
        '\t  float se = clamp( ( pd - ' + g(LP.skin_mm || 1) + ' ) / ' + g(LP.fade_mm || 1) + ' + rg, 0.0, 1.0 );\n' +
        '\t  float sao = mix( 1.0, ' + g(LP.edge_ao || 1) + ', smoothstep( 0.0, ' + g(LP.skin_mm || 1) + ', pd ) );\n' +
        '\t  diffuseColor.rgb = mix( diffuseColor.rgb, partSkin * ' + g(LP.skin_shade || 0.8) + ' * sao, 1.0 - smoothstep( 0.0, 1.0, se ) ); }');
    };
    capMat.customProgramCacheKey = () => 'cap-part' + JSON.stringify(LP);
  }
  parts.cap = new THREE.Mesh(cg, capMat); group.add(parts.cap);
  // The strands: each drawn child stands for `hairs_per_strand` real hairs (about 9.6), so it is a ribbon that wide:
  // that many hairs of HAIR_MM side by side, turned to face the camera, and never under a pixel. (As one-pixel lines
  // they covered a ninth of what the hair covers, and seen close the skin and the ear showed through.) Lit like the
  // cards, with normals out from the head; a little lighter or darker strand to strand, dark at the root.
  // strands.interp (optional; tools/hair/pony_creator_asset.py GUIDE_FRAC, John 2026-12-13 "use less strands, interpolate
  // nearby strands; only reserve the full guide for designated things like frame locks"): the asset stores the guides
  // and the frame locks in full and each child as up to k guides of its own lock with weights and its root offset;
  // the children are rebuilt here, before anything else reads the strands, so the rest of the page sees every hair.
  const S = asset.strands, D = S.interp ? expandInterp(S) : null, B = k => (D && D[k]) || bytes(S[k]);
  const cnt = new Uint16Array(B('counts')), raw = new Int16Array(B('pos'));
  const pts = new Float32Array(raw.length); for (let i = 0; i < raw.length; i++) pts[i] = raw[i] * S.q;
  const P = toPage(pts, 1), np = P.length / 3;
  const sAO = S.ao ? new Uint8Array(B('ao')) : null, sID = S.ids ? new Uint8Array(bytes(S.ids)) : null;
  // the light through the hair (tools/hair/hair_light.py), when the asset has it: per point, the transmittance toward
  // the key, the rim and the fill, and the ambient, from the hair's own flow and density. It then replaces the AO.
  // which way is out at each point (the head's on the head, the tail's own axis along the tail), when the asset has it
  // asset.tail (instead of strands.out and strands.sleek, 7 MB of a pony page; John 2026-12-13 "why is the size so
  // large"): both follow from the tie, so the page works them out. Per point, s = how far past the tie along its axis;
  // "out" turns from the skull's (from tail.centre, level below it) to the tail's own (square to its centre line
  // tail.cl, points every tail.step) over tail.blend; sleek, the hair combed flat on the head, fades out over the same
  // reach, and the strands from tail.loose_from on (the loose wisps) are never sleek.
  const tailDerived = !S.out && asset.tail ? (() => {
    const T = asset.tail, n = pts.length / 3, out = new Float32Array(n * 3), sl = new Uint8Array(n);
    const C = T.c, A = T.t, Q = T.cl, nq = Q.length / 3, K = T.centre, step = T.step, bl = T.blend;
    const tg = new Float32Array(nq * 3);
    for (let i = 0; i < nq; i++) { const a = Math.max(0, i - 1), b = Math.min(nq - 1, i + 1); let x = Q[3 * b] - Q[3 * a], y = Q[3 * b + 1] - Q[3 * a + 1], z = Q[3 * b + 2] - Q[3 * a + 2]; const l = Math.hypot(x, y, z) || 1; tg[3 * i] = x / l; tg[3 * i + 1] = y / l; tg[3 * i + 2] = z / l; }
    const sm = x => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
    let si = 0, left = cnt[0];
    for (let q = 0; q < n; q++) {
      while (left === 0) { si++; left = cnt[si]; } left--;
      const x = pts[3 * q], y = pts[3 * q + 1], z = pts[3 * q + 2];
      const s = Math.max(0, (x - C[0]) * A[0] + (y - C[1]) * A[1] + (z - C[2]) * A[2]), w = sm(s / bl);
      let hx = x - K[0], hy = y - Math.min(y, K[1]), hz = z - K[2]; const hl = Math.hypot(hx, hy, hz) || 1; hx /= hl; hy /= hl; hz /= hl;
      const k = Math.min(nq - 1, Math.floor(s / step)), t0 = 3 * k;
      let vx = x - Q[t0], vy = y - Q[t0 + 1], vz = z - Q[t0 + 2]; const vd = vx * tg[t0] + vy * tg[t0 + 1] + vz * tg[t0 + 2];
      vx -= vd * tg[t0]; vy -= vd * tg[t0 + 1]; vz -= vd * tg[t0 + 2]; const vl = Math.hypot(vx, vy, vz) || 1;
      let ox = hx * (1 - w) + vx / vl * w, oy = hy * (1 - w) + vy / vl * w, oz = hz * (1 - w) + vz / vl * w; const ol = Math.hypot(ox, oy, oz) || 1;
      out[3 * q] = 127 * ox / ol; out[3 * q + 1] = 127 * oy / ol; out[3 * q + 2] = 127 * oz / ol;
      sl[q] = si >= T.loose_from ? 0 : Math.round(255 * (1 - w));
    }
    return { out: toPage(out, 1 / HH), sleek: sl };
  })() : null;
  const sOut = S.out ? toPage(Float32Array.from(new Int8Array(bytes(S.out))), 1 / HH) : tailDerived ? tailDerived.out : null;
  const sTier = S.tier ? new Uint8Array(bytes(S.tier)) : null, tierA = new Float32Array(np * 2);
  const sLay = S.layer ? new Uint8Array(bytes(S.layer)) : null;
  const sSleek = S.sleek ? new Uint8Array(bytes(S.sleek)) : tailDerived ? tailDerived.sleek : null, sleekA = new Float32Array(np * 2);   // (look.sleek_solid: combed flat, the hair is a closed sheet, so its ribbons are drawn whole there, not dithered at their edges: seen end-on from the front the dither read as bristles. look.sleek_w: and wider. look.sleek_glint: without the single-hair glints)
  const sL = S.light ? new Uint8Array(B('light')) : null, lit = new Float32Array(np * 8).fill(1);
  const wHair = (S.hairs_per_strand || 1) * HAIR_MM * HH / HEAD_MM;
  const pos = new Float32Array(np * 6), tan = new Float32Array(np * 6), nrm = new Float32Array(np * 6);
  const side = new Float32Array(np * 2), wid = new Float32Array(np * 2), vc = new Float32Array(np * 6), idx = [];
  // (the asset's own look, see below at `compile`. light_floor: the least of each lamp's light that reaches a hair
  // under other hair; inner_dark and mid_dark: this asset's INNER_DARK and MID_DARK. On a long loose fall the baked
  // light is all or nothing a lock down (median transmittance 0.01), and with the two layer tones on top the hair
  // between the outer locks went near black: every inner lock read as a hard shadow (John, 2026-11-28). Light in
  // hair past the first layers is light scattered many times and from the open sides (Zinke et al. 2008), which the
  // one-direction bake does not hold; Sadeghi & Tamstorf 2010 leave its strength to the artist. STYLE amounts.)
  const lk = asset.look || {}, lFloor = lk.light_floor || 0, innerDark = lk.inner_dark === undefined ? INNER_DARK : lk.inner_dark, midDark = lk.mid_dark === undefined ? MID_DARK : lk.mid_dark;
  // strands.nocover (per strand, optional): no coverage layer under this strand. The coverage layer lies COVER_IN mm
  // "in" along the strand's normal, which is under the top hair on the head and inside a hanging mass, but for hair
  // hanging beside the face "in" points at the face: the layer lay on the cheek past the top hair, a dark line down
  // each side that changed the face's shape (traced in false colour, John 2026-11-28).
  const sNC = S.nocover ? new Uint8Array(bytes(S.nocover)) : null, ncA = new Float32Array(np * 2);
  const sIso = S.iso ? new Uint8Array(B('iso')) : null, isoA = new Float32Array(np * 2);   // how alone the hair is
  // strands.dye (per point, optional; tools/hair/hair_dye.py): hand-painted colour, 128 the hair's own tone, 255 fully
  // lifted (look.dye.lift, a gain on the tone per linear channel: balayage), 0 a full lowlight (look.dye.low)
  // (look.strand_tone, lock_tone, clump_tone, twist: this asset's own amounts of the tone and twist variation below. A
  // groom whose locks carry its look wants its variation at the lock, not the strand: per strand, it reads as fine
  // streaks over the locks, John 2026-12-01 "it looks a lot worse" against the render)
  const sTone = lk.strand_tone === undefined ? STRAND_TONE : lk.strand_tone, lTone = lk.lock_tone === undefined ? LOCK_TONE : lk.lock_tone;
  const cTone = lk.clump_tone === undefined ? CLUMP_TONE : lk.clump_tone, sTwist = lk.twist === undefined ? STRAND_TWIST : lk.twist;
  // (look.depth_dark: strands.ao is the depth shade of tools/hair/hair_depth.py, the light lost to the hair over each
  // point, and is multiplied in with the baked light: the bake's 4 mm smoothing gave the hair just under the top layer
  // the top's light, and the crown read as flat lit stripes, John 2026-12-01 "shade the inner layers now")
  // strands.col and strands.por (per point, optional; tools/hair/hair_blonde.py): a colourist's dye job as the colour of
  // every point (sRGB bytes, the whole colour: the strands' own material is then white, and the creator's tone no
  // longer applies to them) and the hair's porosity (0..255), which takes down the primary highlight by look.por_spec:
  // bleach lifts the cuticle and a broken cuticle scatters the surface reflection (Robbins ch. 5)
  const sCol = S.col ? new Uint8Array(bytes(S.col)) : null, sPor = S.por ? new Uint8Array(bytes(S.por)) : null, porA = new Float32Array(np * 2);
  const lin8 = v => { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
  const sDye = S.dye ? new Uint8Array(bytes(S.dye)) : null, dyeL = (lk.dye && lk.dye.lift) || [1, 1, 1], dyeD = (lk.dye && lk.dye.low) || [1, 1, 1];
  const sArc = new Float32Array(np * 2);          // per vertex: mm along the strand
  const occ = new Float32Array(np * 4);            // per vertex: the baked AO, and the strand's own random value
  let k = 0, si = 0, seed = 3; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (const c of cnt) {
    const mid = sTier ? sTier[si] : 0, nc = sNC ? sNC[si] : 0;
    const lay = (mid ? midDark : 1) * (sLay ? LAYER_DARK + (1 - LAYER_DARK) * sLay[si] / 255 : 1);
    const jit = rnd(), tl0 = sID ? sID[2 * si] / 250 - 0.5 : 0, tc0 = sID ? sID[2 * si + 1] / 250 - 0.5 : 0; si++;
    // (look.sleek_tone, sleek_twist, sleek_lane with strands.sleek, per point: combed flat on the head, neighbouring
    // hairs share a tone and a highlight, so the strand's own tone and twist are calmed there and its lane's tone raised)
    const toneS = (1 - sTone + 2 * sTone * rnd()) * (1 + 2 * cTone * tc0), toneL = 1 + 2 * lTone * tl0, twist = (2 * rnd() - 1) * sTwist;
    // look.front_density (EXPERIMENTAL, John 2026-12-13 "double the density of hair at the front"): a strand rooted in
    // front of the skull's centre (the coronal plane through CENTRE) stands for this many hairs, eased in over the 15 mm
    // ahead of that plane. Under the coverage renderer a strand's coverage is its width, so this draws the front at that
    // density without regrowing the groom (the 42k regrow read the same at the hairline).
    const fd = lk.front_density ? 1 + (lk.front_density - 1) * sstep((P[3 * k + 2] - CENTRE[2]) * HEAD_MM / HH / 15) : 1;
    const fineR = rnd(), fine = fd * (mid ? FUZZ_W * (lk.mid_w === undefined ? MID_W : lk.mid_w) : fineR < FINE_SHARE ? FINE_W : FUZZ_W);
    for (let j = 0, sj = 0; j < c; j++) {
      const q = k + j, a0 = k + Math.max(0, j - 1), a1 = k + Math.min(c - 1, j + 1), t = j / (c - 1);
      if (j) sj += Math.hypot(P[3 * q] - P[3 * q - 3], P[3 * q + 1] - P[3 * q - 2], P[3 * q + 2] - P[3 * q - 1]);
      let tx = P[3 * a1] - P[3 * a0], ty = P[3 * a1 + 1] - P[3 * a0 + 1], tz = P[3 * a1 + 2] - P[3 * a0 + 2];
      const tl = Math.hypot(tx, ty, tz) || 1; tx /= tl; ty /= tl; tz /= tl;
      const ox = sOut ? sOut[3 * q] : P[3 * q] - CENTRE[0], oy = sOut ? sOut[3 * q + 1] : P[3 * q + 1] - Math.min(P[3 * q + 1], CENTRE[1]), oz = sOut ? sOut[3 * q + 2] : P[3 * q + 2] - CENTRE[2];
      // the normal: out from the head but square to the strand (a hair is lit across, never along it, as in
      // Kajiya-Kay's hair model), then turned round the strand by its own twist: so each wave, bend and lock catches
      // the light by its own direction, where the head's shape alone lit the whole fall as one smooth shell
      const od = ox * tx + oy * ty + oz * tz;
      let nx = ox - od * tx, ny = oy - od * ty, nz = oz - od * tz;
      const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
      const bx = ty * nz - tz * ny, by = tz * nx - tx * nz, bz = tx * ny - ty * nx;
      const sk = sSleek ? sSleek[q] / 255 : 0, tw = twist * (1 - (lk.sleek_twist || 0) * sk), tc = Math.cos(tw), ts = Math.sin(tw);
      const b = lay * (1 + (toneS - 1) * (1 - (lk.sleek_tone || 0) * sk)) * (1 + (toneL - 1) * (1 + (lk.sleek_lane || 0) * sk));
      const ol = 1; const ox2 = nx * tc + bx * ts, oy2 = ny * tc + by * ts, oz2 = nz * tc + bz * ts;
      const ao = (sL && !lk.depth_dark) ? 1 : sAO ? sAO[q] / 255 : 1, shade = b * shadeAt(sj, t) * ao * (sL ? innerDark + (1 - innerDark) * sstep(sL[4 * q + 3] / 128) : 1);
      for (let e = 0; e < 2; e++) {
        const v = 2 * q + e;
        pos.set(P.subarray(3 * q, 3 * q + 3), 3 * v); tan[3 * v] = tx; tan[3 * v + 1] = ty; tan[3 * v + 2] = tz;
        nrm[3 * v] = ox2; nrm[3 * v + 1] = oy2; nrm[3 * v + 2] = oz2;
        side[v] = e ? 1 : -1; wid[v] = wHair * fine * (1 - 0.6 * Math.max(0, (t - 0.85) / 0.15)) * (lk.root_taper_mm ? 0.2 + 0.8 * sstep(sj * HEAD_MM / HH / lk.root_taper_mm) : 1);      // (thinning over the last 15%; look.root_taper_mm: a hair grows out of the skin as a point)
        if (sPor) porA[v] = sPor[q] / 255;
        if (sCol) { for (let c3 = 0; c3 < 3; c3++) vc[3 * v + c3] = shade * lin8(sCol[3 * q + c3]); }
        else if (sDye) { const d = (sDye[q] - 128) / 127, g = d > 0 ? dyeL : dyeD, a = Math.abs(d);
          for (let c3 = 0; c3 < 3; c3++) vc[3 * v + c3] = shade * (1 + a * (g[c3] - 1)); }
        else vc[3 * v] = vc[3 * v + 1] = vc[3 * v + 2] = shade; occ[2 * v] = ao; occ[2 * v + 1] = jit; tierA[v] = mid + 0.45 * t;      // (the tier, and under it the share of the length: 0..0.45)
        ncA[v] = nc; sleekA[v] = sk; wid[v] *= 1 + ((lk.sleek_w || 1) - 1) * sk; sArc[v] = sj * HEAD_MM / HH; isoA[v] = sIso ? sIso[q] / 255 : 0;
        if (sL) for (let c4 = 0; c4 < 4; c4++) lit[4 * v + c4] = lFloor + (1 - lFloor) * sL[4 * q + c4] / 255;
      }
      if (j < c - 1) idx.push(2 * q, 2 * q + 1, 2 * q + 3, 2 * q, 2 * q + 3, 2 * q + 2);
    }
    k += c;
  }
  const sg = new THREE.BufferGeometry();
  sg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); sg.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  sg.setAttribute('strandT', new THREE.BufferAttribute(tan, 3)); sg.setAttribute('strandSide', new THREE.BufferAttribute(side, 1));
  sg.setAttribute('strandW', new THREE.BufferAttribute(wid, 1)); sg.setAttribute('color', new THREE.BufferAttribute(vc, 3));
  sg.setAttribute('strandOcc', new THREE.BufferAttribute(occ, 2)); sg.setAttribute('strandArc', new THREE.BufferAttribute(sArc, 1)); sg.setAttribute('strandTier', new THREE.BufferAttribute(tierA, 1));
  sg.setAttribute('strandPor', new THREE.BufferAttribute(porA, 1));
  sg.setAttribute('strandLight', new THREE.BufferAttribute(lit, 4)); sg.setAttribute('strandIso', new THREE.BufferAttribute(isoA, 1)); sg.setAttribute('strandNC', new THREE.BufferAttribute(ncA, 1)); sg.setAttribute('strandSleek', new THREE.BufferAttribute(sleekA, 1));
  sg.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
  sg.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, CENTRE[1], 0), 2 * HH);
  const vol = densityVolume(P, cnt, wid, sTier);
  const strandMat = new THREE.MeshStandardMaterial({ color: sCol ? new THREE.Color(1, 1, 1) : col, vertexColors: true, side: THREE.DoubleSide, roughness: STRAND_ROUGH,
    metalness: 0, envMapIntensity: 0.15 });
  // The asset's own look (asset.look, optional): how far the primary highlight and the glints take the hair's hue.
  // Glints are part of the TRT light, which has crossed the fibre twice and carries its pigment (Marschner et al. 2003,
  // sect. 5.2.3), so a near-white glint is wrong for dark hair; and on a long wavy fall, where the highlight is broken
  // over every wave, a half-white primary read as white ashy hair (John, 2026-11-28). The defaults keep the looks
  // that were accepted before (the ponytail).
  const look = asset.look || {}, spec1Hue = look.spec1_hue === undefined ? 0.5 : look.spec1_hue;
  // (and how light the hair is: dark hair absorbs most of the light that enters it, so its coloured highlight, its
  // glints and its scattered light are weak (the TT and TRT lobes fall with absorption, Marschner et al. 2003; the
  // multiple scattering with the albedo, Zinke et al. 2008). The hue-normalised highlights above keep their full
  // strength whatever the hair's tone, so a dark style states its own amounts. Measured against the creator's own
  // hair from the same cameras. Defaults are the constants.)
  const LK = Object.assign({ spec1: SPEC1, spec2: SPEC2, glint: GLINT, scatter: SCATTER, kk_gain: KK_GAIN, strand_light: STRAND_LIGHT }, look);
  const hueGLSL = 'diffuseColor.rgb / max( max( diffuseColor.r, diffuseColor.g ), 0.001 )';
  const glintCol = look.glint_hue === undefined ? 'vec3( 1.0, 0.97, 0.92 )' : 'mix( vec3( 1.0 ), ' + hueGLSL + ', ' + look.glint_hue.toFixed(3) + ' )';
  const compile = cover => sh => {
    sh.uniforms.pxWorld = PX_WORLD; sh.uniforms.uOit = OIT_U.mode; sh.uniforms.tOp = OIT_U.tOp; sh.uniforms.oitRes = OIT_U.res; sh.uniforms.oitNear = OIT_U.near; sh.uniforms.oitFar = OIT_U.far; sh.uniforms.tVol = { value: vol.tex }; sh.uniforms.volMin = { value: vol.min }; sh.uniforms.volSize = { value: vol.size }; sh.uniforms.volVox = { value: vol.vox }; sh.uniforms.oitTauK = OIT_U.tauK; sh.uniforms.oitHairs = OIT_U.hairs; sh.uniforms.oitLodPx = OIT_U.lodPx; sh.uniforms.oitLodMix = OIT_U.lodMix; sh.uniforms.oitTM = OIT_U.tm; sh.uniforms.oitSolid = OIT_U.solid; sh.uniforms.oitFlat = OIT_U.flat; sh.uniforms.coverIn = { value: cover ? COVER_IN * HH / HEAD_MM : 0 }; sh.uniforms.coverW = { value: cover ? COVER_W : 1 };
    sh.vertexShader = 'attribute float strandPor;\nvarying float vPor;\nattribute float strandSleek;\nvarying float vSleek;\nattribute vec3 strandT;\nattribute float strandSide;\nattribute float strandW;\nuniform float pxWorld;\nuniform float coverIn;\nuniform float coverW;\nuniform float uOit;\nuniform float oitFlat;\nvarying float vTpx;\nuniform highp sampler3D tVol;\nuniform vec3 volMin;\nuniform vec3 volSize;\nuniform float volVox;\nuniform float oitTauK;\nvarying float vOitT;\nuniform float oitLodPx;\nvarying float vTe;\n' +
      'attribute float strandNC;\nvarying float vNC;\nattribute vec2 strandOcc;\nvarying vec3 vStrandT;\nvarying vec2 vStrandOcc;\nattribute vec4 strandLight;\nvarying vec4 vLight;\nvarying float vSide;\nattribute float strandArc;\nvarying float vArc;\nattribute float strandTier;\nvarying float vTier;\nvarying float vTip;\nattribute float strandIso;\nvarying float vIso;\nvarying float vThin;\n' +
      sh.vertexShader.replace('#include <project_vertex>', [
        'vec4 mvPosition = modelViewMatrix * vec4( transformed - ( coverIn + floor( strandTier + 0.01 ) * ' + (MID_IN * HH / HEAD_MM).toFixed(5) + ' ) * normal, 1.0 );',
        'vec3 tv = normalize( ( modelViewMatrix * vec4( strandT, 0.0 ) ).xyz );',
        'vStrandT = tv; vStrandOcc = strandOcc; vLight = strandLight; vSide = strandSide; vArc = strandArc; vTier = floor( strandTier + 0.01 ); vTip = fract( strandTier + 0.01 ) / 0.45;',
        // (a ribbon that runs toward the camera has no side to face it with: its side vector flips from vertex to vertex
        // and the ribbon knots into black facets. It narrows to a hair's width there instead.)
        'vec3 sdc = cross( tv, normalize( -mvPosition.xyz ) ); float sdl = length( sdc );',
        'vec3 sd = sdc / max( sdl, 1e-4 );',
        // (look.sleek_flat: hair combed flat on the head lies in the head's surface, so its ribbon is turned to lie
        // there, across the strand and square to the head's normal, not to face the camera. Facing the camera, a
        // strand running back over the crown narrows to a point where it heads away from the eye (END_ON), and from
        // the front the combed top read as a brush of pointed bristles: John, 2026-12-01, "everything is wrong".)
        'float skf = ' + (look.sleek_flat || 0).toFixed(3) + ' * strandSleek * oitFlat;',
        'if ( skf > 0.001 ) { vec3 sdn = cross( tv, normalize( transformedNormal ) ); sdn /= max( length( sdn ), 1e-4 );',
        '  sd = normalize( mix( sd * ( dot( sd, sdn ) < 0.0 ? -1.0 : 1.0 ), sdn, skf ) ); sdl = mix( sdl, 1.0, skf ); }',
        'float wTrue = strandW * coverW * smoothstep( 0.0, ' + END_ON.toFixed(2) + ', sdl ), wPx = -mvPosition.z * pxWorld;',
        'vPor = strandPor; vSleek = strandSleek; vNC = strandNC; vIso = strandIso; vThin = clamp( wTrue / wPx, 0.0, 1.0 ); vTpx = wTrue / wPx; vTe = max( vTpx, oitLodPx );',
        'mvPosition.xyz += sd * ( 0.5 * ( uOit > 0.5 && coverIn == 0.0 ? ( vTe + 1.0 ) * wPx : max( wTrue, wPx ) ) * strandSide );',
        'gl_Position = projectionMatrix * mvPosition;',
        // (the light left between this point and the eye: the density volume marched toward the eye in the hair's own space)
        'vOitT = 1.0;',
        'if ( uOit > 0.5 ) { mat4 oInv = inverse( modelMatrix ); vec3 oP = transformed, oE = ( oInv * vec4( cameraPosition, 1.0 ) ).xyz, oDir = normalize( oE - oP );',
        '  float oTau = 0.0, oS = 0.0, oDs = volVox;',
        '  for ( int i = 0; i < ' + OIT_STEPS + '; i ++ ) { vec3 oQ = ( oP + oDir * ( oS + 0.5 * oDs ) - volMin ) / volSize;',
        '    if ( all( greaterThan( oQ, vec3( 0.0 ) ) ) && all( lessThan( oQ, vec3( 1.0 ) ) ) ) oTau += texture( tVol, oQ ).r * oDs;',
        '    oS += oDs; oDs *= ' + OIT_GROW.toFixed(3) + '; }',
        '  vOitT = exp( -oitTauK * oTau ); }'].join('\n'));
    const f = x => x.toFixed(3);
    const dith = (keep, rnd) => '\t  if ( uOit < 0.5 ) { if ( ' + keep + ' < ' + rnd + ' ) discard; } else { float oK = clamp( ' + keep + ', 0.0, 1.0 ); oA *= oK; oAL *= oK; }\n';
    sh.fragmentShader = 'varying float vPor;\nvarying float vSleek;\nvarying float vNC;\nvarying vec3 vStrandT;\nvarying vec2 vStrandOcc;\nvarying vec4 vLight;\nvarying float vSide;\nvarying float vArc;\nvarying float vTier;\nvarying float vTip;\nvarying float vIso;\nvarying float vThin;\nvarying float vTpx;\nuniform float uOit;\nuniform sampler2D tOp;\nuniform vec2 oitRes;\nuniform float oitNear;\nuniform float oitFar;\nvarying float vOitT;\nvarying float vTe;\nuniform float oitHairs;\nuniform float oitLodMix;\nfloat oAL = 1.0;\nlayout( location = 1 ) out highp vec4 oitSum;\nuniform float oitTM;\nuniform float oitSolid;\nfloat oS2 = 0.0;\n#ifndef TONE_MAPPING\n' + THREE.ShaderChunk.tonemapping_pars_fragment + '\n#endif\nfloat oA = 1.0;\n' + sh.fragmentShader
      // each light by the hair's own transmittance toward it (the lights in the scene's order: key, rim, fill; the key
      // casts the only shadow, so it stays first), the ambient by the hair's averaged transmittance
      .replace('#include <lights_fragment_begin>', THREE.ShaderChunk.lights_fragment_begin.replace('getDirectionalLightInfo( directionalLight, directLight );',
        'getDirectionalLightInfo( directionalLight, directLight ); directLight.color *= max( vLight[ i ], ' + LIGHT_FLOOR.toFixed(3) + ' );'))
      .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\n\t{ float sAmb = max( vLight.w, ' + SC_DF.toFixed(3) + ' * pow( max( vLight.w, 0.004 ), ' + SC_EXP.toFixed(3) + ' ) ); reflectedLight.indirectDiffuse *= sAmb; reflectedLight.indirectSpecular *= sAmb; }' +
        (cover ? ' reflectedLight.directSpecular *= 0.0; reflectedLight.indirectSpecular *= 0.0;' : ''))     // (no sheen of its own on the coverage layer: at grazing angles it showed as grey patches on the tail)
      .replace('#include <color_fragment>', '#include <color_fragment>\n\tdiffuseColor.rgb *= ' + LK.strand_light.toFixed(3) + ';\n' +
        // (under the coverage renderer each random keep-or-drop below becomes the alpha it stood for, and the strand's
        // own alpha is its true width's overlap with the pixel: x the pixel's centre across the ribbon, t the width.
        // What varies across the hair (the fuzz's fall-off, the highlight's edge) is averaged over the part of the hair
        // inside the pixel, as the one-pixel ribbon's random samples averaged it over the whole width: oS2, the mean
        // of side^2 there. Taken at the hair's centre alone, every hair was 1.5x as opaque (fuzz 0.9 against its mean
        // 0.6) and its highlight unfaded, and the tail read pale: 128,93,75 against 102,67,51.)
        '\t{ oS2 = vSide * vSide;\n' +
        (cover ? '' : '\t  float oX = vSide * 0.5 * ( vTe + 1.0 ), oT = 0.5 * vTe;\n\t  if ( uOit > 0.5 ) { float oLo = max( oX - 0.5, -oT ), oHi = min( oX + 0.5, oT ); oAL = clamp( oHi - oLo, 0.0, 1.0 );\n' +
          '\t    oA = clamp( min( oX + 0.5, 0.5 * vTpx ) - max( oX - 0.5, -0.5 * vTpx ), 0.0, 1.0 );\n' +
          '\t    float oP = vTpx / max( vTe, 1e-5 ); oAL *= clamp( ( oP - fract( vStrandOcc.y * 7.137 + 0.618 ) ) / max( ' + OIT_LOD_SOFT.toFixed(3) + ' * oP, 1e-4 ) + 0.5, 0.0, 1.0 );\n' +
          '\t    float a = clamp( oLo / max( oT, 1e-5 ), -1.0, 1.0 ), b = clamp( oHi / max( oT, 1e-5 ), -1.0, 1.0 ); oS2 = b - a > 1e-4 ? ( b * b * b - a * a * a ) / ( 3.0 * ( b - a ) ) : a * a; }\n') +
        '\t  float fz = ' + FUZZ_A.toFixed(3) + ' * ( 1.0 - oS2 );\n' +
        '\t  float hn = fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) + vStrandOcc.y );\n' +
        (cover ? '\t  diffuseColor.rgb *= ' + COVER_DARK.toFixed(3) + ';\n\t  if ( vNC > 0.5 ) discard;\n' + dith('min( 1.6 * ( 1.0 - vSide * vSide ), 1.0 - smoothstep( ' + COVER_END.toFixed(3) + ', 0.98, vTip ) ) * ( 1.0 - smoothstep( 0.15, 0.6, vIso ) )', 'hn') + ' }' :
          '\t  diffuseColor.rgb *= 1.0 + ' + LOOSE_LIFT.toFixed(3) + ' * vIso * ( 1.0 - ' + (look.sleek_iso || 0).toFixed(3) + ' * vSleek );\n' + dith('( vTier < 0.5 ? mix( fz, 1.0, ' + (look.sleek_solid || 0).toFixed(3) + ' * vSleek ) : 1.0 )', 'hn') +
          (look.subpixel ? (A2C ? '\t}' : STRAND_LOD ? '\t  if ( oitSolid > 0.5 && oitSolid < 1.5 ) oA = 1.0;\n\t  if ( uOit < 0.5 && ( oitSolid < 0.5 || oitSolid > 1.5 ) && max( vThin, ' + SUBPX_MIN.toFixed(3) + ' ) < fract( vStrandOcc.y * 7.137 + 0.618 ) + ( hn - 0.5 ) * ' + STRAND_LOD_SOFT.toFixed(3) + ' ) discard; }'
              : '\t  if ( uOit < 0.5 && max( vThin, ' + SUBPX_MIN.toFixed(3) + ' ) < fract( hn + 0.618 ) ) discard; }')
            : dith('mix( 1.0, max( vThin, ' + LOOSE_MIN.toFixed(3) + ' ), vIso )', 'fract( hn + 0.618 )') + ' }')))
      // (look.view_side: hair seen from its inner side, the back hair behind the neck seen from the front, has an
      // "out" that faces away from the viewer and every lamp and came out black. A fibre has no inner side (Kajiya &
      // Kay 1989): its normal is mirrored toward the viewer, and the baked light still darkens it.)
      // (look.sleek_rough: the standard white gloss off a ribbon seen along the dome, from straight in front, lit the
      // far end of every combed strand pale grey, the bristles' tips, CHECKED 2026-12-01 by drawing with roughness 1.
      // Hair's gloss is the two tinted highlights below, so the combed strands take no white one.)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\n\troughnessFactor = mix( roughnessFactor, 1.0, ' + (look.sleek_rough || 0).toFixed(3) + ' * vSleek );')
      .replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n\tnormal = normalize( vNormal );' +
        (look.view_side ? ' { vec3 vv = normalize( vViewPosition ); normal = normalize( normal - 2.0 * min( 0.0, dot( normal, vv ) ) * vv ); }' : ''))
      // the two highlights, per directional light, on top of the standard shading and under the same baked AO
      .replace('#include <opaque_fragment>', [
        '#if NUM_DIR_LIGHTS > 0',
        '{ vec3 sT = normalize( vStrandT ), sV = normalize( vViewPosition ), sAcc = vec3( 0.0 ), sSc = vec3( 0.0 ), sKK = vec3( 0.0 ), sScS = vec3( 0.0 ), sGl = vec3( 0.0 );',
        '  vec3 t1 = normalize( sT + ' + f(SPEC1_SHIFT) + ' * normal );',
        '  vec3 t2 = normalize( sT + ( ' + f(SPEC2_SHIFT) + ' + ' + f(SPEC_JITTER) + ' * ( vStrandOcc.y - 0.5 ) ) * normal );',
        // (the primary half-way to the hair's hue: pure light colour on single strands read as grey hairs. STYLE: Scheuermann's is untinted)
        '  vec3 sWarm = mix( vec3( 1.0 ), ' + hueGLSL + ', ' + spec1Hue.toFixed(3) + ' );',
        '  float gPh = 6.2832 * ( vArc / ( ' + f(GLINT_MM) + ' * ( 0.6 + 0.8 * vStrandOcc.y ) ) + 17.0 * vStrandOcc.y );',
        '  float gOn = smoothstep( ' + f(1 - 2 * GLINT_DUTY) + ', 1.0, 0.6 * sin( gPh ) + 0.4 * sin( 2.7 * gPh + 40.0 * vStrandOcc.y ) ) * ( 1.0 - ' + (look.sleek_glint || 0).toFixed(3) + ' * vSleek );',
        '  float sNv = ' + (look.subpixel && LOD_SPREAD ? '( 1.0 - step( 0.5, uOit ) ) * ( 1.0 / max( vThin, ' + SUBPX_MIN.toFixed(3) + ' ) - 1.0 ) * ' + LOD_SIGMA2.toFixed(5) : '0.0') + ';',
        '  float sE1 = 1.0 / ( ' + (1 / SPEC1_EXP).toFixed(5) + ' + sNv ), sE2 = 1.0 / ( ' + (1 / SPEC2_EXP).toFixed(5) + ' + sNv );',
        '  float sQ1 = sqrt( sE1 / ' + f(SPEC1_EXP) + ' ), sQ2 = sqrt( sE2 / ' + f(SPEC2_EXP) + ' );',
        '  for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {',
        '    vec3 sL = directionalLights[ i ].direction, sH = normalize( sL + sV );',
        '    float d1 = dot( t1, sH ), d2 = dot( t2, sH );',
        '    float s1 = sQ1 * smoothstep( -1.0, 0.0, d1 ) * pow( sqrt( max( 0.0, 1.0 - d1 * d1 ) ), sE1 );',
        '    float s2 = sQ2 * smoothstep( -1.0, 0.0, d2 ) * pow( sqrt( max( 0.0, 1.0 - d2 * d2 ) ), sE2 );',
        '    float dg = dot( sT, sH ), sg = pow( max( 0.0, 1.0 - dg * dg ), ' + f(GLINT_EXP / 2) + ' );',
        '    float wrap = max( 0.0, 0.75 * dot( normal, sL ) + 0.25 );',
        '    sAcc += directionalLights[ i ].color * max( vLight[ i ], ' + f(0.5 * LIGHT_FLOOR) + ' ) * wrap * ( ' + f(LK.spec1) + ' * ( 1.0 - ' + f(look.por_spec || 0) + ' * vPor ) * s1 * sWarm + ' + f(LK.spec2) + ' * s2 * ( 0.4 + 1.2 * vStrandOcc.y ) * diffuseColor.rgb + ' + f(LK.glint) + ' * gOn * sg * vLight[ i ] * ' + glintCol + ' );',
        // forward-scattered light on the part the direct light does not reach: lit along the strand (Kajiya-Kay
        // sin(T, L)), wrapped wide round the head instead of cut off at the surface normal (Karis's wrapped Lambert)
        '    float sTf = ' + f(SC_DF) + ' * pow( max( vLight[ i ], 0.004 ), ' + f(SC_EXP) + ' ) * ( 1.0 - vLight[ i ] );',
        '    sGl += directionalLights[ i ].color * vLight[ i ] * ( ' + f(GLOW_BACK) + ' * wrap * smoothstep( -1.0, 0.0, d2 ) * pow( sqrt( max( 0.0, 1.0 - d2 * d2 ) ), ' + f(GLOW_BACK_EXP) + ' ) + ' + f(GLOW_TT) + ' * pow( max( 0.0, -dot( sV, sL ) ), ' + f(GLOW_TT_EXP) + ' ) * sqrt( max( 0.0, 1.0 - dot( sT, sL ) * dot( sT, sL ) ) ) );',
        '    float sLT = dot( sT, sL ), sSin = sqrt( max( 0.0, 1.0 - sLT * sLT ) ), sNL = dot( normal, sL );',
        '    sSc += directionalLights[ i ].color * sTf * ( 0.5 + 0.5 * sNL ) * sSin;',
        // and its highlight: the secondary lobe, spread wider by every hair the light has passed
        '    float sES = 1.0 / ( ' + f(1 / SPEC2_EXP) + ' + sNv + ' + f(SC_BF2) + ' * ( -log( max( vLight[ i ], 0.004 ) ) / 0.6 ) );',
        '    sScS += directionalLights[ i ].color * sTf * ( 0.5 + 0.5 * sNL ) * smoothstep( -1.0, 0.0, d2 ) * pow( sqrt( max( 0.0, 1.0 - d2 * d2 ) ), sES );',
        // the fibre's own diffuse where it exceeds the surface's Lambert term, under the same transmittance
        '    sKK += directionalLights[ i ].color * max( vLight[ i ], ' + f(LIGHT_FLOOR) + ' ) * max( 0.0, sSin * clamp( ( sNL + ' + f(KK_WRAP) + ' ) / ' + f(1 + KK_WRAP) + ', 0.0, 1.0 ) - clamp( sNL, 0.0, 1.0 ) );',
        '  }',
        '' + (cover ? '' : '  outgoingLight += ( 1.0 - vTier ) * sGl * mix( diffuseColor.rgb / max( max( diffuseColor.r, max( diffuseColor.g, diffuseColor.b ) ), 0.001 ), vec3( 1.0, 0.97, 0.92 ), ' + f(GLOW_WHITE) + ' ) * vStrandOcc.x;'),
        '  outgoingLight += ( ' + f(LK.kk_gain) + ' * RECIPROCAL_PI * sKK + ' + f(SC_SPEC) + ' * ( 0.4 + 1.2 * vStrandOcc.y ) * sScS ) * diffuseColor.rgb * vStrandOcc.x;',
        '  outgoingLight += ' + f(LK.scatter) + ' * RECIPROCAL_PI * sSc * diffuseColor.rgb * pow( diffuseColor.rgb / max( max( diffuseColor.r, max( diffuseColor.g, diffuseColor.b ) ), 0.001 ), vec3( ' + f(SC_SAT) + ' ) ) * mix( 1.0, vStrandOcc.x, 0.5 );',
        '  sAcc *= ( 1.0 - ' + f(SPEC_EDGE) + ' * oS2 ) / ( 1.0 + ' + f(SPEC_SOFT) + ' * dot( sAcc, vec3( 0.2126, 0.7152, 0.0722 ) ) );',
        '  outgoingLight += ' + (cover ? COVER_SPEC.toFixed(3) + ' * ' : '') + 'mix( 1.0, ' + MID_SPEC.toFixed(3) + ', vTier ) * mix( 1.0, ' + LOOSE_SPEC.toFixed(3) + ', vIso ) * sAcc * vStrandOcc.x * vStrandOcc.x; }',
        '#endif',
        '#include <opaque_fragment>'].join('\n') +
        // the coverage renderer's one pass over the strands, into two targets under one blend (colour added, alpha
        // multiplied down): 0 takes colour x weight and, in alpha, what shows through (the product of 1 - a); 1 takes
        // the weight. What lies behind the head and body is dropped.
        '\n\toitSum = vec4( 0.0 );\n\tif ( oitSolid > 1.5 && uOit < 0.5 ) gl_FragColor = vec4( 0.0, 1.0, 0.0, 1.0 );\n' +
        '\n\t{ vec2 oUv = gl_FragCoord.xy / oitRes; float oZ = vViewPosition.z;\n' +
        '\t  if ( uOit > 0.5 ) { if ( oZ > -perspectiveDepthToViewZ( texture2D( tOp, oUv ).r, oitNear, oitFar ) + 0.002 ) discard;\n' +
        '\t    gl_FragColor.rgb = oitTM < 0.5 ? gl_FragColor.rgb : oitTM < 1.5 ? ACESFilmicToneMapping( gl_FragColor.rgb ) : oitTM < 2.5 ? AgXToneMapping( gl_FragColor.rgb ) : gl_FragColor.rgb;\n' +
        '\t    oA = 1.0 - pow( 1.0 - min( oA, 0.999 ), oitHairs ); float oW = mix( oA, oAL, oitLodMix ) * max( vOitT, 1e-4 ); gl_FragColor = vec4( gl_FragColor.rgb * oW, oA ); oitSum = vec4( oW, oW, oW, oA ); } }' + (A2C && look.subpixel && !cover ? '\n\t{ float hnA = fract( fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) + vStrandOcc.y ) + 0.618 );' +
          '\n\t  gl_FragColor.a = clamp( max( vThin, ' + SUBPX_MIN.toFixed(3) + ' ) + ( hnA - 0.5 ) / ' + A2C_SAMPLES.toFixed(1) + ', 0.0, 1.0 ); }' : ''));
  };
  // the tie, on the field's own tie point: a leather thong wound three times round the gathered hair (as the
  // creator's ponytail has it, which stands where that style's sculpted tail leaves the head, not this groom's)
  if (asset.tie) {
    const c = toPage(new Float32Array(asset.tie.c), 1), t = toPage(new Float32Array(asset.tie.t), 1 / HH);
    const ax = new THREE.Vector3(t[0], t[1], t[2]).normalize(), R = asset.tie.r * HH;
    // fitted to the hair it holds (tie.fit 'hair'): the thong's inner face lies on the hair, its thickness fixed (THONG_MM)
    const tube = asset.tie.fit ? 0.5 * THONG_MM * HH / HEAD_MM : R * 0.11, major = asset.tie.fit ? R + 0.7 * tube : R * 1.04, pitch = asset.tie.fit ? 2.1 * tube : R * 0.2;
    const leather = new THREE.MeshStandardMaterial({ color: 0x5c3d2b, roughness: 0.7, envMapIntensity: 0.4 });
    parts.tie = new THREE.Group(); parts.tie.name = 'groom-tie';
    for (let w = -1; w <= 1; w++) {
      const m = new THREE.Mesh(new THREE.TorusGeometry(major, tube, 10, 40), leather);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), ax);
      m.position.set(c[0] + ax.x * w * pitch, c[1] + ax.y * w * pitch, c[2] + ax.z * w * pitch); m.castShadow = true;
      parts.tie.add(m);
    }
    group.add(parts.tie);
  }
  if (A2C && look.subpixel) {
    // the alpha written for the coverage mask also lands in the canvas's own alpha, and the page composites the canvas
    // over its background: colour replaces what is under it as an opaque draw would, alpha adds to it (over skin 1)
    strandMat.alphaToCoverage = true; strandMat.blending = THREE.CustomBlending; strandMat.blendEquation = THREE.AddEquation;
    strandMat.blendSrc = THREE.OneFactor; strandMat.blendDst = THREE.ZeroFactor;
    strandMat.blendSrcAlpha = THREE.OneFactor; strandMat.blendDstAlpha = THREE.OneFactor;
  }
  strandMat.onBeforeCompile = compile(false); strandMat.customProgramCacheKey = () => 'strand' + JSON.stringify(look);
  const coverMat = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 1, metalness: 0, envMapIntensity: 0 });
  coverMat.color = strandMat.color; coverMat.onBeforeCompile = compile(true); coverMat.customProgramCacheKey = () => 'strand-cover' + JSON.stringify(look);
  // look.shell_hair: the shell (the raised cap) drawn with the strands' own shader. Painted as a plain matt surface in
  // a fixed share of the hair's tone, it matched the strands from one side only: a fibre is lit across, not along
  // (Kajiya & Kay 1989), so from the front, where the combed hair runs away from the eye and the lamp, the strands
  // were darker than the shell and stood on it as dark dashes; from above they were lighter than it (false colour,
  // 2026-12-01: the dashes were the strands at their true tone, not a shadow, a layer or a normal). So the shell is
  // hair: its tangent runs to the tie, and its tone, baked light and occlusion are the mean of the combed top
  // strands within reach (cells of SHELL_CELL_MM), so it darkens and catches the gloss with them from every side.
  let shellMat = null;
  if (look.shell_hair && asset.cap.flow && asset.tie) {
    const SHELL_CELL_MM = 5, cs = SHELL_CELL_MM * HH / HEAD_MM, cells = new Map(), ck = (x, y, z) => (Math.floor(x / cs) + 512) * 1048576 + (Math.floor(y / cs) + 512) * 1024 + Math.floor(z / cs) + 512;
    for (let q = 0; q < np; q += 2) { const v = 2 * q; if (sleekA[v] < 0.5 || tierA[v] >= 1) continue;
      const key = ck(pos[3 * v], pos[3 * v + 1], pos[3 * v + 2]); let c = cells.get(key); if (!c) cells.set(key, c = new Float32Array(7));
      c[0]++; c[1] += vc[3 * v]; c[2] += occ[2 * v]; for (let j = 0; j < 4; j++) c[3 + j] += lit[4 * v + j]; }
    const cp = cg.getAttribute('position'), cn = cg.getAttribute('normal'), ca = cg.getAttribute('color'), nV = cp.count, tc = toPage(new Float32Array(asset.tie.c), 1);
    const T = new Float32Array(nV * 3), N = new Float32Array(nV * 3), C = new Float32Array(nV * 4), O = new Float32Array(nV * 2), Lt = new Float32Array(nV * 4), one = new Float32Array(nV).fill(1), zero = new Float32Array(nV);
    for (let v = 0; v < nV; v++) {
      const x = cp.getX(v), y = cp.getY(v), z = cp.getZ(v), a = new Float32Array(7);
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k2 = -1; k2 <= 1; k2++) { const c = cells.get(ck(x + i * cs, y + j * cs, z + k2 * cs)); if (c) for (let m = 0; m < 7; m++) a[m] += c[m]; }
      const n = a[0] || 1, has = a[0] > 0;
      let nx = cn.getX(v), ny = cn.getY(v), nz = cn.getZ(v), tx = tc[0] - x, ty = tc[1] - y, tz = tc[2] - z;
      const d = tx * nx + ty * ny + tz * nz; tx -= d * nx; ty -= d * ny; tz -= d * nz; const tl = Math.hypot(tx, ty, tz) || 1;
      T[3 * v] = tx / tl; T[3 * v + 1] = ty / tl; T[3 * v + 2] = tz / tl; N[3 * v] = nx; N[3 * v + 1] = ny; N[3 * v + 2] = nz;
      const sh = has ? a[1] / n : 0.8; C[4 * v] = C[4 * v + 1] = C[4 * v + 2] = sh; C[4 * v + 3] = ca ? ca.getW(v) : 1;
      O[2 * v] = has ? a[2] / n : 1; O[2 * v + 1] = 0.5; for (let j = 0; j < 4; j++) Lt[4 * v + j] = has ? a[3 + j] / n : 1;
    }
    cg.setAttribute('normal', new THREE.BufferAttribute(N, 3)); cg.setAttribute('strandT', new THREE.BufferAttribute(T, 3)); cg.setAttribute('color', new THREE.BufferAttribute(C, 4));
    cg.setAttribute('strandOcc', new THREE.BufferAttribute(O, 2)); cg.setAttribute('strandLight', new THREE.BufferAttribute(Lt, 4));
    cg.setAttribute('strandSide', new THREE.BufferAttribute(zero, 1)); cg.setAttribute('strandW', new THREE.BufferAttribute(zero, 1)); cg.setAttribute('strandIso', new THREE.BufferAttribute(zero, 1)); cg.setAttribute('strandNC', new THREE.BufferAttribute(zero, 1));
    cg.setAttribute('strandArc', new THREE.BufferAttribute(one.map(() => 100), 1)); cg.setAttribute('strandTier', new THREE.BufferAttribute(one.map(() => 0.2), 1)); cg.setAttribute('strandSleek', new THREE.BufferAttribute(one, 1));
    // (round 25 drew the shell with the strands' whole shader: the scattered-light terms, made for thin fibres with
    // light between them, summed on a closed surface into a dark saturated red helmet, 0.79 saturation against the
    // tail's 0.66, MEASURED on the renders; John: "it made it worse". So the base layer is shaded as polygon hair is,
    // Scheuermann 2004 "Practical Real-Time Hair Rendering and Shading": the hair's colour times a stretched-noise
    // texture along the flow, a softened diffuse saturate(lerp(0.25, 1, N.L)) (Kajiya-Kay's diffuse is too bright
    // without self-shadowing), per-vertex occlusion, and two Kajiya-Kay highlights on tangents shifted along the
    // normal, the primary toward the tip in the light's colour, the secondary toward the root in the hair's colour
    // and broken by noise (Marschner et al. 2003's observations). No white gloss of its own: roughness 1, as Epic's
    // Photorealistic Character sets the painted scalp. look.shell_shade, shell_wrap, shell_spec1, shell_spec2,
    // shell_ao: STYLE amounts, set against the tail's colour in the same render.)
    const g = x => Number(x).toFixed(3), LS = Object.assign({ shell_shade: 0.8, shell_wrap: 0.25, shell_spec1: 0.06, shell_spec2: 0.2, shell_ao: 0.5, shell_pale: 0, cap_streak: 0.22, cap_streak_n: 520, cap_band: 0.12, cap_band_n: 40 }, look);
    for (let v = 0; v < nV; v++) { const ao = 1 - LS.shell_ao * (1 - Math.min(1, Lt[4 * v + 3])); C[4 * v] = C[4 * v + 1] = C[4 * v + 2] = ao; }
    // (the highlights fade out toward the hairline, over look.shell_spec_root_mm: Epic's Photorealistic Character
    // lowers the hair's specularity toward the scalp with a depth texture. At full strength there, seen from above,
    // the highlight lay as a pale band right behind the hairline and read as bare scalp, round 26.)
    { const ci = cg.getIndex().array, eCount = new Map(), ek = (a, b) => a < b ? a * nV + b : b * nV + a, R = new Float32Array(nV), over = (LS.shell_spec_root_mm || 30) * HH / HEAD_MM;
      for (let t = 0; t < ci.length; t += 3) for (let k = 0; k < 3; k++) { const e = ek(ci[t + k], ci[t + (k + 1) % 3]); eCount.set(e, (eCount.get(e) || 0) + 1); }
      const edge = new Set(); eCount.forEach((n, e) => { if (n === 1) { edge.add(Math.floor(e / nV)); edge.add(e % nV); } }); const eb = [...edge];
      for (let v = 0; v < nV; v++) { let d2 = Infinity; const x = cp.getX(v), y = cp.getY(v), z = cp.getZ(v);
        for (const b of eb) { const dx = cp.getX(b) - x, dy = cp.getY(b) - y, dz = cp.getZ(b) - z; d2 = Math.min(d2, dx * dx + dy * dy + dz * dz); }
        R[v] = sstep(Math.sqrt(d2) / over); }
      cg.setAttribute('shellRoot', new THREE.BufferAttribute(R, 1)); }
    shellMat = new THREE.MeshStandardMaterial({ color: capCol.clone().multiplyScalar(LS.shell_shade), vertexColors: true, transparent: true, roughness: 1, metalness: 0, envMapIntensity: 0 });
    shellMat.onBeforeCompile = sh => {
      sh.vertexShader = 'attribute vec2 capFlow;\nvarying vec2 vCapFlow;\nattribute vec3 strandT;\nvarying vec3 vShT;\nattribute float shellRoot;\nvarying float vShRoot;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n\tvShRoot = shellRoot; vCapFlow = capFlow; vShT = normalize( ( modelViewMatrix * vec4( strandT, 0.0 ) ).xyz );');
      sh.fragmentShader = 'varying vec2 vCapFlow;\nvarying vec3 vShT;\nvarying float vShRoot;\nfloat capN( float x ) { float i = floor( x ), f = fract( x ); f = f * f * ( 3.0 - 2.0 * f ); return mix( fract( sin( i * 127.1 ) * 43758.5453 ), fract( sin( ( i + 1.0 ) * 127.1 ) * 43758.5453 ), f ); }\nfloat shN1; float shN2;\n' +
        sh.fragmentShader.replace('#include <color_fragment>', '#include <color_fragment>\n\t{ float cu = atan( vCapFlow.y, vCapFlow.x ) / 6.2832 + 0.5;\n' +
          '\t  shN1 = capN( cu * ' + g(LS.cap_streak_n) + ' ); shN2 = capN( cu * ' + g(LS.cap_band_n) + ' + 7.3 );\n' +
          '\t  diffuseColor.rgb *= 1.0 + ' + g(LS.cap_streak) + ' * ( 2.0 * shN1 - 1.0 ) + ' + g(LS.cap_band) + ' * ( 2.0 * shN2 - 1.0 );\n' +
          '\t  diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 1.5 * dot( diffuseColor.rgb, vec3( 0.3, 0.6, 0.1 ) ) ), ' + g(LS.shell_pale) + ' ); }')
        .replace('#include <opaque_fragment>', [
          '{ vec3 hT = normalize( vShT ), hV = normalize( vViewPosition ), hAcc = vec3( 0.0 );',
          '  vec3 t1 = normalize( hT + ' + g(SPEC1_SHIFT) + ' * normal ), t2 = normalize( hT + ( ' + g(SPEC2_SHIFT) + ' + 0.25 * ( shN1 - 0.5 ) + 0.15 * ( shN2 - 0.5 ) ) * normal );',
          '  #if NUM_DIR_LIGHTS > 0',
          '  for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {',
          '    vec3 hL = directionalLights[ i ].direction, hH = normalize( hL + hV ); float nl = dot( normal, hL );',
          '    float d1 = dot( t1, hH ), d2 = dot( t2, hH );',
          '    float s1 = smoothstep( -1.0, 0.0, d1 ) * pow( sqrt( max( 0.0, 1.0 - d1 * d1 ) ), ' + g(SPEC1_EXP) + ' );',
          '    float s2 = smoothstep( -1.0, 0.0, d2 ) * pow( sqrt( max( 0.0, 1.0 - d2 * d2 ) ), ' + g(SPEC2_EXP) + ' );',
          '    float wr = clamp( mix( ' + g(LS.shell_wrap) + ', 1.0, nl ), 0.0, 1.0 );',
          '    hAcc += directionalLights[ i ].color * ( RECIPROCAL_PI * diffuseColor.rgb * ( wr - clamp( nl, 0.0, 1.0 ) ) + wr * vColor.r * vShRoot * ( ' + g(LS.shell_spec1) + ' * s1 + ' + g(LS.shell_spec2) + ' * s2 * ( 0.4 + 1.2 * shN1 ) * diffuseColor.rgb / max( max( diffuseColor.r, diffuseColor.g ), 0.001 ) ) );',
          '  }',
          '  #endif',
          '  outgoingLight += hAcc; }',
          '#include <opaque_fragment>'].join('\n'));
    };
    shellMat.customProgramCacheKey = () => 'hair-shell' + JSON.stringify(look);
    parts.cap.material = shellMat;
  }
  const cover = new THREE.Mesh(sg, coverMat); cover.frustumCulled = false; cover.name = 'groom-coverage';
  parts.strands = new THREE.Mesh(sg, strandMat); parts.strands.add(cover); parts.strands.frustumCulled = false; parts.strands.castShadow = false;
  // look.cast_shadow: the hair's shadow on the skin. Without it the skin beside and under the hair is as bright as the
  // open face, and the hair reads as lying in the face's own plane, cutting it (John, 2026-11-28): what sets hair off
  // the face is its shadow on it (Yuksel & Keyser 2008 on hair shadows giving the hair its depth; the creator's own
  // hair casts one). The ribbons have no width until the vertex shader gives it, so the shadow pass widens them the
  // same way, toward the lamp. The hair does not take this shadow itself: its own is the baked light.
  if (look.cast_shadow) {
    const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide });
    dm.onBeforeCompile = sh => {
      sh.vertexShader = 'attribute vec3 strandT;\nattribute float strandSide;\nattribute float strandW;\n' +
        sh.vertexShader.replace('#include <project_vertex>', [
          'vec4 mvPosition = modelViewMatrix * vec4( transformed, 1.0 );',
          'vec3 tv = normalize( ( modelViewMatrix * vec4( strandT, 0.0 ) ).xyz );',
          'vec3 sdc = cross( tv, vec3( 0.0, 0.0, 1.0 ) ); vec3 sd = sdc / max( length( sdc ), 1e-4 );',
          'mvPosition.xyz += sd * ( 0.5 * strandW * ' + (look.shadow_width || 1).toFixed(2) + ' * strandSide );',
          'gl_Position = projectionMatrix * mvPosition;'].join('\n'));
    };
    dm.customProgramCacheKey = () => 'strand-depth' + JSON.stringify(look);
    parts.strands.customDepthMaterial = dm; parts.strands.castShadow = true;
  }
  group.add(parts.strands);
  const segs = idx.length / 6;
  const oit = !!(OIT && look.subpixel);
  return { group, parts, partSkin, oit, vol, cardMat, capMat: shellMat || capMat, capShade: shellMat ? (look.shell_shade || 0.8) : capShade, strandMat, segs, tone, dyed: !!sCol };
}

// The body the groom was draped on (creator_asset.py --body: the character's sections, as the groom's colliders read
// them, groom.py character_body): each section a superellipse (|x/w|^p + |y/d|^p = 1, its front and back depths apart)
// round x 0, y CY, the sections joined by the same smoothstep the colliders use. Shown so the hair that lies on her
// shoulders and cape reads as lying on them, not as splaying into the air.
const BODY_ROWS = 8, BODY_SEG = 64;
const DRAPE_VIEW = { az: 35, el: 10, dist: 62, ty: -0.25 };   // STYLE: 3/4 from a little above, shoulders to mid-back
const BODY_COLOUR = 0x4d4a47;                     // STYLE: a neutral cloth grey, clear of every hair tone in hue and value
function buildBody(body) {
  const S = body.sections, CY = body.cy, e = 2 / body.p;
  const ring = smooth => {
    const rows = [];
    for (let k = 0; k < S.length - 1; k++) for (let j = 0; j < BODY_ROWS; j++) {
      let t = j / BODY_ROWS; const z = S[k][0] + (S[k + 1][0] - S[k][0]) * t; if (smooth) t = t * t * (3 - 2 * t);
      rows.push([z, ...[1, 2, 3].map(i => S[k][i] + (S[k + 1][i] - S[k][i]) * t)]);
    }
    rows.push(S[S.length - 1]);
    const P = new Float32Array(rows.length * BODY_SEG * 3);
    const sp = v => Math.sign(v) * Math.pow(Math.abs(v), e);
    rows.forEach(([z, w, df, db], r) => {
      for (let i = 0; i < BODY_SEG; i++) {
        const a = i / BODY_SEG * 2 * Math.PI, c = Math.cos(a), s = Math.sin(a), o = (r * BODY_SEG + i) * 3;
        P[o] = w * sp(s); P[o + 1] = CY + (c < 0 ? df : db) * sp(c); P[o + 2] = z;       // (c < 0: the front, -y)
      }
    });
    return [rows.length, P];
  };
  const [nr, P] = ring(true), idx = [];
  for (let r = 0; r < nr - 1; r++) for (let i = 0; i < BODY_SEG; i++) {
    const a = r * BODY_SEG + i, b = r * BODY_SEG + (i + 1) % BODY_SEG;
    idx.push(a, a + BODY_SEG, b, b, a + BODY_SEG, b + BODY_SEG);
  }
  // the shape is the colliders' (smoothstep between sections), the shading a straight blend's: the smoothstep's flat
  // spot at every section lit as a row of terraces
  const lin = new THREE.BufferGeometry();
  lin.setAttribute('position', new THREE.BufferAttribute(toPage(ring(false)[1], 1), 3));
  lin.setIndex(idx); lin.computeVertexNormals();
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(toPage(P, 1), 3));
  g.setIndex(idx); g.setAttribute('normal', lin.getAttribute('normal')); lin.dispose();
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: BODY_COLOUR, roughness: 0.95, metalness: 0, side: THREE.DoubleSide }));
  m.name = 'groom-body-' + body.name; m.receiveShadow = true;
  return m;
}

function start(fc) {
  const assets = {};
  document.querySelectorAll('script[id^="groom-asset-"]').forEach(s => { assets[s.id.slice(12)] = s; });
  const scene = fc.hairMesh.parent, built = {};
  let mode = 'creator';
  const ui = document.createElement('label'); ui.className = 'check'; ui.appendChild(document.createTextNode('Fidelity '));
  const sel = document.createElement('select'); sel.id = 'sel-hair-fidelity'; sel.setAttribute('aria-label', 'Hair fidelity');
  MODES.forEach(([v, t]) => { const o = document.createElement('option'); o.value = v; o.textContent = t; sel.appendChild(o); });
  sel.addEventListener('change', () => { mode = sel.value; });
  ui.appendChild(sel);
  // the shoulders: the body the groom was draped on, on by default with a groom
  const bodyUi = document.createElement('label'); bodyUi.className = 'check';
  const bodyBox = document.createElement('input'); bodyBox.type = 'checkbox'; bodyBox.checked = true; bodyBox.id = 'chk-hair-body';
  bodyUi.appendChild(bodyBox); bodyUi.appendChild(document.createTextNode(' Shoulders (the drape body)'));
  const note = document.createElement('div'); note.style.cssText = 'font-size:11px;opacity:.7;margin:2px 0 6px';
  const place = () => { const h = document.getElementById('sel-hair'); if (h && !ui.isConnected) { h.parentElement.after(ui); ui.after(bodyUi); bodyUi.after(note); } };
  // the creator's hair: the head of hair, its locks, and the sheer brown veils it lays over the scalp between strands
  // (hairVeil: vertex-coloured, custom-blended); a veil left showing under the groom read as a flat red-brown patch
  const isVeil = mat => mat && mat.isMeshBasicMaterial && mat.vertexColors && mat.blending === THREE.CustomBlending;
  const isCreatorHair = m => m.isMesh && (m === fc.hairMesh || m.material === fc.hairCapMat || isVeil(m.material) ||
    (m.material && fc.hairCapMat.map && m.material.map === fc.hairCapMat.map));
  // the creator's own ponytail tie (LEATHER, main.js): it marks that style's sculpted tail, so it goes with it
  const isCreatorTie = m => m.isMesh && m.material && m.material.color && m.material.color.getHex() === 0x5c3d2b && m.material.vertexColors;
  const asset_n = el => (el._n = el._n || JSON.parse(el.textContent).strands.n).toLocaleString();
  function frame() {
    place();
    const el = fc.renderer.domElement;
    PX_WORLD.value = 2 * Math.tan(fc.camera.fov * Math.PI / 360) / Math.max(1, el.clientHeight * (fc.renderer.getPixelRatio ? fc.renderer.getPixelRatio() : 1));   // (a device pixel: at a 2x shot the pixel is half as wide)
    const style = fc.P.hairStyle, have = !!assets[style];
    const lods = have ? (assets[style]._lods = assets[style]._lods ?? JSON.parse(assets[style].dataset.summary || '{}')) : {};
    [...sel.options].forEach(o => { o.disabled = o.value !== 'creator' && (!have || (o.value in LOD_INDEX && !lods[o.value])); });
    if (!have && mode !== 'creator') { mode = 'creator'; sel.value = 'creator'; }
    note.textContent = have ? '' : 'No groom for this style yet (groomed: ' + Object.keys(assets).join(', ') + ')';
    const groom = mode !== 'creator' && fc.P.hair;
    let changed = false;
    const show = (m, v) => { if (m && m.visible !== v) { m.visible = v; changed = true; } };      // (a groom may have no cards yet: strands only)
    scene.children.forEach(m => { if (isCreatorHair(m) || isCreatorTie(m)) show(m, fc.P.hair && !groom); });
    Object.values(built).forEach(b => { if (!(groom && b === built[style])) show(b.group, false); });
    if (groom) {
      let b = built[style];
      if (!b) { const A = JSON.parse(assets[style].textContent);
        b = built[style] = buildStyle(A, fc.P.hairTone, fc.hairCapMat); scene.add(b.group);
        if (A.body) { b.parts.body = buildBody(A.body); b.group.add(b.parts.body); }
        note.textContent = ''; }
      if (b.tone !== fc.P.hairTone) { const c = new THREE.Color(fc.P.hairTone); if (!b.dyed) { b.capMat.color.copy(c).multiplyScalar(b.capShade || SCALP_SHADE); b.strandMat.color.copy(c); } b.tone = fc.P.hairTone; changed = true; }
      if (b.partSkin && !b.partSkin.fixed && b.skin !== fc.P.skinTone && fc.P.skinTone) { b.partSkin.value.set(fc.P.skinTone); b.skin = fc.P.skinTone; changed = true; }
      show(b.group, true);
      show(b.parts.lod0, mode === 'lod0'); show(b.parts.lod1, mode === 'lod1'); show(b.parts.lod2, mode === 'lod2');
      show(b.parts.cap, true); show(b.parts.strands, mode === 'strands');
      if (b.parts.body) show(b.parts.body, bodyBox.checked);
      if (mode in LOD_INDEX) { const a = JSON.parse(assets[style].dataset.summary || '{}'); note.textContent = a[mode] || ''; }
      else note.textContent = b.segs.toLocaleString() + ' segments, ' + asset_n(assets[style]) + ' strands';
    }
    if (changed) fc.controls.dispatchEvent({ type: 'change' });      // (the page draws on demand: ask for a frame)
    requestAnimationFrame(frame);
  }
  // a "Drape" camera: back far enough, and low enough, to see the hair on her shoulders and down her back
  fc.VIEWS.drape = DRAPE_VIEW;
  const seg = document.querySelector('.seg[aria-label="Camera"]');
  if (seg && !seg.querySelector('[data-view="drape"]')) {
    const d = document.createElement('button'); d.type = 'button'; d.dataset.view = 'drape'; d.textContent = 'Drape';
    d.addEventListener('click', () => fc.setView('drape')); seg.appendChild(d);
  }
  window.__hairFidelity = { set: v => { mode = v; sel.value = v; }, get: () => mode, built, body: v => { bodyBox.checked = v; }, oit: v => { oitOn = v; fc.controls.dispatchEvent({ type: 'change' }); } };
  // The coverage renderer (OIT above). The page draws the scene once a frame; when a groom with subpixel strands is
  // showing, that draw becomes: the scene without the strands (to the canvas, as before), its depth, the strands' front
  // depth, the accumulate and show-through passes, and one full-screen blend of the hair over the canvas.
  let oitOn = OIT;
  if (OIT) {
    const R = fc.renderer, orig = R.render.bind(R), size = new THREE.Vector2();
    const rt = (depth, half) => new THREE.WebGLRenderTarget(1, 1, { type: half ? THREE.HalfFloatType : THREE.UnsignedByteType,
      depthBuffer: !!depth, depthTexture: depth ? new THREE.DepthTexture(1, 1) : null, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    const T = { op: rt(true), acc: new THREE.WebGLMultipleRenderTargets(1, 1, 2, { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }) };
    const opMat = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      uniforms: { tAcc: { value: T.acc.texture[0] }, tSum: { value: T.acc.texture[1] }, dbg: { value: 0 } },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }',
      fragmentShader: 'uniform sampler2D tAcc, tSum; uniform float dbg; varying vec2 vUv;\nvoid main() { vec4 a = texture2D( tAcc, vUv ); float w = texture2D( tSum, vUv ).r, c = 1.0 - a.a;\n' +
        '  if ( dbg > 0.5 ) { gl_FragColor = vec4( vec3( dbg > 1.5 ? w / max( c, 1e-4 ) : c ), 1.0 ); return; }\n  if ( c < 0.002 ) discard;\n  gl_FragColor = vec4( a.rgb / max( w, 1e-6 ), c );\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}',
      transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
      blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor }));
    quad.frustumCulled = false;
    window.__hairFidelity.oitTargets = T;                                    // (for tools/hair/coverage_lab.cjs's probes)
    const qScene = new THREE.Scene(); qScene.add(quad); const qCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    // (m 1: the strands' one pass, colour added and alpha multiplied down; 0: the page's own opaque draw)
    const setPass = (mats, m) => mats.forEach(mat => {
      mat.blending = m ? THREE.CustomBlending : THREE.NoBlending; mat.blendEquation = mat.blendEquationAlpha = THREE.AddEquation;
      mat.blendSrc = mat.blendDst = THREE.OneFactor; mat.blendSrcAlpha = THREE.ZeroFactor; mat.blendDstAlpha = THREE.OneMinusSrcAlphaFactor;
      mat.depthTest = mat.depthWrite = !m; });
    let lastCam = '', lastMove = -1e9, settle = 0, slow = false; const gaps = [];
    window.__hairFidelity.oitWhileMoving = v => { slow = !v; gaps.length = 0; };
    R.render = (sc, cam) => {
      OIT_U.solid.value = window.__oitSolid || 0; OIT_U.flat.value = window.__oitFlat === undefined ? 1 : window.__oitFlat;
      const b = sc === scene && mode === 'strands' && built[fc.P.hairStyle];
      const st = b && b.parts.strands, cv = st && st.children[0];
      let moving = false;
      if (st && st.visible && b.oit && oitOn && R.getRenderTarget() === null) {
        const now = performance.now(), mk = cam.matrixWorld.elements.join() + cam.projectionMatrix.elements.join();
        if (mk !== lastCam) {
          if (!slow && now - lastMove < 4 * OIT_SLOW_MS) { gaps.push(now - lastMove); if (gaps.length > 8) gaps.shift();
            if (gaps.length === 8 && gaps.slice().sort((a, b) => a - b)[4] > OIT_SLOW_MS) { slow = true; console.info('hair: coverage renderer too slow while turning, one-pass path while the view moves'); } }
          lastCam = mk; lastMove = now; clearTimeout(settle);
          if (slow) settle = setTimeout(() => fc.controls.dispatchEvent({ type: 'change' }), OIT_SETTLE_MS + 20); }
        moving = slow && now - lastMove < OIT_SETTLE_MS;
      }
      if (moving || !st || !st.visible || !b.oit || !oitOn || R.getRenderTarget() !== null) { if (st) { st.layers.enable(0); cv.layers.enable(0); } return orig(sc, cam); }
      // (the strands go on their own layer: the camera's draw of the scene leaves them out, the lamps' shadow cameras
      // keep them, so their shadow on the neck and face stays)
      st.layers.set(OIT_LAYER); cv.layers.set(OIT_LAYER);
      // (under the coverage renderer every strand faces the camera: a hair is a round fibre, as wide from every side,
      // and the coverage is worked out for a ribbon square to the eye. Laid flat on the head or the tail (sleek_flat),
      // a ribbon turned edge-on in a 3/4 view and the tail's locks read as twisted bands: John 2026-12-13, "ribbons fall
      // wrong in this view")
      if (window.__oitFlat === undefined) OIT_U.flat.value = 0;
      sc.traverse(o => { if (o.isLight) { o.layers.enable(OIT_LAYER); if (o.shadow) o.shadow.camera.layers.enable(OIT_LAYER); } });
      orig(sc, cam);                                                         // 1. the scene as before, without the strands
      R.getDrawingBufferSize(size); Object.values(T).forEach(t => { if (t.width !== size.x || t.height !== size.y) t.setSize(size.x, size.y); });
      const keep = { bg: sc.background, ov: sc.overrideMaterial, au: R.shadowMap.autoUpdate, ac: R.autoClear, cc: R.getClearColor(new THREE.Color()), ca: R.getClearAlpha(), lay: cam.layers.mask };
      R.shadowMap.autoUpdate = false; sc.background = null; R.autoClear = true;
      sc.overrideMaterial = opMat; R.setRenderTarget(T.op); orig(sc, cam); sc.overrideMaterial = keep.ov;       // 2. its depth
      cam.layers.set(OIT_LAYER);
      OIT_U.tOp.value = T.op.depthTexture; OIT_U.res.value = [size.x, size.y];
      OIT_U.tm.value = R.toneMapping === THREE.ACESFilmicToneMapping ? 1 : R.toneMapping === THREE.AgXToneMapping ? 2 : 0; quad.material.toneMapped = !OIT_U.tm.value;
      OIT_U.near.value = cam.near; OIT_U.far.value = cam.far; OIT_U.lodPx.value = window.__oitLodPx === undefined ? OIT_LOD_PX : window.__oitLodPx; OIT_U.lodMix.value = window.__oitLodMix === undefined ? OIT_LOD_MIX : window.__oitLodMix; OIT_U.hairs.value = window.__oitHairs || 1; OIT_U.tauK.value = OIT_U.hairs.value * (window.__oitTauK === undefined ? 1 : window.__oitTauK);
      const mats = [st.material, cv.material];
      setPass(mats, 1); OIT_U.mode.value = 1; R.setRenderTarget(T.acc); R.setClearColor(0x000000, 1); orig(sc, cam);   // 3. the strands, once
      OIT_U.mode.value = 0; setPass(mats, 0); cam.layers.mask = keep.lay;
      quad.material.uniforms.dbg.value = window.__oitDbg || 0;
      R.setRenderTarget(null); R.autoClear = false; orig(qScene, qCam);                                       // 4. blend over the canvas
      R.autoClear = keep.ac; R.setClearColor(keep.cc, keep.ca); R.shadowMap.autoUpdate = keep.au; sc.background = keep.bg;
    };
  }
  frame();
}

// (a groom kept as a file beside the page, <script id="groom-asset-STYLE" data-src="groom-STYLE.json">, is fetched into
// its tag before the mode starts: the published page stays under the host's size limit for one document. A groom
// that fails to load is left out, and its style shows as not groomed.)
const groomFiles = Promise.all([...document.querySelectorAll('script[id^="groom-asset-"][data-src]')].map(el =>
  fetch(el.dataset.src).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); }).then(t => { el.textContent = t; })
    .catch(e => { console.warn('hair: groom ' + el.dataset.src + ' not loaded', e); el.remove(); })));
(function wait() { if (window.__fc && window.__fc.hairMesh && window.__fc.hairMesh.parent) groomFiles.then(() => start(window.__fc)); else setTimeout(wait, 200); })();
