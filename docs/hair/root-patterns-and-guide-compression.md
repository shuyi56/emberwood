# Root patterns and guide compression (study, 2026-12-18)

John asked for two things. First, how to model roots other than one straight part (S-curve parts, cowlicks, crown
whorls, uneven roots) and how they shape the final settle. Second, how to find the few low-frequency guides that carry
most of a settle, so a style can be tested on a few guides and the rest filled in: compression as guide selection,
decompression as interpolation, read through the spectral literature.

Code: `tools/hair/root_patterns/study.py` (patterns, settles, compression) and `hodge_fit.py` (the field as a flow).
Figures and numbers: `/mnt/project-files/hair-rebuild/root-patterns/` (`fields.png`, `settle.png`, `lift.png`,
`diff.png`, `compress.png`, `hodge.png`, `study.json`, `hodge.json`). Head: the accepted standard profile's
`head-blender.json.gz`. 1,061 guides 6.5 mm apart (72 hairs each), 200 mm long, hung with `hang_rods` (900 passes,
head and mannequin body, the hair's fill), the first 20 to 45 mm held as a set (Iben et al. 2019, as
`standard_profile`). Every stage is cached: the full run is 10 minutes cold and 40 s warm. A new pattern costs one
walk (1 s) and one hang (60 s).

Flags as in `ranger-foundations.md`: **SOURCED**, **EXPERIMENTAL**, **STYLE**, **TOOL**.

## 1. The root field is a flow on the scalp

The growth directions are a tangent vector field on a curved surface, the same object as the skin-friction lines on a
body in aerodynamics. The vocabulary carries over exactly:

| Hair | Flow | Index |
| --- | --- | --- |
| crown whorl | focus (spiral node): a source with a vortex on it | +1 |
| double crown | two foci with a saddle between them | +1 +1 -1 |
| frontal cowlick | a small focus at the hairline with its saddle | +1 -1 |
| part | separation line: a line of sources the comb flows away from | (a cut) |
| temples, frontal lean | the boundary flow along the hairline | (boundary data) |

**The index rule.** On a closed body, nodes minus saddles equals 2 (Poincaré-Hopf; Tobak and Peake 1982 for surface
flows). The scalp is a patch whose flow leaves through the hairline, so the indices inside it sum to +1. Every whorl
past the first must come with a saddle. A model that adds a second whorl without its saddle leaves a fold somewhere
that no comb can lay flat. All seven patterns here are built with index sum +1 (`fields.png`).

**How it is written** (`study.growth`). In a polar chart round the top of the head the field's angle is
θ(z) = Σ n_k arg(z − c_k) + spin_k exp(−|z − c_k|² / r_k²), plus `scalp_field`'s temples and frontal lean. Each term
is the complex potential (m + iΓ) log(z − c) of a source-vortex: arg(z − c) is the source (hair radiating out), and
the spin is a vortex with a core of radius r. This is how vector field design builds fields from placed singularities
(Zhang, Mischaikow and Turk 2006). The part is not growth. It is a style: a curve in the chart, with the comb
flipping across it (`study.comb`).

**Real numbers for the patterns (SOURCED).** Clockwise whorls: 51% (Japan, Klar 2009) to 94% (US newborns,
Wunderlich and Heerema 1975). Double whorls: 1.5% (newborns) to 5.4% (Germans, Schwarzburg 1927). Most women show a
diffuse pattern rather than a sharp whorl: 78% (Ziering and Krenitsky 2003). Right-sided whorls 70.8% and clockwise
83.9% (Schmidt 2008, already in `scalp_field`). Compiled at geneticmyths.com/mythhairwhorl.html (McDonald). The
positions, core radii and spins used here are **EXPERIMENTAL**: no measured whorl radius or cowlick offset has turned
up yet.

### Patterns built (`fields.png`)

| Pattern | Growth | Part | Flags |
| --- | --- | --- | --- |
| straight | one whorl 15 mm right of the midline, clockwise, 20 mm core | centre line | as `scalp_field` |
| s_curve | same | x = 9 mm · sin(2π y / 110 mm) | STYLE |
| zigzag | same | triangle wave, 8 mm, 36 mm period | STYLE |
| side | same | 40 mm to the whorl's side | STYLE |
| double | two whorls, opposite spins, a saddle between | centre | EXPERIMENTAL placement |
| cowlick | the whorl, plus a focus and saddle 40 mm behind the right front hairline | centre | EXPERIMENTAL |
| uneven | the whorl plus a smooth random turn (18°, 12 mm correlation), exit angle ±6°, density ±25% | centre | EXPERIMENTAL |

**How the settle sees the roots.** Each guide leaves its follicle at its exit angle (Park 2023 and Wu 2025, sourced
in `scalp_field`). It turns toward the comb no tighter than the 19 mm brush radius (`standard_profile` TURN_R_MM).
Where comb and growth disagree, the hair has to turn through the air, so it lifts: the lift is a result, not an
input. Then it is hung.

## 2. What the roots do to the settle

`diff.png` maps, root by root, how far each settled strand moved against the straight part. `lift.png` gives the
height off the skin 20 mm along each hair. `settle.png` shows four views of every pattern.

| Pattern | Mean move, whole strand | p95 | Strands moved over 10 mm | Tips switching side | Top lift at 20 mm, p50 / p95 |
| --- | --- | --- | --- | --- | --- |
| straight | — | — | — | — | 2.9 / 6.6 mm |
| s_curve | 2.1 mm | 4.9 | 19 | 16 | 2.9 / 8.0 |
| zigzag | 1.8 | 7.0 | 31 | 9 | 2.8 / 8.0 |
| side | 8.3 | 71.5 | 130 | 101 | 2.8 / 9.0 |
| double | 2.1 | 8.9 | 45 | 16 | 3.0 / 7.2 |
| cowlick | 1.9 | 6.0 | 31 | 4 | 2.6 / 6.9 |
| uneven | 2.7 | 7.3 | 19 | 2 | 3.1 / 7.6 |

What this says:

1. **A root feature changes only the hair rooted near it.** The move is confined to a band about one bending length
   wide (4.5 cm, Goldstein, Warren and Ball 2012, as in `groom.py`) round the part, whorl or cowlick. Everywhere else
   the settle is the same hair. The one exception is the side part, which carries a whole 40 mm band of hair across
   the head: 101 tips change side.
2. **S-curve and zigzag parts are visible at the roots and in the top view, not in the fall.** Strands beside the
   part take the curve (yellow band in `diff.png`), but their tips land within 5 mm of the straight part's. Gravity
   and the hair's fill even it out within one bending length. A zigzag part is drawn by its roots; the fall does not
   carry it.
3. **Whorls and cowlicks show as lift spots where comb and growth oppose** (the crown's cyan spot in `lift.png`, the
   cowlick's spot at the front). In this hang they stand 7 to 9 mm at the 95th percentile, against 6.6 for the
   straight part. A real cowlick stands higher. With the set's weight 0.3 (as `standard_profile`), gravity flattens
   the root here: the model holds a root's direction only over its pinned first two nodes (8 mm). To make cowlicks
   stand as they do, the root needs a follicle-length clamp (the hair is anchored about 4 mm deep at its exit angle)
   or a stronger set at the feature. That is the next modelling step, not a tuning one.
4. **Uneven roots are noise in the root settle (2.1 mm mean in the first 48 mm) that the fall averages out.** This is
   the "messy, real" look at the scalp, and it is the hardest pattern to compress (below).

## 3. The settle compresses: a few guides carry it

### The analogy

This is reduced-order modelling of a flow from a few sensors:

- Settles are snapshots. The modes that carry most of their variance are POD (proper orthogonal decomposition,
  Lumley 1967; Sirovich 1987), which is PCA on a field. Perm (He et al. 2024, arXiv 2407.19451) does this for hair:
  DFT along each strand, PCA on top, and the first 10 of 64 coefficients carry the global shape (a 32×32 guide
  texture, about 400 strands). The rest is curl detail.
- The spectral basis on the scalp is the graph Laplacian's eigenvectors, the discrete Laplace-Beltrami modes
  (manifold harmonics). Keeping the first K modes is low-pass compression.
- Choosing guides is sparse sensor placement: pick the samples that keep the reconstruction well conditioned.
  Chen, Varma, Sandryhaila and Kovačević 2015 (arXiv 1503.05432) prove a K-bandlimited graph signal is recovered
  exactly from K samples when the sampled rows of the first K eigenvectors have full rank, and choose the samples
  greedily to maximise the smallest singular value. Manohar, Brunton, Kutz and Brunton 2018 (arXiv 1701.07569) do
  the same with QR pivoting on POD modes. Here QR pivoting is used on graph modes (`select('graph_qr')`).
- Interpolating the rest is the decompression: a least squares fit in the band-limited basis (`bandlimit`), the
  graph's harmonic fill with the guides fixed (`harmonic`), or the usual 3-nearest inverse-distance weights (`idw`).
  With a library of settles it is gappy POD (Everson and Sirovich 1995). Chai, Zheng and Zhou 2014 ("A reduced model
  for interactive hairs") select guides and fit interpolation weights from training simulations, the hair version
  of the same idea.

### The finding that matters: the graph must know the part and the whorl

A plain distance graph treats hair on both sides of a part as neighbours, so the part is a step, and a step is the
worst signal for a Fourier-type basis (Gibbs ringing, slow decay). The fix is to weaken every edge between roots
whose **drawn** lines differ, using the first 40 mm of the comb walk. That is known before any solve, in one second.
The part and the whorl become cuts in the graph, and the settle on each side is smooth.

| Modes kept (`compress.png`, top left), mean error over the 7 patterns | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- |
| plain graph | 8.8 mm | 6.5 | 4.9 | 3.6 |
| part- and whorl-aware graph | 4.5 | 2.5 | 1.6 | 1.0 |

The aware graph needs about 4× fewer modes for the same error.

### Guides, then fill (64 of 1,061 guides, 6%)

| Guides + fill | Mean | p95 | First 48 mm |
| --- | --- | --- | --- |
| random + IDW | 6.7 mm | 28.7 | 3.3 |
| farthest-point + IDW (roughly today's practice) | 4.9 | 21.9 | 2.4 |
| graph QR + harmonic, aware graph | 4.1 | 10.0 | 2.4 |
| **graph QR + band-limited fit, aware graph** | **2.6** | **6.2** | **1.6** |
| POD QR + gappy POD, trained on the same settle | 0.0 | 0.1 | 0.0 (in-sample: not a real test) |

At 128 guides the best combination reaches 1.6 mm mean and 4.2 p95, and at 256 guides 1.0 mm and 3.0. Farthest-point with IDW
has the same mean at 64 but a p95 of 22 mm: it fails on the strands next to the part, which is what the eye sees. The
graph QR guides land on the part and round the whorl by themselves (`compress.png`, bottom row), because those are
where the aware graph's modes vary.

### The test John asked for: hang only the guides

`quick_test` hangs only the K guides chosen from the drawn lines, each carrying N/K guides' worth of hair so the fill
is unchanged. It then fills in the rest harmonically and compares against the full hang:

| | 64 guides | 128 guides | Full hang |
| --- | --- | --- | --- |
| Hang time | 6 to 7 s | 9 to 13 s | 60 s |
| Mean error | 3.6 to 4.7 mm | 2.0 to 2.5 | — |
| p95 | 8.4 to 14.7 | 4.7 to 6.7 | — |
| First 48 mm | 2.2 to 2.7 | 1.2 to 1.7 | — |

The error of hanging only the guides matches the pure compression error within 0.1 mm. In `hang_rods` the guides
barely act on each other except through the fill, so a guide hung alone lands where it lands in the full hang.
**128 guides reproduce the full settle to 2 mm in a sixth of the time.** Using the band-limited fit instead of the
harmonic one would take the 64-guide case from about 4 to about 2.6 mm (the same guides, a different fill).

### A library of earlier settles helps only for styles it has seen

Leave-one-out: the POD modes of the other six patterns' settles (same roots), guides by QR on those modes, the
left-out pattern filled in by gappy POD:

| Left out | 16 guides | 64 | 128 |
| --- | --- | --- | --- |
| straight | 3.3 mm | 1.9 | 1.1 |
| cowlick | 4.1 | 3.5 | 2.3 |
| double | 5.0 | 4.6 | 2.9 |
| uneven | 4.5 | 2.9 | 2.4 |
| s_curve | 7.6 | 7.2 | 5.6 |
| zigzag | 10.7 | 9.0 | 6.4 |
| side | 9.6 | 9.2 | 7.1 |

A library beats everything when the new style is a variation of ones in it: 16 guides give 3.3 mm on the straight
part. It fails when the part moves (S, zigzag, side), because no earlier settle had a cut there. The graph built
from the style's own drawn lines does not have that problem.

## 4. The vortex-solver view (`hodge_fit.py`, `hodge.png`)

John asked how real vortex solvers use this. They all split the flow with Hodge (Helmholtz) and solve one Poisson
equation for each piece:

- **Chorin's projection (1967 to 1968)** solves ∇²p = ∇·u and subtracts ∇p, keeping the divergence-free part.
- **Vortex methods** carry only vorticity ω and get the flow back by ∇²ψ = −ω. Biot-Savart is the closed-form
  solution of that Poisson problem.
- **Discrete exterior calculus fluids (Elcott, Tong, Kanso, Schröder and Desbrun 2007, "Stable, circulation-preserving,
  simplicial fluids")** do it on meshes with vorticity per face.
- **Vector field design (Fisher, Schröder, Desbrun and Hoppe 2007)** sets curl and divergence constraints and solves the
  same two Poisson problems.

On the scalp (9,636 samples, moving least squares gradients, `scalp_field`'s growth field):

- **Hodge split** with proper boundary conditions (φ free, ψ = 0 on the hairline): 93.5% of the field's energy is
  curl-free (the fall away from the whorl), 6.1% divergence-free (the swirl), and 0.4% harmonic. A growth field is
  nearly a potential flow with a small vortex on it.
- **Two point charges, two Poisson solves** (a source and a vortex at the whorl, Dirichlet on the hairline): mean angle
  error 15.1° against the field, 14.4° in the 40 mm round the crown (the source alone gives 22.3°). The fitted vortex is
  clockwise with an 8 mm core. Most of the error sits at the temples (32°), which is `scalp_field`'s temple rule. That
  is boundary data, not a charge.
- **Adding the hairline as boundary data** (the field's own direction on the hairline, carried inward harmonically):
  the temples drop to 17°, the front to 10.7° and the p95 from 60° to 38°. The mean stays at 15.5° because the
  harmonic correction leaks about 4° into the crown.
- **Thresholding the charges does not compress the current field.** Keeping the largest 1% of sources and vortices
  gives 24°, 10% gives 17° and 30% gives 11°. The field is built from smoothsteps (temples, lean), and their charge is
  smeared over the scalp: only 9 to 14% of it sits within 30 mm of the whorl.
- **A part as a line of sources** (one Poisson solve) gives a clean "away from the part" field. It differs from the
  rule-built comb by 28° on average (42° for the zigzag), mostly at the part's ends where the rule hands over to
  "down".

What this means: **author growth fields as charges plus hairline boundary data, and solve two Poisson problems.**
Then a field is a short list (each whorl's place, spin and core; each cowlick's pair; the hairline directions), the
index rule holds by construction, and the field's own description is its compression. Today's rule-built field
carries the same look in a form that no small set of charges recovers.

## 5. Recommended workflow for a new root pattern or style

1. Write the growth as charges: whorls and cowlicks with their saddles, index sum +1. Write the part as a curve (a
   line of sources) and the hairline directions as boundary data.
2. Draw the lines (comb walk, 1 s). Build the aware graph from their first 40 mm.
3. Choose 64 to 128 guides by graph QR. Hang only those (6 to 13 s on 1,061 guides; the full house groom with 2,000
   to 2,400 guides scales the same way).
4. Fill in with the band-limited fit on the same graph and judge the look. Expect about 2.6 mm mean at 64 guides and
   1.6 at 128. Errors concentrate on the part and the whorl, where the guides already sit.
5. Hang the full set only once the look is accepted, the same as the final render.
6. Once several styles share a head, keep their settles as a library: a variation of a known style then needs only
   16 guides (gappy POD). It will not transfer to a moved part.

## 6. Limits and what to do next

- The hangs stop at 900 passes still moving 0.15 to 0.29 mm a pass (`hang_rods`' tolerance is 0.05). The comparisons
  are all at the same pass count, so they hold, but absolute positions may still shift by a few mm.
- Cowlicks and whorls do not stand as high as real ones (section 2, point 3). That needs a follicle clamp in the rod
  model, and it is the first thing to fix before the cowlick is used in a style.
- Whorl radius, cowlick place and spin, the noise amplitudes and the part reach are EXPERIMENTAL. They need
  photographs of real parts and whorls measured with `refmeasure`.
- The study uses `hang_rods`, not the accepted Blender settle. The compression should be checked on the accepted
  settle too (`hair-rebuild/standard-profile/blender-head/accepted/settled.npz`, 2,014 guides). Its strands are
  variable length, so they need resampling by arc length first.
- The guides are judged as rods in matplotlib only. No child render and no clay render was made: this is a study, not
  a style.
- The band-limited fill should be ported into the groom's child interpolation, with the aware graph's cut, so that
  children never blend across the part. `ranger-foundations.md` gets the same effect by hand with locks.

## Sources

- Tobak, M. and Peake, D. J. 1982. Topology of three-dimensional separated flows. Annual Review of Fluid Mechanics 14.
- Zhang, E., Mischaikow, K. and Turk, G. 2006. Vector field design on surfaces. ACM Transactions on Graphics 25(4).
- Fisher, M., Schröder, P., Desbrun, M. and Hoppe, H. 2007. Design of tangent vector fields. SIGGRAPH.
- Elcott, S., Tong, Y., Kanso, E., Schröder, P. and Desbrun, M. 2007. Stable, circulation-preserving, simplicial fluids.
  ACM Transactions on Graphics 26(1).
- Chorin, A. J. 1968. Numerical solution of the Navier-Stokes equations. Mathematics of Computation 22.
- Lumley, J. L. 1967; Sirovich, L. 1987. Turbulence and the dynamics of coherent structures (POD, snapshots).
- Everson, R. and Sirovich, L. 1995. Karhunen-Loève procedure for gappy data. JOSA A 12(8).
- Chen, S., Varma, R., Sandryhaila, A. and Kovačević, J. 2015. Discrete signal processing on graphs: sampling theory.
  IEEE Transactions on Signal Processing. arXiv 1503.05432.
- Manohar, K., Brunton, B. W., Kutz, J. N. and Brunton, S. L. 2018. Data-driven sparse sensor placement for
  reconstruction. IEEE Control Systems Magazine. arXiv 1701.07569.
- He et al. 2024. Perm: a parametric representation for multi-style 3D hair modeling. arXiv 2407.19451.
- Chai, M., Zheng, C. and Zhou, K. 2014. A reduced model for interactive hairs. ACM Transactions on Graphics 33(4).
- Whorl prevalence: Wunderlich and Heerema 1975; Klar 2003, 2009; Schwarzburg 1927; Ziering and Krenitsky 2003;
  Schmidt et al. 2008. Compiled by J. H. McDonald, geneticmyths.com/mythhairwhorl.html.
- Goldstein, R. E., Warren, P. B. and Ball, R. C. 2012. Shape of a ponytail and the statistical physics of hair fiber
  bundles. PRL 108 (bending length).
- Iben et al. 2019 (the root set), as in `standard_profile.py`.

## 7. The part as one structure for guides, children and the render (2026-12-19)

John: "nobody has a zigzag like that in real life ... use [stylists' fix] combined with flow reconstruction tools to get
the proper part line", then "unify the rasterization and guide picking with our new structure".

- **Cause of a zigzag part.** The children took their side from their nearest guide, so the part was the boundary of
  the left and right guides' cells, a sawtooth at the guide spacing (thick waves: 7.1% of the strands within 12 mm
  of the part on the wrong side, the boundary wandering 1.6 mm on average and 3.6 mm at worst).
- **The part line** (`tools/hair/part_stroke.py`): the flow's separation line (where the early lateral direction flips,
  the source ridge of the Hodge split) fitted as one near-straight stroke, as a stylist draws it with a tail comb from
  the nose line at the hairline back toward the crown (makeup.com, stylist Stenson), ending where the lateral flow
  fades into the whorl. Thick waves: 0.3 to 0.7 mm right of the face midline, from the front hairline to 43 mm past
  the top of the head. Saved as `part.json` beside the groom.
- **One structure.** `part_stroke.side` and `nearest_sided` decide everything that is interpolated: the children's lock
  and clump (`render.grow_children` with `render.PART`), each strand's colour and low-mode denoise group
  (`hair_rt_scene`), and the light-state groups (the side as a far-apart feature). Thick waves: wrong-side strands
  7.1% to 0, boundary wander 1.6 to 0.3 mm (the roots' own spacing), denoise groups across the part 3.4% to 0.
- **Guide picking** (`part_stroke.pick_guides`): pivoted QR on the modes of the part-cut graph. Tested on the straight,
  zigzag, side and S-curve patterns against full settles, mean over the four:

| Guides + fill | 64 guides p95 | 128 guides p95 |
| --- | --- | --- |
| farthest point + IDW | 21.3 mm | 11.0 |
| cut-graph QR + harmonic | 10.3 | 5.3 |
| **cut-graph QR + band-limited** | **5.5** | **4.1** |
| cut-graph QR + IDW on its own side | 13.9 | 6.5 |
| mirrored pairs across the part + harmonic | 10.0 | 5.0 |
| mirrored pairs + band-limited | fails (pairs are near-duplicate rows) | fails |

  Mirroring guides across the part (VoroCrust's rule, Abdelkader et al. 2020) gains 3 to 6% with the harmonic fill
  and breaks the band-limited one. The cut belongs in the graph, not in where the guides sit. The children of a groom
  still use IDW on their own side; moving them to the band-limited fill on the cut graph would cut the p95 from 13.9
  to 5.5 mm at 64 guides, but it changes the settled look, so it waits for John.
