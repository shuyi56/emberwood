# eye_rt: a ray tracer for the solved eye, benchmarked against Cycles (2026-12-19)

The Warden's T1 eye (branch `claude/project-thread-vydjwc`, PR 136) now has its own renderer, `tools/solvers/face/eye_rt/`
(Rust, CPU). The skin and lashes are triangles in a BVH. The eye itself is analytic optics: a conicoid cornea fitted to
the build, a back corneal surface, the aqueous, a relief-mapped iris and a pupil sized by the light. Light reaching the
iris through the cornea is traced forward from each light into photon maps, so the iris converges at 16 samples where a
backward path tracer sees it only by chance.

All numbers here are from one machine: 4 CPU cores, no GPU, for both renderers.

## What it renders, and from what

| Effect | How | Source |
| --- | --- | --- |
| Cornea shape | conicoid, conic constant Q -0.25, apex height and radius fitted to the build's own cornea: R 7.568 mm, apex 13.235 mm, rms 0.014 mm over 1351 points; limbus where the cap meets the globe, r 5.948 mm | Nishino and Nayar 2006, IJCV 70:23 (Q); fit is ours |
| Back of the cornea, chamber | sphere R 6.5 mm, central thickness 0.55 mm; chamber depth 3.05 mm | Navarro schematic eye (Escudero-Sanz and Navarro 1999) |
| Indices | tear film 1.336, cornea 1.376, aqueous 1.336 | Navarro; Berard et al. 2014 |
| Catchlights | Fresnel reflection on the tear film (n 1.336) over the fitted cornea; suns as cones (key 8°, fill 30°), sky cosine-sampled | Fresnel; tear film over the cornea sets the front reflectance |
| Iris radiance | photon maps per light (256² over ±6.4 mm), refracted through both corneal surfaces, occluded by lids, lashes and globe; iris radiance divided by n_aq² (radiance invariant L/n²) | Veach 1997 thesis, ch. 5 (n² law) |
| Peripheral light focusing | a separate rim map for light landing on the limbus's inner wall; test light: 0.53° sun 105° temporal | King-Smith et al. 2020, IOVS 61(2):42 (100–120° temporal light focuses on the nasal limbus, gain near 20) |
| Lid and lash shadows | the face mesh and 203 lash tubes (125 upper, 78 lower) in the shadow rays and the photon pass | lash numbers from `eye_lashes.py` |
| Pupil response | Watson and Yellott 2012 unified formula (60° field, both eyes, age 28): 1 cd/m² 5.18 mm, 10 → 3.86, 100 → 2.90, 1000 → 2.39 | J. Vision 12(10):12 |
| Seen pupil | refracted through the cornea, 1.12–1.13x the true pupil at every level | matches the entrance pupil's 1.13x magnification (Atchison and Smith, Optics of the Human Eye) |
| Skin | the build's albedo and wetness, GGX specular plus a wet coat | Walter et al. 2007 (GGX) |

Guessed values, labelled as such in `scene.py`:

- the limbus band width, 1.0 mm;
- the iris relief depth, 0.25 mm;
- the limbal ring colour [120, 92, 52];
- the stroma's remap as the pupil changes, linear by radius;
- the sky's level, 0.785.

## Benchmark: eye_rt against Cycles (Blender 5.3.1, pip bpy)

The same scene folder feeds both renderers: the same meshes, lashes, cornea, iris texture, lights, cameras, output size
(1200 px wide) and tonemap. Cycles runs with no adaptive sampling, no clamping and no denoiser. The cornea's back faces
carry the 1.376/1.336 index ratio, because Cycles has no nested indices. Noise is measured between two seeds,
std(A−B)/√2, as a median absolute deviation (fireflies swamp a plain std). The level reference is Cycles' plain path
tracing, which is unbiased.

| Run | eye view (s) | iris view (s) | iris noise | white noise | skin noise | iris level vs path | iris ΔE vs path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eye_rt 16 spp | 20.1 | 23.5 | 0.5–1.1 % | 4.4–5.2 % | 3.8–6.3 % | 0.97 | 0.66 |
| eye_rt 64 spp | 77.6 | 93.3 | 0.2–0.3 % | 2.2–2.6 % | 1.9–3.2 % | 0.97 | 0.66 |
| Cycles path 64 | 39.1 | 59.7 | 27 % | 1.8–2.1 % | 2.0–3.2 % | 1 | 0 |
| Cycles MNEE 64 | 49.2 | 135.9 | 7 % | 1.8–2.1 % | 2.0–3.0 % | 1.23 | 8.5 |
| Cycles MNEE 256 | 202.5 | 573.0 | (1 seed) | | | 1.24 | 8.5 |

eye_rt also spends 5.4 s on the light maps, once per scene; after that they load from the cache.

Per effect:

| Effect | eye_rt | Cycles | Verdict |
| --- | --- | --- | --- |
| Catchlight position | (−1.85, 2.44) mm, 10:46 on the clock | the same to 0.003 mm | match |
| Catchlight size | 0.554 mm across | 0.549–0.554 mm | match |
| Catchlight brightness | mean 4.24 | 5.13–5.21 | eye_rt is 19 % lower. That is the reflectance of a tear film (n 1.336) against the bare glass (n 1.376) Cycles' cornea shows |
| Lid shadow (under the edge over the open iris) | 0.663–0.666 | 0.674–0.676 | 1.5 % apart |
| Iris colour | Lab (54.7, −2.9, 18.5) | path (55.1, −2.7, 18.1); MNEE (62.9, −4.1, 21.1) | ΔE 0.66 against path tracing |
| Nasal focusing (temple light alone) | nasal band 0.027, peak 0.070; photon-map peak gain 13.8 | MNEE 64: band 0.021, peak 0.050 (54 s) | eye_rt resolves the nasal crescent cleanly; Cycles shows it faintly and grainy |
| Skin level | 0.94–0.95 of Cycles | | eye_rt's skin is 5 % darker: Cycles' Principled BSDF adds multiple-scattering energy to its GGX lobes, eye_rt does not yet |

Per-light check at 600 px (iris view, mean iris luminance), done before the full run:

| Light | eye_rt 64 | Cycles path 256 | Cycles MNEE 256 |
| --- | --- | --- | --- |
| key sun | 0.110 | 0.111 | 0.109 |
| fill sun | 0.0435 | 0.0446 | 0.0398 |
| sky and bounce | 0.104 | 0.107 | — |
| all | 0.257 | 0.263 | 0.326 |

### What the benchmark found

1. **The iris is what the eye needs a special renderer for.** Seen through the cornea, the iris's lighting is a caustic.
   Cycles' plain path tracing reaches a light through the cornea only when a random bounce happens to leave toward it,
   so at 64 samples its iris is still at 27 % noise. eye_rt's 16 samples are cleaner (0.5 %) and 2.5x faster.
2. **MNEE is biased on this eye.** Cycles' manifold next-event estimation brightens the iris by 23–24 % with all lights on
   and shifts its colour by ΔE 8.5. The bias is the same at 64 and 256 samples, so more samples do not cure it. Per
   light it is right for the key sun and low for the fill. Our reading: the cornea has two refracting surfaces, and
   MNEE handles that chain by adding light it should not count once the sky is in play. The per-light table locates
   it, but the mechanism inside Cycles is inferred, not traced.
3. **eye_rt matches unbiased path tracing.** The iris is within 3 % of Cycles' level, the white within 2 %, the catchlight
   to the pixel, and the lid shadow within 1.5 %.
4. **Cycles is about 2x faster per sample on plain surfaces** (skin, white) thanks to Embree. Profiling eye_rt shows BVH
   traversal dominates. A 4-wide BVH with SIMD boxes is the next speed step.

## A fault in the build, found by the tracer

The lid lining rows sit inside the globe under both lids: 1352 points, up to 0.725 mm deep (median 0.163 mm). Cycles
showed them as orange bands through the white. `scene.py` drops each triangle whose three corners all lie more than
0.01 mm inside the eye (1771 triangles) and reports the count as `lining_inside_eye`. The build should seat the lining
on the globe instead; see `docs/face/eye-socket-seating.md`.

## Stages and caches

| Stage | First run | Cached |
| --- | --- | --- |
| scene (Python) | 30 s (the iris texture is 28 s of it, cached on its own) | 0 s |
| BVH | under 0.1 s | read |
| light maps (4 lights) | 5.4 s | 0.003 s |
| one view, 1200 px, 16 spp | 20–24 s | 0 s |
| one view, 600 px, 16 spp (`--quick`) | 5–6 s | 0 s |
| the whole benchmark (both renderers) | 34 min | 2 min to redraw the gauges and sheets |

A pupil level is a new scene, because the iris texture depends on the pupil. The pupil sheet's four levels take 9 s
each to render after their scenes are built.

## Next

- a 4-wide BVH to close the per-sample gap on skin;
- the tear meniscus along both lid margins (0.22–0.32 mm high, Uchida 2007), which neither renderer has yet;
- multiple-scattering compensation for GGX (Kulla and Conty 2017) to close the 5 % skin gap;
- seat the lining rows on the globe in the build, then drop the triangle filter.
