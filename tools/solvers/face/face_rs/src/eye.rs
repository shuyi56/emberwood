//! The eye region from its parameters, and its moulding solve: a port of tools/solvers/face/eye_region.py (the mould
//! path: `mould=1`), eye_hollow.py's curves, lid_seat.outline, eye_mould.stages and lid_shell.relax_soft.
//!
//! Python stays the reference (`FACE_BACKEND=python`); `tools/solvers/face/eye_rs.py` calls [`build`] and finishes the
//! mesh (the cut, the stitch, the fornix) in eye_region.py. Every constant below is the Python module's own, with its
//! source as written there; `tools/solvers/tests/test_eye_rs.py` checks each against the Python value, so the two
//! cannot drift apart unnoticed. Nothing here changes a model value: the port is the same parameters, the same
//! constants and the same order of operations.
//!
//! Stages, each cached on disk keyed on its own inputs (see [`Cache`]): the armature (the brow and rim moves on the
//! head, the ring's columns, the lid's rows, the conjunctiva's sheet and the caruncle's mass), the moulding (one
//! sheet over every mass), the carving (the crease's rows pulled in, the sheet re-settled). A change to carveDepth
//! or carveRows re-runs only the carve.
use crate::{RayGrid, Spd};
use std::collections::BTreeMap;
use std::f64::consts::PI;

pub type Pr = BTreeMap<String, f64>;
pub type V3 = [f64; 3];

/// The constants, as eye_region.py, eye_mould.py, lid_seat.py and eye_hollow.py define them (E = experimental there).
pub mod k {
    pub const NTH: usize = 180;
    // lid_seat.py
    pub const MARGIN: f64 = 2.0; // mm, sourced and fixed (Entokey)
    pub const FILM: f64 = 0.15; // mm: the margin's back edge stands this far off the ball (E)
    // eye_region.py
    pub const KEEP_IN_RANGE: f64 = 1.0; // the brow and the rim's skin move only if outside their source's range
    pub const RIM_UP_FOLLOW: f64 = 1.0; // above the eye the rim's skin follows the brow's soft tissue
    pub const FACE_BLEND: f64 = 25.0; // mm (E) outside the rim over which the rest of the face is brought along
    pub const BLEND_SIDE: f64 = 8.0; // mm (E) toward the ear and the nose
    pub const NOSE_KEEP: f64 = 4.0; // mm (E): the nose's ridge this near the midline is left as it is
    pub const BLEND: f64 = 14.0; // mm outside the rim's skin over which the face is brought to it (E)
    pub const LACUS_ROUND: f64 = 3.5; // mm (E): the round between the eyeball's flank and the inner corner's seat
    pub const LACUS_BEHIND_CREST: f64 = 3.4; // mm (E): the inner corner's seat behind the anterior lacrimal crest
    pub const LIG_K: f64 = 0.0; // the retaining ligaments as springs: off (was 10, E)
    pub const LIG_MID: f64 = 0.3; // (E) their hold above and below against the nose and ear sides (PMC2884834)
    pub const CREASE_UP: f64 = 9.5; // mm, the upper lid's crease above the margin (eye_region, pocket=1)
    pub const POCKET_GAP: f64 = 0.2; // mm (E) (eye_region)
    pub const POCKET_ROWS: usize = 32; // rows the pocket adds (E) (eye_region)
    pub const POCKET_MIN: f64 = 0.02; // (E) (eye_region)
    pub const POCKET_FLAT: f64 = 0.25; // (E) (eye_region)
    pub const POCKET_ROLL: f64 = 0.75 * std::f64::consts::PI; // radians (E) (eye_region)
    pub const BEND_LEN: f64 = 3.0; // mm (E, derived): skin 0.85 + subcutaneous 0.81 + orbicularis 1.03 (PMC11748098)
    pub const BROW_AHEAD: f64 = 10.0; // mm, the brow's soft tissue ahead of the cornea (Yaremchuk)
    pub const CORNER_ROUND: f64 = 2.5; // degrees round the ring over which the outline's corners are rounded (E)
    pub const MENISCUS: f64 = 0.30; // mm, the tear meniscus's height (Wang, Palakuru and Aquavella 2008)
    pub const SLEEVE_LAP: f64 = 0.9; // mm (E) the sheet runs on past the meniscus
    pub const SLEEVE_TUCK: f64 = 0.3; // mm under the ball's surface where the sheet ends
    pub const SLEEVE_ROWS: usize = 8;
    pub const CAR_STAND: f64 = 1.5; // mm, the caruncle stands out of the lacus (Valencia 2019)
    pub const CAR_SHARE: f64 = 0.6; // the caruncle's share of the lacus's length (Nature Eye 2009; PMC3566239)
    pub const CAR_HALF: f64 = 12.0; // degrees either side of the inner corner (Nature Eye 2009, doi 10.1038/eye.2008.316)
    pub const PLICA_FOLD: f64 = 0.15; // mm high
    pub const PLICA_W: f64 = 2.0; // mm wide on the ball (2 to 4 mm, PMC3566239)
    pub const PLICA_HALF: f64 = 15.0; // degrees either side of the corner (E)
    pub const PLICA_STAND: f64 = 0.4; // EXPERIMENTAL (plicaEdge=1): the fold's free edge off the ball (no measured thickness)
    pub const PLICA_POCKET: f64 = 2.0; // mm, the pocket under it (about 2 mm, Wolff)
    pub const LAC_LEN: f64 = 5.0; // mm, the margin's lacrimal part: medial angle to papilla (the medial 1/6 of 30 mm)
    pub const PAPILLA_H: f64 = 0.25; // mm (E)
    pub const PAPILLA_R: f64 = 0.5; // mm (E): the punctum is 0.41 to 0.50 mm across (AS-OCT, PMC4454766)
    pub const NB: usize = 14; // the face's rows outside the rim in the moulding (eye_region passes NB=14)
    // eye_mould.py
    pub const RIDGE_FLOOR: f64 = 0.0; // the head as it came in as a floor above the eye: off
    pub const CARVE_DEPTH: f64 = 0.6; // mm (E): how far the crease's first row is pulled into the moulded surface
    pub const CARVE_ROWS: f64 = 2.0; // rows past the crease the levator's hold reaches (E)
    pub const TENDON_DEG: f64 = 10.0; // degrees either side of the inner corner the tendon's tie covers (E)
    pub const IRIS_R: f64 = 5.85; // mm, the painted iris's radius: the tear trough ligament ends at the medial pupil line
    pub const LIG_NOSE: f64 = 10.0; // stiffness of the nose side's attachment (E)
    pub const LIG_ROWS: f64 = 1.5; // rows over which a ligament's hold spreads either side of the rim (E)
    pub const PLATE_K: f64 = 8.0; // (E) how stiffly the lid plate is drawn to where it was laid, at mid-lid
    pub const PLATE_K0: f64 = 0.3; // (E) the same at the corners
    pub const SHEET_K: f64 = 1.0; // (E) the conjunctiva's sheet
    pub const ROW_STEP: f64 = 0.8; // mm, the moulding's row spacing between the crease and the rim
    // the contact and attachment stiffnesses written inline in eye_mould.masses (against the goals' 1)
    pub const K_CONTACT: f64 = 30.0;
    pub const K_TISSUE: f64 = 10.0;
    // lid_shell.relax_soft's defaults and eye_mould's calls
    pub const RELAX_TOL: f64 = 0.004;
    pub const MOULD_ITERS: usize = 300;
    pub const CARVE_ITERS: usize = 120;
    pub const DAMP: f64 = 0.35;
}
use k::*;

/// eye_hollow.PARAMS: (default, low, high). The source of each is in eye_hollow.py.
pub const EH_PARAMS: [(&str, f64, f64, f64); 21] = [
    ("orbW", 38.8, 35.0, 43.0), ("orbIndex", 0.84, 0.72, 0.94), ("orbSquare", 2.6, 2.0, 4.0), ("orbTilt", 8.0, 0.0, 15.0),
    ("globeOut", 1.5, 0.0, 3.0), ("globeUp", 1.45, 0.0, 3.0),
    ("backEar", 17.9, 14.3, 21.5), ("backUp", 6.3, 2.5, 10.1), ("backNose", 5.8, 1.8, 9.8), ("backDown", 12.4, 7.8, 17.0),
    ("tisEar", 5.0, 2.8, 7.2), ("tisUp", 5.4, 3.4, 7.4), ("tisNose", 3.7, 2.5, 4.9), ("tisDown", 9.4, 5.2, 13.6),
    ("browEnds", 16.5, 14.0, 20.0), ("browPeak", 20.5, 16.5, 24.0), ("browPeakX", 8.9, 5.9, 11.5), ("browAhead", 10.0, 8.0, 12.0),
    ("noseFollow", 1.0, 0.0, 1.0), ("padFull", 1.5, 0.0, 4.0), ("padNose", 0.57, 0.0, 1.0),
];

fn eh_range(name: &str) -> (f64, f64) {
    for (n, _, lo, hi) in EH_PARAMS.iter() {
        if *n == name { return (*lo, *hi); }
    }
    panic!("no eye_hollow parameter {name}")
}

pub fn g(pr: &Pr, key: &str, def: f64) -> f64 {
    *pr.get(key).unwrap_or(&def)
}
fn p(pr: &Pr, key: &str) -> f64 {
    *pr.get(key).unwrap_or_else(|| panic!("parameter {key} missing"))
}

// ---------------------------------------------------------------- numpy's small functions, as numpy does them

fn rad(d: f64) -> f64 { d * (PI / 180.0) }
fn deg(r: f64) -> f64 { r * (180.0 / PI) }
/// Python's float %: the sign of the divisor
fn pmod(a: f64, b: f64) -> f64 { let r = a % b; if r != 0.0 && ((r < 0.0) != (b < 0.0)) { r + b } else { r } }
/// lid_seat.sm, the quintic smoothstep
pub fn sm(e0: f64, e1: f64, x: f64) -> f64 { let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0); t * t * t * (t * (t * 6.0 - 15.0) + 10.0) }
/// eye_hollow._s, the cubic smoothstep
pub fn s3(e0: f64, e1: f64, x: f64) -> f64 { let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
fn clip(x: f64, lo: f64, hi: f64) -> f64 { x.max(lo).min(hi) }

/// np.interp (xp rising): clamped at both ends unless `right` is given
pub fn interp(x: f64, xp: &[f64], fp: &[f64], right: Option<f64>) -> f64 {
    let n = xp.len();
    if x.is_nan() { return x; }
    if x < xp[0] { return fp[0]; }
    if x > xp[n - 1] { return right.unwrap_or(fp[n - 1]); }
    if x == xp[n - 1] { return fp[n - 1]; }
    let (mut lo, mut hi) = (0usize, n - 1);
    while hi - lo > 1 { let m = (lo + hi) / 2; if xp[m] <= x { lo = m } else { hi = m } }
    let s = (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo]);
    s * (x - xp[lo]) + fp[lo]
}

/// np.interp over an array of x, as numpy computes it when xp is not rising everywhere (the opening's outline can fold
/// back near a corner at extreme settings): numpy's binary search with a guess carried from one x to the next
/// (numpy/_core/src/multiarray/compiled_base.c, binary_search_with_guess), so the same segment is picked
pub fn interp_np(xs: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let n = xp.len();
    let search = |key: f64, guess: usize| -> i64 {
        let (mut imin, mut imax) = (0usize, n);
        if key > xp[n - 1] { return n as i64; } else if key < xp[0] { return -1; }
        if n <= 4 { for i in 1..n { if key < xp[i] { return i as i64 - 1; } } return n as i64 - 1; }
        let g = guess.min(n - 3).max(1);
        if key < xp[g] {
            if key < xp[g - 1] { imax = g - 1; if g > 8 && key >= xp[g - 8] { imin = g - 8; } } else { return g as i64 - 1; }
        } else if key < xp[g + 1] { return g as i64; } else if key < xp[g + 2] { return g as i64 + 1; } else {
            imin = g + 2;
            if g < n - 8 - 2 && key < xp[g + 8] { imax = g + 8; }
        }
        while imin < imax { let m = imin + ((imax - imin) >> 1); if key >= xp[m] { imin = m + 1 } else { imax = m } }
        imin as i64 - 1
    };
    let mut j: i64 = (n >> 1) as i64;
    xs.iter().map(|&x| {
        if x > xp[n - 1] { return fp[n - 1]; } else if x < xp[0] { return fp[0]; }
        j = search(x, j.max(0) as usize);
        if j == -1 { fp[0] } else if j == n as i64 { fp[n - 1] } else if j == n as i64 - 1 { fp[n - 1] } else {
            let k = j as usize;
            if xp[k] == x { return fp[k]; }
            let sl = (fp[k + 1] - fp[k]) / (xp[k + 1] - xp[k]);
            let r = sl * (x - xp[k]) + fp[k];
            if r.is_nan() { let r2 = sl * (x - xp[k + 1]) + fp[k + 1]; if r2.is_nan() && fp[k] == fp[k + 1] { fp[k] } else { r2 } } else { r }
        }
    }).collect()
}

/// np.roll(a, k)[i] = a[i - k]
fn roll_at(a: &[f64], i: usize, kk: i64) -> f64 { let n = a.len() as i64; a[((i as i64 - kk).rem_euclid(n)) as usize] }

/// a Gaussian smoothing round the ring, half-width h columns, sigma s columns (eye_region's inline sums)
fn ring_gauss(a: &[f64], h: i64, s: f64) -> Vec<f64> {
    let ws: Vec<f64> = (-h..=h).map(|q| (-0.5 * (q as f64 / s).powi(2)).exp()).collect();
    let sw: f64 = ws.iter().sum();
    (0..a.len()).map(|i| { let mut acc = 0.0; for (j, q) in (-h..=h).enumerate() { acc += ws[j] * roll_at(a, i, q); } acc / sw }).collect()
}
/// eye_region.ring_smooth
pub fn ring_smooth(a: &[f64], sig: f64) -> Vec<f64> { ring_gauss(a, 9, sig) }
pub fn angd(a: f64, b: f64) -> f64 { (pmod(a - b + 180.0, 360.0) - 180.0).abs() }

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let st = (b - a) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * st + a).collect();
    v[n - 1] = b;
    v
}
fn solve2(m: [[f64; 2]; 2], r: [f64; 2]) -> [f64; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [(r[0] * m[1][1] - m[0][1] * r[1]) / det, (m[0][0] * r[1] - m[1][0] * r[0]) / det]
}
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn mul(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
fn dot3(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm(a: V3) -> f64 { dot3(a, a).sqrt() }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn argmin(a: &[f64]) -> usize { let mut j = 0; for i in 1..a.len() { if a[i] < a[j] { j = i } } j }
fn argmax(a: &[f64]) -> usize { let mut j = 0; for i in 1..a.len() { if a[i] > a[j] { j = i } } j }

// ---------------------------------------------------------------- the parameterization's curves

/// lid_seat.outline: the opening's outline from the front about the pupil, (angle in degrees rising, distance)
pub fn outline(pr: &Pr) -> (Vec<f64>, Vec<f64>) {
    let (xen, yen) = (-p(pr, "enIn"), -p(pr, "enDown"));
    let (xex, yex) = (xen + p(pr, "openW"), yen + p(pr, "exUp"));
    let (xm, hw) = (0.5 * (xen + xex), 0.5 * p(pr, "openW"));
    let s0 = -xm / hw;
    let yl = |q: f64| yen + (yex - yen) * 0.5 * (q + 1.0);
    let gg = 0.5 * (yex - yen);
    let lid = |target: f64, top: bool, xp: f64| -> [f64; 2] {
        let sp = (xp - xm) / hw;
        let sg = if top { 1.0 } else { -1.0 };
        solve2([[1.0 - s0 * s0, (1.0 - s0 * s0) * s0], [-2.0 * sp, 1.0 - 3.0 * sp * sp]], [target, -sg * gg])
    };
    let hu = lid(p(pr, "mrd1") - yl(s0), true, g(pr, "peakUp", xm));
    let hl = lid(p(pr, "mrd2") + yl(s0), false, g(pr, "lowLo", xm));
    let h = |ab: [f64; 2], q: f64| (1.0 - q * q) * (ab[0] + ab[1] * q);
    let su = linspace(1.0, -1.0, 65);
    let sl = &linspace(-1.0, 1.0, 65)[1..];
    let mut x = vec![];
    let mut y = vec![];
    for &q in su.iter() { x.push(xm + hw * q); y.push(yl(q) + h(hu, q)); }
    for &q in sl.iter() { x.push(xm + hw * q); y.push(yl(q) - h(hl, q)); }
    let ph: Vec<f64> = x.iter().zip(&y).map(|(&a, &b)| b.atan2(a)).collect();
    // np.unwrap
    let mut up = ph.clone();
    let mut corr = 0.0;
    for i in 1..ph.len() {
        let dd = ph[i] - ph[i - 1];
        let mut m = dd + PI - ((dd + PI) / (2.0 * PI)).floor() * (2.0 * PI) - PI;
        if m == -PI && dd > 0.0 { m = PI; }
        if dd.abs() >= PI { corr += m - dd; }
        up[i] = ph[i] + corr;
    }
    (up.iter().map(|&a| deg(a)).collect(), x.iter().zip(&y).map(|(&a, &b)| a.hypot(b)).collect())
}

/// eye_hollow.harm
pub fn harm(v: [f64; 4], t: f64) -> f64 {
    let t = rad(t);
    (v[0] + v[1] + v[2] + v[3]) / 4.0 + (v[0] - v[2]) / 2.0 * t.cos() + (v[1] - v[3]) / 2.0 * t.sin() + (v[0] + v[2] - v[1] - v[3]) / 4.0 * (2.0 * t).cos()
}
pub fn rim_back(th: f64, pr: &Pr) -> f64 { harm([p(pr, "backEar"), p(pr, "backUp"), p(pr, "backNose"), p(pr, "backDown")], th) }
pub fn rim_tissue(th: f64, pr: &Pr) -> f64 { harm([p(pr, "tisEar"), p(pr, "tisUp"), p(pr, "tisNose"), p(pr, "tisDown")], th) }

/// eye_hollow.rim_rho at each theta (degrees)
pub fn rim_rho(theta: &[f64], pr: &Pr) -> Vec<f64> {
    let n = 720;
    let (a, b, e) = (p(pr, "orbW") / 2.0, p(pr, "orbW") * p(pr, "orbIndex") / 2.0, p(pr, "orbSquare"));
    let kt = rad(-p(pr, "orbTilt"));
    let st = 2.0 * PI / n as f64;
    let mut pts: Vec<(f64, f64)> = (0..n).map(|i| {
        let t = i as f64 * st;
        let (c, s) = (t.cos(), t.sin());
        let x = a * c.signum_np() * c.abs().powf(2.0 / e);
        let y = b * s.signum_np() * s.abs().powf(2.0 / e);
        let px = x * kt.cos() - y * kt.sin() - p(pr, "globeOut");
        let py = x * kt.sin() + y * kt.cos() - p(pr, "globeUp");
        (pmod(deg(py.atan2(px)), 360.0), px.hypot(py))
    }).collect();
    pts.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap());
    let mut xa = vec![pts[n - 1].0 - 360.0];
    let mut ya = vec![pts[n - 1].1];
    for q in &pts { xa.push(q.0); ya.push(q.1); }
    xa.push(pts[0].0 + 360.0);
    ya.push(pts[0].1);
    theta.iter().map(|&t| interp(pmod(t, 360.0), &xa, &ya, None)).collect()
}
trait SignNp { fn signum_np(self) -> f64; }
impl SignNp for f64 { fn signum_np(self) -> f64 { if self > 0.0 { 1.0 } else if self < 0.0 { -1.0 } else { 0.0 } } }

/// eye_hollow.brow_up (x_in -15.2, x_out 20.0)
pub fn brow_up(x: f64, pr: &Pr) -> f64 {
    let px = p(pr, "browPeakX");
    let w = if x < px { s3(-15.2, px, x) } else { 1.0 - s3(px, 20.0, x) };
    p(pr, "browEnds") + (p(pr, "browPeak") - p(pr, "browEnds")) * w
}
/// eye_hollow.fat_pad
pub fn fat_pad(theta: f64, pr: &Pr) -> f64 {
    let th = pmod(theta, 360.0);
    let up = rad(th).sin().max(0.0);
    let share = p(pr, "padNose") + (1.0 - p(pr, "padNose")) * s3(150.0, 50.0, th);
    p(pr, "padFull") * share * s3(0.0, 0.5, up) * if th < 180.0 { 1.0 } else { 0.0 }
}

/// eye_region.columns: per ring column, the outline's distance, the corners, the profile's local settings
#[derive(Clone, Debug, Default)]
pub struct Cols {
    pub th: Vec<f64>, pub rho0: Vec<f64>, pub wu: Vec<f64>, pub tip: Vec<f64>, pub nasal: Vec<f64>, pub show: Vec<f64>,
    pub rf: Vec<f64>, pub hol: Vec<f64>, pub rim: Vec<f64>, pub zc: Vec<f64>, pub a_en: f64, pub a_ex: f64,
    pub zc0: Vec<f64>, pub za: f64,      // (the seat's plane before the nasal blend, and the corner's anchor depth: eye_region's zc0 and zA)
}

pub const PUNCTUM_AT: f64 = 6.25; // mm from the medial canthus: the upper punctum at 6, the lower at 6.5 (eye_region)
pub const MENISCUS_REACH: f64 = 0.305; // mm: the gap a tear meniscus bridges, 0.27 to 0.34 (eye_region)
pub const INNER_ANGLE: f64 = 60.0; // degrees: the lids meet at about 60 degrees medially (eye_region)

/// eye_region's seatCone (EXPERIMENTAL): the lid edges near the corner laid on the tangent cone from the corner A
fn cone_seat(cols: &mut Cols, ie: usize, rho_a: f64, za: f64, da: f64, t: f64, r: f64, mode: f64, info: &mut Vec<(&'static str, f64)>) {
    let n = NTH as i64;
    let at = |k: i64| -> usize { k.rem_euclid(n) as usize };
    let thr: Vec<f64> = cols.th.iter().map(|&v| rad(v)).collect();
    let ax = [rho_a * thr[ie].cos(), rho_a * thr[ie].sin(), za];
    let ch = mul(ax, -1.0 / da);
    let al = ((r + FILM) / da).min(1.0).asin();
    let n1 = { let v = sub([0.0, 0.0, 1.0], mul(ch, ch[2])); mul(v, 1.0 / norm(v)) };
    let n2 = cross(ch, n1);
    let gen: Vec<V3> = (0..1440).map(|i| { let ps = rad(i as f64 * 0.25); add(mul(ch, al.cos()), mul(add(mul(n1, ps.cos()), mul(n2, ps.sin())), al.sin())) }).collect();
    let xy: Vec<[f64; 2]> = (0..NTH).map(|i| [cols.rho0[i] * thr[i].cos(), cols.rho0[i] * thr[i].sin()]).collect();
    let sg: Vec<f64> = (0..NTH).map(|i| { let j = (i + 1) % NTH; (xy[j][0] - xy[i][0]).hypot(xy[j][1] - xy[i][1]) }).collect();
    let unit2 = |v: [f64; 2]| -> [f64; 2] { let l = v[0].hypot(v[1]).max(1e-9); [v[0] / l, v[1] / l] };
    let d2 = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
    let step = |sn: i64, k: i64| sg[at(ie as i64 + sn * k - if sn > 0 { 1 } else { 0 })];
    let mut hds: BTreeMap<i64, [f64; 2]> = BTreeMap::new();
    for sn in [1i64, -1] {
        let mut acc = 0.0;
        for k in 1..60i64 { acc += step(sn, k); if acc >= t { let j = at(ie as i64 + sn * k); hds.insert(sn, unit2([xy[j][0] - ax[0], xy[j][1] - ax[1]])); break; } }
    }
    let gh: Vec<[f64; 2]> = gen.iter().map(|q| unit2([q[0], q[1]])).collect();
    let mut pick: BTreeMap<i64, V3> = BTreeMap::new();
    if mode >= 2.0 {
        let bis = unit2([hds[&1][0] + hds[&-1][0], hds[&1][1] + hds[&-1][1]]);
        let ib = (0..gen.len()).max_by(|&a, &b| { let fa = d2(gh[a], bis) - if gen[a][2] >= 0.0 { 0.0 } else { 1e3 }; let fb = d2(gh[b], bis) - if gen[b][2] >= 0.0 { 0.0 } else { 1e3 }; fa.partial_cmp(&fb).unwrap().then(b.cmp(&a)) }).unwrap();
        let dl = 0.5 * clip((rad(INNER_ANGLE).cos() - al.cos().powi(2)) / al.sin().powi(2), -1.0, 1.0).acos().to_degrees();
        for sgn in [1.0f64, -1.0] {
            let qi = ((ib as f64 + sgn * dl / 0.25).round_ties_even() as i64).rem_euclid(gen.len() as i64) as usize;
            let q = gen[qi];
            let qd = unit2([q[0], q[1]]);
            let sn = if d2(qd, hds[&1]) > d2(qd, hds[&-1]) { 1 } else { -1 };
            pick.insert(sn, q);
        }
    }
    let mut new = cols.rho0.clone();
    let mut heads = vec![];
    for sn in [1i64, -1] {
        let mut acc = 0.0;
        let mut us: BTreeMap<i64, f64> = BTreeMap::new();
        for k in 1..60i64 { acc += step(sn, k); us.insert(k, acc); }
        let mut kt = 1i64;
        for k in 1..60i64 { if (us[&k] - t).abs() < (us[&kt] - t).abs() { kt = k; } }
        let jt = at(ie as i64 + sn * kt);
        let hd = unit2([xy[jt][0] - ax[0], xy[jt][1] - ax[1]]);
        let q = match pick.get(&sn) { Some(q) => *q, None => {
            let mut bi = 0; let mut bv = f64::NEG_INFINITY;
            for i in 0..gen.len() { let v = d2(gh[i], hd) - if gen[i][2] < 0.0 { 1e3 } else { 0.0 }; if v > bv { bv = v; bi = i; } }
            gen[bi]
        } };
        heads.push(clip(d2(unit2([q[0], q[1]]), hd), -1.0, 1.0).acos().to_degrees());
        let ss = linspace(0.0, 1.3 * t, 400);
        let ln: Vec<[f64; 3]> = ss.iter().map(|&v| add(ax, mul(q, v))).collect();
        let thl: Vec<f64> = ln.iter().map(|l| l[1].atan2(l[0]).to_degrees()).collect();
        let rl: Vec<f64> = ln.iter().map(|l| l[0].hypot(l[1])).collect();
        for k in 1..kt + 12 {
            let j = at(ie as i64 + sn * k);
            let mut bi = 0; let mut bd = f64::INFINITY;
            for (i, &v) in thl.iter().enumerate() { let dth = ((v - cols.th[j] + 180.0).rem_euclid(360.0) - 180.0).abs(); if dth < bd { bd = dth; bi = i; } }
            if bd > 1.0 { continue; }
            let w = sm(1.15 * t, 0.75 * t, *us.get(&k).unwrap_or(&1e9));
            new[j] = cols.rho0[j] + (rl[bi] - cols.rho0[j]) * w;
        }
    }
    info.push(("cone_half_angle_deg", al.to_degrees()));
    info.push(("cone_heading_miss_0_deg", heads[0]));
    info.push(("cone_heading_miss_1_deg", heads[1]));
    info.push(("cone_outline_moved_mm", new.iter().zip(&cols.rho0).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)));
    cols.rho0 = new;
}

pub const STRING_ROUND: f64 = 2.0; // mm (E): the round of the string seat's V at the canthus itself
pub const STRING_RELEASE: f64 = 0.15; // per mm (E): how fast the seat sinks under the ball past the band's tangent point

/// eye_region.string_seat (seatString=1, EXPERIMENTAL): the inner corner's seat as a taut band from the canthal anchor
/// (z_a) tangent to each row's own height on the ball, `a[i]` mm along the ball from the wet line. Returns (zc, slopes)
pub fn string_seat(th: &[f64], rho0: &[f64], a_en: f64, r: f64, z_a: f64, zc0: &[f64], a: &[f64]) -> (Vec<f64>, [f64; 2]) {
    let n = th.len();
    let ie = argmin(&th.iter().map(|&t| angd(t, a_en)).collect::<Vec<_>>());
    let wp: Vec<[f64; 2]> = (0..n).map(|i| { let t = rad(th[i]); [rho0[i] * t.cos(), rho0[i] * t.sin()] }).collect();
    let seg: Vec<f64> = (0..n).map(|i| { let j = (i + 1) % n; (wp[j][0] - wp[i][0]).hypot(wp[j][1] - wp[i][1]) }).collect();
    let mut fw = vec![0.0; n];
    let mut acc = 0.0;
    for k in 0..n { acc += seg[(k + ie) % n]; fw[k] = acc; }
    let tot = fw[n - 1];
    let mut arc = vec![0.0; n];
    for k in 0..n - 1 { arc[(ie + 1 + k) % n] = fw[k]; }
    let side: Vec<bool> = arc.iter().map(|&v| v <= tot - v).collect();
    let u: Vec<f64> = arc.iter().map(|&v| v.min(tot - v)).collect();
    let zb: Vec<f64> = (0..n).map(|i| r * clip((r * (rho0[i] / r).min(1.0).asin() + a[i]) / r, 0.0, PI).cos()).collect();
    let ok: Vec<bool> = (0..n).map(|i| rho0[i] < r && u[i] > 0.5 && u[i] < 0.25 * tot).collect();
    let mut zc = zc0.to_vec();
    let mut ms = [0.0; 2];
    for (si, sd) in [true, false].into_iter().enumerate() {
        let mut jt = usize::MAX;
        let mut m = f64::NEG_INFINITY;
        for i in 0..n { if ok[i] && side[i] == sd { let q = (zb[i] - z_a) / u[i].max(1e-6); if q > m { m = q; jt = i; } } }
        if jt == usize::MAX { continue; }
        let ut = u[jt];
        ms[si] = m;
        for i in 0..n {
            if side[i] != sd { continue; }
            let line = z_a + m * (u[i].hypot(STRING_ROUND) - STRING_ROUND);
            let rel = zb[i] - STRING_RELEASE * (u[i] - ut).powi(2);
            let v = if u[i] <= ut { line } else { line.min(rel) };
            zc[i] = zc[i].max(v);
        }
    }
    (zc, ms)
}

pub fn columns(pr: &Pr, r: f64, cornea: f64) -> Cols {
    let th: Vec<f64> = (0..NTH).map(|i| i as f64 * (360.0 / NTH as f64)).collect();
    let (oa, orh) = outline(pr);
    let mut rho0: Vec<f64> = interp_np(&th.iter().map(|&t| pmod(t - oa[0], 360.0) + oa[0]).collect::<Vec<_>>(), &oa, &orh);
    rho0 = ring_gauss_deg(&rho0, 4, CORNER_ROUND);
    let (a_ex, mut a_en) = (pmod(oa[0], 360.0), pmod(oa[64], 360.0));
    let enr = g(pr, "enRound", 0.0);
    if enr > 0.0 {
        let rs = ring_gauss_deg(&rho0, 20, enr);
        let dn: Vec<f64> = th.iter().map(|&t| angd(t, a_en)).collect();
        let je = argmin(&dn);
        let (r0je, rsje) = (rho0[je], rs[je]);
        for i in 0..NTH {
            let wn = (-(dn[i] / 30.0).powi(2)).exp();
            rho0[i] = rho0[i] + (rs[i] - rho0[i]) * wn + (r0je - rsje) * (-(dn[i] / (2.5 * enr)).powi(2)).exp();
        }
    }
    if g(pr, "enTip", 0.0) > 0.0 {
        // (enTip, EXPERIMENTAL: the corner is the outline's own tip, the largest rho0 within 8 degrees of the table's)
        let mut best = (f64::NEG_INFINITY, a_en);
        for i in 0..NTH { if angd(th[i], a_en) <= 8.0 && rho0[i] > best.0 { best = (rho0[i], th[i]); } }
        a_en = best.1;
    }
    let mut c = Cols { a_en, a_ex, ..Default::default() };
    let rim = rim_rho(&th, pr);
    let lacus = cornea - p(pr, "backNose") - g(pr, "lacusBack", LACUS_BEHIND_CREST);
    for i in 0..NTH {
        let t = th[i];
        let up = rad(t).sin();
        let wu = sm(-0.35, 0.35, up);
        let (d_en, d_ex) = (angd(t, a_en), angd(t, a_ex));
        let tip = sm(0.0, 20.0, d_en.min(d_ex));
        let nasal = sm(g(pr, "nasalOut", 60.0), g(pr, "nasalIn", 25.0), d_en);
        c.show.push((p(pr, "lidShowLo") + (p(pr, "lidShowUp") - p(pr, "lidShowLo")) * wu) * { let st = g(pr, "showTip", 0.1); st + (1.0 - st) * tip });
        c.rf.push((p(pr, "foldThick") * wu * sm(0.0, 15.0, d_ex) * sm(10.0, 45.0, d_en)).max(1e-3));
        c.hol.push((p(pr, "hollowLo") + (p(pr, "hollowUp") - p(pr, "hollowLo")) * wu) * (0.4 + 0.6 * tip));
        // (seatBlend, EXPERIMENTAL: the plane starts where the lid's band ends on the ball, not at the ball's back)
        let zc0 = if g(pr, "seatBlend", 0.0) > 0.0 {
            let s_far = r * (rho0[i] / r).min(1.0).asin() + c.show[i] + 2.0 * MARGIN;
            (r + LACUS_ROUND) * (s_far / r).min(0.5 * PI).cos() - LACUS_ROUND
        } else { -r };
        c.zc0.push(zc0);
        c.zc.push(zc0 + (lacus - zc0) * nasal);
        c.wu.push(wu);
        c.tip.push(tip);
        c.nasal.push(nasal);
    }
    if g(pr, "seatString", 0.0) > 0.0 { c.zc = string_seat(&th, &rho0, a_en, r, lacus, &c.zc0, &vec![0.0; NTH]).0; }
    c.za = lacus;
    c.th = th;
    c.rho0 = rho0;
    c.rim = rim;
    c
}

/// the inline smoothings of columns(): weights exp(-0.5 (k * 2 deg / sig_deg)^2), k = -h..h
fn ring_gauss_deg(a: &[f64], h: i64, sig_deg: f64) -> Vec<f64> { ring_gauss(a, h, sig_deg / (360.0 / NTH as f64)) }

/// eye_region.surf at one column: the surface the lid lies on, `a` mm along it from the wet point. (rho, z, n_rho, n_z)
pub fn surf(a: f64, rho0: f64, zc: f64, r: f64) -> (f64, f64, f64, f64) {
    let rf = LACUS_ROUND;
    let ph1 = clip((zc + rf) / (r + rf), -1.0, 1.0).acos();
    let rhoc = (r + rf) * ph1.sin();
    let p0 = (rho0 / r).min(1.0).asin();
    let onb = p0 < ph1 && rho0 < r;
    let onf = !onb && rho0 < rhoc;
    let s0 = if onb { r * p0 } else if onf { r * ph1 + rf * (ph1 - clip((rhoc - rho0) / rf, -1.0, 1.0).asin()) } else { r * ph1 + rf * ph1 + rho0 - rhoc };
    let s = s0 + a;
    let (sb, sf) = (r * ph1, r * ph1 + rf * ph1);
    let (ball, fil) = (s < sb, s >= sb && s < sf);
    let ph = if ball { s / r } else if fil { ph1 - (s - sb) / rf } else { 0.0 };
    let (sn, cs) = (ph.sin(), ph.cos());
    let rho = if ball { r * sn } else if fil { rhoc - rf * sn } else { rhoc + s - sf };
    let z = if ball { r * cs } else if fil { zc + rf - rf * cs } else { zc };
    (rho, z, sn, cs)
}

/// the cornea's height over the sphere, read off the eyeball's mesh (eye_region's bump and bump_v). `cb` is by angle
/// from the head's forward axis (the ring's highest point: what Python's bump(ps) without a direction gives); `cba` is
/// by angle from the eye's own axis `ax` (Rg ez: the eye is turned GAZE_PAINT_UP down and inward), read in 1-degree
/// bins of +-0.5 degrees. The cornea is round about its own axis, so a direction's bulge is cba at its angle from ax.
pub struct Bump { pb: Vec<f64>, cb: Vec<f64>, cba: Vec<f64>, ax: V3 }
impl Bump {
    pub fn from_tables(cb: &[f64], cba: &[f64], ax: V3) -> Bump { Bump { pb: (0..cb.len()).map(|i| i as f64).collect(), cb: cb.to_vec(), cba: cba.to_vec(), ax } }
    pub fn new(e: &[V3], c: V3, r: f64, ax: V3) -> Bump {
        let pb: Vec<f64> = (0..46).map(|i| i as f64).collect();
        let mut cb = vec![r; 46];
        let mut cba = vec![r; 46];
        for q in e {
            let d = sub(*q, c);
            let re = norm(d);
            let ps = deg(clip(d[2] / re, -1.0, 1.0).acos());
            let pa = deg(clip(dot3(d, ax) / re, -1.0, 1.0).acos());
            for (i, &a) in pb.iter().enumerate() {
                if ps >= a - 1.0 && ps < a + 1.0 && re > cb[i] { cb[i] = re; }
                if pa >= a - 0.5 && pa < a + 0.5 && re > cba[i] { cba[i] = re; }
            }
        }
        let n = cb.len();
        for t in [&mut cb, &mut cba] { for (i, v) in t.iter_mut().enumerate() { *v = if i >= n - 3 { 0.0 } else { (*v - r).max(0.0) }; } }
        Bump { pb, cb, cba, ax }
    }
    /// the ring's highest bulge at ps degrees from the head's forward axis (no direction)
    pub fn at(&self, ps: f64) -> f64 { interp(ps, &self.pb, &self.cb, Some(0.0)) }
    /// the bulge along the direction d from the eye's centre
    pub fn at_v(&self, d: V3) -> f64 { interp(deg(clip(dot3(d, self.ax) / norm(d).max(1e-9), -1.0, 1.0).acos()), &self.pb, &self.cba, Some(0.0)) }
    /// the bulge at the point (rho, z) of a column whose radial direction is er: Python's bump(ps, th)
    pub fn at_col(&self, er: V3, ro: f64, z: f64) -> f64 { self.at_v(add(mul(er, ro), mul([0.0, 0.0, 1.0], z))) }
}

/// the eye's own axis, Rg ez, with eye_region's gaze: inward by atan(|c_x| / gazeDist), down by gazePaintUp
pub fn eye_axis(c: V3, side: f64, pr: &Pr) -> V3 {
    let yaw = c[0].abs().atan2(g(pr, "gazeDist", GAZE_DIST));
    let pit = -rad(g(pr, "gazePaintUp", GAZE_PAINT_UP));
    [-side * yaw.sin() * pit.cos(), pit.sin(), yaw.cos() * pit.cos()]
}
const GAZE_DIST: f64 = 866.0;      // mm (eye_region.GAZE_DIST)
const GAZE_PAINT_UP: f64 = 5.2;      // degrees (eye_region.GAZE_PAINT_UP)

// ---------------------------------------------------------------- the armature: head moves, rim, rows, sheet

pub struct Input<'a> {
    pub v: &'a [V3], pub f: &'a [[usize; 3]], pub e: &'a [V3], pub c: V3, pub r: f64, pub side: f64, pub pr: &'a Pr,
}

#[derive(Clone, Debug, Default)]
pub struct Caruncle { pub c: V3, pub e: V3, pub v: V3, pub ax: [f64; 3], pub span: f64, pub gap: f64 }

/// What eye_region.build has in hand when it calls eye_mould.stages, plus what its tail needs.
#[derive(Clone, Default)]
pub struct Armature {
    pub v: Vec<V3>,          // the head after the brow and rim moves
    pub cols: Cols,
    pub rho_e: Vec<f64>, pub wb: Vec<f64>, pub zr: Vec<f64>, pub mrim: Vec<V3>, pub trim: Vec<f64>, pub er: Vec<V3>,
    pub g0: Vec<V3>, pub kr: usize, pub car: Option<Caruncle>, pub zlacus: Vec<f64>, pub zfloor: Vec<f64>,
    pub tl: f64, pub cornea: f64, pub bump_cb: Vec<f64>, pub bump_cba: Vec<f64>, pub axc: V3,
    pub pocket: Option<(usize, Vec<usize>)>,      // (pocket=1: the pocket's first row in g0, before any sleeve rows, and the crease's row per column)
    pub zraw: Vec<Vec<f64>>,  // the face's depth straight in from the front at rhoE + Wb k / NB, k = 1..NB (raw)
    pub zin: Vec<Vec<f64>>,   // the head as it came in, at the 90 radii rgr (raw), per radius
    pub rgr: Vec<f64>,
    pub info: BTreeMap<String, f64>,
}

const EZ: V3 = [0.0, 0.0, 1.0];

/// the highest hit of rays straight in (-z) from 200 mm in front, less `z0`; -1e9 where a ray misses
fn zface(grid: &RayGrid, pts: &[V3], lift: f64, z0: f64) -> Vec<f64> {
    let o: Vec<V3> = pts.iter().map(|q| [q[0], q[1], q[2] + lift]).collect();
    let mut z = vec![-1e9; o.len()];
    for (ri, _, x) in grid.cast(&o, false) { if x[2] - z0 > z[ri] { z[ri] = x[2] - z0; } }
    z
}

pub fn armature(inp: &Input) -> Armature {
    let (pr, c, r, side) = (inp.pr, inp.c, inp.r, inp.side);
    let keep = g(pr, "keepInRange", KEEP_IN_RANGE) != 0.0;
    let mut v = inp.v.to_vec();
    let f = inp.f.to_vec();
    let apex = inp.e.iter().map(|q| q[2]).fold(f64::NEG_INFINITY, f64::max);
    // the brow: brought to its sourced depth ahead of the cornea (inside the range it stays where she has it)
    let h0 = RayGrid::new(v.clone(), f.clone(), [0.0, 0.0, -1.0]);
    let yy: Vec<f64> = (0..32).map(|i| 8.0 + 0.5 * i as f64).collect();
    let o: Vec<V3> = yy.iter().map(|&y| [c[0], c[1] + y, c[2]]).collect();
    let zb = zface(&h0, &o, 200.0, 0.0);
    let kb = argmax(&zb);
    let brow_now = zb[kb] - apex;
    let mut rb = yy[kb];
    let (blo, bhi) = eh_range("browAhead");
    let back = brow_now - if keep { clip(brow_now, blo, bhi) } else { g(pr, "browAhead", BROW_AHEAD) };
    let v_in = v.clone();
    let kl = if keep { 0.0 } else { 1.0 };
    let lift = kl * (brow_up(0.0, pr) - rb);
    for q in v.iter_mut() {
        let d = sub(*q, c);
        let rv = d[0].hypot(d[1]);
        let sn = d[1] / rv.max(1e-9);
        let front = if d[2] > -20.0 { 1.0 } else { 0.0 };
        let wb = sm(-0.2, 0.5, sn) * sm(6.0, rb, rv) * (1.0 - sm(rb, rb + 22.0, rv)) * sm(0.0, 8.0, side * q[0]) * front;
        q[2] -= back * wb;
        let lift_v = kl * (brow_up(side * (q[0] - c[0]), pr) - rb);
        q[1] += lift_v * sm(rb - 9.0, rb, rv) * (1.0 - sm(rb, rb + 18.0, rv)) * sm(-0.2, 0.5, sn) * sm(0.0, 8.0, side * q[0]) * front;
    }
    rb += lift;
    // the rim: the skin on the bony rim at bone plus tissue depth, the face outside brought to it
    let cornea = apex - c[2];
    let mut cols = columns(pr, r, cornea);
    let th = cols.th.clone();
    let rho_e = cols.rim.clone();
    let upw: Vec<f64> = th.iter().map(|&t| sm(-0.2, 0.6, rad(t).sin())).collect();
    let (bt, tt, gap) = (p(pr, "backUp"), p(pr, "tisUp"), (rb - rho_e[NTH / 4]).max(0.0));
    let (mut lo, mut hi, mut lean) = (0.0, rad(75.0), 0.0);
    for _ in 0..40 {
        lean = 0.5 * (lo + hi);
        if -bt + tt / lean.cos() + gap * lean.tan() < g(pr, "browAhead", BROW_AHEAD) { lo = lean } else { hi = lean }
    }
    let er: Vec<V3> = th.iter().map(|&t| { let t = rad(t); [t.cos() * side, t.sin(), 0.0] }).collect();
    let zt0: Vec<f64> = (0..NTH).map(|i| cornea - rim_back(th[i], pr) + rim_tissue(th[i], pr) / (lean * upw[i]).cos()).collect();
    let h1 = RayGrid::new(v.clone(), f.clone(), [0.0, 0.0, -1.0]);
    let o: Vec<V3> = (0..NTH).map(|i| add(c, mul(er[i], rho_e[i]))).collect();
    let zn = zface(&h1, &o, 200.0, c[2]);
    let nose_bone_back = cornea - (zn[NTH / 2] - p(pr, "tisNose"));
    let mut string_ms: Option<[f64; 2]> = None;
    let mut info_pre: Vec<(&'static str, f64)> = vec![];
    if g(pr, "crestFixed", 0.0) > 0.0 {
        let mut za = zn[NTH / 2] - p(pr, "tisNose") - g(pr, "lacusBack", LACUS_BEHIND_CREST);
        for i in 0..NTH { cols.zc[i] = cols.zc0[i] + (za - cols.zc0[i]) * cols.nasal[i]; }
        if g(pr, "seatPunctum", 0.0) > 0.0 {
            // (seatPunctum, EXPERIMENTAL: eye_region's corner depth from the puncta by the tangent length, t = PUNCTUM_AT
            // + sqrt((r + MENISCUS_REACH)^2 - r^2), the corner hypot(r, t) from the eye's centre)
            let ie = argmin(&cols.th.iter().map(|&t| angd(t, cols.a_en)).collect::<Vec<_>>());
            let rho_a = cols.rho0[ie];
            let t = PUNCTUM_AT + ((r + MENISCUS_REACH).powi(2) - r * r).sqrt();
            let da = r.hypot(t);
            let za_p = (da * da - rho_a * rho_a).max(0.0).sqrt();
            info_pre.push(("punctum_tangent_mm", t)); info_pre.push(("punctum_corner_from_centre_mm", da)); info_pre.push(("punctum_corner_ahead_mm", za_p)); info_pre.push(("crest_corner_ahead_mm", za));
            if da > rho_a { za = za_p; for i in 0..NTH { cols.zc[i] = cols.zc0[i] + (za - cols.zc0[i]) * cols.nasal[i]; } }
            if g(pr, "seatCone", 0.0) > 0.0 && da > rho_a { cone_seat(&mut cols, ie, rho_a, za_p, da, t, r, g(pr, "seatCone", 0.0), &mut info_pre); }
        }
        cols.za = za;
        if g(pr, "seatString", 0.0) > 0.0 {
            let (zs, ms) = string_seat(&cols.th, &cols.rho0, cols.a_en, r, za, &cols.zc0, &vec![0.0; NTH]);
            cols.zc = zs;
            string_ms = Some(ms);
        }
    }
    let mut dz: Vec<f64> = (0..NTH).map(|i| zt0[i] - zn[i]).collect();
    dz = ring_gauss(&dz, 6, 3.0);
    let zs = ring_smooth(&zn, 3.0);
    if keep {
        let mut lo_p = pr.clone();
        let mut hi_p = pr.clone();
        for kq in ["backEar", "backUp", "backNose", "backDown"] { let (l, h) = eh_range(kq); lo_p.insert(kq.into(), l); hi_p.insert(kq.into(), h); }
        let d2: Vec<f64> = (0..NTH).map(|i| {
            let zhi = cornea - rim_back(th[i], &lo_p) + rim_tissue(th[i], pr);
            let zlo = cornea - rim_back(th[i], &hi_p) + rim_tissue(th[i], pr);
            zs[i].max(zlo).min(zhi) - zs[i]      // (np.clip: the lower bound first, then the upper)
        }).collect();
        dz = ring_gauss(&d2, 6, 3.0);
    }
    let ruf = g(pr, "rimUpFollow", RIM_UP_FOLLOW);
    for i in 0..NTH { dz[i] *= 1.0 - ruf * s3(0.0, 0.5, rad(th[i]).sin().max(0.0)); }
    let zt: Vec<f64> = (0..NTH).map(|i| zs[i] + dz[i]).collect();
    let cs: Vec<f64> = th.iter().map(|&t| rad(t).cos()).collect();
    let nose_cap = |i: usize| if cs[i] < -0.05 { (c[0].abs() - NOSE_KEEP) / (-cs[i]).max(0.05) - rho_e[i] } else { 1e9 };
    let mut wb: Vec<f64> = (0..NTH).map(|i| {
        let w = BLEND_SIDE + (BLEND - BLEND_SIDE) * rad(th[i]).sin().abs();
        let w = w + (clip(brow_up(rho_e[i] * cs[i], pr) - rho_e[i], 5.0, BLEND) - w) * upw[i];
        w.min(nose_cap(i))
    }).collect();
    wb = ring_smooth(&wb, 3.0).into_iter().map(|w| w.max(3.0)).collect();
    let fb = g(pr, "faceBlend", FACE_BLEND);
    let mut wm: Vec<f64> = (0..NTH).map(|i| wb[i].max(fb * (1.0 - upw[i])).min(nose_cap(i))).collect();
    wm = ring_smooth(&wm, 3.0).into_iter().map(|w| w.max(3.0)).collect();
    // the face outside the rim brought along with the rim's skin
    let mut thx = th.clone(); thx.push(360.0);
    let per = |a: &[f64], t: f64| { let mut ax = a.to_vec(); ax.push(a[0]); interp(t, &thx, &ax, None) };
    for q in v.iter_mut() {
        let d = sub(*q, c);
        let rv = d[0].hypot(d[1]);
        let tv = pmod(deg(d[1].atan2(side * d[0])), 360.0);
        let tq = clip((rv - per(&rho_e, tv)) / per(&wm, tv), 0.0, 1.0);
        let pu = per(&upw, tv);
        let wo = (1.0 - sm(0.0, 1.0, tq) + ((1.0 - tq).powi(2) - 1.0 + sm(0.0, 1.0, tq)) * pu) * sm(2.0, 8.0, side * q[0]) * sm(-30.0, -18.0, d[2]);
        q[2] += per(&dz, tv) * wo;
    }
    let mut info = BTreeMap::new();
    for (k_, v_) in &info_pre { info.insert((*k_).into(), *v_); }
    if let Some(ms) = string_ms { info.insert("string_seat_slope_0".into(), ms[0]); info.insert("string_seat_slope_1".into(), ms[1]); }
    info.insert("rim_move_ear".into(), dz[0]);
    info.insert("rim_move_up".into(), dz[NTH / 4]);
    info.insert("rim_move_nose".into(), dz[NTH / 2]);
    info.insert("rim_move_down".into(), dz[3 * NTH / 4]);
    info.insert("nose_bone_back".into(), nose_bone_back);
    info.insert("brow_lifted".into(), lift);
    info.insert("brow_lean_deg".into(), deg(lean));
    info.insert("brow_height".into(), rb);
    info.insert("brow_before".into(), brow_now);
    info.insert("brow_moved_back".into(), back);
    info.insert("cornea".into(), cornea);

    // the lid's rows in the plane (rho, z) per column: margin, lip, plate
    let tl = p(pr, "lidThick");
    let lip = p(pr, "lidLip");
    let m = MARGIN;
    let bump = Bump::new(inp.e, c, r, eye_axis(c, inp.side, pr));
    let a1: Vec<f64> = cols.show.iter().map(|&s| s.max(lip + 0.2)).collect();
    let mut rows: Vec<(Vec<f64>, Vec<f64>)> = vec![(vec![0.0; NTH], vec![FILM; NTH]), (vec![0.0; NTH], vec![0.5 * m; NTH]), (vec![0.0; NTH], vec![m - lip; NTH])];
    for q in [30.0f64, 60.0, 90.0] { let q = rad(q); rows.push((vec![lip * (1.0 - q.cos()); NTH], vec![m - lip + lip * q.sin(); NTH])); }
    let mut a0 = vec![lip; NTH];
    let mut a1 = a1;
    if g(pr, "lacrimal", 0.0) > 0.0 {
        let ie = argmin(&th.iter().map(|&t| angd(t, cols.a_en)).collect::<Vec<_>>());
        let wp: Vec<[f64; 2]> = (0..NTH).map(|i| { let t = rad(th[i]); [cols.rho0[i] * t.cos(), cols.rho0[i] * t.sin()] }).collect();
        let seg: Vec<f64> = (0..NTH).map(|i| { let j = (i + 1) % NTH; (wp[j][0] - wp[i][0]).hypot(wp[j][1] - wp[i][1]) }).collect();
        let mut fw = vec![0.0; NTH];
        let mut acc = 0.0;
        for i in 0..NTH { acc += seg[(i + ie) % NTH]; fw[i] = acc; }
        let mut arc = vec![0.0; NTH];
        for q in 0..NTH - 1 { arc[(ie + 1 + q) % NTH] = fw[q]; }
        let tot = fw[NTH - 1];
        for a in arc.iter_mut() { *a = a.min(tot - *a); }
        let rm = 0.5 * m;
        let lb = g(pr, "lacBlend", 0.75);
        let rnd: Vec<(f64, f64)> = [-60.0f64, -30.0, 0.0, 30.0, 60.0, 90.0].iter().map(|&q| { let q = rad(q); (rm * (1.0 - q.cos()), rm + rm * q.sin()) }).collect();
        for (kq, (row, &(ar, hr))) in rows.iter_mut().zip(rnd.iter()).enumerate() {
            for i in 0..NTH {
                let lac = sm(LAC_LEN + lb, LAC_LEN - lb, arc[i]);
                let pap = g(pr, "papillaH", PAPILLA_H) * (-((arc[i] - LAC_LEN) / PAPILLA_R).powi(2)).exp();
                row.0[i] = row.0[i] * (1.0 - lac) + ar * lac;
                row.1[i] = (row.1[i] * (1.0 - lac) + hr * lac).max(FILM) + pap * (-(kq as f64 / 2.0).powi(2)).exp();
            }
        }
        for i in 0..NTH {
            let lac = sm(LAC_LEN + lb, LAC_LEN - lb, arc[i]);
            a0[i] = lip * (1.0 - lac) + rm * lac;
            a1[i] = a1[i].max(a0[i] + 0.2);
        }
    }
    for kq in &linspace(0.0, 1.0, 9)[1..] {
        let a: Vec<f64> = (0..NTH).map(|i| a0[i] + (a1[i] - a0[i]) * kq).collect();
        let h: Vec<f64> = (0..NTH).map(|i| m + (tl - m) * clip(a[i] / cols.show[i], 0.0, 1.0)).collect();
        rows.push((a, h));
    }
    // pocket=1 (EXPERIMENTAL, eye_region): the upper lid's skin folded as it is, from the plate's top up to the crease,
    // back down as the fold's underside, round the fold's edge, its rows held where laid in the moulding
    let mut pocket: Option<(usize, Vec<usize>)> = None;
    if g(pr, "pocket", 0.0) > 0.0 {
        let ft = p(pr, "foldThick").max(1e-6);
        let (mut ad, mut hd) = (vec![vec![0.0; NTH]; 0], vec![vec![0.0; NTH]; 0]);
        let wq: Vec<f64> = (0..NTH).map(|i| clip(cols.rf[i] / ft, 0.0, 1.0).max(POCKET_MIN)).collect();
        let pk: Vec<f64> = (0..NTH).map(|i| (a0[i] + g(pr, "creaseUp", CREASE_UP) - a1[i]).max(0.0) * wq[i]).collect();
        let rp: Vec<f64> = (0..NTH).map(|i| (0.5 * p(pr, "foldThick") * wq[i]).min(1.0)).collect();
        let gp: Vec<f64> = (0..NTH).map(|i| POCKET_GAP * (4.0 * wq[i]).min(1.0)).collect();
        let u = linspace(0.0, 1.0, 40);
        for &uu in &u { ad.push((0..NTH).map(|i| a1[i] + pk[i] * uu).collect()); hd.push(vec![tl; NTH]); }
        for &q in &linspace(0.0, PI, 8) { ad.push((0..NTH).map(|i| a1[i] + pk[i] + 0.5 * gp[i] * q.sin()).collect()); hd.push((0..NTH).map(|i| tl + 0.5 * gp[i] * (1.0 - q.cos())).collect()); }
        for &uu in &u { ad.push((0..NTH).map(|i| a1[i] + pk[i] - (pk[i] - rp[i]) * uu).collect()); hd.push((0..NTH).map(|i| tl + gp[i]).collect()); }
        for &q in &linspace(0.0, POCKET_ROLL, 24) { ad.push((0..NTH).map(|i| a1[i] + rp[i] - rp[i] * q.sin()).collect()); hd.push((0..NTH).map(|i| tl + gp[i] + rp[i] - rp[i] * q.cos()).collect()); }
        let np_ = ad.len();
        let sd: Vec<Vec<f64>> = (0..NTH).map(|j| { let mut v = vec![0.0; np_]; for k in 1..np_ { v[k] = v[k - 1] + (ad[k][j] - ad[k - 1][j]).hypot(hd[k][j] - hd[k - 1][j]); } v }).collect();
        let bq: Vec<f64> = (0..NTH).map(|i| sm(POCKET_MIN, POCKET_FLAT, clip(cols.rf[i] / ft, 0.0, 1.0))).collect();
        let r0 = rows.len();
        let mut a_hi = vec![-1e9; NTH];
        let mut crease = vec![0usize; NTH];
        for k in 1..=POCKET_ROWS {
            let mut a_ = vec![0.0; NTH];
            let mut h_ = vec![0.0; NTH];
            for j in 0..NTH {
                let t = sd[j][np_ - 1] * k as f64 / POCKET_ROWS as f64;
                let col_a: Vec<f64> = (0..np_).map(|q| ad[q][j]).collect();
                let col_h: Vec<f64> = (0..np_).map(|q| hd[q][j]).collect();
                a_[j] = interp_np(&[t], &sd[j], &col_a)[0];
                h_[j] = interp_np(&[t], &sd[j], &col_h)[0];
                if a_[j] > a_hi[j] { crease[j] = rows.len(); }
                a_hi[j] = a_hi[j].max(a_[j]);
                let fa = a1[j] + pk[j] * k as f64 / POCKET_ROWS as f64;
                a_[j] = fa + (a_[j] - fa) * bq[j];
                h_[j] = tl + (h_[j] - tl) * bq[j];
            }
            rows.push((a_, h_));
        }
        pocket = Some((r0, crease));
    }
    let mut g0: Vec<V3> = Vec::with_capacity(rows.len() * NTH);
    let string = g(pr, "seatString", 0.0) > 0.0;
    for (a, h) in &rows {
        // (with the string seat every row is a band of its own, with its own tangent to the ball)
        let zrow = if string { string_seat(&cols.th, &cols.rho0, cols.a_en, r, cols.za, &cols.zc0, &a.iter().map(|&v| v.max(0.0)).collect::<Vec<_>>()).0 } else { cols.zc.clone() };
        for i in 0..NTH {
            let (ro, z, nr, nz) = surf(a[i], cols.rho0[i], zrow[i], r);
            let onball = (ro.hypot(z) - r).abs() < 1e-6;
            let h2 = h[i] + if onball { bump.at_col(er[i], ro, z) } else { 0.0 };
            g0.push(add(add(c, mul(er[i], ro + h2 * nr)), mul(EZ, z + h2 * nz)));
        }
    }
    let kr = rows.len() - 1;
    let zr = ring_smooth(&zt, 2.0);
    let mrim: Vec<V3> = (0..NTH).map(|i| add(add(c, mul(er[i], rho_e[i])), mul(EZ, cornea - rim_back(th[i], pr)))).collect();
    let trim: Vec<f64> = th.iter().map(|&t| rim_tissue(t, pr)).collect();
    let sleeve_p = g(pr, "sleeve", 0.0) > 0.0;
    let lining = sleeve_p && g(pr, "lining", 0.0) > 0.0;
    let couple = sleeve_p && g(pr, "couple", 1.0) > 0.0 && !lining;
    let mut car = None;
    let mut kr_m = kr;
    if lining { car = Some(caruncle(&g0[..NTH], &cols, &er, c, r, pr)); }
    if couple {
        car = Some(caruncle(&g0[..NTH], &cols, &er, c, r, pr));
        let sl = sleeve(&g0[..NTH], &cols, &er, c, r, &bump, false, g(pr, "plicaEdge", 0.0) > 0.0);
        let mut gg = sl;
        gg.extend_from_slice(&g0);
        g0 = gg;
        kr_m = kr + SLEEVE_ROWS;
    }
    // the face's depth at the rings the moulding reads (on the moved head) and the head as it came in (the old ridge)
    let hv = RayGrid::new(v.clone(), f.clone(), [0.0, 0.0, -1.0]);
    let zraw: Vec<Vec<f64>> = (1..=NB).map(|kq| {
        let o: Vec<V3> = (0..NTH).map(|i| add(c, mul(er[i], rho_e[i] + wb[i] * kq as f64 / NB as f64))).collect();
        zface(&hv, &o, 200.0, c[2])
    }).collect();
    let rmax = (0..NTH).map(|i| rho_e[i] + wb[i]).fold(f64::NEG_INFINITY, f64::max);
    let rgr = linspace(0.0, rmax, 90);
    let hin = RayGrid::new(v_in, f, [0.0, 0.0, -1.0]);
    let zin: Vec<Vec<f64>> = rgr.iter().map(|&q| {
        let o: Vec<V3> = (0..NTH).map(|i| add(c, mul(er[i], q))).collect();
        zface(&hin, &o, 200.0, c[2])
    }).collect();
    let zlacus: Vec<f64> = cols.zc.iter().map(|&z| c[2] + z).collect();
    // (the skin's floor is the corner's own seat and no higher: with the string seat the lids' line rises away from the corner)
    let zce = cols.zc[argmin(&cols.th.iter().map(|&t| angd(t, cols.a_en)).collect::<Vec<_>>())];
    let zfloor: Vec<f64> = cols.zc.iter().map(|&z| c[2] + z.min(zce) + tl).collect();
    Armature { v, cols, rho_e, wb, zr, mrim, trim, er, g0, kr: kr_m, car, zlacus, zfloor, tl, cornea, bump_cb: bump.cb, bump_cba: bump.cba, axc: bump.ax, pocket, zraw, zin, rgr, info }
}

/// eye_region's caruncle mass, sized from the gap the lids leave (w: the wet row as laid)
fn caruncle(w: &[V3], cols: &Cols, er: &[V3], c: V3, r: f64, pr: &Pr) -> Caruncle {
    let dn: Vec<f64> = cols.th.iter().map(|&t| angd(t, cols.a_en)).collect();
    let ie = argmin(&dn);
    let e = er[ie];
    let vv = cross(EZ, e);
    let u: Vec<f64> = w.iter().map(|q| dot3(sub(*q, c), e)).collect();
    let ww: Vec<f64> = w.iter().map(|q| dot3(sub(*q, c), vv)).collect();
    let rho1 = r * clip((cols.zc[ie] + LACUS_ROUND) / (r + LACUS_ROUND), -1.0, 1.0).acos().sin();
    let mut span = u[ie] - rho1;
    if g(pr, "seatPunctum", 0.0) > 0.0 {
        // (seatPunctum: the lacus runs from the canthus to the puncta, PUNCTUM_AT along each lid's wet line)
        let sg: Vec<f64> = (0..NTH).map(|i| norm(sub(w[(i + 1) % NTH], w[i]))).collect();
        let mut ua = vec![];
        for sn in [1i64, -1] {
            let mut acc = 0.0;
            for k in 1..60i64 {
                acc += sg[((ie as i64 + sn * k - if sn > 0 { 1 } else { 0 }).rem_euclid(NTH as i64)) as usize];
                if acc >= PUNCTUM_AT { ua.push(u[((ie as i64 + sn * k).rem_euclid(NTH as i64)) as usize]); break; }
            }
        }
        span = u[ie] - ua.iter().sum::<f64>() / ua.len() as f64;
    }
    let mut ax_a = 0.5 * CAR_SHARE * span;
    let uc = u[ie] - MENISCUS - ax_a;
    let pick = |up: bool| {
        let mut s: Vec<(f64, f64)> = (0..NTH).filter(|&i| dn[i] < 70.0 && if up { ww[i] > 0.0 } else { ww[i] < 0.0 }).map(|i| (u[i], ww[i])).collect();
        s.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let (xs, ys): (Vec<f64>, Vec<f64>) = s.into_iter().unzip();
        interp(uc, &xs, &ys, None)
    };
    let (wu, wl) = (pick(true), pick(false));
    let ax_b = (0.5 * (wu - wl) - MENISCUS).max(0.3);
    ax_a = ax_a.min(1.5 * ax_b + if ax_b > 1.0 { 10.0 } else { 0.0 });
    let ax_h = ax_a.min(ax_b);
    let cc = add(add(add(c, mul(e, uc)), mul(vv, 0.5 * (wu + wl))), mul(EZ, cols.zc[ie]));
    Caruncle { c: cc, e, v: vv, ax: [ax_a, ax_b, ax_h], span, gap: wu - wl }
}

/// eye_region's sleeve(): the conjunctiva's rows from the wet row inward, outermost-first
pub fn sleeve(w0: &[V3], cols: &Cols, er: &[V3], c: V3, r: f64, bump: &Bump, swell: bool, plica_edge: bool) -> Vec<V3> {
    let rf = LACUS_ROUND;
    let mut off = vec![0.0; NTH];
    for i in 0..NTH {
        let (zc, rho0) = (cols.zc[i], cols.rho0[i]);
        let ph1 = clip((zc + rf) / (r + rf), -1.0, 1.0).acos();
        let sb = r * ph1;
        let rhoc = (r + rf) * ph1.sin();
        let p0 = (rho0 / r).min(1.0).asin();
        let onb = p0 < ph1 && rho0 < r;
        let onf = !onb && rho0 < rhoc;
        let s0 = if onb { r * p0 } else if onf { r * ph1 + rf * (ph1 - clip((rhoc - rho0) / rf, -1.0, 1.0).asin()) } else { r * ph1 + rf * ph1 + rho0 - rhoc };
        off[i] = (s0 - sb).max(0.0);
    }
    let offs = ring_smooth(&off, 6.0);
    let mut cw = vec![0.0; NTH];
    let mut pw = vec![0.0; NTH];
    let mut lend = vec![0.0; NTH];
    let mut dw = vec![[0.0; 3]; NTH];
    for i in 0..NTH {
        let d_en = angd(cols.th[i], cols.a_en);
        cw[i] = (-(d_en / CAR_HALF).powi(2)).exp();
        let pl = (-(d_en / PLICA_HALF).powi(2)).exp();
        pw[i] = (pl * sm(0.3, 1.5, off[i])).max(pl * sm(0.0, 0.5, offs[i]));
        lend[i] = MENISCUS + SLEEVE_LAP + off[i] + PLICA_W * pw[i];
        let (ro0, z0, n0r, n0z) = surf(0.0, cols.rho0[i], cols.zc[i], r);
        let f0 = FILM + if (ro0.hypot(z0) - r).abs() < 1e-6 { bump.at_col(er[i], ro0, z0) } else { 0.0 };
        let a0 = add(add(c, mul(er[i], ro0 + f0 * n0r)), mul(EZ, z0 + f0 * n0z));
        dw[i] = sub(w0[i], a0);
    }
    let mut rows: Vec<Vec<V3>> = vec![];
    for &fq in &linspace(0.0, 1.0, SLEEVE_ROWS + 1)[1..] {
        let row: Vec<V3> = (0..NTH).map(|i| {
            let mut l = fq * lend[i];
            let (mut ro, mut z, mut nr, mut nz) = surf(-l, cols.rho0[i], cols.zc[i], r);
            let mut h = FILM * (1.0 - sm(0.0, MENISCUS, l)) - SLEEVE_TUCK * sm(MENISCUS, lend[i], l);
            let mut wq = 0.0;
            if plica_edge {      // (EXPERIMENTAL, rejected, off by default: the plica as a rolled free edge with a pocket under it)
                wq = sm(0.0, 0.3, pw[i]);
                let lc = MENISCUS + off[i] + PLICA_W * pw[i];
                let st = PLICA_STAND * pw[i];
                let kk = (fq * SLEEVE_ROWS as f64).round_ties_even() as usize;
                let (ln, hx) = if kk + 3 <= SLEEVE_ROWS {
                    let ln = lc * kk as f64 / (SLEEVE_ROWS - 3) as f64;
                    (ln, FILM * (1.0 - sm(0.0, MENISCUS, ln)) + st * sm(lc - (PLICA_POCKET * pw[i]).max(1e-3), lc, ln))
                } else if kk == SLEEVE_ROWS - 2 { (lc + 0.5 * st, 0.5 * st) } else if kk == SLEEVE_ROWS - 1 { (lc, 0.02) } else { (lc - PLICA_POCKET * pw[i], -SLEEVE_TUCK) };
                l = l * (1.0 - wq) + ln * wq;
                (ro, z, nr, nz) = surf(-l, cols.rho0[i], cols.zc[i], r);
                h = h * (1.0 - wq) + hx * wq;
            }
            let t = clip(l / off[i].max(1e-6), 0.0, 1.0) * if off[i] > 0.3 { 1.0 } else { 0.0 };
            if swell && off[i] > 0.3 { h += CAR_STAND * cw[i] * (PI * t).sin().powf(0.7); }
            let q = l - off[i] - 0.5 * PLICA_W;
            h += (1.0 - wq) * PLICA_FOLD * pw[i] * (-(q / if q < 0.0 { 0.6 } else { 0.35 }).powi(2)).exp();
            let bmp = if (ro.hypot(z) - r).abs() < 1e-6 { bump.at_col(er[i], ro, z) } else { 0.0 };
            add(add(add(c, mul(er[i], ro + (h + bmp) * nr)), mul(EZ, z + (h + bmp) * nz)), mul(dw[i], 1.0 - sm(0.0, 1.0, l)))
        }).collect();
        rows.push(row);
    }
    rows.reverse();
    rows.concat()
}

// ---------------------------------------------------------------- the sheet: lid_shell.relax_soft

/// The free points' springs: (stiffness, stiffness times target) for each free point, given where they are now.
pub trait Springs { fn springs(&self, x: &[V3], rows: &[usize], cols: &[usize], k: &mut [f64], kt: &mut [V3]); }

pub struct RelaxInfo { pub iterations: usize, pub last_moves: Vec<f64>, pub worst_bend: f64, pub free_points: usize }

/// lid_shell.relax_soft: minimise bending (the squared umbrella Laplacian) plus tension times the grid edges' squared
/// lengths plus the springs' sum k |x - t|^2; a damped fixed point on the springs (they depend on where the points are)
pub fn relax_soft(g: &[V3], nr: usize, nt: usize, fixed: &[bool], s: &dyn Springs, hinge: Option<usize>, iters: usize, tol: f64, damp: f64, tension: f64) -> (Vec<V3>, RelaxInfo) {
    let n = nr * nt;
    let idx = |i: usize, j: i64| i * nt + (j.rem_euclid(nt as i64) as usize);
    let mut x = g.to_vec();
    let free: Vec<usize> = (0..n).filter(|&q| !fixed[q]).collect();
    let mut fpos = vec![usize::MAX; n];
    for (a, &q) in free.iter().enumerate() { fpos[q] = a; }
    let nf = free.len();
    // the Laplacian's centres
    let mut cen: Vec<[usize; 5]> = vec![];
    for i in 1..nr.saturating_sub(1) {
        if Some(i) == hinge { continue; }
        for j in 0..nt {
            let st = [idx(i, j as i64), idx(i - 1, j as i64), idx(i + 1, j as i64), idx(i, j as i64 - 1), idx(i, j as i64 + 1)];
            if st.iter().all(|&q| fixed[q]) { continue; }
            cen.push(st);
        }
    }
    let coef = [-4.0, 1.0, 1.0, 1.0, 1.0];
    let mut trip: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for a in 0..nf { trip.insert((a, a), 0.0); }
    let mut b0 = vec![[0.0; 3]; nf];
    for st in &cen {
        let mut lp = [0.0; 3];
        for (t, &q) in st.iter().enumerate() { if fixed[q] { for d in 0..3 { lp[d] += coef[t] * x[q][d]; } } }
        for (ta, &qa) in st.iter().enumerate() {
            if fixed[qa] { continue; }
            let fa = fpos[qa];
            for d in 0..3 { b0[fa][d] -= coef[ta] * lp[d]; }
            for (tb, &qb) in st.iter().enumerate() {
                if fixed[qb] { continue; }
                *trip.entry((fa, fpos[qb])).or_insert(0.0) += coef[ta] * coef[tb];
            }
        }
    }
    if tension > 0.0 {
        let mut edges: Vec<(usize, usize)> = vec![];
        for i in 0..nr - 1 { for j in 0..nt { edges.push((idx(i, j as i64), idx(i + 1, j as i64))); } }
        for i in 0..nr { for j in 0..nt { edges.push((idx(i, j as i64), idx(i, j as i64 + 1))); } }
        for (a, b) in edges {
            if fixed[a] && fixed[b] { continue; }
            let mut re = [0.0; 3];
            if fixed[a] { for d in 0..3 { re[d] += x[a][d]; } }
            if fixed[b] { for d in 0..3 { re[d] -= x[b][d]; } }
            if !fixed[a] { let fa = fpos[a]; *trip.get_mut(&(fa, fa)).unwrap() += tension; for d in 0..3 { b0[fa][d] -= tension * re[d]; } }
            if !fixed[b] { let fb = fpos[b]; *trip.get_mut(&(fb, fb)).unwrap() += tension; for d in 0..3 { b0[fb][d] += tension * re[d]; } }
            if !fixed[a] && !fixed[b] {
                *trip.entry((fpos[a], fpos[b])).or_insert(0.0) -= tension;
                *trip.entry((fpos[b], fpos[a])).or_insert(0.0) -= tension;
            }
        }
    }
    // CSC (column, then row: the BTreeMap's order is (row, col); transpose by sorting by (col, row))
    let mut ent: Vec<((usize, usize), f64)> = trip.into_iter().map(|((r_, c_), v)| ((c_, r_), v)).collect();
    ent.sort_by(|a, b| a.0.cmp(&b.0));
    let mut col_ptr = vec![0usize; nf + 1];
    let mut row_idx = Vec::with_capacity(ent.len());
    let mut vals0 = Vec::with_capacity(ent.len());
    let mut diag = vec![0usize; nf];
    for ((c_, r_), v) in &ent {
        col_ptr[c_ + 1] += 1;
        if c_ == r_ { diag[*c_] = row_idx.len(); }
        row_idx.push(*r_);
        vals0.push(*v);
    }
    for c_ in 0..nf { col_ptr[c_ + 1] += col_ptr[c_]; }
    let mut spd = Spd::analyse(nf, col_ptr, row_idx).expect("the sheet's pattern");
    let rows_f: Vec<usize> = free.iter().map(|&q| q / nt).collect();
    let cols_f: Vec<usize> = free.iter().map(|&q| q % nt).collect();
    let mut hist = vec![];
    let mut kk = vec![0.0; nf];
    let mut kt = vec![[0.0; 3]; nf];
    let mut xf: Vec<V3> = free.iter().map(|&q| x[q]).collect();
    let mut rhs = vec![0.0; 3 * nf];
    for _ in 0..iters {
        kk.iter_mut().for_each(|v| *v = 0.0);
        kt.iter_mut().for_each(|v| *v = [0.0; 3]);
        s.springs(&xf, &rows_f, &cols_f, &mut kk, &mut kt);
        let mut vals = vals0.clone();
        for a in 0..nf { vals[diag[a]] += kk[a]; }
        spd.factor(&vals).expect("the sheet's system is positive definite");
        for d in 0..3 { for a in 0..nf { rhs[d * nf + a] = b0[a][d] + kt[a][d]; } }
        spd.solve(&mut rhs, 3).unwrap();
        let mut mv: f64 = 0.0;
        for a in 0..nf {
            let dx = [rhs[a] - xf[a][0], rhs[nf + a] - xf[a][1], rhs[2 * nf + a] - xf[a][2]];
            mv = mv.max(norm(dx));
            for d in 0..3 { xf[a][d] += damp * dx[d]; }
        }
        hist.push(mv);
        if mv < tol { break; }
    }
    for (a, &q) in free.iter().enumerate() { x[q] = xf[a]; }
    let mut bend: f64 = 0.0;
    for st in &cen {
        let mut l = [0.0; 3];
        for (t, &q) in st.iter().enumerate() { for d in 0..3 { l[d] += coef[t] * x[q][d]; } }
        bend = bend.max(norm(l));
    }
    let last = hist.iter().rev().take(3).rev().map(|h| (h * 1e4).round() / 1e4).collect();
    (x, RelaxInfo { iterations: hist.len(), last_moves: last, worst_bend: bend, free_points: nf })
}

// ---------------------------------------------------------------- the moulding: eye_mould.stages

pub struct Mould<'a> {
    a: &'a Armature,
    c: V3, r: f64, tl: f64, kr: usize, nr: usize, ni: usize,
    soft: bool, ns: usize, nm: usize,
    g: Vec<V3>,
    bump: Bump,
    kc: Vec<V3>, ch: Vec<V3>, lch: Vec<f64>, cp: Vec<V3>, rp: Vec<f64>, pad: Vec<f64>,
    zf: Vec<Vec<f64>>, nb: Vec<f64>, lig: Vec<f64>, ridge: Vec<f64>, zold: Vec<Vec<f64>>, rgr: Vec<f64>, rim0: Vec<V3>,
    lig_k: f64, lig_nose: f64, car_body: bool,
    carve: Vec<(usize, Vec<V3>)>,
}

impl<'a> Springs for Mould<'a> {
    fn springs(&self, pq: &[V3], rw: &[usize], cl: &[usize], k: &mut [f64], kt: &mut [V3]) {
        let a = self.a;
        let c = self.c;
        let one = |k: &mut [f64], kt: &mut [V3], q: usize, centre: V3, need: f64, kk: f64| {
            let d = sub(pq[q], centre);
            let n = norm(d).max(1e-9);
            if n < need + 0.02 {
                k[q] += kk;
                let t = add(centre, mul(d, need / n));
                for e in 0..3 { kt[q][e] += kk * t[e]; }
            }
        };
        let car = a.car.as_ref();
        for q in 0..pq.len() {
            let (row, col) = (rw[q], cl[q]);
            let x = pq[q];
            let d = sub(x, c);
            let nd = norm(d);
            let bm = self.bump.at_v(d); let _ = nd;
            let skin = !self.soft || row > self.kr;
            if skin { one(k, kt, q, c, self.r + self.tl + bm, K_CONTACT); }      // (the eyeball and cornea under the lid's thickness)
            let gl = self.g[row.min(self.nr - 1) * NTH + col];
            if self.soft {
                let pl = row >= self.ns + self.nm && row <= self.kr;
                let sv = row < self.ns;
                if pl { one(k, kt, q, c, self.r + bm + FILM, K_CONTACT); }      // (the plate on the eyeball across the tear film)
                if sv { one(k, kt, q, c, self.r + bm - SLEEVE_TUCK - 0.02, K_CONTACT); }      // (the sheet no further under the ball than its tuck)
                if let Some(cr) = car.filter(|_| !self.car_body) {
                    let qc = sub(x, cr.c);
                    let qs = [dot3(qc, cr.e) / cr.ax[0], dot3(qc, cr.v) / cr.ax[1], qc[2] / cr.ax[2]];
                    let sn = norm(qs).max(1e-9);
                    if sv && sn < 1.0 && row >= 2 {      // (the caruncle: a mass in the lacus the sheet lies over)
                        k[q] += K_CONTACT;
                        let t = add(cr.c, mul(qc, 1.0 / sn));
                        for e in 0..3 { kt[q][e] += K_CONTACT * t[e]; }
                    }
                }
                let ks = if pl { PLATE_K * a.cols.tip[col] + PLATE_K0 } else { 0.0 } + if sv { SHEET_K } else { 0.0 };
                k[q] += ks;
                for e in 0..3 { kt[q][e] += ks * gl[e]; }      // (drawn to where each was laid)
            }
            one(k, kt, q, a.mrim[col], a.trim[col], K_TISSUE);      // (the tissue over the bony rim)
            let tq = dot3(sub(x, self.kc[col]), self.ch[col]) / self.lch[col].powi(2);
            if self.pad[col] > 0.05 && tq > 0.0 && tq < 1.0 { one(k, kt, q, self.cp[col], self.rp[col], K_TISSUE); }      // (the fat under the brow)
            // the face outside the rim
            let out = row >= self.ni;
            let kq = clip((d[0].hypot(d[1]) - a.rho_e[col]) / a.wb[col] * NB as f64, 0.0, NB as f64 - 1e-6);
            let k0 = kq as usize;
            let zf = self.zf[k0][col] * (1.0 - (kq - k0 as f64)) + self.zf[(k0 + 1).min(NB)][col] * (kq - k0 as f64);
            let lo = out && x[2] < zf + 0.02;
            let kf = if lo { K_TISSUE } else { K_TISSUE * self.nb[col] * if out { 1.0 } else { 0.0 } };
            k[q] += kf;
            kt[q][0] += kf * x[0]; kt[q][1] += kf * x[1]; kt[q][2] += kf * zf;
            // the inner corner's seat
            let zfl = if self.soft && row < self.ns { a.zlacus[col] } else { a.zfloor[col] };
            if x[2] < zfl + 0.02 { k[q] += K_CONTACT; kt[q][0] += K_CONTACT * x[0]; kt[q][1] += K_CONTACT * x[1]; kt[q][2] += K_CONTACT * zfl; }
            // the old ridge
            if row > self.kr && row < self.ni && self.ridge[col] > 0.0 {
                let rq = d[0].hypot(d[1]);
                let ng = self.rgr.len();
                let qi = clip(rq / self.rgr[ng - 1] * (ng - 1) as f64, 0.0, (ng - 1) as f64 - 1e-6);
                let q0 = qi as usize;
                let zo = c[2] + self.zold[col][q0] * (1.0 - (qi - q0 as f64)) + self.zold[col][q0 + 1] * (qi - q0 as f64);
                if x[2] < zo + 0.02 && zo > c[2] - 100.0 {
                    let kr_ = K_TISSUE * self.ridge[col];
                    k[q] += kr_; kt[q][0] += kr_ * x[0]; kt[q][1] += kr_ * x[1]; kt[q][2] += kr_ * zo;
                }
            }
            // the retaining ligaments, a band over LIG_ROWS either side of the rim's row
            let dr = row as f64 - self.ni as f64;
            let wl = (-0.5 * (dr / LIG_ROWS).powi(2)).exp() * if dr.abs() <= 3.0 * LIG_ROWS { 1.0 } else { 0.0 };
            let kl = self.lig_k * self.lig[col] * wl;
            k[q] += kl; kt[q][0] += kl * x[0]; kt[q][1] += kl * x[1]; kt[q][2] += kl * gl[2];
            let kn = self.lig_nose * self.nb[col] * wl;
            k[q] += kn; kt[q][0] += kn * x[0]; kt[q][1] += kn * x[1]; kt[q][2] += kn * self.rim0[col][2];
            // the carve: the crease's rows held into the moulded surface
            for (j, t) in &self.carve {
                if row == *j {
                    let kc = K_TISSUE * a.cols.tip[col];
                    k[q] += kc;
                    for e in 0..3 { kt[q][e] += kc * t[col][e]; }
                }
            }
        }
    }
}

pub struct Solved { pub g: Vec<V3>, pub nr: usize, pub gm: Vec<V3>, pub info: BTreeMap<String, f64>, pub mould: RelaxInfo, pub carve: Option<RelaxInfo> }

/// the moulding set up as eye_mould.stages does it: the grid, its fixed points and the masses
pub fn mould_setup<'a>(a: &'a Armature, c: V3, r: f64, pr: &Pr) -> (Mould<'a>, Vec<bool>, f64) {
    let kr = a.kr;
    let th = &a.cols.th;
    let kc: Vec<V3> = (0..NTH).map(|i| a.g0[kr * NTH + i]).collect();
    let rim0: Vec<V3> = (0..NTH).map(|i| add(add(c, mul(a.er[i], a.rho_e[i])), mul(EZ, a.zr[i]))).collect();
    let mut outer: Vec<Vec<V3>> = vec![];
    for kq in 1..=NB {
        let zr_ = &a.zraw[kq - 1];
        let zs = ring_smooth(zr_, 1.0);
        let ws = 1.0 - s3(0.35, 0.85, kq as f64 / NB as f64);
        outer.push((0..NTH).map(|i| {
            let z = if zr_[i] > -1e8 { zr_[i] + (zs[i] - zr_[i]) * ws } else { zs[i] };
            add(add(c, mul(a.er[i], a.rho_e[i] + a.wb[i] * kq as f64 / NB as f64)), mul(EZ, z))
        }).collect());
    }
    let mut zf = vec![rim0.iter().map(|q| q[2]).collect::<Vec<_>>()];
    for o in &outer { zf.push(o.iter().map(|q| q[2]).collect()); }
    let pad: Vec<f64> = (0..NTH).map(|i| fat_pad(th[i], pr) * (1.0 - a.cols.nasal[i])).collect();
    let ch: Vec<V3> = (0..NTH).map(|i| sub(rim0[i], kc[i])).collect();
    let lch: Vec<f64> = ch.iter().map(|&v| norm(v)).collect();
    let mut cp = vec![]; let mut rp = vec![];
    for i in 0..NTH {
        let nn = cross(cross(ch[i], EZ), ch[i]);
        let nn = mul(nn, 1.0 / norm(nn).max(1e-9));
        let rpi = (lch[i].powi(2) / 4.0 + pad[i].powi(2)) / (2.0 * pad[i]).max(1e-6);
        cp.push(add(mul(add(kc[i], rim0[i]), 0.5), mul(nn, pad[i] - rpi)));
        rp.push(rpi);
    }
    let mut lig = vec![]; let mut nb = vec![]; let mut ridge = vec![];
    for i in 0..NTH {
        let (cth, sth) = (rad(th[i]).cos(), rad(th[i]).sin());
        lig.push(cth.powi(2).max(LIG_MID * if sth < 0.0 { sth * sth } else { 0.0 }) * if sth > 0.0 { cth * cth } else { 1.0 });
        let xoff = a.rho_e[i] * cth;
        let d_en = angd(th[i], a.cols.a_en);
        nb.push((-0.5 * (d_en / TENDON_DEG).powi(2)).exp().max(s3(0.15, -0.25, sth) * s3(-IRIS_R + 2.0, -IRIS_R - 2.0, xoff)));
        ridge.push(g(pr, "ridgeFloor", RIDGE_FLOOR) * s3(0.0, 0.5, sth.max(0.0)));
    }
    let zold: Vec<Vec<f64>> = {
        let sm_: Vec<Vec<f64>> = a.zin.iter().map(|z| ring_smooth(z, 1.0)).collect();      // (per radius, round the ring)
        (0..NTH).map(|i| sm_.iter().map(|z| z[i]).collect()).collect()
    };
    let mut lm = lch.clone();
    lm.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med = if NTH % 2 == 0 { 0.5 * (lm[NTH / 2 - 1] + lm[NTH / 2]) } else { lm[NTH / 2] };
    let nf = clip((med / ROW_STEP).round_ties_even(), 8.0, 30.0) as usize;
    let ni = kr + 1 + nf;
    let mut gg = a.g0.clone();
    for i in 0..nf { for j in 0..NTH { gg.push(add(kc[j], mul(ch[j], (i + 1) as f64 / (nf + 1) as f64))); } }
    gg.extend_from_slice(&rim0);
    for o in &outer { gg.extend_from_slice(o); }
    let nr = gg.len() / NTH;
    let mut fixed = vec![false; nr * NTH];
    for i in 0..nr { if i <= kr || i >= nr - 2 { for j in 0..NTH { fixed[i * NTH + j] = true; } } }
    let soft = a.car.is_some() && !(g(pr, "sleeve", 0.0) > 0.0 && g(pr, "lining", 0.0) > 0.0);
    let (ns, nm) = if soft { (SLEEVE_ROWS, 6) } else { (0, 0) };
    if soft {
        for i in 2..ns { for j in 0..NTH { fixed[i * NTH + j] = false; } }
        for i in ns + nm..=kr { for j in 0..NTH { fixed[i * NTH + j] = false; } }
    }
    if let Some((r0, _)) = &a.pocket {      // (pocket=1: the fold's laid skin held where it was laid; in g0 after any sleeve rows)
        let sl = g(pr, "sleeve", 0.0) > 0.0;
        let off = if sl && g(pr, "couple", 1.0) > 0.0 && !(sl && g(pr, "lining", 0.0) > 0.0) { SLEEVE_ROWS } else { 0 };
        for i in r0 + off..r0 + off + POCKET_ROWS { for j in 0..NTH { fixed[i * NTH + j] = true; } }
    }
    let tens = (0.6 / g(pr, "bendLen", BEND_LEN)).powi(2);
    let bump = Bump::from_tables(&a.bump_cb, &a.bump_cba, a.axc);
    let m = Mould {
        a, c, r, tl: a.tl, kr, nr, ni, soft, ns, nm, g: gg, bump, kc, ch, lch, cp, rp, pad, zf, nb, lig, ridge, zold, rgr: a.rgr.clone(), rim0,
        lig_k: g(pr, "ligK", LIG_K), lig_nose: g(pr, "ligNose", LIG_NOSE), car_body: g(pr, "carBody", 0.0) > 0.0, carve: vec![],
    };
    (m, fixed, tens)
}

/// the carve's targets: the crease's first rows pulled toward the eyeball's centre (eye_mould: carved)
pub fn carve_targets(gm: &[V3], kr: usize, c: V3, pr: &Pr) -> Vec<(usize, Vec<V3>)> {
    let depth = g(pr, "carveDepth", if g(pr, "pocket", 0.0) > 0.0 { 0.0 } else { CARVE_DEPTH });      // (with the pocket the crease is the pocket's own turn: no groove)
    let rows = g(pr, "carveRows", CARVE_ROWS) as i64;      // (int(): toward zero)
    (1..=rows.max(0) as usize).map(|j| {
        let t: Vec<V3> = (0..NTH).map(|i| {
            let q = gm[(kr + j) * NTH + i];
            let d = sub(q, c);
            sub(q, mul(d, depth * (1.0 - (j - 1) as f64 / rows as f64) / norm(d)))
        }).collect();
        (kr + j, t)
    }).collect()
}

// ---------------------------------------------------------------- the stage cache

/// Each stage's result kept in DIR/rs_<stage>_<key>.bin, the key a 128-bit FNV-1a hash of the stage's inputs (the
/// head, the side, the parameters the stage reads, the upstream key and this file's source).
pub struct Hasher(u64, u64);
impl Hasher {
    pub fn new() -> Hasher { Hasher(0xcbf29ce484222325, 0x6c62272e07bb0142) }
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        for &x in b {
            self.0 ^= x as u64; self.0 = self.0.wrapping_mul(0x100000001b3);
            self.1 ^= x as u64; self.1 = self.1.wrapping_mul(0x100000001b3).rotate_left(5) ^ 0x9e3779b97f4a7c15;
        }
        self
    }
    pub fn f64s(&mut self, v: &[f64]) -> &mut Self { for x in v { self.bytes(&x.to_le_bytes()); } self }
    pub fn str(&mut self, s: &str) -> &mut Self { self.bytes(s.as_bytes()).bytes(&[0]) }
    pub fn hex(&self) -> String { format!("{:016x}{:016x}", self.0, self.1)[..20].to_string() }
}
pub const SOURCE: &str = concat!(include_str!("eye.rs"), include_str!("lib.rs"));      // (the rays and the Cholesky are in lib.rs)

pub type Bag = BTreeMap<String, Vec<f64>>;
pub fn bag_write(path: &std::path::Path, b: &Bag) -> std::io::Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(b"EYERS1\n");
    out.extend_from_slice(&(b.len() as u64).to_le_bytes());
    for (n, v) in b {
        out.extend_from_slice(&(n.len() as u64).to_le_bytes()); out.extend_from_slice(n.as_bytes());
        out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for x in v { out.extend_from_slice(&x.to_le_bytes()); }
    }
    if let Some(d) = path.parent() { std::fs::create_dir_all(d)?; }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, out)?;
    std::fs::rename(tmp, path)
}
pub fn bag_read(path: &std::path::Path) -> Option<Bag> {
    let b = std::fs::read(path).ok()?;
    if !b.starts_with(b"EYERS1\n") { return None; }
    let mut i = 7;
    let rd = |i: &mut usize| -> Option<u64> { let v = u64::from_le_bytes(b.get(*i..*i + 8)?.try_into().ok()?); *i += 8; Some(v) };
    let n = rd(&mut i)?;
    let mut out = Bag::new();
    for _ in 0..n {
        let l = rd(&mut i)? as usize; let name = String::from_utf8(b.get(i..i + l)?.to_vec()).ok()?; i += l;
        let m = rd(&mut i)? as usize;
        let mut v = Vec::with_capacity(m);
        for _ in 0..m { v.push(f64::from_le_bytes(b.get(i..i + 8)?.try_into().ok()?)); i += 8; }
        out.insert(name, v);
    }
    Some(out)
}
fn flat(v: &[V3]) -> Vec<f64> { v.iter().flat_map(|q| q.iter().copied()).collect() }
fn unflat(v: &[f64]) -> Vec<V3> { v.chunks(3).map(|q| [q[0], q[1], q[2]]).collect() }

impl Armature {
    fn to_bag(&self) -> Bag {
        let mut b = Bag::new();
        let c = &self.cols;
        for (n, v) in [("th", &c.th), ("rho0", &c.rho0), ("wu", &c.wu), ("tip", &c.tip), ("nasal", &c.nasal), ("show", &c.show), ("rf", &c.rf), ("hol", &c.hol), ("rim", &c.rim), ("zc", &c.zc),
                       ("rho_e", &self.rho_e), ("wb", &self.wb), ("zr", &self.zr), ("trim", &self.trim), ("zlacus", &self.zlacus), ("zfloor", &self.zfloor), ("bump_cb", &self.bump_cb), ("bump_cba", &self.bump_cba), ("rgr", &self.rgr)] {
            b.insert(n.into(), v.clone());
        }
        b.insert("corners".into(), vec![c.a_en, c.a_ex, self.kr as f64, self.tl, self.cornea]); b.insert("axc".into(), self.axc.to_vec()); if let Some((r0, cr)) = &self.pocket { b.insert("pocket".into(), [&[*r0 as f64][..], &cr.iter().map(|&v| v as f64).collect::<Vec<_>>()[..]].concat()); }
        b.insert("v".into(), flat(&self.v)); b.insert("mrim".into(), flat(&self.mrim)); b.insert("er".into(), flat(&self.er)); b.insert("g0".into(), flat(&self.g0));
        b.insert("zraw".into(), self.zraw.concat()); b.insert("zin".into(), self.zin.concat());
        if let Some(cr) = &self.car { b.insert("car".into(), [&cr.c[..], &cr.e[..], &cr.v[..], &cr.ax[..], &[cr.span, cr.gap][..]].concat()); }
        let (ik, iv): (Vec<String>, Vec<f64>) = self.info.iter().map(|(k, v)| (k.clone(), *v)).unzip();
        b.insert(format!("info:{}", ik.join(",")), iv);
        b
    }
    fn from_bag(b: &Bag) -> Option<Armature> {
        let gv = |n: &str| b.get(n).cloned();
        let cn = gv("corners")?;
        let cols = Cols { th: gv("th")?, rho0: gv("rho0")?, wu: gv("wu")?, tip: gv("tip")?, nasal: gv("nasal")?, show: gv("show")?, rf: gv("rf")?, hol: gv("hol")?, rim: gv("rim")?, zc: gv("zc")?, a_en: cn[0], a_ex: cn[1], ..Default::default() };
        let car = gv("car").map(|v| Caruncle { c: [v[0], v[1], v[2]], e: [v[3], v[4], v[5]], v: [v[6], v[7], v[8]], ax: [v[9], v[10], v[11]], span: v[12], gap: v[13] });
        let (ik, iv) = b.iter().find(|(k, _)| k.starts_with("info:"))?;
        let info = ik[5..].split(',').filter(|s| !s.is_empty()).map(String::from).zip(iv.iter().copied()).collect();
        Some(Armature {
            v: unflat(&gv("v")?), cols, rho_e: gv("rho_e")?, wb: gv("wb")?, zr: gv("zr")?, mrim: unflat(&gv("mrim")?), trim: gv("trim")?, er: unflat(&gv("er")?),
            g0: unflat(&gv("g0")?), kr: cn[2] as usize, car, zlacus: gv("zlacus")?, zfloor: gv("zfloor")?, tl: cn[3], cornea: cn[4], bump_cb: gv("bump_cb")?, bump_cba: gv("bump_cba")?, axc: { let x = gv("axc")?; [x[0], x[1], x[2]] }, pocket: gv("pocket").map(|v| (v[0] as usize, v[1..].iter().map(|&q| q as usize).collect())),
            zraw: gv("zraw")?.chunks(NTH).map(|q| q.to_vec()).collect(), zin: gv("zin")?.chunks(NTH).map(|q| q.to_vec()).collect(), rgr: gv("rgr")?, info,
        })
    }
}

/// The parameters each stage reads: the carve's own two are kept out of the armature's and the moulding's keys, so a
/// change to them re-runs only the carve. `stage` picks the output and keys nothing.
fn pr_key(h: &mut Hasher, pr: &Pr, skip: &[&str]) {
    for (k, v) in pr { if !skip.contains(&k.as_str()) { h.str(k).f64s(&[*v]); } }
}

pub struct Built { pub arm: Armature, pub g: Vec<V3>, pub nr: usize, pub info: BTreeMap<String, f64>, pub timings: BTreeMap<String, f64>, pub cached: BTreeMap<String, bool>, pub sections: Vec<BTreeMap<String, f64>>, pub sheet_rows: usize }

/// eye_region.build's mould path from the head to the solved grid: armature, moulding, carving, each cached in `cache`
pub fn build(inp: &Input, cache: Option<&std::path::Path>) -> Built {
    use std::time::Instant;
    let pr = inp.pr;
    let mut timings = BTreeMap::new();
    let mut cached = BTreeMap::new();
    let mut ha = Hasher::new();
    ha.str(SOURCE).f64s(&flat(inp.v)).f64s(&inp.f.iter().flat_map(|t| t.iter().map(|&i| i as f64)).collect::<Vec<_>>()).f64s(&flat(inp.e)).f64s(&inp.c).f64s(&[inp.r, inp.side]);
    pr_key(&mut ha, pr, &["carveDepth", "carveRows", "stage", "liningAbd", "gazeAdd", "liningRows", "liningRmin", "liningGap", "liningIters", "liningSeed", "liningCarOvoid", "liningRest", "liningAA", "liningWAdh", "liningSelf", "liningAdhLag", "liningAdhLeaf", "liningLeafPlane", "liningSelfLag", "liningWSlide", "liningRminCur", "liningShear", "liningTuck"]);
    let ka = ha.hex();
    let file = |stage: &str, key: &str| cache.map(|d| d.join(format!("rs_{stage}_{key}.bin")));
    let t0 = Instant::now();
    let arm = match file("armature", &ka).and_then(|f| bag_read(&f)).and_then(|b| Armature::from_bag(&b)) {
        Some(a) => { cached.insert("armature".into(), true); a }
        None => {
            let a = armature(inp);
            if let Some(f) = file("armature", &ka) { let _ = bag_write(&f, &a.to_bag()); }
            cached.insert("armature".into(), false);
            a
        }
    };
    timings.insert("armature".into(), t0.elapsed().as_secs_f64());
    let (mut m, fixed, tens) = mould_setup(&arm, inp.c, inp.r, pr);
    let hinge = if m.soft { None } else { Some(m.kr) };
    let nr = m.nr;
    let t0 = Instant::now();
    let km = Hasher::new().str(&ka).str("mould").hex();
    let mut info = BTreeMap::new();
    // (mouldIters and carveIters are check knobs, not model values: test_eye_rs.py compares Python and Rust after a few
    // iterations, before the contact loop's own sensitivity sets in. Their defaults are eye_mould's 300 and 120)
    let (it_m, it_c) = (g(pr, "mouldIters", MOULD_ITERS as f64) as usize, g(pr, "carveIters", CARVE_ITERS as f64) as usize);
    let run_m = |m: &Mould| relax_soft(&m.g, nr, NTH, &fixed, m, hinge, it_m, RELAX_TOL, DAMP, tens);
    let gm = match file("mould", &km).and_then(|f| bag_read(&f)) {
        Some(b) => { cached.insert("mould".into(), true); info.extend(b.iter().filter(|(k, _)| k.starts_with("mould_")).map(|(k, v)| (k.clone(), v[0]))); unflat(&b["g"]) }
        None => {
            let (gq, ri) = run_m(&m);
            cached.insert("mould".into(), false);
            let mut b = Bag::new();
            b.insert("g".into(), flat(&gq));
            for (n, v) in [("mould_iterations", ri.iterations as f64), ("mould_worst_bend", ri.worst_bend), ("mould_free_points", ri.free_points as f64), ("mould_last_move", *ri.last_moves.last().unwrap_or(&0.0))] { b.insert(n.into(), vec![v]); info.insert(n.into(), v); }
            if let Some(f) = file("mould", &km) { let _ = bag_write(&f, &b); }
            gq
        }
    };
    timings.insert("mould".into(), t0.elapsed().as_secs_f64());
    let t0 = Instant::now();
    m.carve = carve_targets(&gm, m.kr, inp.c, pr);
    let mut hc = Hasher::new();
    hc.str(&km).str("carve").f64s(&[g(pr, "carveDepth", if g(pr, "pocket", 0.0) > 0.0 { 0.0 } else { CARVE_DEPTH }), g(pr, "carveRows", CARVE_ROWS)]);
    let kcv = hc.hex();
    let gc = match file("carve", &kcv).and_then(|f| bag_read(&f)) {
        Some(b) => { cached.insert("carve".into(), true); info.extend(b.iter().filter(|(k, _)| k.starts_with("carve_")).map(|(k, v)| (k.clone(), v[0]))); unflat(&b["g"]) }
        None => {
            let (gq, ri) = relax_soft(&gm, nr, NTH, &fixed, &m, hinge, it_c, RELAX_TOL, DAMP, tens);
            cached.insert("carve".into(), false);
            let mut b = Bag::new();
            b.insert("g".into(), flat(&gq));
            for (n, v) in [("carve_iterations", ri.iterations as f64), ("carve_worst_bend", ri.worst_bend), ("carve_last_move", *ri.last_moves.last().unwrap_or(&0.0))] { b.insert(n.into(), vec![v]); info.insert(n.into(), v); }
            if let Some(f) = file("carve", &kcv) { let _ = bag_write(&f, &b); }
            gq
        }
    };
    timings.insert("carve".into(), t0.elapsed().as_secs_f64());
    info.insert("fat_pad_max".into(), m.pad.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    info.insert("rows_crease_to_rim".into(), (m.ni - m.kr - 1) as f64);
    info.insert("rim_row".into(), m.ni as f64);
    let mut gout = if g(pr, "stage", 4.0) < 4.0 { gm } else { gc };
    let mut nr_out = nr;
    let mut sections = vec![];
    let mut sheet_rows = 0usize;
    if g(pr, "sleeve", 0.0) > 0.0 && g(pr, "lining", 0.0) > 0.0 && g(pr, "stage", 2.0) >= 2.0 {
        // the inner corner's lining, solved from its rules on the moulded lids' wet row (lining.rs), cached on its own
        let t0 = Instant::now();
        let mut hl = Hasher::new();
        hl.str(&kcv).str("lining").str(crate::lining::SOURCE).f64s(&gout[..NTH].iter().flat_map(|q| q.iter().copied()).collect::<Vec<_>>());
        for kq in ["liningAbd", "gazeAdd", "liningRows", "liningRmin", "liningGap", "liningIters", "liningSeed", "liningCarOvoid", "liningRest", "liningAA", "liningWAdh", "liningSelf", "liningAdhLag", "liningAdhLeaf", "liningLeafPlane", "liningSelfLag", "liningWSlide", "liningRminCur", "liningShear", "liningTuck"] { hl.str(kq).f64s(&[g(pr, kq, f64::NAN)]); }
        let kl = hl.hex();
        let bump = Bump::from_tables(&arm.bump_cb, &arm.bump_cba, arm.axc);
        let (rows, nl) = match file("lining", &kl).and_then(|f| bag_read(&f)) {
            Some(b) => {
                cached.insert("lining".into(), true);
                info.extend(b.iter().filter(|(k, _)| k.starts_with("lining_")).map(|(k, v)| (k.clone(), v[0])));
                let names: Vec<String> = b.keys().filter(|k| k.starts_with("sec:")).cloned().collect();
                for nm in names { let keys: Vec<&str> = nm[4..].split(',').collect(); for row in b[&nm].chunks(keys.len()) { sections.push(keys.iter().map(|k| k.to_string()).zip(row.iter().copied()).collect()); } }
                (unflat(&b["g"]), b["nl"][0] as usize)
            }
            None => {
                let li = crate::lining::solve(&crate::lining::LiningInput { wet: &gout[..NTH], cols: &arm.cols, er: &arm.er, c: inp.c, r: inp.r, bump: &bump, car: arm.car.as_ref(), zlacus: &arm.zlacus, pr });
                cached.insert("lining".into(), false);
                let mut b = Bag::new();
                b.insert("g".into(), flat(&li.g)); b.insert("nl".into(), vec![li.nl as f64]);
                for (k, v) in &li.info { b.insert(k.clone(), vec![*v]); info.insert(k.clone(), *v); }
                if let Some(s0) = li.sections.first() {
                    let keys: Vec<String> = s0.keys().cloned().collect();
                    b.insert(format!("sec:{}", keys.join(",")), li.sections.iter().flat_map(|s| keys.iter().map(|k| s[k]).collect::<Vec<_>>()).collect());
                }
                sections = li.sections;
                if let Some(f) = file("lining", &kl) { let _ = bag_write(&f, &b); }
                (li.g, li.nl)
            }
        };
        let mut gg: Vec<V3> = vec![];
        for k in (1..nl).rev() { gg.extend_from_slice(&rows[k * NTH..(k + 1) * NTH]); }      // (innermost first; the wet row is the lid's own row 0)
        gg.extend_from_slice(&gout);
        gout = gg;
        nr_out += nl - 1;
        sheet_rows = nl - 1;
        timings.insert("lining".into(), t0.elapsed().as_secs_f64());
    }
    // the uncoupled sheet (sleeve=1, couple=0) is laid on after the solve
    let sleeve_on = g(pr, "sleeve", 0.0) > 0.0 && g(pr, "stage", 2.0) >= 2.0;
    if sleeve_on && arm.car.is_none() && sheet_rows == 0 {
        let bump = Bump::from_tables(&arm.bump_cb, &arm.bump_cba, arm.axc);
        let mut s = sleeve(&gout[..NTH], &arm.cols, &arm.er, inp.c, inp.r, &bump, true, g(pr, "plicaEdge", 0.0) > 0.0);
        s.extend_from_slice(&gout);
        gout = s;
        nr_out += SLEEVE_ROWS;
    }
    Built { arm, g: gout, nr: nr_out, info, timings, cached, sections, sheet_rows }
}
