//! The inner corner's lining, solved from rules and not shaped (EXPERIMENTAL, `lining=1`, with sleeve=1). John
//! 2026-12-18: "stop shaping by hand find what constraints matter", "give it to the rust solver".
//!
//! One closed sheet per ring column, from the lid's wet row (fixed: the mucocutaneous junction, the line of Marx,
//! Knop et al. 2011) inward over the lacus and the caruncle, onto the eyeball, to an attachment row on the ball where
//! the sheet joins the ball's own white (fixed). Nothing in it is placed: the rules below find it.
//!
//! 1. Slack. The conjunctiva at the inner corner is the reserve the eye turns on: in abduction the ball carries the
//!    attachment row away from the corner by r times the angle, and the plica "permits greater rotation of the globe"
//!    (Duane's Foundations, vol. 2 ch. 2, Dartt 2006). So each column's rest length is its laid path plus
//!    r * radians(liningAbd + gazeAdd) * max(-cos theta, 0): the arc the attachment row travels about the vertical
//!    axis, felt along the column. liningAbd (the abduction at which the sheet is just taut) has no measured value:
//!    EXPERIMENTAL, default LINING_ABD. gazeAdd turns the eye for the check (adduction +, abduction -). Duane's
//!    Foundations vol. 1 ch. 29: a cul-de-sac about 2 mm deep in adduction, practically none in abduction.
//!    The slack is shared evenly along the column's run on the ball; where it folds is the solve's.
//! 2. Contacts, one-sided: the eyeball (r plus the cornea's bump), the caruncle's mass (eye_region's ellipsoid, sized
//!    from the lid gap), the lacus's floor, and the sheet itself (two leaves of a fold stay SELF_GAP apart).
//! 3. Anchors: the wet row and the attachment row; the caruncle and the crest-hung corner seat do not move.
//! 4. Tears: no concave crease sharper than LINING_RMIN (the tear meniscus, 0.27 to 0.34 mm: Wang, Palakuru and
//!    Aquavella 2008), and a light bending stiffness so the joins are smooth.
//! 5. Rows: LINING_ROWS from the wet row to the attachment, about 0.15 mm apart at the corner, so a fold resolves.
//!
//! Method: projective dynamics (Bouaziz, Martin, Liu, Kavan and Pauly 2014, "Projective Dynamics: Fusing Constraint
//! Projections for Fast Simulation"), quasi-static: every constraint is a weighted squared distance to its projection,
//! the local step projects each one, the global step solves one fixed sparse system (factored once, faer's Cholesky).
//! Contacts are always present and project to the point itself when they are not violated, so the matrix never changes.
use crate::eye::{angd, sm, surf, Bump, Caruncle, Cols, Pr, V3, g};
use crate::Spd;
use std::collections::BTreeMap;

pub const SOURCE: &str = include_str!("lining.rs");
pub const LINING_ROWS: usize = 64; // rows from the wet row to the attachment, both ends included
pub const LINING_ABD: f64 = 9.5; // degrees (EXPERIMENTAL): the abduction at which the sheet is just taut. r 12 mm gives 2.0 mm of slack at the corner, half the 4 mm a 2 mm deep two-leaved pocket takes (Duane vol. 1 ch. 29), as primary gaze lies between adduction and abduction
pub const SELF_GAP: f64 = 0.2; // mm: the least distance between the fold's two leaves. The bulbar conjunctiva with Tenon's layer is 0.19 to 0.57 mm (OCT, 48 people, Howlett, Vahdani and Rossiter 2014, J Curr Glaucoma Pract 8:63); the low end, as the plica has no Tenon's under it (E)
pub const LINING_RMIN: f64 = 0.3; // mm, the tear meniscus's radius: no concave crease sharper (Wang, Palakuru and Aquavella 2008: height 0.27 to 0.34 mm)
pub const LINING_ITERS: usize = 1500;
pub const TUCK_FADE: f64 = 0.15; // mm (E): the height off the ball by which the drawn sheet is its own again (the margin's FILM)
pub const GAUGE_DS: f64 = 0.05; // mm: the arc step the crease radius is read at, six to a 0.3 mm radius
pub const LINING_TOL: f64 = 2e-6; // mm per iteration
// the constraints' weights (E: only their ratios matter; contacts and the radius far above stretch, bending light)
pub const W_STRETCH: f64 = 1.0;
pub const W_SHEAR: f64 = 0.0; // (EXPERIMENTAL, off: tried at W_STRETCH / 3, the folds across columns stayed and the solve stopped settling)
// bending against stretch from thin-plate theory (Timoshenko and Woinowsky-Krieger, Theory of Plates and Shells, ch. 1):
// per edge of length h along a column, stretch costs (E t / 2h) dl^2 and bending (D / 2h^3) |lap|^2 with
// D = E t^3 / 12(1 - nu^2), so w_bend / w_stretch = t^2 / (12 (1 - nu^2) h^2). t = SELF_GAP (the sheet's thickness, Howlett
// 2014), nu = 0.5 (soft tissue is nearly incompressible, Fung, Biomechanics, 1993). Per column, from its own laid h.
pub const NU: f64 = 0.5;
// The ball carries its conjunctiva: the bulbar conjunctiva lies loosely on Tenon's capsule and is fused to it near the
// limbus (StatPearls, "Anatomy, Head and Neck, Eye Conjunctiva", NBK519502), so as the globe turns the sheet on it goes
// with it and the reserve gathers where the sheet leaves the ball, at the plica (Duane vol. 2 ch. 2). So the slack is
// put on the free run only: from the wet row across the lacus and the caruncle to PLICA_W (2 mm, PMC3566239) onto the
// ball; past that each point is tied to its laid place on the ball with W_TIE (E: "loose" has no measured stiffness).
pub const W_TIE: f64 = 1.0;
// The free run's points that lie wet on the ball are not on ice: the bulbar conjunctiva lies on Tenon's capsule through
// loose connective tissue (StatPearls NBK519502). Without it nothing held the sheet against sliding along the ball, the
// slowest mode of the solve: 4000 and 12000 steps differed by 0.32 mm, all of it slide. W_SLIDE ties such a point back
// toward its laid place along the ball only (EXPERIMENTAL: no measured shear stiffness of that layer. At 0.05 of the
// sheet's stretch weight 1500 steps land within 0.08 mm (p99) of a 12000-step solve, against 0.40 with none, and the
// pocket, the fold and the lifted band are unchanged to 0.02 mm, so the slack still gathers into the fold).
pub const W_SLIDE: f64 = 0.05;
// Tear-film adhesion: wet surfaces closer than a meniscus's height are drawn together by its capillary bridge, so the
// fold lies down on the ball and its two leaves close into a pocket instead of standing up as a blister.
// CAPTURE = the meniscus's height, 0.3 mm (Wang, Palakuru and Aquavella 2008); W_ADH (E: no measured stiffness).
pub const CAPTURE: f64 = 0.3;
pub const W_ADH: f64 = 1.0;
// The tear film's bridges are found once per candidate rebuild and held between rebuilds, the way contact sets are held
// fixed through a frame's solver iterations (Macklin, Mueller, Chentanez and Kim 2014, "Unified Particle Physics for
// Real-Time Applications", ACM TOG 33(4)), so the local/global step minimises one energy between rebuilds. A bridge
// forms within CAPTURE and holds until it stretches past RUPTURE: liquid bridges break at a larger gap than they form at
// (the hysteretic capillary model of wet DEM: Lian, Thornton and Adams 1993; Willett et al. 2000; Roy, Luding and
// Weinhart 2016, "Micro-macro transition and simplified contact models for wet granular materials"). Before this the
// target was picked afresh at every step and flipped between the ball and a leaf, and the solve never settled.
// RUPTURE (EXPERIMENTAL: the rupture gap is (1 + theta/2) V^(1/3), and the tear bridge's volume is not measured).
pub const RUPTURE: f64 = 2.0 * CAPTURE;
// A self-contact's partner is held from one candidate rebuild to the next (CAND_EVERY steps), so it is looked for this
// far past the gap: as far as a point moves in those steps early in the solve (about 0.01 mm a step, measured).
pub const SC_REACH: f64 = 0.1;
// The caruncle's own shape (John 2026-12-19: "the groove is correct, the ball is not"). eye_region sizes its mass to
// fit the lids' gap, so its three half-axes come out nearly equal (1.62, 1.72, 1.62 mm on the Warden): a ball. It is
// "a soft, pink, ovoid body, about 5 mm high and 3 mm broad" (Levy et al. 2009, Eye 23:1004, doi 10.1038/eye.2008.316),
// standing about 1.5 mm out of the lacus (CAR_STAND, Valencia 2019). The lining's caruncle takes those axes about the
// same centre; its top and bottom run under the lids' margins where the lacus is lower than 5 mm. `liningCarOvoid`.
pub const CAR_HIGH: f64 = 5.0;
pub const CAR_BROAD: f64 = 3.0;
// The plica is one fold, not one per column: "a semilunar fold of conjunctiva that lies lateral and slightly posterior
// to the caruncle", "more or less vertical", its free border concave and lateral, a cul-de-sac about 2 mm deep in
// adduction and practically none in abduction (Entokey, "Conjunctiva", after Duane's), joining the upper and lower
// fornices (IMAIOS e-Anatomy). Its stroma holds fat and smooth muscle in loose connective tissue (ibid.), so it is
// thicker than the bulbar sheet: PLICA_T = 0.57 mm, the top of the conjunctiva-with-Tenon's range (Howlett 2014),
// as no measurement of the plica's own thickness was found (E). Used for its bending only; the leaves' gap stays SELF_GAP.
pub const PLICA_T: f64 = 0.57;
pub const AA_M: usize = 6; // Anderson's window (Peng et al. 2018 use 5 to 6); liningAA=0 turns it off
pub const SEAT_TOL: f64 = 0.02; // mm: a laid point this close to the caruncle or the lacus's floor lies on it
pub const LINING_RAMP: usize = 600; // iterations over which the slack is let in (continuation: the buckle is chosen while the slack is small)
pub const CAND_EVERY: usize = 10; // self-contact candidates rebuilt this often (iterations)
pub const W_RMIN: f64 = 20.0;
pub const W_CONTACT: f64 = 50.0;

pub struct LiningInput<'a> {
    pub wet: &'a [V3], pub cols: &'a Cols, pub er: &'a [V3], pub c: V3, pub r: f64, pub bump: &'a Bump, pub car: Option<&'a Caruncle>,
    pub zlacus: &'a [f64], pub pr: &'a Pr,
}

pub struct Lining { pub g: Vec<V3>, pub laid: Vec<V3>, pub nl: usize, pub info: BTreeMap<String, f64>, pub sections: Vec<BTreeMap<String, f64>> }

fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn mul(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm(a: V3) -> f64 { dot(a, a).sqrt() }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
const EZ: V3 = [0.0, 0.0, 1.0];

/// a small dense solve (Gaussian elimination, partial pivoting); None when singular
fn small_solve(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> = a.iter().zip(b).map(|(r, &v)| { let mut r = r.clone(); r.push(v); r }).collect();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).unwrap())?;
        if m[p][c].abs() < 1e-300 { return None; }
        m.swap(c, p);
        for r in c + 1..n { let f = m[r][c] / m[c][c]; for k in c..=n { m[r][k] -= f * m[c][k]; } }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() { let mut v = m[c][n]; for k in c + 1..n { v -= m[c][k] * x[k]; } x[c] = v / m[c][c]; }
    if x.iter().all(|v| v.is_finite()) { Some(x) } else { None }
}

/// the laid sheet (rows from the wet row in), the run each column has, and where each laid point stands off the ball
pub fn laid(inp: &LiningInput, nl: usize) -> (Vec<V3>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<V3>) {
    use crate::eye::k::*;
    let (c, r, cols) = (inp.c, inp.r, inp.cols);
    let nt = NTH;
    let rf = LACUS_ROUND;
    let mut off = vec![0.0; nt];
    for i in 0..nt {
        let (zc, rho0) = (cols.zc[i], cols.rho0[i]);
        let ph1 = ((zc + rf) / (r + rf)).clamp(-1.0, 1.0).acos();
        let sb = r * ph1;
        let rhoc = (r + rf) * ph1.sin();
        let p0 = (rho0 / r).min(1.0).asin();
        let onb = p0 < ph1 && rho0 < r;
        let onf = !onb && rho0 < rhoc;
        let s0 = if onb { r * p0 } else if onf { r * ph1 + rf * (ph1 - ((rhoc - rho0) / rf).clamp(-1.0, 1.0).asin()) } else { r * ph1 + rf * ph1 + rho0 - rhoc };
        off[i] = (s0 - sb).max(0.0);
    }
    let offs = crate::eye::ring_smooth(&off, 6.0);
    let mut lend = vec![0.0; nt];
    let mut dw = vec![[0.0; 3]; nt];
    for i in 0..nt {
        let d_en = angd(cols.th[i], cols.a_en);
        let pl = (-(d_en / PLICA_HALF).powi(2)).exp();
        let pw = (pl * sm(0.3, 1.5, off[i])).max(pl * sm(0.0, 0.5, offs[i]));
        lend[i] = MENISCUS + SLEEVE_LAP + off[i] + PLICA_W * pw;      // (the attachment row where the old sheet joined the ball's white)
        let (ro0, z0, n0r, n0z) = surf(0.0, cols.rho0[i], cols.zc[i], r);
        let f0 = FILM + if (ro0.hypot(z0) - r).abs() < 1e-6 { inp.bump.at_col(inp.er[i], ro0, z0) } else { 0.0 };
        dw[i] = sub(inp.wet[i], add(add(c, mul(inp.er[i], ro0 + f0 * n0r)), mul(EZ, z0 + f0 * n0z)));
    }
    let mut pts = Vec::with_capacity(nl * nt);
    let mut hl = Vec::with_capacity(nl * nt);
    let mut nrm = Vec::with_capacity(nl * nt);
    for k in 0..nl {
        let u = k as f64 / (nl - 1) as f64;
        for i in 0..nt {
            let l = u * lend[i];
            let (ro, z, nr, nz) = surf(-l, cols.rho0[i], cols.zc[i], r);
            let h = FILM * (1.0 - sm(0.0, MENISCUS, l)) - SLEEVE_TUCK * sm(lend[i] - 0.6, lend[i], l);      // (off the ball across the tear film at the margin, on it after the meniscus, under it at the attachment: the ball's white takes over)
            let bmp = if (ro.hypot(z) - r).abs() < 1e-6 { inp.bump.at_col(inp.er[i], ro, z) } else { 0.0 };
            let p = add(add(add(c, mul(inp.er[i], ro + (h + bmp) * nr)), mul(EZ, z + (h + bmp) * nz)), mul(dw[i], 1.0 - sm(0.0, 1.0, l)));
            pts.push(if k == 0 { inp.wet[i] } else { p });
            hl.push(h.min(0.0));
            nrm.push(add(mul(inp.er[i], nr), mul(EZ, nz)));
        }
    }
    (pts, lend, off, hl, nrm)
}

pub fn solve(inp: &LiningInput) -> Lining {
    use crate::eye::k::NTH;
    let nt = NTH;
    let pr = inp.pr;
    let nl = g(pr, "liningRows", LINING_ROWS as f64) as usize;
    let (mut x0, lend, off, hl, nrm0) = laid(inp, nl);
    let car_ov: Option<Caruncle> = inp.car.map(|cr| {
        let mut c2 = cr.clone();
        if g(pr, "liningCarOvoid", 1.0) > 0.0 { c2.ax = [0.5 * CAR_BROAD, 0.5 * CAR_HIGH, crate::eye::k::CAR_STAND]; }
        c2
    });
    let car_ref = car_ov.as_ref();
    let (c, r) = (inp.c, inp.r);
    let id = |k: usize, i: usize| k * nt + (i % nt);
    let n = nl * nt;
    let fixed: Vec<bool> = (0..n).map(|q| q / nt == 0 || q / nt == nl - 1).collect();
    // anchors (rule 4): the sheet over the caruncle lies on it (laid points inside it go to its surface) and the sheet
    // on the lacus's floor (the crest-hung corner seat) stays seated: both are tied where they lie
    let mut seated = vec![false; n];
    let mut on_car = 0usize;
    for q in 0..n {
        if fixed[q] { continue; }
        if let Some(cr) = car_ref {
            let qc = sub(x0[q], cr.c);
            let sv = [dot(qc, cr.e) / cr.ax[0], dot(qc, cr.v) / cr.ax[1], qc[2] / cr.ax[2]];
            let sn = norm(sv);
            // drape, not project: a laid point inside the mass rises along the floor's normal (+z) to the mass's top,
            // z = zc + h sqrt(1 - (e/a)^2 - (v/b)^2), a graph over the floor, so neighbours stay neighbours. (A radial
            // projection from the centre threw points near it far apart: row edges of 0.45 mm torn to 3.8 mm.)
            if sn < 1.0 { let fp = 1.0 - sv[0] * sv[0] - sv[1] * sv[1]; if fp > 0.0 { x0[q][2] = cr.c[2] + cr.ax[2] * fp.sqrt(); on_car += 1; } }
            if sn < 1.0 + SEAT_TOL / cr.ax[0].min(cr.ax[1]).min(cr.ax[2]) { seated[q] = true; }
        }
        if x0[q][2] - inp.zlacus[q % nt] < SEAT_TOL { seated[q] = true; }
    }
    // rest lengths: along the column the laid edge plus the slack shared over the column's run on the ball; across, as laid
    let abd = g(pr, "liningAbd", LINING_ABD) + g(pr, "gazeAdd", 0.0);
    let mut rest_col = vec![0.0; (nl - 1) * nt];
    let mut slack = vec![0.0; nt];
    let mut extra_col = vec![0.0; (nl - 1) * nt];
    let mut tied = vec![false; n];
    let seed_mode = g(pr, "liningSeed", 3.0) as i64;      // 0 none, 1 blister (the first clamped buckling mode), 2 folded over per column, 3 one crescent (the plica)
    let seed = seed_mode > 0;
    let mut runs = vec![(0usize, 0usize); nt];
    let mut xs = x0.clone();
    // The rest state from the ball's own turn (John 2026-12-19: "multi dimen deformed ... solve the outer creases as
    // well"). The ball turns about its vertical axis; the sheet it carries (past the free run) goes with it, and the free
    // run between the seat and the ball is drawn out between them. The sheet is just taut at liningAbd of abduction
    // (plus gazeAdd), so its rest state is the laid sheet with its carried part turned by that angle and the free run
    // blended across: its edges along AND across the columns take their rest lengths from that, so the slack it has in
    // the gaze being solved is two-dimensional (the horns of the crescent above and below the corner shorten across the
    // columns too, where a slack set along each column alone could only fold radially). `liningRest` (1; 0 = the old
    // per-column slack r * angle * max(-cos th, 0)).
    let rot_rest = g(pr, "liningRest", 1.0) > 0.0;
    let ien = (0..nt).min_by(|&a, &b| angd(inp.cols.th[a], inp.cols.a_en).partial_cmp(&angd(inp.cols.th[b], inp.cols.a_en)).unwrap()).unwrap();
    let side = if inp.er[ien][0] < 0.0 { 1.0 } else { -1.0 };      // (the nasal corner is at -x on the right eye)
    let xr: Vec<V3> = (0..n).map(|q| {
        let (k, i) = (q / nt, q % nt);
        let l = k as f64 / (nl - 1) as f64 * lend[i];
        let fe = off[i] + crate::eye::k::MENISCUS + crate::eye::k::PLICA_W;
        let w = if seated[q] || k == 0 { 0.0 } else { sm(off[i], fe, l) };
        // only the corner's sheet is carried taut against the turn: elsewhere the turn's reserve is the upper and lower
        // fornices, outside this sheet ("the fornices ... permit free movement of the globe", Duane's vol. 2 ch. 2), so
        // the plica's window (PLICA_HALF either side of the corner) weights it, and the crescent's horns run out into them
        let pl = (-(angd(inp.cols.th[i], inp.cols.a_en) / crate::eye::k::PLICA_HALF).powi(2)).exp();
        let a = side * (abd * w * pl).to_radians();
        let d = sub(x0[q], c);
        add(c, [d[0] * a.cos() + d[2] * a.sin(), d[1], -d[0] * a.sin() + d[2] * a.cos()])
    }).collect();
    for i in 0..nt {
        let th = inp.cols.th[i].to_radians();
        slack[i] = r * abd.to_radians() * (-th.cos()).max(0.0);
        let free_end = off[i] + crate::eye::k::MENISCUS + crate::eye::k::PLICA_W;
        let on: Vec<bool> = (0..nl - 1).map(|k| { let l = (k as f64 + 0.5) / (nl - 1) as f64 * lend[i]; l > crate::eye::k::MENISCUS && l < free_end && !seated[id(k, i)] && !seated[id(k + 1, i)] }).collect();
        for k in 1..nl - 1 { if (k as f64) / (nl - 1) as f64 * lend[i] >= free_end || seated[id(k, i)] { tied[id(k, i)] = true; } }
        // the seed (rule 2 made a shape): the free run's longest stretch buckles in its first clamped mode,
        // w = A (1 - cos 2 pi s / Lf) / 2 along the laid normal, the Euler mode of a strip clamped at both ends and the
        // blister of buckle-driven delamination (Hutchinson and Suo 1992, Adv. Appl. Mech. 29:63). Its extra length,
        // int w'^2 / 2 ds = A^2 pi^2 / 4 Lf, is the slack: A = 2 sqrt(slack Lf) / pi.
        let (mut best, mut cur) = ((0usize, 0usize), (0usize, 0usize));
        for k in 0..nl - 1 {
            if on[k] { if cur.1 == 0 { cur = (k, 1); } else { cur.1 += 1; } if cur.1 > best.1 { best = cur; } } else { cur = (0, 0); }
        }
        runs[i] = best;
        let (k0, m) = best;
        if rot_rest {
            slack[i] = (k0..k0 + m).map(|k| norm(sub(xr[id(k + 1, i)], xr[id(k, i)])) - norm(sub(x0[id(k + 1, i)], x0[id(k, i)]))).sum::<f64>().max(0.0);
        }
        if seed_mode == 2 && m >= 3 && slack[i] > 1e-6 {
            // the plica's own shape: the slack lies folded over on the ball, a flap over a pocket. Duane's (vol. 1 ch. 29)
            // gives the plica as a fold whose free, concave border faces the cornea, with a cul-de-sac behind it about
            // 2 mm deep in adduction. A sheet with slack S folded flat in a Z takes S as two extra leaves of length p = S / 2,
            // so the pocket is S / 2 deep (2 mm at the 4.1 mm of adduction). The leaves lie on the ball one thickness apart
            // (SELF_GAP): the top leaf runs from the ball's edge toward the cornea to the free border, the middle leaf back
            // to the pocket's floor, the bottom leaf out again on the ball. Material is spread evenly over the run on the ball.
            let kb = (k0..=k0 + m).find(|&k| k as f64 / (nl - 1) as f64 * lend[i] >= off[i]).unwrap_or(k0 + m);
            let ke = k0 + m;
            if ke >= kb + 3 {
                let mut tl = vec![0.0; ke - kb + 1];
                for k in kb..ke { tl[k + 1 - kb] = tl[k - kb] + norm(sub(x0[id(k + 1, i)], x0[id(k, i)])); }
                let lb = tl[ke - kb];
                let p = (0.5 * slack[i]).min(0.9 * lb);
                let at = |t: f64| -> V3 {
                    let t = t.clamp(0.0, lb);
                    let mut j = 0;
                    while j + 1 < tl.len() - 1 && tl[j + 1] < t { j += 1; }
                    let f = ((t - tl[j]) / (tl[j + 1] - tl[j]).max(1e-12)).clamp(0.0, 1.0);
                    add(mul(x0[id(kb + j, i)], 1.0 - f), mul(x0[id(kb + j + 1, i)], f))
                };
                for k in kb + 1..ke {
                    let sg = tl[k - kb] * (lb + 2.0 * p) / lb;
                    let gg = g(pr, "liningGap", SELF_GAP); let (t, h) = if sg < p { (sg, 2.0 * gg) } else if sg < 2.0 * p { (2.0 * p - sg, gg) } else { (sg - 2.0 * p, 0.0) };
                    let pt = at(t);
                    let d = sub(pt, c);
                    xs[id(k, i)] = add(pt, mul(d, h / norm(d)));
                }
                runs[i] = (kb, ke - kb);
            }
        } else if seed_mode == 1 && m >= 3 && slack[i] > 1e-6 {
            let mut sarc = vec![0.0; m + 1];
            for j in 0..m { sarc[j + 1] = sarc[j] + norm(sub(x0[id(k0 + j + 1, i)], x0[id(k0 + j, i)])); }
            let lf = sarc[m];
            let a = 2.0 * (slack[i] * lf).sqrt() / std::f64::consts::PI;
            for j in 1..m {
                let q = id(k0 + j, i);
                let w = 0.5 * a * (1.0 - (2.0 * std::f64::consts::PI * sarc[j] / lf).cos());
                xs[q] = add(x0[q], mul(nrm0[q], w));
            }
        }
        let lon: f64 = (0..nl - 1).filter(|&k| on[k]).map(|k| norm(sub(x0[id(k + 1, i)], x0[id(k, i)]))).sum();
        let lon = lon.max(1e-9);
        for k in 0..nl - 1 {
            let e = norm(sub(x0[id(k + 1, i)], x0[id(k, i)]));
            if rot_rest {
                rest_col[k * nt + i] = norm(sub(xr[id(k + 1, i)], xr[id(k, i)]));
                extra_col[k * nt + i] = 0.0;
            } else {
                rest_col[k * nt + i] = e;
                extra_col[k * nt + i] = if on[k] && lon > 1e-9 { e * slack[i] / lon } else { 0.0 };
            }
        }
    }
    let rest_row: Vec<f64> = (0..n).map(|q| { let (k, i) = (q / nt, q % nt); let xx = if rot_rest { &xr } else { &x0 }; norm(sub(xx[id(k, i + 1)], xx[id(k, i)])) }).collect();
    let hcol: Vec<f64> = (0..nt).map(|i| lend[i] / (nl - 1) as f64).collect();
    let tk = g(pr, "liningGap", SELF_GAP);
    let tpl: Vec<f64> = (0..nt).map(|i| { let pl = (-(angd(inp.cols.th[i], inp.cols.a_en) / crate::eye::k::PLICA_HALF).powi(2)).exp(); tk + (PLICA_T - tk) * pl }).collect();
    let wb: Vec<f64> = (0..nt).map(|i| W_STRETCH * tpl[i] * tpl[i] / (12.0 * (1.0 - NU * NU) * hcol[i] * hcol[i])).collect();
    let wb_row: Vec<f64> = (0..n).map(|q| { let h = rest_row[q].max(1e-6); let t = tpl[q % nt]; W_STRETCH * t * t / (12.0 * (1.0 - NU * NU) * h * h) }).collect();
    // the constraints, each a small stencil: (points, coefficients); weights below
    struct Con { p: Vec<usize>, a: Vec<f64>, w: f64 }
    let mut cons: Vec<Con> = vec![];
    let mut kind: Vec<u8> = vec![];      // 0 stretch col, 1 stretch row, 2 bend col, 3 rmin col, 4 bend row, 5 contact, 6 tie to the ball
    for k in 0..nl - 1 { for i in 0..nt { cons.push(Con { p: vec![id(k, i), id(k + 1, i)], a: vec![-1.0, 1.0], w: W_STRETCH }); kind.push(0); } }
    for k in 1..nl - 1 { for i in 0..nt { cons.push(Con { p: vec![id(k, i), id(k, i + 1)], a: vec![-1.0, 1.0], w: W_STRETCH }); kind.push(1); } }
    // shear: both diagonals of every quad (the sheet's in-plane shear stiffness; without it a column slid a row's length
    // along its neighbour, 0.05 mm, and the thin quads between them flipped: 170 degree "folds" across the columns at the
    // corner, measured). An isotropic sheet's shear modulus is E / 2(1 + nu), a third of E at nu = 0.5 (Fung 1993), so
    // the diagonals take W_SHEAR = W_STRETCH / 3 (the lattice-to-continuum factor is not derived: EXPERIMENTAL)
    let w_shear = g(pr, "liningShear", W_SHEAR);
    let mut diag: Vec<(usize, f64)> = vec![];      // (the constraint's column edge, its rest length squared less that edge's)
    if w_shear > 0.0 {
        let xx = if rot_rest { &xr } else { &x0 };
        for k in 0..nl - 1 { for i in 0..nt {
            for (p0, p1) in [(id(k, i), id(k + 1, i + 1)), (id(k, i + 1), id(k + 1, i))] {
                let d0 = norm(sub(xx[p1], xx[p0]));
                let qc = id(k, i);
                diag.push((qc, d0 * d0 - rest_col[qc] * rest_col[qc]));
                cons.push(Con { p: vec![p0, p1], a: vec![-1.0, 1.0], w: w_shear }); kind.push(9);
            }
        } }
    }
    let diag_at: Vec<usize> = { let mut v = vec![usize::MAX; kind.len()]; let mut j = 0; for (ci, &kd) in kind.iter().enumerate() { if kd == 9 { v[ci] = j; j += 1; } } v };
    for k in 1..nl - 1 { for i in 0..nt {
        cons.push(Con { p: vec![id(k - 1, i), id(k, i), id(k + 1, i)], a: vec![1.0, -2.0, 1.0], w: wb[i] }); kind.push(2);
        cons.push(Con { p: vec![id(k - 1, i), id(k, i), id(k + 1, i)], a: vec![1.0, -2.0, 1.0], w: W_RMIN }); kind.push(3);
        cons.push(Con { p: vec![id(k, i + nt - 1), id(k, i), id(k, i + 1)], a: vec![1.0, -2.0, 1.0], w: wb_row[id(k, i)] }); kind.push(4);
    } }
    for q in 0..n { if !fixed[q] { cons.push(Con { p: vec![q], a: vec![1.0], w: W_CONTACT }); kind.push(5); } }
    let mut onrun = vec![false; n];
    for i in 0..nt { let (k0, m) = runs[i]; if m >= 3 { for k in k0 + 1..k0 + m { onrun[id(k, i)] = true; } } }
    let w_adh = g(pr, "liningWAdh", W_ADH);
    if w_adh > 0.0 { for q in 0..n { if onrun[q] && !fixed[q] { cons.push(Con { p: vec![q], a: vec![1.0], w: w_adh }); kind.push(7); } } }
    for q in 0..n { if tied[q] && !fixed[q] { cons.push(Con { p: vec![q], a: vec![1.0], w: W_TIE }); kind.push(6); } }
    let w_slide = g(pr, "liningWSlide", W_SLIDE);
    if w_slide > 0.0 && w_adh > 0.0 { for q in 0..n { if onrun[q] && !fixed[q] && !tied[q] { cons.push(Con { p: vec![q], a: vec![1.0], w: w_slide }); kind.push(8); } } }
    // the global matrix over the free points: sum w A'A
    let mut fpos = vec![usize::MAX; n];
    let free: Vec<usize> = (0..n).filter(|&q| !fixed[q]).collect();
    for (a, &q) in free.iter().enumerate() { fpos[q] = a; }
    let nf = free.len();
    let mut trip: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for cn in &cons {
        for (ia, &pa) in cn.p.iter().enumerate() {
            if fixed[pa] { continue; }
            for (ib, &pb) in cn.p.iter().enumerate() {
                if fixed[pb] { continue; }
                *trip.entry((fpos[pb], fpos[pa])).or_insert(0.0) += cn.w * cn.a[ia] * cn.a[ib];
            }
        }
    }
    let mut col_ptr = vec![0usize; nf + 1];
    let mut row_idx = vec![];
    let mut vals = vec![];
    for ((cc, rr), v) in trip { col_ptr[cc + 1] += 1; row_idx.push(rr); vals.push(v); }
    for j in 0..nf { col_ptr[j + 1] += col_ptr[j]; }
    let mut spd = Spd::analyse(nf, col_ptr, row_idx).expect("lining pattern");
    spd.factor(&vals).expect("lining system");
    // with the seed the slack is in the shape already: put the extra length on the seeded run, no ramp
    if seed && !rot_rest {
        for i in 0..nt {
            let (k0, m) = runs[i];
            for k in 0..nl - 1 { extra_col[k * nt + i] = 0.0; }
            if m >= 3 { for k in k0..k0 + m { extra_col[k * nt + i] = norm(sub(xs[id(k + 1, i)], xs[id(k, i)])) - rest_col[k * nt + i]; } }
        }
    }
    if seed_mode == 3 {
        // one crescent: every column's run on the ball, measured from where the sheet meets the ball (t = l - off, a
        // continuous field), folds by the same rule, with the pocket p smoothed round the ring, so the free border is
        // one curve from the upper fornix to the lower and neighbouring columns stay on the same leaf. The leaves' turns
        // are rounded over one leaf gap.
        let lb = crate::eye::k::MENISCUS + crate::eye::k::PLICA_W;
        let pp = crate::eye::ring_smooth(&slack, 6.0);
        let gg = g(pr, "liningGap", SELF_GAP);
        let st = |a: f64, b: f64, v: f64| { let u = ((v - a) / (b - a)).clamp(0.0, 1.0); u * u * (3.0 - 2.0 * u) };
        for i in 0..nt {
            let p = (0.5 * pp[i]).min(0.9 * lb);
            if p < 0.05 { continue; }
            let at = |l: f64| -> V3 {
                let u = (l / lend[i] * (nl - 1) as f64).clamp(0.0, (nl - 1) as f64);
                let k = (u.floor() as usize).min(nl - 2);
                let f = u - k as f64;
                add(mul(x0[id(k, i)], 1.0 - f), mul(x0[id(k + 1, i)], f))
            };
            for k in 1..nl - 1 {
                let q = id(k, i);
                if seated[q] { continue; }
                let t = k as f64 / (nl - 1) as f64 * lend[i] - off[i];
                if t <= 0.0 || t >= lb { continue; }
                let sg = t * (lb + 2.0 * p) / lb;
                let tt = if sg < p { sg } else if sg < 2.0 * p { 2.0 * p - sg } else { sg - 2.0 * p };
                let h = gg * (2.0 - st(p - gg, p + gg, sg) - st(2.0 * p - gg, 2.0 * p + gg, sg)) * st(0.0, 0.3, sg);
                let pt = at(off[i] + tt);
                let d = sub(pt, c);
                xs[q] = add(pt, mul(d, h / norm(d)));
            }
        }
    }
    let mut x = xs.clone();
    let rmin = g(pr, "liningRmin", LINING_RMIN);
    let gap = g(pr, "liningGap", SELF_GAP);
    let car = car_ref;
    let mut rhs = vec![0.0; 3 * nf];
    let mut it_done = 0;
    let mut last = 0.0;
    let iters = g(pr, "liningIters", LINING_ITERS as f64) as usize;
    let mut proj: Vec<V3> = vec![[0.0; 3]; cons.len()];
    let mut cand: Vec<Vec<usize>> = vec![vec![]; n];
    let ramp = if seed { 1 } else { LINING_RAMP.min(iters.max(1)) };
    let (mut t_cand, mut t_local, mut t_rhs, mut t_solve) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let aa_m = g(pr, "liningAA", AA_M as f64) as usize;
    let self_on = g(pr, "liningSelf", 1.0) > 0.0;
    let (mut hist_f, mut hist_g): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![], vec![]);
    let mut g_prev = vec![0.0; 3 * nf];
    let (mut aa_last, mut e_acc, mut aa_rejects, mut aa_resets) = (false, f64::INFINITY, 0usize, 0usize);
    let lag = g(pr, "liningAdhLag", 1.0) > 0.0;
    let mut e_trace: Vec<(usize, f64, f64)> = vec![];
    let adh_leaf = g(pr, "liningAdhLeaf", 1.0) > 0.0;
    // the leaves meet as surfaces, not as spheres about points: a point's gap to another leaf is measured along that
    // leaf's normal (vertex-to-face proximity, Bridson, Fedkiw and Anderson 2002, "Robust treatment of collisions, contact
    // and friction for cloth animation", SIGGRAPH). About points, the other leaf is an egg crate: a point slipped between
    // its spheres, its nearest point changed from step to step, and the solve jittered 0.02 mm a step (measured)
    let self_lag = g(pr, "liningSelfLag", 1.0) > 0.0;
    let rmin_cur = g(pr, "liningRminCur", 0.0) > 0.0;      // (EXPERIMENTAL, off: tried; mid-columns 0.09 -> 0.15 mm, but column stretch 3.3 -> 4.0 and the worst visible crease 0.08 -> 0.05)
    let mut sc: Vec<usize> = vec![usize::MAX; n];
    let plane = g(pr, "liningLeafPlane", 0.0) > 0.0;      // (EXPERIMENTAL, off: tried, the plane test caught points of the same leaf and the energy rose)
    let mut nrm_x: Vec<V3> = vec![[0.0; 3]; n];
    let mut hsp: Vec<f64> = vec![0.0; n];      // (the sheet's spacing at a point: the plane stands for the leaf only within it)
    // the point on the gap's shell about the other leaf's point o, seen from p: along o's normal, or about o itself
    let on_face = |p: V3, xo: V3, no: V3, h: f64| -> bool { let d = sub(p, xo); let s = dot(d, no); plane && (dot(d, d) - s * s).max(0.0) < h * h };
    let shell = |p: V3, xo: V3, no: V3, h: f64| -> V3 {
        if on_face(p, xo, no, h) { let s = dot(sub(p, xo), no); let sg = if s >= 0.0 { 1.0 } else { -1.0 }; sub(p, mul(no, s - sg * gap)) }
        else { let dd = norm(sub(p, xo)).max(1e-12); add(xo, mul(sub(p, xo), gap / dd)) }
    };
    let leaf_gap = |p: V3, xo: V3, no: V3, h: f64| -> f64 { if on_face(p, xo, no, h) { dot(sub(p, xo), no).abs() - gap } else { norm(sub(p, xo)) - gap } };
    let has_adh: Vec<bool> = { let mut h = vec![false; n]; for (ci, cn) in cons.iter().enumerate() { if kind[ci] == 7 { h[cn.p[0]] = true; } } h };
    // the bridge each point holds: -2 none, -1 the ball, o >= 0 the leaf point o
    let mut bridge: Vec<i64> = vec![-2; n];
    let mut touching: Vec<bool> = vec![false; n];
    let (mut bridges_made, mut bridges_broken) = (0usize, 0usize);
    for it in 0..iters {
        let t0 = std::time::Instant::now();
        let fr = ((it + 1) as f64 / ramp as f64).min(1.0);
        // the sheet's normal at every point (central differences along the row and the column), for the leaf contacts
        if plane {
            for q in 0..n {
                let (k, i) = (q / nt, q % nt);
                let tr = sub(x[id(k, i + 1)], x[id(k, i + nt - 1)]);
                let tc = sub(x[id((k + 1).min(nl - 1), i)], x[id(k.saturating_sub(1), i)]);
                let m = cross(tr, tc);
                nrm_x[q] = mul(m, 1.0 / norm(m).max(1e-12));
                hsp[q] = 0.5 * norm(tr).max(norm(tc));
            }
        }
        if it % CAND_EVERY == 0 {
            let cand_old = cand.clone();
            // the self-contact candidates: other leaves' points (same or next columns, more than 3 rows apart) near enough to meet before the next rebuild
            let reach = gap + 0.5;
            for q in 0..n {
                if fixed[q] { continue; }
                let (k0, i0) = (q / nt, q % nt);
                let mut cl = vec![];
                for di in [nt - 1, 0, 1] {
                    let ii = (i0 + di) % nt;
                    // two points of one sheet can only face each other across a fold if the sheet between them can turn:
                    // a turn of leaf gap g takes pi g / 2 of material, so points nearer than that along the column are
                    // neighbours, not leaves. (With a fixed 3-row window, the lids' short columns, 0.05 mm a row, met
                    // their own neighbours 4 rows on at 0.2 mm and were pushed into a 1 mm bulge.)
                    let msep = (3.0f64).max((std::f64::consts::PI * gap / 2.0 / hcol[ii]).ceil() + 1.0) as i64;
                    for kk in 0..nl { if (kk as i64 - k0 as i64).abs() > msep && norm(sub(x[q], x[id(kk, ii)])) < reach { cl.push(id(kk, ii)); } }
                }
                cand[q] = cl;
            }
            let mut changed = false;
            if lag {
                // the bridges: a held one breaks past RUPTURE; a free point within CAPTURE of the ball or of another leaf
                // forms one. A bridge between two leaves is one meniscus pulling both: it is held as a pair (q holds o and
                // o holds q), so the two one-point targets add up to the pair's energy 2 w (|x_q - x_o| - gap)^2. Held one
                // way only, q chased o while o chased a third point, and the sheet crept: the energy rose 13% per 1000
                // steps (measured), and with ball bridges alone it fell
                let gball = |q: usize| { let d = sub(x[q], c); norm(d) - (r + inp.bump.at_v(d) + hl[q]) };
                for q in 0..n {
                    if !has_adh[q] { continue; }
                    let held = bridge[q];
                    let gh = match held { -1 => gball(q), o if o >= 0 => leaf_gap(x[q], x[o as usize], nrm_x[o as usize], hsp[o as usize]), _ => continue };
                    if gh >= RUPTURE {
                        bridge[q] = -2; bridges_broken += 1; changed = true;
                        if held >= 0 && bridge[held as usize] == q as i64 { bridge[held as usize] = -2; }
                    }
                }
                // (each point's meniscus forms to the nearer wet surface, as before: a pair only where the two leaves are
                // nearer each other than either is to the ball. Paired first regardless, the leaves held each other 2 mm
                // up off the ball instead of lying down on it, measured)
                let mut pairs: Vec<(f64, usize, usize)> = vec![];
                if adh_leaf {
                    for q in 0..n {
                        if !has_adh[q] || bridge[q] != -2 { continue; }
                        for &o in &cand[q] { if o > q && has_adh[o] && bridge[o] == -2 { let dd = leaf_gap(x[q], x[o], nrm_x[o], hsp[o]); if dd > 0.0 && dd < CAPTURE && dd < gball(q) && dd < gball(o) { pairs.push((dd, q, o)); } } }
                    }
                    pairs.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap());
                    for &(_, q, o) in &pairs {
                        if bridge[q] >= 0 || bridge[o] >= 0 { continue; }
                        bridge[q] = o as i64; bridge[o] = q as i64; bridges_made += 2; changed = true;
                    }
                }
                for q in 0..n {
                    if !has_adh[q] || bridge[q] != -2 { continue; }
                    let gb = gball(q);
                    if gb > 0.0 && gb < CAPTURE { bridge[q] = -1; bridges_made += 1; changed = true; }
                }
                // the self-contacts: each point's nearest other leaf point within gap + SC_REACH, held until the next
                // rebuild (picked afresh at every step, the nearest flipped between neighbouring points and the solve
                // jittered 0.02 mm a step, measured), and held both ways so the pair pushes both points apart
                if self_lag {
                    let mut nsc = vec![usize::MAX; n];
                    let mut dsc = vec![f64::INFINITY; n];
                    for q in 0..n {
                        // (a held partner is kept while it stays within twice the reach: contact hysteresis, as the bridges)
                        let h = sc[q];
                        if h != usize::MAX && cand[q].contains(&h) && norm(sub(x[q], x[h])) < gap + 2.0 * SC_REACH { nsc[q] = h; dsc[q] = 0.0; continue; }
                        for &o in &cand[q] { let dd = norm(sub(x[q], x[o])); if dd < gap + SC_REACH && dd < dsc[q] { dsc[q] = dd; nsc[q] = o; } }
                    }
                    for q in 0..n { let o = nsc[q]; if o != usize::MAX && !fixed[o] && nsc[o] == usize::MAX { nsc[o] = q; dsc[o] = dsc[q]; } }
                    if nsc != sc { sc = nsc; changed = true; }
                } else {
                    for q in 0..n {
                        let t = self_on && cand[q].iter().any(|&o| leaf_gap(x[q], x[o], nrm_x[o], hsp[o]) < 0.05 && norm(sub(x[q], x[o])) < gap + 0.5);
                        if t != touching[q] { touching[q] = t; changed = true; }
                    }
                }
            } else { changed = cand != cand_old; }
            if changed { hist_f.clear(); hist_g.clear(); aa_last = false; e_acc = f64::INFINITY; aa_resets += 1; }      // (the energy changed: Anderson starts again)
        }
        let t1 = std::time::Instant::now(); t_cand += (t1 - t0).as_secs_f64();
        // local step
        let project = |ci: usize| -> V3 {
            let cn = &cons[ci];
            let pt = |j: usize| x[cn.p[j]];
            match kind[ci] {
                0 | 1 => {
                    let d = sub(pt(1), pt(0));
                    let l = norm(d).max(1e-12);
                    let rest = if kind[ci] == 0 { rest_col[cn.p[0]] + fr * extra_col[cn.p[0]] } else { rest_row[cn.p[0]] };
                    mul(d, rest / l)
                }
                9 => {
                    // (the diagonal's rest: the laid diagonal with its column part lengthened by the slack as it ramps in)
                    let (qc, base) = diag[diag_at[ci]];
                    let rc = rest_col[qc] + fr * extra_col[qc];
                    let rest = (base + rc * rc).max(1e-12).sqrt();
                    let d = sub(pt(1), pt(0));
                    mul(d, rest / norm(d).max(1e-12))
                }
                2 | 4 => [0.0; 3],
                6 => x0[cn.p[0]],
                8 => {
                    // the loose tissue under a point that lies wet on the ball: back toward its laid place along the ball
                    // only (off the ball and into the fold it is free)
                    let q = cn.p[0];
                    let p = x[q];
                    if bridge[q] != -1 { p } else {
                        let nn = { let d = sub(p, c); mul(d, 1.0 / norm(d).max(1e-12)) };
                        let dl = sub(p, x0[q]);
                        sub(p, sub(dl, mul(nn, dot(nn, dl))))
                    }
                }
                7 => {
                    let q = cn.p[0];
                    let p = x[q];
                    let d = sub(p, c);
                    let nd = norm(d);
                    let bm = inp.bump.at_v(d);
                    let need = r + bm + hl[q];
                    if lag {
                        // the bridge held since the last rebuild: the ball's surface, or the leaf point's contact sphere
                        match bridge[q] {
                            -1 => add(c, mul(d, need / nd.max(1e-12))),
                            o if o >= 0 => shell(p, x[o as usize], nrm_x[o as usize], hsp[o as usize]),
                            _ => p,
                        }
                    } else {
                        let mut tgt = p;
                        let mut gapd = CAPTURE;
                        if nd - need > 0.0 && nd - need < gapd { gapd = nd - need; tgt = add(c, mul(d, need / nd)); }
                        for &o in &cand[q] {
                            let dd = norm(sub(p, x[o]));
                            if dd > gap && dd - gap < gapd { gapd = dd - gap; tgt = add(x[o], mul(sub(p, x[o]), gap / dd)); }
                        }
                        tgt
                    }
                }
                3 => {
                    let lap = add(sub(pt(0), mul(pt(1), 2.0)), pt(2));
                    let nrm = sub(pt(1), c);
                    let concave = dot(lap, nrm) > 0.0;      // (a valley seen from outside the ball)
                    let i = cn.p[1] % nt;
                    // the turning allowed at this node for a radius of rmin, at the spacing the nodes have now: at the
                    // laid spacing, rows squeezed to a fifth of it (0.009 mm against 0.05, measured at the crescent's
                    // horns) could turn five times too sharply, and creases of 0.05 mm passed
                    let h = if rmin_cur { 0.5 * (norm(sub(pt(1), pt(0))) + norm(sub(pt(2), pt(1)))) } else { hcol[i] };
                    let lim = h * h / rmin;
                    let m = norm(lap);
                    // (the nearest allowed turning: the set is a valley no sharper than rmin, or no valley at all. Shrunk to the
                    // limit alone, a turning that leant just into the valley side jumped from lap to the limit and back as it
                    // crossed, and the corner's column never settled with seatPunctum, measured; the nearer of the two is taken)
                    if concave && m > lim {
                        let nn = mul(nrm, 1.0 / norm(nrm).max(1e-12));
                        let flat = sub(lap, mul(nn, dot(lap, nn)));
                        let ring = mul(lap, lim / m);
                        if norm(sub(lap, flat)) < norm(sub(lap, ring)) { flat } else { ring }
                    } else { lap }
                }
                _ => {
                    let q = cn.p[0];
                    let mut p = x[q];
                    // the eyeball, under the sheet's laid standoff (0 on the ball, the tuck at the attachment)
                    let d = sub(p, c);
                    let nd = norm(d);
                    let bm = inp.bump.at_v(d);
                    let need = r + bm + hl[q];
                    if nd < need { p = add(c, mul(d, need / nd)); }
                    // the caruncle's mass
                    if let Some(cr) = car {
                        let qc = sub(p, cr.c);
                        let s = [dot(qc, cr.e) / cr.ax[0], dot(qc, cr.v) / cr.ax[1], qc[2] / cr.ax[2]];
                        let sn = norm(s);
                        if sn < 1.0 { let fp = 1.0 - s[0] * s[0] - s[1] * s[1]; if fp > 0.0 && qc[2] > -cr.ax[2] * fp.sqrt() { p[2] = cr.c[2] + cr.ax[2] * fp.sqrt(); } else if sn > 1e-9 { p = add(cr.c, mul(qc, 1.0 / sn)); } }
                    }
                    // the lacus's floor
                    let zl = inp.zlacus[q % nt];
                    if p[2] < zl { p[2] = zl; }
                    // the sheet itself: away from the nearest point of another leaf (same or next columns, rows apart)
                    // (the nearest point of another leaf by distance; the gap to it along its normal)
                    let mut best = (f64::INFINITY, usize::MAX);
                    if self_on && self_lag { if sc[q] != usize::MAX { best = (0.0, sc[q]); } }
                    else if self_on { for &o in &cand[q] { let dd = norm(sub(p, x[o])); if dd < best.0 { best = (dd, o); } } }
                    if best.1 != usize::MAX && leaf_gap(p, x[best.1], nrm_x[best.1], hsp[best.1]) < 0.0 { p = shell(p, x[best.1], nrm_x[best.1], hsp[best.1]); }
                    p
                }
            }
        };
        #[cfg(feature = "parallel")]
        { use rayon::prelude::*; proj.par_iter_mut().enumerate().for_each(|(ci, pj)| *pj = project(ci)); }
        #[cfg(not(feature = "parallel"))]
        { for ci in 0..cons.len() { proj[ci] = project(ci); } }
        // the energy at x, sum of w |A x - p|^2, for Anderson's safeguard
        let mut en = 0.0;
        for (ci, cn) in cons.iter().enumerate() {
            let mut ax = [0.0; 3];
            for (j, &pj) in cn.p.iter().enumerate() { for e in 0..3 { ax[e] += cn.a[j] * x[pj][e]; } }
            en += cn.w * norm(sub(ax, proj[ci])).powi(2);
        }
        let t2 = std::time::Instant::now(); t_local += (t2 - t1).as_secs_f64();
        if aa_m > 0 && aa_last && en > e_acc * (1.0 + 1e-12) {
            // Anderson's step raised the energy: take the plain step from the last accepted point and start the history again
            for (a, &q) in free.iter().enumerate() { x[q] = [g_prev[a], g_prev[nf + a], g_prev[2 * nf + a]]; }
            hist_f.clear(); hist_g.clear(); aa_last = false; aa_rejects += 1;
            continue;
        }
        e_acc = en;
        if it % 250 == 0 || it + 1 == iters { e_trace.push((it, en, last)); }
        // global step
        rhs.iter_mut().for_each(|v| *v = 0.0);
        for (ci, cn) in cons.iter().enumerate() {
            // A'p minus the fixed points' part of A'A x
            let mut fx = [0.0; 3];
            for (j, &pj) in cn.p.iter().enumerate() { if fixed[pj] { for e in 0..3 { fx[e] += cn.a[j] * x[pj][e]; } } }
            for (j, &pj) in cn.p.iter().enumerate() {
                if fixed[pj] { continue; }
                let f = fpos[pj];
                for e in 0..3 { rhs[e * nf + f] += cn.w * cn.a[j] * (proj[ci][e] - fx[e]); }
            }
        }
        let t3 = std::time::Instant::now(); t_rhs += (t3 - t2).as_secs_f64();
        spd.solve(&mut rhs, 3).unwrap();
        t_solve += t3.elapsed().as_secs_f64();
        // Anderson acceleration of the local/global fixed point (Peng, Deng, Zhang, Liu and Wang 2018, "Anderson
        // Acceleration for Geometry Optimization and Physics Simulation", ACM TOG 37(4):42): x+ = g - dG gamma, with gamma
        // the least-squares fit of the last aa_m residual differences, kept only while the energy falls
        let mut fcur = vec![0.0; 3 * nf];
        let mut mv: f64 = 0.0;
        for (a, &q) in free.iter().enumerate() {
            for e in 0..3 { fcur[e * nf + a] = rhs[e * nf + a] - x[q][e]; }
            mv = mv.max((fcur[a].powi(2) + fcur[nf + a].powi(2) + fcur[2 * nf + a].powi(2)).sqrt());
        }
        g_prev.copy_from_slice(&rhs);
        let mut xn = rhs.clone();
        aa_last = false;
        if aa_m > 0 {
            hist_f.push(fcur.clone()); hist_g.push(rhs.clone());
            if hist_f.len() > aa_m + 1 { hist_f.remove(0); hist_g.remove(0); }
            let mm = hist_f.len() - 1;
            if mm >= 1 {
                let df: Vec<Vec<f64>> = (0..mm).map(|j| hist_f[j + 1].iter().zip(&hist_f[j]).map(|(u, v)| u - v).collect()).collect();
                let mut ata = vec![vec![0.0; mm]; mm];
                let mut atb = vec![0.0; mm];
                for i1 in 0..mm {
                    for i2 in 0..=i1 { let v: f64 = df[i1].iter().zip(&df[i2]).map(|(u, w)| u * w).sum(); ata[i1][i2] = v; ata[i2][i1] = v; }
                    atb[i1] = df[i1].iter().zip(&fcur).map(|(u, w)| u * w).sum();
                }
                let tr: f64 = (0..mm).map(|i1| ata[i1][i1]).sum::<f64>().max(1e-300);
                for i1 in 0..mm { ata[i1][i1] += 1e-10 * tr; }
                if let Some(gm) = small_solve(&ata, &atb) {
                    for j in 0..mm {
                        let gj = gm[j];
                        for t in 0..3 * nf { xn[t] -= gj * (hist_g[j + 1][t] - hist_g[j][t]); }
                    }
                    aa_last = true;
                }
            }
        }
        for (a, &q) in free.iter().enumerate() { x[q] = [xn[a], xn[nf + a], xn[2 * nf + a]]; }
        it_done = it + 1;
        last = mv;
        if fr >= 1.0 && mv < LINING_TOL { break; }
    }
    // the sections: per column near the corner, how the sheet stands off the ball, folds back and bends
    let mut sections = vec![];
    let mut worst_r: f64 = f64::INFINITY;
    for i in 0..nt {
        if angd(inp.cols.th[i], inp.cols.a_en) > 20.0 { continue; }
        let mut s = BTreeMap::new();
        let mut hmax: f64 = 0.0;
        let mut back: f64 = 0.0;
        let mut amin = f64::INFINITY;
        let mut rmn = f64::INFINITY;
        for k in 0..nl {
            let p = x[id(k, i)];
            let d = sub(p, c);
            let nd = norm(d);
            let psi = (d[2] / nd).clamp(-1.0, 1.0).acos();
            let bm = inp.bump.at_v(d);
            if k as f64 / (nl - 1) as f64 * lend[i] > off[i] { hmax = hmax.max(nd - r - bm); }
            let a = r * psi;      // (arc from the eye's axis: it falls from the corner toward the pupil, and rises again where the sheet folds back)
            amin = amin.min(a);
            back = back.max(a - amin);
        }
        // the least concave radius, from the column resampled at GAUGE_DS of arc: three nodes squeezed to 0.01 mm read
        // a 1e-5 mm wobble as a 0.005 mm crease, so the radius is read at a fixed arc step instead
        let col: Vec<V3> = (0..nl).map(|k| x[id(k, i)]).collect();
        let mut sa = vec![0.0; nl];
        for k in 1..nl { sa[k] = sa[k - 1] + norm(sub(col[k], col[k - 1])); }
        let ns = (sa[nl - 1] / GAUGE_DS).floor() as usize;
        let at = |u: f64| -> V3 { let k = sa.partition_point(|&v| v <= u).clamp(1, nl - 1); let t = (u - sa[k - 1]) / (sa[k] - sa[k - 1]).max(1e-12); add(col[k - 1], mul(sub(col[k], col[k - 1]), t)) };
        for m in 1..ns {
            let (p0, p1, p2) = (at((m - 1) as f64 * GAUGE_DS), at(m as f64 * GAUGE_DS), at((m + 1) as f64 * GAUGE_DS));
            let lap = add(sub(p0, mul(p1, 2.0)), p2);
            // (only where the sheet is in sight: the seam where it tucks 0.3 mm into the ball's white is hidden)
            let seen = norm(sub(p1, c)) - r - inp.bump.at_v(sub(p1, c)) > -0.05;
            if seen && dot(lap, sub(p1, c)) > 0.0 && norm(lap) > 1e-12 { rmn = rmn.min(GAUGE_DS * GAUGE_DS / norm(lap)); }
        }
        worst_r = worst_r.min(rmn);
        s.insert("theta".into(), inp.cols.th[i]);
        s.insert("slack_mm".into(), slack[i]);
        s.insert("fold_height_mm".into(), hmax);
        s.insert("pocket_mm".into(), back);
        s.insert("least_concave_radius_mm".into(), rmn);
        sections.push(s);
    }
    let mut info = BTreeMap::new();
    info.insert("lining_iterations".into(), it_done as f64);
    info.insert("lining_last_move".into(), last);
    info.insert("lining_rows".into(), nl as f64);
    info.insert("lining_s_candidates".into(), t_cand);
    info.insert("lining_s_local".into(), t_local);
    info.insert("lining_s_rhs".into(), t_rhs);
    info.insert("lining_s_solve".into(), t_solve);
    info.insert("lining_free".into(), nf as f64);
    info.insert("lining_aa_rejects".into(), aa_rejects as f64);
    info.insert("lining_aa_resets".into(), aa_resets as f64);
    for (it, en, mv) in &e_trace { info.insert(format!("lining_trace_{:06}_energy", it), *en); info.insert(format!("lining_trace_{:06}_move", it), *mv); }
    info.insert("lining_bridges_made".into(), bridges_made as f64);
    info.insert("lining_bridges_broken".into(), bridges_broken as f64);
    info.insert("lining_bridges_held".into(), bridge.iter().filter(|&&b| b != -2).count() as f64);
    info.insert("lining_on_caruncle".into(), on_car as f64);
    info.insert("lining_seated".into(), seated.iter().filter(|&&b| b).count() as f64);
    info.insert("lining_tied".into(), tied.iter().filter(|&&b| b).count() as f64);
    info.insert("lining_slack_corner_mm".into(), slack.iter().copied().fold(0.0, f64::max));
    info.insert("lining_least_concave_radius_mm".into(), worst_r);
    info.insert("lining_fold_height_mm".into(), sections.iter().map(|s| s["fold_height_mm"]).fold(0.0, f64::max));
    info.insert("lining_pocket_mm".into(), sections.iter().map(|s| s["pocket_mm"]).fold(0.0, f64::max));
    // where the solved sheet lies on the ball it is the bulbar conjunctiva, which the eyeball's own surface already draws:
    // there it is taken under that surface by the sheet's tuck, fading out as it lifts off (by TUCK_FADE it is the
    // sheet's own). Left on the ball's surface, the two coincide and the lining's red showed through the white as speckle for
    // about 4 mm beyond the corner (z-fighting, the face thread's render 2026-12-19). Drawing only: the solve and the
    // sections above are on the sheet as solved. The seated points (caruncle, lacus floor) are not on the ball.
    let tuck = g(pr, "liningTuck", crate::eye::k::SLEEVE_TUCK);
    let mut out = x.clone();
    let mut tucked = 0usize;
    if tuck > 0.0 {
        for q in 0..n {
            if seated[q] || q < nt { continue; }
            let d = sub(x[q], c);
            let nd = norm(d).max(1e-12);
            let h = nd - r - inp.bump.at_v(d);
            // (down to the tuck and no further: at the attachment the sheet is laid that far under already)
            let w = (1.0 - sm(0.02, TUCK_FADE, h)) * (h + tuck).max(0.0);
            if w > 0.0 { out[q] = add(x[q], mul(d, -w / nd)); tucked += 1; }
        }
    }
    info.insert("lining_tucked".into(), tucked as f64);
    Lining { g: out, laid: x0, nl, info, sections }
}
