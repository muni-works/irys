//! A check on a finished recovery: does the recovered program explain the photographs, or did
//! the search settle in the wrong place?
//!
//! The judge's σ (Fisher information) is the curvature of the score at the answer. It says how
//! well the answer is pinned *if it is the right answer*, and nothing about whether it is: a
//! wrong plate size, a quarter-turned plate or a missed hole can sit in a basin just as narrow
//! as the right one. On the 124-part synthetic gate the largest σ of a part separates right from
//! wrong answers barely better than chance. This module looks at what σ cannot see:
//!
//! - **residual excess**: the mean robust residual on and near the part, over the same on the
//!   open table. The appearance model misses the table and the part alike when the geometry is
//!   right; a missing or misplaced feature, or a plate of the wrong size, adds residual on the
//!   part only.
//! - **silhouette offset**: the pixels where the model's coverage and the photograph's
//!   segmented part disagree, over the part's outline length: the mean distance, in pixels,
//!   between the two outlines.
//! - **unexplained blob**: the largest residual blob left on the model's top face (the same
//!   detector the search proposes features from), as an equivalent radius in mm.
//! - **finalist margin**: how many nats separate the winning program from the runner-up among
//!   the finalists refitted at full resolution. A small margin is a coin toss the score made.
//!
//! - **too few photographs**: one photograph cannot rule out a hole near an edge it sees at a
//!   grazing angle, or a plate edge it barely sees. The recovery can explain such a photograph
//!   perfectly with the wrong part (synthetic part 3000: the plate 2.15 mm short and its hole
//!   missed, a clean residual, every σ ≤ 0.11 mm), so no residual test can catch it. On the 20
//!   development parts one photograph put 6 within 1 mm and three photographs 15.
//!
//! [`check`] measures all of these, but only the photograph count sets [`Check::flag`]. On 100
//! fresh synthetic parts (seeds 4000-4099), thresholds on the other four fitted on the even seeds
//! caught 4 of 37 wrong answers on the odd seeds (0 of 13 false alarms); looser ones caught 14 at
//! 3 of 13 false alarms. Most wrong answers explain the photographs, so the four are reported as
//! diagnostics, not used as a trust signal.

use crate::fit::{Fitter, Target};
use crate::v1::V1;

/// Fewer photographs than this flag the answer.
pub const MIN_VIEWS: usize = 3;

/// What the check measured, and whether it flags the answer.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Check {
    /// Mean robust residual near the part over the same on the open table (1 is no excess).
    pub excess: f64,
    /// Mean outline disagreement between the model's coverage and the segmented part, film pixels.
    pub outline_px: f64,
    /// Equivalent radius of the largest unexplained blob on the top face, mm (0: none).
    pub blob_mm: f64,
    /// Score gap from the winner to the runner-up finalist, nats (`None`: one finalist).
    pub margin_nats: Option<f64>,
    /// Photographs the recovery used.
    pub views: usize,
    /// Which tests failed.
    pub reasons: Vec<String>,
    /// Whether the answer should not be trusted.
    pub flag: bool,
}

impl Check {
    /// Set `reasons` and `flag` from the measurements and the thresholds.
    pub fn decide(mut self) -> Self {
        let mut r = Vec::new();
        if self.views < MIN_VIEWS {
            r.push(format!("{} photograph{}: a hole near an edge or a barely seen side can be missed; take {MIN_VIEWS}", self.views, if self.views == 1 { "" } else { "s" }));
        }
        self.flag = !r.is_empty();
        self.reasons = r;
        self
    }
}

/// Pixels within `rad` (Chebyshev) of a set pixel.
fn dilate(m: &[bool], (w, h): (usize, usize), rad: usize) -> Vec<bool> {
    let mut row = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let (a, b) = (x.saturating_sub(rad), (x + rad).min(w - 1));
            row[y * w + x] = (a..=b).any(|xx| m[y * w + xx]);
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let (a, b) = (y.saturating_sub(rad), (y + rad).min(h - 1));
            out[y * w + x] = (a..=b).any(|yy| row[yy * w + x]);
        }
    }
    out
}

/// The finalists' totals from the search's trace (its "finalists at full resolution" step).
fn finalist_totals(v: &V1) -> Vec<f64> {
    let Some(s) = v.rec.trace.iter().rev().find(|s| s.why.starts_with("finalists at full resolution")) else { return Vec::new() };
    // `[(lines, total), ...]`
    s.why
        .split('(')
        .skip(1)
        .filter_map(|t| t.split(',').nth(1).and_then(|x| x.trim().trim_end_matches(|c| c == ')' || c == ']').trim().parse::<f64>().ok()))
        .collect()
}

/// Measure a finished recovery. Costs one render of the recovered program.
pub fn check(v: &V1) -> Check {
    let fit = &v.rec.fit;
    let t = &v.target;
    let size = t.size;
    let huber = 1.5;
    let rho = |d: f64| crate::look::huber_rho(d, huber);
    // One render of the recovered program under the final appearance, against the final target
    // and noise: the search's own residual can belong to an earlier appearance and target.
    let Ok(e) = Fitter::with_sigma2(v.setup.clone(), t.clone(), 1.0).eval(&fit.prog, false) else {
        return Check { excess: f64::INFINITY, ..Check::default() }.decide();
    };
    let sn = v.sigma.1.max(1e-9);
    // residual excess
    let (mut on, mut non, mut off, mut noff) = (0.0, 0.0, 0.0, 0.0);
    for vi in 0..e.img.len() {
        let mask: Vec<bool> = t.mask[vi].iter().map(|&m| m > 0.5).collect();
        let near = dilate(&mask, size, 3);
        let far = dilate(&mask, size, 12);
        for p in 0..e.img[vi].len() {
            let wt = t.w(vi, p);
            if wt <= 0.0 {
                continue;
            }
            let r = (e.img[vi][p] - t.img[vi][p]) / sn;
            if near[p] {
                on += wt * rho(r);
                non += wt;
            } else if !far[p] {
                off += wt * rho(r);
                noff += wt;
            }
        }
    }
    let excess = if non > 0.0 && noff > 0.0 && off > 0.0 { (on / non) / (off / noff) } else { 1.0 };
    // silhouette offset
    let (mut disagree, mut perim) = (0.0, 0.0);
    for vi in 0..e.cov.len() {
        let (w, h) = size;
        let m = &t.mask[vi];
        for p in 0..m.len() {
            if t.w(vi, p) <= 0.0 {
                continue;
            }
            disagree += (e.cov[vi][p] - m[p]).abs();
            let (x, y) = (p % w, p / w);
            if x + 1 < w && y + 1 < h && ((m[p] > 0.5) != (m[p + 1] > 0.5) || (m[p] > 0.5) != (m[p + w] > 0.5)) {
                perim += 1.0;
            }
        }
    }
    let outline_px = if perim > 0.0 { disagree / perim } else { 0.0 };
    // unexplained blob
    let blob_mm = v
        .setup
        .photo
        .as_ref()
        .map(|rig| {
            let mut f = fit.clone();
            f.residual = e.img.iter().zip(&t.img).enumerate().map(|(vi, (a, b))| a.iter().zip(b).enumerate().map(|(p, (x, y))| if t.w(vi, p) > 0.0 { (x - y) / sn } else { 0.0 }).collect()).collect();
            crate::photo::blobs(&f, rig).iter().map(|b| (b.r * b.half_len.max(b.r)).sqrt()).fold(0.0, f64::max)
        })
        .unwrap_or(0.0);
    // finalist margin
    let mut tot = finalist_totals(v);
    tot.sort_by(f64::total_cmp);
    let margin_nats = (tot.len() >= 2).then(|| tot[1] - tot[0]);
    Check { excess, outline_px, blob_mm, margin_nats, views: e.img.len(), reasons: Vec::new(), flag: false }.decide()
}

/// What a recovery's program predicts for a photograph it was not fitted to.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Holdout {
    /// The held-out view's index in `full`.
    pub view: usize,
    /// Residual excess (part over table) of the held-out program in the held-out view.
    pub excess: f64,
    /// The same for the full recovery's own program in that view (the floor the appearance model sets).
    pub excess_full: f64,
    /// Mean outline disagreement of the held-out program in the held-out view, film pixels.
    pub outline_px: f64,
    /// The same for the full recovery's own program.
    pub outline_full_px: f64,
}

/// Residual excess and outline offset of `prog` in view `vi` of `full`'s setup, target and noise.
fn view_scores(full: &V1, prog: &crate::dsl::Program, vi: usize) -> Option<(f64, f64)> {
    let t = &full.target;
    let size = t.size;
    let e = Fitter::with_sigma2(full.setup.clone(), t.clone(), 1.0).eval(prog, false).ok()?;
    let sn = full.sigma.1.max(1e-9);
    let rho = |d: f64| crate::look::huber_rho(d, 1.5);
    let mask: Vec<bool> = t.mask[vi].iter().map(|&m| m > 0.5).collect();
    let near = dilate(&mask, size, 3);
    let far = dilate(&mask, size, 12);
    let (mut on, mut non, mut off, mut noff) = (0.0, 0.0, 0.0, 0.0);
    let (mut disagree, mut perim) = (0.0, 0.0);
    let w = size.0;
    for p in 0..e.img[vi].len() {
        let wt = t.w(vi, p);
        if wt <= 0.0 {
            continue;
        }
        let r = (e.img[vi][p] - t.img[vi][p]) / sn;
        if near[p] {
            on += wt * rho(r);
            non += wt;
        } else if !far[p] {
            off += wt * rho(r);
            noff += wt;
        }
        let m = &t.mask[vi];
        disagree += (e.cov[vi][p] - m[p]).abs();
        let (x, y) = (p % w, p / w);
        if x + 1 < w && y + 1 < size.1 && ((m[p] > 0.5) != (m[p + 1] > 0.5) || (m[p] > 0.5) != (m[p + w] > 0.5)) {
            perim += 1.0;
        }
    }
    let excess = if non > 0.0 && noff > 0.0 && off > 0.0 { (on / non) / (off / noff) } else { 1.0 };
    Some((excess, if perim > 0.0 { disagree / perim } else { 0.0 }))
}

/// Score `part`, a recovery fitted to a subset of the photographs, on view `view` of `full`, a
/// recovery of the same part from every photograph, which supplies that view's camera, appearance,
/// target and noise. A wrong program that explains the photographs it was fitted to has no reason
/// to explain another one; the full recovery's own program in the same view gives the floor.
pub fn holdout(part: &V1, full: &V1, view: usize) -> Holdout {
    let (excess, outline_px) = view_scores(full, &part.rec.fit.prog, view).unwrap_or((f64::INFINITY, f64::INFINITY));
    let (excess_full, outline_full_px) = view_scores(full, &full.rec.fit.prog, view).unwrap_or((f64::NAN, f64::NAN));
    Holdout { view, excess, excess_full, outline_px, outline_full_px }
}

/// One photograph framed for `like`'s rig (its sampling settings), with a default look.
fn framed_view(photo: &crate::v1::Photo, like: &V1, o: &crate::v1::V1Options) -> Option<(crate::photo::Rig, Target)> {
    let c = crate::v1::calibrate(photo, o.tag_mm, o.sensor_w_mm).ok()?;
    let crop = crate::v1::locate(photo, &c, &o.region).ok()?;
    let f = crate::v1::frame(photo, &c, crop, o.film, &o.region).ok()?;
    let mut rig = (**like.setup.photo.as_ref()?).clone();
    rig.views = vec![crate::photo::View { cam: f.cam, look: rig.views[0].look }];
    let t = Target::from_masks(vec![f.grey], vec![f.mask], vec![f.weight], o.film);
    Some((rig, t))
}

fn gamma(t: &mut Target, g: f64) {
    for img in t.img.iter_mut() {
        for x in img.iter_mut() {
            *x = x.max(0.0).powf(1.0 / g);
        }
    }
}

/// `prog` scored in `photo`, a photograph it was not fitted to: the photograph's camera from its
/// tag, the look fitted to `prog`'s own geometry with the geometry held fixed (so nothing of
/// another recovery's appearance leaks in), then the residual excess and outline offset.
pub fn holdout_photo(prog: &crate::dsl::Program, like: &V1, photo: &crate::v1::Photo, o: &crate::v1::V1Options) -> Option<(f64, f64)> {
    let (mut rig, lin) = framed_view(photo, like, o)?;
    let w: Vec<f64> = (0..lin.img[0].len()).map(|p| lin.w(0, p)).collect();
    let sig = crate::photo::fit_look(prog, &mut rig, 0, &lin.img[0], &w, crate::photo::LookSearch { key_grid: true, nonlinear: true });
    let mut t = lin.clone();
    gamma(&mut t, rig.views[0].look.gamma);
    let setup = crate::model::Setup::photo(rig, 40_000);
    let e = Fitter::with_sigma2(setup, t.clone(), 1.0).eval(prog, false).ok()?;
    Some(scores(&e, &t, 0, sig.max(1e-9)))
}

/// Residual excess and outline offset of an evaluation in view `vi`.
fn scores(e: &crate::model::Eval, t: &Target, vi: usize, sn: f64) -> (f64, f64) {
    let size = t.size;
    let rho = |d: f64| crate::look::huber_rho(d, 1.5);
    let mask: Vec<bool> = t.mask[vi].iter().map(|&m| m > 0.5).collect();
    let near = dilate(&mask, size, 3);
    let far = dilate(&mask, size, 12);
    let (mut on, mut non, mut off, mut noff, mut dis, mut per) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let w = size.0;
    let m = &t.mask[vi];
    for p in 0..e.img[vi].len() {
        let wt = t.w(vi, p);
        if wt <= 0.0 {
            continue;
        }
        let r = (e.img[vi][p] - t.img[vi][p]) / sn;
        if near[p] {
            on += wt * rho(r);
            non += wt;
        } else if !far[p] {
            off += wt * rho(r);
            noff += wt;
        }
        dis += (e.cov[vi][p] - m[p]).abs();
        let (x, y) = (p % w, p / w);
        if x + 1 < w && y + 1 < size.1 && ((m[p] > 0.5) != (m[p + 1] > 0.5) || (m[p] > 0.5) != (m[p + w] > 0.5)) {
            per += 1.0;
        }
    }
    let excess = if non > 0.0 && noff > 0.0 && off > 0.0 { (on / non) / (off / noff) } else { 1.0 };
    (excess, if per > 0.0 { dis / per } else { 0.0 })
}

/// The search's finalist programs, winner first (from its trace).
pub fn finalists(v: &V1) -> Vec<crate::dsl::Program> {
    let mut f: Vec<(f64, crate::dsl::Program)> = v.rec.trace.iter().filter(|s| s.why == "finalist").filter_map(|s| Some((s.score?.total, crate::dsl::Program::from_text(&s.program).ok()?))).collect();
    f.sort_by(|a, b| a.0.total_cmp(&b.0));
    f.into_iter().map(|x| x.1).collect()
}

/// How much `v`'s finalist programs would disagree in a photograph taken from `photo`'s camera:
/// each runner-up rendered against the winner under the first view's fitted look (not the candidate
/// photograph's pixels, which the choice must not see), in nats, `½ Σ (I_w − I_f)² / σ²`, summed
/// over the runners-up. The candidate photograph supplies only its tag's camera and the crop.
pub fn disagreement(v: &V1, photo: &crate::v1::Photo, o: &crate::v1::V1Options) -> f64 {
    let fin = finalists(v);
    if fin.len() < 2 {
        return 0.0;
    }
    let Some((rig, t)) = framed_view(photo, v, o) else { return 0.0 };
    let setup = crate::model::Setup::photo(rig, 40_000);
    let mut f = Fitter::with_sigma2(setup, t.clone(), 1.0);
    let Ok(ew) = f.eval(&fin[0], false) else { return 0.0 };
    let sn = v.sigma.1.max(1e-9);
    let mut d = 0.0;
    for p in &fin[1..] {
        if let Ok(e) = f.eval(p, false) {
            d += 0.5 * ew.img[0].iter().zip(&e.img[0]).enumerate().filter(|(q, _)| t.w(0, *q) > 0.0).map(|(_, (a, b))| ((a - b) / sn).powi(2)).sum::<f64>();
        }
    }
    d
}
