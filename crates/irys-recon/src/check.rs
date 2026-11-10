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
//! [`check`] measures all of these and [`Check::flag`] sets a flag when any passes its threshold.
//! The thresholds are fitted on half of a synthetic gate and reported on the other half
//! (`docs/recon-check.md`); they are constants here, not options.

use crate::fit::Fitter;
use crate::v1::V1;

/// Residual excess (part over table) above which the answer is flagged.
pub const MAX_EXCESS: f64 = 2.0;
/// Mean outline disagreement, pixels of the fit's film, above which the answer is flagged.
pub const MAX_OUTLINE_PX: f64 = 0.9;
/// Equivalent radius of an unexplained top-face blob, mm, above which the answer is flagged.
pub const MAX_BLOB_MM: f64 = 1.5;
/// Finalist margin, nats, below which the answer is flagged.
pub const MIN_MARGIN_NATS: f64 = 20.0;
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
        if self.excess > MAX_EXCESS {
            r.push(format!("residual on the part is {:.1}x the table's", self.excess));
        }
        if self.outline_px > MAX_OUTLINE_PX {
            r.push(format!("outline off by {:.1} px on average", self.outline_px));
        }
        if self.blob_mm > MAX_BLOB_MM {
            r.push(format!("an unexplained {:.1} mm blob on the top face", self.blob_mm));
        }
        if self.margin_nats.is_some_and(|m| m < MIN_MARGIN_NATS) {
            r.push(format!("the runner-up program is only {:.0} nats behind", self.margin_nats.unwrap()));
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
