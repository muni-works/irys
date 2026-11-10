//! Feature amplitudes: a continuous relaxation over which optional features
//! a program has.
//!
//! Each optional feature `k` gets an amplitude `a_k ∈ [0, 1]`. The model
//! image is the blend
//!
//! ```text
//! I(a, θ) = I_0(θ_0) + Σ_k a_k · (I_k(θ_0, θ_k) − I_0(θ_0))
//! ```
//!
//! where `I_0` renders the base program and `I_k` the base with feature `k`
//! added. Cuts rarely overlap on screen, so the blend factors per feature.
//! `∂I/∂a_k = I_k − I_0` is exact and needs no edge sampling; the
//! dimensions' columns are the edge-sampled Jacobians of `I_0` and `I_k`,
//! weighted by the blend. The description length becomes continuous: each
//! amplitude pays `a_k · L_k` nats (the feature's program length and
//! parameter cost), and an annealed `β a_k (1 − a_k)` pushes every
//! amplitude to 0 or 1. At the end the amplitudes are rounded and the
//! ordinary program is emitted.
//!
//! The coverage (silhouette) channels blend the same way.

use crate::dsl::{Feature, Program};
use crate::fit::{Target, solve};
use crate::model::{Eval, Renderer, Setup};

/// The problem: a base program and the optional features that may join it.
#[derive(Clone, Debug)]
pub struct Problem {
    /// Features every candidate has (and the pose).
    pub base: Program,
    /// Optional features, each with its own amplitude.
    pub options: Vec<Feature>,
}

/// Knobs of the amplitude fit.
#[derive(Clone, Debug)]
pub struct Options {
    /// The anneal: `β` per stage (nats), with Levenberg–Marquardt
    /// iterations per stage.
    pub stages: Vec<(f64, usize)>,
    /// Scale on each feature's description length `L_k` (1 is MDL).
    pub length_weight: f64,
    /// Huber threshold in σ (`None`: Gaussian).
    pub huber: Option<f64>,
    /// Below this amplitude a feature's own dimensions are frozen (their
    /// columns vanish with `a`).
    pub freeze_below: f64,
    /// The options are alternatives for one feature (a hole or a
    /// counterbore at one place): their amplitudes are kept on the simplex
    /// `Σ a_k ≤ 1`.
    pub exclusive: bool,
    /// Sets of options that are alternatives for one feature; each set's
    /// amplitudes are kept on `Σ a_k ≤ 1`.
    pub groups: Vec<Vec<usize>>,
}

impl Default for Options {
    fn default() -> Self {
        Self { stages: vec![(0.0, 12), (10.0, 6), (100.0, 6), (1000.0, 6)], length_weight: 1.0, huber: None, freeze_below: 0.02, exclusive: false, groups: Vec::new() }
    }
}

/// One accepted step.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Step {
    /// Stage index.
    pub stage: usize,
    /// `β` of the stage.
    pub beta: f64,
    /// Amplitudes after the step.
    pub a: Vec<f64>,
    /// Each option's dimensions after the step.
    pub theta: Vec<Vec<f64>>,
    /// Robust negative log-likelihood (nats).
    pub nll: f64,
    /// Total objective (nll + lengths + anneal).
    pub total: f64,
}

/// The result.
#[derive(Clone, Debug)]
pub struct AmpFit {
    /// Final amplitudes.
    pub a: Vec<f64>,
    /// Base program at the end.
    pub base: Program,
    /// Option features at the end.
    pub options: Vec<Feature>,
    /// The emitted program: the base with every option whose amplitude
    /// rounds to 1.
    pub program: Program,
    /// Each option's description length `L_k` (nats).
    pub lengths: Vec<f64>,
    /// Trace of accepted steps.
    pub trace: Vec<Step>,
    /// Renders.
    pub evals: usize,
}

/// `L_k`: the program-length difference plus one nat per parameter
/// ([`crate::mdl::NATS_PER_PARAM`]); a stand-in for the Laplace parameter
/// cost, which is not defined at `a = 0`.
pub fn length(base: &Program, f: &Feature) -> f64 {
    let mut p = base.clone();
    p.features.push(f.clone());
    crate::mdl::program_length(&p) - crate::mdl::program_length(base) + f.params().len() as f64 * crate::mdl::NATS_PER_PARAM
}

struct Layout {
    /// Base parameters without the pose.
    nb: usize,
    /// Pose parameters (0 or 3).
    npose: usize,
    /// Per option: its parameter count.
    nf: Vec<usize>,
}

impl Layout {
    fn new(p: &Problem) -> Self {
        let npose = if p.base.pose.is_some() { 3 } else { 0 };
        Self { nb: p.base.params().len() - npose, npose, nf: p.options.iter().map(|f| f.params().len()).collect() }
    }
    fn nbase(&self) -> usize {
        self.nb + self.npose
    }
    /// Global index of option `k`'s amplitude.
    fn a(&self, k: usize) -> usize {
        self.nbase() + self.nf[..k].iter().map(|n| n + 1).sum::<usize>()
    }
    fn n(&self) -> usize {
        self.nbase() + self.nf.iter().map(|n| n + 1).sum::<usize>()
    }
    /// Map option `k`'s program column `c` (in `base + f_k`) to the global one.
    fn map(&self, k: usize, c: usize) -> usize {
        if c < self.nb {
            c
        } else if c < self.nb + self.nf[k] {
            self.a(k) + 1 + (c - self.nb)
        } else {
            self.nb + (c - self.nb - self.nf[k])
        }
    }
}

fn with(base: &Program, f: &Feature) -> Program {
    let mut p = base.clone();
    p.features.push(f.clone());
    p
}

struct State {
    base: Program,
    options: Vec<Feature>,
    a: Vec<f64>,
}

impl State {
    fn theta(&self, l: &Layout) -> Vec<f64> {
        let mut t = self.base.params();
        for (k, f) in self.options.iter().enumerate() {
            t.push(self.a[k]);
            t.extend(f.params());
        }
        debug_assert_eq!(t.len(), l.n());
        t
    }
    fn set(&mut self, l: &Layout, t: &[f64]) {
        self.base.set_params(&t[..l.nbase()]);
        for k in 0..self.options.len() {
            let i = l.a(k);
            self.a[k] = t[i];
            self.options[k].set_params(&t[i + 1..i + 1 + l.nf[k]]);
        }
    }
    fn valid(&self) -> bool {
        self.base.valid() && self.options.iter().all(|f| with(&self.base, f).valid())
    }
}

struct Lin {
    nll: f64,
    r: Vec<f64>,
    j: Vec<f64>,
}

/// Evaluate the blend at `s`: renders `base` and every `base + f_k`.
fn render(rend: &mut Renderer, setup: &Setup, s: &State, jac: bool) -> Result<(Eval, Vec<Eval>), String> {
    let e0 = rend.eval(&s.base, setup, jac)?;
    let mut ek = Vec::new();
    for f in &s.options {
        ek.push(rend.eval(&with(&s.base, f), setup, jac)?);
    }
    Ok((e0, ek))
}

fn linearise(l: &Layout, s: &State, e0: &Eval, ek: &[Eval], target: &Target, sn: f64, huber: Option<f64>, jac: bool) -> Lin {
    let n = l.n();
    let n0 = l.nbase();
    let asum: f64 = s.a.iter().sum();
    let mut r = Vec::new();
    let mut j = Vec::new();
    let mut nll = 0.0;
    let rho = |d: f64| match huber {
        Some(k) => crate::look::huber_rho(d, k),
        None => 0.5 * d * d,
    };
    let irls = |d: f64| huber.map_or(1.0, |k| crate::look::huber_w(d, k));
    // image channel, then (if the target has it) the chromatic coverage channel
    for chan in 0..2 {
        if chan == 1 && target.cov_obs.is_empty() {
            break;
        }
        for v in 0..e0.img.len() {
            let (m0, obs, s_n): (&Vec<f64>, &Vec<f64>, f64) =
                if chan == 0 { (&e0.img[v], &target.img[v], sn) } else { (&e0.cov[v], &target.cov_obs[v], target.cov_sigma[v]) };
            let mk = |k: usize| if chan == 0 { &ek[k].img[v] } else { &ek[k].cov[v] };
            let jk = |e: &Eval, p: usize, c: usize| {
                let vj = &e.jac.as_ref().unwrap()[v];
                if chan == 0 { vj.img[p * vj.np + c] } else { vj.mask[p * vj.np + c] }
            };
            for p in 0..m0.len() {
                let wt = target.w(v, p);
                if wt == 0.0 {
                    continue;
                }
                let mut m = (1.0 - asum) * m0[p];
                for k in 0..s.options.len() {
                    m += s.a[k] * mk(k)[p];
                }
                let d = (m - obs[p]) / s_n;
                nll += wt * rho(d);
                let sc = (wt * irls(d)).sqrt();
                r.push(sc * d);
                if jac {
                    let mut row = vec![0.0; n];
                    for c in 0..n0 {
                        row[c] += (1.0 - asum) * jk(e0, p, c);
                    }
                    for k in 0..s.options.len() {
                        let np = n0 + l.nf[k];
                        for c in 0..np {
                            row[l.map(k, c)] += s.a[k] * jk(&ek[k], p, c);
                        }
                        row[l.a(k)] += mk(k)[p] - m0[p];
                    }
                    j.extend(row.into_iter().map(|x| x * sc / s_n));
                }
            }
        }
    }
    Lin { nll, r, j }
}

fn objective(l: &Layout, s: &State, nll: f64, lengths: &[f64], o: &Options, beta: f64) -> f64 {
    let _ = l;
    nll + s.a.iter().zip(lengths).map(|(a, len)| o.length_weight * len * a + beta * a * (1.0 - a)).sum::<f64>()
}

/// Fit amplitudes and dimensions together from `a0`.
pub fn fit(setup: &Setup, target: &Target, sigma2: f64, prob: &Problem, a0: &[f64], o: &Options) -> Result<AmpFit, String> {
    let l = Layout::new(prob);
    let n = l.n();
    let sn = sigma2.sqrt();
    let mut rend = Renderer::new(setup.n_views());
    let lengths: Vec<f64> = prob.options.iter().map(|f| length(&prob.base, f)).collect();
    let mut s = State { base: prob.base.clone(), options: prob.options.clone(), a: a0.to_vec() };
    // bounds: the base's and each option's own (from `base + f_k`), amplitudes in [0, 1]
    let mut lo = vec![0.0; n];
    let mut hi = vec![0.0; n];
    let bi = prob.base.param_info();
    for c in 0..l.nbase() {
        (lo[c], hi[c]) = (bi[c].lo, bi[c].hi);
    }
    for (k, f) in prob.options.iter().enumerate() {
        let pi = with(&prob.base, f).param_info();
        for c in l.nb..l.nb + l.nf[k] {
            let g = l.map(k, c);
            (lo[g], hi[g]) = (pi[c].lo, pi[c].hi);
        }
        (lo[l.a(k)], hi[l.a(k)]) = (0.0, 1.0);
    }
    let (mut e0, mut ek) = render(&mut rend, setup, &s, true)?;
    let mut evals = 1 + s.options.len();
    let mut trace = Vec::new();
    for (si, &(beta, iters)) in o.stages.iter().enumerate() {
        let mut lin = linearise(&l, &s, &e0, &ek, target, sn, o.huber, true);
        let mut cur = objective(&l, &s, lin.nll, &lengths, o, beta);
        let mut mu = 1e-3;
        for _ in 0..iters {
            let (mut a, mut g) = crate::fit::normal_eq(&lin.j, &lin.r, n);
            for k in 0..s.options.len() {
                let i = l.a(k);
                g[i] += o.length_weight * lengths[k] + beta * (1.0 - 2.0 * s.a[k]);
                // a feature that is (nearly) off has no say about its own dimensions
                if s.a[k] < o.freeze_below {
                    for c in i + 1..i + 1 + l.nf[k] {
                        for q in 0..n {
                            a[c * n + q] = 0.0;
                            a[q * n + c] = 0.0;
                        }
                        a[c * n + c] = 1.0;
                        g[c] = 0.0;
                    }
                }
            }
            let th = s.theta(&l);
            let mut accepted = None;
            for _ in 0..8 {
                let mut m = a.clone();
                for k in 0..n {
                    m[k * n + k] += mu * a[k * n + k].max(1e-9) + 1e-9;
                }
                let Some(delta) = solve(&m, &g.iter().map(|x| -x).collect::<Vec<_>>(), n) else {
                    mu *= 4.0;
                    continue;
                };
                let mut tn: Vec<f64> = (0..n).map(|c| (th[c] + delta[c]).clamp(lo[c], hi[c])).collect();
                let all: Vec<usize> = (0..s.options.len()).collect();
                let groups: Vec<&[usize]> = if o.exclusive { vec![&all[..]] } else { o.groups.iter().map(|g| &g[..]).collect() };
                for g in groups {
                    let sum: f64 = g.iter().map(|&k| tn[l.a(k)]).sum();
                    if sum > 1.0 {
                        for &k in g {
                            tn[l.a(k)] /= sum;
                        }
                    }
                }
                let mut cand = State { base: s.base.clone(), options: s.options.clone(), a: s.a.clone() };
                cand.set(&l, &tn);
                if !cand.valid() {
                    mu *= 4.0;
                    continue;
                }
                let Ok((c0, ck)) = render(&mut rend, setup, &cand, false) else {
                    mu *= 4.0;
                    continue;
                };
                evals += 1 + cand.options.len();
                let cl = linearise(&l, &cand, &c0, &ck, target, sn, o.huber, false);
                let tot = objective(&l, &cand, cl.nll, &lengths, o, beta);
                if tot < cur {
                    accepted = Some((cand, tot));
                    mu = (mu / 3.0).max(1e-7);
                    break;
                }
                mu *= 4.0;
            }
            let Some((cand, tot)) = accepted else { break };
            let rel = (cur - tot) / cur.abs().max(1e-12);
            s = cand;
            (e0, ek) = render(&mut rend, setup, &s, true)?;
            evals += 1 + s.options.len();
            lin = linearise(&l, &s, &e0, &ek, target, sn, o.huber, true);
            cur = objective(&l, &s, lin.nll, &lengths, o, beta);
            trace.push(Step { stage: si, beta, a: s.a.clone(), theta: s.options.iter().map(|f| f.params()).collect(), nll: lin.nll, total: cur });
            if rel < 1e-6 {
                break;
            }
        }
    }
    let mut program = s.base.clone();
    for (k, f) in s.options.iter().enumerate() {
        if s.a[k] >= 0.5 {
            program.features.push(f.clone());
        }
    }
    Ok(AmpFit { a: s.a, base: s.base, options: s.options, program, lengths, trace, evals })
}

/// The anneal used for finals: to 1e5 nats (a partial feature can absorb
/// more residual than its own length; see `examples/recon_amp` (b)).
pub fn long_stages() -> Vec<(f64, usize)> {
    vec![(0.0, 12), (10.0, 6), (100.0, 6), (1000.0, 6), (1e4, 6), (1e5, 6)]
}

/// A counterbore alternative for a hole of radius `r` in a plate of height
/// `h`: outer radius `r`, inner `0.55 r`, depth `0.4 h` (the shape of the
/// wrong reading on development part 3016).
pub const CB_INNER: f64 = 0.55;
/// Its depth as a fraction of the plate height.
pub const CB_DEPTH: f64 = 0.4;

/// The relaxation of a recovered program's hole-or-counterbore choices:
/// every loose `Hole` becomes the pair {that hole, a counterbore of its
/// radius}, every `Counterbore` the pair {a hole of its outer radius, that
/// counterbore}, each pair at 0.5/0.5 on its own simplex; everything else
/// stays in the base. `None` when the program has neither.
pub fn hole_or_counterbore(prog: &Program) -> Option<(Problem, Vec<f64>, Vec<Vec<usize>>)> {
    let mut base = prog.clone();
    base.features.retain(|f| !matches!(f, Feature::Hole { .. } | Feature::Counterbore { .. }));
    let mut options = Vec::new();
    let mut a0 = Vec::new();
    let mut groups = Vec::new();
    for f in &prog.features {
        let (h, c) = match *f {
            Feature::Hole { x, y, r } => (f.clone(), Feature::Counterbore { x, y, r: CB_INNER * r, cr: r, cd: CB_DEPTH * prog.h }),
            Feature::Counterbore { x, y, cr, .. } => (Feature::Hole { x, y, r: cr }, f.clone()),
            _ => continue,
        };
        // An alternative the builder would refuse (too thin, too close to an edge) is left out;
        // the feature then keeps its amplitude alone and can only stay or go.
        let alts: Vec<Feature> = [h, c].into_iter().filter(|g| with(&base, g).valid()).collect();
        if alts.is_empty() {
            base.features.push(f.clone());
            continue;
        }
        groups.push((options.len()..options.len() + alts.len()).collect());
        a0.extend(std::iter::repeat_n(1.0 / alts.len() as f64, alts.len()));
        options.extend(alts);
    }
    if options.is_empty() {
        return None;
    }
    Some((Problem { base, options }, a0, groups))
}

/// Amplitude finals on a v1 recovery: relax its hole-or-counterbore
/// choices, fit, emit, then polish the emitted program as v1 does.
/// Returns the polished program (uncanonicalised, with its pose) and the
/// amplitude fit; `None` when there is nothing to relax.
pub fn finals(v: &crate::v1::V1, huber: f64) -> Result<Option<(Program, AmpFit)>, String> {
    let Some((prob, a0, groups)) = hole_or_counterbore(&v.rec.fit.prog) else { return Ok(None) };
    let o = Options { stages: long_stages(), huber: Some(huber), groups, ..Options::default() };
    let s2 = v.sigma.1 * v.sigma.1;
    let r = fit(&v.setup, &v.target, s2, &prob, &a0, &o)?;
    let mut f = crate::fit::Fitter::with_sigma2(v.setup.clone(), v.target.clone(), s2).robust(Some(huber));
    let levels = [crate::fit::Level { sigma: 1.0, lambda: 0.0, iters: 3 }, crate::fit::Level { sigma: 0.0, lambda: 0.0, iters: 8 }];
    let prog = match f.fit(&r.program, &levels) {
        Ok(pf) => pf.prog,
        Err(_) => r.program.clone(),
    };
    Ok(Some((prog, r)))
}
