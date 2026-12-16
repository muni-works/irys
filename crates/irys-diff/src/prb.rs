//! Path replay backpropagation (Vicini, Speierer & Jakob, SIGGRAPH 2021) on
//! a wavefront, over one scene: a rough-conductor ball on a grey floor under
//! a sky with a soft sun.
//!
//! # The estimator, and its derivative
//!
//! A path that leaves the camera, scatters at vertices `1 … k` and escapes
//! to the sky collects, after each escape or emitter hit, a term
//!
//! ```text
//! L = Σ_k  T_k · Le_k,      T_k = Π_{j<k} f_j cos_j / p_j
//! ```
//!
//! where `p_j` is the pdf the direction was *actually drawn from*. Sampling
//! is detached: `p_j` is the number the sampler returned, not a function of
//! `θ`. That is what keeps the gradient unbiased — the expectation of
//! `f/p · g` over `ω ~ p` is `∫ f g dω` whatever `p` is, so `∂θ` passes
//! through the integral onto `f` alone (no boundary terms: `θ` moves no
//! geometry, so no discontinuity in `ω` moves with it). Then
//!
//! ```text
//! ∂L/∂θ = Σ_k T_k Le_k Σ_{j<k} ∂θ log f_j
//!       = Σ_j ∂θ log f_j · Σ_{k>j} T_k Le_k
//!       = Σ_j ∂θ log f_j · (L − L_j)
//! ```
//!
//! with `L_j` what the path had collected before it scattered at `j`. Given
//! the loss's adjoint `δL` for the path, each vertex contributes
//!
//! ```text
//! δθ += δL · (L − L_j) · ∂θ f_j / f_j
//! ```
//!
//! which is the IR's adjoint lowering with `δf_j = δL (L − L_j) / f_j`. (The
//! design's "`(L − L_so_far) · ∂f/∂θ`" is this with the `1/f_j` folded in:
//! the remaining radiance already carries `f_j` once.)
//!
//! # The two passes
//!
//! The forward pass keeps one number per path, `L`. The replay pass reseeds
//! every path's generator, walks the identical path again, and at each
//! vertex knows `L` (from the forward pass) and `L_j` (its own running sum),
//! which is everything the formula wants. Nothing is stored per vertex: the
//! wavefront's state is [`Path`] × paths plus one column buffer of the same
//! width, reused at every bounce. [`Stats::state_words`] counts it, and a
//! test holds it fixed while the depth changes.
//!
//! # Hero wavelengths
//!
//! A path carries [`Scene::wavelengths`] (default [`HERO`] = 4) stratified
//! wavelengths: the hero `λ₀` from the path's first uniform, the rest
//! rotated by `k/4` of the band (Wilkie et al. 2014). Directions are drawn
//! by the hero alone; every vertex is evaluated per (vertex, wavelength) —
//! a *lane* — so the graph's batch is `paths × 4` wide. GGX's sampler does
//! not depend on λ, so all four share the hero's pdf and the hero MIS
//! weight `p_k / Σ p` is `1/4` for each: the image averages the four lanes.
//! Each lane is a path in the PRB sense, with its own `L`, `L_j`, `δL`.

use std::sync::Arc;

use irys_core::{
    Aabb, Bvh, Geometry, Hit, Instance, InstanceHit, Point3, Ray, Tlas, Transform, TriMesh, Vec3,
};
use irys_light::spectrum::{hero_weight, sample_lambda_nm};
use irys_light::splats::{self, Splats};
use irys_prims::analytic::{Analytic, Prim};

use crate::ggx::{self, COLUMNS, DF, Graph, PARAMS, THETA, band_weights, normalize};
pub use crate::qmc::PathRng;

/// Most wavelengths a path carries (Wilkie et al., "Hero Wavelength Spectral
/// Sampling", EGSR 2014).
pub const HERO: usize = 4;

/// The `w` wavelengths of a path whose hero draw is `u`: the hero, then
/// `w − 1` more rotated by `k/w` of the band, so the set is stratified.
pub fn wavelengths(u: f64, w: usize) -> [f64; HERO] {
    std::array::from_fn(|k| {
        let v = u + k as f64 / w as f64;
        sample_lambda_nm(v - v.floor())
    })
}
use crate::ir::Program;

/// SplitMix64, keyed per path. Replay determinism is this generator being
/// reseeded to the same key and consumed in the same order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rng(u64);

impl Rng {
    /// The generator for path `path` of the frame drawn with `seed`.
    pub fn new(seed: u64, path: u64) -> Self {
        let mut r = Self(seed ^ path.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        r.next();
        r
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// The derivatives beyond the conductor's `θ`: the diffuse bands and, per
/// splat, `(∂/∂dc_r, ∂/∂dc_g, ∂/∂dc_b, ∂/∂opacity)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Extra {
    /// `∂/∂d` for [`Scene::diffuse_bands`].
    pub diffuse: [f64; 3],
    /// Per splat, when [`Scene::splat_grad`] is on; empty otherwise.
    pub splats: Vec<[f64; 4]>,
}

/// One splat a segment crossed, in compositing order.
struct SplatHit {
    index: u32,
    alpha: f32,
    colour: [f32; 3],
    /// Transmittance in front of it.
    t: f32,
}

/// [`splats::composite`], step for step (the same f32 operations, so the
/// segment is identical), also listing the splats it crossed.
fn composite_hits(
    bvh: &Bvh<Splats>,
    ray: &Ray,
    t_min: f64,
    t_max: f64,
    hits: &mut Vec<SplatHit>,
) -> splats::SplatSegment {
    hits.clear();
    let mut seg = splats::SplatSegment::default();
    if bvh.geometry().is_empty() {
        return seg;
    }
    let dir = ray.direction;
    for hit in bvh.trace(ray) {
        if hit.t <= t_min {
            continue;
        }
        if hit.t >= t_max {
            break;
        }
        let (i, alpha) = splats::unpack_payload(hit.payload);
        let alpha = alpha.clamp(0.0, 1.0);
        if alpha <= 0.0 {
            continue;
        }
        let c = bvh.geometry().colour(i as usize, dir);
        hits.push(SplatHit { index: i, alpha, colour: c, t: seg.transmittance });
        let w = seg.transmittance * alpha;
        for ch in 0..3 {
            seg.radiance[ch] += w * c[ch];
        }
        seg.transmittance *= 1.0 - alpha;
        if seg.transmittance <= 1e-4 {
            seg.transmittance = 0.0;
            break;
        }
    }
    seg
}

/// What an opaque primitive is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface {
    /// The rough conductor: `θ`'s GGX graph.
    Conductor,
    /// The grey Lambertian floor, θ-free ([`Scene::floor_albedo`]).
    Diffuse,
    /// A black, one-sided area light of radiance [`Scene::emission`]
    /// (spectrally flat), θ-free, emitting on the side its winding faces. Phase 3: next-event estimation samples
    /// every emitter triangle by area ([`Scene::lights`]).
    Emitter,
}

/// Every opaque primitive of a scene behind one [`Geometry`], so one tree
/// holds them: index `i < mesh.len()` is triangle `i`, past that analytic
/// primitive `i − mesh.len()`. Hits report this combined index.
pub struct Opaque {
    mesh: TriMesh,
    analytic: Analytic,
    surfaces: Vec<Surface>,
}

impl Opaque {
    /// A mesh, all of `mesh_surface`, and analytic prims, one surface each.
    pub fn new(
        mesh: TriMesh,
        mesh_surface: Surface,
        analytic: Analytic,
        analytic_surfaces: &[Surface],
    ) -> Self {
        assert_eq!(
            analytic.len(),
            analytic_surfaces.len(),
            "one surface per prim"
        );
        let mut surfaces = vec![mesh_surface; mesh.len()];
        surfaces.extend_from_slice(analytic_surfaces);
        Self {
            mesh,
            analytic,
            surfaces,
        }
    }

    /// The triangles.
    pub fn mesh(&self) -> &TriMesh {
        &self.mesh
    }

    /// The analytic primitives.
    pub fn analytic(&self) -> &Analytic {
        &self.analytic
    }

    /// What primitive `i` (combined index) is made of.
    pub fn surface(&self, i: usize) -> Surface {
        self.surfaces[i]
    }
}

impl Geometry for Opaque {
    fn len(&self) -> usize {
        self.mesh.len() + self.analytic.len()
    }

    fn bounds(&self, i: usize) -> Aabb {
        let nt = self.mesh.len();
        if i < nt {
            self.mesh.bounds(i)
        } else {
            self.analytic.bounds(i - nt)
        }
    }

    fn intersect(&self, ray: &Ray, i: usize, t_min: f64, t_max: f64) -> Option<Hit> {
        let nt = self.mesh.len();
        let hit = if i < nt {
            self.mesh.intersect(ray, i, t_min, t_max)
        } else {
            self.analytic.intersect(ray, i - nt, t_min, t_max)
        };
        hit.map(|mut h| {
            h.prim = i as u32;
            h
        })
    }
}

/// A splat's baked radiance at `lambda_nm`: its linear-sRGB colour lifted
/// onto the conductor's three-hat basis (450, 550, 650 nm — blue, green,
/// red). Linear, so it commutes with the compositor's sums. The GPU does the
/// same in `wavefront.wgsl`.
pub fn splat_radiance(rgb: [f32; 3], lambda_nm: f64) -> f64 {
    let w = band_weights(lambda_nm);
    w[0] * rgb[2] as f64 + w[1] * rgb[1] as f64 + w[2] * rgb[0] as f64
}

/// Where one instance of a bottom-level tree sits, and what it is tinted.
#[derive(Debug, Clone)]
pub struct Placement {
    /// Index into the scene's bottom-level trees.
    pub blas: usize,
    /// Object → world.
    pub to_world: Transform,
    /// Multiplies the diffuse albedo of this instance's diffuse prims.
    pub albedo: f64,
    /// Whether [`Scene::floor_checker`] patterns this instance.
    pub checker: bool,
}

impl Placement {
    /// Tree `blas` placed by `to_world`, untinted.
    pub fn new(blas: usize, to_world: Transform) -> Self {
        Self {
            blas,
            to_world,
            albedo: 1.0,
            checker: true,
        }
    }

    /// The same placement with diffuse albedo scaled by `albedo`, and no
    /// checker.
    pub fn tinted(mut self, albedo: f64) -> Self {
        self.albedo = albedo;
        self.checker = false;
        self
    }
}


/// The environment: a dim sky gradient and a sun lobe,
/// `L(d) = sky · tint(λ) (0.15 + 0.25 max(d_z, 0)) + sun_radiance · e^{κ (d·sun − 1)}`.
/// The lobe is a von Mises–Fisher density up to scale, so it can be sampled
/// exactly; [`Env::default`] is phases 1–2b's sky.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Env {
    /// Unit direction to the sun.
    pub sun: Vec3,
    /// Lobe concentration: angular radius ≈ 1/√κ.
    pub kappa: f64,
    /// Peak sun radiance.
    pub sun_radiance: f64,
    /// Scale of the gradient.
    pub sky: f64,
    /// Share of light samples [`Env::sample`] sends at the sun lobe, the
    /// rest uniform over the sphere for the gradient. `None` (the default
    /// since phase 5a) is speed round 3's share by peak radiance
    /// ([`Env::pick_by_peak`]), recomputed from the current radiances;
    /// `Some(p)` fixes it ([`Env::with_pick`]; phases 1–3 used
    /// [`SUN_PICK`]).
    pub pick: Option<f64>,
}

/// The fixed share every phase before 5a rendered with.
pub const SUN_PICK: f64 = 0.5;

impl Default for Env {
    fn default() -> Self {
        Self {
            sun: Vec3::new(0.5, -0.35, 0.8).normalize(),
            kappa: 40.0,
            sun_radiance: 6.0,
            sky: 1.0,
            pick: None,
        }
    }
}

impl Env {
    /// Radiance towards `d` at `lambda_nm`.
    pub fn radiance(&self, d: Vec3, lambda_nm: f64) -> f64 {
        let tint = 1.0 + 0.4 * (550.0 - lambda_nm) / 200.0;
        tint * self.sky * (0.15 + 0.25 * d.z.max(0.0))
            + self.sun_radiance * (self.kappa * (d.dot(self.sun) - 1.0)).exp()
    }

    /// The share [`Env::sample`] sends at the sun lobe: the fixed one, or
    /// by peak radiance, sun against the gradient's peak (speed round 3):
    /// the sun lobe is what a BSDF sample cannot find, the smooth gradient
    /// is what it can, so NEE spends little there. Unbiased for any share:
    /// the pdf MIS and the estimator divide by is the mixture's.
    pub fn sun_pick(&self) -> f64 {
        if let Some(p) = self.pick {
            return p;
        }
        let sun = self.sun_radiance.max(0.0);
        let sky = self.sky.max(0.0) * 0.4;
        if sun + sky > 0.0 { sun / (sun + sky) } else { SUN_PICK }
    }

    /// The same environment with the share by peak radiance (the default).
    pub fn pick_by_peak(mut self) -> Self {
        self.pick = None;
        self
    }

    /// The same environment with a fixed sun share `p`.
    pub fn with_pick(mut self, p: f64) -> Self {
        self.pick = Some(p);
        self
    }

    /// A light-sampling direction from three uniforms: the first picks the
    /// sun lobe (vMF, exactly) or the uniform sphere for the sky gradient.
    /// Detached, like every sampler here.
    pub fn sample(&self, u: [f64; 3]) -> Vec3 {
        let phi = 2.0 * std::f64::consts::PI * u[2];
        let pick = self.sun_pick();
        if u[0] < pick {
            let k = self.kappa;
            let c = (1.0 + (u[1] + (1.0 - u[1]) * (-2.0 * k).exp()).ln() / k).clamp(-1.0, 1.0);
            let r = (1.0 - c * c).max(0.0).sqrt();
            let (t, b) = basis(self.sun);
            t * (r * phi.cos()) + b * (r * phi.sin()) + self.sun * c
        } else {
            let z = 1.0 - 2.0 * u[1];
            let r = (1.0 - z * z).max(0.0).sqrt();
            Vec3::new(r * phi.cos(), r * phi.sin(), z)
        }
    }


    /// The density [`Env::sample`] draws from, per steradian.
    pub fn pdf(&self, d: Vec3) -> f64 {
        let k = self.kappa;
        let vmf = k / (2.0 * std::f64::consts::PI * (1.0 - (-2.0 * k).exp()))
            * (k * (d.dot(self.sun) - 1.0)).exp();
        let pick = self.sun_pick();
        pick * vmf + (1.0 - pick) / (4.0 * std::f64::consts::PI)
    }
}

/// Every emitter triangle of a scene in world space, with the cumulative
/// area distribution light sampling picks them by. One emission for all, so
/// area is power; a light tree buys nothing until emitters differ (phase 3
/// notes).
#[derive(Debug, Clone, Default)]
pub struct Lights {
    /// World-space vertices.
    pub tris: Vec<[Point3; 3]>,
    /// Cumulative area share, ending at 1.
    pub cdf: Vec<f64>,
    /// Total area.
    pub area: f64,
}

impl Lights {
    fn gather(blas: &[Arc<Bvh<Opaque>>], placements: &[Placement]) -> Self {
        let mut tris = Vec::new();
        for p in placements {
            let o = blas[p.blas].geometry();
            let m = o.mesh();
            for (i, t) in m.triangles().iter().enumerate() {
                if o.surface(i) != Surface::Emitter {
                    continue;
                }
                tris.push(t.map(|k| p.to_world.apply_point(&m.positions()[k as usize])));
            }
            assert!(
                (0..o.analytic().len()).all(|k| o.surface(m.len() + k) != Surface::Emitter),
                "analytic emitters are not sampled"
            );
        }
        let areas: Vec<f64> = tris
            .iter()
            .map(|t| 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).norm())
            .collect();
        let area: f64 = areas.iter().sum();
        let mut acc = 0.0;
        let cdf = areas
            .iter()
            .map(|a| {
                acc += a;
                acc / area
            })
            .collect();
        Self { tris, cdf, area }
    }

    /// No emitters.
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// The triangle `u` picks: the first whose cumulative share exceeds it.
    pub fn pick(&self, u: f64) -> usize {
        self.cdf
            .partition_point(|&c| c <= u)
            .min(self.tris.len() - 1)
    }

    /// A point uniform over the emitters by area, and its unit normal.
    pub fn sample(&self, u0: f64, u1: f64, u2: f64) -> (Point3, Vec3) {
        let t = self.tris[self.pick(u0)];
        let r = u1.sqrt();
        let (b0, b1) = (1.0 - r, u2 * r);
        let p = Point3::from(
            t[0].coords() * b0 + t[1].coords() * b1 + t[2].coords() * (1.0 - b0 - b1),
        );
        (p, (t[1] - t[0]).cross(t[2] - t[0]).normalize())
    }
}

/// ReSTIR DI's knobs (Bitterli et al. 2020, in Lin et al. 2022's
/// generalized RIS with pairwise MIS). The device kernels are
/// `gpu/restir.wgsl`; the CPU reference has none and refuses a scene that
/// asks for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Restir {
    /// Candidates per pixel from the base light sampler (M0).
    pub candidates: u32,
    /// Spatial neighbours per pixel (k ≤ 9).
    pub neighbours: u32,
    /// Spatial radius, pixels (≤ 255).
    pub radius: u32,
    /// Reuse the previous frame's reservoir at the same slot
    /// ([`crate::gpu::GpuPrb::advance`] makes this frame's the previous).
    pub temporal: bool,
    /// Confidence cap, in frames.
    pub cap: u32,
}

impl Default for Restir {
    fn default() -> Self {
        Self {
            candidates: 8,
            neighbours: 3,
            radius: 16,
            temporal: true,
            cap: 20,
        }
    }
}

/// Path guiding's knobs: a grid of `res` cells along the scene's longest
/// side (×6 normal classes), 16 × 16 directional bins each, sampled with
/// probability `mix` against the cosine lobe once a cell has `min_samples`
/// training samples. GPU only (`gpu/guide.wgsl`); the CPU reference refuses
/// it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Guide {
    /// Cells along the longest side of the scene's bounds.
    pub res: u32,
    /// Probability of drawing from the guide in a trained cell.
    pub mix: f64,
    /// Samples a cell needs before it guides.
    pub min_samples: u32,
}

impl Default for Guide {
    fn default() -> Self {
        Self {
            res: 16,
            mix: 0.5,
            min_samples: 64,
        }
    }
}

/// [`Scene::roulette`]'s knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Roulette {
    /// The first vertex (0 is the camera ray's hit) that may end a path.
    pub start: u32,
    /// The least survival probability.
    pub floor: f64,
}

impl Default for Roulette {
    fn default() -> Self {
        Self {
            start: 3,
            floor: 0.1,
        }
    }
}

impl Scene {
    /// The roulette at a vertex with `vertex` vertices before it and
    /// throughput proxy `proxy`: 1 when off or too early (no draw), else one
    /// draw and the survival probability, or 0 when the path ends.
    fn roulette_at(&self, vertex: u32, proxy: f64, rng: &mut PathRng) -> f64 {
        match self.roulette {
            Some(r) if vertex >= r.start => {
                let u = rng.uniform();
                // f32, as the device computes it
                let q = (proxy as f32).clamp(r.floor as f32, 1.0) as f64;
                if u < q { q } else { 0.0 }
            }
            _ => 1.0,
        }
    }
}

/// One light sample: direction, solid-angle pdf, distance to the point on
/// an emitter (∞ for the environment), and which it is.
#[derive(Debug, Clone, Copy)]
pub struct LightDraw {
    /// Unit direction.
    pub dir: Vec3,
    /// Solid-angle pdf, the pick included.
    pub pdf: f64,
    /// Distance to the emitter point; ∞ for the environment.
    pub dist: f64,
    /// An emitter, not the environment.
    pub emitter: bool,
}

/// The power heuristic (β = 2): the weight of the strategy with pdf `a`
/// against the one with pdf `b`.
pub fn mis(a: f64, b: f64) -> f64 {
    let (a2, b2) = (a * a, b * b);
    if a2 + b2 > 0.0 { a2 / (a2 + b2) } else { 0.0 }
}

/// The scene: bottom-level trees of opaque prims placed by a [`Tlas`], the
/// camera and the environment; optionally a splat cloud.
pub struct Scene {
    pub(crate) blas: Vec<Arc<Bvh<Opaque>>>,
    pub(crate) tlas: Tlas<Opaque>,
    /// By instance payload (the index it was placed with).
    pub(crate) placements: Vec<Placement>,
    /// Gaussian splats, composited front to back along every segment
    /// ([`splats::composite`]): emissive and absorbing, θ-free.
    pub(crate) splats: Option<Bvh<Splats>>,
    /// Image width and height in pixels.
    pub size: (usize, usize),
    /// Paths per pixel.
    pub spp: usize,
    /// Longest path, in surface vertices.
    pub depth: usize,
    /// Wavelengths per path, `1 ..= HERO`. One is plain hero sampling.
    pub wavelengths: usize,
    /// The floor's (grey, θ-free) albedo.
    pub floor_albedo: f64,
    /// When set, every diffuse surface's albedo is a spectrum, three hats
    /// over the band like the conductor's F0: at wavelength `λ` a diffuse
    /// vertex has albedo `placement · checker · Σ_k b_k(λ) d_k`, and PRB
    /// differentiates the image with respect to `d` ([`gradient_diffuse`]).
    /// `None` is the grey [`Scene::floor_albedo`], bit for bit. Russian
    /// roulette's proxy keeps the grey albedo, so the decision stays θ-free.
    pub diffuse_bands: Option<[f64; 3]>,
    /// Differentiate the splats: each splat's DC colour (RGB) and base
    /// opacity ([`gradient_splats`]). Off, the splat walk is the plain
    /// compositor's.
    pub splat_grad: bool,
    /// When set, diffuse surfaces are a checker of this square size, the
    /// odd squares at [`CHECKER_DARK`] of the albedo.
    pub floor_checker: Option<f64>,
    /// When set, the conductor samples at this roughness instead of the
    /// current one. Paths then do not move with `θ`, so central differences
    /// with common random numbers see exactly the estimator PRB
    /// differentiates — the tight test.
    pub frozen_alpha: Option<f64>,
    /// Next-event estimation: a shadow ray to [`Env::sample`] at every
    /// vertex, combined with BSDF sampling by the power heuristic. Off, the
    /// estimator is phases 1–2b's, bit for bit. Not with splats (shadow rays
    /// would have to composite them).
    pub nee: bool,
    /// The sky and sun.
    pub env: Env,
    /// Radiance of every [`Surface::Emitter`] prim (flat spectrum).
    pub emission: f64,
    /// With emitters and a lit sky, the share of light samples sent to the
    /// environment; the rest pick an emitter triangle by area. See
    /// [`Scene::env_pick`].
    pub env_share: f64,
    /// Emitter triangles in world space, for light sampling.
    pub(crate) lights: Lights,
    /// Trace the last vertex's BSDF ray too, for emission only (the sky or
    /// an emitter, MIS-weighted, no further vertex). Then a path of `depth`
    /// vertices collects exactly the light of up to `depth` scatterings by
    /// both strategies, which is Cycles' `max_bounces = depth − 1`; off, the
    /// last vertex's light is its NEE share alone (phases 1–2, bit for bit).
    pub complete: bool,
    /// ReSTIR DI at the first vertex (GPU only; see `gpu/restir.wgsl`).
    /// `None` is the plain NEE draw.
    pub restir: Option<Restir>,
    /// Draw every path's uniforms from its pixel's shuffled, scrambled
    /// Sobol sequence ([`crate::qmc`]) instead of SplitMix64. The frame
    /// seed's low 32 bits are the frame's place in the sequence (frame `f`
    /// is samples `f · spp …`), the high 32 bits the scramble. Not in point
    /// mode, which keeps the random stream.
    pub qmc: bool,
    /// Importance-sample wavelengths by the film's response
    /// ([`crate::qmc::Spectral`]) instead of uniformly.
    pub spectral_is: bool,
    /// Russian roulette: from this vertex on, each vertex continues with
    /// probability `q = clamp(proxy, floor, 1)` and divides the throughput
    /// by it. The proxy is the product of the diffuse albedos over the
    /// earlier survivals' `q` — a throughput without the conductor's `f`, so
    /// it is θ-free, the decision is detached, and CRN central differences
    /// see the same paths.
    pub roulette: Option<Roulette>,
    /// Online path guiding at diffuse vertices (GPU only; see
    /// `gpu/guide.wgsl`). `None` is cosine sampling.
    pub guide: Option<Guide>,
    /// When set, the frame is these primary rays instead of the image's:
    /// path `i` leaves the camera through camera-plane point `points[i]`
    /// (`(sx, sy)`, [`Scene::screen`]) and is keyed `i / 2`, so the two rays
    /// of a pair — the two sides of an edge sample ([`crate::vis`]) — draw
    /// the same wavelengths and the same uniforms after the camera.
    pub(crate) points: Option<Vec<[f64; 2]>>,
    /// With [`Scene::points`]: each point's own primary ray (world origin,
    /// direction), overriding the camera — the training batch's many
    /// cameras in one frame ([`Scene::set_point_rays`]).
    pub(crate) point_rays: Option<Vec<([f64; 3], [f64; 3])>>,
    pub(crate) tan_half: f64,
    pub(crate) eye: Point3,
    pub(crate) forward: Vec3,
    pub(crate) right: Vec3,
    pub(crate) up: Vec3,
}

/// The odd checker squares' share of the floor albedo.
pub const CHECKER_DARK: f64 = 0.55;

impl Scene {
    /// The marble-like test scene at `w × h`, `spp` paths per pixel: the
    /// ball and a disc floor, two analytic prims.
    pub fn new(w: usize, h: usize, spp: usize) -> Self {
        let prims = vec![
            Prim::Sphere {
                center: Point3::new(0.0, 0.0, 1.0),
                radius: 1.0,
            },
            Prim::Disc {
                center: Point3::new(0.0, 0.0, 0.0),
                normal: irys_core::Dir3::new_normalize(Vec3::new(0.0, 0.0, 1.0)),
                radius: 30.0,
            },
        ];
        let opaque = Opaque::new(
            TriMesh::default(),
            Surface::Diffuse,
            Analytic::from_prims(prims),
            &[Surface::Conductor, Surface::Diffuse],
        );
        Self::one(opaque, None, (w, h), spp, 20.0)
    }

    /// Phase 2b's scene: the ball on a triangle-mesh floor (a 16 × 16 grid,
    /// 512 triangles, checkered), in front of a bush of [`BUSH_SPLATS`]
    /// Gaussian splats.
    pub fn garden(w: usize, h: usize, spp: usize) -> Self {
        let opaque = Opaque::new(
            grid_floor(16, 12.0),
            Surface::Diffuse,
            Analytic::from_prims(vec![Prim::Sphere {
                center: Point3::new(0.0, 0.0, 1.0),
                radius: 1.0,
            }]),
            &[Surface::Conductor],
        );
        let mut s = Self::one(
            opaque,
            Some(Bvh::build(bush(BUSH_SPLATS, 17))),
            (w, h),
            spp,
            24.0,
        );
        s.floor_checker = Some(1.0);
        s
    }

    /// Phase 2c's scene: one triangle-mesh ball ([`uv_sphere`], conductor)
    /// placed twice — once uniformly scaled, once squashed and turned, so the
    /// normal takes the inverse transpose — on the checkered mesh floor (a
    /// third instance, of a second tree). NEE on. Everything, camera
    /// included, is scaled by `scale`: 1000 is the same scene in millimetres.
    pub fn pair(w: usize, h: usize, spp: usize, scale: f64) -> Self {
        let ball = Opaque::new(
            uv_sphere(16, 32),
            Surface::Conductor,
            Analytic::from_prims(Vec::new()),
            &[],
        );
        let floor = Opaque::new(
            grid_floor(16, 12.0),
            Surface::Diffuse,
            Analytic::from_prims(Vec::new()),
            &[],
        );
        let s = |t: Transform| Transform::scale(scale, scale, scale).then(&t);
        let placements = vec![
            Placement::new(
                0,
                s(Transform::translation(-1.15, 0.0, 0.9).then(&Transform::scale(0.9, 0.9, 0.9))),
            ),
            Placement::new(
                0,
                s(Transform::translation(1.1, 0.6, 0.65)
                    .then(&Transform::rotation_z(0.6))
                    .then(&Transform::rotation_x(0.4))
                    .then(&Transform::scale(0.95, 0.7, 0.65))),
            ),
            Placement::new(1, s(Transform::identity())),
        ];
        let mut sc = Self::instanced(
            vec![ball, floor],
            placements,
            None,
            (w, h),
            spp,
            (
                Point3::new(0.0, -4.5 * scale, 2.2 * scale),
                Point3::new(0.0, 0.0, 0.8 * scale),
            ),
            24.0,
        );
        sc.floor_checker = Some(scale);
        sc.nee = true;
        sc
    }

    /// Phase 3's mesh-emitter scene: a grey Cornell box (interior
    /// `[−1, 1]² × [0, 2]`, open towards the camera at `y = −1`) lit by one
    /// emissive 0.6 × 0.5 quad just under the ceiling, facing down, a tall turned box and
    /// a conductor ball inside, black outside. NEE on, depth 8.
    pub fn cornell(w: usize, h: usize, spp: usize) -> Self {
        let mesh = |m: TriMesh, s: Surface| Opaque::new(m, s, Analytic::from_prims(Vec::new()), &[]);
        let slab = |lo: [f64; 3], hi: [f64; 3]| {
            let c = |k: usize| 0.5 * (lo[k] + hi[k]);
            let s = |k: usize| hi[k] - lo[k];
            Placement::new(
                0,
                Transform::translation(c(0), c(1), c(2)).then(&Transform::scale(s(0), s(1), s(2))),
            )
            .tinted(1.0)
        };
        let t = 0.05;
        let placements = vec![
            slab([-1.0 - t, -1.0, -t], [1.0 + t, 1.0 + t, 0.0]),
            slab([-1.0 - t, -1.0, 2.0], [1.0 + t, 1.0 + t, 2.0 + t]),
            slab([-1.0 - t, 1.0, 0.0], [1.0 + t, 1.0 + t, 2.0]),
            slab([-1.0 - t, -1.0, 0.0], [-1.0, 1.0, 2.0]),
            slab([1.0, -1.0, 0.0], [1.0 + t, 1.0, 2.0]),
            Placement::new(
                0,
                Transform::translation(-0.35, 0.3, 0.6)
                    .then(&Transform::rotation_z(0.3))
                    .then(&Transform::scale(0.6, 0.6, 1.2)),
            )
            .tinted(0.8),
            Placement::new(
                1,
                Transform::translation(0.45, -0.35, 0.35).then(&Transform::scale(0.35, 0.35, 0.35)),
            ),
            Placement::new(
                2,
                Transform::translation(0.0, 0.1, 1.995)
                    .then(&Transform::rotation_x(std::f64::consts::PI))
                    .then(&Transform::scale(0.6, 0.5, 1.0)),
            ),
        ];
        let mut s = Self::instanced(
            vec![
                mesh(cuboid(0.5, 0.5, 0.5), Surface::Diffuse),
                mesh(uv_sphere(32, 64), Surface::Conductor),
                mesh(grid_floor(1, 0.5), Surface::Emitter),
            ],
            placements,
            None,
            (w, h),
            spp,
            (Point3::new(0.0, -3.4, 1.0), Point3::new(0.0, 0.0, 1.0)),
            19.5,
        );
        s.floor_albedo = 0.75;
        s.nee = true;
        s.complete = true;
        s.depth = 8;
        s.emission = 12.0;
        s.env = Env {
            sky: 0.0,
            sun_radiance: 0.0,
            ..Env::default()
        };
        s
    }

    fn one(
        opaque: Opaque,
        splats: Option<Bvh<Splats>>,
        size: (usize, usize),
        spp: usize,
        half_fov_deg: f64,
    ) -> Self {
        Self::instanced(
            vec![opaque],
            vec![Placement::new(0, Transform::identity())],
            splats,
            size,
            spp,
            (Point3::new(0.0, -4.5, 2.2), Point3::new(0.0, 0.0, 0.8)),
            half_fov_deg,
        )
    }

    /// A scene of bottom-level trees placed by `placements` (one instance
    /// each, its payload its index), a pinhole camera at `eye` looking at
    /// `target` (`+z` up), NEE off and the default [`Env`].
    pub fn instanced(
        blas: Vec<Opaque>,
        placements: Vec<Placement>,
        splats: Option<Bvh<Splats>>,
        size: (usize, usize),
        spp: usize,
        (eye, target): (Point3, Point3),
        half_fov_deg: f64,
    ) -> Self {
        let blas: Vec<Arc<Bvh<Opaque>>> =
            blas.into_iter().map(|o| Arc::new(Bvh::build(o))).collect();
        let instances = placements
            .iter()
            .enumerate()
            .map(|(k, p)| {
                Instance::new(blas[p.blas].clone(), p.to_world.clone(), k)
                    .unwrap_or_else(|| panic!("placement {k}: empty tree or singular transform"))
            })
            .collect();
        let forward = (target - eye).normalize();
        let right = forward.cross(Vec3::new(0.0, 0.0, 1.0)).normalize();
        let up = right.cross(forward);
        let lights = Lights::gather(&blas, &placements);
        Self {
            blas,
            tlas: Tlas::build(instances),
            placements,
            splats,
            size,
            spp,
            depth: 4,
            wavelengths: HERO,
            floor_albedo: 0.5,
            diffuse_bands: None,
            splat_grad: false,
            floor_checker: None,
            frozen_alpha: None,
            nee: false,
            env: Env::default(),
            emission: 1.0,
            env_share: 0.5,
            lights,
            complete: false,
            restir: None,
            qmc: false,
            spectral_is: false,
            roulette: None,
            guide: None,
            points: None,
            point_rays: None,
            tan_half: half_fov_deg.to_radians().tan(),
            eye,
            forward,
            right,
            up,
        }
    }

    /// Path `i`'s generator for the frame drawn with `seed`.
    pub fn path_rng(&self, seed: u64, i: usize) -> PathRng {
        if self.qmc && self.points.is_none() {
            let spp = self.spp as u32;
            PathRng::Sobol {
                index: (seed as u32)
                    .wrapping_mul(spp)
                    .wrapping_add(i as u32 % spp),
                pixel: crate::qmc::hash2(i as u32 / spp, (seed >> 32) as u32),
                counter: 0,
            }
        } else {
            PathRng::Random(Rng::new(seed, self.path_key(i)))
        }
    }

    /// A path's wavelengths from its hero draw `u` ([`wavelengths`], or by
    /// importance with [`Scene::spectral_is`]).
    pub fn wavelengths_of(&self, u: f64) -> [f64; HERO] {
        if !self.spectral_is {
            return wavelengths(u, self.wavelengths);
        }
        let s = crate::qmc::Spectral::get();
        let w = self.wavelengths;
        std::array::from_fn(|k| {
            let v = u + k as f64 / w as f64;
            s.lambda(v - v.floor())
        })
    }

    /// The density wavelengths are drawn with, relative to uniform.
    pub fn lambda_pdf(&self, lambda_nm: f64) -> f64 {
        if self.spectral_is {
            crate::qmc::Spectral::get().pdf(lambda_nm)
        } else {
            1.0
        }
    }

    /// The emitter triangles, world space.
    pub fn lights(&self) -> &Lights {
        &self.lights
    }

    /// The share of light samples that go to the environment: 1 with no
    /// emitters (the phase 2 estimator, bit for bit), 0 with emitters under
    /// a black sky, [`Scene::env_share`] otherwise.
    pub fn env_pick(&self) -> f64 {
        if self.lights.is_empty() {
            1.0
        } else if self.env.sky == 0.0 && self.env.sun_radiance == 0.0 {
            0.0
        } else {
            self.env_share
        }
    }

    /// A light sample from `x` with three uniforms: the first picks the
    /// environment or an emitter triangle (and is reused, rescaled, by the
    /// pick), the other two place the point. `None` when the draw is
    /// degenerate (a grazing emitter, a point on `x`).
    pub fn sample_light(&self, x: Point3, u: [f64; 3]) -> Option<LightDraw> {
        let pe = self.env_pick();
        if u[0] < pe {
            let dir = self.env.sample([u[0] / pe, u[1], u[2]]);
            return Some(LightDraw {
                dir,
                pdf: pe * self.env.pdf(dir),
                dist: f64::INFINITY,
                emitter: false,
            });
        }
        let (p, n) = self.lights.sample((u[0] - pe) / (1.0 - pe), u[1], u[2]);
        let v = p - x;
        let d2 = v.norm_squared();
        let dist = d2.sqrt();
        if dist <= 0.0 {
            return None;
        }
        let dir = v / dist;
        // One-sided: only a point whose front faces `x` sends light.
        let cos_l = -n.dot(dir);
        let pdf = (1.0 - pe) * d2 / (self.lights.area * cos_l);
        (cos_l > 0.0 && pdf.is_finite()).then_some(LightDraw {
            dir,
            pdf,
            dist,
            emitter: true,
        })
    }

    /// The light-sampling pdf (solid angle) of a ray that escaped along `d`.
    pub fn light_pdf_env(&self, d: Vec3) -> f64 {
        let pe = self.env_pick();
        if pe == 0.0 { 0.0 } else { pe * self.env.pdf(d) }
    }

    /// The light-sampling pdf (solid angle) of a ray that hit an emitter at
    /// distance `t`, at cosine `cos_l` to its normal.
    pub fn light_pdf_emitter(&self, t: f64, cos_l: f64) -> f64 {
        (1.0 - self.env_pick()) * t * t / (self.lights.area * cos_l.abs())
    }

    /// The top-level tree.
    pub fn tlas(&self) -> &Tlas<Opaque> {
        &self.tlas
    }

    /// The bottom-level trees.
    pub fn blas(&self) -> &[Arc<Bvh<Opaque>>] {
        &self.blas
    }

    /// The placements, by instance payload.
    pub fn placements(&self) -> &[Placement] {
        &self.placements
    }

    /// Replace (or with `None`, remove) the splat cloud.
    pub fn set_splats(&mut self, splats: Option<Splats>) {
        self.splats = splats.map(Bvh::build);
    }

    /// The splat tree, if the scene has one.
    pub fn splats(&self) -> Option<&Bvh<Splats>> {
        self.splats.as_ref()
    }

    /// What the prim an instance hit is made of.
    pub fn surface(&self, h: &InstanceHit) -> Surface {
        self.blas[self.placements[h.payload].blas]
            .geometry()
            .surface(h.hit.prim as usize)
    }

    /// The diffuse albedo at `p`.
    pub fn albedo(&self, p: Point3) -> f64 {
        match self.floor_checker {
            Some(s) if ((p.x / s).floor() + (p.y / s).floor()).rem_euclid(2.0) == 1.0 => {
                self.floor_albedo * CHECKER_DARK
            }
            _ => self.floor_albedo,
        }
    }

    /// Paths in one frame: the image's, or one per [`Scene::set_points`]
    /// point.
    pub fn paths(&self) -> usize {
        match &self.points {
            Some(p) => p.len(),
            None => self.size.0 * self.size.1 * self.spp,
        }
    }

    /// The generator key of path `i`: `i`, or in point mode the pair `i / 2`.
    pub fn path_key(&self, i: usize) -> u64 {
        match self.points {
            Some(_) => (i / 2) as u64,
            None => i as u64,
        }
    }

    /// Trace these camera-plane points ([`Scene::screen`]) instead of the
    /// image, two per pair; `None` goes back to the image.
    pub fn set_points(&mut self, points: Option<Vec<[f64; 2]>>) {
        if let Some(p) = &points {
            assert!(p.len() % 2 == 0, "points come in pairs");
        }
        self.points = points;
        self.point_rays = None;
    }

    /// Give every point of [`Scene::points`] its own primary ray (world
    /// origin, unnormalised direction) instead of the camera's: B items'
    /// cameras traced in one frame, pairs still keyed together. `None`: the
    /// camera again.
    pub fn set_point_rays(&mut self, rays: Option<Vec<([f64; 3], [f64; 3])>>) {
        if let Some(r) = &rays {
            assert_eq!(Some(r.len()), self.points.as_ref().map(Vec::len), "one ray per point");
        }
        self.point_rays = rays;
    }

    /// The per-point rays, if any.
    pub fn point_rays(&self) -> Option<&[([f64; 3], [f64; 3])]> {
        self.point_rays.as_deref()
    }

    /// The points being traced, if any.
    pub fn points(&self) -> Option<&[[f64; 2]]> {
        self.points.as_deref()
    }

    /// Move placements: `(payload, object → world)` each, then rebuild the
    /// top-level tree. The bottom-level trees are untouched.
    pub fn place(&mut self, moves: &[(usize, Transform)]) {
        for (k, t) in moves {
            self.placements[*k].to_world = t.clone();
        }
        let instances = self
            .placements
            .iter()
            .enumerate()
            .map(|(k, p)| {
                Instance::new(self.blas[p.blas].clone(), p.to_world.clone(), k)
                    .unwrap_or_else(|| panic!("placement {k}: singular transform"))
            })
            .collect();
        self.tlas = Tlas::build(instances);
        self.lights = Lights::gather(&self.blas, &self.placements);
    }

    /// Pixel coordinates (`x` right, `y` down, `[0, w) × [0, h)`) to the
    /// camera plane: the ray through them is `forward + right sx + up sy`.
    pub fn screen(&self, x: f64, y: f64) -> [f64; 2] {
        let (w, h) = (self.size.0 as f64, self.size.1 as f64);
        [
            (2.0 * x / w - 1.0) * self.tan_half * w / h,
            (1.0 - 2.0 * y / h) * self.tan_half,
        ]
    }

    /// Move the pinhole: eye, unit forward, right and up (orthonormal), `tan`
    /// of the half field of view.
    pub fn set_camera(&mut self, eye: Point3, forward: Vec3, right: Vec3, up: Vec3, tan_half: f64) {
        self.eye = eye;
        self.forward = forward;
        self.right = right;
        self.up = up;
        self.tan_half = tan_half;
    }

    /// The pinhole: eye, forward, right, up, `tan` of the half field of view.
    pub fn camera(&self) -> (Point3, Vec3, Vec3, Vec3, f64) {
        (self.eye, self.forward, self.right, self.up, self.tan_half)
    }

    /// Where world point `p` lands in pixel coordinates, and the 2 × 3
    /// Jacobian of that map; `None` behind the eye.
    pub fn project(&self, p: Point3) -> Option<([f64; 2], [Vec3; 2])> {
        let d = p - self.eye;
        let z = d.dot(self.forward);
        if z <= 0.0 {
            return None;
        }
        let (a, b) = (d.dot(self.right), d.dot(self.up));
        let (w, h) = (self.size.0 as f64, self.size.1 as f64);
        let kx = w / (2.0 * self.tan_half * w / h);
        let ky = h / (2.0 * self.tan_half);
        let x = (a / z) * kx + w / 2.0;
        let y = h / 2.0 - (b / z) * ky;
        let jx = (self.right * z - self.forward * a) * (kx / (z * z));
        let jy = (self.up * z - self.forward * b) * (-ky / (z * z));
        Some(([x, y], [jx, jy]))
    }

    /// Lanes in one frame: a lane is one (path, wavelength), and is what
    /// the graph is batched over and what the forward pass keeps an `L` for.
    /// Lane `i · wavelengths + k` is path `i`'s `k`-th wavelength.
    pub fn lanes(&self) -> usize {
        self.paths() * self.wavelengths
    }

    /// The conductor graph's batch: one vertex per lane, and with NEE a
    /// second, light-sampled one per lane after them (`lanes + j`).
    pub fn graph_width(&self) -> usize {
        self.lanes() * if self.nee { 2 } else { 1 }
    }

    fn camera_ray(&self, path: usize, rng: &mut PathRng) -> Ray {
        let (w, h) = self.size;
        let px = path / self.spp;
        let (x, y) = (
            (px % w) as f64 + rng.uniform(),
            (px / w) as f64 + rng.uniform(),
        );
        if let Some(r) = &self.point_rays {
            let (o, d) = r[path];
            return Ray::new(Point3::new(o[0], o[1], o[2]), Vec3::new(d[0], d[1], d[2]));
        }
        if let Some(p) = &self.points {
            let [sx, sy] = p[path];
            return Ray::new(self.eye, self.forward + self.right * sx + self.up * sy);
        }
        let tan = self.tan_half;
        let sx = (2.0 * x / w as f64 - 1.0) * tan * w as f64 / h as f64;
        let sy = (1.0 - 2.0 * y / h as f64) * tan;
        Ray::new(self.eye, self.forward + self.right * sx + self.up * sy)
    }
}

/// A UV sphere of unit radius at the origin, `lat × lon` quads (the caps
/// fans), wound outward, face normals only.
pub fn uv_sphere(lat: usize, lon: usize) -> TriMesh {
    let mut positions = vec![Point3::new(0.0, 0.0, 1.0)];
    for i in 1..lat {
        let th = std::f64::consts::PI * i as f64 / lat as f64;
        for j in 0..lon {
            let ph = 2.0 * std::f64::consts::PI * j as f64 / lon as f64;
            positions.push(Point3::new(
                th.sin() * ph.cos(),
                th.sin() * ph.sin(),
                th.cos(),
            ));
        }
    }
    positions.push(Point3::new(0.0, 0.0, -1.0));
    let south = positions.len() as u32 - 1;
    let v = |i: usize, j: usize| (1 + (i - 1) * lon + j % lon) as u32;
    let mut idx = Vec::new();
    for j in 0..lon {
        idx.extend([0, v(1, j), v(1, j + 1)]);
        idx.extend([south, v(lat - 1, j + 1), v(lat - 1, j)]);
    }
    for i in 1..lat - 1 {
        for j in 0..lon {
            let (a, b, c, d) = (v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1));
            idx.extend([a, b, c, a, c, d]);
        }
    }
    TriMesh::new(positions, Vec::new(), &idx)
}

/// An axis-aligned box of half-extents `(hx, hy, hz)` about the origin,
/// twelve triangles wound outward.
pub fn cuboid(hx: f64, hy: f64, hz: f64) -> TriMesh {
    let positions = (0..8)
        .map(|i| {
            Point3::new(
                if i & 1 == 0 { -hx } else { hx },
                if i & 2 == 0 { -hy } else { hy },
                if i & 4 == 0 { -hz } else { hz },
            )
        })
        .collect();
    #[rustfmt::skip]
    let idx = [
        0, 2, 3, 0, 3, 1, // -z
        4, 5, 7, 4, 7, 6, // +z
        0, 1, 5, 0, 5, 4, // -y
        2, 6, 7, 2, 7, 3, // +y
        0, 4, 6, 0, 6, 2, // -x
        1, 3, 7, 1, 7, 5, // +x
    ];
    TriMesh::new(positions, Vec::new(), &idx)
}

/// A flat `n × n` grid of quads over `[−half, half]²` at `z = 0`, two
/// triangles each, wound so the face normal is `+z`.
pub fn grid_floor(n: usize, half: f64) -> TriMesh {
    let at = |i: usize| -half + 2.0 * half * i as f64 / n as f64;
    let positions = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| (i, j)))
        .map(|(i, j)| Point3::new(at(i), at(j), 0.0))
        .collect();
    let v = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let indices: Vec<u32> = (0..n)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .flat_map(|(i, j)| {
            [
                v(i, j),
                v(i + 1, j),
                v(i + 1, j + 1),
                v(i, j),
                v(i + 1, j + 1),
                v(i, j + 1),
            ]
        })
        .collect();
    TriMesh::new(positions, Vec::new(), &indices)
}

/// Splats in [`Scene::garden`]'s bush.
pub const BUSH_SPLATS: usize = 900;

/// A procedural bush: `n` anisotropic Gaussians filling an ellipsoid that
/// sits on the floor behind and left of the ball, greens darkening toward
/// the ground. Degree-0 colour, so the radiance is view-independent.
pub fn bush(n: usize, seed: u64) -> Splats {
    const SH_C0: f32 = 0.282_094_8;
    let centre = [-1.6, 2.5, 0.9];
    let radii = [1.0, 0.8, 0.9];
    let mut rng = Rng::new(seed, 0);
    let mut u = move || rng.uniform() as f32;
    let (mut pos, mut scale, mut quat, mut opac, mut sh) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    while pos.len() < n {
        let q = [2.0 * u() - 1.0, 2.0 * u() - 1.0, 2.0 * u() - 1.0];
        if q[0] * q[0] + q[1] * q[1] + q[2] * q[2] > 1.0 {
            continue;
        }
        let p: [f32; 3] = std::array::from_fn(|k| centre[k] + radii[k] * q[k]);
        pos.push(p);
        scale.push([0.035 + 0.07 * u(), 0.035 + 0.07 * u(), 0.025 + 0.045 * u()]);
        quat.push([
            2.0 * u() - 1.0,
            2.0 * u() - 1.0,
            2.0 * u() - 1.0,
            2.0 * u() - 1.0,
        ]);
        opac.push(0.5 + 0.4 * u());
        // Lighter and yellower toward the top, a few berries.
        let h = (p[2] / (2.0 * radii[2])).clamp(0.0, 1.0);
        let k = 0.6 + 0.6 * u();
        let c = if u() < 0.02 {
            [0.45, 0.05, 0.04]
        } else {
            [
                (0.03 + 0.08 * h) * k,
                (0.10 + 0.18 * h) * k,
                (0.02 + 0.03 * h) * k,
            ]
        };
        sh.push(c.map(|c| (c - 0.5) / SH_C0));
    }
    Splats::from_parts(&pos, &scale, &quat, &opac, &sh)
}

/// Sky radiance towards `d` at `lambda_nm`: a dim gradient and a soft sun.
/// Smooth on purpose — the gradient's variance is the sun's edge.
pub fn sky(d: Vec3, lambda_nm: f64) -> f64 {
    Env::default().radiance(d, lambda_nm)
}

/// One path's whole state on the wavefront. Fixed size: this is the O(1).
#[derive(Debug, Clone, Copy)]
struct Path {
    ray: Ray,
    throughput: [f64; HERO],
    /// `L_j`: radiance collected so far, per wavelength.
    radiance: [f64; HERO],
    lambda: [f64; HERO],
    rng: PathRng,
    /// The BSDF pdf the current ray was drawn with; 0 for the camera ray.
    prev_pdf: f64,
    alive: bool,
    /// Vertices so far, and the roulette's θ-free throughput proxy.
    vertex: u32,
    proxy: f64,
}

/// What a pass measured.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    /// f64 words of wavefront state the pass held, all told. Independent of
    /// depth by construction; tests check it.
    pub state_words: usize,
    /// Conductor vertices evaluated (per path, not per wavelength).
    pub vertices: usize,
}

/// The conductor's two programs, built for one wavefront width.
pub struct Kernels {
    eval: Program,
    adjoint: Program,
    width: usize,
}

impl Kernels {
    /// Compiled C when `native` (and a compiler exists), the f64
    /// interpreter otherwise. `n` is the graph's batch,
    /// [`Scene::graph_width`] (which is [`Scene::lanes`] without NEE).
    pub fn new(n: usize, native: bool) -> Self {
        let g = Graph::new(n);
        Self {
            eval: g.eval(native),
            adjoint: g.adjoint(native),
            width: n,
        }
    }

    /// Sized for `scene`.
    pub fn for_scene(scene: &Scene, native: bool) -> Self {
        Self::new(scene.graph_width(), native)
    }

    /// Whether the eval program is compiled C.
    pub fn is_native(&self) -> bool {
        self.eval.is_native()
    }
}

/// A local frame around `n` (Duff et al. 2017).
fn basis(n: Vec3) -> (Vec3, Vec3) {
    let s = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    (
        Vec3::new(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        Vec3::new(b, s + n.y * n.y * a, -n.y),
    )
}

/// Off-surface origin for a hit at `x = o + t d`: along the normal by
/// `ε = max(2⁻¹⁵ |x|∞, 2⁻¹⁷ (|o|∞ + t))`, the device's `offset_ray` in f64
/// (same constants, so both tiers push off by the same relative amount at
/// any scale). The first term is Wächter & Binder's 256 ulps of the position
/// ("A Fast and Robust Method for Avoiding Self-Intersection", Ray Tracing
/// Gems ch. 6); their per-coordinate integer form assumes a hit point
/// interpolated from the vertices, and `o + t d` has rounding that grows with
/// `|o| + t` (a floor at `z = 0` seen from far off has a `z` error of
/// `ulp(t)`, not `ulp(0)`), hence the second. Hits then need only `t > 0`.
pub fn offset(x: Point3, n: Vec3, o: Point3, t: f64) -> Point3 {
    let inf = |p: Point3| p.x.abs().max(p.y.abs()).max(p.z.abs());
    let e = (inf(x) / 32768.0).max((inf(o) + t) / 131072.0);
    x + n * e
}

/// The light-sampled half of a conductor vertex: direction and the
/// θ-free factor `s = cos_L · w_L / p_L` (visibility folded in).
#[derive(Debug, Clone, Copy)]
struct LightSample {
    dir: Vec3,
    s: f64,
    emitter: bool,
}

/// A shadow ray to an emitter point stops this fraction short of it, so
/// the emitter does not occlude itself (both tiers).
pub const SHADOW_SHORT: f64 = 1e-4;

/// Trace every path once. `replay = None` is the forward pass and returns
/// each path's `L`; `Some((l, dl))` replays against the forward pass's `L`
/// and the loss adjoint per path, accumulating into `grad`.
///
/// # NEE, MIS, and what the replay owes each vertex
///
/// With [`Scene::nee`], every surface vertex `j` (throughput `T_j` on
/// arrival) also draws `ω_L ~ p_L` ([`Env::sample`]), traces a shadow ray,
/// and collects
///
/// ```text
/// C_j = T_j · f_j(ω_L) cos_L · Le(ω_L) · V · w_L / p_L,   w_L = p_L² / (p_L² + p_B(ω_L)²)
/// ```
///
/// *before* the BSDF sample `ω_B ~ p_B` moves the path on; an escape after
/// a BSDF bounce collects `T Le(ω_B) w_B`, `w_B = p_B² / (p_B² + p_L(ω_B)²)`
/// (the camera ray's escape has no rival strategy: `w = 1`). The weights are
/// functions of the two detached pdfs only, so they are numbers to `∂θ`
/// exactly like `p` is (with a live sampler `p_B` moves with `α`, and the
/// weights still sum to one for every `ω`, so treating them as constants
/// leaves the estimator of `∫ ∂f` unbiased).
///
/// Every term of `L` is a product of BSDF values: the BSDF-sampled
/// `f_i(ω_B,i)` of every vertex before it and, for `C_j`, the light-sampled
/// `f_j(ω_L,j)` once. So `∂θ log` of a term is a sum over the `f` it
/// contains, and regrouping by `f` as in the plain case,
///
/// ```text
/// ∂L/∂θ = Σ_j [ ∂θ log f_j(ω_B,j) · (L − L_j⁺)  +  ∂θ log f_j(ω_L,j) · C_j ]
/// ```
///
/// where `L_j⁺` is what the path had collected *including* `C_j` — the
/// only terms carrying `f_j(ω_B,j)` are those collected after the BSDF
/// sample, and `C_j` is not one of them. The replay therefore, at a
/// conductor vertex and in this order: adds `C_j` to its running `L_j`,
/// seeds the light lane with `δf_L = δL · C_j / f_j(ω_L) = δL · T_j s Le`
/// (no division: `f_L` may be 0), then seeds the BSDF lane with
/// `δf_B = δL (L − L_j⁺) / f_j(ω_B)`. Both lanes are columns of the same
/// graph batch (light lanes after the BSDF lanes), so one adjoint
/// reduction takes both. Diffuse vertices are θ-free: their `C_j` lands in
/// `L_j` and nothing else.
fn trace(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seed: u64,
    k: &mut Kernels,
    replay: Option<(&[f64], &[f64])>,
    grad: &mut [f64; PARAMS],
    extra: &mut Extra,
) -> (Vec<f64>, Stats) {
    let dgrad = &mut extra.diffuse;
    let splat_grad = scene.splat_grad && replay.is_some();
    if splat_grad {
        let n = scene.splats.as_ref().map_or(0, |b| b.geometry().len());
        extra.splats = vec![[0.0; 4]; n];
    }
    let mut shits: Vec<SplatHit> = Vec::new();
    let n = scene.paths();
    let nw = scene.wavelengths;
    assert!((1..=HERO).contains(&nw), "wavelengths {nw}");
    assert!(
        !(scene.nee && scene.splats.is_some()),
        "NEE with splats: shadow rays do not composite them"
    );
    assert!(
        scene.restir.is_none(),
        "ReSTIR DI is GPU-only: the CPU reference has no reservoirs"
    );
    assert!(
        scene.guide.is_none(),
        "path guiding is GPU-only: the CPU reference has no guide"
    );
    let lanes = scene.lanes();
    let width = scene.graph_width();
    assert_eq!(k.width, width, "kernels built for another graph width");
    let env = scene.env;
    let mut paths: Vec<Path> = (0..n)
        .map(|i| {
            let mut rng = scene.path_rng(seed, i);
            let lambda = scene.wavelengths_of(rng.uniform());
            let ray = scene.camera_ray(i, &mut rng);
            Path {
                ray,
                throughput: [1.0; HERO],
                radiance: [0.0; HERO],
                lambda,
                rng,
                prev_pdf: 0.0,
                alive: true,
                vertex: 0,
                proxy: 1.0,
            }
        })
        .collect();
    // The column buffer: one row of COLUMNS + δf per graph lane, reused.
    let mut cols = vec![vec![0.0; width]; COLUMNS];
    let mut df = vec![0.0; width];
    let mut sampled = vec![(Vec3::zeros(), 0.0f64, 0.0f64); n]; // (wi, cos_i, pdf)
    let mut light: Vec<Option<LightSample>> = vec![None; n];
    let mut ball = vec![false; n];
    let mut stats = Stats {
        state_words: n
            * (std::mem::size_of::<Path>()
                + std::mem::size_of_val(&sampled[0])
                + std::mem::size_of::<Option<LightSample>>()
                + 1)
            / 8
            + (COLUMNS + 1) * width,
        vertices: 0,
    };
    k.eval.write(THETA, theta);
    k.adjoint.write(THETA, theta);
    let harmless = |cols: &mut [Vec<f64>], df: &mut [f64], j: usize| {
        for (c, v) in cols.iter_mut().zip([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) {
            c[j] = v;
        }
        df[j] = 0.0;
    };
    let lane = |cols: &mut [Vec<f64>], j: usize, li: [f64; 3], lo: [f64; 3], lam: f64| {
        let h = normalize([li[0] + lo[0], li[1] + lo[1], li[2] + lo[2]]);
        let oh = lo[0] * h[0] + lo[1] * h[1] + lo[2] * h[2];
        let bw = band_weights(lam);
        for (c, v) in cols
            .iter_mut()
            .zip([li[2], lo[2], h[2], oh, bw[0], bw[1], bw[2]])
        {
            c[j] = v;
        }
        h
    };

    let tail = scene.complete as usize;
    for it in 0..scene.depth + tail {
        let last = it == scene.depth;
        let mut any = false;
        for (i, p) in paths.iter_mut().enumerate() {
            // Inactive slots get a harmless vertex and no adjoint.
            for j in i * nw..(i + 1) * nw {
                harmless(&mut cols, &mut df, j);
                if scene.nee {
                    harmless(&mut cols, &mut df, lanes + j);
                }
            }
            ball[i] = false;
            light[i] = None;
            if !p.alive {
                continue;
            }
            let hit = scene.tlas.trace_closest_range(&p.ray, 0.0, f64::INFINITY);
            // Splats in front of the surface (or of the sky): emissive and
            // absorbing, composited front to back, θ-free.
            if let Some(cloud) = &scene.splats {
                let t_max = hit.as_ref().map_or(f64::INFINITY, |h| h.hit.t);
                let seg = if splat_grad {
                    composite_hits(cloud, &p.ray, 1e-6, t_max, &mut shits)
                } else {
                    splats::composite(cloud, &p.ray, 1e-6, t_max)
                };
                if splat_grad && let Some((l, dl)) = replay {
                    // Per lane: the light from beyond the segment is
                    // R = L − L⁻ − τ E. Splat s adds τ T_s α_s c_s and
                    // scales everything behind it by 1 − α_s, so
                    // ∂L/∂α_s = τ T_s c_s − (E_behind_s + R) / (1 − α_s),
                    // ∂L/∂dc = τ T_s α_s SH_C0 b(λ) where c is unclamped.
                    for k in 0..nw {
                        let j = i * nw + k;
                        if dl[j] == 0.0 {
                            continue;
                        }
                        let lam = p.lambda[k];
                        let bw = band_weights(lam);
                        let basis = [bw[2], bw[1], bw[0]]; // r, g, b
                        let tau = p.throughput[k];
                        let e_seg = splat_radiance(seg.radiance, lam);
                        let r = l[j] - p.radiance[k] - tau * e_seg;
                        let mut behind = 0.0;
                        for h in shits.iter().rev() {
                            let (a, t) = (h.alpha as f64, h.t as f64);
                            let cs = splat_radiance(h.colour, lam);
                            let g = &mut extra.splats[h.index as usize];
                            for ch in 0..3 {
                                if h.colour[ch] > 0.0 {
                                    g[ch] += dl[j] * tau * t * a * splats::SH_C0 as f64 * basis[ch];
                                }
                            }
                            if a < 1.0 {
                                let o = cloud.geometry().opacity(h.index as usize) as f64;
                                let d_alpha = tau * t * cs - (behind + r) / (1.0 - a);
                                if o > 0.0 {
                                    g[3] += dl[j] * d_alpha * a / o;
                                }
                            }
                            behind += tau * t * a * cs;
                        }
                    }
                }
                for w in 0..nw {
                    p.radiance[w] += p.throughput[w] * splat_radiance(seg.radiance, p.lambda[w]);
                    p.throughput[w] *= seg.transmittance as f64;
                }
                if seg.transmittance == 0.0 {
                    p.alive = false;
                    continue;
                }
            }
            let d: Vec3 = *p.ray.direction.as_ref();
            let Some(ih) = hit else {
                let w = if scene.nee && p.prev_pdf > 0.0 {
                    mis(p.prev_pdf, scene.light_pdf_env(d))
                } else {
                    1.0
                };
                for k in 0..nw {
                    p.radiance[k] += p.throughput[k] * env.radiance(d, p.lambda[k]) * w;
                }
                p.alive = false;
                continue;
            };
            let mut nrm: Vec3 = *ih.hit.normal.as_ref();
            if scene.surface(&ih) == Surface::Emitter {
                // A black, one-sided emitter: collect Le from its front and
                // stop. Against NEE, the light strategy's pdf of this hit is
                // the area pick's, in solid angle.
                if nrm.dot(d) < 0.0 {
                    let w = if scene.nee && p.prev_pdf > 0.0 {
                        mis(p.prev_pdf, scene.light_pdf_emitter(ih.hit.t, nrm.dot(d)))
                    } else {
                        1.0
                    };
                    for k in 0..nw {
                        p.radiance[k] += p.throughput[k] * scene.emission * w;
                    }
                }
                p.alive = false;
                continue;
            }
            if last {
                // The tail ([`Scene::complete`]): emission only, no vertex.
                p.alive = false;
                continue;
            }
            if nrm.dot(d) > 0.0 {
                nrm = -nrm; // two-sided: shade the side the ray came from
            }
            let wo = -d;
            let (t, b) = basis(nrm);
            let origin = offset(ih.hit.point, nrm, p.ray.origin, ih.hit.t);
            // The light sample: drawn before the BSDF's, three uniforms
            // whether or not it lands, so the stream does not depend on it.
            let nee = scene.nee.then(|| {
                p.rng.align();
                let u = [p.rng.uniform(), p.rng.uniform(), p.rng.uniform()];
                let Some(ld) = scene.sample_light(origin, u) else {
                    return (Vec3::zeros(), 0.0, 0.0, false, false);
                };
                let cos = ld.dir.dot(nrm);
                let lit = cos > 0.0
                    && !scene.tlas.occluded_range(
                        &Ray::new(origin, ld.dir),
                        0.0,
                        ld.dist * (1.0 - SHADOW_SHORT),
                    );
                (ld.dir, cos, ld.pdf, lit, ld.emitter)
            });
            let le = |dir: Vec3, emitter: bool, lambda: f64| {
                if emitter {
                    scene.emission
                } else {
                    env.radiance(dir, lambda)
                }
            };
            if scene.surface(&ih) == Surface::Diffuse {
                // Lambertian: cosine sampling, weight = albedo. With
                // `diffuse_bands` the albedo is a spectrum in `d`, linear,
                // so PRB's `∂ log f / ∂d_k` is `b_k(λ) / Σ b d` and every
                // light this vertex passes on (its NEE and all later
                // vertices) carries `f` once: `δd_k += δL (L − L⁻) b_k / A`,
                // with `L⁻` the radiance before the vertex.
                let place = &scene.placements[ih.payload];
                let albedo = place.albedo
                    * if place.checker {
                        scene.albedo(ih.hit.point)
                    } else {
                        scene.floor_albedo
                    };
                let mut alb = [albedo; HERO];
                if let Some(d) = scene.diffuse_bands {
                    let base = albedo / scene.floor_albedo;
                    for k in 0..nw {
                        let bw = band_weights(p.lambda[k]);
                        let a = bw[0] * d[0] + bw[1] * d[1] + bw[2] * d[2];
                        alb[k] = base * a;
                        if let Some((l, dl)) = replay
                            && a != 0.0
                        {
                            let j = i * nw + k;
                            let s = dl[j] * (l[j] - p.radiance[k]) / a;
                            for (g, b) in dgrad.iter_mut().zip(bw) {
                                *g += s * b;
                            }
                        }
                    }
                }
                if let Some((dir, cos, pl, true, emitter)) = nee {
                    let w = mis(pl, cos / std::f64::consts::PI);
                    for k in 0..nw {
                        p.radiance[k] += p.throughput[k] * alb[k] / std::f64::consts::PI
                            * cos
                            * le(dir, emitter, p.lambda[k])
                            * w
                            / pl;
                    }
                }
                p.rng.align();
                let (u1, u2) = (p.rng.uniform(), p.rng.uniform());
                let proxy = ((p.proxy as f32) * (albedo as f32)) as f64;
                let q = scene.roulette_at(p.vertex, proxy, &mut p.rng);
                if q == 0.0 {
                    p.alive = false;
                    continue;
                }
                let (r, phi) = (u1.sqrt(), 2.0 * std::f64::consts::PI * u2);
                let cz = (1.0 - u1).max(0.0).sqrt();
                let wi = t * (r * phi.cos()) + b * (r * phi.sin()) + nrm * cz;
                for (tp, a) in p.throughput[..nw].iter_mut().zip(alb) {
                    *tp *= a / q;
                }
                p.prev_pdf = cz / std::f64::consts::PI;
                p.ray = Ray::new(origin, wi);
                p.vertex += 1;
                p.proxy = ((proxy as f32) / (q as f32)) as f64;
                continue;
            }
            // The hero alone picks the direction. GGX's sampling does not
            // depend on λ, so every wavelength's pdf is the hero's and the
            // hero-wavelength MIS weight reduces to `f_k cos / p`.
            let lo = [wo.dot(t), wo.dot(b), wo.dot(nrm)];
            let alpha = scene.frozen_alpha.unwrap_or(theta[0]);
            if let Some((dir, cos, pl, true, emitter)) = nee
                && lo[2] > 0.0
            {
                let li = [dir.dot(t), dir.dot(b), cos];
                let mut h = [0.0; 3];
                for w in 0..nw {
                    h = lane(&mut cols, lanes + i * nw + w, li, lo, p.lambda[w]);
                }
                let pb = ggx::pdf(alpha, lo[2], h[2]);
                light[i] = Some(LightSample {
                    dir,
                    s: cos * mis(pl, pb) / pl,
                    emitter,
                });
                ball[i] = true;
                any = true;
            }
            p.rng.align();
            let u = [p.rng.uniform(), p.rng.uniform()];
            let q = scene.roulette_at(p.vertex, p.proxy, &mut p.rng);
            let (li, pdf) = ggx::sample(alpha, lo, u);
            if q == 0.0 || li[2] <= 0.0 || lo[2] <= 0.0 || !pdf.is_finite() || pdf <= 0.0 {
                // Dead after this vertex; its light sample still counts.
                sampled[i] = (Vec3::zeros(), 0.0, 0.0);
                p.alive = false;
                continue;
            }
            for w in 0..nw {
                lane(&mut cols, i * nw + w, li, lo, p.lambda[w]);
            }
            // the roulette's 1/q rides on the pdf the throughput divides by
            sampled[i] = (t * li[0] + b * li[1] + nrm * li[2], li[2], pdf * q);
            p.prev_pdf = pdf;
            p.vertex += 1;
            p.proxy = ((p.proxy as f32) / (q as f32)) as f64;
            p.ray = Ray::new(origin, sampled[i].0);
            ball[i] = true;
            any = true;
        }
        if !any {
            continue;
        }
        for (c, col) in cols.iter().enumerate() {
            k.eval.write(c, col);
        }
        k.eval.run();
        let f = k.eval.read(0);
        let mut need_adjoint = false;
        for (i, p) in paths.iter_mut().enumerate() {
            if !ball[i] {
                continue;
            }
            stats.vertices += 1;
            let (_, cos_i, pdf) = sampled[i];
            for w in 0..nw {
                let j = i * nw + w;
                if let Some(ls) = light[i] {
                    let le = if ls.emitter {
                        scene.emission
                    } else {
                        env.radiance(ls.dir, p.lambda[w])
                    };
                    let g = p.throughput[w] * ls.s * le;
                    if let Some((_, dl)) = replay {
                        df[lanes + j] = dl[j] * g;
                        need_adjoint |= df[lanes + j] != 0.0;
                    }
                    p.radiance[w] += g * f[lanes + j];
                }
                if pdf <= 0.0 {
                    continue;
                }
                if let Some((l, dl)) = replay
                    && f[j] > 0.0
                {
                    df[j] = dl[j] * (l[j] - p.radiance[w]) / f[j];
                    need_adjoint |= df[j] != 0.0;
                }
                p.throughput[w] *= f[j] * cos_i / pdf;
            }
            if !p.throughput[..nw].iter().any(|&t| t > 0.0) {
                p.alive = false;
            }
        }
        if need_adjoint {
            for (c, col) in cols.iter().enumerate() {
                k.adjoint.write(c, col);
            }
            k.adjoint.write(DF, &df);
            k.adjoint.run();
            for (g, d) in grad.iter_mut().zip(k.adjoint.read(0)) {
                *g += d;
            }
        }
    }
    (
        paths
            .iter()
            .flat_map(|p| p.radiance[..nw].iter().copied())
            .collect(),
        stats,
    )
}

/// The forward pass: `L` per lane ([`Scene::lanes`]), and what it cost.
pub fn forward(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seed: u64,
    k: &mut Kernels,
) -> (Vec<f64>, Stats) {
    trace(scene, theta, seed, k, None, &mut [0.0; PARAMS], &mut Extra::default())
}

/// The replay pass alone: `δθ` given the forward pass's `l` and the loss
/// adjoint `dl` per path. Also returns the replayed `L`s, which must equal
/// `l` bit for bit.
pub fn replay(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seed: u64,
    k: &mut Kernels,
    l: &[f64],
    dl: &[f64],
) -> ([f64; PARAMS], Vec<f64>, Stats) {
    let (grad, _, l2, stats) = replay_diffuse(scene, theta, seed, k, l, dl);
    (grad, l2, stats)
}

/// [`replay`], also returning `δd`: the derivative with respect to
/// [`Scene::diffuse_bands`] (zero when it is `None`).
pub fn replay_diffuse(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seed: u64,
    k: &mut Kernels,
    l: &[f64],
    dl: &[f64],
) -> ([f64; PARAMS], [f64; 3], Vec<f64>, Stats) {
    let (grad, extra, l2, stats) = replay_extra(scene, theta, seed, k, l, dl);
    (grad, extra.diffuse, l2, stats)
}

/// [`replay`], also returning every derivative beyond `θ` ([`Extra`]).
pub fn replay_extra(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seed: u64,
    k: &mut Kernels,
    l: &[f64],
    dl: &[f64],
) -> ([f64; PARAMS], Extra, Vec<f64>, Stats) {
    let mut grad = [0.0; PARAMS];
    let mut extra = Extra::default();
    let (l2, stats) = trace(scene, theta, seed, k, Some((l, dl)), &mut grad, &mut extra);
    (grad, extra, l2, stats)
}

/// Linear-sRGB image (`w·h·3`, row-major) from per-lane `L`.
pub fn image(scene: &Scene, seed: u64, l: &[f64]) -> Vec<f64> {
    let mut img = vec![0.0; scene.size.0 * scene.size.1 * 3];
    for (j, &lj) in l.iter().enumerate() {
        let w = lane_weight(scene, seed, j);
        let px = j / scene.wavelengths / scene.spp;
        for c in 0..3 {
            img[px * 3 + c] += lj * w[c];
        }
    }
    img
}

/// What one lane's `L` is worth to each channel of its pixel: its
/// wavelength's sRGB response over `spp × wavelengths`. Each wavelength is
/// a uniform draw over the band on its own (the rotation keeps that), so
/// the hero estimator is the plain average of the `w`. Re-derived from the
/// seed, because the forward pass keeps nothing per path but `L`.
pub fn lane_weight(scene: &Scene, seed: u64, lane: usize) -> [f64; 3] {
    let nw = scene.wavelengths;
    let u = scene.path_rng(seed, lane / nw).uniform();
    let lambda = scene.wavelengths_of(u)[lane % nw];
    let p = scene.lambda_pdf(lambda);
    hero_weight(lambda).map(|w| w as f64 / p / (scene.spp * nw) as f64)
}

/// A loss over the image: its value and its adjoint per pixel channel.
pub trait Loss {
    /// `(loss, ∂loss/∂image)`.
    fn eval(&self, img: &[f64]) -> (f64, Vec<f64>);
}

/// Mean squared error to a target image.
pub struct L2<'a>(pub &'a [f64]);

impl Loss for L2<'_> {
    fn eval(&self, img: &[f64]) -> (f64, Vec<f64>) {
        let n = img.len() as f64;
        let loss = img
            .iter()
            .zip(self.0)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / n;
        (
            loss,
            img.iter()
                .zip(self.0)
                .map(|(a, b)| 2.0 * (a - b) / n)
                .collect(),
        )
    }
}

/// The mean pixel value. Linear, so a gradient of it at one seed is an
/// unbiased estimate of the expected gradient — the loss for checking PRB
/// against central differences when paths move with `θ`.
pub struct Mean;

impl Loss for Mean {
    fn eval(&self, img: &[f64]) -> (f64, Vec<f64>) {
        let n = img.len() as f64;
        (img.iter().sum::<f64>() / n, vec![1.0 / n; img.len()])
    }
}

/// Render, score, replay: `(loss, ∂loss/∂θ)` at `θ`.
///
/// `seeds = (primal, adjoint)`. The primal frame is rendered and scored;
/// the adjoint frame's paths are walked forward and replayed against that
/// score. With one seed for both, the result is the exact derivative of
/// that one frame's loss — what central differences with common random
/// numbers measure. For a nonlinear loss that derivative is biased (the
/// L2 gradient `2 (I − T) ∂I` correlates the noise in `I` with the noise in
/// `∂I`, so descent also minimises variance); two seeds decorrelate them,
/// and that is what an optimiser should use.
pub fn gradient(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seeds: (u64, u64),
    k: &mut Kernels,
    loss: &impl Loss,
) -> (f64, [f64; PARAMS]) {
    let (primal, adjoint) = seeds;
    let (l, _) = forward(scene, theta, primal, k);
    let (value, d_img) = loss.eval(&image(scene, primal, &l));
    let l = if adjoint == primal {
        l
    } else {
        forward(scene, theta, adjoint, k).0
    };
    let dl = lane_adjoint(scene, adjoint, &d_img);
    let (grad, _, _) = replay(scene, theta, adjoint, k, &l, &dl);
    (value, grad)
}

/// [`gradient`], also returning the splats' derivatives
/// ([`Scene::splat_grad`]) and the diffuse bands'.
pub fn gradient_splats(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seeds: (u64, u64),
    k: &mut Kernels,
    loss: &impl Loss,
) -> (f64, [f64; PARAMS], Extra) {
    let (primal, adjoint) = seeds;
    let (l, _) = forward(scene, theta, primal, k);
    let (value, d_img) = loss.eval(&image(scene, primal, &l));
    let l = if adjoint == primal {
        l
    } else {
        forward(scene, theta, adjoint, k).0
    };
    let dl = lane_adjoint(scene, adjoint, &d_img);
    let (grad, extra, _, _) = replay_extra(scene, theta, adjoint, k, &l, &dl);
    (value, grad, extra)
}

/// [`gradient`], also returning `∂loss/∂d` for [`Scene::diffuse_bands`].
pub fn gradient_diffuse(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seeds: (u64, u64),
    k: &mut Kernels,
    loss: &impl Loss,
) -> (f64, [f64; PARAMS], [f64; 3]) {
    let (primal, adjoint) = seeds;
    let (l, _) = forward(scene, theta, primal, k);
    let (value, d_img) = loss.eval(&image(scene, primal, &l));
    let l = if adjoint == primal {
        l
    } else {
        forward(scene, theta, adjoint, k).0
    };
    let dl = lane_adjoint(scene, adjoint, &d_img);
    let (grad, dgrad, _, _) = replay_diffuse(scene, theta, adjoint, k, &l, &dl);
    (value, grad, dgrad)
}

/// The loss adjoint per lane of the frame drawn with `seed`, from the
/// adjoint per pixel channel.
pub fn lane_adjoint(scene: &Scene, seed: u64, d_img: &[f64]) -> Vec<f64> {
    (0..scene.lanes())
        .map(|j| {
            let w = lane_weight(scene, seed, j);
            let px = j / scene.wavelengths / scene.spp;
            (0..3).map(|c| d_img[px * 3 + c] * w[c]).sum()
        })
        .collect()
}

/// The loss alone, for central differences.
pub fn loss(
    scene: &Scene,
    theta: &[f64; PARAMS],
    seed: u64,
    k: &mut Kernels,
    loss: &impl Loss,
) -> f64 {
    let (l, _) = forward(scene, theta, seed, k);
    loss.eval(&image(scene, seed, &l)).0
}
