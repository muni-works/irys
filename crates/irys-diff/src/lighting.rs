//! Differentiable lighting for [`prb`](crate::prb): per-emitter RGB radiance
//! and a lat-long environment map, with their gradients.
//!
//! # What is differentiated
//!
//! The light parameters `φ` are three numbers (linear sRGB, lifted onto the
//! conductor's three-hat basis like a splat, [`lift`]) per *emitter
//! placement* — every placement whose tree holds [`Surface::Emitter`]
//! triangles, in placement order — then three per environment-map texel,
//! row-major from the zenith. [`Lighting::key_count`] keys, three
//! parameters each; key `e < E` is emitter `e`, key `E + t` texel `t`.
//!
//! # The estimator, and why the adjoint is a scatter
//!
//! Radiance enters every term of a path's `L` exactly once and linearly:
//! a term is `W · Le_k(λ)` with `W` the throughput times the MIS weight
//! (times `f cos / p_L` for a light sample), and `Le_k(λ) = Σ_c b_c(λ) φ_kc`.
//! Sampling is detached (the light-pick tables are frozen when built, see
//! [`Scene::set_lighting`]), so
//!
//! ```text
//! ∂L/∂φ_kc = Σ_{terms on key k} W · b_c(λ)
//! ```
//!
//! and the loss gradient is `Σ_lanes δL · W · b_c(λ)` scattered onto the key
//! each term hit. No BSDF derivative, no replay of `f`'s adjoint: the
//! replay that already walks the path knows `W` at every light term. The
//! analytic sky and sun ([`Env`](crate::prb::Env)) still add to the map's
//! radiance; they carry no parameters.
//!
//! # Determinism
//!
//! The CPU reference scatters into an `f64` vector in path order. The GPU
//! wavefront appends one record `(key, δL W b(λ) summed over the path's
//! wavelengths)` per light term to a per-path slot range (no atomics: each
//! path owns its slots), and the host reduces the records in (path, record)
//! order in `f64`. Records are written only in the replay pass and feed
//! nothing that moves a path, so forward and replay stay bit-identical.
//!
//! # Sampling
//!
//! Emitter triangles are picked by power (area × the luminance of their
//! emitter's radiance when frozen), the map by texel (luminance × solid
//! angle, uniform in solid angle inside a texel), mixed with the analytic
//! env sampler by their power estimates. All MIS against BSDF sampling by
//! the power heuristic, as phase 2c's NEE.

use irys_core::{Geometry, Point3, Vec3};

use crate::ggx::band_weights;
use crate::prb::{Env, LightDraw, Lights, Scene, Surface};

/// No light parameter: the analytic sky alone.
pub const NO_KEY: u32 = u32::MAX;

/// Radiance at `lambda_nm` of linear-sRGB `rgb` on the three-hat basis
/// (450, 550, 650 nm; [`crate::prb::splat_radiance`] in `f64`).
pub fn lift(rgb: [f64; 3], lambda_nm: f64) -> f64 {
    let w = band_weights(lambda_nm);
    w[0] * rgb[2] + w[1] * rgb[1] + w[2] * rgb[0]
}

/// `∂ lift / ∂ rgb` at `lambda_nm`, in `rgb` order.
pub fn coeffs(lambda_nm: f64) -> [f64; 3] {
    let w = band_weights(lambda_nm);
    [w[2], w[1], w[0]]
}

fn lum(rgb: [f64; 3]) -> f64 {
    ((rgb[0] + rgb[1] + rgb[2]) / 3.0).max(0.0)
}

/// A lat-long environment map: `height` rows from the zenith (`+z`) to the
/// nadir, `width` columns of azimuth `atan2(y, x)` from `−π`. Texels are
/// piecewise constant, so radiance is linear in them and the gradient is
/// exact.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvMap {
    /// Columns.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// Linear sRGB per texel, row-major.
    pub texels: Vec<[f64; 3]>,
}

impl EnvMap {
    /// A map of `width × height` texels.
    pub fn new(width: usize, height: usize, texels: Vec<[f64; 3]>) -> Self {
        assert!(width > 0 && height > 0, "an empty map");
        assert_eq!(texels.len(), width * height, "one texel per cell");
        Self {
            width,
            height,
            texels,
        }
    }

    /// Every texel `rgb`.
    pub fn constant(width: usize, height: usize, rgb: [f64; 3]) -> Self {
        Self::new(width, height, vec![rgb; width * height])
    }

    /// The texel direction `d` falls in.
    pub fn texel(&self, d: Vec3) -> usize {
        let u = (d.y.atan2(d.x) + std::f64::consts::PI) / (2.0 * std::f64::consts::PI);
        let v = d.z.clamp(-1.0, 1.0).acos() / std::f64::consts::PI;
        let ix = ((u * self.width as f64) as usize).min(self.width - 1);
        let iy = ((v * self.height as f64) as usize).min(self.height - 1);
        iy * self.width + ix
    }

    /// Solid angle of a texel in row `row`.
    pub fn solid_angle(&self, row: usize) -> f64 {
        let h = self.height as f64;
        let c0 = (std::f64::consts::PI * row as f64 / h).cos();
        let c1 = (std::f64::consts::PI * (row + 1) as f64 / h).cos();
        2.0 * std::f64::consts::PI / self.width as f64 * (c0 - c1)
    }

    /// Radiance towards `d` at `lambda_nm`.
    pub fn radiance(&self, d: Vec3, lambda_nm: f64) -> f64 {
        lift(self.texels[self.texel(d)], lambda_nm)
    }
}

/// The scene's differentiable lights. Attach with [`Scene::set_lighting`].
#[derive(Debug, Clone)]
pub struct Lighting {
    /// Linear-sRGB radiance per emitter placement, in placement order.
    pub emitters: Vec<[f64; 3]>,
    /// The environment map, added to the analytic sky.
    pub env_map: Option<EnvMap>,
    // ---- derived; sampling tables frozen by `build` ----
    /// Emitter index by placement, [`NO_KEY`] for none.
    pub(crate) of_placement: Vec<u32>,
    /// Per emitter triangle (as [`Lights::tris`]): its emitter, and the
    /// cumulative power share.
    pub(crate) tri_owner: Vec<u32>,
    pub(crate) tri_cdf: Vec<f64>,
    /// Per emitter: the pick's density per unit area.
    pub(crate) dens: Vec<f64>,
    /// Share of environment light samples sent to the map (the rest to the
    /// analytic sampler).
    pub(crate) map_share: f64,
    /// Whether the analytic sky or sun is lit.
    pub(crate) analytic: bool,
    /// Whether the environment (map or analytic) carries any power.
    pub(crate) env_lit: bool,
    /// The map's row CDF (`height`), per-row column CDFs (`width × height`),
    /// and per texel the probability of picking it.
    pub(crate) row_cdf: Vec<f64>,
    pub(crate) col_cdf: Vec<f64>,
    pub(crate) texel_p: Vec<f64>,
}

impl Lighting {
    /// Emitter radiances (one per emitter placement) and an optional map.
    pub fn new(emitters: Vec<[f64; 3]>, env_map: Option<EnvMap>) -> Self {
        Self {
            emitters,
            env_map,
            of_placement: Vec::new(),
            tri_owner: Vec::new(),
            tri_cdf: Vec::new(),
            dens: Vec::new(),
            map_share: 0.0,
            analytic: false,
            env_lit: false,
            row_cdf: Vec::new(),
            col_cdf: Vec::new(),
            texel_p: Vec::new(),
        }
    }

    /// Emitters.
    pub fn emitter_count(&self) -> usize {
        self.emitters.len()
    }

    /// Keys: emitters, then texels.
    pub fn key_count(&self) -> usize {
        self.emitters.len() + self.env_map.as_ref().map_or(0, |m| m.texels.len())
    }

    /// Light parameters, three per key.
    pub fn param_count(&self) -> usize {
        3 * self.key_count()
    }

    /// The parameters as one vector, the gradient's layout.
    pub fn params(&self) -> Vec<f64> {
        let mut v: Vec<f64> = self.emitters.iter().flatten().copied().collect();
        if let Some(m) = &self.env_map {
            v.extend(m.texels.iter().flatten());
        }
        v
    }

    /// Set the parameters from one vector ([`Lighting::params`]' layout).
    /// The sampling tables stay frozen.
    pub fn set_params(&mut self, v: &[f64]) {
        assert_eq!(v.len(), self.param_count());
        let e = self.emitters.len();
        for (k, rgb) in self.emitters.iter_mut().enumerate() {
            *rgb = [v[3 * k], v[3 * k + 1], v[3 * k + 2]];
        }
        if let Some(m) = &mut self.env_map {
            for (t, rgb) in m.texels.iter_mut().enumerate() {
                let k = 3 * (e + t);
                *rgb = [v[k], v[k + 1], v[k + 2]];
            }
        }
    }

    /// Radiance of emitter `e` at `lambda_nm`.
    pub fn emitter_le(&self, e: u32, lambda_nm: f64) -> f64 {
        lift(self.emitters[e as usize], lambda_nm)
    }

    /// The map's key for direction `d`, [`NO_KEY`] without a map.
    pub fn env_key(&self, d: Vec3) -> u32 {
        match &self.env_map {
            Some(m) => (self.emitters.len() + m.texel(d)) as u32,
            None => NO_KEY,
        }
    }

    /// Environment radiance towards `d`: the analytic sky plus the map.
    pub fn env_le(&self, env: &Env, d: Vec3, lambda_nm: f64) -> f64 {
        let a = env.radiance(d, lambda_nm);
        match &self.env_map {
            Some(m) => a + m.radiance(d, lambda_nm),
            None => a,
        }
    }

    /// Freeze the sampling tables from the current radiances.
    pub(crate) fn build(
        &mut self,
        lights: &Lights,
        emitter_placements: &[usize],
        placements: usize,
        env: &Env,
    ) {
        assert_eq!(
            self.emitters.len(),
            emitter_placements.len(),
            "one radiance per emitter placement ({} in the scene)",
            emitter_placements.len()
        );
        self.of_placement = vec![NO_KEY; placements];
        for (e, &p) in emitter_placements.iter().enumerate() {
            self.of_placement[p] = e as u32;
        }
        // Emitter power: area × luminance, floored so no emitter is
        // unsampleable (a black emitter's gradient still wants light paths).
        let lmax = self.emitters.iter().map(|&c| lum(c)).fold(0.0, f64::max);
        let w: Vec<f64> = self
            .emitters
            .iter()
            .map(|&c| if lmax > 0.0 { lum(c) + 1e-3 * lmax } else { 1.0 })
            .collect();
        self.tri_owner = lights
            .owner
            .iter()
            .map(|&p| self.of_placement[p])
            .collect();
        let pw: Vec<f64> = lights
            .tris
            .iter()
            .zip(&self.tri_owner)
            .map(|(t, &e)| 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).norm() * w[e as usize])
            .collect();
        let total: f64 = pw.iter().sum();
        let mut acc = 0.0;
        self.tri_cdf = pw
            .iter()
            .map(|p| {
                acc += p;
                acc / total
            })
            .collect();
        self.dens = w.iter().map(|&w| w / total).collect();
        // The map: texel weight luminance × solid angle, floored likewise.
        self.analytic = env.sky != 0.0 || env.sun_radiance != 0.0;
        let analytic_power = (env.sun_radiance.max(0.0) * 2.0 * std::f64::consts::PI
            / env.kappa.max(1e-9))
            + env.sky.max(0.0) * 0.25 * 4.0 * std::f64::consts::PI;
        self.row_cdf.clear();
        self.col_cdf.clear();
        self.texel_p.clear();
        let mut map_power = 0.0;
        if let Some(m) = &self.env_map {
            let tmax = m.texels.iter().map(|&c| lum(c)).fold(0.0, f64::max);
            let tw: Vec<f64> = (0..m.texels.len())
                .map(|t| {
                    let om = m.solid_angle(t / m.width);
                    map_power += lum(m.texels[t]) * om;
                    om * if tmax > 0.0 { lum(m.texels[t]) + 1e-3 * tmax } else { 1.0 }
                })
                .collect();
            let total: f64 = tw.iter().sum();
            let mut racc = 0.0;
            for r in 0..m.height {
                let row = &tw[r * m.width..(r + 1) * m.width];
                let rs: f64 = row.iter().sum();
                racc += rs;
                self.row_cdf.push(racc / total);
                let mut cacc = 0.0;
                for &x in row {
                    cacc += x;
                    self.col_cdf.push(if rs > 0.0 { cacc / rs } else { 1.0 });
                }
            }
            self.texel_p = tw.iter().map(|&x| x / total).collect();
        }
        self.map_share = match (&self.env_map, self.analytic) {
            (None, _) => 0.0,
            (Some(_), false) => 1.0,
            (Some(_), true) if map_power + analytic_power > 0.0 => {
                map_power / (map_power + analytic_power)
            }
            (Some(_), true) => 0.5,
        };
        self.env_lit = self.analytic || map_power > 0.0;
    }

    /// The map pick: a direction from two uniforms (each reused, rescaled,
    /// inside the texel it picked), uniform in solid angle in the texel.
    fn sample_map(&self, u0: f64, u1: f64) -> Vec3 {
        let m = self.env_map.as_ref().expect("map");
        let pick = |cdf: &[f64], u: f64| {
            let i = cdf.partition_point(|&c| c <= u).min(cdf.len() - 1);
            let lo = if i == 0 { 0.0 } else { cdf[i - 1] };
            let f = if cdf[i] > lo { (u - lo) / (cdf[i] - lo) } else { 0.5 };
            (i, f.clamp(0.0, 1.0))
        };
        let (r, fr) = pick(&self.row_cdf, u0);
        let (c, fc) = pick(&self.col_cdf[r * m.width..(r + 1) * m.width], u1);
        let h = m.height as f64;
        let c0 = (std::f64::consts::PI * r as f64 / h).cos();
        let c1 = (std::f64::consts::PI * (r + 1) as f64 / h).cos();
        let z = c0 + (c1 - c0) * fr;
        let phi = -std::f64::consts::PI
            + 2.0 * std::f64::consts::PI * (c as f64 + fc) / m.width as f64;
        let s = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(s * phi.cos(), s * phi.sin(), z)
    }

    /// The map pick's density per steradian.
    fn map_pdf(&self, d: Vec3) -> f64 {
        let m = self.env_map.as_ref().expect("map");
        let t = m.texel(d);
        self.texel_p[t] / m.solid_angle(t / m.width)
    }

    /// The environment sampler's density: map and analytic, mixed.
    pub fn env_pdf(&self, env: &Env, d: Vec3) -> f64 {
        let m = self.map_share;
        let a = if m < 1.0 { (1.0 - m) * env.pdf(d) } else { 0.0 };
        if m > 0.0 { m * self.map_pdf(d) + a } else { a }
    }

    fn sample_env(&self, env: &Env, u: [f64; 3]) -> Vec3 {
        let m = self.map_share;
        if u[0] < m {
            self.sample_map(u[0] / m, u[1])
        } else {
            env.sample([(u[0] - m) / (1.0 - m), u[1], u[2]])
        }
    }

    /// The share of light samples sent to the environment.
    pub fn env_pick(&self, env_share: f64) -> f64 {
        if self.tri_cdf.is_empty() {
            1.0
        } else if !self.env_lit {
            0.0
        } else {
            env_share
        }
    }
}

impl Scene {
    /// Attach (or with `None`, remove) differentiable lights: radiance per
    /// emitter placement (overriding [`Scene::emission`]) and an environment
    /// map (adding to [`Scene::env`]). Freezes the light-pick tables from the
    /// current radiances; [`Scene::lighting_mut`] changes radiance without
    /// moving them (so central differences see the same paths), and
    /// [`Scene::refresh_light_sampling`] refreezes.
    pub fn set_lighting(&mut self, lighting: Option<Lighting>) {
        self.lighting = lighting;
        self.refresh_light_sampling();
    }

    /// The differentiable lights.
    pub fn lighting(&self) -> Option<&Lighting> {
        self.lighting.as_ref()
    }

    /// The differentiable lights, to change radiance in place. The sampling
    /// tables stay frozen.
    pub fn lighting_mut(&mut self) -> Option<&mut Lighting> {
        self.lighting.as_mut()
    }

    /// Placements whose tree holds emitter triangles, in order: the
    /// emitters [`Lighting::emitters`] gives radiance to.
    pub fn emitter_placements(&self) -> Vec<usize> {
        self.placements
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                let o = self.blas[p.blas].geometry();
                (0..o.mesh().len()).any(|i| o.surface(i) == Surface::Emitter)
            })
            .map(|(k, _)| k)
            .collect()
    }

    /// Refreeze the light-pick tables from the current radiances.
    pub fn refresh_light_sampling(&mut self) {
        let ep = self.emitter_placements();
        let n = self.placements.len();
        if let Some(l) = &mut self.lighting {
            l.build(&self.lights, &ep, n, &self.env);
        }
    }

    /// [`Scene::sample_light`] with lighting attached.
    pub(crate) fn sample_light_lit(&self, l: &Lighting, x: Point3, u: [f64; 3]) -> Option<LightDraw> {
        let pe = l.env_pick(self.env_share);
        if u[0] < pe {
            let dir = l.sample_env(&self.env, [u[0] / pe, u[1], u[2]]);
            return Some(LightDraw {
                dir,
                pdf: pe * l.env_pdf(&self.env, dir),
                dist: f64::INFINITY,
                emitter: false,
                key: l.env_key(dir),
            });
        }
        let v0 = (u[0] - pe) / (1.0 - pe);
        let k = l.tri_cdf.partition_point(|&c| c <= v0).min(l.tri_cdf.len() - 1);
        let t = self.lights.tris[k];
        let r = u[1].sqrt();
        let (b0, b1) = (1.0 - r, u[2] * r);
        let p = Point3::from(
            t[0].coords() * b0 + t[1].coords() * b1 + t[2].coords() * (1.0 - b0 - b1),
        );
        let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize();
        let v = p - x;
        let d2 = v.norm_squared();
        let dist = d2.sqrt();
        if dist <= 0.0 {
            return None;
        }
        let dir = v / dist;
        let cos_l = -n.dot(dir);
        let e = l.tri_owner[k];
        let pdf = (1.0 - pe) * d2 * l.dens[e as usize] / cos_l;
        (cos_l > 0.0 && pdf.is_finite()).then_some(LightDraw {
            dir,
            pdf,
            dist,
            emitter: true,
            key: e,
        })
    }

    /// The light pdf (solid angle) of a BSDF ray that hit emitter `e` at
    /// distance `t`, cosine `cos_l`, with lighting attached.
    pub(crate) fn light_pdf_emitter_lit(&self, l: &Lighting, e: u32, t: f64, cos_l: f64) -> f64 {
        (1.0 - l.env_pick(self.env_share)) * t * t * l.dens[e as usize] / cos_l.abs()
    }

    /// The light pdf of a BSDF ray that escaped along `d`, with lighting.
    pub(crate) fn light_pdf_env_lit(&self, l: &Lighting, d: Vec3) -> f64 {
        let pe = l.env_pick(self.env_share);
        if pe == 0.0 { 0.0 } else { pe * l.env_pdf(&self.env, d) }
    }
}

/// Scatter `δL · W · b(λ)` onto key `key` of `grad` (three per key).
pub(crate) fn scatter(grad: &mut [f64], key: u32, w: f64, lambda_nm: f64) {
    if key == NO_KEY || w == 0.0 {
        return;
    }
    let c = coeffs(lambda_nm);
    let k = 3 * key as usize;
    for i in 0..3 {
        grad[k + i] += w * c[i];
    }
}

/// The replay with lighting attached: `(δθ, δφ, replayed L)`, `δφ` in
/// [`Lighting::params`]' layout. `l` and `dl` as [`prb::replay`](crate::prb::replay).
pub fn replay(
    scene: &Scene,
    theta: &[f64; crate::ggx::PARAMS],
    seed: u64,
    k: &mut crate::prb::Kernels,
    l: &[f64],
    dl: &[f64],
) -> ([f64; crate::ggx::PARAMS], Vec<f64>, Vec<f64>) {
    let n = scene.lighting().expect("no lighting attached").param_count();
    let mut grad = [0.0; crate::ggx::PARAMS];
    let mut lgrad = vec![0.0; n];
    let (l2, _) = crate::prb::trace(scene, theta, seed, k, Some((l, dl)), &mut grad, &mut lgrad);
    (grad, lgrad, l2)
}

/// [`prb::gradient`](crate::prb::gradient) with the light gradient too:
/// `(loss, δθ, δφ)`.
pub fn gradient(
    scene: &Scene,
    theta: &[f64; crate::ggx::PARAMS],
    seeds: (u64, u64),
    k: &mut crate::prb::Kernels,
    loss: &impl crate::prb::Loss,
) -> (f64, [f64; crate::ggx::PARAMS], Vec<f64>) {
    use crate::prb::{forward, image, lane_adjoint};
    let (primal, adjoint) = seeds;
    let (l, _) = forward(scene, theta, primal, k);
    let (value, d_img) = loss.eval(&image(scene, primal, &l));
    let l = if adjoint == primal {
        l
    } else {
        forward(scene, theta, adjoint, k).0
    };
    let dl = lane_adjoint(scene, adjoint, &d_img);
    let (g, lg, _) = replay(scene, theta, adjoint, k, &l, &dl);
    (value, g, lg)
}
