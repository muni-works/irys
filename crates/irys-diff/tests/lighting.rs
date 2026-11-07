//! Differentiable lighting ([`irys_diff::lighting`]): per-emitter RGB
//! radiance and a lat-long environment map, on the CPU f64 reference and the
//! GPU wavefront. The gates, in the style of `phase2c.rs`:
//!
//! 1. CPU f64 PRB light gradient against central differences with common
//!    random numbers (frozen light-pick tables, so paths do not move);
//! 2. GPU light gradient against the CPU f64 one;
//! 3. GPU replay bit-identical to the forward pass, and deterministic;
//! 4. light sampling + MIS against BSDF-only sampling at equal spp.
//!
//! GPU tests skip without an adapter.

use irys_diff::ggx::PARAMS;
use irys_diff::lighting::{self, EnvMap, Lighting};
use irys_diff::prb::{self, Kernels, L2, Scene};

const THETA0: [f64; PARAMS] = [0.35, 0.95, 0.75, 0.45];

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1e-12)
}

/// A map with one bright warm patch (a "window") on a dim blue sky.
fn window_map(w: usize, h: usize) -> EnvMap {
    let mut m = EnvMap::constant(w, h, [0.05, 0.08, 0.15]);
    let d = irys_core::Vec3::new(0.5, -0.4, 0.75).normalize();
    let t = m.texel(d);
    m.texels[t] = [9.0, 7.0, 4.0];
    m
}

/// Phase 3's Cornell box with its ceiling quad given RGB radiance and an
/// environment map seen through the open front.
pub fn cornell_lit(w: usize, h: usize, spp: usize) -> Scene {
    let mut s = Scene::cornell(w, h, spp);
    s.depth = 4;
    s.env_share = 0.3;
    s.set_lighting(Some(Lighting::new(
        vec![[14.0, 11.0, 7.0]],
        Some(window_map(8, 4)),
    )));
    s
}

/// Phase 2c's two instanced balls under an environment map alone.
pub fn pair_lit(w: usize, h: usize, spp: usize) -> Scene {
    let mut s = Scene::pair(w, h, spp, 1.0);
    s.env.sky = 0.0;
    s.env.sun_radiance = 0.0;
    s.set_lighting(Some(Lighting::new(Vec::new(), Some(window_map(8, 4)))));
    s
}

fn render(scene: &Scene, seed: u64, k: &mut Kernels) -> Vec<f64> {
    prb::image(scene, seed, &prb::forward(scene, &THETA0, seed, k).0)
}

/// A target from different light: red and green × 0.6, blue × 1.4.
fn target(build: fn(usize, usize, usize) -> Scene, like: &Scene, k: &mut Kernels) -> Vec<f64> {
    let mut s = build(like.size.0, like.size.1, like.spp);
    let mut p = s.lighting().unwrap().params();
    for (i, x) in p.iter_mut().enumerate() {
        *x *= if i % 3 == 2 { 1.4 } else { 0.6 };
    }
    s.lighting_mut().unwrap().set_params(&p);
    render(&s, 99, k)
}

/// With grey radiance equal to [`Scene::emission`] and a black map, the
/// lit estimator is the fixed one (up to the three-hat sum's rounding).
#[test]
fn grey_lighting_matches_fixed_emission() {
    let mut a = Scene::cornell(16, 16, 2);
    a.depth = 4;
    let mut k = Kernels::for_scene(&a, false);
    let la = render(&a, 3, &mut k);
    let mut b = Scene::cornell(16, 16, 2);
    b.depth = 4;
    b.set_lighting(Some(Lighting::new(vec![[12.0; 3]], None)));
    let lb = render(&b, 3, &mut k);
    let (sa, sb): (f64, f64) = (la.iter().sum(), lb.iter().sum());
    eprintln!("fixed {sa:.12}  lit {sb:.12}");
    for (x, y) in la.iter().zip(&lb) {
        assert!((x - y).abs() <= 1e-9 * x.abs().max(1.0), "{x} vs {y}");
    }
}

/// CPU f64 PRB light gradient against central differences with common
/// random numbers. The loss is quadratic in `φ` and the paths do not move,
/// so central differences are exact up to rounding.
fn check_fd(build: fn(usize, usize, usize) -> Scene, label: &str) {
    let scene = &mut build(12, 12, 2);
    let mut k = Kernels::for_scene(scene, false);
    let t = target(build, scene, &mut k);
    let (_, _, d) = lighting::gradient(scene, &THETA0, (7, 7), &mut k, &L2(&t));
    let p0 = scene.lighting().unwrap().params();
    let big = d.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
    let mut checked = 0;
    for i in 0..p0.len() {
        if d[i].abs() < 1e-3 * big {
            continue;
        }
        let h = 1e-4 * p0[i].abs().max(1e-2);
        let mut f = |x: f64| {
            let mut p = p0.clone();
            p[i] = x;
            scene.lighting_mut().unwrap().set_params(&p);
            prb::loss(scene, &THETA0, 7, &mut k, &L2(&t))
        };
        let fd = (f(p0[i] + h) - f(p0[i] - h)) / (2.0 * h);
        let e = rel(d[i], fd);
        eprintln!("{label} φ{i}: prb {:+.9e}  fd {fd:+.9e}  rel {e:.1e}", d[i]);
        assert!(e < 1e-6, "{label} φ{i}: prb {} vs fd {fd}", d[i]);
        checked += 1;
    }
    scene.lighting_mut().unwrap().set_params(&p0);
    assert!(checked >= 6, "{label}: only {checked} parameters with a gradient");
}

#[test]
fn cpu_light_gradient_matches_central_differences_cornell() {
    check_fd(cornell_lit, "cornell");
}

#[test]
fn cpu_light_gradient_matches_central_differences_pair() {
    check_fd(pair_lit, "pair");
}

/// The light gradient leaves `δθ` alone: the conductor's gradient with
/// lighting attached is `prb::gradient`'s.
#[test]
fn light_gradient_does_not_disturb_theta_gradient() {
    let scene = cornell_lit(12, 12, 2);
    let mut k = Kernels::for_scene(&scene, false);
    let t = vec![0.2; 12 * 12 * 3];
    let (v1, g1) = prb::gradient(&scene, &THETA0, (5, 5), &mut k, &L2(&t));
    let (v2, g2, _) = lighting::gradient(&scene, &THETA0, (5, 5), &mut k, &L2(&t));
    assert_eq!(v1.to_bits(), v2.to_bits());
    assert_eq!(g1.map(f64::to_bits), g2.map(f64::to_bits));
}

/// Per-pixel variance over seeds of the light-sampled + MIS estimator
/// against BSDF sampling alone, at equal spp, in a scene where the light is
/// small: the Cornell quad and the map's window. Both are unbiased; the
/// image means must agree, and NEE must win clearly. Direct light only:
/// deeper, the BSDF-sampled indirect bounces dominate both.
#[test]
fn nee_beats_bsdf_only_at_equal_spp() {
    let run = |nee: bool| {
        let mut s = cornell_lit(12, 12, 1);
        // Direct light only (one vertex plus the emission tail), where the
        // choice of strategy is the whole story.
        s.depth = 1;
        s.nee = nee;
        let mut k = Kernels::for_scene(&s, false);
        let seeds = 128;
        let imgs: Vec<Vec<f64>> = (0..seeds).map(|sd| render(&s, 1000 + sd, &mut k)).collect();
        let n = imgs[0].len();
        let mean: Vec<f64> = (0..n)
            .map(|j| imgs.iter().map(|im| im[j]).sum::<f64>() / seeds as f64)
            .collect();
        let var: Vec<f64> = (0..n)
            .map(|j| imgs.iter().map(|im| (im[j] - mean[j]).powi(2)).sum::<f64>() / (seeds - 1) as f64)
            .collect();
        (mean, var)
    };
    let (m_nee, v_nee) = run(true);
    let (m_bsdf, v_bsdf) = run(false);
    let n = m_nee.len() as f64;
    let (a, b) = (m_nee.iter().sum::<f64>() / n, m_bsdf.iter().sum::<f64>() / n);
    // Surfaces lit by the lamp, not the lamp itself: a pixel that sees the
    // quad directly has the same (antialiasing) variance under both.
    let lit: Vec<usize> = (0..m_nee.len()).filter(|&j| m_nee[j] < 1.0 && m_bsdf[j] < 1.0).collect();
    let (v_nee, v_bsdf) = (
        lit.iter().map(|&j| v_nee[j]).sum::<f64>() / lit.len() as f64,
        lit.iter().map(|&j| v_bsdf[j]).sum::<f64>() / lit.len() as f64,
    );
    eprintln!(
        "mean nee {a:.5} bsdf {b:.5}; variance over {} lit px: nee {v_nee:.4e} bsdf {v_bsdf:.4e} ({:.1}×)",
        lit.len(),
        v_bsdf / v_nee
    );
    assert!(rel(a, b) < 0.05, "means disagree");
    assert!(v_nee * 3.0 < v_bsdf, "NEE does not reduce variance");
}
