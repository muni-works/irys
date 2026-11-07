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
use irys_diff::prb::{self, Kernels, L2, Loss, Scene};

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

#[cfg(feature = "gpu")]
mod gpu_tier {
    use super::*;
    use irys_diff::gpu::{self, GpuPrb};

    macro_rules! device {
        () => {
            match gpu::context() {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("no GPU ({e}): skipping");
                    return;
                }
            }
        };
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn bits64(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Forward and replay dispatch the same pipelines: with lighting on,
    /// the replayed `L` is the forward `L` bit for bit; two replays give
    /// the same δθ and δφ bits; a frame split into chunks gives the same
    /// δφ bits as one chunk (each path owns its records).
    #[test]
    fn lit_replay_is_bit_exact_and_deterministic() {
        let ctx = device!();
        for (name, build) in [
            ("cornell", cornell_lit as fn(usize, usize, usize) -> Scene),
            ("pair", pair_lit),
        ] {
            let scene = build(48, 48, 4);
            let mut g = GpuPrb::new(ctx, &scene);
            let l = g.forward(&scene, &THETA0, 11);
            let dl = vec![1.0; l.len()];
            let (d1, lg1, l2) = g.replay_lit(&scene, &THETA0, 11, &dl);
            let same = l.iter().zip(&l2).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            eprintln!("{name}: {same}/{} lanes bit-identical", l.len());
            assert_eq!(same, l.len());
            let (d2, lg2, _) = g.replay_lit(&scene, &THETA0, 11, &dl);
            assert_eq!(d1.map(f64::to_bits), d2.map(f64::to_bits));
            assert_eq!(bits64(&lg1), bits64(&lg2));
            assert!(lg1.iter().any(|&x| x != 0.0) && lg1.iter().all(|x| x.is_finite()));
            let mut gc = GpuPrb::chunked(ctx, &scene, 1000);
            assert!(gc.chunks() > 1);
            let lc = gc.forward(&scene, &THETA0, 11);
            assert_eq!(bits(&l), bits(&lc), "{name}: chunked forward");
            let (_, lgc, _) = gc.replay_lit(&scene, &THETA0, 11, &dl);
            assert_eq!(bits64(&lg1), bits64(&lgc), "{name}: chunked δφ");
        }
    }

    /// The lighting-off wavefront is untouched: phase 3's Cornell box
    /// renders the same bits whether or not this module is compiled in is
    /// not testable here, but grey lighting must agree with fixed emission
    /// up to f32 rounding.
    #[test]
    fn lit_gpu_grey_matches_fixed_emission() {
        let ctx = device!();
        let mut a = Scene::cornell(32, 32, 2);
        a.depth = 4;
        let la = GpuPrb::new(ctx, &a).forward(&a, &THETA0, 3);
        let mut b = Scene::cornell(32, 32, 2);
        b.depth = 4;
        b.set_lighting(Some(Lighting::new(vec![[12.0; 3]], None)));
        let lb = GpuPrb::new(ctx, &b).forward(&b, &THETA0, 3);
        let off = la.iter().zip(&lb).filter(|(x, y)| (*x - *y).abs() > 1e-4 * x.abs().max(1.0)).count();
        eprintln!("{off}/{} lanes differ by > 1e-4", la.len());
        assert!(off * 100 < la.len());
    }

    /// GPU f32 light gradient against the CPU f64 one, same seed, same δL
    /// per lane (the CPU's): the δφ vectors agree in norm and per large
    /// component.
    #[test]
    fn lit_gpu_gradient_matches_cpu_f64() {
        let ctx = device!();
        for (name, build) in [
            ("cornell", cornell_lit as fn(usize, usize, usize) -> Scene),
            ("pair", pair_lit),
        ] {
            let scene = build(32, 32, 4);
            let mut k = Kernels::for_scene(&scene, false);
            let t = target(build, &scene, &mut k);
            let lc = prb::forward(&scene, &THETA0, 7, &mut k).0;
            let (_, d_img) = L2(&t).eval(&prb::image(&scene, 7, &lc));
            let dl = prb::lane_adjoint(&scene, 7, &d_img);
            let (_, gc, _) = lighting::replay(&scene, &THETA0, 7, &mut k, &lc, &dl);
            let mut g = GpuPrb::new(ctx, &scene);
            let _ = g.forward(&scene, &THETA0, 7);
            let (_, gg, _) = g.replay_lit(&scene, &THETA0, 7, &dl);
            let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let diff: Vec<f64> = gg.iter().zip(&gc).map(|(a, b)| a - b).collect();
            let e = norm(&diff) / norm(&gc);
            let big = gc.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
            let mut worst = 0.0f64;
            for i in 0..gc.len() {
                if gc[i].abs() > 0.05 * big {
                    worst = worst.max(rel(gg[i], gc[i]));
                }
            }
            eprintln!("{name}: |δφ_gpu − δφ_cpu| / |δφ_cpu| = {e:.1e}, worst large component {worst:.1e}");
            assert!(e < 2e-2, "{name}: {e}");
            assert!(worst < 3e-2, "{name}: {worst}");
        }
    }

    /// GPU light gradient against GPU central differences (device loss,
    /// frozen tables, re-uploaded radiance).
    #[test]
    fn lit_gpu_gradient_matches_gpu_central_differences() {
        let ctx = device!();
        let mut scene = cornell_lit(32, 32, 4);
        let mut k = Kernels::for_scene(&scene, false);
        let t = target(cornell_lit, &scene, &mut k);
        let mut g = GpuPrb::new(ctx, &scene);
        g.set_target(&t);
        let l = gpu::widen(&g.forward(&scene, &THETA0, 7));
        let (_, d_img) = L2(&t).eval(&prb::image(&scene, 7, &l));
        let dl = prb::lane_adjoint(&scene, 7, &d_img);
        let (_, d, _) = g.replay_lit(&scene, &THETA0, 7, &dl);
        let p0 = scene.lighting().unwrap().params();
        let big = d.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
        let mut checked = 0;
        for i in (0..p0.len()).filter(|&i| d[i].abs() > 0.05 * big) {
            let h = 2e-2 * p0[i].abs().max(1e-1);
            let mut f = |x: f64| {
                let mut p = p0.clone();
                p[i] = x;
                scene.lighting_mut().unwrap().set_params(&p);
                g.update_lighting(&scene);
                g.loss_l2(&scene, &THETA0, 7)
            };
            let fd = (f(p0[i] + h) - f(p0[i] - h)) / (2.0 * h);
            let e = rel(d[i], fd);
            eprintln!("φ{i}: gpu prb {:+.6e}  gpu fd {fd:+.6e}  rel {e:.1e}", d[i]);
            assert!(e < 2e-2, "φ{i}: prb {} vs fd {fd}", d[i]);
            checked += 1;
        }
        assert!(checked >= 4);
    }

    /// NEE + MIS against BSDF-only sampling at equal spp on the device,
    /// direct light: same mean, much less variance on lit surfaces.
    #[test]
    fn lit_gpu_nee_beats_bsdf_only() {
        let ctx = device!();
        let frames = 48;
        let run = |nee: bool| {
            let mut s = cornell_lit(32, 32, 2);
            s.depth = 1;
            s.nee = nee;
            let mut g = GpuPrb::new(ctx, &s);
            let imgs: Vec<Vec<f64>> = (0..frames)
                .map(|f| gpu::widen(&g.image(&s, &THETA0, 500 + f as u64)))
                .collect();
            let n = imgs[0].len();
            let mean: Vec<f64> = (0..n).map(|j| imgs.iter().map(|im| im[j]).sum::<f64>() / frames as f64).collect();
            let var: Vec<f64> = (0..n)
                .map(|j| imgs.iter().map(|im| (im[j] - mean[j]).powi(2)).sum::<f64>() / (frames - 1) as f64)
                .collect();
            (mean, var)
        };
        let (mn, vn) = run(true);
        let (mb, vb) = run(false);
        let n = mn.len() as f64;
        let (a, b) = (mn.iter().sum::<f64>() / n, mb.iter().sum::<f64>() / n);
        let lit: Vec<usize> = (0..mn.len()).filter(|&j| mn[j] < 1.0 && mb[j] < 1.0).collect();
        let avg = |v: &[f64]| lit.iter().map(|&j| v[j]).sum::<f64>() / lit.len() as f64;
        let (vn, vb) = (avg(&vn), avg(&vb));
        eprintln!("gpu: mean nee {a:.5} bsdf {b:.5}; variance nee {vn:.3e} bsdf {vb:.3e} ({:.1}×)", vb / vn);
        assert!(rel(a, b) < 2e-2);
        assert!(vn * 3.0 < vb);
    }
}

/// Cost of lighting on the device: forward and replay with and without it,
/// release build. `cargo test --release --features gpu --test lighting
/// lit_timing -- --ignored --nocapture`.
#[cfg(feature = "gpu")]
#[test]
#[ignore]
fn lit_timing() {
    use irys_diff::gpu::{self, GpuPrb};
    let Ok(ctx) = gpu::context() else { return };
    for lit in [false, true] {
        let mut s = if lit { cornell_lit(256, 256, 4) } else { Scene::cornell(256, 256, 4) };
        s.depth = 4;
        if !lit {
            s.env_share = 0.3;
        }
        let mut g = GpuPrb::new(ctx, &s);
        let dl = vec![1e-3; s.lanes()];
        let (mut f, mut r) = (Vec::new(), Vec::new());
        for i in 0..6 {
            let _ = g.forward(&s, &THETA0, i);
            if lit {
                let _ = g.replay_lit(&s, &THETA0, i, &dl);
            } else {
                let _ = g.replay(&s, &THETA0, i, &dl);
            }
            if i > 0 {
                f.push(g.timing.forward.as_secs_f64() * 1e3);
                r.push(g.timing.replay.as_secs_f64() * 1e3);
            }
        }
        f.sort_by(f64::total_cmp);
        r.sort_by(f64::total_cmp);
        eprintln!("lighting {lit}: forward {:.2} ms, replay {:.2} ms (median of 5; with lighting, replay includes the record readback and host reduction)", f[2], r[2]);
    }
}
