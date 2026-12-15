//! Batched edge terms with the edge samples drawn on the device
//! ([`irys_diff::gpu::boundary_batch_device`]) against the host-sampled
//! batch ([`irys_diff::vis::boundary_batch`]): two unbiased estimators of
//! the same per-item gradient, compared over seeds.

#![cfg(feature = "gpu")]

use irys_core::{Point3, Transform, Vec3};
use irys_diff::ggx::PARAMS;
use irys_diff::gpu::{self, GpuEdges, GpuPrb};
use irys_diff::prb::{self, Loss, Opaque, Placement, Scene, Surface};
use irys_diff::vis::{self, BatchItem, Edges, Rig};
use irys_prims::analytic::Analytic;

const THETA: [f64; PARAMS] = [0.3, 0.9, 0.8, 0.5];

/// `Σ g · I` with a smooth `g`, different per channel.
struct Weighted(Vec<f64>);

impl Weighted {
    fn new(w: usize, h: usize) -> Self {
        let tau = std::f64::consts::TAU;
        Self(
            (0..w * h * 3)
                .map(|i| {
                    let (px, c) = (i / 3, i % 3);
                    let (x, y) = ((px % w) as f64 / w as f64, (px / w) as f64 / h as f64);
                    1.0 + 0.6 * (tau * x + c as f64).sin() * (3.0 * y + 0.5 * c as f64).cos()
                })
                .collect(),
        )
    }
}

impl Loss for Weighted {
    fn eval(&self, img: &[f64]) -> (f64, Vec<f64>) {
        (
            img.iter().zip(&self.0).map(|(a, b)| a * b).sum(),
            self.0.clone(),
        )
    }
}

fn opaque(m: irys_core::TriMesh, s: Surface) -> Opaque {
    Opaque::new(m, s, Analytic::from_prims(Vec::new()), &[])
}

const SHOULDER: [f64; 3] = [-0.9, 0.3, 1.25];
const UPPER: f64 = 0.55;
const FORE: f64 = 0.45;
const GAP: f64 = 0.15;

/// An arm on a floor: a static post, a conductor upper link and a diffuse
/// forearm (boxes, each pre-rolled about its own axis so no face is
/// axis-aligned), NEE on, depth `depth`.
fn arm_scene(w: usize, h: usize, spp: usize, depth: usize) -> Scene {
    arm_scene_with(w, h, spp, depth, true)
}

fn arm_scene_with(w: usize, h: usize, spp: usize, depth: usize, floor: bool) -> Scene {
    let blas = vec![
        opaque(
            if floor {
                prb::grid_floor(8, 6.0)
            } else {
                // Far below and small: out of every path's way.
                prb::cuboid(0.01, 0.01, 0.01)
            },
            Surface::Diffuse,
        ),
        opaque(prb::cuboid(0.12, 0.12, 0.62), Surface::Diffuse),
        opaque(prb::cuboid(UPPER, 0.1, 0.1), Surface::Conductor),
        opaque(prb::cuboid(FORE, 0.085, 0.085), Surface::Diffuse),
    ];
    let placements = vec![
        Placement::new(
            0,
            Transform::translation(0.0, 0.0, if floor { 0.0 } else { -50.0 }),
        )
        .tinted(1.0),
        Placement::new(
            1,
            Transform::translation(SHOULDER[0], SHOULDER[1] + 0.3, 0.62),
        )
        .tinted(0.6),
        Placement::new(2, Transform::identity()),
        Placement::new(3, Transform::identity()).tinted(0.8),
    ];
    let mut s = Scene::instanced(
        blas,
        placements,
        None,
        (w, h),
        spp,
        (Point3::new(0.0, -4.5, 2.2), Point3::new(0.0, 0.0, 0.8)),
        20.0,
    );
    s.nee = true;
    s.depth = depth;
    s
}

/// Shoulder pitch (about `y`), shoulder yaw (about `z`), elbow (about the
/// upper link's `y`).
fn arm_rig() -> Rig<'static> {
    Rig {
        moving: vec![2, 3],
        place: Box::new(|p: &[f64]| {
            let s = Point3::new(SHOULDER[0], SHOULDER[1], SHOULDER[2]);
            let sh = vis::about(s, Vec3::new(0.0, 0.0, 1.0), p[1]).then(&vis::about(
                s,
                Vec3::new(0.0, 1.0, 0.0),
                p[0],
            ));
            // Gaps at both joints: no two boxes interpenetrate at any pose
            // near PHI (an intersection curve is a discontinuity that is
            // no triangle's edge, and the edge term cannot see it).
            let e = Point3::new(
                SHOULDER[0] + 2.0 * UPPER + 2.0 * GAP,
                SHOULDER[1],
                SHOULDER[2],
            );
            let roll = |a: f64| Transform::rotation_x(a);
            let upper = sh
                .then(&Transform::translation(
                    SHOULDER[0] + UPPER + GAP,
                    SHOULDER[1],
                    SHOULDER[2],
                ))
                .then(&roll(0.35));
            let fore = sh
                .then(&vis::about(e, Vec3::new(0.0, 1.0, 0.0), p[2]))
                .then(&Transform::translation(e.x + FORE + GAP, e.y, e.z))
                .then(&roll(-0.5));
            vec![upper, fore]
        }),
    }
}


const PHI: [f64; 3] = [0.35, 0.45, -0.7];
const SPACING: f64 = 40.0;

/// B arms (post, conductor upper link, diffuse forearm, floor) 40 m apart.
fn arms(b: usize, w: usize, h: usize) -> Scene {
    let blas = vec![
        opaque(prb::grid_floor(8, 6.0), Surface::Diffuse),
        opaque(prb::cuboid(0.12, 0.12, 0.62), Surface::Diffuse),
        opaque(prb::cuboid(UPPER, 0.1, 0.1), Surface::Conductor),
        opaque(prb::cuboid(FORE, 0.085, 0.085), Surface::Diffuse),
    ];
    let mut placements = Vec::new();
    for e in 0..b {
        let x = SPACING * e as f64;
        placements.push(Placement::new(0, Transform::translation(x, 0.0, 0.0)).tinted(1.0));
        placements.push(Placement::new(1, Transform::translation(x + SHOULDER[0], SHOULDER[1] + 0.3, 0.62)).tinted(0.6));
        placements.push(Placement::new(2, Transform::identity()));
        placements.push(Placement::new(3, Transform::identity()).tinted(0.8));
    }
    let mut s = Scene::instanced(blas, placements, None, (w, h), 1, (Point3::new(0.0, -4.5, 2.2), Point3::new(0.0, 0.0, 0.8)), 20.0);
    s.nee = true;
    s.depth = 2;
    s
}

fn arm_place(p: &[f64]) -> Vec<Transform> {
    let s = Point3::new(SHOULDER[0], SHOULDER[1], SHOULDER[2]);
    let sh = vis::about(s, Vec3::new(0.0, 0.0, 1.0), p[1]).then(&vis::about(s, Vec3::new(0.0, 1.0, 0.0), p[0]));
    let e = Point3::new(SHOULDER[0] + 2.0 * UPPER + 2.0 * GAP, SHOULDER[1], SHOULDER[2]);
    let upper = sh
        .then(&Transform::translation(SHOULDER[0] + UPPER + GAP, SHOULDER[1], SHOULDER[2]))
        .then(&Transform::rotation_x(0.35));
    let fore = sh
        .then(&vis::about(e, Vec3::new(0.0, 1.0, 0.0), p[2]))
        .then(&Transform::translation(e.x + FORE + GAP, e.y, e.z))
        .then(&Transform::rotation_x(-0.5));
    vec![upper, fore]
}

/// Item `e`'s rig: its arm, offset by `e · 40 m`.
fn rig(e: usize) -> Rig<'static> {
    let off = Transform::translation(SPACING * e as f64, 0.0, 0.0);
    Rig {
        moving: vec![4 * e + 2, 4 * e + 3],
        place: Box::new(move |p: &[f64]| arm_place(p).iter().map(|t| off.then(t)).collect()),
    }
}

fn phis(b: usize) -> Vec<[f64; 3]> {
    (0..b).map(|e| [PHI[0] + 0.05 * e as f64, PHI[1] - 0.04 * e as f64, PHI[2] + 0.03 * e as f64]).collect()
}

fn cams(s: &Scene, b: usize) -> Vec<(Point3, Vec3, Vec3, Vec3, f64)> {
    let (eye, f, r, u, t) = s.camera();
    (0..b).map(|e| (eye + Vec3::new(SPACING * e as f64, 0.0, 0.0) + r * (0.1 * e as f64), f, r, u, t)).collect()
}

const THETA_E: [f64; PARAMS] = THETA;

#[test]
fn device_sampled_batch_matches_the_host_batch() {
    let Some(ctx) = gpu::context().ok() else { return };
    ctx.device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("device error: {e}")));
    let env = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let (nb, w, h, n) = (env("EB_ITEMS", 3), 48usize, 36usize, env("EB_N", 4096));
    let mut s = arms(nb, w, h);
    let rigs: Vec<Rig> = (0..nb).map(rig).collect();
    let ph = phis(nb);
    let cm = cams(&s, nb);
    for (r, p) in rigs.iter().zip(&ph) {
        r.pose(&mut s, p);
    }
    let edges = Edges::new(&s);
    let d_img = Weighted::new(w, h).eval(&vec![0.0; w * h * 3]).1;
    let items: Vec<BatchItem> = (0..nb).map(|e| BatchItem { rig: &rigs[e], phi: &ph[e], camera: cm[e], d_img: &d_img }).collect();
    s.set_points(Some(vec![[0.0; 2]; 2 * n * nb]));
    s.set_point_rays(Some(vec![([0.0; 3], [0.0, 1.0, 0.0]); 2 * n * nb]));
    let mut gp = GpuPrb::new(ctx, &s);
    let mut ges: Vec<GpuEdges> = rigs.iter().map(|r| GpuEdges::new(&gp, &s, &edges, &r.moving, n, 3, true)).collect();
    let seeds = env("EB_SEEDS", 24) as u64;
    let (mut dev, mut host) = (vec![vec![Vec::new(); 3]; nb], vec![vec![Vec::new(); 3]; nb]);
    let (mut td, mut th) = (0.0, 0.0);
    for sd in 0..seeds {
        let t = std::time::Instant::now();
        let g = gpu::boundary_batch_device(&mut gp, &mut ges, &mut s, &items, &THETA_E, 100 + sd);
        td += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let (gh, _) = vis::boundary_batch(&mut s, &edges, &items, n, 100 + sd, |sc| gpu::widen(&gp.forward(sc, &THETA_E, 100 + sd)));
        th += t.elapsed().as_secs_f64();
        for e in 0..nb {
            for j in 0..3 {
                dev[e][j].push(g[e][j]);
                host[e][j].push(gh[e][j]);
            }
        }
    }
    eprintln!("{nb} items, {n} samples each: device-sampled {:.1} ms, host-sampled {:.1} ms per batch", 1e3 * td / seeds as f64, 1e3 * th / seeds as f64);
    let ms = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64;
        (m, (var / v.len() as f64).sqrt())
    };
    let mut worst: f64 = 0.0;
    for e in 0..nb {
        for j in 0..3 {
            let ((a, sa), (b, sb)) = (ms(&dev[e][j]), ms(&host[e][j]));
            let z = (a - b) / (sa * sa + sb * sb).sqrt();
            eprintln!("item {e} φ{j}: device {a:+.4} ± {sa:.4}, host {b:+.4} ± {sb:.4}, z {z:+.2}");
            worst = worst.max(z.abs());
        }
    }
    assert!(worst < 4.5, "worst |z| {worst}");
}
