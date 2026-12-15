//! The batched device interior term ([`irys_diff::gpu::pose`]) against the
//! CPU f64 one ([`irys_diff::interior::interior`]), per item, and an item in
//! a batch against the same item alone.

#![cfg(feature = "gpu")]

use irys_core::{Point3, Transform, Vec3};
use irys_diff::ggx::PARAMS;
use irys_diff::gpu::pose::{self, GpuInterior};
use irys_diff::interior::{self, Tangents};
use irys_diff::prb::{self, Loss, Opaque, Placement, Scene, Surface};
use irys_diff::vis::{self, BatchItem, Rig};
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

fn ctx() -> Option<&'static irys_gpu::GpuContext> {
    let c = irys_diff::gpu::context().ok()?;
    c.device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("device error: {e}")));
    Some(c)
}

/// Item poses and cameras: the arm at and around PHI, the eye moved a little.
fn poses(s: &Scene, n: usize) -> Vec<([f64; 3], (Point3, Vec3, Vec3, Vec3, f64))> {
    let (e, f, r, u, t) = s.camera();
    (0..n)
        .map(|b| {
            let k = b as f64;
            let phi = [PHI[0] + 0.07 * k, PHI[1] - 0.05 * k, PHI[2] + 0.04 * k];
            let eye = e + r * (0.15 * k) - u * (0.05 * k);
            (phi, (eye, f, r, u, t))
        })
        .collect()
}

fn cpu_items(s: &mut Scene, rig: &Rig, items: &[([f64; 3], (Point3, Vec3, Vec3, Vec3, f64))], d_img: &[f64], seed: u64) -> Vec<Vec<f64>> {
    items
        .iter()
        .enumerate()
        .map(|(b, (phi, c))| {
            rig.pose(s, phi);
            s.set_camera(c.0, c.1, c.2, c.3, c.4);
            let tan = Tangents::rig(s, rig, phi);
            interior::interior(s, &tan, &THETA, pose::item_seed(seed, b), d_img)
        })
        .collect()
}

fn gpu_items(gi: &mut GpuInterior, s: &mut Scene, rig: &Rig, items: &[([f64; 3], (Point3, Vec3, Vec3, Vec3, f64))], d_img: &[f64], seed: u64) -> Vec<Vec<f64>> {
    let b: Vec<BatchItem> = items
        .iter()
        .map(|(phi, c)| BatchItem { rig, phi, camera: *c, d_img })
        .collect();
    pose::interior_batch(gi, s, &b, &THETA, seed)
}

/// Every item's device interior term is the CPU's, from the same paths.
#[test]
fn batch_matches_the_cpu_per_item() {
    let Some(c) = ctx() else { return };
    let (w, h) = (40, 30);
    let mut s = arm_scene(w, h, 2, 3);
    let rig = arm_rig();
    let d_img = Weighted::new(w, h).eval(&vec![0.0; w * h * 3]).1;
    let items = poses(&s, 4);
    let mut gi = GpuInterior::new(c, &s, 3);
    let t0 = std::time::Instant::now();
    let g = gpu_items(&mut gi, &mut s, &rig, &items, &d_img, 21);
    let tg = t0.elapsed();
    let t0 = std::time::Instant::now();
    let r = cpu_items(&mut s, &rig, &items, &d_img, 21);
    let tc = t0.elapsed();
    eprintln!("4 items {w}x{h} spp 2 depth 3: device {tg:?} (first, with upload), cpu {tc:?}");
    for (b, (g, r)) in g.iter().zip(&r).enumerate() {
        let norm = r.iter().map(|x| x * x).sum::<f64>().sqrt();
        let err = g.iter().zip(r).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt() / norm;
        eprintln!("item {b}: device {g:+.5?} cpu {r:+.5?} rel {err:.2e}");
        assert!(err < 1e-2, "item {b}: {err}");
    }
}

/// An item in a batch is that item alone, to the bit: each item has its own
/// tree and frame, and sees nothing of the others (no floor here: an open
/// sky, where offset worlds would see their neighbours).
#[test]
fn an_item_in_a_batch_is_the_item_alone() {
    let Some(c) = ctx() else { return };
    let (w, h) = (32, 24);
    let mut s = arm_scene_with(w, h, 2, 3, false);
    let rig = arm_rig();
    let d_img = Weighted::new(w, h).eval(&vec![0.0; w * h * 3]).1;
    let items = poses(&s, 5);
    let mut gi = GpuInterior::new(c, &s, 3);
    let all = gpu_items(&mut gi, &mut s, &rig, &items, &d_img, 5);
    for b in [0, 4] {
        let (phi, cam) = &items[b];
        rig.pose(&mut s, phi);
        s.set_camera(cam.0, cam.1, cam.2, cam.3, cam.4);
        let tan = Tangents::rig(&s, &rig, phi);
        gi.push(&s, &tan, pose::item_seed(5, b), &d_img);
        let one = gi.run(&s, &THETA);
        assert_eq!(one[0], all[b], "item {b}");
    }
}

/// The camera's tangents (seven parameters) through the same kernel.
#[test]
fn camera_tangents_match_the_cpu() {
    let Some(c) = ctx() else { return };
    let (w, h) = (40, 30);
    let mut s = arm_scene(w, h, 2, 3);
    arm_rig().pose(&mut s, &PHI);
    let cam = vis::CameraRig::new(&s);
    let cp = [0.03, -0.02, 0.01, 0.01, -0.015, 0.02, 0.01];
    cam.pose(&mut s, &cp);
    let tan = Tangents::camera(&s, &cam, &cp);
    let d_img = Weighted::new(w, h).eval(&vec![0.0; w * h * 3]).1;
    let mut gi = GpuInterior::new(c, &s, 7);
    gi.push(&s, &tan, 3, &d_img);
    let g = gi.run(&s, &THETA).remove(0);
    let r = interior::interior(&s, &tan, &THETA, 3, &d_img);
    let norm = r.iter().map(|x| x * x).sum::<f64>().sqrt();
    let err = g.iter().zip(&r).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt() / norm;
    eprintln!("camera: device {g:+.5?}\n        cpu    {r:+.5?} rel {err:.2e}");
    assert!(err < 1e-2, "{err}");
}

/// Timing: B items at kosm's frame (48 × 36, 4 spp, depth 2), device batch
/// vs the CPU loop.
#[test]
#[ignore]
fn batch_timing() {
    let Some(c) = ctx() else { return };
    let (w, h) = (48, 36);
    let mut s = arm_scene(w, h, 4, 2);
    let rig = arm_rig();
    let d_img = Weighted::new(w, h).eval(&vec![0.0; w * h * 3]).1;
    let mut gi = GpuInterior::new(c, &s, 3);
    for nb in [1usize, 8, 64] {
        let items = poses(&s, nb);
        let _ = gpu_items(&mut gi, &mut s, &rig, &items, &d_img, 1);
        gi.timing.0 = Default::default();
        let t0 = std::time::Instant::now();
        let reps = 3;
        for _ in 0..reps {
            let _ = gpu_items(&mut gi, &mut s, &rig, &items, &d_img, 1);
        }
        let tg = t0.elapsed() / reps;
        eprintln!("  last batch: staging {:?}, run {:?}", gi.timing.0 / reps, gi.timing.1);
        gi.timing.0 = Default::default();
        let t0 = std::time::Instant::now();
        let _ = cpu_items(&mut s, &rig, &items[..nb.min(4)], &d_img, 1);
        let tc = t0.elapsed() / nb.min(4) as u32;
        eprintln!("B {nb}: device {:.2} ms/item ({tg:?} per batch), cpu {:.1} ms/item", tg.as_secs_f64() * 1e3 / nb as f64, tc.as_secs_f64() * 1e3);
    }
}
