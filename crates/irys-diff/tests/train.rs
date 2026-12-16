//! The training batch's depth path (docs/design.md, "Training batch"): no
//! path tracer, so it runs where the look kernel does not build (NVIDIA
//! Vulkan).
//!
//! - `set_instances` (O(N) emitter check) with an emitter among many
//!   placements: identical AOVs to a scene built from scratch, a moved
//!   emitter refused;
//! - `read_dist_into` bit-identical to `read`;
//! - many envs' cameras in one batch bit-identical to one by one.
//!
//! Skips without a device or without ray queries.
#![cfg(all(feature = "gpu", feature = "assets"))]

use irys_diff::look::openpbr::OpenPbr;
use irys_diff::look::pinhole::Pinhole;
use irys_diff::look::scene::{Camera, Instance, LookScene, Material, Mesh, mask};
use irys_diff::look::scene_gpu::GpuLook;
use irys_diff::look::sensor::{Sensor, aov};

fn gpu() -> Option<&'static irys_gpu::GpuContext> {
    let c = irys_diff::gpu::context().ok()?;
    c.device.features().contains(irys_gpu::wgpu::Features::EXPERIMENTAL_RAY_QUERY).then_some(c)
}

fn quad(material: usize) -> Mesh {
    Mesh {
        positions: vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs: vec![[0.0; 2]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        material,
    }
}

fn at(mesh: usize, x: f32, y: f32, z: f32, s: f32) -> Instance {
    Instance { mesh, xf: [[s, 0.0, 0.0, x], [0.0, s, 0.0, y], [0.0, 0.0, s, z]], mask: mask::GEOMETRY }
}

/// `envs` envs 10 m apart: a floor and a light (static), then `movers`
/// quads per env at phase `t`.
fn placements(envs: usize, movers: usize, t: f32) -> Vec<Instance> {
    let mut v = Vec::new();
    for e in 0..envs {
        let ox = 10.0 * e as f32;
        v.push(at(0, ox, 0.0, 0.0, 4.0));
        v.push(Instance { mask: mask::GEOMETRY | mask::LIGHT, ..at(1, ox, 0.0, 3.0, 0.5) });
    }
    for e in 0..envs {
        let ox = 10.0 * e as f32;
        for k in 0..movers {
            let a = t + 0.9 * k as f32 + 0.3 * e as f32;
            v.push(at(0, ox + 1.2 * a.cos(), 1.2 * a.sin(), 0.2 + 0.1 * k as f32, 0.3));
        }
    }
    v
}

fn scene(inst: Vec<Instance>, size: (usize, usize)) -> LookScene {
    let mats = vec![Material::new("grey", OpenPbr::default()), Material::emitter("light", [5.0; 3])];
    let mut s = LookScene::spheres(mats.clone(), 0.0, size);
    s.meshes = vec![quad(0), quad(1)];
    s.materials = mats;
    s.env = None;
    s.sun = None;
    s.instances = inst;
    s
}

fn cams(envs: usize, size: (usize, usize)) -> Vec<Camera> {
    let k = Pinhole::from_camera_info(&format!(
        r#"{{"width": {}, "height": {}, "k": [30, 0, {}, 0, 30, {}, 0, 0, 1], "d": [0,0,0,0,0]}}"#,
        size.0,
        size.1,
        (size.0 as f64 - 1.0) / 2.0,
        (size.1 as f64 - 1.0) / 2.0
    ))
    .unwrap();
    // looking straight down from 4 m, two eyes per env
    let rot = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    (0..envs).flat_map(|e| [-0.03, 0.03].map(|s| k.at(rot, [10.0 * e as f64 + s, 0.0, 4.0]).camera())).collect()
}

#[test]
fn many_envs_set_instances_matches_a_fresh_build() {
    let Some(ctx) = gpu() else { return };
    let (envs, movers, size) = (24, 12, (24, 20));
    let mut g = GpuLook::new(ctx, &scene(placements(envs, movers, 0.0), size)).unwrap();
    let moved = placements(envs, movers, 0.7);
    let fresh = GpuLook::new(ctx, &scene(moved.clone(), size)).unwrap();
    let c = cams(envs, size);
    let all = aov::DIST | aov::INST | aov::NORMAL;
    let before = Sensor::new(&g, size, c.len()).render(&c, aov::DIST).dist;
    g.set_instances(&moved).unwrap();
    let a = Sensor::new(&g, size, c.len()).render(&c, all);
    let b = Sensor::new(&fresh, size, c.len()).render(&c, all);
    assert_eq!(a.dist, b.dist);
    assert_eq!(a.inst, b.inst);
    assert_eq!(a.normal, b.normal);
    assert_ne!(a.dist, before);
    // a light may not move
    let mut bad = moved.clone();
    bad[1].xf[0][3] += 0.1;
    assert!(g.set_instances(&bad).is_err());
}

#[test]
fn read_dist_into_and_batches_are_exact() {
    let Some(ctx) = gpu() else { return };
    let (envs, size) = (16, (24, 20));
    let g = GpuLook::new(ctx, &scene(placements(envs, 6, 0.3), size)).unwrap();
    let c = cams(envs, size);
    let mut sen = Sensor::new(&g, size, c.len());
    let whole = sen.render(&c, aov::DIST).dist.unwrap();
    let mut into = vec![0f32; whole.len()];
    sen.trace(&c, aov::DIST);
    sen.read_dist_into(&mut into);
    assert_eq!(whole.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), into.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let px = size.0 * size.1;
    let mut one = Sensor::new(&g, size, 1);
    for (i, cam) in c.iter().enumerate() {
        let d = one.render(std::slice::from_ref(cam), aov::DIST).dist.unwrap();
        assert_eq!(d, whole[i * px..(i + 1) * px], "camera {i}");
    }
    // something was hit in every env
    assert!(whole.chunks(px).all(|d| d.iter().any(|x| x.is_finite())));
}
