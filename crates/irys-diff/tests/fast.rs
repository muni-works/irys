//! The fast training RGB (`look::fast`): fovea, half-resolution shading with
//! a full-resolution G-buffer, temporal reprojection, à-trous, adaptation.
//!
//! - with every trick off it is `render_cameras` (colour divided out and
//!   multiplied back: the same numbers);
//! - temporal integration on a static scene converges toward the reference;
//! - the full path is much closer to a converged frame than raw 1 spp and
//!   keeps the mean;
//! - the adaptation scales each camera's mean log luminance to the key.
//!
//! Skips without a device or without ray queries.
#![cfg(all(feature = "gpu", feature = "assets"))]

use irys_diff::look::fast::{FastOpts, FastRgb};
use irys_diff::look::openpbr::OpenPbr;
use irys_diff::look::pinhole::Pinhole;
use irys_diff::look::scene::{Camera, Instance, LookScene, Material, Mesh, mask};
use irys_diff::look::scene_gpu::{GpuLook, Opts};

fn gpu() -> Option<&'static irys_gpu::GpuContext> {
    let c = irys_diff::gpu::context().ok()?;
    c.device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("device error: {e}")));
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

const SIZE: (usize, usize) = (64, 48);

/// `envs` envs 10 m apart: a grey floor, a light, and coloured tiles.
pub fn scene(envs: usize) -> LookScene {
    let mut red = OpenPbr::default();
    red.base_color = [0.8, 0.15, 0.1];
    let mut green = OpenPbr::default();
    green.base_color = [0.1, 0.6, 0.2];
    let mut light = Material::emitter("light", [5.0; 3]);
    light.emit_both = true;
    let mats = vec![Material::new("grey", OpenPbr::default()), light, Material::new("red", red), Material::new("green", green)];
    let mut s = LookScene::spheres(mats.clone(), 0.0, SIZE);
    s.meshes = vec![quad(0), quad(1), quad(2), quad(3)];
    s.materials = mats;
    s.env = None;
    s.sun = None;
    let mut v = Vec::new();
    for e in 0..envs {
        let ox = 10.0 * e as f32;
        v.push(at(0, ox, 0.0, 0.0, 6.0));
        v.push(Instance { mask: mask::GEOMETRY | mask::LIGHT, ..at(1, ox + 0.9, 0.5, 2.5, 0.6) });
    }
    for e in 0..envs {
        let ox = 10.0 * e as f32;
        for k in 0..6 {
            let a = 0.9 * k as f32 + 0.3 * e as f32;
            v.push(at(2 + k % 2, ox + 1.1 * a.cos(), 0.9 * a.sin(), 0.3 + 0.15 * k as f32, 0.5));
        }
    }
    s.instances = v;
    s
}

fn cams(envs: usize) -> Vec<Camera> {
    let k = Pinhole::from_camera_info(&format!(
        r#"{{"width": {}, "height": {}, "k": [40, 0, {}, 0, 40, {}, 0, 0, 1], "d": [0,0,0,0,0]}}"#,
        SIZE.0,
        SIZE.1,
        (SIZE.0 as f64 - 1.0) / 2.0,
        (SIZE.1 as f64 - 1.0) / 2.0
    ))
    .unwrap();
    let rot = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    (0..envs).flat_map(|e| [-0.03, 0.03].map(|s| k.at(rot, [10.0 * e as f64 + s, 0.0, 4.0]).camera())).collect()
}

/// Pixels (per camera, row-major) away from the light: not within a pixel
/// of one the reference sees brighter than 1. The fast path puts directly
/// seen emitters back exactly per pixel; its edges are not what is measured.
fn away(r: &[f32]) -> Vec<bool> {
    let (w, h) = SIZE;
    let bright: Vec<bool> = r.chunks(3).map(|p| p[0] + p[1] + p[2] > 3.0).collect();
    (0..bright.len())
        .map(|i| {
            let (c, p) = (i / (w * h), i % (w * h));
            let (x, y) = ((p % w) as i64, (p / w) as i64);
            !(-1..=1).any(|dy| {
                (-1..=1).any(|dx| {
                    let (qx, qy) = (x + dx, y + dy);
                    qx >= 0 && qy >= 0 && qx < w as i64 && qy < h as i64 && bright[c * w * h + (qy as usize) * w + qx as usize]
                })
            })
        })
        .collect()
}

fn relmse(a: &[f32], r: &[f32]) -> f64 {
    let m = away(r);
    let (mut s, mut n) = (0.0, 0usize);
    for (i, ok) in m.iter().enumerate() {
        if *ok {
            for k in 0..3 {
                let (a, r) = (a[3 * i + k] as f64, r[3 * i + k] as f64);
                s += (a - r).powi(2) / (r * r + 1e-2);
                n += 1;
            }
        }
    }
    s / n as f64
}

fn mean(a: &[f32]) -> f64 {
    a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64
}

fn off(trace: Opts) -> FastOpts {
    FastOpts { trace, half: false, fovea: None, temporal: false, alpha_min: 0.1, atrous: 0, exposure: None }
}

#[test]
fn all_off_is_render_cameras() {
    let Some(ctx) = gpu() else { return };
    let g = GpuLook::new(ctx, &scene(3)).unwrap();
    let c = cams(3);
    let o = Opts { spp: 4, max_bounces: 3, regen: 4, ..Opts::default() };
    let a = FastRgb::new(&g, c.len(), off(o)).render(&g, &c);
    let b = g.render_cameras(&c, &o);
    assert_eq!(a.len(), b.len());
    let m = away(&b);
    let worst = a.chunks(3).zip(b.chunks(3)).zip(&m).filter(|(_, ok)| **ok).flat_map(|((a, b), _)| (0..3).map(move |k| (a[k] - b[k]).abs() / (b[k].abs() + 1e-6))).fold(0.0f32, f32::max);
    println!("all off vs render_cameras: worst relative difference {worst:.2e} (away from the light)");
    assert!(worst < 1e-4, "{worst}");
}

#[test]
fn temporal_integration_converges_on_a_static_scene() {
    let Some(ctx) = gpu() else { return };
    let g = GpuLook::new(ctx, &scene(2)).unwrap();
    let c = cams(2);
    let r = g.render_cameras(&c, &Opts { spp: 1024, max_bounces: 3, regen: 16, ..Opts::default() });
    let o = Opts { spp: 1, max_bounces: 3, regen: 1, ..Opts::default() };
    let mut f = FastRgb::new(&g, c.len(), FastOpts { temporal: true, ..off(o) });
    let mut e = Vec::new();
    for _ in 0..16 {
        e.push(relmse(&f.render(&g, &c), &r));
    }
    println!("temporal relMSE: frame 1 {:.4}, 4 {:.4}, 16 {:.4}", e[0], e[3], e[15]);
    assert!(e[15] < 0.25 * e[0], "{e:?}");
}

#[test]
fn fast_beats_raw_and_keeps_the_mean() {
    let Some(ctx) = gpu() else { return };
    let g = GpuLook::new(ctx, &scene(2)).unwrap();
    let c = cams(2);
    let r = g.render_cameras(&c, &Opts { spp: 1024, max_bounces: 3, regen: 16, ..Opts::default() });
    let raw = g.render_cameras(&c, &Opts { spp: 1, max_bounces: 3, regen: 1, ..Opts::default() });
    let o = FastOpts { exposure: None, trace: Opts { spp: 2, max_bounces: 3, regen: 2, ..Opts::default() }, ..FastOpts::default() };
    let mut f = FastRgb::new(&g, c.len(), o);
    let first = f.render(&g, &c);
    let mut last = first.clone();
    for _ in 0..11 {
        last = f.render(&g, &c);
    }
    let (er, e1, e12) = (relmse(&raw, &r), relmse(&first, &r), relmse(&last, &r));
    println!(
        "relMSE vs 1024 spp: raw 1 spp {er:.4} | fast frame 1 {e1:.4} | fast frame 12 {e12:.4} | mean ref {:.4} raw {:.4} fast {:.4}",
        mean(&r),
        mean(&raw),
        mean(&last)
    );
    // the filters weigh neighbours by distance from the tangent plane, which
    // cleans grazing walls in the training room and costs this flat,
    // top-down scene a little shading blur
    assert!(e1 < 0.6 * er, "first frame {e1} vs raw {er}");
    // half resolution and the spatial filter leave a small bias that a
    // static scene's history would otherwise converge past (ablation_by_frame)
    assert!(e12 < 0.45 * er, "frame 12 {e12} vs raw {er}");
    assert!((mean(&last) / mean(&r) - 1.0).abs() < 0.05);
}

#[test]
fn adaptation_evens_out_a_tenfold_light() {
    let Some(ctx) = gpu() else { return };
    let c = cams(2);
    let o = FastOpts { exposure: Some((0.18, 1.0)), ..FastOpts::default() };
    let means: Vec<f64> = [5.0, 50.0]
        .iter()
        .map(|&l| {
            let mut s = scene(2);
            s.materials[1] = Material { emit_both: true, ..Material::emitter("light", [l; 3]) };
            let g = GpuLook::new(ctx, &s).unwrap();
            let img = FastRgb::new(&g, c.len(), o).render(&g, &c);
            let mut l: Vec<f32> = img.chunks(3).map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).collect();
            l.sort_by(f32::total_cmp);
            l[l.len() / 2] as f64
        })
        .collect();
    println!("adapted median luminance, light 5 vs 50: {:.4} vs {:.4}", means[0], means[1]);
    assert!((means[1] / means[0] - 1.0).abs() < 0.15, "{means:?}");
}



#[test]
#[ignore]
fn ablation_by_frame() {
    let Some(ctx) = gpu() else { return };
    let g = GpuLook::new(ctx, &scene(2)).unwrap();
    let c = cams(2);
    let r = g.render_cameras(&c, &Opts { spp: 1024, max_bounces: 3, regen: 16, ..Opts::default() });
    let o = Opts { spp: 2, max_bounces: 3, regen: 2, ..Opts::default() };
    let t = FastOpts { temporal: true, ..off(o) };
    for (name, fo) in [
        ("temporal", t),
        ("+atrous3", FastOpts { atrous: 3, ..t }),
        ("+half", FastOpts { half: true, ..t }),
        ("+fovea", FastOpts { fovea: Some((1, 0.6)), ..t }),
        ("default", FastOpts { exposure: None, trace: o, ..FastOpts::default() }),
    ] {
        let mut f = FastRgb::new(&g, c.len(), fo);
        let e: Vec<f64> = (0..12).map(|_| relmse(&f.render(&g, &c), &r)).collect();
        println!("{name:10} frame 1 {:.4} frame 4 {:.4} frame 12 {:.4}", e[0], e[3], e[11]);
    }
}

#[test]
fn rgba8_is_render_encoded_with_the_sensors_distance() {
    use irys_diff::look::sensor::{Sensor, aov};
    let Some(ctx) = gpu() else { return };
    let g = GpuLook::new(ctx, &scene(3)).unwrap();
    let c = cams(3);
    let o = FastOpts { exposure: None, ..FastOpts::default() };
    let f32s = FastRgb::new(&g, c.len(), o).render(&g, &c);
    let (w, h) = g.size();
    let mut rgba = vec![0u8; c.len() * w * h * 4];
    let mut dist = vec![0f32; c.len() * w * h];
    FastRgb::new(&g, c.len(), o).render_rgba8(&g, &c, &mut rgba, &mut dist);
    let enc = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        255.0 * if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
    };
    let worst = f32s.chunks(3).zip(rgba.chunks(4)).flat_map(|(a, b)| (0..3).map(move |k| (enc(a[k]) - b[k] as f32).abs()).chain([(255.0 - b[3] as f32).abs()])).fold(0.0f32, f32::max);
    println!("rgba8 vs sRGB(render): worst {worst:.2} LSB");
    assert!(worst <= 1.0, "{worst}");
    let d = Sensor::new(&g, (w, h), c.len()).render(&c, aov::DIST).dist.unwrap();
    assert_eq!(d, dist, "the distance is the sensor's");
}

/// Two frames in flight (`begin_rgba8` / `end_rgba8`), the scene moving
/// between them, give the synchronous path's frames bit for bit.
#[test]
fn begin_end_in_flight_is_render_rgba8() {
    let Some(ctx) = gpu() else { return };
    let base = scene(3);
    let mut g = GpuLook::new(ctx, &base).unwrap();
    let c = cams(3);
    let moved = |t: f32| -> Vec<Instance> {
        base.instances.iter().enumerate().map(|(i, x)| {
            let mut x = x.clone();
            if i >= 6 && i % 2 == 0 {
                x.xf[0][3] += 0.2 * t;
                x.xf[1][3] += 0.1 * t;
            }
            x
        }).collect()
    };
    let (w, h) = g.size();
    let px = c.len() * w * h;
    let o = FastOpts { exposure: None, ..FastOpts::default() };
    let frames = 4;
    let mut sync = FastRgb::new(&g, c.len(), o);
    let mut want = Vec::new();
    for t in 0..frames {
        g.set_instances(&moved(t as f32)).unwrap();
        let (mut a, mut d) = (vec![0u8; px * 4], vec![0f32; px]);
        sync.render_rgba8(&g, &c, &mut a, &mut d);
        want.push((a, d));
    }
    let mut asy = FastRgb::new(&g, c.len(), o);
    let mut got = Vec::new();
    let mut end = |f: &mut FastRgb, g: &GpuLook, got: &mut Vec<(Vec<u8>, Vec<f32>)>| {
        let (mut a, mut d) = (vec![0u8; px * 4], vec![0f32; px]);
        f.end_rgba8(g, &mut a, &mut d);
        got.push((a, d));
    };
    for t in 0..frames {
        g.set_instances(&moved(t as f32)).unwrap();
        asy.begin_rgba8(&g, &c);
        if t > 0 {
            end(&mut asy, &g, &mut got);
        }
    }
    end(&mut asy, &g, &mut got);
    assert_eq!(got.len(), frames);
    assert!(want[0].0 != want[frames - 1].0, "the scene moved");
    for (t, (a, b)) in want.iter().zip(&got).enumerate() {
        assert!(a.0 == b.0, "frame {t}: colour differs");
        assert!(a.1 == b.1, "frame {t}: distance differs");
    }
}

/// `render_device` leaves on the device, in `device_frame`, exactly the
/// bytes `render_rgba8` returns: colour words, then distances, frame by
/// frame with the scene moving.
#[test]
fn device_frame_is_render_rgba8() {
    use irys_gpu::wgpu;
    let Some(ctx) = gpu() else { return };
    let base = scene(3);
    let mut g = GpuLook::new(ctx, &base).unwrap();
    let c = cams(3);
    let moved = |t: f32| -> Vec<Instance> {
        base.instances.iter().enumerate().map(|(i, x)| {
            let mut x = x.clone();
            if i >= 6 && i % 2 == 0 {
                x.xf[0][3] += 0.2 * t;
            }
            x
        }).collect()
    };
    let (w, h) = g.size();
    let px = c.len() * w * h;
    let o = FastOpts { exposure: None, ..FastOpts::default() };
    let mut sync = FastRgb::new(&g, c.len(), o);
    let mut dev = FastRgb::new(&g, c.len(), o);
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (px * 8) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    for t in 0..3 {
        g.set_instances(&moved(t as f32)).unwrap();
        let (mut a, mut d) = (vec![0u8; px * 4], vec![0f32; px]);
        sync.render_rgba8(&g, &c, &mut a, &mut d);
        dev.render_device(&g, &c);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(dev.device_frame(), 0, &read, 0, (px * 8) as u64);
        ctx.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        {
            let m = read.slice(..).get_mapped_range().unwrap();
            assert!(m[..px * 4] == a[..], "frame {t}: colour differs");
            let dd: &[f32] = bytemuck::cast_slice(&m[px * 4..]);
            assert!(dd.iter().zip(&d).all(|(x, y)| x.to_bits() == y.to_bits()), "frame {t}: distance differs");
        }
        read.unmap();
    }
}
