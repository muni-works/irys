//! Training-shaped benchmark: many small stereo + depth observations from
//! thousands of envs sharing one scene, each env its own placement in one
//! TLAS (40 m apart) with its own robot pose, every step.
//!
//! An **env-frame** is one env's observation for one step: a stereo pair,
//! each eye's depth (f32 distance along the ray) and, unless `--rgb 0`, each
//! eye's linear RGB. A step is
//! `set_instances` (every env's robot moved) + the depth pass + the RGB
//! pass + readback of all of it to the host.
//!
//! ```text
//! cargo run --release -p irys-diff --features gpu,assets --example train_bench -- \
//!     [--envs 64,512,4096] [--size 160x120] [--spp 1] [--bounces 2] [--steps 5] \
//!     [--chunk 256] [--quality 1] [--ref-spp 1024] [--batched 1] [--rgb 0]
//!     [--rgb-video DIR --tiles 4 --frames 120] [--fast 1]
//! ```

use std::collections::HashMap;
use std::time::Instant;

use irys_diff::look::openpbr::OpenPbr;
use irys_diff::look::fast::{FastOpts, FastRgb};
use irys_diff::look::pinhole::Pinhole;
use irys_diff::look::scene::{Camera, Instance, LookScene, Material, Mesh, mask};
use irys_diff::look::scene_gpu::{GpuLook, Opts};
use irys_diff::look::sensor::{Sensor, aov};

/// Robot links per env.
pub const LINKS: usize = 20;
/// Env spacing, metres.
const SPACING: f32 = 40.0;

fn quad(material: usize) -> Mesh {
    Mesh {
        positions: vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs: vec![[0.0; 2]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        material,
    }
}

/// A unit cube centred at the origin, flat-shaded.
fn cube(material: usize) -> Mesh {
    let mut m = Mesh { material, ..Mesh::default() };
    for (n, u, v) in [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ] {
        let b = m.positions.len() as u32;
        for (a, c) in [(-0.5f32, -0.5f32), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            m.positions.push(std::array::from_fn(|k| 0.5 * n[k] + a * u[k] + c * v[k]));
            m.normals.push(n);
            m.uvs.push([0.0; 2]);
        }
        m.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    m
}

fn sphere(material: usize) -> Mesh {
    let (lat, lon) = (12u32, 24u32);
    let mut m = Mesh { material, ..Mesh::default() };
    for i in 0..=lat {
        let th = std::f64::consts::PI * i as f64 / lat as f64;
        for j in 0..=lon {
            let ph = std::f64::consts::TAU * j as f64 / lon as f64;
            let d = [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()].map(|x| x as f32);
            m.positions.push(d);
            m.normals.push(d);
            m.uvs.push([0.0; 2]);
        }
    }
    for i in 0..lat {
        for j in 0..lon {
            let a = i * (lon + 1) + j;
            m.indices.extend([a, a + lon + 1, a + 1, a + 1, a + lon + 1, a + lon + 2]);
        }
    }
    m
}

/// Meshes: 0 quad (walls, grey), 1 quad (floor, warm), 2 quad (light), 3 cube
/// (furniture), 4 cube (robot, orange), 5 sphere (robot joints, blue).
fn meshes() -> (Vec<Mesh>, Vec<Material>) {
    let pbr = |c: [f64; 3], r: f64| OpenPbr { base_color: c, specular_roughness: r, ..OpenPbr::default() };
    let mats = vec![
        Material::new("wall", pbr([0.7, 0.7, 0.68], 0.6)),
        Material::new("floor", pbr([0.45, 0.32, 0.2], 0.35)),
        Material::emitter("light", [12.0, 11.5, 10.5]),
        Material::new("furniture", pbr([0.25, 0.4, 0.3], 0.5)),
        Material::new("robot", pbr([0.85, 0.4, 0.1], 0.3)),
        Material::new("joint", pbr([0.15, 0.2, 0.6], 0.2)),
    ];
    (vec![quad(0), quad(1), quad(2), cube(3), cube(4), sphere(5)], mats)
}

type Xf = [[f32; 4]; 3];

/// Scale + rotate about z by `a` + translate.
fn xf(s: [f32; 3], a: f32, t: [f32; 3]) -> Xf {
    let (c, si) = (a.cos(), a.sin());
    [[c * s[0], -si * s[1], 0.0, t[0]], [si * s[0], c * s[1], 0.0, t[1]], [0.0, 0.0, s[2], t[2]]]
}

/// A face of a 6 × 6 × 3 m room: the quad (in its xy plane, +z normal)
/// rotated so its normal is `n`, centred at `c`.
fn face(sx: f32, sy: f32, n: [f32; 3], c: [f32; 3]) -> Xf {
    // columns: u, v, n
    let (u, v) = match n {
        [0.0, 0.0, _] => ([1.0, 0.0, 0.0], [0.0, n[2], 0.0]),
        [_, 0.0, 0.0] => ([0.0, n[0], 0.0], [0.0, 0.0, 1.0]),
        _ => ([-n[1], 0.0, 0.0], [0.0, 0.0, 1.0]),
    };
    std::array::from_fn(|r| [u[r] * sx, v[r] * sy, n[r], c[r]])
}

fn origin(e: usize, side: usize) -> [f32; 2] {
    [SPACING * (e % side) as f32, SPACING * (e / side) as f32]
}

/// The static part of env `e` (room, light, furniture): 10 placements.
fn room(e: usize, side: usize) -> Vec<Instance> {
    let [ox, oy] = origin(e, side);
    let g = mask::GEOMETRY;
    let mut v = vec![
        Instance { mesh: 1, xf: face(6.0, 6.0, [0.0, 0.0, 1.0], [ox, oy, 0.0]), mask: g },
        Instance { mesh: 0, xf: face(6.0, 6.0, [0.0, 0.0, -1.0], [ox, oy, 3.0]), mask: g },
        Instance { mesh: 0, xf: face(6.0, 3.0, [1.0, 0.0, 0.0], [ox - 3.0, oy, 1.5]), mask: g },
        Instance { mesh: 0, xf: face(6.0, 3.0, [-1.0, 0.0, 0.0], [ox + 3.0, oy, 1.5]), mask: g },
        Instance { mesh: 0, xf: face(6.0, 3.0, [0.0, 1.0, 0.0], [ox, oy - 3.0, 1.5]), mask: g },
        Instance { mesh: 0, xf: face(6.0, 3.0, [0.0, -1.0, 0.0], [ox, oy + 3.0, 1.5]), mask: g },
        Instance { mesh: 2, xf: face(1.2, 1.2, [0.0, 0.0, -1.0], [ox, oy, 2.98]), mask: g | mask::LIGHT },
    ];
    for (k, (p, s)) in [([1.8f32, 1.5f32], [1.0f32, 0.6, 0.75]), ([-2.0, -1.0], [0.6, 1.4, 1.1]), ([1.5, -2.2], [0.5, 0.5, 0.5])]
        .into_iter()
        .enumerate()
    {
        v.push(Instance { mesh: 3, xf: xf(s, 0.3 * k as f32, [ox + p[0], oy + p[1], s[2] / 2.0]), mask: g });
    }
    v
}

/// Env `e`'s robot at time `t`: a two-arm torso of `LINKS` links that walks
/// a circle, swings its arms, its phase its own.
fn robot(e: usize, side: usize, t: f32) -> Vec<Instance> {
    let [ox, oy] = origin(e, side);
    let ph = e as f32 * 0.37 + t;
    let (bx, by) = (ox + 0.8 * ph.cos(), oy + 0.8 * ph.sin());
    let yaw = ph + std::f32::consts::FRAC_PI_2;
    let g = mask::GEOMETRY;
    let mut v = Vec::with_capacity(LINKS);
    let at = |dx: f32, dy: f32, z: f32| [bx + dx * yaw.cos() - dy * yaw.sin(), by + dx * yaw.sin() + dy * yaw.cos(), z];
    v.push(Instance { mesh: 4, xf: xf([0.3, 0.4, 0.5], yaw, at(0.0, 0.0, 0.95)), mask: g });
    v.push(Instance { mesh: 5, xf: xf([0.12; 3], yaw, at(0.0, 0.0, 1.35)), mask: g });
    for leg in [-1.0f32, 1.0] {
        let sw = 0.3 * (3.0 * ph + leg).sin();
        for k in 0..3 {
            let z = 0.6 - 0.2 * k as f32;
            v.push(Instance { mesh: 4, xf: xf([0.1, 0.1, 0.18], yaw, at(sw * k as f32 * 0.3, leg * 0.1, z)), mask: g });
        }
        v.push(Instance { mesh: 5, xf: xf([0.06; 3], yaw, at(0.0, leg * 0.1, 0.7)), mask: g });
    }
    for arm in [-1.0f32, 1.0] {
        let sw = 0.6 * (3.0 * ph - arm).sin();
        for k in 0..3 {
            let r = 0.12 * (k + 1) as f32;
            v.push(Instance {
                mesh: 4,
                xf: xf([0.08, 0.08, 0.12], yaw, at(r * sw.sin(), arm * 0.25, 1.15 - r * sw.cos())),
                mask: g,
            });
        }
        v.push(Instance { mesh: 5, xf: xf([0.05; 3], yaw, at(0.0, arm * 0.25, 1.15)), mask: g });
    }
    while v.len() < LINKS {
        v.push(Instance { mesh: 5, xf: xf([0.03; 3], yaw, at(0.16, 0.0, 1.3 + 0.01 * v.len() as f32)), mask: g });
    }
    v.truncate(LINKS);
    v
}

/// Static placements first (emitters among them must never move), then every
/// robot.
fn placements(n: usize, t: f32) -> Vec<Instance> {
    let side = (n as f64).sqrt().ceil() as usize;
    let mut v: Vec<Instance> = (0..n).flat_map(|e| room(e, side)).collect();
    v.extend((0..n).flat_map(|e| robot(e, side, t)));
    v
}

/// Stereo head cameras for env `e` at `t`: fixed in the room, looking at
/// the robot's walk, 6 cm baseline.
fn cameras(k: &Pinhole, n: usize, t: f32) -> Vec<Camera> {
    let side = (n as f64).sqrt().ceil() as usize;
    let mut cams = Vec::with_capacity(2 * n);
    for e in 0..n {
        let [ox, oy] = origin(e, side);
        // a slow pan, so the view changes per step too
        let a = 0.2 * (t + e as f32 * 0.11).sin() as f64 + std::f64::consts::PI * 0.25;
        let f = [a.cos(), a.sin(), -0.25];
        let fl = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        let f = f.map(|x| x / fl);
        let x = [f[1], -f[0], 0.0];
        let xl = (x[0] * x[0] + x[1] * x[1]).sqrt();
        let x = x.map(|v| v / xl);
        let y = [f[1] * x[2] - f[2] * x[1], f[2] * x[0] - f[0] * x[2], f[0] * x[1] - f[1] * x[0]];
        let rot = [[x[0], y[0], f[0]], [x[1], y[1], f[1]], [x[2], y[2], f[2]]];
        let c = [ox as f64 - 2.4, oy as f64 - 2.4, 1.6];
        for s in [-0.03, 0.03] {
            cams.push(k.at(rot, [c[0] + s * x[0], c[1] + s * x[1], c[2]]).camera());
        }
    }
    cams
}

fn intrinsics(w: usize, h: usize) -> Pinhole {
    // ~ 90° horizontal
    let f = w as f64 / 2.0;
    Pinhole::from_camera_info(&format!(
        r#"{{"width": {w}, "height": {h}, "k": [{f}, 0, {}, 0, {f}, {}, 0, 0, 1], "d": [0,0,0,0,0]}}"#,
        (w as f64 - 1.0) / 2.0,
        (h as f64 - 1.0) / 2.0
    ))
    .unwrap()
}

/// relMSE (Rousselle): mean of (x − r)² / (r² + 1e-2) over channels.
fn relmse(x: &[f32], r: &[f32]) -> f64 {
    x.iter().zip(r).map(|(&a, &b)| ((a - b) as f64).powi(2) / ((b as f64).powi(2) + 1e-2)).sum::<f64>() / x.len() as f64
}

struct Args(HashMap<String, String>);
impl Args {
    fn get(&self, k: &str, d: &str) -> String {
        self.0.get(k).cloned().unwrap_or_else(|| d.into())
    }
    fn num<T: std::str::FromStr>(&self, k: &str, d: T) -> T {
        self.0.get(k).map_or(d, |v| v.parse().ok().expect(k))
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let a = Args(argv.chunks(2).map(|c| (c[0].trim_start_matches("--").to_string(), c.get(1).cloned().unwrap_or_default())).collect());
    let envs: Vec<usize> = a.get("envs", "64,512,4096").split(',').map(|s| s.parse().unwrap()).collect();
    let sizes: Vec<(usize, usize)> = a
        .get("size", "160x120")
        .split(',')
        .map(|s| {
            let (w, h) = s.split_once('x').unwrap();
            (w.parse().unwrap(), h.parse().unwrap())
        })
        .collect();
    let spp: u32 = a.num("spp", 1);
    let bounces: u32 = a.num("bounces", 2);
    let steps: usize = a.num("steps", 5);
    let chunk: usize = a.num("chunk", 256);
    let quality: usize = a.num("quality", 1);
    let ref_spp: u32 = a.num("ref-spp", 1024);
    let batched: u32 = a.num("batched", 0);
    // --fast 1: RGB through look::fast (fovea, half-res shading, temporal,
    // à-trous, adaptation) instead of raw render_cameras
    let fast_on: u32 = a.num("fast", 0);
    // scene.wgsl's PF_* switches, for profiling the trace (0: normal)
    let prof_bits: u32 = a.num("prof", 0);
    // fast RGB read back as sRGB RGBA8 (the training loop's observation)
    // 2: pipelined, step N begun before step N-1 is read (two frames in flight)
    let rgba8_mode = a.num::<u32>("rgba8", 0);
    let rgba8 = rgba8_mode > 0;
    // --rgb 0: the depth pass only (the path tracer's pipeline is never built)
    let rgb: u32 = a.num("rgb", 1);
    let ctx = irys_diff::gpu::context().expect("gpu");
    // a device error (out of memory, validation) ends the run: wgpu only logs
    // them, and the timings that follow would time work that never ran
    ctx.device.on_uncaptured_error(std::sync::Arc::new(|e| panic!("device error: {e}")));
    let host = std::env::var("HOSTNAME").or_else(|_| std::fs::read_to_string("/etc/hostname")).unwrap_or_default();
    println!("# train_bench on {}: {:?}, {} spp, {} bounces, batched {batched}", host.trim(), { let i = ctx.device.adapter_info(); format!("{} {:?}", i.name, i.backend) }, spp, bounces);
    println!("env-frame = stereo depth (2 × w × h f32){}, read to the host", if rgb == 0 { "" } else { " + stereo RGB (2 × w × h × 3 f32)" });
    println!();
    println!("| size | envs | instances | set_instances ms | depth ms | rgb ms | step ms | env-frames/s | Mpix·spp/s |");
    println!("|---|---|---|---|---|---|---|---|---|");
    let (ms, mats) = meshes();
    for &(w, h) in &sizes {
        let k = intrinsics(w, h);
        for &n in &envs {
            let mut scene = LookScene::spheres(mats.clone(), 0.0, (w, h));
            scene.meshes = ms.clone();
            scene.materials = mats.clone();
            scene.env = None;
            scene.sun = None;
            scene.instances = placements(n, 0.0);
            let ni = scene.instances.len();
            let mut g = match GpuLook::new(ctx, &scene) {
                Some(g) => g,
                None => {
                    println!("| {w}×{h} | {n} | {ni} | build failed |");
                    continue;
                }
            };
            let o = Opts { spp, max_bounces: bounces, regen: spp.min(16), prof: prof_bits, ..Opts::default() };
            let ch = chunk.min(2 * n);
            // with --rgba8 the fast pass's own G-buffer gives the depth
            let packed = rgba8 && fast_on > 0 && rgb > 0;
            let mut sen = Sensor::new(&g, (w, h), if packed { 1 } else { ch });
            let fo = FastOpts { trace: o, ..FastOpts::default() };
            let mut fast_rgb = (fast_on > 0 && rgb > 0).then(|| FastRgb::new(&g, 2 * n, fo));
            let (mut ti, mut td, mut tr, mut ts) = (vec![], vec![], vec![], vec![]);
            let mut tsplit = (0.0f64, 0.0f64);
            let mut depth_buf = vec![0f32; 2 * n * w * h];
            let mut buf8 = vec![0u8; if rgba8 { 2 * n * w * h * 4 } else { 0 }];
            let mut consumer: Option<Consumer> = None;
            let mut consumed = [0u32; 4];
            let mut cams_last = Vec::new();
            for s in 0..steps + 1 {
                let t = 0.05 * s as f32;
                if s == 1 && let Some(f) = fast_rgb.as_mut() {
                    f.timing = [0.0; 3];
                }
                let t0 = Instant::now();
                g.set_instances(&placements(n, t)).unwrap();
                let t1 = Instant::now();
                let cams = cameras(&k, n, t);
                cams_last = cams.clone();
                let mut depth = 0usize;
                for c in cams.chunks(ch).filter(|_| !packed) {
                    let ta = Instant::now();
                    sen.trace(c, aov::DIST);
                    ctx.device.poll(irys_gpu::wgpu::PollType::wait_indefinitely()).unwrap();
                    let tb = Instant::now();
                    let o = &mut depth_buf[depth..depth + c.len() * w * h];
                    sen.read_dist_into(o);
                    depth += o.len();
                    if s > 0 {
                        tsplit.0 += (tb - ta).as_secs_f64();
                        tsplit.1 += tb.elapsed().as_secs_f64();
                    }
                }
                let t2 = Instant::now();
                let mut px = 0usize;
                if rgb == 0 {
                    px = 2 * n * w * h * 3;
                } else if let Some(f) = fast_rgb.as_mut() {
                    if rgba8_mode == 4 {
                        // T2d: the frame stays on the device; a consumer pass
                        // reads every word of it, 16 bytes come back
                        f.render_device(&g, &cams);
                        let cs = consumer.get_or_insert_with(|| Consumer::new(ctx, f.device_frame()));
                        consumed = cs.run(ctx);
                        px += 2 * n * w * h * 3;
                        depth = depth_buf.len();
                    } else if rgba8_mode >= 2 {
                        f.begin_rgba8(&g, &cams);
                        if s > 0 && rgba8_mode == 3 {
                            // in place: the consumer reads the mapped frame
                            // (a byte per 4 KB page here, touching all of it)
                            let x = f.end_rgba8_with(&g, |c, d| c.iter().step_by(4096).map(|&b| b as u64).sum::<u64>() + d.iter().step_by(1024).map(|&x| x.to_bits() as u64).sum::<u64>());
                            std::hint::black_box(x);
                        } else if s > 0 {
                            f.end_rgba8(&g, &mut buf8, &mut depth_buf);
                        }
                        px += buf8.len() / 4 * 3;
                        depth = depth_buf.len();
                    } else if rgba8 {
                        // depth comes back with the colour: no depth pass
                        f.render_rgba8(&g, &cams, &mut buf8, &mut depth_buf);
                        px += buf8.len() / 4 * 3;
                        depth = depth_buf.len();
                    } else {
                        px += f.render(&g, &cams).len();
                    }
                } else if batched == 0 {
                    for c in cams.chunks(4096) {
                        px += g.render_batch(c, &o, false).iter().map(|f| f.rgb.len()).sum::<usize>();
                    }
                } else {
                    px += g.render_cameras(&cams, &o).len();
                }
                let t3 = Instant::now();
                assert_eq!(depth, 2 * n * w * h);
                assert_eq!(px, 2 * n * w * h * 3);
                if s > 0 {
                    ti.push((t1 - t0).as_secs_f64());
                    td.push((t2 - t1).as_secs_f64());
                    tr.push((t3 - t2).as_secs_f64());
                    ts.push((t3 - t0).as_secs_f64());
                }
            }
            if rgba8_mode == 4 && let Some(f) = fast_rgb.as_mut() {
                // the consumer read the bytes of the frame (that they are
                // `render_rgba8`'s is tests/fast.rs::device_frame_is_render_rgba8)
                f.render_device(&g, &cams_last);
                let bytes = irys_diff::look::sensor::read_buffer(ctx, f.device_frame());
                let (a, d) = bytes.split_at(bytes.len() / 2);
                let d: Vec<f32> = d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let dev = consumer.as_ref().unwrap().run(ctx);
                let host = Consumer::host(a, &d);
                println!("|   T2d check: device checksum {:08x?}, host {:08x?}: {} |", dev, host, if dev == host { "equal" } else { "DIFFER" });
                assert_eq!(dev, host, "device-held frame differs from the read-back frame");
                std::hint::black_box(consumed);
            }
            if (2..4).contains(&rgba8_mode) && let Some(f) = fast_rgb.as_mut() {
                f.end_rgba8(&g, &mut buf8, &mut depth_buf);
            }
            if let Some(f) = &fast_rgb {
                let k = 1e3 / steps.max(1) as f64;
                println!("|   fast phases ms/step: record+submit {:.1}, device+map {:.1}, host copy {:.1} | chunk {} |", f.timing[0] * k, f.timing[1] * k, f.timing[2] * k, f.chunk_len());
            }
            let step = median(ts.clone());
            if let Some(dir) = a.0.get("video") {
                // the first 256 envs' left-eye depth, 16 × 16 tiles, one PGM per step
                std::fs::create_dir_all(dir).unwrap();
                let side = (n.min(256) as f64).sqrt() as usize;
                for f in 0..a.num("frames", 120usize) {
                    let t = 0.05 * f as f32;
                    g.set_instances(&placements(n, t)).unwrap();
                    let cams = cameras(&k, n, t);
                    let left: Vec<Camera> = cams.iter().step_by(2).take(side * side).copied().collect();
                    let d = sen.render(&left, aov::DIST).dist.unwrap();
                    let (tw, th) = (side * w, side * h);
                    let mut img = vec![0u8; tw * th];
                    for (c, dc) in d.chunks(w * h).enumerate() {
                        let (cx, cy) = ((c % side) * w, (c / side) * h);
                        for (p, &z) in dc.iter().enumerate() {
                            let v = if z.is_finite() { (255.0 * (1.0 - (z - 0.5) / 7.0)).clamp(0.0, 255.0) as u8 } else { 0 };
                            img[(cy + p / w) * tw + cx + p % w] = v;
                        }
                    }
                    let mut b = format!("P5\n{tw} {th}\n255\n").into_bytes();
                    b.extend(img);
                    std::fs::write(std::path::Path::new(dir).join(format!("{f:04}.pgm")), b).unwrap();
                }
            }
            if let Some(dir) = a.0.get("rgb-video") {
                // fast (`o`, batched) vs converged (`--ref-spp`, 7 bounces) for the
                // first side² envs' left eyes, tiled; one PPM per step, fast left
                std::fs::create_dir_all(dir).unwrap();
                let side: usize = a.num("tiles", 4usize).min((n as f64).sqrt() as usize);
                let rf = Opts { spp: ref_spp, max_bounces: 7, regen: 16, ..Opts::default() };
                let mut vid_fast = (fast_on > 0).then(|| FastRgb::new(&g, side * side, FastOpts { exposure: None, ..fo }));
                for f in 0..a.num("frames", 120usize) {
                    let t = 0.05 * f as f32;
                    g.set_instances(&placements(n, t)).unwrap();
                    let cams = cameras(&k, n, t);
                    let left: Vec<Camera> = cams.iter().step_by(2).take(side * side).copied().collect();
                    let fast = match vid_fast.as_mut() {
                        Some(f) => f.render(&g, &left),
                        None => g.render_cameras(&left, &o),
                    };
                    let conv = g.render_cameras(&left, &rf);
                    let (tw, th) = (2 * side * w + 8, side * h);
                    let mut img = vec![0f32; tw * th * 3];
                    for (half, src) in [(0usize, &fast), (1, &conv)] {
                        for (c, im) in src.chunks(w * h * 3).enumerate() {
                            let x0 = half * (side * w + 8) + (c % side) * w;
                            let y0 = (c / side) * h;
                            for p in 0..w * h {
                                let q = ((y0 + p / w) * tw + x0 + p % w) * 3;
                                img[q..q + 3].copy_from_slice(&im[p * 3..p * 3 + 3]);
                            }
                        }
                    }
                    write_ppm(&std::path::Path::new(dir).join(format!("{f:04}.ppm")), tw, th, &img);
                }
            }
            println!(
                "| {w}×{h} | {n} | {ni} | {:.2} | {:.2} | {:.2} | {:.2} | {:.0} | {:.0} |",
                1e3 * median(ti),
                1e3 * median(td),
                1e3 * median(tr.clone()),
                1e3 * step,
                n as f64 / step,
                2.0 * n as f64 * (w * h) as f64 * spp as f64 / median(tr.clone()) / 1e6,
            );
            println!(
                "|   depth split | trace {:.2} ms/step | readback {:.2} ms/step | {:.0} M rays/s traced |",
                1e3 * tsplit.0 / steps as f64,
                1e3 * tsplit.1 / steps as f64,
                2.0 * n as f64 * (w * h) as f64 / (tsplit.0 / steps as f64) / 1e6
            );
            if quality > 0 && rgb > 0 {
                // env 0's left eye: the fast frame against a converged one
                // of the same scene (same N, so the light-sampling cost of N
                // replicated rooms is in the error), and against N = 1.
                let cams = cameras(&k, n, 0.05 * steps as f32);
                let c0 = cams[0];
                let fast = if fast_on > 0 {
                    // the fast path as training sees it: a history over the
                    // bench's moving frames, then this one (no adaptation, to
                    // compare radiance)
                    let mut f = FastRgb::new(&g, 1, FastOpts { exposure: None, ..fo });
                    for s in 0..=steps {
                        let t = 0.05 * s as f32;
                        g.set_instances(&placements(n, t)).unwrap();
                        f.render(&g, &cameras(&k, n, t)[..1]);
                    }
                    f.render(&g, &[c0])
                } else if batched == 0 {
                    g.render_batch(&[c0], &o, false).remove(0).rgb
                } else {
                    g.render_cameras(&[c0], &o)
                };
                let rf = Opts { spp: ref_spp, max_bounces: 7, regen: 16, ..Opts::default() };
                let refi = g.render(&c0, &rf).rgb;
                let deep = g.render(&c0, &Opts { spp: ref_spp, max_bounces: bounces, regen: 16, ..Opts::default() }).rgb;
                println!(
                    "|   quality env 0 | relMSE vs {ref_spp} spp 7 bounces: {:.4} | (same bounces: {:.4}) | bounce-truncation bias: {:.4} | mean {:.4} vs {:.4} |",
                    relmse(&fast, &refi),
                    relmse(&fast, &deep),
                    relmse(&deep, &refi),
                    fast.iter().map(|&x| x as f64).sum::<f64>() / fast.len() as f64,
                    refi.iter().map(|&x| x as f64).sum::<f64>() / refi.len() as f64,
                );
                if quality > 1 {
                    let out = std::path::PathBuf::from(a.get("out", "out/train_bench"));
                    std::fs::create_dir_all(&out).unwrap();
                    for (name, img) in [("fast", &fast), ("ref", &refi)] {
                        write_ppm(&out.join(format!("{w}x{h}-{n}-{name}.ppm")), w, h, img);
                    }
                }
            }
        }
    }
}

fn write_ppm(p: &std::path::Path, w: usize, h: usize, rgb: &[f32]) {
    let mut b = format!("P6\n{w} {h}\n255\n").into_bytes();
    for &x in rgb {
        let x = x.max(0.0);
        let s = if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
        b.push((s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
    }
    std::fs::write(p, b).unwrap();
}

/// T2d's stand-in for a trainer reading the observation on the device: one
/// pass over every 32-bit word of the packed frame (colour, then depth),
/// reduced to a sum and an xor of words and of word·index; 16 bytes return.
struct Consumer {
    pipe: irys_gpu::wgpu::ComputePipeline,
    group: irys_gpu::wgpu::BindGroup,
    acc: irys_gpu::wgpu::Buffer,
    read: irys_gpu::wgpu::Buffer,
    words: u32,
}

impl Consumer {
    const WGSL: &'static str = r#"
@group(0) @binding(0) var<storage, read> frame: array<u32>;
@group(0) @binding(1) var<storage, read_write> acc: array<atomic<u32>, 4>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let base = (gid.x + gid.y * nwg.x * 256u) * 16u;
    let n = arrayLength(&frame);
    var s = 0u; var x = 0u; var s2 = 0u; var x2 = 0u;
    for (var k = 0u; k < 16u; k++) {
        let i = base + k;
        if (i < n) { let v = frame[i]; s += v; x ^= v; s2 += v * (i | 1u); x2 ^= v + i; }
    }
    atomicAdd(&acc[0], s); atomicXor(&acc[1], x); atomicAdd(&acc[2], s2); atomicXor(&acc[3], x2);
}
"#;

    fn new(ctx: &irys_gpu::GpuContext, frame: &irys_gpu::wgpu::Buffer) -> Self {
        use irys_gpu::wgpu;
        let dev = &ctx.device;
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("consumer"), source: wgpu::ShaderSource::Wgsl(Self::WGSL.into()) });
        let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("consumer"), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let acc = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let read = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: frame.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: acc.as_entire_binding() }],
        });
        Self { pipe, group, acc, read, words: (frame.size() / 4) as u32 }
    }

    /// One consumption of the current frame, queue-ordered after it.
    fn run(&self, ctx: &irys_gpu::GpuContext) -> [u32; 4] {
        use irys_gpu::wgpu;
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.acc, 0, None);
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.pipe);
            cp.set_bind_group(0, &self.group, &[]);
            let groups = self.words.div_ceil(256 * 16);
            let gx = groups.min(65535);
            cp.dispatch_workgroups(gx, groups.div_ceil(gx), 1);
        }
        enc.copy_buffer_to_buffer(&self.acc, 0, &self.read, 0, 16);
        ctx.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        self.read.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let out = {
            let m = self.read.slice(..).get_mapped_range().unwrap();
            let w: &[u32] = bytemuck::cast_slice(&m);
            [w[0], w[1], w[2], w[3]]
        };
        self.read.unmap();
        out
    }

    /// The same reduction on the host, over read-back colour and depth.
    fn host(colour: &[u8], dist: &[f32]) -> [u32; 4] {
        let words = colour.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).chain(dist.iter().map(|d| d.to_bits()));
        let mut a = [0u32; 4];
        for (i, v) in words.enumerate() {
            let i = i as u32;
            a[0] = a[0].wrapping_add(v);
            a[1] ^= v;
            a[2] = a[2].wrapping_add(v.wrapping_mul(i | 1));
            a[3] ^= v.wrapping_add(i);
        }
        a
    }
}
