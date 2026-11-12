//! The v1 gate on synthetic photos.
//!
//! `cargo run --release -p irys-recon --features gpu --example recon_v1 -- render [--seeds A..B] [--out DIR]`
//! renders, per seed, one phone-like photo of v0's gate part standing at
//! an unknown pose beside a printed tag36h11 on a paper backdrop: irys's
//! OpenPBR scene kernel on the device (`look::scene_gpu`), PLA (a
//! saturated `base_color`, `specular_roughness` 0.35–0.6, `specular_ior`
//! 1.5), a captured environment (the Blender demos' baked worlds, turned
//! at random) plus a key light, then a camera: defocus, exposure, shot and
//! read noise, the sRGB curve with a random extra power, JPEG at 85–92, and
//! an EXIF focal length. Writes `DIR/<seed>.jpg` and `DIR/<seed>.json`
//! (the truth).
//!
//! `... --example recon_v1 -- gate [--seeds A..B] [--dir DIR] [--out OUT]`
//! runs v1 on each photo alone and writes `OUT/report.{json,md}`: topology,
//! dimension errors after the plate's quarter-turn symmetry, pass at
//! 0.5 mm and at 1 mm, pose errors, σ, time.

use std::path::{Path, PathBuf};

use irys_diff::look::openpbr::OpenPbr;
use irys_diff::look::scene::{Camera as LCam, Equirect, Instance, LookScene, Material, Mesh, Sun, Texture, mask};
use irys_diff::look::scene_gpu::{GpuLook, Opts};
use irys_recon::dsl::Program;
use irys_recon::jac::Mix;
use irys_recon::{canon, generate, geom, tag, v1};

const GATE: std::ops::Range<u64> = 3000..3020;

#[derive(serde::Serialize, serde::Deserialize)]
struct Truth {
    seed: u64,
    program: String,
    pose: [f64; 3],
    pla: [f64; 3],
    roughness: f64,
    env: String,
    env_turn_deg: f64,
    key_dir: [f64; 3],
    key_radius_deg: f64,
    eye: [f64; 3],
    at: [f64; 3],
    f35: u16,
    size: (usize, usize),
    extra_gamma: f64,
    jpeg_quality: u8,
    /// Out-of-grammar kind (`--ood`), or none for v0's generator.
    #[serde(default)]
    ood: Option<String>,
}

fn args() -> (String, Vec<String>) {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let cmd = if a.is_empty() { "gate".into() } else { a.remove(0) };
    (cmd, a)
}

fn opt<T: std::str::FromStr>(a: &[String], k: &str, d: T) -> T {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn seeds(a: &[String]) -> std::ops::Range<u64> {
    let v: String = opt(a, "--seeds", String::new());
    match v.split_once("..") {
        Some((x, y)) => x.parse().unwrap()..y.parse().unwrap(),
        None => GATE,
    }
}

struct StderrLog;
impl log::Log for StderrLog {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::max_level()
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("[{}] {}: {}", r.level(), r.target(), r.args());
        }
    }
    fn flush(&self) {}
}

fn main() {
    if std::env::var("IRYS_LOG").is_ok() {
        log::set_logger(&StderrLog).ok();
        log::set_max_level(if std::env::var("IRYS_LOG").is_ok_and(|v| v == "debug") { log::LevelFilter::Debug } else { log::LevelFilter::Warn });
    }
    let (cmd, a) = args();
    match cmd.as_str() {
        "render" => render(&a),
        "gate" => gate(&a),
        "nbv" => nbv(&a),
        c => panic!("unknown command {c}: render | gate"),
    }
}

fn load_env(dir: &Path) -> Equirect {
    let side: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("irys.json")).unwrap()).unwrap();
    let e = &side["env"]["equirect"];
    let (ew, eh) = (e["size"][0].as_u64().unwrap() as usize, e["size"][1].as_u64().unwrap() as usize);
    let b = std::fs::read(dir.join("env.f32")).unwrap();
    let rgb: Vec<[f32; 3]> = b
        .chunks_exact(12)
        .map(|c| std::array::from_fn(|i| f32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]])))
        .collect();
    assert_eq!(rgb.len(), ew * eh);
    Equirect { size: (ew as u32, eh as u32), rgb }
}

/// An indoor world: warm walls, a darker floor, a bright ceiling panel and
/// a window (bluish, wide), as a phone on a desk would see it.
fn room_env() -> Equirect {
    let (w, h) = (512u32, 256u32);
    let mut rgb = Vec::with_capacity((w * h) as usize);
    for j in 0..h {
        for i in 0..w {
            let th = std::f64::consts::PI * (j as f64 + 0.5) / h as f64;
            let ph = std::f64::consts::TAU * (i as f64 + 0.5) / w as f64;
            let z = th.cos();
            let el = z.asin().to_degrees();
            let az = ph.to_degrees();
            let mut c = if z < 0.0 { [0.07, 0.06, 0.05] } else { [0.22 + 0.1 * z, 0.2 + 0.1 * z, 0.17 + 0.1 * z] };
            if (40.0..95.0).contains(&az) && (3.0..42.0).contains(&el) {
                c = [2.2, 2.5, 3.0];
            }
            if el > 62.0 && (200.0..250.0).contains(&az) {
                c = [4.0, 3.7, 3.2];
            }
            rgb.push(c.map(|x| x as f32));
        }
    }
    Equirect { size: (w, h), rgb }
}

fn srgb8(x: f64) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

fn rgba(c: [f64; 3]) -> u32 {
    let [r, g, b] = c.map(srgb8);
    r as u32 | (g as u32) << 8 | (b as u32) << 16 | 255 << 24
}

/// Rotate about z by `deg`.
fn rz(deg: f64, v: [f64; 3]) -> [f64; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}

fn render(a: &[String]) {
    let out = PathBuf::from(opt(a, "--out", "../irys-assets/recon-v1-synth".to_string()));
    std::fs::create_dir_all(&out).unwrap();
    let assets = std::env::var("IRYS_ASSETS").unwrap_or("/Users/cam/Developer/irys-assets".into());
    let envs = [("pavilion", load_env(&Path::new(&assets).join("blender-demos/export5b/pavilion"))), ("room", room_env())];
    let ctx = irys_diff::gpu::context().expect("gpu");
    let size = (opt(a, "--width", 2016usize), opt(a, "--height", 1512usize));
    let spp: u32 = opt(a, "--spp", 160);
    // The tag paper's texture: 90 mm square at 0.125 mm per texel, the
    // print centred, the rest white paper.
    let cells = tag::cells(tag::TAG_ID);
    let paper_mm = 90.0;
    let tn = 720u32;
    let paper = [0.86, 0.86, 0.85];
    let texels: Vec<u32> = (0..tn * tn)
        .map(|i| {
            let (u, v) = ((i % tn) as f64 + 0.5, (i / tn) as f64 + 0.5);
            let (x, y) = (-paper_mm / 2.0 + u * paper_mm / tn as f64, paper_mm / 2.0 - v * paper_mm / tn as f64);
            match tag::white_at(&cells, tag::TAG_MM, x, y) {
                Some(false) => rgba([0.03, 0.03, 0.03]),
                _ => rgba(paper),
            }
        })
        .collect();
    let pla = [[0.85, 0.28, 0.04], [0.05, 0.18, 0.65], [0.65, 0.05, 0.06], [0.08, 0.45, 0.15], [0.80, 0.62, 0.04], [0.35, 0.08, 0.45]];
    let views: u64 = opt(a, "--views", 1u64);
    let ood_mode = a.iter().any(|x| x == "--ood");
    // `--cover`: clean frames (no defocus, noise or JPEG) of the part's first
    // view for the feature-amplitude blend: the part without its loose holes
    // and counterbores, then with each alternative of
    // `amp::hole_or_counterbore` alone, at one exposure and one sampler
    // seed; each alternative is saved as the crop where it differs from the
    // base, with where it sits in the frame (`<seed>-cover.json`).
    let cover = a.iter().any(|x| x == "--cover");
    for seed in seeds(a) {
      let truth0 = if ood_mode { ood_program(seed).0 } else { generate::program(seed) };
      let alts = if cover { irys_recon::amp::hole_or_counterbore(&truth0) } else { None };
      // (name, program): the photograph's own part, the part without its loose holes and
      // counterbores, then that base with each alternative alone
      let variants: Vec<(String, Option<Program>)> = match &alts {
          Some((p, _, _)) => {
              let mut v = vec![("truth".to_string(), Some(truth0.clone())), ("base".to_string(), Some(p.base.clone()))];
              for (i, f) in p.options.iter().enumerate() {
                  let mut q = p.base.clone();
                  q.features.push(f.clone());
                  v.push((format!("opt{i}"), Some(q)));
              }
              v
          }
          None => vec![(String::new(), None)],
      };
      let mut cover_expo: Option<f64> = None;
      for (vname, vprog) in variants {
      for k in 0..(if cover { 1 } else { views }) {
        // Every view redraws the same scene (same generator, same order);
        // views after the first only move the camera, around the pair.
        let out = if views > 1 && !cover { out.join(format!("v{k}")) } else { out.clone() };
        std::fs::create_dir_all(&out).unwrap();
        let mut rng = Mix(seed * 7919 + 13);
        let (truth, ood) = if ood_mode { let (p, k) = ood_program(seed); (p, Some(k)) } else { (generate::program(seed), None) };
        let truth = vprog.clone().unwrap_or(truth);
        let solid = truth.build().expect("gate parts build");
        let (lp, lt) = geom::mesh(&solid);
        // Where the part stands: beside the tag, clear of it.
        let half_diag = 0.5 * truth.w.hypot(truth.d);
        let dir = rng.uniform() * 360.0;
        let dist = 31.25 + 12.0 + half_diag + 10.0 * rng.uniform();
        let pose = [dist * dir.to_radians().cos(), dist * dir.to_radians().sin(), rng.uniform() * 360.0 - 180.0];
        // The camera: looking at the pair from the side, 30–60° up.
        let mid = [pose[0] * 0.45, pose[1] * 0.45, 0.0];
        let az = dir + if rng.uniform() < 0.5 { 90.0 } else { -90.0 } + (rng.uniform() - 0.5) * 60.0;
        let mut el = 30.0 + 30.0 * rng.uniform();
        let mut range = 300.0 + 80.0 * rng.uniform();
        let mut az = az;
        if k > 0 {
            let mut cr = Mix(seed * 104_729 + k);
            az += k as f64 * 360.0 / views as f64 + (cr.uniform() - 0.5) * 20.0;
            el = 30.0 + 30.0 * cr.uniform();
            range = 300.0 + 80.0 * cr.uniform();
        }
        let eye = [
            mid[0] + range * el.to_radians().cos() * az.to_radians().cos(),
            mid[1] + range * el.to_radians().cos() * az.to_radians().sin(),
            range * el.to_radians().sin(),
        ];
        let at = [mid[0] + (rng.uniform() - 0.5) * 20.0, mid[1] + (rng.uniform() - 0.5) * 20.0, 0.0];
        let f35 = 26u16;
        let f_px = f35 as f64 / 36f64.hypot(24.0) * (size.0 as f64).hypot(size.1 as f64);
        // `--cover`: the same camera position, turned to the part and zoomed
        // (`--zoom`), the part `--shift` of the frame's width right of centre.
        let (at, f_px) = if cover {
            let f_px = f_px * opt(a, "--zoom", 1.0f64);
            let c = [pose[0], pose[1], truth.h / 2.0];
            let fw = norm(sub(c, eye));
            let rt = norm(cross(fw, [0.0, 0.0, 1.0]));
            let d = dot(sub(c, eye), fw);
            let off = opt(a, "--shift", 0.0f64) * size.0 as f64 / f_px * d;
            let off_v = opt(a, "--shift-up", 0.0f64) * size.1 as f64 / f_px * d;
            let upv = cross(rt, fw);
            ([c[0] - rt[0] * off - upv[0] * off_v, c[1] - rt[1] * off - upv[1] * off_v, c[2] - rt[2] * off - upv[2] * off_v], f_px)
        } else {
            (at, f_px)
        };
        let tan_half = size.1 as f64 / 2.0 / f_px;
        // The world the renderer sees is the tag frame turned by `turn`, so
        // the captured environment lands at a random azimuth.
        let turn = rng.uniform() * 360.0;
        let (env_name, env) = &envs[(seed % 2) as usize];
        let el_k = (35.0 + 40.0 * rng.uniform()).to_radians();
        let az_k = (rng.uniform() * 360.0).to_radians();
        // `--cover`: `--key-el` degrees up, `--key-az` degrees round from the camera's side
        let (el_k, az_k) = if cover && a.iter().any(|x| x == "--key-el") {
            let cam_az = (eye[1] - pose[1]).atan2(eye[0] - pose[0]);
            (opt(a, "--key-el", 30.0f64).to_radians(), cam_az + opt(a, "--key-az", 0.0f64).to_radians())
        } else {
            (el_k, az_k)
        };
        let key_dir = [el_k.cos() * az_k.cos(), el_k.cos() * az_k.sin(), el_k.sin()];
        let key_r = (3.0 + 7.0 * rng.uniform()).to_radians();
        let mean_env: f64 = env.rgb.iter().map(|c| (c[0] + c[1] + c[2]) as f64 / 3.0).sum::<f64>() / env.rgb.len() as f64;
        let key_e = mean_env * std::f64::consts::PI * (1.0 + 1.5 * rng.uniform());
        let key_rad = key_e / (std::f64::consts::PI * key_r.sin().powi(2));
        let colour = pla[(rng.uniform() * pla.len() as f64) as usize % pla.len()];
        let colour: [f64; 3] = match (cover, opt(a, "--pla", String::new())) {
            (true, c) if !c.is_empty() => { let v: Vec<f64> = c.split(',').map(|x| x.parse().unwrap()).collect(); [v[0], v[1], v[2]] }
            _ => colour,
        };
        let key_e = key_e * if cover { opt(a, "--key-gain", 1.0f64) } else { 1.0 };
        let key_rad = key_e / (std::f64::consts::PI * key_r.sin().powi(2));
        let rough = 0.35 + 0.25 * rng.uniform();
        // part frame → tag frame → render world: Rz(turn) · (Rz(yaw) p + t).
        let part_xf: [[f32; 4]; 3] = {
            let (s, c) = (pose[2] + turn).to_radians().sin_cos();
            let t = rz(turn, [pose[0], pose[1], 0.0]);
            [[c as f32, -s as f32, 0.0, t[0] as f32], [s as f32, c as f32, 0.0, t[1] as f32], [0.0, 0.0, 1.0, t[2] as f32]]
        };
        let part = Mesh {
            positions: lp.iter().map(|p| [p.x as f32, p.y as f32, p.z as f32]).collect(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: lt.iter().flatten().copied().collect(),
            material: 0,
        };
        let quad = |half: f32, z: f32, mat: usize| Mesh {
            positions: vec![[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
            material: mat,
        };
        let (st, ct) = turn.to_radians().sin_cos();
        let turn_xf: [[f32; 4]; 3] = [[ct as f32, -st as f32, 0.0, 0.0], [st as f32, ct as f32, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let mut paper_mat = Material::new("tag paper", OpenPbr { base_color: [1.0; 3], specular_roughness: 0.85, specular_weight: 0.5, ..OpenPbr::default() });
        paper_mat.base_tex = Some(0);
        let backdrop = Material::new("backdrop", OpenPbr { base_color: [0.74, 0.74, 0.72], specular_roughness: 0.9, specular_weight: 0.4, ..OpenPbr::default() });
        let pla_mat = Material::new("PLA", OpenPbr { base_color: colour, specular_roughness: rough, specular_ior: 1.5, ..OpenPbr::default() });
        let e_r = rz(turn, eye);
        let a_r = rz(turn, at);
        let fwd = norm(sub(a_r, e_r));
        let right = norm(cross(fwd, [0.0, 0.0, 1.0]));
        let up = cross(right, fwd);
        let scene = LookScene {
            meshes: vec![part, quad(paper_mm as f32 / 2.0, 0.08, 1), quad(4000.0, 0.0, 2)],
            instances: vec![
                Instance { mesh: 0, xf: part_xf, mask: mask::GEOMETRY },
                Instance { mesh: 1, xf: turn_xf, mask: mask::GEOMETRY },
                Instance { mesh: 2, xf: turn_xf, mask: mask::GEOMETRY },
            ],
            materials: vec![pla_mat, paper_mat, backdrop],
            textures: vec![Texture { size: (tn, tn), texels: texels.clone() }],
            env: Some(env.clone()),
            sun: Some(Sun { dir: rz(turn, key_dir), radius: key_r, radiance: [key_rad, key_rad * 0.97, key_rad * 0.92] }),
            portal_skies: Vec::new(),
            camera: LCam { eye: e_r, forward: fwd, right, up, tan_half },
            size,
            frames: Vec::new(),
            fps: 24.0,
            dropped: Vec::new(),
        };
        let g = GpuLook::new(ctx, &scene).expect("ray queries");
        let t0 = std::time::Instant::now();
        // Indirect samples clamped (Cycles' `sample_clamp_indirect`): the
        // sun seen through a glossy bounce otherwise leaves fireflies on
        // the part, which a camera would not.
        let fr = g.render(&scene.camera, &Opts { spp, max_bounces: 4, clamp: 6.0, seed: seed + 1 + 1000 * k, ..Opts::default() });
        // The camera: defocus (σ 0.7 px), exposure to a 99th percentile of
        // 0.9, Poisson–Gaussian noise, sRGB with an extra power, JPEG.
        let (w, h) = size;
        let nan = fr.rgb.iter().filter(|x| !x.is_finite()).count();
        let mut lin: Vec<f64> = fr.rgb.iter().map(|&x| if x.is_finite() { x as f64 } else { 0.0 }).collect();
        if nan > 0 {
            eprintln!("seed {seed}: {nan} non-finite samples zeroed");
        }
        if cover {
            // one exposure for every frame (the photograph's own part sets it), sRGB, no camera model
            let mut lum: Vec<f64> = lin.chunks_exact(3).map(|c| (c[0] + c[1] + c[2]) / 3.0).collect();
            lum.sort_by(f64::total_cmp);
            let expo = *cover_expo.get_or_insert(0.9 / lum[lum.len() * 99 / 100].max(1e-6));
            let px: Vec<u8> = lin.iter().map(|&x| srgb8(x * expo)).collect();
            image::RgbImage::from_raw(w as u32, h as u32, px).unwrap().save(out.join(format!("{seed}-{vname}.png"))).unwrap();
            println!("seed {seed} cover {vname}: {:.1}s", t0.elapsed().as_secs_f64());
            if vname == "truth" {
                let f_pix = f_px;
                let project = |p: [f64; 3]| -> [f64; 2] {
                    let (sy, cy) = pose[2].to_radians().sin_cos();
                    let world = rz(turn, [cy * p[0] - sy * p[1] + pose[0], sy * p[0] + cy * p[1] + pose[1], p[2]]);
                    let d = sub(world, e_r);
                    let z = dot(d, fwd);
                    [w as f64 / 2.0 + dot(d, right) / z * f_pix, h as f64 / 2.0 - dot(d, up) / z * f_pix]
                };
                let (p, _, groups) = alts.as_ref().unwrap();
                let options: Vec<serde_json::Value> = p.options.iter().enumerate().map(|(i, f)| {
                    let fp = f.params();
                    let r = match f { irys_recon::dsl::Feature::Counterbore { cr, .. } => *cr, _ => fp[2] };
                    let rim: Vec<[f64; 2]> = (0..48).map(|j| { let t = j as f64 / 48.0 * std::f64::consts::TAU; project([fp[0] + r * t.cos(), fp[1] + r * t.sin(), truth.h]) }).collect();
                    serde_json::json!({ "option": i, "kind": f.kind(), "params": fp, "radius_mm": r, "centre": project([fp[0], fp[1], truth.h]), "rim": rim })
                }).collect();
                let outline: Vec<[f64; 2]> = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]].iter().map(|c| project([c[0] * truth.w, c[1] * truth.d, truth.h])).collect();
                std::fs::write(out.join(format!("{seed}-cover.json")), serde_json::to_string_pretty(&serde_json::json!({
                    "seed": seed, "size": [w, h], "truth": truth0.to_text(), "base": p.base.to_text(), "groups": groups, "options": options,
                    "plate_top": outline, "pla": colour, "env": env_name, "spp": spp,
                })).unwrap()).unwrap();
            }
            continue;
        }
        lin = irys_recon::fit::blur(&lin, size, 3, 0.7);
        let mut lum: Vec<f64> = lin.chunks_exact(3).map(|c| (c[0] + c[1] + c[2]) / 3.0).collect();
        lum.sort_by(f64::total_cmp);
        let expo = 0.9 / lum[lum.len() * 99 / 100].max(1e-6);
        let extra_gamma = 0.9 + 0.2 * rng.uniform();
        let q = 85 + (rng.uniform() * 8.0) as u8;
        let mut noise = Mix(seed ^ 0xa11ce ^ (k << 32));
        let mut gauss = move || {
            let (u1, u2) = (noise.uniform().max(1e-12), noise.uniform());
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let px: Vec<u8> = lin
            .iter()
            .map(|&x| {
                let v = x * expo;
                let v = v + (0.0006 * v.max(0.0) + 4e-6).sqrt() * gauss();
                let s = srgb8(v) as f64 / 255.0;
                (s.powf(extra_gamma) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
            })
            .collect();
        let img = image::RgbImage::from_raw(w as u32, h as u32, px).unwrap();
        let mut buf = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, q).encode_image(&img).unwrap();
        std::fs::write(out.join(format!("{seed}.jpg")), tag::with_exif(&buf, 5.7, f35)).unwrap();
        let t = Truth {
            seed,
            program: truth.to_text(),
            pose,
            pla: colour,
            roughness: rough,
            env: env_name.to_string(),
            env_turn_deg: turn,
            key_dir,
            key_radius_deg: key_r.to_degrees(),
            eye,
            at,
            f35,
            size,
            extra_gamma,
            jpeg_quality: q,
            ood: ood.map(str::to_string),
        };
        std::fs::write(out.join(format!("{seed}.json")), serde_json::to_string_pretty(&t).unwrap()).unwrap();
        println!("seed {seed} view {k}: {:.1}s, pose ({:.1}, {:.1}, {:.1}°), el {:.0}°, {env_name}", t0.elapsed().as_secs_f64(), pose[0], pose[1], pose[2], el);
      }
      }
    }
}

/// The out-of-grammar kinds, in seed order (`seed % 6`).
const OOD_KINDS: [&str; 6] = ["edge_hole", "overlap", "diagonal", "circ_dense", "unround", "thick"];

/// A part v0's generator never draws, still a [`Program`] so its errors are
/// measurable: a hole whose wall to the plate's edge is under the
/// generator's 1.5 mm margin, two holes cut into each other (a keyhole),
/// a linear pattern on a diagonal, a circular pattern of 7–8 small holes,
/// every dimension off the 0.1 mm grid, or a plate 20–28 mm thick with
/// tall bosses. The first four start from one of v0's features; the last
/// two perturb a whole v0 part.
fn ood_program(seed: u64) -> (Program, &'static str) {
    use irys_recon::dsl::{Corner, Feature};
    let kind = OOD_KINDS[(seed % OOD_KINDS.len() as u64) as usize];
    let mut r = Mix(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x00D0);
    let mut u = |a: f64, b: f64| a + (b - a) * r.uniform();
    let mm = |x: f64| (x * 1000.0).round() / 1000.0;
    let blend = |p: &Program| match p.corner {
        Corner::Sharp => 0.0,
        Corner::Fillet(b) | Corner::Chamfer(b) => b,
    };
    // Discs of `extra` clear of every other feature by 1.5 mm, inside the
    // plate by `edge` mm and clear of the corner blend; hole radii of
    // different features 0.6 mm apart (else a canonicaliser merges them).
    let clear = |p: &Program, extra: &[(f64, f64, f64)], edge: f64| {
        let (w, d, b) = (p.w, p.d, blend(p));
        for &(x, y, rr) in extra {
            if x.abs() > w / 2.0 - edge - rr || y.abs() > d / 2.0 - edge - rr {
                return false;
            }
            if x.abs() > w / 2.0 - b - rr - 1.5 && y.abs() > d / 2.0 - b - rr - 1.5 {
                return false;
            }
            for f in &p.features {
                for (fx, fy, fr) in f.footprint() {
                    if (fx - x).hypot(fy - y) < fr + rr + 1.5 {
                        return false;
                    }
                }
                if matches!(f, Feature::Hole { .. } | Feature::LinearHoles { .. } | Feature::CircularHoles { .. })
                    && f.holes().iter().any(|h| (h.2 - rr).abs() < 0.6)
                {
                    return false;
                }
            }
        }
        true
    };
    for attempt in 0.. {
        let mut p = generate::program(seed * 31 + attempt);
        if (kind != "unround" && kind != "thick") && p.features.len() > 1 {
            p.features.truncate(1);
        }
        let (w, d) = (p.w, p.d);
        let ok = match kind {
            "edge_hole" => {
                let rr = mm(u(2.0, 4.0));
                let wall = u(0.6, 1.2);
                let side = u(0.0, 4.0) as u32;
                let t = u(-1.0, 1.0);
                let (hx, hy) = (w / 2.0 - blend(&p) - rr - 3.0, d / 2.0 - blend(&p) - rr - 3.0);
                let (x, y) = match side {
                    0 => (mm(w / 2.0 - wall - rr), mm(t * hy)),
                    1 => (mm(-(w / 2.0 - wall - rr)), mm(t * hy)),
                    2 => (mm(t * hx), mm(d / 2.0 - wall - rr)),
                    _ => (mm(t * hx), mm(-(d / 2.0 - wall - rr))),
                };
                let c = clear(&p, &[(x, y, rr)], 0.5);
                p.features.push(Feature::Hole { x, y, r: rr });
                c
            }
            "overlap" => {
                let r1 = mm(u(2.5, 4.0));
                let r2 = mm(r1 + u(0.8, 1.6));
                let (x, y) = (u(-w / 2.0 + 10.0, w / 2.0 - 10.0), u(-d / 2.0 + 10.0, d / 2.0 - 10.0));
                let (a, s) = (u(0.0, 360.0).to_radians(), u(0.55, 0.85) * (r1 + r2));
                let (x1, y1, x2, y2) = (mm(x), mm(y), mm(x + s * a.cos()), mm(y + s * a.sin()));
                let c = clear(&p, &[(x1, y1, r1), (x2, y2, r2)], 1.5);
                p.features.push(Feature::Hole { x: x1, y: y1, r: r1 });
                p.features.push(Feature::Hole { x: x2, y: y2, r: r2 });
                c
            }
            "diagonal" => {
                let n = 2 + (u(0.0, 3.0)) as usize;
                let (sp, th) = (u(9.0, 15.0), (u(20.0, 70.0) + 90.0 * (u(0.0, 2.0)).floor()).to_radians());
                let (dx, dy) = (mm(sp * th.cos()), mm(sp * th.sin()));
                let rr = mm(u(1.8, 3.2));
                let (cx, cy) = (u(-w / 4.0, w / 4.0), u(-d / 4.0, d / 4.0));
                let (x0, y0) = (mm(cx - dx * (n - 1) as f64 / 2.0), mm(cy - dy * (n - 1) as f64 / 2.0));
                let f = Feature::LinearHoles { x: x0, y: y0, dx, dy, r: rr, n };
                let c = clear(&p, &f.footprint(), 1.5);
                p.features.push(f);
                c
            }
            "circ_dense" => {
                let n = 7 + (u(0.0, 2.0)) as usize;
                let (rad, rr) = (mm(u(10.0, 15.0)), mm(u(1.6, 2.2)));
                let (x, y) = (mm(u(-w / 4.0, w / 4.0)), mm(u(-d / 4.0, d / 4.0)));
                let f = Feature::CircularHoles { x, y, rad, phase: mm(u(0.0, 360.0 / n as f64)), r: rr, n };
                let spaced = std::f64::consts::TAU * rad / n as f64 > 2.0 * rr + 1.5;
                let c = spaced && clear(&p, &f.footprint(), 1.5);
                p.features.push(f);
                c
            }
            "unround" => {
                let mut x = p.params();
                for v in &mut x {
                    *v = mm(*v + u(-0.05, 0.05));
                }
                p.set_params(&x);
                p.valid()
            }
            _ => {
                p.h = mm(u(20.0, 28.0));
                for f in &mut p.features {
                    if let Feature::Boss { bh, .. } = f {
                        *bh = mm(u(12.0, 20.0));
                    }
                }
                p.valid()
            }
        };
        if !ok {
            continue;
        }
        let c = canon::canonical(&p);
        // The canonical form must keep what makes the part out of grammar
        // (the same features, the same count).
        if c.features.len() != p.features.len() || c.build().is_err() {
            continue;
        }
        return (c, kind);
    }
    unreachable!()
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

/// `gate --holdout`: the recovery from the first two photographs, scored on the third.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct HoldPart {
    recovered: String,
    topology_ok: bool,
    max_error_mm: Option<f64>,
    pass_1: bool,
    seconds: f64,
    score: irys_recon::check::Holdout,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Part {
    seed: u64,
    truth: String,
    recovered: String,
    topology_ok: bool,
    max_error_mm: Option<f64>,
    errors: Vec<(String, f64)>,
    pass_05: bool,
    pass_1: bool,
    pose_err: Option<[f64; 3]>,
    focal_err_pct: f64,
    tag_rms_px: f64,
    sigma: Vec<(String, f64)>,
    gamma: f64,
    roughness: f64,
    rgb: [f64; 3],
    pla: [f64; 3],
    seconds: f64,
    error: Option<String>,
    /// Out-of-grammar kind, if the part is one.
    #[serde(default)]
    ood: Option<String>,
    /// Per recovered dimension on a correct-topology part: |error| and the
    /// judge's σ of the parameter it came from (none when canonicalisation
    /// made a feature the fit did not have).
    #[serde(default)]
    dims: Vec<Dim>,
    /// `--amp`: the same recovery with its hole-or-counterbore choices made
    /// by feature amplitudes (`amp::finals`).
    #[serde(default)]
    amp: Option<AmpPart>,
    /// The post-hoc check on the greedy result (`irys_recon::check`).
    #[serde(default)]
    check: Option<irys_recon::check::Check>,
    #[serde(default)]
    holdout: Option<HoldPart>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct AmpPart {
    recovered: String,
    topology_ok: bool,
    max_error_mm: Option<f64>,
    pass_05: bool,
    pass_1: bool,
    /// Final amplitudes, in pairs (hole, counterbore) per relaxed feature.
    a: Vec<f64>,
    seconds: f64,
    evals: usize,
    /// Nothing to relax (no loose hole or counterbore), or the fit failed: the greedy result stands.
    unchanged: bool,
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct Dim {
    name: String,
    /// The truth feature's kind (`base` for the plate).
    kind: String,
    err: f64,
    /// Recovered minus truth (a phase's |error| as is).
    signed: f64,
    sigma: Option<f64>,
}

/// The recovered program turned by the quarter turn that brings its yaw
/// closest to the truth's, and the pose error after it.
fn aligned(tp: [f64; 3], rec: &Program) -> (Program, [f64; 3], i32) {
    let rp = rec.pose.unwrap_or([0.0; 3]);
    let wrap = |a: f64| (a + 540.0).rem_euclid(360.0) - 180.0;
    let k = (0..4).min_by(|&a, &b| wrap(rp[2] - 90.0 * a as f64 - tp[2]).abs().total_cmp(&wrap(rp[2] - 90.0 * b as f64 - tp[2]).abs())).unwrap();
    let q = rec.quarter_turned(k);
    let qp = q.pose.unwrap();
    (q, [qp[0] - tp[0], qp[1] - tp[1], wrap(qp[2] - tp[2])], k)
}

/// Each of `canon::errors`' dimensions with the σ of the fitted parameter
/// it measures. The judge's σ index the fit's own program (`fit`, before
/// canonicalisation and the quarter turn `k`), so: replay `errors`' greedy
/// match of truth to recovered features (canonical, turned), then find the
/// fit's feature behind each canonical one (same family, nearest centroid),
/// and swap x↔y, dx↔dy, w↔d under an odd turn. A circular pattern's phase
/// error is mm of arc, so its σ is too.
fn dims(truth: &Program, fit: &Program, k: i32, sigma: &[(String, f64)]) -> Vec<Dim> {
    use irys_recon::dsl::Feature;
    let Some(errs) = canon::errors(truth, &fit.quarter_turned(k)) else { return Vec::new() };
    let sig: std::collections::HashMap<&str, f64> = sigma.iter().map(|(n, s)| (n.as_str(), *s)).collect();
    let odd = k.rem_euclid(2) == 1;
    let swap = |n: &str| -> String {
        if !odd {
            return n.into();
        }
        match n {
            "w" => "d".into(),
            "d" => "w".into(),
            "x" => "y".into(),
            "y" => "x".into(),
            "dx" => "dy".into(),
            "dy" => "dx".into(),
            n => n.into(),
        }
    };
    let (t, r) = (canon::canonical(truth), canon::canonical(&fit.quarter_turned(k)));
    let turned = fit.quarter_turned(k);
    let family = |f: &Feature| match f {
        Feature::Hole { .. } | Feature::LinearHoles { .. } | Feature::CircularHoles { .. } => "holes",
        f => f.kind(),
    };
    let centroid = |f: &Feature| {
        let h = f.footprint();
        let n = h.len() as f64;
        (h.iter().map(|p| p.0).sum::<f64>() / n, h.iter().map(|p| p.1).sum::<f64>() / n)
    };
    // errors' greedy match: truth feature i → canonical recovered j.
    let mut used = vec![false; r.features.len()];
    let mut to_rec = Vec::new();
    for ft in &t.features {
        let pt = ft.params();
        let j = r
            .features
            .iter()
            .enumerate()
            .filter(|(j, fr)| !used[*j] && fr.signature() == ft.signature())
            .min_by(|(_, a), (_, b)| {
                let (pa, pb) = (a.params(), b.params());
                (pa[0] - pt[0]).hypot(pa[1] - pt[1]).total_cmp(&(pb[0] - pt[0]).hypot(pb[1] - pt[1]))
            })
            .map(|(j, _)| j);
        if let Some(j) = j {
            used[j] = true;
        }
        to_rec.push(j);
    }
    errs.into_iter()
        .map(|(name, err)| {
            let (kind, signed) = if let Some(b) = name.strip_prefix("base.") {
                let v = |p: &Program| match b {
                    "w" => p.w,
                    "d" => p.d,
                    "h" => p.h,
                    _ => p.params()[3],
                };
                ("base".to_string(), v(&r) - v(&t))
            } else {
                let (fi, pn) = name.split_once('.').unwrap();
                let i: usize = fi[1..].parse().unwrap();
                let ft = &t.features[i];
                let k = ft.names().iter().position(|(n, _)| *n == pn).unwrap();
                let s = match to_rec[i] {
                    Some(j) if pn != "phase" => r.features[j].params()[k] - ft.params()[k],
                    _ => err,
                };
                (ft.kind().to_string(), s)
            };
            let sigma = if let Some(b) = name.strip_prefix("base.") {
                sig.get(format!("base.{}", swap(b)).as_str()).copied()
            } else {
                let (fi, pn) = name.split_once('.').unwrap();
                let i: usize = fi[1..].parse().unwrap();
                to_rec[i].and_then(|j| {
                    let fr = &r.features[j];
                    let c = centroid(fr);
                    let m = turned
                        .features
                        .iter()
                        .enumerate()
                        .filter(|(_, g)| family(g) == family(fr) && g.kind() == fr.kind())
                        .min_by(|(_, a), (_, b)| {
                            let (ca, cb) = (centroid(a), centroid(b));
                            (ca.0 - c.0).hypot(ca.1 - c.1).total_cmp(&(cb.0 - c.0).hypot(cb.1 - c.1))
                        })?
                        .0;
                    let s = sig.get(format!("f{m}.{}", swap(pn)).as_str()).copied()?;
                    Some(match (pn, fr) {
                        ("phase", Feature::CircularHoles { rad, .. }) => s.to_radians() * rad,
                        _ => s,
                    })
                })
            };
            Dim { name, kind, err, signed, sigma }
        })
        .collect()
}

fn gate(a: &[String]) {
    let dir = PathBuf::from(opt(a, "--dir", "../irys-assets/recon-v1-synth".to_string()));
    let out = PathBuf::from(opt(a, "--out", "out/recon_v1".to_string()));
    std::fs::create_dir_all(&out).unwrap();
    let mut o = v1::V1Options::default();
    if a.iter().any(|x| x == "--no-fd") {
        o.fd_occluded = false;
    }
    if a.iter().any(|x| x == "--no-secondary") {
        o.secondary = false;
    }
    if a.iter().any(|x| x == "--v0-search") {
        o.search = irys_recon::search::Options { huber: Some(o.huber), ..irys_recon::search::Options::v0() };
    }
    let amp_on = a.iter().any(|x| x == "--amp");
    let hold_on = a.iter().any(|x| x == "--holdout");
    let views: u64 = opt(a, "--views", 1u64);
    let vdir = |k: u64| if views > 1 { dir.join(format!("v{k}")) } else { dir.clone() };
    let mut parts = Vec::new();
    for seed in seeds(a) {
        let t: Truth = serde_json::from_str(&std::fs::read_to_string(vdir(0).join(format!("{seed}.json"))).unwrap()).unwrap();
        let truth = Program::from_text(&t.program).unwrap();
        let t0 = std::time::Instant::now();
        let photos: Vec<_> = (0..views).map(|k| v1::load(&vdir(k).join(format!("{seed}.jpg"))).unwrap()).collect();
        let f_true = t.f35 as f64 / 36f64.hypot(24.0) * (t.size.0 as f64).hypot(t.size.1 as f64);
        let r = v1::recover_photos(&photos, &o);
        let part = match r {
            Ok(v) => {
                let (q, pe, k) = aligned(t.pose, &v.rec.program);
                let topology_ok = canon::same_topology(&truth, &q);
                let errors = canon::errors(&truth, &q).unwrap_or_default();
                let max_error_mm = topology_ok.then(|| errors.iter().fold(0.0f64, |m, e| m.max(e.1)));
                let l = v.looks[0];
                let amp = amp_on.then(|| {
                    let t1 = std::time::Instant::now();
                    let same = |unchanged: bool, secs: f64| AmpPart { recovered: q.to_text(), topology_ok, max_error_mm, pass_05: max_error_mm.is_some_and(|e| e <= 0.5), pass_1: max_error_mm.is_some_and(|e| e <= 1.0), a: Vec::new(), seconds: secs, evals: 0, unchanged };
                    match irys_recon::amp::finals(&v, o.huber) {
                        Ok(Some((prog, r))) => {
                            let (qa, _, _) = aligned(t.pose, &canon::canonical(&prog));
                            let tk = canon::same_topology(&truth, &qa);
                            let ea = canon::errors(&truth, &qa).unwrap_or_default();
                            let me = tk.then(|| ea.iter().fold(0.0f64, |m, e| m.max(e.1)));
                            AmpPart { recovered: qa.to_text(), topology_ok: tk, max_error_mm: me, pass_05: me.is_some_and(|e| e <= 0.5), pass_1: me.is_some_and(|e| e <= 1.0), a: r.a.clone(), seconds: t1.elapsed().as_secs_f64(), evals: r.evals, unchanged: false }
                        }
                        _ => same(true, t1.elapsed().as_secs_f64()),
                    }
                });
                let holdout = (hold_on && photos.len() >= 3).then(|| {
                    let t1 = std::time::Instant::now();
                    match v1::recover_photos(&photos[..photos.len() - 1], &o) {
                        Ok(h) => {
                            let (qh, _, _) = aligned(t.pose, &h.rec.program);
                            let th = canon::same_topology(&truth, &qh);
                            let eh = canon::errors(&truth, &qh).unwrap_or_default();
                            let mh = th.then(|| eh.iter().fold(0.0f64, |m, e| m.max(e.1)));
                            Some(HoldPart { recovered: qh.to_text(), topology_ok: th, max_error_mm: mh, pass_1: mh.is_some_and(|e| e <= 1.0), seconds: t1.elapsed().as_secs_f64(), score: irys_recon::check::holdout(&h, &v, photos.len() - 1) })
                        }
                        Err(_) => None,
                    }
                }).flatten();
                v1::overlay(&v, 0).save(out.join(format!("{seed}_overlay.png"))).ok();
                Part {
                    seed,
                    truth: t.program.clone(),
                    recovered: q.to_text(),
                    topology_ok,
                    max_error_mm,
                    errors,
                    pass_05: max_error_mm.is_some_and(|e| e <= 0.5),
                    pass_1: max_error_mm.is_some_and(|e| e <= 1.0),
                    pose_err: Some(pe),
                    focal_err_pct: 100.0 * (v.calib[0].k.f / f_true - 1.0),
                    tag_rms_px: v.calib[0].rms,
                    sigma: v.rec.judge.sigma.clone(),
                    gamma: l.gamma,
                    roughness: l.rough,
                    rgb: l.rgb,
                    pla: t.pla,
                    seconds: t0.elapsed().as_secs_f64(),
                    error: None,
                    ood: t.ood.clone(),
                    dims: if topology_ok { dims(&truth, &v.rec.fit.prog, k, &v.rec.judge.sigma) } else { Vec::new() },
                    amp,
                    check: Some(irys_recon::check::check(&v)),
                    holdout,
                }
            }
            Err(e) => Part {
                seed,
                truth: t.program.clone(),
                recovered: String::new(),
                topology_ok: false,
                max_error_mm: None,
                errors: Vec::new(),
                pass_05: false,
                pass_1: false,
                pose_err: None,
                focal_err_pct: f64::NAN,
                tag_rms_px: f64::NAN,
                sigma: Vec::new(),
                gamma: f64::NAN,
                roughness: f64::NAN,
                rgb: [f64::NAN; 3],
                pla: t.pla,
                seconds: t0.elapsed().as_secs_f64(),
                error: Some(e),
                ood: t.ood.clone(),
                dims: Vec::new(),
                amp: None,
                check: None,
                holdout: None,
            },
        };
        println!(
            "seed {seed}: {} / {} topo {} max err {:?} pose err {:?} f {:+.1}% {:.0}s {}",
            if part.pass_05 { "PASS" } else { "fail" },
            if part.pass_1 { "PASS" } else { "fail" },
            part.topology_ok,
            part.max_error_mm.map(|e| (e * 1000.0).round() / 1000.0),
            part.pose_err.map(|p| p.map(|x| (x * 100.0).round() / 100.0)),
            part.focal_err_pct,
            part.seconds,
            part.error.clone().unwrap_or_default()
        );
        if let Some(c) = &part.check {
            println!("  check: excess {:.2} outline {:.2}px blob {:.2}mm margin {:?} flag {} {:?}", c.excess, c.outline_px, c.blob_mm, c.margin_nats.map(|m| m.round()), c.flag, c.reasons);
        }
        if let Some(h) = &part.holdout {
            println!("  holdout: topo {} max err {:?} pass1 {} excess {:.2} (full {:.2}) outline {:.2}px (full {:.2}) {:.0}s", h.topology_ok, h.max_error_mm.map(|e| (e * 1000.0).round() / 1000.0), h.pass_1, h.score.excess, h.score.excess_full, h.score.outline_px, h.score.outline_full_px, h.seconds);
        }
        if let Some(m) = &part.amp {
            println!("  amp: topo {} max err {:?} a {:?} {:.0}s{}", m.topology_ok, m.max_error_mm.map(|e| (e * 1000.0).round() / 1000.0), m.a.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>(), m.seconds, if m.unchanged { " (unchanged)" } else { "" });
        }
        parts.push(part);
        write_report(&out, &parts);
    }
}

fn write_report(out: &Path, parts: &[Part]) {
    std::fs::write(out.join("report.json"), serde_json::to_string_pretty(parts).unwrap()).unwrap();
    let n = parts.len();
    let p05 = parts.iter().filter(|p| p.pass_05).count();
    let p1 = parts.iter().filter(|p| p.pass_1).count();
    let topo = parts.iter().filter(|p| p.topology_ok).count();
    let mut md = format!("# recon v1, synthetic photos\n\n{p05}/{n} pass at 0.5 mm, {p1}/{n} at 1 mm ({topo}/{n} topology).\n\n");
    md += "| seed | 0.5 mm | 1 mm | topology | max err mm | pose err (x, y mm, yaw °) | focal err % | tag rms px | γ | rough | rgb (truth) | s | truth | recovered |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    for p in parts {
        md += &format!(
            "| {} | {} | {} | {} | {} | {} | {:+.2} | {:.2} | {:.2} | {:.2} | {:.2},{:.2},{:.2} ({:.2},{:.2},{:.2}) | {:.0} | `{}` | `{}` |\n",
            p.seed,
            if p.pass_05 { "✓" } else { "✗" },
            if p.pass_1 { "✓" } else { "✗" },
            if p.topology_ok { "✓" } else { "✗" },
            p.max_error_mm.map_or("–".into(), |e| format!("{e:.3}")),
            p.pose_err.map_or("–".into(), |e| format!("{:.2}, {:.2}, {:.2}", e[0], e[1], e[2])),
            p.focal_err_pct,
            p.tag_rms_px,
            p.gamma,
            p.roughness,
            p.rgb[0], p.rgb[1], p.rgb[2], p.pla[0], p.pla[1], p.pla[2],
            p.seconds,
            p.truth.replace('\n', "; "),
            if p.recovered.is_empty() { p.error.clone().unwrap_or_default() } else { p.recovered.replace('\n', "; ") },
        );
    }
    std::fs::write(out.join("report.md"), md).unwrap();
}

/// `nbv`: is the photograph the search would ask for better than a random one?
/// Per part, from a bank of views (`--bank`, v0..vN-1): recover from the two base views; score each
/// candidate view by how much the finalist programs would disagree there (camera only, no pixels);
/// recover again with the chosen view and with a fixed random one added; score the two-view answer
/// in each of the two views it never saw, with its look fitted to its own geometry; and record
/// whether adding a view changed the answer's features.
#[derive(serde::Serialize, serde::Deserialize, Clone, Default)]
struct Graded {
    recovered: String,
    topology_ok: bool,
    max_error_mm: Option<f64>,
    pass_1: bool,
    seconds: f64,
}

#[derive(serde::Serialize, serde::Deserialize, Default)]
struct NbvPart {
    seed: u64,
    truth: String,
    two: Option<Graded>,
    disagreement: Vec<(usize, f64)>,
    chosen: usize,
    random: usize,
    with_chosen: Option<Graded>,
    with_random: Option<Graded>,
    hold_chosen: Option<(f64, f64)>,
    hold_random: Option<(f64, f64)>,
    agree_chosen: Option<bool>,
    agree_random: Option<bool>,
    finalists: usize,
    error: Option<String>,
}

fn nbv(a: &[String]) {
    let bank = PathBuf::from(opt(a, "--bank", "assets/bank8".to_string()));
    let out = PathBuf::from(opt(a, "--out", "out/nbv".to_string()));
    std::fs::create_dir_all(&out).unwrap();
    let n: usize = opt(a, "--bank-views", 8usize);
    let base: Vec<usize> = opt(a, "--base", "0,3".to_string()).split(',').map(|x| x.parse().unwrap()).collect();
    let random: usize = opt(a, "--random", 5usize);
    let control = a.iter().any(|x| x == "--control");
    let cands: Vec<usize> = (0..n).filter(|k| !base.contains(k)).collect();
    let o = v1::V1Options::default();
    let mut parts = Vec::new();
    let only: Option<Vec<u64>> = (!opt(a, "--only", String::new()).is_empty()).then(|| opt(a, "--only", String::new()).split(',').map(|x| x.parse().unwrap()).collect());
    for seed in seeds(a) {
        if only.as_ref().is_some_and(|o| !o.contains(&seed)) {
            continue;
        }
        let t: Truth = serde_json::from_str(&std::fs::read_to_string(bank.join("v0").join(format!("{seed}.json"))).unwrap()).unwrap();
        let truth = Program::from_text(&t.program).unwrap();
        let photos: Vec<_> = (0..n).map(|k| v1::load(&bank.join(format!("v{k}")).join(format!("{seed}.jpg")))).collect();
        let mut part = NbvPart { seed, truth: t.program.clone(), random, ..Default::default() };
        let grade = |v: &v1::V1, secs: f64| {
            let (q, _, _) = aligned(t.pose, &v.rec.program);
            let topo = canon::same_topology(&truth, &q);
            let e = canon::errors(&truth, &q).unwrap_or_default();
            let me = topo.then(|| e.iter().fold(0.0f64, |m, x| m.max(x.1)));
            Graded { recovered: q.to_text(), topology_ok: topo, max_error_mm: me, pass_1: me.is_some_and(|x| x <= 1.0), seconds: secs }
        };
        let pick = |ks: &[usize]| -> Result<Vec<v1::Photo>, String> { ks.iter().map(|&k| v1::load(&bank.join(format!("v{k}")).join(format!("{seed}.jpg")))).collect() };
        let t0 = std::time::Instant::now();
        let two = match pick(&base).and_then(|p| v1::recover_photos(&p, &o)) {
            Ok(v) => v,
            Err(e) => {
                part.error = Some(e);
                println!("seed {seed}: error {:?}", part.error);
                parts.push(part);
                continue;
            }
        };
        part.two = Some(grade(&two, t0.elapsed().as_secs_f64()));
        if control {
            // The same two photographs again: how often do the features change with no new view?
            let again = pick(&base).and_then(|p| v1::recover_photos(&p, &o)).ok().map(|v| grade(&v, 0.0));
            let same = again.as_ref().map(|g| canon::same_topology(&Program::from_text(&g.recovered).unwrap(), &Program::from_text(&part.two.as_ref().unwrap().recovered).unwrap()));
            println!("seed {seed}: control two {} again {} agree {:?} | {:.0}s", part.two.as_ref().map_or("none", |g| if g.pass_1 { "PASS" } else { "fail" }), again.as_ref().map_or("none", |g| if g.pass_1 { "PASS" } else { "fail" }), same, t0.elapsed().as_secs_f64());
            part.with_random = again;
            part.agree_random = same;
            parts.push(part);
            std::fs::write(out.join("nbv.json"), serde_json::to_string_pretty(&parts).unwrap()).unwrap();
            continue;
        }
        part.finalists = irys_recon::check::finalists(&two).len();
        for &k in &cands {
            if let Ok(p) = &photos[k] {
                part.disagreement.push((k, irys_recon::check::disagreement(&two, p, &o)));
            }
        }
        part.chosen = part.disagreement.iter().max_by(|x, y| x.1.total_cmp(&y.1)).map_or(random, |x| x.0);
        let three = |k: usize| {
            let t1 = std::time::Instant::now();
            let mut ks = base.clone();
            ks.push(k);
            pick(&ks).and_then(|p| v1::recover_photos(&p, &o)).ok().map(|v| (grade(&v, t1.elapsed().as_secs_f64()), v))
        };
        let wc = three(part.chosen);
        let wr = if part.chosen == random { wc.as_ref().map(|(g, _)| g.clone()) } else { three(random).map(|x| x.0) };
        let same = |g: &Graded| canon::same_topology(&Program::from_text(&g.recovered).unwrap(), &Program::from_text(&part.two.as_ref().unwrap().recovered).unwrap());
        part.agree_chosen = wc.as_ref().map(|(g, _)| same(g));
        part.agree_random = wr.as_ref().map(same);
        part.with_chosen = wc.map(|x| x.0);
        part.with_random = wr;
        if let Ok(p) = &photos[part.chosen] {
            part.hold_chosen = irys_recon::check::holdout_photo(&two.rec.fit.prog, &two, p, &o);
        }
        if let Ok(p) = &photos[random] {
            part.hold_random = irys_recon::check::holdout_photo(&two.rec.fit.prog, &two, p, &o);
        }
        let g = |x: &Option<Graded>| x.as_ref().map_or("none".to_string(), |g| format!("{}{}", if g.pass_1 { "PASS" } else { "fail" }, if g.topology_ok { "" } else { "/topo" }));
        println!(
            "seed {seed}: two {} chosen v{} {} random v{} {} | hold chosen {:?} random {:?} | agree c {:?} r {:?} | fin {} | {:.0}s",
            g(&part.two), part.chosen, g(&part.with_chosen), random, g(&part.with_random),
            part.hold_chosen.map(|h| ((h.0 * 100.0).round() / 100.0, (h.1 * 100.0).round() / 100.0)),
            part.hold_random.map(|h| ((h.0 * 100.0).round() / 100.0, (h.1 * 100.0).round() / 100.0)),
            part.agree_chosen, part.agree_random, part.finalists, t0.elapsed().as_secs_f64()
        );
        parts.push(part);
        std::fs::write(out.join("nbv.json"), serde_json::to_string_pretty(&parts).unwrap()).unwrap();
    }
}
