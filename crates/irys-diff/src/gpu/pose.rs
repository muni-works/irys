//! The interior term of the pose gradient on the device, batched
//! ([`crate::interior::interior`]'s estimator, `gpu/interior.wgsl`).
//!
//! B items — each the shared scene posed its own way, with its own camera,
//! tangents, seed and `∂ℒ/∂image` — in one dispatch of one thread per
//! (item, path, parameter). Every item is traced through its own top-level
//! tree over the shared bottom-level ones, in its own frame, so an item
//! renders exactly as it would alone: no offsets, nothing of the other
//! items in view. Per item it returns `Σ_lanes δL · ∂L/∂φ` like the CPU
//! term, from the same paths (SplitMix64, `Rng::new(seed, i)`), in f32.

use super::*;
use crate::interior::Tangents;
use crate::vis::{BatchItem, RIG_H};

const POSE: &str = include_str!("interior.wgsl");

/// One staged item: its packed records.
struct Staged {
    seed: u64,
    tlas: (Vec<irys_core::FlatTlasNode>, Vec<u32>),
    inst: Vec<[f32; 4]>,
    tow: Vec<[f32; 4]>,
    tan: Vec<[f32; 4]>,
    cam: Vec<[f32; 4]>,
    dl: Vec<f32>,
}

/// The batched device interior term. Build once per scene (its
/// bottom-level trees and sizes); [`push`](Self::push) items, then
/// [`run`](Self::run).
pub struct GpuInterior {
    ctx: &'static GpuContext,
    np: usize,
    nodes: Vec<[f32; 4]>,
    ids: Vec<u32>,
    geo: Vec<[f32; 4]>,
    /// (root node, first prim record) per bottom-level tree.
    roots: Vec<(u32, u32)>,
    pipe: wgpu::ComputePipeline,
    staged: Vec<Staged>,
    /// Host time staging items since the last run, and the last run's
    /// (pack, upload, dispatch, read back).
    pub timing: (std::time::Duration, std::time::Duration),
}

impl GpuInterior {
    /// For `scene` (as built: its trees, sizes, sky) and `np` parameters.
    pub fn new(ctx: &'static GpuContext, scene: &Scene, np: usize) -> Self {
        assert!(np >= 1 && np <= crate::interior::MAXP, "{np} parameters");
        assert!(scene.lights().is_empty(), "the interior term does not handle emitters yet");
        assert!(scene.splats().is_none() && scene.points().is_none(), "image mode, no splats");
        assert!(
            !scene.qmc && !scene.spectral_is && scene.roulette.is_none() && scene.restir.is_none() && scene.guide.is_none(),
            "the interior term draws SplitMix64, uniform wavelengths, no roulette, ReSTIR or guiding"
        );
        assert!(scene.diffuse_bands.is_none(), "grey diffuse albedo only");
        for b in &scene.blas {
            let o = b.geometry();
            assert!(o.analytic().prims().is_empty(), "interior term: triangles only");
            assert!(o.mesh().normals().is_empty(), "interior term on the device: flat normals only");
        }
        let (nodes, ids, geo, layout) = pack(scene);
        let mut roots = vec![(NONE, NONE); scene.blas.len()];
        for (m, i) in scene.tlas.instances().iter().enumerate() {
            let r = geo[layout.inst_base as usize + 4 * m + 3];
            roots[scene.placements[i.payload()].blas] = (r[0].to_bits(), r[1].to_bits());
        }
        let geo = geo[..layout.inst_base as usize].to_vec();
        let dev = &ctx.device;
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pose interior"),
            source: wgpu::ShaderSource::Wgsl(
                wavefront_src(false, &format!("{RESTIR}\n{GUIDE}\n{COMPACT}\n{}\n{POSE}", sobol_offsets())).into(),
            ),
        });
        let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("interior"),
            layout: None,
            module: &module,
            entry_point: Some("interior"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { ctx, np, nodes, ids, geo, roots, pipe, staged: Vec::new(), timing: Default::default() }
    }

    /// Stage an item: `scene` posed as it is now, `tan` its tangents (the
    /// camera in `tan.cam`), its frame `seed` and `∂ℒ/∂image`.
    pub fn push(&mut self, scene: &Scene, tan: &Tangents, seed: u64, d_img: &[f64]) {
        assert_eq!(tan.np, self.np, "parameters");
        let t0 = std::time::Instant::now();
        let np = self.np;
        let tlas = scene.tlas.flatten();
        let row = |t: &irys_core::Transform, r: usize| {
            let m = &t.matrix;
            [m.get(r, 0) as f32, m.get(r, 1) as f32, m.get(r, 2) as f32, m.get(r, 3) as f32]
        };
        let mut inst = Vec::new();
        for i in scene.tlas.instances() {
            let k = i.payload();
            let place = &scene.placements[k];
            let inv = i.to_world().inverse().expect("placed, so invertible");
            let w = i.to_world();
            let (root, base) = self.roots[place.blas];
            assert!(root != NONE, "a bottom-level tree the scene was built without");
            inst.extend([
                row(&inv, 0),
                row(&inv, 1),
                row(&inv, 2),
                [f32::from_bits(root), f32::from_bits(base), place.albedo as f32, if place.checker { 1.0 } else { 0.0 }],
                row(w, 0),
                row(w, 1),
                row(w, 2),
                [f32::from_bits(k as u32), 0.0, 0.0, 0.0],
            ]);
        }
        let (mut tow, mut tanr) = (Vec::new(), Vec::new());
        for (k, p) in scene.placements.iter().enumerate() {
            let m = &p.to_world;
            tow.extend([row(m, 0), row(m, 1), row(m, 2)]);
            for j in 0..np {
                match (tan.shifted(k), tan.omega(k)) {
                    (Some(sh), Some(om)) => {
                        let (a, b) = (&sh[j][0].matrix, &sh[j][1].matrix);
                        for r in 0..3 {
                            tanr.push(std::array::from_fn(|c| {
                                ((a.get(r, c) - b.get(r, c)) / (2.0 * RIG_H)) as f32
                            }));
                        }
                        for r in 0..3 {
                            let w = om[j][r];
                            tanr.push([w[0] as f32, w[1] as f32, w[2] as f32, 0.0]);
                        }
                    }
                    _ => tanr.extend([[0.0; 4]; 6]),
                }
            }
        }
        let c = &tan.cam;
        let v4 = |v: &crate::interior::V3, w: f32| {
            let x = v.v();
            [x.x as f32, x.y as f32, x.z as f32, w]
        };
        let d4 = |v: &crate::interior::V3, j: usize, w: f32| {
            let x = v.d(j);
            [x.x as f32, x.y as f32, x.z as f32, w]
        };
        let mut cam = vec![
            v4(&c.eye, c.tan_half.v as f32),
            v4(&c.forward, 0.0),
            v4(&c.right, 0.0),
            v4(&c.up, 0.0),
        ];
        for j in 0..np {
            cam.extend([
                d4(&c.eye, j, c.tan_half.d[j] as f32),
                d4(&c.forward, j, 0.0),
                d4(&c.right, j, 0.0),
                d4(&c.up, j, 0.0),
            ]);
        }
        assert_eq!(d_img.len(), scene.size.0 * scene.size.1 * 3, "∂ℒ/∂image per pixel channel");
        let dl = d_img.iter().map(|&x| x as f32).collect();
        self.staged.push(Staged { seed, tlas, inst, tow, tan: tanr, cam, dl });
        self.timing.0 += t0.elapsed();
    }

    /// Items staged.
    pub fn len(&self) -> usize {
        self.staged.len()
    }

    /// Whether none are staged.
    pub fn is_empty(&self) -> bool {
        self.staged.is_empty()
    }

    /// Every staged item's interior term `∂ℒ/∂φ` (`np` each), in staging
    /// order; the stage is cleared.
    pub fn run(&mut self, scene: &Scene, theta: &[f64; PARAMS]) -> Vec<Vec<f64>> {
        let t0 = std::time::Instant::now();
        let items = std::mem::take(&mut self.staged);
        let nb = items.len();
        if nb == 0 {
            return Vec::new();
        }
        let np = self.np;
        let (mut nodes, mut ids, mut geo) = (self.nodes.clone(), self.ids.clone(), self.geo.clone());
        let mut head: Vec<[u32; 4]> = Vec::with_capacity(nb);
        let (mut tow, mut tan, mut cam, mut dl) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for it in &items {
            let (flat, inst) = &it.tlas;
            let depth = irys_gpu::geometry::tree_depth(flat);
            assert!(depth + 4 <= 32, "top-level tree {depth} deep: the WGSL stack holds 32");
            let (base, first) = ((nodes.len() / 2) as u32, ids.len() as u32);
            for &(b, leaf, a, c) in flat {
                let (a, c) = if leaf { (a + first, c | LEAF) } else { (a + base, c + base) };
                nodes.push([b.min.x as f32, b.min.y as f32, b.min.z as f32, f32::from_bits(a)]);
                nodes.push([b.max.x as f32, b.max.y as f32, b.max.z as f32, f32::from_bits(c)]);
            }
            ids.extend_from_slice(inst);
            head.push([it.seed as u32, (it.seed >> 32) as u32, base, geo.len() as u32]);
            geo.extend_from_slice(&it.inst);
            tow.extend_from_slice(&it.tow);
            tan.extend_from_slice(&it.tan);
            cam.extend_from_slice(&it.cam);
            dl.extend_from_slice(&it.dl);
        }
        let paths = scene.paths() as u32;
        let p64 = paths.div_ceil(WG) * WG;
        let groups = nb as u32 * np as u32 * p64 / WG;
        let params = Params {
            size: [scene.size.0 as u32, scene.size.1 as u32],
            spp: scene.spp as u32,
            nw: scene.wavelengths as u32,
            total: paths,
            albedo: scene.floor_albedo as f32,
            alpha: scene.frozen_alpha.unwrap_or(theta[0]) as f32,
            checker: scene.floor_checker.unwrap_or(0.0) as f32,
            nee: scene.nee as u32,
            sun: {
                let e = &scene.env;
                [e.sun.x as f32, e.sun.y as f32, e.sun.z as f32, e.kappa as f32]
            },
            env: {
                let e = &scene.env;
                let k = e.kappa;
                let vmf = k / (2.0 * std::f64::consts::PI * (1.0 - (-2.0 * k).exp()));
                [e.sun_radiance as f32, e.sky as f32, e.sun_pick() as f32, vmf as f32]
            },
            gres2: [scene.depth as u32, 0, 0, 0],
            pixels: (scene.size.0 * scene.size.1) as u32,
            resp: {
                let k = (irys_light::spectrum::LAMBDA_MAX_NM - irys_light::spectrum::LAMBDA_MIN_NM)
                    / (scene.spp * scene.wavelengths) as f64;
                let r = irys_light::spectrum::RESPONSE_NORM;
                [(r[0] * k) as f32, (r[1] * k) as f32, (r[2] * k) as f32, 0.0]
            },
            ..bytemuck::Zeroable::zeroed()
        };
        let cfg: [[f32; 4]; 2] = [
            std::array::from_fn(|k| theta[k] as f32),
            [
                f32::from_bits(scene.placements.len() as u32),
                f32::from_bits(np as u32),
                f32::from_bits(p64),
                f32::from_bits(nb as u32),
            ],
        ];
        let dev = &self.ctx.device;
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let buf = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            let b = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (bytes.len() as u64).max(16).next_multiple_of(16),
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.ctx.queue.write_buffer(&b, 0, bytes);
            b
        };
        let st = wgpu::BufferUsages::STORAGE;
        let un = wgpu::BufferUsages::UNIFORM;
        let b_params = buf("pose params", bytemuck::bytes_of(&params), un);
        let b_nodes = buf("pose nodes", bytemuck::cast_slice(&nodes), st);
        let b_ids = buf("pose ids", bytemuck::cast_slice(&ids), st);
        let b_geo = buf("pose geo", bytemuck::cast_slice(&geo), st);
        let b_head = buf("pose items", bytemuck::cast_slice(&head), st);
        let b_tow = buf("pose to-world", bytemuck::cast_slice(&tow), st);
        let b_tan = buf("pose tangents", bytemuck::cast_slice(&tan), st);
        let b_cam = buf("pose cameras", bytemuck::cast_slice(&cam), st);
        let b_dl = buf("pose adjoints", bytemuck::cast_slice(&dl), st);
        let b_cfg = buf("pose cfg", bytemuck::cast_slice(&cfg), un);
        // `lambdas_u` reads the wavelength table (unused: uniform wavelengths).
        let b_qtab = buf("pose qtab", bytemuck::cast_slice(&sampler_tables()), st);
        // Whole rows only: the kernel's flat index is gid.x + gid.y · 64 · gx;
        // the last row's spare workgroups find no item and write a 0.
        let gx = groups.min(65535);
        let gy = groups.div_ceil(gx);
        let part_bytes = (gx * gy) as u64 * 4;
        let b_part = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pose partials"),
            size: part_bytes.max(16),
            usage: st | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = bind_with(
            dev,
            &self.pipe,
            &[
                (0, &b_params),
                (23, &b_nodes),
                (24, &b_ids),
                (25, &b_geo),
                (80, &b_head),
                (81, &b_tow),
                (82, &b_tan),
                (83, &b_cam),
                (84, &b_dl),
                (85, &b_part),
                (86, &b_cfg),
                (56, &b_qtab),
            ],
            None,
        );
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pose readback"),
            size: part_bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            cp.set_pipeline(&self.pipe);
            cp.set_bind_group(0, &group, &[]);
            cp.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(&b_part, 0, &staging, 0, part_bytes);
        self.ctx.queue.submit([enc.finish()]);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("irys-diff gpu pose interior: {e}");
        }
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        loop {
            dev.poll(wgpu::PollType::wait_indefinitely()).expect("device lost");
            match rx.try_recv() {
                Ok(r) => break r.expect("map failed"),
                Err(std::sync::mpsc::TryRecvError::Empty) => std::thread::yield_now(),
                Err(e) => panic!("map: {e}"),
            }
        }
        let part = bytemuck::cast_slice::<u8, f32>(&slice.get_mapped_range().expect("mapped"))[..groups as usize].to_vec();
        staging.unmap();
        self.timing.1 = t0.elapsed();
        let per = (p64 / WG) as usize;
        (0..nb)
            .map(|b| {
                (0..np)
                    .map(|j| {
                        let s = (b * np + j) * per;
                        part[s..s + per].iter().map(|&x| x as f64).sum()
                    })
                    .collect()
            })
            .collect()
    }
}

/// The seed item `b` of a batch at `seed` draws with: [`vis::boundary_batch`]'s.
pub fn item_seed(seed: u64, b: usize) -> u64 {
    seed ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// The interior term of every item of a batch (rig poses, cameras), one
/// dispatch: `pose_vjp_batch`'s second half beside
/// [`crate::vis::boundary_batch`]. Item `b` is traced at
/// [`item_seed`]`(seed, b)`. `scene`'s camera is left as it came; the
/// items' poses stay applied (the last item's).
pub fn interior_batch(
    gi: &mut GpuInterior,
    scene: &mut Scene,
    items: &[BatchItem],
    theta: &[f64; PARAMS],
    seed: u64,
) -> Vec<Vec<f64>> {
    let cam0 = scene.camera();
    for (b, it) in items.iter().enumerate() {
        it.rig.pose(scene, it.phi);
        let (e, f, r, u, t) = it.camera;
        scene.set_camera(e, f, r, u, t);
        let tan = Tangents::rig(scene, it.rig, it.phi);
        gi.push(scene, &tan, item_seed(seed, b), it.d_img);
    }
    let (e, f, r, u, t) = cam0;
    scene.set_camera(e, f, r, u, t);
    gi.run(scene, theta)
}
