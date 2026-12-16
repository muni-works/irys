#![warn(missing_docs)]

//! Robot camera sensors at simulation rate.
//!
//! A [`Sensor`] holds a scene of textured triangles (behind a BVH) and a set
//! of calibrated lenses resident on the GPU. One [`Sensor::render`] call
//! ray-casts any number of cameras in **one dispatch** and reads back only
//! their exposed 8-bit luma: the whole sensor model — lens distortion (a
//! precomputed per-sub-pixel ray table), area sampling (`ss × ss` rays per
//! pixel), procedural surface texture, gain, read noise and quantisation —
//! runs on the device.
//!
//! It is the fast path next to irys-splat for the case a sim needs: many
//! cheap frames of a known scene for the robot's own vision code, not a
//! photoreal image. Surfaces are flat-lit albedo (no lighting yet).
//!
//! **Pose contract** (as `ipse-irys-eyes`): a camera is world → optical
//! camera, `X_cam = r X_world + t`, `r` row-major, optical axes x right,
//! y down, z forward.

use irys_core::{Bvh, Geometry, TriMesh};
use irys_gpu::GpuContext;
use wgpu::util::DeviceExt;

/// A textured surface frame: texture coordinates of a point `p` are
/// `((p − o)·a, (p − o)·b)` in metres; grey is `bright + amp · noise`.
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    /// Texture origin.
    pub o: [f32; 3],
    /// Unit in-plane axis for the first texture coordinate.
    pub a: [f32; 3],
    /// Unit in-plane axis for the second texture coordinate.
    pub b: [f32; 3],
    /// Mean albedo (0..1).
    pub bright: f32,
    /// Texture contrast (1 = three octaves of value noise at full swing).
    pub amp: f32,
    /// Texture seed.
    pub seed: u32,
}

/// A triangle on a [`Surface`].
#[derive(Clone, Copy, Debug)]
pub struct Tri {
    /// Corners, world metres.
    pub v: [[f32; 3]; 3],
    /// Index into the surfaces.
    pub surface: u32,
}

/// A pinhole with two radial terms, as a stereo calibration stores it.
#[derive(Clone, Copy, Debug)]
pub struct Lens {
    /// Image size, px. `width` must be a multiple of 4.
    pub width: u32,
    #[allow(missing_docs)]
    pub height: u32,
    #[allow(missing_docs)]
    pub fx: f64,
    #[allow(missing_docs)]
    pub fy: f64,
    #[allow(missing_docs)]
    pub cx: f64,
    #[allow(missing_docs)]
    pub cy: f64,
    #[allow(missing_docs)]
    pub k1: f64,
    #[allow(missing_docs)]
    pub k2: f64,
}

/// Exposure and sampling, shared by every camera of a sensor.
#[derive(Clone, Copy, Debug)]
pub struct Exposure {
    /// Linear gain before quantisation.
    pub gain: f32,
    /// Read noise, grey levels.
    pub sigma: f32,
    /// Sub-pixel grid per pixel side.
    pub ss: u32,
    /// Albedo where a ray hits nothing.
    pub background: f32,
}

impl Default for Exposure {
    fn default() -> Self {
        Self { gain: 1.0, sigma: 1.5, ss: 2, background: 0.12 }
    }
}

/// One camera of a batch.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// World → camera rotation, row-major.
    pub r: [f64; 9],
    /// World → camera translation.
    pub t: [f64; 3],
    /// Which lens.
    pub lens: u32,
    /// Read-noise seed.
    pub seed: u32,
}

/// Errors.
#[derive(Debug)]
pub enum Error {
    /// No GPU.
    Gpu(String),
    /// Lenses must share one size, width a multiple of 4.
    Lens(String),
    /// Readback failed.
    Map,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    width: u32,
    height: u32,
    ncams: u32,
    ss: u32,
    bg: f32,
    gain: f32,
    sigma: f32,
    max_t: f32,
}

/// The resident sensor: scene, lenses, pipeline and the batch buffers.
pub struct Sensor {
    ctx: &'static GpuContext,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    nodes: wgpu::Buffer,
    tris: wgpu::Buffer,
    surfs: wgpu::Buffer,
    rays: wgpu::Buffer,
    exposure: Exposure,
    width: u32,
    height: u32,
    batch: Option<Batch>,
    /// Triangles resident.
    pub triangles: usize,
}

struct Batch {
    n: usize,
    params: wgpu::Buffer,
    cams: wgpu::Buffer,
    out: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

/// Undistorted normalised coordinates of the ray through each sub-pixel of
/// `l`, `ss × ss` per pixel (fixed-point inverse of the radial model).
pub fn ray_table(l: &Lens, ss: u32) -> Vec<[f32; 2]> {
    let (sw, sh) = (l.width * ss, l.height * ss);
    let mut out = Vec::with_capacity((sw * sh) as usize);
    for v in 0..sh {
        for u in 0..sw {
            let (pu, pv) = ((u as f64 + 0.5) / ss as f64 - 0.5, (v as f64 + 0.5) / ss as f64 - 0.5);
            let (xd, yd) = ((pu - l.cx) / l.fx, (pv - l.cy) / l.fy);
            let (mut x, mut y) = (xd, yd);
            for _ in 0..12 {
                let r2 = x * x + y * y;
                let k = 1.0 + l.k1 * r2 + l.k2 * r2 * r2;
                x = xd / k;
                y = yd / k;
            }
            out.push([x as f32, y as f32]);
        }
    }
    out
}

impl Sensor {
    /// Upload `tris` on `surfaces` and the `lenses` (all one size).
    pub fn new(surfaces: &[Surface], tris: &[Tri], lenses: &[Lens], exposure: Exposure) -> Result<Self, Error> {
        let ctx = GpuContext::get().map_or_else(|| GpuContext::init_blocking().map_err(|e| Error::Gpu(format!("{e:?}"))), Ok)?;
        let l0 = *lenses.first().ok_or(Error::Lens("no lens".into()))?;
        if l0.width % 4 != 0 || lenses.iter().any(|l| l.width != l0.width || l.height != l0.height) {
            return Err(Error::Lens("one size for every lens, width a multiple of 4".into()));
        }
        // BVH over the triangles (irys-core), flattened for the GPU
        let pos: Vec<irys_core::math::Point3> = tris.iter().flat_map(|t| t.v.iter().map(|p| irys_core::math::Point3::new(p[0] as f64, p[1] as f64, p[2] as f64))).collect();
        let idx: Vec<u32> = (0..pos.len() as u32).collect();
        let mesh = TriMesh::new(pos, vec![], &idx);
        assert_eq!(mesh.len(), tris.len());
        let bvh = Bvh::build(mesh);
        let (flat, order) = bvh.flatten();
        let mut nodes: Vec<[f32; 4]> = Vec::with_capacity(2 * flat.len());
        for (bb, leaf, a, b) in &flat {
            let b = if *leaf { b | 0x8000_0000 } else { *b };
            nodes.push([bb.min.x as f32, bb.min.y as f32, bb.min.z as f32, f32::from_bits(*a)]);
            nodes.push([bb.max.x as f32, bb.max.y as f32, bb.max.z as f32, f32::from_bits(b)]);
        }
        let mut tv: Vec<[f32; 4]> = Vec::with_capacity(3 * tris.len());
        for &i in &order {
            let t = &tris[i as usize];
            tv.push([t.v[0][0], t.v[0][1], t.v[0][2], f32::from_bits(t.surface)]);
            tv.push([t.v[1][0], t.v[1][1], t.v[1][2], 0.0]);
            tv.push([t.v[2][0], t.v[2][1], t.v[2][2], 0.0]);
        }
        let sv: Vec<[f32; 4]> = surfaces
            .iter()
            .flat_map(|s| [[s.o[0], s.o[1], s.o[2], s.bright], [s.a[0], s.a[1], s.a[2], s.amp], [s.b[0], s.b[1], s.b[2], f32::from_bits(s.seed)]])
            .collect();
        let rays: Vec<[f32; 2]> = lenses.iter().flat_map(|l| ray_table(l, exposure.ss)).collect();
        let d = &ctx.device;
        let buf = |label: &str, bytes: &[u8]| {
            // wgpu refuses zero-sized bindings
            let pad = [0u8; 16];
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: if bytes.is_empty() { &pad } else { bytes }, usage: wgpu::BufferUsages::STORAGE })
        };
        let nodes_b = buf("sensor nodes", bytemuck::cast_slice(&nodes));
        let tris_b = buf("sensor tris", bytemuck::cast_slice(&tv));
        let surfs_b = buf("sensor surfaces", bytemuck::cast_slice(&sv));
        let rays_b = buf("sensor rays", bytemuck::cast_slice(&rays));
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("irys-sensor"), source: wgpu::ShaderSource::Wgsl(include_str!("sensor.wgsl").into()) });
        let entry = |b: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("irys-sensor"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, ro),
                entry(2, ro),
                entry(3, ro),
                entry(4, ro),
                entry(5, ro),
                entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("irys-sensor"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("irys-sensor"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self { ctx, pipeline, layout, nodes: nodes_b, tris: tris_b, surfs: surfs_b, rays: rays_b, exposure, width: l0.width, height: l0.height, batch: None, triangles: tris.len() })
    }

    /// Image size every lens shares.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn batch(&mut self, n: usize) -> &Batch {
        if self.batch.as_ref().is_none_or(|b| b.n != n) {
            let d = &self.ctx.device;
            let px = (self.width * self.height) as u64;
            let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("sensor params"), size: std::mem::size_of::<Params>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let cams = d.create_buffer(&wgpu::BufferDescriptor { label: Some("sensor cams"), size: 64 * n as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let out = d.create_buffer(&wgpu::BufferDescriptor { label: Some("sensor out"), size: px * n as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let readback = d.create_buffer(&wgpu::BufferDescriptor { label: Some("sensor readback"), size: px * n as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("irys-sensor"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.nodes.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.tris.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.surfs.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.rays.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: cams.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: out.as_entire_binding() },
                ],
            });
            self.batch = Some(Batch { n, params, cams, out, readback, bind });
        }
        self.batch.as_ref().unwrap()
    }

    /// Render `cams` in one dispatch: each camera's exposed luma, row-major
    /// `width × height` bytes, concatenated in order.
    pub fn render(&mut self, cams: &[Camera]) -> Result<Vec<u8>, Error> {
        if cams.is_empty() {
            return Ok(vec![]);
        }
        let (w, h, e) = (self.width, self.height, self.exposure);
        let ctx = self.ctx;
        self.batch(cams.len());
        let b = self.batch.as_ref().unwrap();
        let p = Params { width: w, height: h, ncams: cams.len() as u32, ss: e.ss, bg: e.background, gain: e.gain, sigma: e.sigma, max_t: 1e4 };
        ctx.queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&p));
        let cv: Vec<[f32; 4]> = cams
            .iter()
            .flat_map(|c| {
                let r = c.r.map(|v| v as f32);
                let t = c.t.map(|v| v as f32);
                [[r[0], r[1], r[2], t[0]], [r[3], r[4], r[5], t[1]], [r[6], r[7], r[8], t[2]], [f32::from_bits(c.lens), f32::from_bits(c.seed), 0.0, 0.0]]
            })
            .collect();
        ctx.queue.write_buffer(&b.cams, 0, bytemuck::cast_slice(&cv));
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("irys-sensor") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("irys-sensor"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &b.bind, &[]);
            pass.dispatch_workgroups((w / 4).div_ceil(8), h.div_ceil(8), cams.len() as u32);
        }
        let bytes = (w * h) as u64 * cams.len() as u64;
        enc.copy_buffer_to_buffer(&b.out, 0, &b.readback, 0, bytes);
        ctx.queue.submit([enc.finish()]);
        let slice = b.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        loop {
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|_| Error::Map)?;
            match rx.try_recv() {
                Ok(Ok(())) => break,
                Ok(Err(_)) | Err(std::sync::mpsc::TryRecvError::Disconnected) => return Err(Error::Map),
                Err(std::sync::mpsc::TryRecvError::Empty) => std::thread::yield_now(),
            }
        }
        let data = slice.get_mapped_range().map_err(|_| Error::Map)?.to_vec();
        b.readback.unmap();
        Ok(data)
    }
}

/// A rectangle `o + s·a + t·b`, `s ∈ [0, la]`, `t ∈ [0, lb]`, as two
/// triangles on `surface` (whose frame should be `o, a, b`).
pub fn quad(o: [f32; 3], a: [f32; 3], b: [f32; 3], la: f32, lb: f32, surface: u32) -> [Tri; 2] {
    let p = |s: f32, t: f32| std::array::from_fn(|k| o[k] + s * a[k] + t * b[k]);
    let (p00, p10, p11, p01) = (p(0.0, 0.0), p(la, 0.0), p(la, lb), p(0.0, lb));
    [Tri { v: [p00, p10, p11], surface }, Tri { v: [p00, p11, p01], surface }]
}
