//! A batch of robot cameras path-traced on the GPU, the same code native
//! (Metal, Vulkan) and in the browser (WebGPU): irys-gpu's WGSL path tracer
//! (`RayTracePipeline`: NEE + MIS over area lights and the sky, GGX and
//! Lambert, Russian roulette), which fits WebGPU's 10 storage buffers per
//! stage. irys-diff's wavefront (`GpuPrb`) binds 13+, so it can't run in a
//! browser.
//!
//! Each env is its own resident scene (a floor and a walking box robot under
//! a softbox and the sky, analytic boxes) seen by its own camera. A frame is
//! one pass per env into that env's texture, all submitted back to back,
//! nothing read back. Stylisation and edge lines are off: the image is the
//! path-traced radiance, tonemapped to RGBA8 by the pipeline.

use irys_gpu::{
    AnalyticGeometry, AnalyticPrim, GpuAreaLight, GpuCamera, GpuContext, GpuMaterial,
    GpuRenderState, RayTracePipeline, ResidentScene, SceneRef, wgpu,
};

fn materials(tone: f32) -> Vec<GpuMaterial> {
    vec![
        GpuMaterial::with_color(0.55, 0.55, 0.52),
        GpuMaterial::metal(0.85, 0.8, 0.7, 0.3),
        GpuMaterial::with_color(0.85, 0.85, 0.85),
        GpuMaterial::with_color(tone, 0.35, 1.0 - tone),
    ]
}

/// Env `e`'s robot at time `t` as boxes: legs and arms swing, the body bobs
/// and drifts.
fn robot(e: usize, t: f64) -> AnalyticGeometry {
    let ph = t * 3.0 + e as f64 * 0.7;
    let s = (0.18 * ph.sin()) as f32;
    let bob = (0.03 * (2.0 * ph).cos()) as f32;
    let x0 = (0.4 * (0.3 * t + e as f64).sin()) as f32;
    let b = |c: [f32; 3], h: [f32; 3], m: u32| AnalyticPrim::aabb([c[0] + x0, c[1], c[2]], h, m);
    AnalyticGeometry {
        prims: vec![
            AnalyticPrim::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0),
            b([0.0, 0.0, 1.15 + bob], [0.24, 0.14, 0.32], 1),
            b([0.0, 0.0, 1.62 + bob], [0.13, 0.13, 0.13], 2),
            b([-0.34, s, 1.12 + bob], [0.06, 0.06, 0.3], 3),
            b([0.34, -s, 1.12 + bob], [0.06, 0.06, 0.3], 3),
            b([-0.12, -s, 0.42 + bob], [0.08, 0.08, 0.4], 3),
            b([0.12, s, 0.42 + bob], [0.08, 0.08, 0.4], 3),
        ],
    }
}

/// Env `e`'s camera at time `t`, orbiting its robot.
fn camera(e: usize, t: f64, (w, h): (u32, u32)) -> GpuCamera {
    let a = -1.57 + 0.6 * (0.2 * t + e as f64 * 0.37).sin();
    let eye = [(2.3 * a.cos()) as f32, (2.3 * a.sin()) as f32, 1.5];
    GpuCamera::new(
        eye,
        [0.0, 0.0, 0.95],
        [0.0, 0.0, 1.0],
        55f32.to_radians(),
        w,
        h,
    )
}

fn softbox() -> GpuAreaLight {
    GpuAreaLight {
        center: [1.0, -1.5, 3.2, 0.0],
        u: [0.6, 0.0, 0.0, 0.0],
        v: [0.0, 0.6, 0.0, 0.0],
        emission: [12.0, 11.5, 10.5, 0.0],
    }
}

/// N envs, one camera each, `w × h` per camera.
pub struct Batch {
    pub envs: usize,
    pub size: (u32, u32),
    pub depth: u32,
    pipe: RayTracePipeline,
    scenes: Vec<ResidentScene>,
    mats: Vec<Vec<GpuMaterial>>,
    targets: Vec<wgpu::Texture>,
    views: Vec<wgpu::TextureView>,
}

impl Batch {
    pub fn new(ctx: &GpuContext, envs: usize, (w, h): (u32, u32), depth: u32) -> Self {
        let pipe = RayTracePipeline::new(ctx, &AnalyticGeometry::module()).expect("pipeline");
        let lights = [softbox()];
        let mats: Vec<_> = (0..envs)
            .map(|e| materials(0.2 + 0.6 * ((e * 7 % 11) as f32 / 10.0)))
            .collect();
        let scenes = (0..envs)
            .map(|e| {
                let g = robot(e, 0.0);
                let sc = SceneRef {
                    geometry: &g,
                    materials: &mats[e],
                    lights: &lights,
                    environment: None,
                };
                pipe.resident_scene(ctx, sc, w, h)
            })
            .collect();
        let targets: Vec<_> = (0..envs)
            .map(|_| {
                ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("batch camera"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
            })
            .collect();
        let views = targets
            .iter()
            .map(|t| t.create_view(&Default::default()))
            .collect();
        Self {
            envs,
            size: (w, h),
            depth,
            pipe,
            scenes,
            mats,
            targets,
            views,
        }
    }

    /// Every robot moved to time `t`, then one path-traced frame of every
    /// camera into its env's texture; submitted, not waited on.
    pub fn step(&mut self, ctx: &GpuContext, t: f64) {
        let lights = [softbox()];
        let mut st = GpuRenderState::new(1);
        st.max_depth = self.depth;
        st.enable_edges = 0;
        st.stylize = 0;
        st.ground_enabled = 0;
        st.light_count = 1;
        st.background_mode = irys_gpu::BACKGROUND_ENVIRONMENT;
        for e in 0..self.envs {
            let g = robot(e, t);
            let sc = SceneRef {
                geometry: &g,
                materials: &self.mats[e],
                lights: &lights,
                environment: None,
            };
            self.scenes[e].update_scene(ctx, sc);
            let cam = camera(e, t, self.size);
            self.pipe
                .render_resident_into(ctx, &mut self.scenes[e], &cam, st, &self.views[e]);
        }
    }

    /// Env `e`'s last frame (RGBA8, `w × h`).
    pub fn target(&self, e: usize) -> &wgpu::Texture {
        &self.targets[e]
    }

    /// Copy every env's last frame into a fresh mappable buffer (rows
    /// padded to 256 bytes); map it, then [`Batch::unpack`].
    pub fn copy_out(&self, ctx: &GpuContext) -> wgpu::Buffer {
        let (w, h) = self.size;
        let row = Self::row(w);
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("batch readback"),
            size: (row * h) as u64 * self.envs as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        for (e, t) in self.targets.iter().enumerate() {
            enc.copy_texture_to_buffer(
                t.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: (row * h) as u64 * e as u64,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        ctx.queue.submit(Some(enc.finish()));
        buf
    }

    /// [`Batch::copy_out`]'s mapped bytes as tight RGBA8, cameras stacked
    /// vertically (`w × h·N`).
    pub fn unpack(&self, m: &[u8]) -> Vec<u8> {
        let (w, h) = self.size;
        let row = Self::row(w) as usize;
        let mut out = Vec::with_capacity((w * h * 4) as usize * self.envs);
        for r in 0..h as usize * self.envs {
            out.extend_from_slice(&m[r * row..r * row + w as usize * 4]);
        }
        out
    }

    fn row(w: u32) -> u32 {
        (w * 4).div_ceil(256) * 256
    }
}
