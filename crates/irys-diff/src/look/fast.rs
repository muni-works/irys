//! Fast training RGB: the eye's tricks for seeing with few photons.
//!
//! [`FastRgb::render`] turns the batch path tracer's 1–4 spp into an image a
//! policy can use, all on the device:
//!
//! - **Fovea.** Pixels outside `fovea.1` half-heights of the centre take at
//!   most `fovea.0` samples, ramping up to the full spp inside it.
//! - **Split channels.** Shading is path traced at half resolution; depth,
//!   normals and materials come crisp at full resolution from the sensor
//!   kernel, and steer the denoiser and the upsampling. The colour is divided
//!   out before filtering and multiplied back after, so edges and albedo stay
//!   sharp.
//! - **Temporal integration.** Each camera keeps a history at trace
//!   resolution; a pixel is reprojected into last frame's image by its depth
//!   and the cameras' poses and blended in when the depth and normal agree
//!   (an exponential average, at least `alpha_min` new).
//! - **Adaptation.** Per camera, the image is scaled to `exposure` over its
//!   mean log luminance, smoothed over frames.
//!
//! Forward only, like [`GpuLook::render_cameras`]: gradients come from
//! `gpu::GpuPrb`, which this does not touch.

use irys_gpu::wgpu;

use super::scene::Camera;
use super::scene_gpu::{GpuLook, Opts};
use super::sensor::{aov, map_read, Sensor};

/// What [`FastRgb`] does.
#[derive(Debug, Clone, Copy)]
pub struct FastOpts {
    /// Path-tracer options: spp is the fovea's (and the whole frame's, if no
    /// fovea), max bounces, regen.
    pub trace: Opts,
    /// Path trace at half resolution, upsampled against the full-resolution
    /// G-buffer.
    pub half: bool,
    /// `(samples outside, radius in half-heights)`; `None`: everywhere `spp`.
    pub fovea: Option<(u32, f32)>,
    /// Reproject and blend last frame's history.
    pub temporal: bool,
    /// The least weight a new frame gets (0.1: about 10 frames of memory).
    pub alpha_min: f32,
    /// À-trous passes (steps 1, 2, 4, …); 0: no spatial filter.
    pub atrous: u32,
    /// Adaptation: the key the mean log luminance is scaled to (0.18), and
    /// how fast it follows (share of the new frame); `None`: linear radiance.
    pub exposure: Option<(f32, f32)>,
}

impl Default for FastOpts {
    fn default() -> Self {
        Self {
            trace: Opts { spp: 2, max_bounces: 4, regen: 2, ..Opts::default() },
            half: true,
            fovea: Some((1, 0.6)),
            temporal: true,
            alpha_min: 0.1,
            atrous: 3,
            exposure: Some((0.18, 0.1)),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FastParams {
    size: [u32; 4],
    info: [u32; 4],
    par: [f32; 4],
}

const FL_TEMPORAL: u32 = 1;
const FL_HISTORY: u32 = 2;
const FL_TB: u32 = 4;
const SLOT: u64 = 256;
const SLOTS: u64 = 64;

/// The fast RGB path for a fixed set of cameras (`n` per frame, in the same
/// order every frame: camera `i` keeps camera `i`'s history).
pub struct FastRgb {
    o: FastOpts,
    n: usize,
    chunk: usize,
    size: (u32, u32),
    tsize: (u32, u32),
    sensor: Sensor,
    /// Seconds spent so far: recording and submitting, waiting for the
    /// device and mapping the result, copying it out on the host.
    pub timing: [f64; 3],
    layout: wgpu::BindGroupLayout,
    pipes: [wgpu::ComputePipeline; 5],
    params: wgpu::Buffer,
    albedo: wgpu::Buffer,
    cams: [wgpu::Buffer; 2],
    hist: [wgpu::Buffer; 2],
    hg: [wgpu::Buffer; 2],
    tmp: [wgpu::Buffer; 2],
    out: wgpu::Buffer,
    read: wgpu::Buffer,
    expo: wgpu::Buffer,
    packed: wgpu::Buffer,
    read8: [wgpu::Buffer; 2],
    pending: std::collections::VecDeque<(usize, std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>)>,
    frame: u64,
}

impl FastRgb {
    /// For `n` cameras of `look`'s size.
    pub fn new(look: &GpuLook, n: usize, o: FastOpts) -> Self {
        let ctx = look.ctx();
        let dev = &ctx.device;
        let (w, h) = look.size();
        let size = (w as u32, h as u32);
        let tsize = if o.half { (size.0 / 2, size.1 / 2) } else { size };
        let chunk = n.min(look.batch_capacity()).max(1);
        let sensor = Sensor::new(look, (w, h), chunk);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("look fast"),
            source: wgpu::ShaderSource::Wgsl(include_str!("fast.wgsl").into()),
        });
        let ro = |b: u32| matches!(b, 1..=8 | 10);
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("look fast"),
            entries: &(0..17u32)
                .map(|b| wgpu::BindGroupLayoutEntry {
                    binding: b,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if b == 0 { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: ro(b) } },
                        has_dynamic_offset: b == 0,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>(),
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("look fast"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipes = ["resolve", "atrous", "upsample", "exposure", "pack8"].map(|e| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("look fast"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(e),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mk = |label: &str, bytes: u64, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: bytes.max(16), usage, mapped_at_creation: false });
        let tp = (tsize.0 * tsize.1) as u64;
        let fp = (size.0 * size.1) as u64;
        let nn = n as u64;
        let albedo = mk("look fast albedo", look.albedo.len().max(1) as u64 * 16, st);
        ctx.queue.write_buffer(&albedo, 0, bytemuck::cast_slice(&look.albedo));
        Self {
            o,
            n,
            chunk,
            size,
            tsize,
            sensor,
            timing: [0.0; 3],
            layout,
            pipes,
            params: mk("look fast params", SLOT * SLOTS, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            albedo,
            cams: [0, 1].map(|_| mk("look fast cameras", nn * 64, st)),
            // one global history (read as last frame's) and a chunk's worth
            // written this frame, copied back once the chunk is done: a
            // chunk's cameras read only their own history
            hist: [mk("look fast history", nn * tp * 8, st), mk("look fast history, chunk", chunk as u64 * tp * 8, st)],
            hg: [mk("look fast history g", nn * tp * 8, st), mk("look fast history g, chunk", chunk as u64 * tp * 8, st)],
            tmp: [0, 1].map(|_| mk("look fast filter", chunk as u64 * tp * 16, st)),
            out: mk("look fast out", chunk as u64 * fp * 16, st),
            read: mk("look fast readback", chunk as u64 * fp * 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            expo: mk("look fast exposure", nn * 4, st),
            packed: mk("look fast rgba8", nn * fp * 8, st),
            read8: [0, 1].map(|_| mk("look fast rgba8 readback", nn * fp * 8, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)),
            pending: Default::default(),
            frame: 0,
        }
    }

    /// Forget every camera's history (the next frame starts fresh).
    pub fn reset(&mut self) {
        self.frame = 0;
    }

    /// Cameras per device pass.
    pub fn chunk_len(&self) -> usize {
        self.chunk
    }

    /// The sensor whose G-buffer the last chunk used (DIST, INST, MAT,
    /// NORMAL of the last [`Self::render`]'s final chunk).
    pub fn sensor(&self) -> &Sensor {
        &self.sensor
    }

    /// One frame of all `n` cameras: linear Rec.709 (scaled by the
    /// adaptation, if on), camera-major, `w · h · 3` per camera.
    pub fn render(&mut self, look: &GpuLook, cams: &[Camera]) -> Vec<f32> {
        self.run(look, cams, Out::F32)
    }

    /// [`render`](Self::render) as a training loop takes an observation:
    /// sRGB RGBA8 (alpha 255) into `out` (`4 × cameras × pixels` bytes) and
    /// the G-buffer's distance (as [`Sensor::read_dist_into`], `aov::DIST`)
    /// into `dist` (`cameras × pixels`), both camera-major. Every chunk is
    /// packed on the device and both are read back in one map, no separate
    /// depth pass and a quarter of the f32 colour bytes.
    pub fn render_rgba8(&mut self, look: &GpuLook, cams: &[Camera], out: &mut [u8], dist: &mut [f32]) {
        let fp = (self.size.0 * self.size.1) as usize;
        assert_eq!(out.len(), cams.len() * fp * 4, "RGBA8 per pixel");
        assert_eq!(dist.len(), cams.len() * fp, "one distance per pixel");
        self.begin_rgba8(look, cams);
        self.end_rgba8(look, out, dist);
    }

    /// [`render_rgba8`](Self::render_rgba8) in two halves, for overlapping
    /// the host with the device: `begin` records and submits a frame and
    /// returns at once; `end` waits for the oldest frame begun and copies it
    /// out. Up to two frames in flight (scene and camera changes between
    /// them are queue-ordered, so each frame sees the state at its `begin`);
    /// the frames are those `render_rgba8` returns, bit for bit.
    pub fn begin_rgba8(&mut self, look: &GpuLook, cams: &[Camera]) {
        let _ = self.run(look, cams, Out::Read);
    }

    /// The oldest frame [`begin_rgba8`](Self::begin_rgba8) submitted,
    /// copied into `out` and `dist`.
    pub fn end_rgba8(&mut self, look: &GpuLook, out: &mut [u8], dist: &mut [f32]) {
        let fp = (self.size.0 * self.size.1) as usize;
        assert_eq!(out.len(), self.n * fp * 4, "RGBA8 per pixel");
        assert_eq!(dist.len(), self.n * fp, "one distance per pixel");
        self.end_rgba8_with(look, |c, d| {
            out.copy_from_slice(c);
            dist.copy_from_slice(d);
        });
    }

    /// The oldest frame begun, lent in place: `f` reads the colour and the
    /// distances straight out of the mapped readback (no host copy) and the
    /// slot is unmapped when it returns.
    pub fn end_rgba8_with<R>(&mut self, look: &GpuLook, f: impl FnOnce(&[u8], &[f32]) -> R) -> R {
        let fp = (self.size.0 * self.size.1) as usize;
        let (slot, rx) = self.pending.pop_front().expect("no frame begun");
        let t = std::time::Instant::now();
        let dev = &look.ctx().device;
        loop {
            match rx.try_recv() {
                Ok(r) => {
                    r.expect("map failed");
                    break;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    dev.poll(wgpu::PollType::wait_indefinitely()).expect("device lost");
                }
                Err(e) => panic!("map callback: {e}"),
            }
        }
        self.timing[1] += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let r = {
            let mapped = self.read8[slot].slice(..).get_mapped_range().expect("mapped");
            let (c, d) = mapped.split_at(self.n * fp * 4);
            f(c, bytemuck::cast_slice(&d[..self.n * fp * 4]))
        };
        self.read8[slot].unmap();
        self.timing[2] += t.elapsed().as_secs_f64();
        r
    }

    /// One frame of all cameras packed as [`render_rgba8`](Self::render_rgba8)
    /// packs it, left on the device: nothing is read back. The frame is
    /// [`device_frame`](Self::device_frame) once this returns, in queue
    /// order: work the caller submits to the same queue afterwards sees it,
    /// and the next `render_device` (or `begin_rgba8`) overwrites it only
    /// after that work. Bit for bit the frame `render_rgba8` returns.
    pub fn render_device(&mut self, look: &GpuLook, cams: &[Camera]) {
        let _ = self.run(look, cams, Out::Device);
    }

    /// The last frame packed on the device, for a consumer on the same
    /// device (a trainer's first layer) to read without a readback.
    /// Layout, camera-major, `fp = w · h` pixels per camera, `n` cameras:
    /// `n · fp` sRGB RGBA8 words (`unpack4x8unorm`, alpha 1), then `n · fp`
    /// distances as f32 bits (metres along the ray, `aov::DIST`).
    /// Usage: STORAGE | COPY_SRC | COPY_DST.
    pub fn device_frame(&self) -> &wgpu::Buffer {
        &self.packed
    }

    fn run(&mut self, look: &GpuLook, cams: &[Camera], out: Out) -> Vec<f32> {
        let packed = out != Out::F32;
        assert_eq!(cams.len(), self.n, "FastRgb renders the cameras it was built for");
        let ctx = look.ctx();
        let (dev, q) = (&ctx.device, &ctx.queue);
        let cur = (self.frame % 2) as usize;
        let prev = 1 - cur;
        let rows: Vec<[f32; 16]> = cams
            .iter()
            .map(|c| {
                let v = |a: [f64; 3], w: f64| [a[0] as f32, a[1] as f32, a[2] as f32, w as f32];
                bytemuck::cast([v(c.eye, c.tan_half), v(c.forward, 0.0), v(c.right, 0.0), v(c.up, 0.0)])
            })
            .collect();
        q.write_buffer(&self.cams[cur], 0, bytemuck::cast_slice(&rows));
        let fp = (self.size.0 * self.size.1) as usize;
        let tp = (self.tsize.0 * self.tsize.1) as usize;
        let mut flags = 0;
        if self.o.temporal {
            flags |= FL_TEMPORAL;
        }
        if self.frame > 0 {
            flags |= FL_HISTORY;
        }
        let mut rgb = Vec::with_capacity(if packed { 0 } else { self.n * fp * 3 });
        let mut t = std::time::Instant::now();
        for (ci, chunk) in cams.chunks(self.chunk).enumerate() {
            let first = ci * self.chunk;
            let m = chunk.len();
            let guard = look.batch_bufs(m);
            let b = guard.as_ref().unwrap();
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("look fast") });
            self.sensor.encode(&mut enc, chunk, aov::DIST | aov::MAT | aov::NORMAL);
            // a new sample sequence every frame, or the history only averages
            // the same noise
            let o = Opts { seed: self.o.trace.seed.wrapping_add(0x9e37_79b9u32.wrapping_mul(self.frame as u32) as _), ..self.o.trace };
            look.encode_trace(&mut enc, b, chunk, &o, self.tsize, self.o.fovea, true);
            let entries = [
                (1, &b.accum),
                (2, self.sensor.buffer(aov::DIST)),
                (3, self.sensor.buffer(aov::NORMAL)),
                (4, self.sensor.buffer(aov::MAT)),
                (5, &self.albedo),
                (6, &self.cams[cur]),
                (7, &self.cams[prev]),
                (8, &self.hist[0]),
                (9, &self.hist[1]),
                (10, &self.hg[0]),
                (11, &self.hg[1]),
                (12, &self.tmp[0]),
                (13, &self.tmp[1]),
                (14, &self.out),
                (15, &self.expo),
                (16, &self.packed),
            ];
            let mut ents: Vec<wgpu::BindGroupEntry> = entries.iter().map(|&(b, x)| wgpu::BindGroupEntry { binding: b, resource: x.as_entire_binding() }).collect();
            ents.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.params,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<FastParams>() as u64),
                }),
            });
            let group = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("look fast"), layout: &self.layout, entries: &ents });
            let mut slot = 0u64;
            let mut pass = |enc: &mut wgpu::CommandEncoder, pipe: usize, step: u32, fl: u32, groups: u32| {
                assert!(slot < SLOTS);
                let (key, follow) = self.o.exposure.unwrap_or((0.0, 1.0));
                let p = FastParams {
                    size: [self.size.0, self.size.1, self.tsize.0, self.tsize.1],
                    info: [m as u32, first as u32, step, fl],
                    par: [self.o.alpha_min, key, follow, self.n as f32],
                };
                q.write_buffer(&self.params, slot * SLOT, bytemuck::bytes_of(&p));
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cp.set_pipeline(&self.pipes[pipe]);
                cp.set_bind_group(0, &group, &[(slot * SLOT) as u32]);
                // past the 65535 limit: a 2-D grid (the kernels flatten it)
                let gx = groups.min(65535);
                cp.dispatch_workgroups(gx, groups.div_ceil(gx), 1);
                slot += 1;
            };
            let tg = (m * tp).div_ceil(64) as u32;
            pass(&mut enc, 0, 0, flags, tg);
            // à-trous ping-pong: pass k reads ta (k even) or tb
            for k in 0..self.o.atrous {
                pass(&mut enc, 1, 1 << k, flags | if k % 2 == 1 { FL_TB } else { 0 }, tg);
            }
            let in_b = if self.o.atrous % 2 == 1 { FL_TB } else { 0 };
            pass(&mut enc, 2, 0, flags | in_b, (m * fp).div_ceil(64) as u32);
            if self.o.exposure.is_some() {
                pass(&mut enc, 3, 0, flags, m as u32);
            }
            // this chunk's history becomes the global one (every pass that
            // reads the old one has run)
            let hb = (m * tp * 8) as u64;
            let ho = (first * tp * 8) as u64;
            enc.copy_buffer_to_buffer(&self.hist[1], 0, &self.hist[0], ho, hb);
            enc.copy_buffer_to_buffer(&self.hg[1], 0, &self.hg[0], ho, hb);
            if packed {
                pass(&mut enc, 4, 0, flags, (m * fp).div_ceil(64) as u32);
                if first + m == self.n && out == Out::Device {
                    q.submit([enc.finish()]);
                } else if first + m == self.n {
                    // every chunk packed: into this frame's readback slot,
                    // mapped asynchronously; `end_rgba8` waits for it
                    let slot = (self.frame % 2) as usize;
                    assert!(self.pending.iter().all(|p| p.0 != slot), "at most two frames in flight: end_rgba8 first");
                    enc.copy_buffer_to_buffer(&self.packed, 0, &self.read8[slot], 0, (self.n * fp * 8) as u64);
                    q.submit([enc.finish()]);
                    let (tx, rx) = std::sync::mpsc::channel();
                    self.read8[slot].slice(..).map_async(wgpu::MapMode::Read, move |r| {
                        let _ = tx.send(r);
                    });
                    self.pending.push_back((slot, rx));
                } else {
                    q.submit([enc.finish()]);
                }
                self.timing[0] += t.elapsed().as_secs_f64();
                t = std::time::Instant::now();
                continue;
            }
            enc.copy_buffer_to_buffer(&self.out, 0, &self.read, 0, (m * fp * 16) as u64);
            q.submit([enc.finish()]);
            self.timing[0] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
            let bytes = map_read_part(ctx, &self.read, (m * fp * 16) as u64);
            self.timing[1] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
            let px: &[f32] = bytemuck::cast_slice(&bytes);
            rgb.extend(px.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]));
            self.timing[2] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
        }
        self.frame += 1;
        rgb
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Out {
    /// linear f32 RGB to the host
    F32,
    /// packed, into a readback slot mapped asynchronously
    Read,
    /// packed, left on the device
    Device,
}

fn map_read_part(ctx: &irys_gpu::GpuContext, buf: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
    if bytes == buf.size() {
        return map_read(ctx, buf);
    }
    let slice = buf.slice(..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("device lost");
    rx.recv().expect("map callback").expect("map failed");
    let out = slice.get_mapped_range().expect("mapped").to_vec();
    buf.unmap();
    out
}
