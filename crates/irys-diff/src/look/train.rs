//! The training batch: every camera of every env in one wide dispatch.
//!
//! [`GpuLook::render_batch`] encodes cameras one after another through the
//! scene's one accumulator: at 160 × 120 that is 300 workgroups a dispatch
//! and a clear + copy per camera, which leaves most of a big GPU idle.
//! [`GpuLook::render_cameras`] instead gives each camera its own slice of a
//! batch accumulator and dispatches threads over (camera, pixel), up to
//! 4 M threads a dispatch, the cameras read from a table (binding 63).
//! Everything else is the scene kernel unchanged: same paths, same
//! sampler (decorrelated across cameras by the global thread index), same
//! light sampling. Guiding and the frame spectrum are off in a batch.
//!
//! Gradients: this is the forward look kernel. The differentiable renderer
//! is `gpu::GpuPrb` (path replay); see docs/design.md, "Training batch".

use irys_gpu::wgpu;

use super::scene::Camera;
use super::scene_gpu::{GpuLook, Opts, RING};
use super::sensor::map_read;

/// The batch accumulator's budget: cameras per submit are capped so it
/// (and its readback copy) stays under this many bytes.
pub const BATCH_BYTES: u64 = 128 << 20;

/// Threads per dispatch (the x limit × the workgroup).
const MAX_THREADS: usize = 65535 * 64;

/// The batch's own buffers and bind group, grown on demand.
pub struct BatchBufs {
    cams: wgpu::Buffer,
    pub(super) accum: wgpu::Buffer,
    out: wgpu::Buffer,
    group: wgpu::BindGroup,
    cap: usize,
}

impl GpuLook {
    /// The most cameras one submit of [`Self::render_cameras`] carries.
    pub fn batch_capacity(&self) -> usize {
        (BATCH_BYTES / (self.pixels() as u64 * 16)).max(1) as usize
    }

    pub(super) fn batch_bufs(&self, n: usize) -> std::sync::MutexGuard<'_, Option<BatchBufs>> {
        let mut g = self.batch.lock().unwrap();
        if g.as_ref().is_some_and(|b| b.cap >= n) {
            return g;
        }
        let dev = &self.ctx().device;
        let px = self.pixels() as u64;
        let mk = |label: &str, size: u64, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        // at least two cameras: one vec4 reads as "not batched"
        let cams = mk("look batch cameras", n.max(2) as u64 * 64, st);
        let accum = mk("look batch accum", n as u64 * px * 16, st);
        let out = mk("look batch readback", n as u64 * px * 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut ents: Vec<wgpu::BindGroupEntry> = Vec::new();
        for (b, buf) in &self.bind_src {
            let resource = match b {
                0 => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: buf,
                    offset: 0,
                    size: std::num::NonZeroU64::new(self.params_size() as u64),
                }),
                9 => accum.as_entire_binding(),
                _ => buf.as_entire_binding(),
            };
            ents.push(wgpu::BindGroupEntry { binding: *b, resource });
        }
        ents.push(wgpu::BindGroupEntry { binding: 63, resource: cams.as_entire_binding() });
        ents.push(wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::AccelerationStructure(&self.m1.tlas) });
        let group = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("look batch"), layout: &self.layout, entries: &ents });
        *g = Some(BatchBufs { cams, accum, out, group, cap: n });
        g
    }

    /// Render every camera in `cams` (each the scene's size) with `o`
    /// (guiding off): linear Rec.709, camera-major, `w · h · 3` per camera.
    /// One submit and one readback per [`Self::batch_capacity`] cameras.
    pub fn render_cameras(&self, cams: &[Camera], o: &Opts) -> Vec<f32> {
        let mut rgb = Vec::with_capacity(cams.len() * self.pixels() * 3);
        for c in cams.chunks(self.batch_capacity()) {
            self.encode_cameras(c, o, &mut rgb);
        }
        rgb
    }

    fn encode_cameras(&self, cams: &[Camera], o: &Opts, rgb: &mut Vec<f32>) {
        let (dev, queue) = (&self.ctx().device, &self.ctx().queue);
        let total = cams.len() * self.pixels();
        let guard = self.batch_bufs(cams.len());
        let b = guard.as_ref().unwrap();
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("look batch") });
        let (w, h) = self.size();
        self.encode_trace(&mut enc, b, cams, o, (w as u32, h as u32), None, false);
        enc.copy_buffer_to_buffer(&b.accum, 0, &b.out, 0, total as u64 * 16);
        queue.submit([enc.finish()]);
        let bytes = map_read_range(self.ctx(), &b.out, total as u64 * 16);
        let acc: &[f32] = bytemuck::cast_slice(&bytes);
        let inv = 1.0 / o.spp.max(1) as f32;
        rgb.extend(acc.as_chunks::<4>().0.iter().flat_map(|p| [p[0] * inv, p[1] * inv, p[2] * inv]));
    }

    /// Encode the batch's path tracing into `b.accum` (cleared first),
    /// camera-major at `size` (the scene's or smaller: the cameras' field of
    /// view is kept): rgb sums and, in w, samples taken. `fovea`: samples
    /// outside the fovea capped at `.0`, radius `.1` in half-heights.
    /// `direct_off`: leave out emission the camera sees directly.
    pub(super) fn encode_trace(&self, enc: &mut wgpu::CommandEncoder, b: &BatchBufs, cams: &[Camera], o: &Opts, size: (u32, u32), fovea: Option<(u32, f32)>, direct_off: bool) {
        let queue = &self.ctx().queue;
        let n = cams.len();
        assert!(n <= b.cap);
        let total = n * (size.0 * size.1) as usize;
        let rows: Vec<[f32; 16]> = cams
            .iter()
            .map(|c| {
                let v = |a: [f64; 3], w: f64| [a[0] as f32, a[1] as f32, a[2] as f32, w as f32];
                let r = [v(c.eye, c.tan_half), v(c.forward, 0.0), v(c.right, 0.0), v(c.up, 0.0)];
                bytemuck::cast(r)
            })
            .collect();
        queue.write_buffer(&b.cams, 0, bytemuck::cast_slice(&rows));
        enc.clear_buffer(&b.accum, 0, Some(total as u64 * 16));
        let k = o.regen.max(1);
        let o = &Opts { guide: 0.0, ..*o };
        let mut slot = 0usize;
        for s in (0..o.spp).step_by(k as usize) {
            let ns = k.min(o.spp - s);
            for first in (0..total).step_by(MAX_THREADS) {
                let m = (total - first).min(MAX_THREADS);
                assert!(slot < RING, "more dispatches than the ring holds");
                let mut p = self.params_bytes(&cams[0], o, s, ns, first as u32);
                // size.xy: the trace resolution
                p[0..4].copy_from_slice(&size.0.to_le_bytes());
                p[4..8].copy_from_slice(&size.1.to_le_bytes());
                // flags.x: threads alive in this dispatch's index space
                p[32..36].copy_from_slice(&(total as u32).to_le_bytes());
                if direct_off {
                    // prof.z: no directly seen emission (`fast`)
                    p[264..268].copy_from_slice(&1u32.to_le_bytes());
                }
                if let Some((cap, radius)) = fovea {
                    // prof.y, guide.y (scene.wgsl `trace`)
                    p[260..264].copy_from_slice(&cap.max(1).to_le_bytes());
                    p[292..296].copy_from_slice(&radius.to_le_bytes());
                }
                let at = (slot * self.slot_bytes()) as u64;
                queue.write_buffer(self.params_buf(), at, &p);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(self.trace_pipe());
                pass.set_bind_group(0, &b.group, &[at as u32]);
                pass.dispatch_workgroups(m.div_ceil(64) as u32, 1, 1);
                drop(pass);
                slot += 1;
            }
        }
    }
}

fn map_read_range(ctx: &irys_gpu::GpuContext, buf: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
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
