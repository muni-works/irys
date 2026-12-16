//! The browser demo's batch natively (Metal / Vulkan), for scale:
//! `cargo run --release -p irys-wasm --features gpu --example batch_native -- 64 64 48 3`
//! (envs, w, h, depth). Same WGSL as the page.

use irys_gpu::{GpuContext, wgpu};
use irys_wasm::batch::Batch;
use std::time::Instant;

fn main() {
    let a: Vec<u32> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let arg = |i: usize, d: u32| a.get(i).copied().unwrap_or(d);
    let (envs, w, h, depth) = (arg(0, 64) as usize, arg(1, 64), arg(2, 48), arg(3, 3));
    let ctx = GpuContext::init_blocking().expect("gpu");
    let mut b = Batch::new(ctx, envs, (w, h), depth);
    let wait = || {
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap()
    };
    for i in 0..20 {
        b.step(ctx, i as f64 / 30.0);
    }
    wait();
    let n = 200;
    let t = Instant::now();
    for i in 0..n {
        b.step(ctx, (20 + i) as f64 / 30.0);
        if i % 4 == 3 {
            wait();
        }
    }
    wait();
    let s = t.elapsed().as_secs_f64();
    let buf = b.copy_out(ctx);
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    wait();
    let img = b.unpack(&buf.slice(..).get_mapped_range().expect("mapped"));
    let lit = img
        .chunks_exact(4)
        .filter(|p| p[0] as u32 + p[1] as u32 + p[2] as u32 > 30)
        .count();
    let i = ctx.device.adapter_info();
    println!(
        "{} {:?}: {envs} envs, {w}x{h}, 1 spp, depth {depth}: {:.1} frames/s, {:.0} env-frames/s ({:.2} ms/frame); {:.0}% of pixels lit",
        i.name,
        i.backend,
        n as f64 / s,
        n as f64 * envs as f64 / s,
        1e3 * s / n as f64,
        100.0 * lit as f64 / (img.len() / 4) as f64
    );
}
