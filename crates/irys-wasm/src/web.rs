//! `BatchSensor`: [`crate::batch`] for the page. `await BatchSensor.create(envs,
//! w, h, depth)`, then `step(t)` per frame (nothing read back), `await
//! sensor.done()` to wait for the device, and now and then `await
//! sensor.rgba()` for a frame to draw (the read back is outside the timing).

use crate::batch::Batch;
use irys_gpu::{GpuContext, wgpu};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct BatchSensor {
    b: Batch,
}

/// A promise resolved by `f(resolve)`'s callback.
async fn wait(f: impl FnOnce(Box<dyn FnOnce() + Send>)) {
    let mut res = None;
    let p = js_sys::Promise::new(&mut |r, _| res = Some(r));
    let r = res.unwrap();
    struct S(js_sys::Function);
    // the browser is single-threaded: the callback runs on this thread
    unsafe impl Send for S {}
    let s = S(r);
    f(Box::new(move || {
        let s = s;
        let _ = s.0.call0(&JsValue::NULL);
    }));
    let _ = wasm_bindgen_futures::JsFuture::from(p).await;
}

fn ctx() -> &'static GpuContext {
    GpuContext::require().expect("BatchSensor.create first")
}

#[wasm_bindgen]
impl BatchSensor {
    /// The WebGPU device, then one resident scene and camera per env.
    pub async fn create(envs: usize, w: u32, h: u32, depth: u32) -> Result<BatchSensor, JsValue> {
        let ctx = GpuContext::init()
            .await
            .map_err(|e| JsValue::from_str(&format!("WebGPU: {e}")))?;
        Ok(Self {
            b: Batch::new(ctx, envs, (w, h), depth),
        })
    }

    /// Every robot and camera at time `t`, one frame of all cameras traced.
    pub fn step(&mut self, t: f64) {
        self.b.step(ctx(), t);
    }

    /// Resolves when the device has finished everything submitted.
    pub async fn done(&self) {
        let q = &ctx().queue;
        wait(|cb| q.on_submitted_work_done(cb)).await;
    }

    /// The last frame as RGBA8, cameras stacked vertically (`w × h·N`).
    pub async fn rgba(&self) -> Vec<u8> {
        let buf = self.b.copy_out(ctx());
        let slice = buf.slice(..);
        wait(|cb| slice.map_async(wgpu::MapMode::Read, move |_| cb())).await;
        let out = self.b.unpack(&slice.get_mapped_range().expect("mapped"));
        buf.unmap();
        out
    }
}
