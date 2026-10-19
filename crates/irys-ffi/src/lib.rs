//! irys over a C ABI, rendering into an IOSurface with no copy (M1 item 7).
//!
//! The finding: wgpu 30 can do it. `wgpu::Device::as_hal::<Metal>()` hands
//! back the `MTLDevice`; `newTextureWithDescriptor:iosurface:plane:` makes an
//! `MTLTexture` whose storage *is* the IOSurface; `hal::metal::Device::
//! texture_from_raw` + `wgpu::Device::create_texture_from_hal` wrap it as an
//! ordinary `wgpu::Texture`. The path tracer accumulates in its own buffer
//! and one compute pass ([`irys_diff::look::present::Present`]) writes the
//! sRGB frame into that texture as a storage texture. Swift / Metal then
//! presents the IOSurface (a `CALayer.contents`, or its own `MTLTexture` of
//! the same surface). Nothing crosses the CPU.
//!
//! `include/irys.h` is the header; `harness/` is a Swift program that makes
//! an IOSurface, renders into it through this ABI, and checks its pixels
//! against the readback path.
//!
//! Every function returns 0 / non-null on success; [`irys_last_error`] has
//! the message otherwise. Handles are not thread-safe; use one per thread.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::ptr::NonNull;

use irys_diff::look::openpbr::OpenPbr;
use irys_diff::look::pinhole::Pinhole;
use irys_diff::look::present::Present;
use irys_diff::look::scene::{Camera, Equirect, Instance, LookScene, Material, Mesh, Sun, mask};
use irys_diff::look::scene_gpu::{GpuLook, Opts};
use irys_gpu::{GpuContext, wgpu};

thread_local! {
    static ERR: RefCell<CString> = RefCell::new(CString::default());
}

fn fail(msg: impl Into<String>) -> i32 {
    let m = msg.into().replace('\0', " ");
    ERR.with(|e| *e.borrow_mut() = CString::new(m).unwrap_or_default());
    -1
}

/// The message of the last failure on this thread (valid until the next call).
#[unsafe(no_mangle)]
pub extern "C" fn irys_last_error() -> *const c_char {
    ERR.with(|e| e.borrow().as_ptr())
}

/// The device.
pub struct IrysContext {
    ctx: &'static GpuContext,
}

/// One scene on the device, its camera and its IOSurface targets.
pub struct IrysScene {
    look: GpuLook,
    camera: Camera,
    targets: HashMap<usize, (wgpu::Texture, Present)>,
    /// Samples in the accumulator since the view last changed
    /// (progressive rendering); reset by any camera or instance change.
    accumulated: u32,
    /// Placements the caller owns; anything after them (the studio floor)
    /// is the scene's and survives [`irys_scene_set_transforms`].
    user_instances: usize,
    /// The scene's own trailing placements.
    fixed_instances: Vec<Instance>,
    /// Render options ([`irys_scene_set_render_options`]).
    opts: Opts,
}

/// The process's GPU (shared by every context); null without one, or
/// without hardware ray queries.
#[unsafe(no_mangle)]
pub extern "C" fn irys_context_create() -> *mut IrysContext {
    match irys_diff::gpu::context() {
        Ok(ctx) if ctx.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) => Box::into_raw(Box::new(IrysContext { ctx })),
        Ok(_) => {
            fail("the GPU has no ray queries");
            std::ptr::null_mut()
        }
        Err(e) => {
            fail(format!("{e}"));
            std::ptr::null_mut()
        }
    }
}

/// Free a context (the device itself lives for the process).
///
/// # Safety
/// `c` is null or from [`irys_context_create`], freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_context_destroy(c: *mut IrysContext) {
    if !c.is_null() {
        drop(unsafe { Box::from_raw(c) });
    }
}

fn opt_path<'a>(p: *const c_char) -> Result<Option<&'a Path>, String> {
    if p.is_null() {
        return Ok(None);
    }
    let s = unsafe { CStr::from_ptr(p) }.to_str().map_err(|e| e.to_string())?;
    Ok(Some(Path::new(s)))
}

/// Load a scene: a Blender export directory (`look::scene::load`; null for
/// none), a 3DGS `.ply` (null for none), at `width × height`. With neither,
/// a demo scene (four spheres under a white world).
///
/// # Safety
/// `c` from [`irys_context_create`]; the paths null or NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_load(
    c: *const IrysContext,
    export_dir: *const c_char,
    splat_ply: *const c_char,
    width: u32,
    height: u32,
) -> *mut IrysScene {
    let Some(c) = (unsafe { c.as_ref() }) else {
        fail("null context");
        return std::ptr::null_mut();
    };
    let r = (|| -> Result<IrysScene, String> {
        let size = (width as usize, height as usize);
        let (dir, ply) = (opt_path(export_dir)?, opt_path(splat_ply)?);
        let mut scene = match dir {
            Some(d) => {
                let mut s = irys_diff::look::scene::load(d, Some(size.0))?;
                s.size = size;
                s
            }
            None if ply.is_some() => {
                let mut s = LookScene::spheres(vec![], 0.0, size);
                s.env = None;
                s
            }
            None => LookScene::spheres(
                (0..4)
                    .map(|k| {
                        Material::new("demo", OpenPbr { base_color: [0.8, 0.25 * k as f64, 0.2], specular_roughness: 0.3, ..OpenPbr::default() })
                    })
                    .collect(),
                1.0,
                size,
            ),
        };
        scene.size = size;
        let cloud = ply.map(|p| irys_light::PlyCloud::load(p)).transpose()?;
        let look = GpuLook::with_splats(c.ctx, &scene, cloud.as_ref()).ok_or("no ray queries")?;
        Ok(IrysScene::new(look, scene.camera, scene.instances.len(), Vec::new()))
    })();
    match r {
        Ok(s) => Box::into_raw(Box::new(s)),
        Err(e) => {
            fail(e);
            std::ptr::null_mut()
        }
    }
}

impl IrysScene {
    fn new(look: GpuLook, camera: Camera, user_instances: usize, fixed_instances: Vec<Instance>) -> Self {
        IrysScene { look, camera, targets: HashMap::new(), accumulated: 0, user_instances, fixed_instances, opts: Opts::default() }
    }
}

/// One triangle mesh for [`irys_scene_from_meshes`]: object-space positions
/// (3 floats per vertex), optional per-vertex normals (same count, or null
/// for flat shading), triangle indices, and the index of its material.
#[repr(C)]
pub struct IrysMeshDesc {
    /// `vertex_count · 3` floats.
    pub positions: *const f32,
    /// `vertex_count · 3` floats, or null.
    pub normals: *const f32,
    /// Vertices.
    pub vertex_count: usize,
    /// `index_count` corners, 3 per triangle.
    pub indices: *const u32,
    /// Corners.
    pub index_count: usize,
    /// Into the materials array.
    pub material: u32,
}

/// A PBR material for [`irys_scene_from_meshes`] (OpenPBR's base layer).
#[repr(C)]
pub struct IrysMaterialDesc {
    /// Linear Rec.709 base colour.
    pub base_color: [f32; 3],
    /// 0 dielectric … 1 metal.
    pub metallic: f32,
    /// Specular roughness, 0 … 1.
    pub roughness: f32,
    /// Transmission weight, 0 … 1 (glass).
    pub transmission: f32,
}

/// Studio lighting for [`irys_scene_from_meshes`] (null: these defaults).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IrysLighting {
    /// Sky brightness multiplier (1: default studio).
    pub sky: f32,
    /// Sun irradiance multiplier (1: default; 0: no sun).
    pub sun: f32,
    /// Sun direction: azimuth (degrees, CCW from +X) and elevation above
    /// the horizon (degrees). World Z is up.
    pub sun_azimuth_deg: f32,
    /// See `sun_azimuth_deg`.
    pub sun_elevation_deg: f32,
    /// Sun angular radius, degrees (shadow softness).
    pub sun_size_deg: f32,
    /// Floor albedo, 0 … 1 (with [`IRYS_FLOOR`]).
    pub floor_albedo: f32,
}

impl Default for IrysLighting {
    fn default() -> Self {
        // dir (0.45, 0.55, 0.70): az ≈ 50.7°, el ≈ 44.4°
        IrysLighting { sky: 1.0, sun: 1.0, sun_azimuth_deg: 50.7, sun_elevation_deg: 44.4, sun_size_deg: 3.4, floor_albedo: 0.31 }
    }
}

/// [`irys_scene_from_meshes`] flags: add a matte studio floor under the
/// instances' lowest point, sized to their footprint.
pub const IRYS_FLOOR: u32 = 1;

fn xf_of(x: &[f32]) -> [[f32; 4]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| x[4 * r + c]))
}

fn apply(xf: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| xf[r][0] * p[0] + xf[r][1] * p[1] + xf[r][2] * p[2] + xf[r][3])
}

/// A studio: a soft sky over a darker ground hemisphere, and a sun high
/// over the camera's left shoulder (world Z up).
fn studio_lights(scene: &mut LookScene, l: &IrysLighting) {
    let (w, h) = (64u32, 32u32);
    let mut rgb = Vec::with_capacity((w * h) as usize);
    let k = l.sky.max(0.0);
    for j in 0..h {
        // v = acos(z) / π: row 0 is straight up.
        let z = (std::f32::consts::PI * (j as f32 + 0.5) / h as f32).cos();
        let sky = [0.50, 0.53, 0.58].map(|c: f32| c * (0.55 + 0.45 * z.max(0.0)));
        let ground = [0.16f32, 0.16, 0.17];
        let t = ((z + 0.05) / 0.1).clamp(0.0, 1.0);
        let c: [f32; 3] = std::array::from_fn(|i| (ground[i] + (sky[i] - ground[i]) * t) * k);
        for _ in 0..w {
            rgb.push(c);
        }
    }
    scene.env = Some(Equirect { size: (w, h), rgb });
    if l.sun > 0.0 {
        let (az, el) = ((l.sun_azimuth_deg as f64).to_radians(), (l.sun_elevation_deg.clamp(-89.0, 89.0) as f64).to_radians());
        let d = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
        let radius = (l.sun_size_deg.clamp(0.1, 30.0) as f64).to_radians();
        let rad = 1.5 * l.sun as f64 / (std::f64::consts::PI * radius.sin().powi(2));
        scene.sun = Some(Sun { dir: d, radius, radiance: [rad, rad * 0.97, rad * 0.92] });
    } else {
        scene.sun = None;
    }
}

/// Build a scene from the caller's own geometry: `n_meshes` meshes, their
/// `n_materials` materials, and `n_instances` placements (`instance_mesh[k]`
/// the mesh, `instance_xf[12k..12k+12]` object → world, row-major 3 × 4), at
/// `width × height`, lit by a studio sky + sun (`lighting`, null for the
/// defaults). `flags` [`IRYS_FLOOR`] adds a floor. World units are the caller's; Z is up. Move placements later with
/// [`irys_scene_set_transforms`] (TLAS only, no re-upload).
///
/// # Safety
/// `c` from [`irys_context_create`]; every pointer valid for the counts given.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_from_meshes(
    c: *const IrysContext,
    meshes: *const IrysMeshDesc,
    n_meshes: usize,
    materials: *const IrysMaterialDesc,
    n_materials: usize,
    instance_mesh: *const u32,
    instance_xf: *const f32,
    n_instances: usize,
    width: u32,
    height: u32,
    flags: u32,
    lighting: *const IrysLighting,
) -> *mut IrysScene {
    let Some(c) = (unsafe { c.as_ref() }) else {
        fail("null context");
        return std::ptr::null_mut();
    };
    let r = (|| -> Result<IrysScene, String> {
        if n_meshes == 0 || meshes.is_null() || n_materials == 0 || materials.is_null() {
            return Err("no meshes or no materials".into());
        }
        if n_instances > 0 && (instance_mesh.is_null() || instance_xf.is_null()) {
            return Err("null instance arrays".into());
        }
        let size = (width.max(1) as usize, height.max(1) as usize);
        let mut scene = LookScene::spheres(Vec::new(), 1.0, size);
        let mds = unsafe { std::slice::from_raw_parts(materials, n_materials) };
        scene.materials = mds
            .iter()
            .enumerate()
            .map(|(k, m)| {
                Material::new(
                    &format!("m{k}"),
                    OpenPbr {
                        base_color: m.base_color.map(|x| x.clamp(0.0, 1.0) as f64),
                        base_metalness: m.metallic.clamp(0.0, 1.0) as f64,
                        specular_roughness: m.roughness.clamp(0.02, 1.0) as f64,
                        transmission_weight: m.transmission.clamp(0.0, 1.0) as f64,
                        ..OpenPbr::default()
                    },
                )
            })
            .collect();
        let descs = unsafe { std::slice::from_raw_parts(meshes, n_meshes) };
        for (k, d) in descs.iter().enumerate() {
            if d.positions.is_null() || d.indices.is_null() {
                return Err(format!("mesh {k}: null positions or indices"));
            }
            if d.material as usize >= n_materials {
                return Err(format!("mesh {k}: material {} of {n_materials}", d.material));
            }
            let p = unsafe { std::slice::from_raw_parts(d.positions, d.vertex_count * 3) };
            let idx = unsafe { std::slice::from_raw_parts(d.indices, d.index_count) };
            if let Some(&bad) = idx.iter().find(|&&i| i as usize >= d.vertex_count) {
                return Err(format!("mesh {k}: index {bad} of {} vertices", d.vertex_count));
            }
            let normals = if d.normals.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(d.normals, d.vertex_count * 3) }.chunks_exact(3).map(|n| [n[0], n[1], n[2]]).collect()
            };
            scene.meshes.push(Mesh {
                positions: p.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect(),
                normals,
                uvs: Vec::new(),
                indices: idx[..idx.len() / 3 * 3].to_vec(),
                material: d.material as usize,
            });
        }
        let im = if n_instances > 0 { unsafe { std::slice::from_raw_parts(instance_mesh, n_instances) } } else { &[] };
        let ix = if n_instances > 0 { unsafe { std::slice::from_raw_parts(instance_xf, n_instances * 12) } } else { &[] };
        for k in 0..n_instances {
            if im[k] as usize >= n_meshes {
                return Err(format!("instance {k}: mesh {} of {n_meshes}", im[k]));
            }
            scene.instances.push(Instance { mesh: im[k] as usize, xf: xf_of(&ix[12 * k..12 * k + 12]), mask: mask::GEOMETRY });
        }
        let light = unsafe { lighting.as_ref() }.copied().unwrap_or_default();
        studio_lights(&mut scene, &light);
        let mut fixed = Vec::new();
        if flags & IRYS_FLOOR != 0 && !scene.instances.is_empty() {
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for i in &scene.instances {
                for v in &scene.meshes[i.mesh].positions {
                    let w = apply(&i.xf, *v);
                    for a in 0..3 {
                        lo[a] = lo[a].min(w[a]);
                        hi[a] = hi[a].max(w[a]);
                    }
                }
            }
            let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(1e-6);
            let (cx, cy, r, z) = ((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, ext * 60.0, lo[2] - ext * 1e-4);
            scene.materials.push(Material::new(
                "floor",
                OpenPbr { base_color: [light.floor_albedo.clamp(0.0, 1.0) as f64; 3], specular_roughness: 0.6, ..OpenPbr::default() },
            ));
            scene.meshes.push(Mesh {
                positions: vec![[cx - r, cy - r, z], [cx + r, cy - r, z], [cx + r, cy + r, z], [cx - r, cy + r, z]],
                normals: vec![[0.0, 0.0, 1.0]; 4],
                uvs: Vec::new(),
                indices: vec![0, 1, 2, 0, 2, 3],
                material: scene.materials.len() - 1,
            });
            let floor = Instance { mesh: scene.meshes.len() - 1, xf: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], mask: mask::GEOMETRY };
            scene.instances.push(floor.clone());
            fixed.push(floor);
        }
        let look = GpuLook::new(c.ctx, &scene).ok_or("no ray queries")?;
        Ok(IrysScene::new(look, scene.camera, n_instances, fixed))
    })();
    match r {
        Ok(s) => Box::into_raw(Box::new(s)),
        Err(e) => {
            fail(e);
            std::ptr::null_mut()
        }
    }
}

/// Move the caller's placements: `n` transforms (12 floats each, row-major
/// 3 × 4 object → world), in the order [`irys_scene_from_meshes`] got them.
/// Rebuilds the TLAS only and restarts progressive accumulation.
///
/// # Safety
/// `s` a live scene; `xf` holds `n · 12` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_set_transforms(s: *mut IrysScene, xf: *const f32, n: usize) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else { return fail("null scene") };
    if n != s.user_instances {
        return fail(format!("{n} transforms for {} instances", s.user_instances));
    }
    if n > 0 && xf.is_null() {
        return fail("null transforms");
    }
    let x = if n > 0 { unsafe { std::slice::from_raw_parts(xf, n * 12) } } else { &[] };
    let mut inst: Vec<Instance> = s.look.instances()[..n].to_vec();
    for (k, i) in inst.iter_mut().enumerate() {
        i.xf = xf_of(&x[12 * k..12 * k + 12]);
    }
    inst.extend(s.fixed_instances.iter().cloned());
    match s.look.set_instances(&inst) {
        Ok(_) => {
            s.accumulated = 0;
            0
        }
        Err(e) => fail(e.to_string()),
    }
}

/// Point the camera: `eye` looking at `target`, `up` roughly up, vertical
/// field of view `vfov_deg`. Restarts progressive accumulation.
///
/// # Safety
/// `s` a live scene; each vector 3 doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_set_look_at(s: *mut IrysScene, eye: *const f64, target: *const f64, up: *const f64, vfov_deg: f64) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else { return fail("null scene") };
    if eye.is_null() || target.is_null() || up.is_null() {
        return fail("null vector");
    }
    let rd = |p: *const f64| -> [f64; 3] { unsafe { [*p, *p.add(1), *p.add(2)] } };
    let (e, t, u) = (rd(eye), rd(target), rd(up));
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let norm = |a: [f64; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        if l < 1e-30 { None } else { Some(a.map(|x| x / l)) }
    };
    let Some(f) = norm(sub(t, e)) else { return fail("eye == target") };
    let Some(r) = norm(cross(f, u)) else { return fail("up is parallel to the view") };
    let up = cross(r, f);
    s.camera = Camera { eye: e, forward: f, right: r, up, tan_half: (vfov_deg.clamp(1.0, 170.0).to_radians() / 2.0).tan() };
    s.accumulated = 0;
    0
}

/// Render options: `transparent` — camera rays that miss show nothing and
/// the presented alpha is coverage (composite over a desktop); `exposure`
/// multiplies the image; `max_bounces` caps path length (0: keep). Restarts
/// progressive accumulation.
///
/// # Safety
/// `s` a live scene.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_set_render_options(s: *mut IrysScene, transparent: u32, exposure: f32, max_bounces: u32) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else { return fail("null scene") };
    s.opts.transparent_bg = transparent != 0;
    s.opts.exposure = if exposure.is_finite() { exposure.max(0.0) } else { 1.0 };
    if max_bounces > 0 {
        s.opts.max_bounces = max_bounces.min(64);
    }
    s.accumulated = 0;
    0
}

/// Drop the accumulated samples (the next accumulate starts a fresh image).
///
/// # Safety
/// `s` a live scene.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_reset(s: *mut IrysScene) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else { return fail("null scene") };
    s.accumulated = 0;
    0
}

/// Samples per pixel accumulated since the view last changed.
///
/// # Safety
/// `s` null or a live scene.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_sample_count(s: *const IrysScene) -> u32 {
    unsafe { s.as_ref() }.map_or(0, |s| s.accumulated)
}

/// Free a scene and its IOSurface wrappers (the surfaces are the caller's).
///
/// # Safety
/// `s` null or from [`irys_scene_load`], freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_destroy(s: *mut IrysScene) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

/// Set the camera: OpenCV pinhole intrinsics (pixels) and the camera →
/// world pose (`rot` row-major, columns = optical x right, y down, z
/// forward; `pos` the centre).
///
/// # Safety
/// `s` from [`irys_scene_load`]; `rot` 9 doubles, `pos` 3.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_set_camera(s: *mut IrysScene, fx: f64, fy: f64, cx: f64, cy: f64, rot: *const f64, pos: *const f64) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else { return fail("null scene") };
    if rot.is_null() || pos.is_null() {
        return fail("null pose");
    }
    let r = unsafe { std::slice::from_raw_parts(rot, 9) };
    let p = unsafe { std::slice::from_raw_parts(pos, 3) };
    let (w, h) = s.look.size();
    s.camera = Pinhole {
        width: w,
        height: h,
        fx,
        fy,
        cx,
        cy,
        rot: std::array::from_fn(|i| std::array::from_fn(|j| r[3 * i + j])),
        pos: [p[0], p[1], p[2]],
    }
    .camera();
    0
}

#[cfg(target_vendor = "apple")]
mod surface {
    use super::*;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_io_surface::IOSurfaceRef;
    use objc2_metal::{MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage};

    /// An `Rgba8Unorm` storage texture whose storage is `surface`.
    pub fn texture(ctx: &GpuContext, surface: &IOSurfaceRef) -> Result<wgpu::Texture, String> {
        let (w, h) = (surface.width(), surface.height());
        let fmt = surface.pixel_format();
        // 'RGBA' (kCVPixelFormatType_32RGBA)
        if fmt != u32::from_be_bytes(*b"RGBA") || surface.bytes_per_element() != 4 {
            return Err(format!("the IOSurface must be 'RGBA', 4 bytes per element (is {fmt:#x})"));
        }
        let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.ok_or("not a Metal device")?;
        let dev: &ProtocolObject<dyn MTLDevice> = hal.raw_device();
        let desc = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::RGBA8Unorm, w, h, false) };
        desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        desc.setStorageMode(MTLStorageMode::Shared);
        let raw: Retained<ProtocolObject<dyn MTLTexture>> =
            dev.newTextureWithDescriptor_iosurface_plane(&desc, surface, 0).ok_or("newTextureWithDescriptor:iosurface:plane: failed")?;
        let size = wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 };
        let ht = unsafe {
            wgpu::hal::metal::Device::texture_from_raw(
                raw,
                wgpu::TextureFormat::Rgba8Unorm,
                MTLTextureType::Type2D,
                1,
                1,
                wgpu::hal::CopyExtent { width: w as u32, height: h as u32, depth: 1 },
                None,
            )
        };
        drop(hal);
        Ok(unsafe {
            ctx.device.create_texture_from_hal::<wgpu::hal::api::Metal>(
                ht,
                &wgpu::TextureDescriptor {
                    label: Some("irys iosurface"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::TextureUses::UNINITIALIZED,
            )
        })
    }
}

fn render(s: &mut IrysScene, key: usize, make: impl FnOnce(&GpuContext) -> Result<wgpu::Texture, String>, spp: u32) -> i32 {
    render_into(s, key, make, spp, false)
}

fn render_into(s: &mut IrysScene, key: usize, make: impl FnOnce(&GpuContext) -> Result<wgpu::Texture, String>, spp: u32, progressive: bool) -> i32 {
    let ctx = s.look_ctx();
    if !s.targets.contains_key(&key) {
        match make(ctx) {
            Ok(t) => {
                if (t.width() as usize, t.height() as usize) != s.look.size() {
                    return fail(format!("surface is {}×{}, scene {:?}", t.width(), t.height(), s.look.size()));
                }
                let p = Present::new(&s.look, &t);
                s.targets.insert(key, (t, p));
            }
            Err(e) => return fail(e),
        }
    }
    let (_, p) = &s.targets[&key];
    let spp = spp.max(1);
    if progressive {
        let first = s.accumulated;
        p.render_samples(&s.look, &s.camera, &s.opts, first, spp);
        s.accumulated = first + spp;
    } else {
        p.render(&s.look, &s.camera, &Opts { spp, ..s.opts.clone() });
        s.accumulated = 0;
    }
    0
}

impl IrysScene {
    fn look_ctx(&self) -> &'static GpuContext {
        irys_diff::gpu::context().expect("the context outlives every scene")
    }
}

/// Render `spp` samples into `surface` (an `IOSurfaceRef`, 'RGBA', the
/// scene's size): written on the device, no readback, finished on return.
/// The surface's Metal texture is made once and kept until the scene is
/// destroyed; pass the same surface each frame.
///
/// # Safety
/// `s` from [`irys_scene_load`]; `surface` a live `IOSurfaceRef` that
/// outlives the scene.
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_render_iosurface(s: *mut IrysScene, surface: *const std::ffi::c_void, spp: u32) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else { return fail("null scene") };
    let Some(sp) = NonNull::new(surface as *mut objc2_io_surface::IOSurfaceRef) else { return fail("null surface") };
    let r: &objc2_io_surface::IOSurfaceRef = unsafe { sp.as_ref() };
    render(s, surface as usize, |ctx| surface::texture(ctx, r), spp)
}

/// Progressive: add `spp` samples to the image accumulated since the view
/// last changed and present the running mean into `surface`. Call once per
/// display frame while the view holds still; [`irys_scene_sample_count`] says
/// how far it has converged. A camera or transform change starts over.
///
/// # Safety
/// As [`irys_scene_render_iosurface`].
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_accumulate_iosurface(s: *mut IrysScene, surface: *const std::ffi::c_void, spp: u32) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else { return fail("null scene") };
    let Some(sp) = NonNull::new(surface as *mut objc2_io_surface::IOSurfaceRef) else { return fail("null surface") };
    let r: &objc2_io_surface::IOSurfaceRef = unsafe { sp.as_ref() };
    render_into(s, surface as usize, |ctx| surface::texture(ctx, r), spp, true)
}

/// [`irys_scene_render_iosurface`] by global IOSurface id
/// (`IOSurfaceGetID`; `IOSurfaceLookup` finds it in this process).
///
/// # Safety
/// `s` from [`irys_scene_load`].
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_render_iosurface_id(s: *mut IrysScene, id: u32, spp: u32) -> i32 {
    let Some(sr) = objc2_io_surface::IOSurfaceRef::lookup(id) else { return fail(format!("no IOSurface {id}")) };
    let ptr = &*sr as *const objc2_io_surface::IOSurfaceRef as *const std::ffi::c_void;
    let r = unsafe { irys_scene_render_iosurface(s, ptr, spp) };
    // the scene keeps a texture of the surface; keep the surface alive too
    std::mem::forget(sr);
    r
}

/// The readback path, for comparison: render and copy the sRGB8 frame
/// (`width · height · 4` bytes, RGBA, rows packed) into `out`.
///
/// # Safety
/// `s` from [`irys_scene_load`]; `out` holds `width · height · 4` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn irys_scene_render_rgba8(s: *mut IrysScene, out: *mut u8, spp: u32) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else { return fail("null scene") };
    if out.is_null() {
        return fail("null output");
    }
    let (w, h) = s.look.size();
    let f = s.look.render(&s.camera, &Opts { spp: spp.max(1), ..Opts::default() });
    let o = unsafe { std::slice::from_raw_parts_mut(out, w * h * 4) };
    let enc = |c: f32| {
        let x = c.clamp(0.0, 1.0);
        let v = if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
        (v * 255.0).round() as u8
    };
    for p in 0..w * h {
        o[4 * p..4 * p + 4].copy_from_slice(&[enc(f.rgb[3 * p]), enc(f.rgb[3 * p + 1]), enc(f.rgb[3 * p + 2]), 255]);
    }
    0
}
