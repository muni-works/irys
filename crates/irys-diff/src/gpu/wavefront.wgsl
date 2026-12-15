// The phase 2a wavefront: everything a path does except evaluate the BSDF.
//
// `f` is not here. It is the tang IR's own WGSL (`ggx::Graph`'s eval
// lowering), dispatched between `bounce` and `update` as its own kernels and
// read back through binding 9. Forward and replay dispatch the same
// pipelines over the same bind groups, so `f` is the same instructions on
// the same inputs in both passes, and so is everything in this file — the
// replay differs from the forward pass only in `params.replay`, which gates
// the `δf` write and nothing that feeds the path.
//
// Scene (phase 2b): `prb::Scene`'s two trees, flattened from irys-core's
// `Bvh::flatten` into one node array — the opaque tree (triangles + analytic
// spheres and discs) rooted at node 0, the splat tree at `splat_root` — and
// walked with a fixed-order stack, so a ray visits the same nodes in the same
// order every time it is traced. Splats are 3DGRT-style: their 3σ boxes are
// the proxies in the tree, and a ray collects them in (t, index) order, K at a
// time, compositing front to back up to the opaque hit.

struct Params {
    seed: vec2<u32>,      // (lo, hi) of the u64 frame seed
    size: vec2<u32>,      // image w, h
    spp: u32,
    nw: u32,              // wavelengths per path, 1..4
    paths: u32,           // paths in this chunk
    replay: u32,
    eye: vec4<f32>,
    fwd: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    tan_half: f32,
    albedo: f32,
    alpha: f32,           // the roughness the sampler draws at
    eps: f32,             // ray offset off a surface, and the hit's t_min / 10
    resp: vec4<f32>,      // spectrum::RESPONSE_NORM × band / (spp × nw)
    pixels: u32,
    inv_n: f32,           // 1 / (pixels × 3), the L2 mean
    checker: f32,         // checker square size, 0 for plain
    splat_root: u32,      // node index of the splat tree, NONE without one
    splat_base: u32,      // first splat record in `geo`, in vec4s
    inst_base: u32,       // first instance record in `geo`, in vec4s
    nee: u32,             // next-event estimation + MIS on
    cap: u32,             // paths a chunk holds: light lanes start at cap × nw
    base: u32,            // this chunk's first path in the frame
    total: u32,           // paths in the frame
    points: u32,          // point mode: camera-plane points from `points_in`, pairs keyed together
    rt: u32,              // trace through the hardware ray queries (`rt.wgsl`) when compiled in
    sun: vec4<f32>,       // unit sun direction, κ
    env: vec4<f32>,       // sun radiance, sky scale, `Env::sun_pick`, vMF normaliser κ / (2π (1 − e^{−2κ}))
    light: vec4<f32>,     // phase 3: emitter triangles, env pick share, emitter area, emission
    restir: vec4<u32>,    // phase 3 ReSTIR DI: (k << 8 | radius px, candidates M0 (0 = off), temporal, M cap)
    guide: vec4<f32>,     // phase 3 guiding: (mix c, 0, 0, 0)
    gmin: vec4<f32>,      // grid origin, 1 / cell size
    gres: vec4<u32>,      // grid cells per axis, flags (1 on, 2 training)
    gres2: vec4<u32>,     // records per path, cells, samples a cell needs, 0
    qmc: vec4<u32>,       // phase 3 sampler: (Sobol on, wavelengths by importance, 0, 0)
    rr: vec4<f32>,        // phase 3 Russian roulette: (on, first vertex, survival floor, 0)
    dband: vec4<f32>,     // `Scene::diffuse_bands`: (d0, d1, d2, on)
    splat: vec4<u32>,     // `Scene::splat_grad`: (on, records per path, 0, 0)
}

const NONE: u32 = 0xffffffffu;
const LEAF: u32 = 0x80000000u;

struct Path {
    o: vec4<f32>,
    d: vec4<f32>,
    tp: vec4<f32>,        // throughput per wavelength
    rad: vec4<f32>,       // L_j per wavelength
    rng: vec2<u32>,       // SplitMix64 state (lo, hi)
    alive: u32,
    pdf: f32,             // the pdf of the ray's own BSDF sample (MIS at the next hit), 0 for none
}

// Speed round 3: what only a conductor vertex's lanes need, out of `Path`
// (which every kernel loads and stores per bounce) into two vec4s per path
// that `bounce` writes and `update` reads only where `lane_bits` says so:
// [2i] the light sample (ω_L, s = cos w_L / p_L), [2i + 1] (cos_i, pdf · 1/q
// of the BSDF sample, the light sample is an emitter (1) or the environment
// (0), 0).
@group(0) @binding(71) var<storage, read_write> cold: array<vec4<f32>>;

// Speed round 3: each path's wavelengths (nm), by frame index, as `gen`
// drew them: `bounce` and `update` read them where a radiance is added, and
// scoring reads them instead of rebuilding them from the generator.
@group(0) @binding(72) var<storage, read_write> lams: array<vec4<f32>>;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> paths: array<Path>;
@group(0) @binding(2) var<storage, read_write> c_ci: array<f32>;
@group(0) @binding(3) var<storage, read_write> c_co: array<f32>;
@group(0) @binding(4) var<storage, read_write> c_ch: array<f32>;
@group(0) @binding(5) var<storage, read_write> c_oh: array<f32>;
@group(0) @binding(6) var<storage, read_write> c_b0: array<f32>;
@group(0) @binding(7) var<storage, read_write> c_b1: array<f32>;
@group(0) @binding(8) var<storage, read_write> c_b2: array<f32>;
@group(0) @binding(9) var<storage, read> f_in: array<f32>;
@group(0) @binding(10) var<storage, read> l_in: array<f32>;
@group(0) @binding(11) var<storage, read> dl_in: array<f32>;
@group(0) @binding(12) var<storage, read_write> df_out: array<f32>;
@group(0) @binding(13) var<storage, read_write> l_out: array<f32>;
@group(0) @binding(14) var<storage, read_write> grad: array<f32>;
@group(0) @binding(15) var<storage, read> dtheta: array<f32>;
// Scoring on the device (piece 1): image, L2 loss, per-lane δL.
@group(0) @binding(17) var<storage, read_write> img: array<f32>;
@group(0) @binding(18) var<storage, read> target_img: array<f32>;
@group(0) @binding(19) var<storage, read_write> d_img: array<f32>;
@group(0) @binding(20) var<storage, read_write> sq: array<f32>;
@group(0) @binding(21) var<storage, read_write> loss_out: array<f32>;
@group(0) @binding(22) var<storage, read_write> dl_out: array<f32>;
// The scene: nodes (min.xyz, a) (max.xyz, b | LEAF), leaf prim indices, and
// records: opaque prims (three vec4 each, from 0), instances (four from
// `inst_base`: world → local rows, then (blas root, prim base, albedo,
// checker on)),
// splats (four from `splat_base`). Node 0 is the top-level tree's root.
@group(0) @binding(23) var<storage, read> nodes: array<vec4<f32>>;
@group(0) @binding(24) var<storage, read> prim_ids: array<u32>;
@group(0) @binding(25) var<storage, read> geo: array<vec4<f32>>;
// Phase 2d: the camera-plane points of a point-mode frame (`Scene::set_points`).
@group(0) @binding(26) var<storage, read> points_in: array<vec2<f32>>;
// The training batch: with `points` == 2, each point's own primary ray
// (origin, direction: two vec4) instead of the camera's.
@group(0) @binding(37) var<storage, read> rays_in: array<vec4<f32>>;
// Phase 3: emitter triangles in world space, three vec4 each — (v0, cdf),
// (v1, 0), (v2, 0) — the cumulative area share light sampling picks by.
@group(0) @binding(40) var<storage, read> lights: array<vec4<f32>>;
// Phase 3 sampler (`qmc.rs`): Sobol's four direction matrices (32 words
// each; the device reads dimensions 1–3 from the byte tables instead),
// the wavelength CDF's 257 f32s as bits, then `qmc::byte_tables` at
// `SOBOL_OFF` and `qmc::value_keys` at `QKEY_OFF`.
@group(0) @binding(56) var<storage, read> qtab: array<u32>;
// Spectral diffuse albedo (`Scene::diffuse_bands`): each path's own δd,
// summed over its vertices in bounce order during the replay; the host
// sums paths in index order. No atomics, so the replay stays exact.
@group(0) @binding(73) var<storage, read_write> dalb: array<vec4<f32>>;
// Splat gradients (`Scene::splat_grad`), replay only: per path slot up to
// `params.splat.y` records, one per splat a segment crossed, in bounce
// then compositing order — the splat's index and its (∂dc_r, ∂dc_g, ∂dc_b,
// ∂opacity), already weighted by δL and summed over the path's lanes. The
// host adds them in path order after each chunk; a count past the
// capacity is reported, never wrapped.
@group(0) @binding(74) var<storage, read_write> srec_i: array<u32>;
@group(0) @binding(75) var<storage, read_write> srec_g: array<vec4<f32>>;
@group(0) @binding(76) var<storage, read_write> srec_n: array<u32>;
// Speed piece 2, lane compaction (`compact.wgsl`): `bounce` stages a
// conductor vertex's two lane groups here — (cos_i, cos_o, cos_h, o·h) for
// the BSDF sample, then for the light sample — and says which it wrote in
// `lane_bits` (1 BSDF, 2 light). A deterministic scan turns the bits into
// each path's first compact lane group (`lane_off` + `lane_top`), `scatter`
// writes the graph's columns only there, and the eval IR runs only over
// those lanes. Diffuse and dead vertices cost the graph nothing.
@group(0) @binding(59) var<storage, read_write> lane_bits: array<u32>;
@group(0) @binding(60) var<storage, read_write> stage: array<vec4<f32>>;
@group(0) @binding(61) var<storage, read_write> lane_off: array<u32>;
@group(0) @binding(62) var<storage, read_write> lane_top: array<u32>;

// Path `i`'s first compact lane group.
fn lane_slot(i: u32) -> u32 {
    return lane_off[i] + lane_top[i / 256u];
}

const PI: f32 = 3.14159265358979;

// ---- prb::Rng, exactly: SplitMix64 on (lo, hi) u32 pairs ----

const GOLDEN: vec2<u32> = vec2<u32>(0x7f4a7c15u, 0x9e3779b9u);
const M1: vec2<u32> = vec2<u32>(0x1ce4e5b9u, 0xbf58476du);
const M2: vec2<u32> = vec2<u32>(0x133111ebu, 0x94d049bbu);

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

// Full 32×32 → 64 product through 16-bit halves.
fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return vec2<u32>((p00 & 0xffffu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}

// Low 64 bits of a 64×64 product (wrapping_mul).
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = mul32(a.x, b.x);
    return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);
}

// Shift right by 0 < s < 32.
fn shr64(a: vec2<u32>, s: u32) -> vec2<u32> {
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

fn rng_next(s: ptr<function, vec2<u32>>) -> vec2<u32> {
    *s = add64(*s, GOLDEN);
    var z = *s;
    z = mul64(z ^ shr64(z, 30u), M1);
    z = mul64(z ^ shr64(z, 27u), M2);
    return z ^ shr64(z, 31u);
}

fn rng_new(path: u32) -> vec2<u32> {
    var s = params.seed ^ mul64(vec2<u32>(path, 0u), GOLDEN);
    _ = rng_next(&s);
    return s;
}

// The CPU's `(z >> 11) · 2⁻⁵³`, cut to the 24 bits an f32 holds: the same
// draw, rounded toward zero.
fn rand(s: ptr<function, vec2<u32>>) -> f32 {
    return f32(rng_next(s).y >> 8u) * (1.0 / 16777216.0);
}

// ---- the scene ----

// `prb::Env::radiance`.
fn sky(d: vec3<f32>, lambda: f32) -> f32 {
    let tint = 1.0 + 0.4 * (550.0 - lambda) / 200.0;
    return tint * params.env.y * (0.15 + 0.25 * max(d.z, 0.0))
        + params.env.x * exp(params.sun.w * (dot(d, params.sun.xyz) - 1.0));
}

// `prb::Env::pdf`: sun pick × vMF + the rest uniform over the sphere.
fn light_pdf(d: vec3<f32>) -> f32 {
    let vmf = params.env.w * exp(params.sun.w * (dot(d, params.sun.xyz) - 1.0));
    return params.env.z * vmf + (1.0 - params.env.z) * (0.25 / PI);
}

// `prb::Env::sample`.
fn light_sample(u: vec3<f32>) -> vec3<f32> {
    let phi = 2.0 * PI * u.z;
    if (u.x < params.env.z) {
        let k = params.sun.w;
        let c = clamp(1.0 + log(u.y + (1.0 - u.y) * exp(-2.0 * k)) / k, -1.0, 1.0);
        let r = sqrt(max(1.0 - c * c, 0.0));
        let m = params.sun.xyz;
        return basis_t(m) * (r * cos(phi)) + basis_b(m) * (r * sin(phi)) + m * c;
    }
    let z = 1.0 - 2.0 * u.y;
    let r = sqrt(max(1.0 - z * z, 0.0));
    return vec3<f32>(r * cos(phi), r * sin(phi), z);
}

// ---- phase 3: emitters (`prb::Scene::sample_light`) ----

struct LightDraw {
    dir: vec3<f32>,
    pdf: f32,
    dist: f32,
    emitter: bool,
    ok: bool,
    nl: vec3<f32>,     // the emitter's normal at the point; 0 for the environment
}

fn light_le(d: vec3<f32>, emitter: bool, l: f32) -> f32 {
    return select(sky(d, l), params.light.w, emitter);
}

fn light_pdf_env(d: vec3<f32>) -> f32 {
    let pe = params.light.y;
    return select(pe * light_pdf(d), 0.0, pe == 0.0);
}

fn light_pdf_emitter(t: f32, cos_l: f32) -> f32 {
    return (1.0 - params.light.y) * t * t / (params.light.z * abs(cos_l));
}

// `Lights::pick`: the first triangle whose cumulative share exceeds `u`.
fn pick_light(u: f32) -> u32 {
    let n = u32(params.light.x);
    var lo = 0u;
    var hi = n;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) / 2u;
        if (lights[3u * mid].w <= u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return min(lo, n - 1u);
}

fn sample_light(x: vec3<f32>, u: vec3<f32>) -> LightDraw {
    let pe = params.light.y;
    if (u.x < pe) {
        let dir = light_sample(vec3<f32>(u.x / pe, u.y, u.z));
        return LightDraw(dir, pe * light_pdf(dir), 3.4e38, false, true, vec3<f32>(0.0));
    }
    let k = pick_light((u.x - pe) / (1.0 - pe));
    let a = lights[3u * k].xyz;
    let b = lights[3u * k + 1u].xyz;
    let c = lights[3u * k + 2u].xyz;
    let r = sqrt(u.y);
    let b0 = 1.0 - r;
    let b1 = u.z * r;
    let q = a * b0 + b * b1 + c * (1.0 - b0 - b1);
    let v = q - x;
    let d2 = dot(v, v);
    let dist = sqrt(d2);
    let dir = v / dist;
    let nl = normalize(cross(b - a, c - a));
    let cos_l = -dot(nl, dir);
    let pdf = (1.0 - pe) * d2 / (params.light.z * cos_l);
    let ok = dist > 0.0 && cos_l > 0.0 && pdf < 3.4e38;
    return LightDraw(dir, pdf, dist, true, ok, nl);
}

// The power heuristic.
fn mis(a: f32, b: f32) -> f32 {
    let s = a * a + b * b;
    return select(0.0, a * a / s, s > 0.0);
}

struct Hit {
    t: f32,
    prim: u32,   // opaque prim record, NONE on a miss
    inst: u32,   // instance record
}

// The slab test, as `Ray::intersect_aabb`: (enter, exit), enter > exit on a
// miss.
fn slab(o: vec3<f32>, inv: vec3<f32>, n: u32) -> vec2<f32> {
    let lo = (nodes[2u * n].xyz - o) * inv;
    let hi = (nodes[2u * n + 1u].xyz - o) * inv;
    let a = min(lo, hi);
    let b = max(lo, hi);
    let enter = max(max(a.x, a.y), max(a.z, 0.0));
    let exit = min(b.x, min(b.y, b.z));
    return vec2<f32>(enter, exit);
}

fn node_a(n: u32) -> u32 {
    return bitcast<u32>(nodes[2u * n].w);
}

fn node_b(n: u32) -> u32 {
    return bitcast<u32>(nodes[2u * n + 1u].w);
}

// One opaque prim: kind in `r0.w` (0 triangle, 1 sphere, 2 disc).
fn hit_prim(o: vec3<f32>, d: vec3<f32>, i: u32, tmin: f32) -> f32 {
    let r0 = geo[3u * i];
    let r1 = geo[3u * i + 1u];
    let r2 = geo[3u * i + 2u];
    let kind = u32(r0.w);
    if (kind == 0u) {
        // Möller–Trumbore, double-sided.
        let e1 = r1.xyz - r0.xyz;
        let e2 = r2.xyz - r0.xyz;
        let pv = cross(d, e2);
        let det = dot(e1, pv);
        if (abs(det) < 1e-12) { return -1.0; }
        let inv = 1.0 / det;
        let tv = o - r0.xyz;
        let u = dot(tv, pv) * inv;
        if (u < 0.0 || u > 1.0) { return -1.0; }
        let qv = cross(tv, e1);
        let v = dot(d, qv) * inv;
        if (v < 0.0 || u + v > 1.0) { return -1.0; }
        return dot(e2, qv) * inv;
    }
    if (kind == 1u) {
        // `d` is an instance-local direction, not unit: t stays the world
        // ray's parameter.
        let oc = o - r0.xyz;
        let a = dot(d, d);
        let b = dot(oc, d);
        let c = dot(oc, oc) - r2.w * r2.w;
        let disc = b * b - a * c;
        if (disc < 0.0) { return -1.0; }
        let sq = sqrt(disc);
        let t0 = (-b - sq) / a;
        if (t0 > tmin) { return t0; }
        return (-b + sq) / a;
    }
    let n = r1.xyz;
    let den = dot(d, n);
    if (den == 0.0) { return -1.0; }
    let q = o - r0.xyz;
    let t = -dot(q, n) / den;
    let p = q + d * t;
    if (dot(p, p) > r2.w * r2.w) { return -1.0; }
    return t;
}

// One bottom-level tree, from `root`, for a ray already in its instance's
// space: the closest prim in (tmin, tmax). Near child first (left on a tie),
// far child pushed under it; the walk is a function of the ray alone, so
// replay retraces it.
fn walk_blas(o: vec3<f32>, d: vec3<f32>, root: u32, prim_base: u32, tmin: f32, tmax: f32) -> Hit {
    let inv = 1.0 / d;
    var best = Hit(tmax, NONE, NONE);
    var stack: array<u32, 64>;
    var sp = 1u;
    stack[0] = root;
    loop {
        if (sp == 0u) { break; }
        sp = sp - 1u;
        let n = stack[sp];
        let e = slab(o, inv, n);
        if (e.x > e.y || e.x >= best.t || e.y <= tmin) { continue; }
        let a = node_a(n);
        let b = node_b(n);
        if ((b & LEAF) != 0u) {
            for (var k = a; k < a + (b & ~LEAF); k = k + 1u) {
                let i = prim_base + prim_ids[k];
                let t = hit_prim(o, d, i, tmin);
                if (t > tmin && t < best.t) {
                    best = Hit(t, i, NONE);
                }
            }
            continue;
        }
        let ea = slab(o, inv, a);
        let eb = slab(o, inv, b);
        let ha = ea.x <= ea.y;
        let hb = eb.x <= eb.y;
        if (ha && hb) {
            if (ea.x <= eb.x) {
                stack[sp] = b;
                stack[sp + 1u] = a;
            } else {
                stack[sp] = a;
                stack[sp + 1u] = b;
            }
            sp = sp + 2u;
        } else if (ha) {
            stack[sp] = a;
            sp = sp + 1u;
        } else if (hb) {
            stack[sp] = b;
            sp = sp + 1u;
        }
    }
    return best;
}

// The world ray in instance `k`'s space, `(o, d)` with `d` not renormalised,
// so a local hit's t is the world ray's.
fn to_local(k: u32, o: vec3<f32>, d: vec3<f32>) -> array<vec3<f32>, 2> {
    let r = params.inst_base + 4u * k;
    let m0 = geo[r];
    let m1 = geo[r + 1u];
    let m2 = geo[r + 2u];
    return array<vec3<f32>, 2>(
        vec3<f32>(dot(m0.xyz, o) + m0.w, dot(m1.xyz, o) + m1.w, dot(m2.xyz, o) + m2.w),
        vec3<f32>(dot(m0.xyz, d), dot(m1.xyz, d), dot(m2.xyz, d)),
    );
}

// Closest opaque hit in (tmin, tmax), or with `any` the first found: the
// top-level tree (`irys_core::Tlas::flatten`, rooted at node 0) walked like
// a bottom-level one, each leaf's instances in leaf order, each through its
// own bottom-level walk.
fn intersect_sw(o: vec3<f32>, d: vec3<f32>, tmax: f32, any: bool) -> Hit {
    // Origins are pushed off their surface by `offset_ray`.
    let tmin = 0.0;
    let inv = 1.0 / d;
    var best = Hit(tmax, NONE, NONE);
    var stack: array<u32, 32>;
    var sp = 1u;
    stack[0] = 0u;
    loop {
        if (sp == 0u) { break; }
        sp = sp - 1u;
        let n = stack[sp];
        let e = slab(o, inv, n);
        if (e.x > e.y || e.x >= best.t || e.y <= tmin) { continue; }
        let a = node_a(n);
        let b = node_b(n);
        if ((b & LEAF) != 0u) {
            for (var k = a; k < a + (b & ~LEAF); k = k + 1u) {
                let inst = prim_ids[k];
                let info = geo[params.inst_base + 4u * inst + 3u];
                let l = to_local(inst, o, d);
                let h = walk_blas(l[0], l[1], bitcast<u32>(info.x), bitcast<u32>(info.y), tmin, best.t);
                if (h.prim != NONE) {
                    best = Hit(h.t, h.prim, inst);
                    if (any) { return best; }
                }
            }
            continue;
        }
        let ea = slab(o, inv, a);
        let eb = slab(o, inv, b);
        let ha = ea.x <= ea.y;
        let hb = eb.x <= eb.y;
        if (ha && hb) {
            if (ea.x <= eb.x) {
                stack[sp] = b;
                stack[sp + 1u] = a;
            } else {
                stack[sp] = a;
                stack[sp + 1u] = b;
            }
            sp = sp + 2u;
        } else if (ha) {
            stack[sp] = a;
            sp = sp + 1u;
        } else if (hb) {
            stack[sp] = b;
            sp = sp + 1u;
        }
    }
    return best;
}

// Off-surface origin, `prb::offset`: along the normal by
// ε = max(2⁻¹⁵ |x|∞, 2⁻¹⁷ (|o|∞ + t)). The first term is Wächter & Binder's
// ("A Fast and Robust Method for Avoiding Self-Intersection", Ray Tracing
// Gems ch. 6) 256 ulps of the position; their per-coordinate integer form
// assumes a barycentric hit point, and ours is o + t d, whose rounding grows
// with |o| + t — a floor at z = 0 seen from 5 m has z error ~ulp(5 m), not
// ulp(0) — hence the second. Both scale with the scene; hits need only t > 0.
fn offset_ray(x: vec3<f32>, n: vec3<f32>, o: vec3<f32>, t: f32) -> vec3<f32> {
    let ax = abs(x);
    let ao = abs(o);
    let e = max(max(ax.x, max(ax.y, ax.z)) * (1.0 / 32768.0), (max(ao.x, max(ao.y, ao.z)) + t) * (1.0 / 131072.0));
    return x + n * e;
}

// Anything in the way of a shadow ray to the environment.
fn occluded(o: vec3<f32>, d: vec3<f32>) -> bool {
    return intersect(o, d, 3.4e38, true).prim != NONE;
}

// The world normal at a hit: the prim's local normal by the inverse
// transpose of the instance's linear part (the transpose of world → local).
fn hit_normal(h: Hit, o: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let l = to_local(h.inst, o, d);
    let nl = prim_normal(h.prim, l[0] + l[1] * h.t);
    let r = params.inst_base + 4u * h.inst;
    return normalize(geo[r].xyz * nl.x + geo[r + 1u].xyz * nl.y + geo[r + 2u].xyz * nl.z);
}

fn prim_normal(i: u32, x: vec3<f32>) -> vec3<f32> {
    let r0 = geo[3u * i];
    let r1 = geo[3u * i + 1u];
    let kind = u32(r0.w);
    if (kind == 0u) {
        return normalize(cross(r1.xyz - r0.xyz, geo[3u * i + 2u].xyz - r0.xyz));
    }
    if (kind == 1u) {
        return normalize(x - r0.xyz);
    }
    return r1.xyz;
}

fn prim_conductor(i: u32) -> bool {
    return geo[3u * i + 1u].w == 0.0;
}

fn prim_emitter(i: u32) -> bool {
    return geo[3u * i + 1u].w == 2.0;
}

fn albedo_at(x: vec3<f32>, checker: bool) -> f32 {
    if (checker && params.checker > 0.0) {
        let c = floor(x.x / params.checker) + floor(x.y / params.checker);
        if (c - 2.0 * floor(c * 0.5) == 1.0) {
            return params.albedo * 0.55;
        }
    }
    return params.albedo;
}

// ---- splats: 3DGRT-style ordered hit collection ----

const K: u32 = 16u;

// `Splats::intersect`: the Gaussian's peak along the ray, `(t, α)`; α < 0
// for a miss or past 3σ.
fn hit_splat(o: vec3<f32>, d: vec3<f32>, i: u32) -> vec2<f32> {
    let base = params.splat_base + 4u * i;
    let c = geo[base];
    let a0 = geo[base + 1u];
    let a1 = geo[base + 2u];
    let delta = o - c.xyz;
    let ad = vec3<f32>(
        a0.x * d.x + a0.y * d.y + a0.z * d.z,
        a0.y * d.x + a0.w * d.y + a1.x * d.z,
        a0.z * d.x + a1.x * d.y + a1.y * d.z,
    );
    let den = dot(d, ad);
    if (!(den > 0.0)) { return vec2<f32>(0.0, -1.0); }
    let t = -dot(delta, ad) / den;
    let q = delta + t * d;
    let aq = vec3<f32>(
        a0.x * q.x + a0.y * q.y + a0.z * q.z,
        a0.y * q.x + a0.w * q.y + a1.x * q.z,
        a0.z * q.x + a1.x * q.y + a1.y * q.z,
    );
    let d2 = max(dot(q, aq), 0.0);
    if (d2 > 9.0) { return vec2<f32>(t, -1.0); }
    return vec2<f32>(t, c.w * exp(-0.5 * d2));
}

// (t, i) strictly after (t0, i0): the order splats are composited in, a
// total order, so ties never depend on the walk.
fn after(t: f32, i: u32, t0: f32, i0: u32) -> bool {
    return t > t0 || (t == t0 && i0 != NONE && i > i0);
}

struct Segment {
    rad: vec3<f32>,   // Σ T α c, linear sRGB
    tr: f32,          // Π (1 − α)
}

// `splats::composite` over (tmin, tmax): rounds of "the K nearest splats
// after the last one composited", each a full walk of the splat tree that
// keeps a sorted K-buffer and culls boxes beyond its last entry once full.
fn composite(o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32) -> Segment {
    let z = vec4<f32>(0.0);
    return composite_x(o, d, tmin, tmax, false, 0u, z, z, z, z, z);
}

// The compositor, and with `grad` its replay: the same walk, the same
// arithmetic for the segment, and per splat crossed a record of
// `prb.rs`'s derivative — ∂L/∂α_s = τ T_s c_s − (E − E_≤s + R) / (1 − α_s)
// and ∂L/∂dc = τ T_s α_s SH_C0 b(λ) — with E the segment's emission and
// R the light beyond it per lane, from a first, plain walk.
fn composite_x(
    o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32,
    grad: bool, slot: u32, lam: vec4<f32>, tau: vec4<f32>, dl: vec4<f32>,
    e_seg: vec4<f32>, r_beyond: vec4<f32>,
) -> Segment {
    var seg = Segment(vec3<f32>(0.0), 1.0);
    var e_incl = vec4<f32>(0.0);
    if (params.splat_root == NONE) { return seg; }
    let inv = 1.0 / d;
    var t0 = tmin;
    var i0 = NONE;
    for (var round = 0u; round < 256u; round = round + 1u) {
        var kt: array<f32, 16>;
        var ki: array<u32, 16>;
        var ka: array<f32, 16>;
        var cnt = 0u;
        var stack: array<u32, 64>;
        var sp = 1u;
        stack[0] = params.splat_root;
        loop {
            if (sp == 0u) { break; }
            sp = sp - 1u;
            let n = stack[sp];
            let e = slab(o, inv, n);
            if (e.x > e.y || e.y < t0 || e.x >= tmax) { continue; }
            if (cnt == K && e.x > kt[K - 1u]) { continue; }
            let a = node_a(n);
            let b = node_b(n);
            if ((b & LEAF) != 0u) {
                for (var k = a; k < a + (b & ~LEAF); k = k + 1u) {
                    let i = prim_ids[k];
                    let h = hit_splat(o, d, i);
                    if (h.y <= 0.0 || h.x >= tmax || !after(h.x, i, t0, i0)) { continue; }
                    if (cnt == K && !(h.x < kt[K - 1u] || (h.x == kt[K - 1u] && i < ki[K - 1u]))) {
                        continue;
                    }
                    // Sorted insert by (t, i).
                    var j = min(cnt, K - 1u);
                    loop {
                        if (j == 0u) { break; }
                        let pt = kt[j - 1u];
                        if (pt < h.x || (pt == h.x && ki[j - 1u] < i)) { break; }
                        kt[j] = kt[j - 1u];
                        ki[j] = ki[j - 1u];
                        ka[j] = ka[j - 1u];
                        j = j - 1u;
                    }
                    kt[j] = h.x;
                    ki[j] = i;
                    ka[j] = h.y;
                    cnt = min(cnt + 1u, K);
                }
                continue;
            }
            // Children in index order: the K-buffer's order is the (t, i)
            // order whatever the walk, so no near-first sort is needed.
            stack[sp] = b;
            stack[sp + 1u] = a;
            sp = sp + 2u;
        }
        for (var k = 0u; k < cnt; k = k + 1u) {
            let alpha = clamp(ka[k], 0.0, 1.0);
            let c = geo[params.splat_base + 4u * ki[k] + 3u].xyz;
            if (grad && alpha > 0.0) {
                let op = geo[params.splat_base + 4u * ki[k]].w;
                var g = vec4<f32>(0.0);
                for (var w = 0u; w < params.nw; w = w + 1u) {
                    let bw = band_weights(lam[w]);
                    let cs = splat_lambda(c, lam[w]);
                    let e = tau[w] * seg.tr * alpha * cs;
                    e_incl[w] = e_incl[w] + e;
                    let s = dl[w] * tau[w] * seg.tr * alpha * 0.28209479;
                    let basis = vec3<f32>(bw.z, bw.y, bw.x);
                    g = g + vec4<f32>(select(vec3<f32>(0.0), s * basis, c > vec3<f32>(0.0)), 0.0);
                    if (alpha < 1.0 && op > 0.0) {
                        let da = tau[w] * seg.tr * cs - (e_seg[w] - e_incl[w] + r_beyond[w]) / (1.0 - alpha);
                        g.w = g.w + dl[w] * da * alpha / op;
                    }
                }
                let n = srec_n[slot];
                if (n < params.splat.y) {
                    srec_i[slot * params.splat.y + n] = ki[k];
                    srec_g[slot * params.splat.y + n] = g;
                }
                srec_n[slot] = n + 1u;
            }
            seg.rad = seg.rad + seg.tr * alpha * c;
            seg.tr = seg.tr * (1.0 - alpha);
            if (seg.tr <= 1e-4) {
                seg.tr = 0.0;
                return seg;
            }
        }
        if (cnt < K) { return seg; }
        t0 = kt[K - 1u];
        i0 = ki[K - 1u];
    }
    return seg;
}

// `prb::splat_radiance`: sRGB onto the three hats (450 b, 550 g, 650 r).
fn splat_lambda(rgb: vec3<f32>, l: f32) -> f32 {
    let w = band_weights(l);
    return w.x * rgb.z + w.y * rgb.y + w.z * rgb.x;
}

// Duff et al. 2017, as `prb::basis`.
fn basis_t(n: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
}

fn basis_b(n: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(b, s + n.y * n.y * a, -n.y);
}

fn smith_lambda(a2: f32, c: f32) -> f32 {
    let c2 = c * c;
    return (sqrt(1.0 + a2 * (1.0 - c2) / c2) - 1.0) * 0.5;
}

// `ggx::pdf`: the sampler's own density, detached.
fn ggx_pdf(alpha: f32, co: f32, ch: f32) -> f32 {
    let a2 = alpha * alpha;
    let k = ch * ch * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * k * k);
    return d / (1.0 + smith_lambda(a2, co)) / (4.0 * co);
}

// `ggx::sample` (Heitz 2018), f32. Returns (wi, pdf).
fn ggx_sample(alpha: f32, wo: vec3<f32>, u: vec2<f32>) -> vec4<f32> {
    let vh = normalize(vec3<f32>(alpha * wo.x, alpha * wo.y, wo.z));
    let len2 = vh.x * vh.x + vh.y * vh.y;
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    if (len2 > 0.0) {
        t1 = vec3<f32>(-vh.y, vh.x, 0.0) * (1.0 / sqrt(len2));
    }
    let t2 = cross(vh, t1);
    let r = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    let p1 = r * cos(phi);
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * r * sin(phi);
    let p3 = sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0));
    let nh = t1 * p1 + t2 * p2 + vh * p3;
    let h = normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(nh.z, 1e-12)));
    let oh = dot(wo, h);
    let wi = 2.0 * oh * h - wo;
    return vec4<f32>(wi, ggx_pdf(alpha, wo.z, h.z));
}

fn band_weights(l: f32) -> vec3<f32> {
    if (l <= 450.0) {
        return vec3<f32>(1.0, 0.0, 0.0);
    } else if (l <= 550.0) {
        let t = (l - 450.0) / 100.0;
        return vec3<f32>(1.0 - t, t, 0.0);
    } else if (l <= 650.0) {
        let t = (l - 550.0) / 100.0;
        return vec3<f32>(0.0, 1.0 - t, t);
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

fn write_lane(j: u32, ci: f32, co: f32, ch: f32, oh: f32, b: vec3<f32>) {
    c_ci[j] = ci;
    c_co[j] = co;
    c_ch[j] = ch;
    c_oh[j] = oh;
    c_b0[j] = b.x;
    c_b1[j] = b.y;
    c_b2[j] = b.z;
}

// ---- the kernels ----
//
// A frame is traced in chunks of `cap` paths (the most one 1-D dispatch of
// the IR's kernels holds). Path `i` of a chunk is path `base + i` of the
// frame: its generator, pixel, and `L`/`δL` slots are the frame's; its
// state, graph columns and `δf` are the chunk's. Slots past the chunk's
// `paths` are dead paths with harmless lanes, so a short last chunk feeds
// the graph nothing.

// A 2-D grid flattened: kernels over a whole frame can need more than 65535
// workgroups (`GpuPrb::dispatch`).
fn flat(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * 64u;
}

// The wavelengths the camera tuple's first uniform `u` picks.
fn lambdas_u(u: f32) -> vec4<f32> {
    var lam = vec4<f32>(0.0);
    for (var k = 0u; k < params.nw; k = k + 1u) {
        let v = u + f32(k) / f32(params.nw);
        if (params.qmc.y != 0u) {
            lam[k] = spec_lambda(v - floor(v));
        } else {
            lam[k] = 380.0 + 400.0 * (v - floor(v));
        }
    }
    return lam;
}

// ---- phase 3 sampler (`qmc.rs`, the same integers) ----

fn qhash(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn qhash2(a: u32, b: u32) -> u32 {
    return qhash(a ^ (qhash(b) + 0x9e3779b9u));
}

fn owen(x0: u32, seed: u32) -> u32 {
    var x = reverseBits(x0);
    x = x + seed;
    x = x ^ (x * 0x6c50b47cu);
    x = x ^ (x * 0xb82f1e52u);
    x = x ^ (x * 0xc7afe638u);
    x = x ^ (x * 0x8d22f6e6u);
    return reverseBits(x);
}

// Sobol dimension d of index i. Dimension 0 is van der Corput (the bits
// reversed); the others XOR four byte-table entries read from `qtab` (the
// host uploads `qmc::byte_tables`, the column walk's integers bit for bit).
fn sobol(i: u32, d: u32) -> u32 {
    if (d == 0u) {
        return reverseBits(i);
    }
    let t = (d - 1u) * 1024u;
    return qtab[SOBOL_OFF + t + (i & 255u)]
        ^ qtab[SOBOL_OFF + t + 256u + ((i >> 8u) & 255u)]
        ^ qtab[SOBOL_OFF + t + 512u + ((i >> 16u) & 255u)]
        ^ qtab[SOBOL_OFF + t + 768u + (i >> 24u)];
}

// A path's generator: SplitMix64, or (Sobol) the draw counter and the
// path's frame index.
fn path_rng(g: u32) -> vec2<u32> {
    if (params.qmc.x != 0u && params.points == 0u) {
        return vec2<u32>(0u, g);
    }
    return rng_new(select(g, g >> 1u, params.points != 0u));
}

// The next `n` (≤ 4, within one tuple) uniforms, `PathRng::uniform` `n`
// times: the pixel key, the tuple's seed and its scrambled index are
// computed once for the `n` draws, and each value scramble is one hash
// (`QKEY` holds the seed-free half of `qhash2(seed, d + 1)`).
fn pdraws(s: ptr<function, vec2<u32>>, n: u32) -> vec4<f32> {
    var u = vec4<f32>(0.0);
    if (params.qmc.x == 0u || params.points != 0u) {
        for (var k = 0u; k < n; k = k + 1u) {
            u[k] = rand(s);
        }
        return u;
    }
    let c = (*s).x;
    (*s).x = c + n;
    let g = (*s).y;
    let index = params.seed.x * params.spp + g % params.spp;
    let pixel = qhash2(g / params.spp, params.seed.y);
    let seed = qhash2(pixel, c >> 2u);
    let j = owen(index, seed);
    for (var k = 0u; k < n; k = k + 1u) {
        let d = (c & 3u) + k;
        let x = owen(sobol(j, d), qhash(seed ^ qtab[QKEY_OFF + d]));
        u[k] = f32(x >> 8u) * (1.0 / 16777216.0);
    }
    return u;
}

// A path's next uniform: `PathRng::uniform`.
fn prand(s: ptr<function, vec2<u32>>) -> f32 {
    return pdraws(s, 1u).x;
}

// `PathRng::align`: the next draw starts a tuple.
fn palign(s: ptr<function, vec2<u32>>) {
    if (params.qmc.x != 0u && params.points == 0u) {
        (*s).x = ((*s).x + 3u) & ~3u;
    }
}

fn spec_cdf(b: u32) -> f32 {
    return bitcast<f32>(qtab[128u + b]);
}

// `Spectral::lambda`.
fn spec_lambda(u: f32) -> f32 {
    var lo = 1u;
    var hi = 256u;
    // the first b in [1, 256) with cdf[b] > u, so the bin is b − 1
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) / 2u;
        if (spec_cdf(mid) <= u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let b = min(lo - 1u, 255u);
    let c0 = spec_cdf(b);
    let c1 = spec_cdf(b + 1u);
    let t = clamp((u - c0) / (c1 - c0), 0.0, 1.0);
    return 380.0 + 400.0 * (f32(b) + t) / 256.0;
}

// `Spectral::pdf`, relative to uniform; 1 without importance sampling.
fn spec_pdf(l: f32) -> f32 {
    if (params.qmc.y == 0u) {
        return 1.0;
    }
    var b = min(u32(max((l - 380.0) / 400.0 * 256.0, 0.0)), 255u);
    // `Spectral::pdf`'s rule: a zero-mass bin is only ever its lower edge,
    // reached by rounding from the bin below.
    if (b > 0u && spec_cdf(b + 1u) == spec_cdf(b)) {
        b = b - 1u;
    }
    return (spec_cdf(b + 1u) - spec_cdf(b)) * 256.0;
}

@compute @workgroup_size(64)
fn gen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.cap) { return; }
    if (i >= params.paths) {
        paths[i].alive = 0u;
        return;
    }
    let g = params.base + i;
    if (guide_training()) {
        g_nrec[i] = 0u;
    }
    var s = path_rng(g);
    let cam = pdraws(&s, 3u);
    let lam = lambdas_u(cam.x);
    let w = params.size.x;
    let h = params.size.y;
    let px = g / params.spp;
    let x = f32(px % w) + cam.y;
    let y = f32(px / w) + cam.z;
    var sx = (2.0 * x / f32(w) - 1.0) * params.tan_half * f32(w) / f32(h);
    var sy = (1.0 - 2.0 * y / f32(h)) * params.tan_half;
    if (params.points != 0u) {
        sx = points_in[g].x;
        sy = points_in[g].y;
    }
    var d = normalize(params.fwd.xyz + params.right.xyz * sx + params.up.xyz * sy);
    var o = params.eye.xyz;
    if (params.points == 2u) {
        o = rays_in[2u * g].xyz;
        d = normalize(rays_in[2u * g + 1u].xyz);
    }
    lams[g] = lam;
    paths[i] = Path(
        vec4<f32>(o, 0.0),
        vec4<f32>(d, 1.0),   // .w: the roulette's θ-free throughput proxy
        vec4<f32>(1.0),
        vec4<f32>(0.0),
        s,
        select(1u, 2u, params.restir.y > 0u),   // 2: the first vertex takes the ReSTIR reservoir
        0.0,
    );
}

// The harmless vertex: `f` of it is 0 and `update` seeds it no adjoint.
fn harmless(j: u32) {
    write_lane(j, 1.0, 1.0, 1.0, 1.0, vec3<f32>(0.0));
}

// See `prb::trace` for the estimator, NEE and MIS included, and what the
// replay owes each vertex; this is that, step for step.
@compute @workgroup_size(64)
fn bounce(@builtin(global_invocation_id) gid: vec3<u32>) {
    bounce_at(gid.x, false);
}

// `Scene::complete`'s tail: the last vertex's BSDF ray, for emission only.
@compute @workgroup_size(64)
fn tail(@builtin(global_invocation_id) gid: vec3<u32>) {
    bounce_at(gid.x, true);
}

fn bounce_at(i: u32, last: bool) {
    if (i >= params.cap) { return; }
    // No lanes unless a conductor vertex stages some (below).
    lane_bits[i] = 0u;
    if (paths[i].alive == 0u) {
        return;
    }
    var p = paths[i];
    let lam = lams[params.base + i];
    let prev_pdf = p.pdf;
    p.pdf = 0.0;
    let o = p.o.xyz;
    let d = p.d.xyz;
    let hit = intersect(o, d, 3.4e38, false);
    if (params.splat_root != NONE) {
        let seg = composite(o, d, params.eps * 0.1, hit.t);
        if (params.splat.x != 0u && params.replay != 0u) {
            let g = params.base + i;
            var tau = vec4<f32>(0.0);
            var dlv = vec4<f32>(0.0);
            var es = vec4<f32>(0.0);
            var rb = vec4<f32>(0.0);
            for (var k = 0u; k < params.nw; k = k + 1u) {
                let fj = g * params.nw + k;
                tau[k] = p.tp[k];
                dlv[k] = dl_in[fj];
                es[k] = p.tp[k] * splat_lambda(seg.rad, lam[k]);
                rb[k] = l_in[fj] - p.rad[k] - es[k];
            }
            _ = composite_x(o, d, params.eps * 0.1, hit.t, true, i, lam, tau, dlv, es, rb);
        }
        for (var k = 0u; k < params.nw; k = k + 1u) {
            p.rad[k] = p.rad[k] + p.tp[k] * splat_lambda(seg.rad, lam[k]);
            p.tp[k] = p.tp[k] * seg.tr;
        }
        if (seg.tr == 0.0) {
            p.alive = 0u;
            paths[i] = p;
            return;
        }
    }
    if (hit.prim == NONE) {
        var w = 1.0;
        if (params.nee != 0u && prev_pdf > 0.0) {
            w = mis(prev_pdf, light_pdf_env(d));
        }
        for (var k = 0u; k < params.nw; k = k + 1u) {
            p.rad[k] = p.rad[k] + p.tp[k] * sky(d, lam[k]) * w;
        }
        p.alive = 0u;
        paths[i] = p;
        return;
    }
    let x = o + d * hit.t;
    var n = hit_normal(hit, o, d);
    if (prim_emitter(hit.prim)) {
        // One-sided: the winding's front emits.
        if (dot(n, d) < 0.0) {
            var w = 1.0;
            if (params.nee != 0u && prev_pdf > 0.0) {
                w = mis(prev_pdf, light_pdf_emitter(hit.t, dot(n, d)));
            }
            for (var k = 0u; k < params.nw; k = k + 1u) {
                p.rad[k] = p.rad[k] + p.tp[k] * params.light.w * w;
            }
        }
        p.alive = 0u;
        paths[i] = p;
        return;
    }
    if (last) {
        p.alive = 0u;
        paths[i] = p;
        return;
    }
    if (dot(n, d) > 0.0) {
        n = -n;
    }
    let conductor = prim_conductor(hit.prim);
    let t = basis_t(n);
    let b = basis_b(n);
    let origin = offset_ray(x, n, o, hit.t);
    var s = p.rng;
    // The light sample: three uniforms, drawn before the BSDF's whether or
    // not it lands.
    var lit = false;
    var ld = vec3<f32>(0.0);
    var lcos = 0.0;
    var lpdf = 0.0;
    var lem = false;
    // The light sample's weight beyond f cos Le w_L: `/ ldiv * lw` is
    // `/ p_L` (bit for bit the phase 2 expression), or ReSTIR's `W G` at the
    // first vertex.
    var lw = 1.0;
    var ldiv = 1.0;
    if (params.nee != 0u) {
        palign(&s);
        let u = pdraws(&s, 3u).xyz;
        let dr = sample_light(origin, u);
        ld = dr.dir;
        lcos = dot(ld, n);
        lpdf = dr.pdf;
        lem = dr.emitter;
        ldiv = dr.pdf;
        var tmax = select(3.4e38, dr.dist * (1.0 - 1e-4), dr.emitter);
        var ok = dr.ok;
        if (p.alive == 2u) {
            // ReSTIR DI (`restir.wgsl`): the reservoir's sample replaces the
            // base draw (whose uniforms were still drawn, above).
            p.alive = 1u;
            let r = res_a(i);
            let sn = seen(origin, r.y, r.nl);
            ld = sn.dir;
            lcos = dot(ld, n);
            lpdf = sn.pl;
            lem = !all(r.nl == vec3<f32>(0.0));
            lw = r.w * sn.geom;
            ldiv = 1.0;
            tmax = select(3.4e38, sn.dist * (1.0 - 1e-4), lem);
            ok = r.w > 0.0 && sn.geom > 0.0 && sn.pl > 0.0;
        }
        lit = ok && lcos > 0.0 && intersect(origin, ld, tmax, true).prim == NONE;
    }
    if (!conductor) {
        let info = geo[params.inst_base + 4u * hit.inst + 3u];
        let albedo = albedo_at(x, info.w != 0.0) * info.z;
        if (guide_on()) {
            bounce_guided(i, &p, &s, x, n, origin, albedo, lit, ld, lcos, lpdf, lem, ldiv, lw);
            return;
        }
        // `Scene::diffuse_bands`: the albedo per lane, and in the replay
        // δd_k += δL (L − L⁻) b_k / A with L⁻ the radiance before this
        // vertex (`prb.rs` derives it).
        var alb = vec4<f32>(albedo);
        if (params.dband.w != 0.0) {
            let scale = albedo / params.albedo;
            let g = params.base + i;
            var acc = vec4<f32>(0.0);
            for (var k = 0u; k < params.nw; k = k + 1u) {
                let bw = band_weights(lam[k]);
                let a = dot(bw, params.dband.xyz);
                alb[k] = scale * a;
                if (params.replay != 0u && a != 0.0) {
                    let fj = g * params.nw + k;
                    acc = acc + vec4<f32>(bw * (dl_in[fj] * (l_in[fj] - p.rad[k]) / a), 0.0);
                }
            }
            if (params.replay != 0u) {
                dalb[g] = dalb[g] + acc;
            }
        }
        if (lit) {
            let w = mis(lpdf, lcos / PI);
            for (var k = 0u; k < params.nw; k = k + 1u) {
                p.rad[k] = p.rad[k] + p.tp[k] * alb[k] / PI * lcos * light_le(ld, lem, lam[k]) * w / ldiv * lw;
            }
        }
        palign(&s);
        let ud = pdraws(&s, 2u);
        let u1 = ud.x;
        let u2 = ud.y;
        let proxy = p.d.w * albedo;
        let q = roulette(p.o.w, proxy, &s);
        p.rng = s;
        if (q == 0.0) {
            p.alive = 0u;
            paths[i] = p;
            return;
        }
        let r = sqrt(u1);
        let phi = 2.0 * PI * u2;
        let cz = sqrt(max(1.0 - u1, 0.0));
        let wi = t * (r * cos(phi)) + b * (r * sin(phi)) + n * cz;
        for (var k = 0u; k < params.nw; k = k + 1u) {
            p.tp[k] = p.tp[k] * alb[k] / q;
        }
        p.pdf = cz / PI;
        p.o = vec4<f32>(origin, p.o.w + 1.0);
        p.d = vec4<f32>(normalize(wi), proxy / q);
        paths[i] = p;
        return;
    }
    let wo = -d;
    let lo = vec3<f32>(dot(wo, t), dot(wo, b), dot(wo, n));
    if (lit && lo.z > 0.0) {
        let li = vec3<f32>(dot(ld, t), dot(ld, b), lcos);
        let hl = normalize(li + lo);
        let ohl = dot(lo, hl);
        stage[2u * i + 1u] = vec4<f32>(li.z, lo.z, hl.z, ohl);
        lane_bits[i] = 2u;
        let pb = ggx_pdf(params.alpha, lo.z, hl.z);
        cold[2u * i] = vec4<f32>(ld, lcos * mis(lpdf, pb) / ldiv * lw);
    }
    let lkind = select(0.0, 1.0, lem);
    palign(&s);
    let u = pdraws(&s, 2u).xy;
    let q = roulette(p.o.w, p.d.w, &s);
    p.rng = s;
    let sm = ggx_sample(params.alpha, lo, u);
    let li = sm.xyz;
    let pdf = sm.w;
    if (q == 0.0 || li.z <= 0.0 || lo.z <= 0.0 || !(pdf > 0.0) || !(pdf < 3.4e38)) {
        // Dead after this vertex; its light sample still counts.
        if (lane_bits[i] != 0u) {
            cold[2u * i + 1u] = vec4<f32>(0.0, 0.0, lkind, 0.0);
        }
        p.alive = 0u;
        paths[i] = p;
        return;
    }
    let hh = normalize(li + lo);
    let oh = dot(lo, hh);
    stage[2u * i] = vec4<f32>(li.z, lo.z, hh.z, oh);
    lane_bits[i] = lane_bits[i] | 1u;
    // The roulette's 1/q rides on the pdf `update` divides by; MIS keeps
    // the sampler's own pdf.
    cold[2u * i + 1u] = vec4<f32>(li.z, pdf * q, lkind, 0.0);
    p.pdf = pdf;
    p.o = vec4<f32>(origin, p.o.w + 1.0);
    p.d = vec4<f32>(normalize(t * li.x + b * li.y + n * li.z), p.d.w / q);
    paths[i] = p;
}

// Russian roulette (`Scene::roulette`) at a vertex with `vertex` vertices
// before it: one more draw of the BSDF tuple, survival q from the path's
// θ-free throughput proxy (diffuse albedos over earlier survivals' q, so a
// survivor's proxy returns towards 1, as a throughput would), floored. 1 when off or too
// early, 0 when the path ends here. q is a detached sampling decision.
fn roulette(vertex: f32, proxy: f32, s: ptr<function, vec2<u32>>) -> f32 {
    if (params.rr.x == 0.0 || vertex < params.rr.y) {
        return 1.0;
    }
    let u = prand(s);
    let q = clamp(proxy, params.rr.z, 1.0);
    return select(0.0, q, u < q);
}

// The diffuse vertex with guiding on (`guide.wgsl`): NEE weighed against
// the mixture pdf, a direction from the mixture, records for training.
fn bounce_guided(
    i: u32,
    pp: ptr<function, Path>,
    s: ptr<function, vec2<u32>>,
    x: vec3<f32>,
    n: vec3<f32>,
    origin: vec3<f32>,
    albedo: f32,
    lit: bool,
    ld: vec3<f32>,
    lcos: f32,
    lpdf: f32,
    lem: bool,
    ldiv: f32,
    lw: f32,
) {
    var p = *pp;
    let lam = lams[params.base + i];
    let cell = guide_cell(x, n);
    let c = guide_mix(cell);
    if (lit) {
        let pb = c * guide_pdf(cell, ld) + (1.0 - c) * lcos / PI;
        let w = mis(lpdf, pb);
        for (var k = 0u; k < params.nw; k = k + 1u) {
            p.rad[k] = p.rad[k] + p.tp[k] * albedo / PI * lcos * light_le(ld, lem, lam[k]) * w / ldiv * lw;
        }
    }
    palign(s);
    let ug = pdraws(s, 3u);
    let u1 = ug.x;
    let u2 = ug.y;
    let us = ug.z;
    let proxy = p.d.w * albedo;
    let q = roulette(p.o.w, proxy, s);
    if (q == 0.0) {
        p.rng = *s;
        p.alive = 0u;
        paths[i] = p;
        return;
    }
    var wi: vec3<f32>;
    if (us < c) {
        wi = guide_sample(cell, u1, u2);
    } else {
        let b = basis_b(n);
        let t = basis_t(n);
        let r = sqrt(u1);
        let phi = 2.0 * PI * u2;
        let cz = sqrt(max(1.0 - u1, 0.0));
        wi = normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * cz);
    }
    let cz = dot(wi, n);
    let qm = c * guide_pdf(cell, wi) + (1.0 - c) * max(cz, 0.0) / PI;
    p.rng = *s;
    if (!(cz > 0.0) || !(qm > 0.0)) {
        p.alive = 0u;
        paths[i] = p;
        return;
    }
    let f = albedo * cz / PI / qm / q;
    var lplus = 0.0;
    var tn = 0.0;
    for (var k = 0u; k < params.nw; k = k + 1u) {
        lplus = lplus + p.rad[k];
        p.tp[k] = p.tp[k] * f;
        tn = tn + p.tp[k];
    }
    if (guide_training()) {
        guide_record(i, cell, guide_bin(wi), lplus, tn, qm * q);
    }
    p.pdf = qm;
    p.o = vec4<f32>(origin, p.o.w + 1.0);
    p.d = vec4<f32>(wi, proxy / q);
    paths[i] = p;
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.cap) { return; }
    // The path's compact lane groups (`compact.wgsl`): its BSDF group, then
    // its light group, from `lane_slot`. Lanes past the compact ones keep
    // `δf = 0` (`clear`, replay only).
    let bits = lane_bits[i];
    if (bits == 0u) { return; }
    var p = paths[i];
    let lam = lams[params.base + i];
    let ls = cold[2u * i];
    let bs = cold[2u * i + 1u];
    let slot = lane_slot(i) * params.nw;
    let base = slot;
    let light_base = slot + select(0u, params.nw, (bits & 1u) != 0u);
    let frame = (params.base + i) * params.nw;
    var live = false;
    for (var k = 0u; k < params.nw; k = k + 1u) {
        let j = base + k;
        let fj = frame + k;
        // A compact lane's δf is this bounce's or 0, never a stale one.
        if (params.replay != 0u) {
            if ((bits & 1u) != 0u) { df_out[j] = 0.0; }
            if ((bits & 2u) != 0u) { df_out[light_base + k] = 0.0; }
        }
        // NEE first: C_j joins L_j before the BSDF lane's δf reads it.
        if ((bits & 2u) != 0u && ls.w > 0.0) {
            let g = p.tp[k] * ls.w * light_le(ls.xyz, bs.z == 1.0, lam[k]);
            if (params.replay != 0u) {
                df_out[light_base + k] = dl_in[fj] * g;
            }
            p.rad[k] = p.rad[k] + g * f_in[light_base + k];
        }
        if ((bits & 1u) != 0u && bs.y > 0.0) {
            let f = f_in[j];
            if (params.replay != 0u && f > 0.0) {
                df_out[j] = dl_in[fj] * (l_in[fj] - p.rad[k]) / f;
            }
            p.tp[k] = p.tp[k] * (f * bs.x / bs.y);
            live = live || p.tp[k] > 0.0;
        }
    }
    if (!live) {
        p.alive = 0u;
    }
    paths[i] = p;
}

@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.paths) { return; }
    let p = paths[i];
    var l = 0.0;
    for (var k = 0u; k < params.nw; k = k + 1u) {
        l_out[(params.base + i) * params.nw + k] = p.rad[k];
        l = l + p.rad[k];
    }
    if (guide_training()) {
        guide_flush(i, l);
    }
}

// δθ over bounces: the IR reduced this bounce's lanes to four numbers (one
// workgroup tree per parameter); add them in. One thread per parameter, in
// bounce order, so the gradient is deterministic — no float atomics.
@compute @workgroup_size(4)
fn accumulate(@builtin(local_invocation_id) lid: vec3<u32>) {
    grad[lid.x] = grad[lid.x] + dtheta[lid.x];
}

// ---- scoring: the image, the L2 loss and δL per lane, on the device ----
//
// `spectrum::hero_weight`, ported: the Wyman/Sloan/Shirley CIE fit, XYZ to
// linear sRGB, and the host's normalisation constants through `params.resp`
// (which also carries the 1 / (spp × nw) the image averages by).

fn skew_gauss(x: f32, mu: f32, s1: f32, s2: f32) -> f32 {
    let s = select(s2, s1, x < mu);
    let t = (x - mu) / s;
    return exp(-0.5 * t * t);
}

fn lane_rgb(l: f32) -> vec3<f32> {
    let x = 1.056 * skew_gauss(l, 599.8, 37.9, 31.0)
        + 0.362 * skew_gauss(l, 442.0, 16.0, 26.7)
        - 0.065 * skew_gauss(l, 501.1, 20.4, 26.2);
    let y = 0.821 * skew_gauss(l, 568.8, 46.9, 40.5) + 0.286 * skew_gauss(l, 530.9, 16.3, 31.1);
    let z = 1.217 * skew_gauss(l, 437.0, 11.8, 36.0) + 0.681 * skew_gauss(l, 459.0, 26.0, 13.8);
    let rgb = vec3<f32>(
        3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
        -0.969266 * x + 1.8760108 * y + 0.041556 * z,
        0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
    );
    return rgb * params.resp.xyz / spec_pdf(l);
}

// One thread per pixel: its `spp × nw` lanes are contiguous and summed in
// lane order (as `prb::image`), then the residual against the target, the
// pixel's share of `∂loss/∂image`, and its squared error for `loss_sum`.
@compute @workgroup_size(64)
fn score(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let px = flat(gid, nwg);
    if (px >= params.pixels) { return; }
    var c = vec3<f32>(0.0);
    for (var s = 0u; s < params.spp; s = s + 1u) {
        let i = px * params.spp + s;
        let lam = lams[i];
        for (var k = 0u; k < params.nw; k = k + 1u) {
            c = c + l_in[i * params.nw + k] * lane_rgb(lam[k]);
        }
    }
    let r = c - vec3<f32>(target_img[px * 3u], target_img[px * 3u + 1u], target_img[px * 3u + 2u]);
    for (var ch = 0u; ch < 3u; ch = ch + 1u) {
        img[px * 3u + ch] = c[ch];
        d_img[px * 3u + ch] = 2.0 * r[ch] * params.inv_n;
    }
    sq[px] = dot(r, r);
}

// Speed round 2: the frames of a render summed on the device
// (`GpuPrb::accumulate`), so a render reads its image back once.
@group(0) @binding(64) var<storage, read_write> acc_img: array<f32>;

// One thread per pixel: add the frame `score` just splatted.
@compute @workgroup_size(64)
fn accum(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let px = flat(gid, nwg);
    if (px >= params.pixels) { return; }
    for (var ch = 0u; ch < 3u; ch = ch + 1u) {
        acc_img[px * 3u + ch] = acc_img[px * 3u + ch] + img[px * 3u + ch];
    }
}

var<workgroup> red: array<f32, 256>;

// The L2 mean in one workgroup: each thread sums a fixed stride of pixels in
// order, then a fixed tree. No atomics, so the loss is the same bits every
// run.
@compute @workgroup_size(256)
fn loss_sum(@builtin(local_invocation_id) lid: vec3<u32>) {
    var acc = 0.0;
    for (var p = lid.x; p < params.pixels; p = p + 256u) {
        acc = acc + sq[p];
    }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            red[lid.x] = red[lid.x] + red[lid.x + s];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        loss_out[0] = red[0] * params.inv_n;
    }
}

// `prb::lane_adjoint`: δL per lane from the pixel adjoint and the lane's own
// wavelength response, over every path of the frame. The wavelengths are
// the ones `gen` stored for `params.seed`'s frame, the adjoint frame's when
// this runs.
@compute @workgroup_size(64)
fn lane_adjoint(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = flat(gid, nwg);
    if (i >= params.total) { return; }
    let px = i / params.spp;
    let g = vec3<f32>(d_img[px * 3u], d_img[px * 3u + 1u], d_img[px * 3u + 2u]);
    let lam = lams[i];
    for (var k = 0u; k < params.nw; k = k + 1u) {
        dl_out[i * params.nw + k] = dot(g, lane_rgb(lam[k]));
    }
}
