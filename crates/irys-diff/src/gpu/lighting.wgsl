// Differentiable lighting (`lighting.rs`) on the wavefront: per-emitter RGB
// radiance, a lat-long environment map, their light sampling, and the
// replay's light-gradient records. Off (`params.lgt.x == 0`) nothing here
// runs and the wavefront is phase 3's, bit for bit.
//
// Records: in the replay pass only, every light term a path collects appends
// `(key, Σ_k δL_k W_k b(λ_k))` to the path's own slot range of `lrec` (rgb
// order; `key` as an exact f32). Each path owns its slots and appends in path
// order, so there are no atomics; the host reduces them in (path, record)
// order in f64. Nothing here feeds a path, so replay retraces the forward
// pass bit for bit.

// Per emitter: (linear sRGB, pick density per unit area).
@group(0) @binding(80) var<storage, read> lemit: array<vec4<f32>>;
// Per instance record: its emitter, NONE for none.
@group(0) @binding(81) var<storage, read> inst_emit: array<u32>;
// Per map texel: (linear sRGB, pick probability).
@group(0) @binding(82) var<storage, read> lmap: array<vec4<f32>>;
// The map's row CDF (height), then per-row column CDFs (width × height).
@group(0) @binding(83) var<storage, read> lcdf: array<f32>;
// Replay records, `lgt2.x` per frame path, and how many each path wrote.
@group(0) @binding(84) var<storage, read_write> lrec: array<vec4<f32>>;
@group(0) @binding(85) var<storage, read_write> lcnt: array<u32>;

fn lgt_on() -> bool {
    return params.lgt.x != 0u;
}

// `lighting::coeffs`: ∂ lift / ∂ rgb.
fn lcoeffs(l: f32) -> vec3<f32> {
    let w = band_weights(l);
    return vec3<f32>(w.z, w.y, w.x);
}

fn emit_le(e: u32, l: f32) -> f32 {
    let c = lemit[e].xyz;
    let w = band_weights(l);
    return w.x * c.z + w.y * c.y + w.z * c.x;
}

// `EnvMap::texel`.
fn env_texel(d: vec3<f32>) -> u32 {
    let w = params.lgt.z;
    let h = params.lgt.w;
    let u = (atan2(d.y, d.x) + PI) / (2.0 * PI);
    let v = acos(clamp(d.z, -1.0, 1.0)) / PI;
    let ix = min(u32(max(u * f32(w), 0.0)), w - 1u);
    let iy = min(u32(max(v * f32(h), 0.0)), h - 1u);
    return iy * w + ix;
}

fn env_key(d: vec3<f32>) -> u32 {
    if (params.lgt.z == 0u) {
        return NONE;
    }
    return params.lgt.y + env_texel(d);
}

// The analytic sky plus the map.
fn env_le(d: vec3<f32>, l: f32) -> f32 {
    var a = sky(d, l);
    if (params.lgt.z != 0u) {
        let c = lmap[env_texel(d)].xyz;
        let w = band_weights(l);
        a = a + (w.x * c.z + w.y * c.y + w.z * c.x);
    }
    return a;
}

fn lit_le(d: vec3<f32>, emitter: bool, key: u32, l: f32) -> f32 {
    if (emitter) {
        return emit_le(key, l);
    }
    return env_le(d, l);
}

fn texel_omega(row: u32) -> f32 {
    let h = f32(params.lgt.w);
    let c0 = cos(PI * f32(row) / h);
    let c1 = cos(PI * f32(row + 1u) / h);
    return 2.0 * PI / f32(params.lgt.z) * (c0 - c1);
}

fn map_pdf(d: vec3<f32>) -> f32 {
    let t = env_texel(d);
    return lmap[t].w / texel_omega(t / params.lgt.z);
}

// `Lighting::env_pdf`.
fn env_pdf_lit(d: vec3<f32>) -> f32 {
    let m = params.lgt3.x;
    var a = 0.0;
    if (m < 1.0) {
        a = (1.0 - m) * light_pdf(d);
    }
    if (m > 0.0) {
        return m * map_pdf(d) + a;
    }
    return a;
}

fn light_pdf_env_lit(d: vec3<f32>) -> f32 {
    let pe = params.light.y;
    return select(pe * env_pdf_lit(d), 0.0, pe == 0.0);
}

fn light_pdf_emitter_lit(e: u32, t: f32, cos_l: f32) -> f32 {
    return (1.0 - params.light.y) * t * t * lemit[e].w / abs(cos_l);
}

// The first of `n` CDF entries from `base` exceeding `u`, and `u`'s place
// inside it.
fn cdf_pick(base: u32, n: u32, u: f32) -> vec2<f32> {
    var lo = 0u;
    var hi = n;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) / 2u;
        if (lcdf[base + mid] <= u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let i = min(lo, n - 1u);
    let a = select(0.0, lcdf[base + max(i, 1u) - 1u], i > 0u);
    let b = lcdf[base + i];
    let f = select(0.5, (u - a) / (b - a), b > a);
    return vec2<f32>(f32(i), clamp(f, 0.0, 1.0));
}

// `Lighting::sample_map`.
fn sample_map(u0: f32, u1: f32) -> vec3<f32> {
    let w = params.lgt.z;
    let h = params.lgt.w;
    let rr = cdf_pick(0u, h, u0);
    let r = u32(rr.x);
    let cc = cdf_pick(h + r * w, w, u1);
    let c0 = cos(PI * f32(r) / f32(h));
    let c1 = cos(PI * f32(r + 1u) / f32(h));
    let z = c0 + (c1 - c0) * rr.y;
    let phi = -PI + 2.0 * PI * (cc.x + cc.y) / f32(w);
    let s = sqrt(max(1.0 - z * z, 0.0));
    return vec3<f32>(s * cos(phi), s * sin(phi), z);
}

struct LitDraw {
    d: LightDraw,
    key: u32,
}

// `Scene::sample_light_lit`. Emitter triangles are picked by the power CDF
// `pack_lights` wrote into `lights`, their emitter in `lights[3k + 1].w`.
fn sample_light_lit(x: vec3<f32>, u: vec3<f32>) -> LitDraw {
    let pe = params.light.y;
    if (u.x < pe) {
        let v = u.x / pe;
        let m = params.lgt3.x;
        var dir: vec3<f32>;
        if (v < m) {
            dir = sample_map(v / m, u.y);
        } else {
            dir = light_sample(vec3<f32>((v - m) / (1.0 - m), u.y, u.z));
        }
        return LitDraw(
            LightDraw(dir, pe * env_pdf_lit(dir), 3.4e38, false, true, vec3<f32>(0.0)),
            env_key(dir),
        );
    }
    let k = pick_light((u.x - pe) / (1.0 - pe));
    let a = lights[3u * k].xyz;
    let b = lights[3u * k + 1u].xyz;
    let c = lights[3u * k + 2u].xyz;
    let e = u32(lights[3u * k + 1u].w);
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
    let pdf = (1.0 - pe) * d2 * lemit[e].w / cos_l;
    let ok = dist > 0.0 && cos_l > 0.0 && pdf < 3.4e38;
    return LitDraw(LightDraw(dir, pdf, dist, true, ok, nl), e);
}

// Append a record (replay only).
fn lrec_push(i: u32, key: u32, v: vec3<f32>) {
    if (params.replay == 0u || key == NONE) {
        return;
    }
    let g = params.base + i;
    let c = lcnt[g];
    if (c < params.lgt2.x) {
        lrec[g * params.lgt2.x + c] = vec4<f32>(f32(key), v);
        lcnt[g] = c + 1u;
    }
}

// Encode a key for `cold` (exact as f32; −1 for none) and back.
fn key_f(key: u32) -> f32 {
    return select(f32(key), -1.0, key == NONE);
}

fn f_key(f: f32) -> u32 {
    return select(u32(f), NONE, f < 0.0);
}
