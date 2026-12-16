// The fast training RGB (`fast.rs`): what an eye does with few photons.
//
// The path tracer runs at trace resolution (half by default) with a fovea;
// the sensor kernel gives a crisp full-resolution G-buffer. Per camera:
//   resolve   accum / samples, colour divided out (irradiance), reprojected
//             into last frame's history by depth and normal (temporal
//             integration, like a photoreceptor's), at trace resolution
//   atrous    edge-avoiding à-trous passes (depth, normal, later luminance)
//   upsample  joint-bilateral to full resolution, colour multiplied back
//   exposure  per-camera mean log luminance, smoothed over frames (adaptation)
// Forward only: the differentiable renderer is `gpu::GpuPrb`.

struct FastParams {
    size: vec4<u32>,   // W, H (full), tw, th (trace)
    info: vec4<u32>,   // cameras in this chunk, first camera (global), à-trous step, flags
    par: vec4<f32>,    // alpha min, exposure key (0: off), exposure smoothing, -
}

const FL_TEMPORAL: u32 = 1u;   // reproject history
const FL_HISTORY: u32 = 2u;    // last frame's history exists
const FL_TB: u32 = 4u;         // à-trous: read tb, write ta (else ta → tb)
const NMAX: f32 = 64.0;
const MISS_MAT: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> F: FastParams;
@group(0) @binding(1) var<storage, read> acc: array<vec4<f32>>;      // trace accum: rgb sum, samples
@group(0) @binding(2) var<storage, read> gdist: array<f32>;          // sensor DIST (full res, chunk)
@group(0) @binding(3) var<storage, read> gnorm: array<u32>;          // sensor NORMAL (oct)
@group(0) @binding(4) var<storage, read> gmat: array<u32>;           // sensor MAT
@group(0) @binding(5) var<storage, read> albedo: array<vec4<f32>>;   // per material: rgb, emitter
@group(0) @binding(6) var<storage, read> cams: array<vec4<f32>>;     // global: eye + tan_half, fwd, right, up
@group(0) @binding(7) var<storage, read> pcams: array<vec4<f32>>;    // last frame's
@group(0) @binding(8) var<storage, read> hprev: array<vec2<u32>>;    // global, trace res: rg, (b, n) as f16
@group(0) @binding(9) var<storage, read_write> hcur: array<vec2<u32>>;    // this chunk's, copied into hprev's buffer after it
@group(0) @binding(10) var<storage, read> gprev: array<vec2<u32>>;   // global, trace res: (dist, luminance² mean) f16, oct normal
@group(0) @binding(11) var<storage, read_write> gcur: array<vec2<u32>>;    // this chunk's, likewise
@group(0) @binding(12) var<storage, read_write> ta: array<vec4<f32>>; // chunk, trace res
@group(0) @binding(13) var<storage, read_write> tb: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> outp: array<vec4<f32>>; // chunk, full res
@group(0) @binding(15) var<storage, read_write> expo: array<f32>;     // global: smoothed mean log luminance
@group(0) @binding(16) var<storage, read_write> packed: array<u32>;   // global, full res: sRGB RGBA8, then distance (f32 bits)

fn oct_unpack(v: u32) -> vec3<f32> {
    let e = unpack2x16snorm(v);
    var n = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
        n = vec3<f32>((vec2<f32>(1.0) - abs(n.yx)) * s, n.z);
    }
    return normalize(n);
}

// A surface the filters may use: not a miss, not an emitter (stored with
// its distance negated, so its light never spreads to its neighbours).
fn hit(d: f32) -> bool { return d > 0.0 && d < 1.0e20; }

fn emitter(m: u32) -> bool { return m < arrayLength(&albedo) && albedo[m].w > 0.0; }

fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

// The colour divided out: base colour for a surface, 1 for a miss, a splat
// or an emitter (their light is not reflected).
fn alb(m: u32) -> vec3<f32> {
    if (m >= arrayLength(&albedo)) { return vec3<f32>(1.0); }
    let a = albedo[m];
    if (a.w > 0.0) { return vec3<f32>(1.0); }
    return max(a.xyz, vec3<f32>(0.02));
}

// The full-resolution pixel's ray (scene.wgsl's camera, pixel centre).
fn ray_dir(cb: u32, x: f32, y: f32) -> vec3<f32> {
    let w = f32(F.size.x);
    let h = f32(F.size.y);
    let t = cams[cb].w;
    let sx = (2.0 * x / w - 1.0) * t * w / h;
    let sy = (1.0 - 2.0 * y / h) * t;
    return normalize(cams[cb + 1u].xyz + cams[cb + 2u].xyz * sx + cams[cb + 3u].xyz * sy);
}

fn ray_dir_prev(cb: u32, x: f32, y: f32) -> vec3<f32> {
    let w = f32(F.size.x);
    let h = f32(F.size.y);
    let t = pcams[cb].w;
    let sx = (2.0 * x / w - 1.0) * t * w / h;
    let sy = (1.0 - 2.0 * y / h) * t;
    return normalize(pcams[cb + 1u].xyz + pcams[cb + 2u].xyz * sx + pcams[cb + 3u].xyz * sy);
}

// The world point of trace-resolution pixel q of global camera gc at depth d.
fn tpos(gc: u32, q: u32, d: f32) -> vec3<f32> {
    let r = F.size.x / F.size.z;
    let x = q % F.size.z;
    let y = q / F.size.z;
    return cams[4u * gc].xyz + ray_dir(4u * gc, f32(x * r) + 0.5, f32(y * r) + 0.5) * d;
}

fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
    let a = m[0];
    let b = m[1];
    let c = m[2];
    let r0 = cross(b, c);
    let r1 = cross(c, a);
    let r2 = cross(a, b);
    let det = dot(a, r0);
    return transpose(mat3x3<f32>(r0, r1, r2)) * (1.0 / det);
}

// A history G-buffer record's distance (f16: a 2 % depth test needs no more)
// and its luminance second moment (the per-pixel temporal variance, SVGF's).
fn gd(g: vec2<u32>) -> f32 { return unpack2x16float(g.x).x; }
fn gm2(g: vec2<u32>) -> f32 { return unpack2x16float(g.x).y; }

fn pack_h(c: vec3<f32>, n: f32) -> vec2<u32> {
    return vec2<u32>(pack2x16float(c.xy), pack2x16float(vec2<f32>(c.z, n)));
}

fn unpack_h(v: vec2<u32>) -> vec4<f32> {
    let a = unpack2x16float(v.x);
    let b = unpack2x16float(v.y);
    return vec4<f32>(a, b.x, b.y);
}

@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let tp = F.size.z * F.size.w;
    // a 2-D grid past 65535 workgroups (fast.rs `groups`)
    let i = gid.x + gid.y * nwg.x * 64u;
    let c = i / tp;
    if (c >= F.info.x) { return; }
    let p = i % tp;
    let x = p % F.size.z;
    let y = p / F.size.z;
    let r = F.size.x / F.size.z;
    let fp = c * F.size.x * F.size.y + y * r * F.size.x + x * r;
    let em = emitter(gmat[fp]);
    let d = select(gdist[fp], -1.0, em);
    let nrm = gnorm[fp];
    let a4 = acc[i];
    let col = a4.xyz / max(a4.w, 1.0);
    let irr = col / alb(gmat[fp]);
    var h = irr;
    var n = 1.0;
    let li = lum(irr);
    var m2 = li * li;
    let gc = F.info.y + c;
    if ((F.info.w & (FL_TEMPORAL | FL_HISTORY)) == (FL_TEMPORAL | FL_HISTORY) && hit(d)) {
        // where this surface point was in last frame's image
        let fr = f32(r);
        let X = cams[4u * gc].xyz + ray_dir(4u * gc, f32(x * r) + 0.5, f32(y * r) + 0.5) * d;
        let pb = 4u * gc;
        let v = X - pcams[pb].xyz;
        // solve v = k (fwd + right sx + up sy): a pinhole camera's axes are
        // not orthonormal (principal point and focal lengths live in them)
        let mi = inverse3(mat3x3<f32>(pcams[pb + 1u].xyz, pcams[pb + 2u].xyz, pcams[pb + 3u].xyz));
        let kv = mi * v;
        let w = f32(F.size.x);
        let hh = f32(F.size.y);
        let t = pcams[pb].w;
        if (kv.x > 1.0e-6) {
            let sx = kv.y / kv.x;
            let sy = kv.z / kv.x;
            let qx = (sx / (t * w / hh) + 1.0) * 0.5 * w / fr;
            let qy = (1.0 - sy / t) * 0.5 * hh / fr;
            if (qx >= 0.0 && qy >= 0.0 && qx < f32(F.size.z) && qy < f32(F.size.w)) {
                let j = gc * tp + u32(qy) * F.size.z + u32(qx);
                let g = gprev[j];
                let pd = gd(g);
                let want = length(v);
                // the same surface: last frame's point at that pixel lies on
                // this point's tangent plane (a depth test alone rejects
                // every grazing surface: its depth changes fast per pixel)
                let qq = u32(qy) * F.size.z + u32(qx);
                let Xp = pcams[pb].xyz + ray_dir_prev(pb, f32((qq % F.size.z) * r) + 0.5, f32((qq / F.size.z) * r) + 0.5) * pd;
                let nn = oct_unpack(nrm);
                if (hit(pd) && abs(dot(nn, X - Xp)) < 0.01 * want + 0.005 && abs(pd - want) < 0.1 * want && dot(oct_unpack(g.y), nn) > 0.9) {
                    let ph = unpack_h(hprev[j]);
                    n = min(ph.w + 1.0, NMAX);
                    let a = max(1.0 / n, F.par.x);
                    h = mix(ph.xyz, irr, a);
                    m2 = mix(gm2(g), li * li, a);
                }
            }
        }
    }
    hcur[i] = pack_h(h, n);
    gcur[i] = vec2<u32>(pack2x16float(vec2<f32>(d, min(m2, 65000.0))), nrm);
    ta[i] = vec4<f32>(h, n);
}

// B3 spline taps by |offset| (a function, not a const array: a run-time
// index into a const array is a per-call local copy, see gpu::sobol_binding)
fn kern(i: i32) -> f32 { return select(select(0.0625, 0.25, i == 1), 0.375, i == 0); }

@compute @workgroup_size(64)
fn atrous(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let tp = F.size.z * F.size.w;
    // a 2-D grid past 65535 workgroups (fast.rs `groups`)
    let i = gid.x + gid.y * nwg.x * 64u;
    let c = i / tp;
    if (c >= F.info.x) { return; }
    let p = i % tp;
    let x = i32(p % F.size.z);
    let y = i32(p / F.size.z);
    let s = i32(F.info.z);
    let from_b = (F.info.w & FL_TB) != 0u;
    let gb = c * tp; // gcur is chunk-local
    let src0 = select(ta[i], tb[i], from_b);
    let g0 = gcur[gb + p];
    let d0 = gd(g0);
    if (!hit(d0)) {
        if (from_b) { ta[i] = src0; } else { tb[i] = src0; }
        return;
    }
    let n0 = oct_unpack(g0.y);
    let gc0 = F.info.y + c;
    let P0 = tpos(gc0, p, d0);
    let l0 = lum(src0.xyz);
    // the luminance stop: the 3 × 3 spread of what is left of the noise
    // (SVGF's spatial variance): loose over speckle, tight where converged
    var m1 = 0.0;
    var m2 = 0.0;
    var mn = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let qx = x + dx * s;
            let qy = y + dy * s;
            if (qx < 0 || qy < 0 || qx >= i32(F.size.z) || qy >= i32(F.size.w)) { continue; }
            let q = u32(qy) * F.size.z + u32(qx);
            if (!hit(gd(gcur[gb + q]))) { continue; }
            let l = lum(select(ta[c * tp + q], tb[c * tp + q], from_b).xyz);
            m1 = m1 + l;
            m2 = m2 + l * l;
            mn = mn + 1.0;
        }
    }
    let var_l = max(m2 / mn - (m1 / mn) * (m1 / mn), 0.0);
    // Once a pixel has a few frames of history, its own temporal variance
    // says how much noise is left in the mean (var / n); before that the
    // 3 × 3 spread stands in (SVGF).
    let nh = max(src0.w, 1.0);
    let var_t = max(gm2(g0) - l0 * l0, 0.0) / nh;
    let var_s = var_l / nh;
    // a pixel whose samples were black a few frames running has a temporal
    // variance of 0 and would refuse every neighbour, staying a dark dot:
    // where it is far below its neighbourhood, the spatial spread stands in
    let dark = l0 < 0.5 * (m1 / mn);
    let v = select(var_s, select(var_t, max(var_t, var_s), dark), nh >= 4.0);
    let sig = 4.0 * sqrt(v) + 0.01 * l0 + 1.0e-4;
    var sum = vec3<f32>(0.0);
    var ws = 0.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let qx = x + dx * s;
            let qy = y + dy * s;
            if (qx < 0 || qy < 0 || qx >= i32(F.size.z) || qy >= i32(F.size.w)) { continue; }
            let q = u32(qy) * F.size.z + u32(qx);
            let gq = gcur[gb + q];
            let dq = gd(gq);
            if (!hit(dq)) { continue; }
            let cq = select(ta[c * tp + q], tb[c * tp + q], from_b).xyz;
            // distance from the centre's tangent plane, not depth difference
            let wz = exp(-abs(dot(n0, tpos(gc0, q, dq) - P0)) / (0.02 * d0 * f32(s) + 1.0e-3));
            let wn = pow(max(dot(n0, oct_unpack(gq.y)), 0.0), 32.0);
            let wl = exp(-abs(l0 - lum(cq)) / sig);
            let wk = kern(abs(dx)) * kern(abs(dy)) * wz * wn * wl;
            sum = sum + cq * wk;
            ws = ws + wk;
        }
    }
    let o = vec4<f32>(select(src0.xyz, sum / ws, ws > 1.0e-6), src0.w);
    if (from_b) { ta[i] = o; } else { tb[i] = o; }
}

@compute @workgroup_size(64)
fn upsample(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let fp = F.size.x * F.size.y;
    let tp = F.size.z * F.size.w;
    // a 2-D grid past 65535 workgroups (fast.rs `groups`)
    let i = gid.x + gid.y * nwg.x * 64u;
    let c = i / fp;
    if (c >= F.info.x) { return; }
    let p = i % fp;
    let X = p % F.size.x;
    let Y = p / F.size.x;
    let r = F.size.x / F.size.z;
    // the à-trous output is in ta after an even number of passes, else tb
    let in_b = (F.info.w & FL_TB) != 0u;
    let gb = c * tp; // gcur is chunk-local
    var f = vec3<f32>(0.0);
    if (r == 1u) {
        f = select(ta[c * tp + p], tb[c * tp + p], in_b).xyz;
    } else {
        let d = select(gdist[i], -1.0, emitter(gmat[i]));
        let n = oct_unpack(gnorm[i]);
        let gcu = F.info.y + c;
        let P = cams[4u * gcu].xyz + ray_dir(4u * gcu, f32(X) + 0.5, f32(Y) + 0.5) * d;
        let tx = (f32(X) + 0.5) / f32(r) - 0.5;
        let ty = (f32(Y) + 0.5) / f32(r) - 0.5;
        let x0 = i32(floor(tx));
        let y0 = i32(floor(ty));
        let fx = tx - f32(x0);
        let fy = ty - f32(y0);
        var sum = vec3<f32>(0.0);
        var ws = 0.0;
        for (var k = 0; k < 4; k = k + 1) {
            let qx = clamp(x0 + (k & 1), 0, i32(F.size.z) - 1);
            let qy = clamp(y0 + (k >> 1), 0, i32(F.size.w) - 1);
            let q = u32(qy) * F.size.z + u32(qx);
            let wb = select(1.0 - fx, fx, (k & 1) == 1) * select(1.0 - fy, fy, (k >> 1) == 1) + 1.0e-3;
            let gq = gcur[gb + q];
            let dq = gd(gq);
            var wg = 1.0;
            if (hit(d) != hit(dq)) {
                wg = 0.0;
            } else if (hit(d)) {
                wg = exp(-abs(dot(n, tpos(gcu, q, dq) - P)) / (0.01 * d + 1.0e-3)) * pow(max(dot(n, oct_unpack(gq.y)), 0.0), 16.0);
            }
            sum = sum + select(ta[c * tp + q], tb[c * tp + q], in_b).xyz * wb * wg;
            ws = ws + wb * wg;
        }
        let near = u32(min(Y / r, F.size.w - 1u)) * F.size.z + min(X / r, F.size.z - 1u);
        f = select(select(ta[c * tp + near], tb[c * tp + near], in_b).xyz, sum / ws, ws > 1.0e-5);
    }
    let m = gmat[i];
    // an emitter seen directly: its radiance, exactly
    outp[i] = vec4<f32>(select(f * alb(m), albedo[min(m, arrayLength(&albedo) - 1u)].xyz, emitter(m)), 1.0);
}

var<workgroup> red: array<f32, 256>;

// One workgroup per camera: adapt to its mean log luminance, smoothed over
// frames, then scale the image to the key.
@compute @workgroup_size(256)
fn exposure(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let c = wid.x;
    let fp = F.size.x * F.size.y;
    // the mean luminance, then the mean log over a floor 1 % of it: an
    // image ten times brighter adapts to the same one
    var s = 0.0;
    for (var p = li; p < fp; p = p + 256u) {
        s = s + lum(outp[c * fp + p].xyz);
    }
    red[li] = s;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (li < k) { red[li] = red[li] + red[li + k]; }
        workgroupBarrier();
    }
    let floor_l = 0.01 * red[0] / f32(fp) + 1.0e-8;
    workgroupBarrier();
    s = 0.0;
    for (var p = li; p < fp; p = p + 256u) {
        s = s + log(lum(outp[c * fp + p].xyz) + floor_l);
    }
    red[li] = s;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (li < k) { red[li] = red[li] + red[li + k]; }
        workgroupBarrier();
    }
    let mean = red[0] / f32(fp);
    let gc = F.info.y + c;
    var e = mean;
    if ((F.info.w & FL_HISTORY) != 0u) { e = mix(expo[gc], mean, F.par.z); }
    workgroupBarrier();
    if (li == 0u) { expo[gc] = e; }
    // a gain within 1/64 – 64: a black frame is not adapted to
    let k = clamp(F.par.y / exp(e), 1.0 / 64.0, 64.0);
    for (var p = li; p < fp; p = p + 256u) {
        let o = c * fp + p;
        outp[o] = vec4<f32>(outp[o].xyz * k, 1.0);
    }
}

fn srgb_enc(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, 12.92 * x, x <= 0.0031308);
}

// The observation as a training loop takes it: sRGB, 8 bits a channel,
// alpha 255, and the distance, at the camera's global place (one readback
// for every chunk).
@compute @workgroup_size(64)
fn pack8(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let fp = F.size.x * F.size.y;
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= F.info.x * fp) { return; }
    let c = outp[i].xyz;
    let g = F.info.y * fp + i;
    packed[g] = pack4x8unorm(vec4<f32>(srgb_enc(c.x), srgb_enc(c.y), srgb_enc(c.z), 1.0));
    // the sensor's distance, the depth observation, after every camera's
    // colour (par.w: the cameras in all chunks)
    packed[u32(F.par.w) * fp + g] = bitcast<u32>(gdist[i]);
}
