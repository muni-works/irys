// irys-sensor: one invocation writes four horizontally adjacent pixels of one
// camera (packed into one u32), ray-casting `ss × ss` sub-pixel rays per
// pixel through the lens table against a flat BVH of textured triangles.

struct Params {
    width: u32,
    height: u32,
    ncams: u32,
    ss: u32,
    bg: f32,
    gain: f32,
    sigma: f32,
    max_t: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
// node: [min.xyz, a] [max.xyz, b]; a = left child | first prim,
// b = right child | (count | LEAF)
@group(0) @binding(1) var<storage, read> nodes: array<vec4<f32>>;
// tri: [v0.xyz, surface] [v1.xyz, _] [v2.xyz, _], in leaf order
@group(0) @binding(2) var<storage, read> tris: array<vec4<f32>>;
// surface: [o.xyz, bright] [a.xyz, amp] [b.xyz, seed]
@group(0) @binding(3) var<storage, read> surfs: array<vec4<f32>>;
// per lens, per sub-pixel: undistorted normalised (x, y) of the ray
@group(0) @binding(4) var<storage, read> rays: array<vec2<f32>>;
// camera: [r0, t.x] [r1, t.y] [r2, t.z] [lens, seed, _, _] (world → camera)
@group(0) @binding(5) var<storage, read> cams: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out: array<u32>;

const LEAF: u32 = 0x80000000u;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn h2(i: i32, j: i32, seed: u32) -> f32 {
    let k = pcg(bitcast<u32>(i) ^ pcg(bitcast<u32>(j) ^ pcg(seed)));
    return f32(k >> 8u) / 16777216.0 - 0.5;
}

// value noise in [-0.5, 0.5], bilinear between lattice values `cell` apart
fn vnoise(x: f32, y: f32, cell: f32, seed: u32) -> f32 {
    let u = x / cell;
    let v = y / cell;
    let i = floor(u);
    let j = floor(v);
    let fu = u - i;
    let fv = v - j;
    let ii = i32(i);
    let jj = i32(j);
    let a = mix(h2(ii, jj, seed), h2(ii + 1, jj, seed), fu);
    let b = mix(h2(ii, jj + 1, seed), h2(ii + 1, jj + 1, seed), fu);
    return mix(a, b, fv);
}

fn albedo(s: u32, p: vec3<f32>) -> f32 {
    let o = surfs[3u * s];
    let a = surfs[3u * s + 1u];
    let b = surfs[3u * s + 2u];
    let d = p - o.xyz;
    let x = dot(d, a.xyz);
    let y = dot(d, b.xyz);
    let seed = bitcast<u32>(b.w);
    let amp = a.w;
    let g = o.w + amp * (0.55 * vnoise(x, y, 0.40, seed) + 0.3 * vnoise(x, y, 0.09, seed ^ 7u)
        + 0.25 * vnoise(x, y, 0.025, seed ^ 11u));
    return clamp(g, 0.05, 0.95);
}

fn hit_box(o: vec3<f32>, inv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, tmax: f32) -> bool {
    let t0 = (lo - o) * inv;
    let t1 = (hi - o) * inv;
    let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    return tf >= max(tn, 0.0) && tn < tmax;
}

// closest hit: (t, surface) ; t = max_t when nothing
fn trace(o: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / d;
    var best = P.max_t;
    var surf = 0xffffffffu;
    var stack: array<u32, 48>;
    var sp = 0u;
    stack[0] = 0u;
    sp = 1u;
    if arrayLength(&nodes) == 0u {
        return vec2<f32>(best, bitcast<f32>(surf));
    }
    loop {
        if sp == 0u { break; }
        sp -= 1u;
        let n = stack[sp];
        let lo = nodes[2u * n];
        let hi = nodes[2u * n + 1u];
        if !hit_box(o, inv, lo.xyz, hi.xyz, best) { continue; }
        let a = bitcast<u32>(lo.w);
        let b = bitcast<u32>(hi.w);
        if (b & LEAF) != 0u {
            let cnt = b & ~LEAF;
            for (var k = 0u; k < cnt; k++) {
                let ti = a + k;
                let v0 = tris[3u * ti];
                let e1 = tris[3u * ti + 1u].xyz - v0.xyz;
                let e2 = tris[3u * ti + 2u].xyz - v0.xyz;
                let pv = cross(d, e2);
                let det = dot(e1, pv);
                if abs(det) < 1e-12 { continue; }
                let id = 1.0 / det;
                let tv = o - v0.xyz;
                let u = dot(tv, pv) * id;
                if u < 0.0 || u > 1.0 { continue; }
                let qv = cross(tv, e1);
                let v = dot(d, qv) * id;
                if v < 0.0 || u + v > 1.0 { continue; }
                let t = dot(e2, qv) * id;
                if t > 1e-5 && t < best {
                    best = t;
                    surf = bitcast<u32>(v0.w);
                }
            }
        } else if sp + 2u <= 48u {
            stack[sp] = a;
            stack[sp + 1u] = b;
            sp += 2u;
        }
    }
    return vec2<f32>(best, bitcast<f32>(surf));
}

fn gauss(k: u32) -> f32 {
    let a = pcg(k);
    let b = pcg(a ^ 0x68bc21ebu);
    let u1 = (f32(a >> 8u) + 1.0) / 16777217.0;
    let u2 = f32(b >> 8u) / 16777216.0;
    return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qw = P.width / 4u;
    let cam = gid.z;
    if gid.x >= qw || gid.y >= P.height || cam >= P.ncams { return; }
    let r0 = cams[4u * cam];
    let r1 = cams[4u * cam + 1u];
    let r2 = cams[4u * cam + 2u];
    let cm = cams[4u * cam + 3u];
    let lens = bitcast<u32>(cm.x);
    let seed = bitcast<u32>(cm.y);
    // camera → world: R^T; centre −R^T t
    let t = vec3<f32>(r0.w, r1.w, r2.w);
    // R^T v = r0 v.x + r1 v.y + r2 v.z (the rows of R are the optical axes in the world)
    let c0 = r0.xyz;
    let c1 = r1.xyz;
    let c2 = r2.xyz;
    let origin = -(c0 * t.x + c1 * t.y + c2 * t.z);
    let ss = P.ss;
    let sw = P.width * ss;
    let lbase = lens * sw * P.height * ss;
    var word = 0u;
    for (var q = 0u; q < 4u; q++) {
        let px = gid.x * 4u + q;
        var acc = 0.0;
        for (var sy = 0u; sy < ss; sy++) {
            for (var sx = 0u; sx < ss; sx++) {
                let xy = rays[lbase + (gid.y * ss + sy) * sw + px * ss + sx];
                let dir = normalize(c0 * xy.x + c1 * xy.y + c2);
                let h = trace(origin, dir);
                let s = bitcast<u32>(h.y);
                if s == 0xffffffffu {
                    acc += P.bg;
                } else {
                    acc += albedo(s, origin + dir * h.x);
                }
            }
        }
        let l = acc / f32(ss * ss);
        let pix = gid.y * P.width + px;
        let n = gauss(pcg(seed) ^ pcg(pix * 0x9e3779b9u + cam));
        let y = clamp(round(l * P.gain * 255.0 + P.sigma * n), 0.0, 255.0);
        word |= u32(y) << (8u * q);
    }
    out[cam * (P.width * P.height / 4u) + gid.y * qw + gid.x] = word;
}
