// The interior term of `∂ℒ/∂φ` on the device: `interior::walk`, step for
// step, in forward mode, for B items (each its own placements, camera,
// tangents and seed) in one dispatch.
//
// One thread is one (item, path, parameter): a dual is (value, one
// tangent), so the path is re-traced once per parameter — simpler than an
// NP-wide dual and as parallel. Each item is traced through its own
// top-level tree over the shared bottom-level trees, in its own frame: no
// offsets, so an item sees nothing of the others and rounds as it would
// alone. Appended to the wavefront module (its tracer, RNG, sky and GGX
// helpers); `params` holds the item-free fields (sizes, sky, NEE).
//
// Restricted to what `interior::walk` handles: the environment as the only
// light, triangles, no splats, SplitMix64 draws, no roulette or ReSTIR or
// guiding (the host asserts it).

struct ItemHead {
    seed: vec2<u32>,
    root: u32,      // the item's top-level tree, a node index
    ibase: u32,     // its instance records in `geo`, vec4s (stride 8)
}

@group(0) @binding(80) var<storage, read> ihead: array<ItemHead>;
// Per (item, placement): object → world rows (3 vec4s).
@group(0) @binding(81) var<storage, read> itow: array<vec4<f32>>;
// Per (item, placement, parameter): ∂(object → world)/∂φ_j rows (3), then
// the attached frame's angular velocity Ω rows (3).
@group(0) @binding(82) var<storage, read> itan: array<vec4<f32>>;
// Per item: eye (w: tan half), forward, right, up; then per parameter their
// tangents (eye.w: tan half's).
@group(0) @binding(83) var<storage, read> icam: array<vec4<f32>>;
// Per item, per pixel channel: ∂ℒ/∂image. A lane's δℒ/δL is its pixel's
// adjoint through the lane's colour weight (`lane_rgb`, the wavefront's
// `lane_adjoint`).
@group(0) @binding(84) var<storage, read> idl: array<f32>;
// Per workgroup: the sum of its threads' Σ_lanes δL ∂L/∂φ_j.
@group(0) @binding(85) var<storage, read_write> ipart: array<f32>;
// (θ₀..θ₃), then (placements, parameters, paths per (item, parameter) padded to 64, items).
@group(0) @binding(86) var<uniform> icfg: array<vec4<f32>, 2>;

var<workgroup> ired: array<f32, 64>;

// ---- duals: (value, tangent) ----

fn dc(v: f32) -> vec2<f32> { return vec2<f32>(v, 0.0); }
fn dmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x, a.x * b.y + a.y * b.x); }
fn ddiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x / b.x, (a.y * b.x - a.x * b.y) / (b.x * b.x));
}
fn dsqrt(a: vec2<f32>) -> vec2<f32> {
    let s = sqrt(a.x);
    return vec2<f32>(s, select(0.0, a.y / (2.0 * s), s > 0.0));
}
fn dexp(a: vec2<f32>) -> vec2<f32> { let e = exp(a.x); return vec2<f32>(e, e * a.y); }
fn dmax0(a: vec2<f32>) -> vec2<f32> { return select(vec2<f32>(0.0), a, a.x > 0.0); }

struct V { v: vec3<f32>, d: vec3<f32> }

fn vc(v: vec3<f32>) -> V { return V(v, vec3<f32>(0.0)); }
fn vadd(a: V, b: V) -> V { return V(a.v + b.v, a.d + b.d); }
fn vsub(a: V, b: V) -> V { return V(a.v - b.v, a.d - b.d); }
fn vneg(a: V) -> V { return V(-a.v, -a.d); }
fn vs(a: V, s: vec2<f32>) -> V { return V(a.v * s.x, a.d * s.x + a.v * s.y); }
fn vdot(a: V, b: V) -> vec2<f32> { return vec2<f32>(dot(a.v, b.v), dot(a.d, b.v) + dot(a.v, b.d)); }
fn vcross(a: V, b: V) -> V { return V(cross(a.v, b.v), cross(a.d, b.v) + cross(a.v, b.d)); }
fn vnorm(a: V) -> V { return vs(a, ddiv(dc(1.0), dsqrt(vdot(a, a)))); }
fn vz(a: V) -> vec2<f32> { return vec2<f32>(a.v.z, a.d.z); }

struct D3 { x: vec2<f32>, y: vec2<f32>, z: vec2<f32> }

fn d3dot(a: D3, b: D3) -> vec2<f32> { return dmul(a.x, b.x) + dmul(a.y, b.y) + dmul(a.z, b.z); }
fn d3norm(a: D3) -> D3 {
    let l = dsqrt(d3dot(a, a));
    return D3(ddiv(a.x, l), ddiv(a.y, l), ddiv(a.z, l));
}

// ---- the item's scene ----

// `intersect_sw` through item tree `root` with instance records at `ibase`
// (stride 8: world → local rows, info, object → world rows, placement).
fn item_local(ib: u32, k: u32, o: vec3<f32>, d: vec3<f32>) -> array<vec3<f32>, 2> {
    let r = ib + 8u * k;
    let m0 = geo[r];
    let m1 = geo[r + 1u];
    let m2 = geo[r + 2u];
    return array<vec3<f32>, 2>(
        vec3<f32>(dot(m0.xyz, o) + m0.w, dot(m1.xyz, o) + m1.w, dot(m2.xyz, o) + m2.w),
        vec3<f32>(dot(m0.xyz, d), dot(m1.xyz, d), dot(m2.xyz, d)),
    );
}

fn item_trace(o: vec3<f32>, d: vec3<f32>, any: bool, root: u32, ib: u32) -> Hit {
    let tmin = 0.0;
    let inv = 1.0 / d;
    var best = Hit(3.4e38, NONE, NONE);
    var stack: array<u32, 32>;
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
                let inst = prim_ids[k];
                let info = geo[ib + 8u * inst + 3u];
                let l = item_local(ib, inst, o, d);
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

fn cfg_np() -> u32 { return bitcast<u32>(icfg[1].y); }

// A world point of placement `k` from object-space `p`, with its tangent
// for parameter `j` of item `b`.
fn ipoint(b: u32, k: u32, j: u32, p: vec3<f32>) -> V {
    let np_ = bitcast<u32>(icfg[1].x);
    let w = 3u * (b * np_ + k);
    let t = 6u * ((b * np_ + k) * cfg_np() + j);
    let p4 = vec4<f32>(p, 1.0);
    return V(
        vec3<f32>(dot(itow[w], p4), dot(itow[w + 1u], p4), dot(itow[w + 2u], p4)),
        vec3<f32>(dot(itan[t], p4), dot(itan[t + 1u], p4), dot(itan[t + 2u], p4)),
    );
}

// A unit vector rigidly attached to placement `k`.
fn iattached(b: u32, k: u32, j: u32, v: vec3<f32>) -> V {
    let np_ = bitcast<u32>(icfg[1].x);
    let t = 6u * ((b * np_ + k) * cfg_np() + j) + 3u;
    return V(v, vec3<f32>(dot(itan[t].xyz, v), dot(itan[t + 1u].xyz, v), dot(itan[t + 2u].xyz, v)));
}

// ---- `interior.rs`'s light and BSDF in duals ----

fn env_rad_d(d: V, lambda: f32) -> vec2<f32> {
    let tint = 1.0 + 0.4 * (550.0 - lambda) / 200.0;
    let a = tint * params.env.y * (dc(0.15) + 0.25 * dmax0(vz(d)));
    let s = params.env.x * dexp(params.sun.w * (vdot(d, vc(params.sun.xyz)) - dc(1.0)));
    return a + s;
}

fn env_pdf_d(d: V) -> vec2<f32> {
    let vmf = params.env.w * dexp(params.sun.w * (vdot(d, vc(params.sun.xyz)) - dc(1.0)));
    return params.env.z * vmf + dc((1.0 - params.env.z) * (0.25 / PI));
}

fn mis_dd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let a2 = dmul(a, a);
    let b2 = dmul(b, b);
    if (a2.x + b2.x > 0.0) {
        return ddiv(a2, a2 + b2);
    }
    return dc(0.0);
}

fn lam_d(a2: f32, c: vec2<f32>) -> vec2<f32> {
    let c2 = dmul(c, c);
    return (dsqrt(dc(1.0) + ddiv(a2 * (dc(1.0) - c2), c2)) - dc(1.0)) * 0.5;
}

fn dd_d(a2: f32, ch: vec2<f32>) -> vec2<f32> {
    let k = dmul(ch, ch) * (a2 - 1.0) + dc(1.0);
    return ddiv(dc(a2 / PI), dmul(k, k));
}

// `interior::ggx_eval`: (f, pdf), each a dual.
fn ggx_eval_d(apdf: f32, bw: vec3<f32>, ci: vec2<f32>, co: vec2<f32>, ch: vec2<f32>, oh: vec2<f32>) -> array<vec2<f32>, 2> {
    let th = icfg[0];
    let a2 = th.x * th.x;
    let f0 = bw.x * th.y + bw.y * th.z + bw.z * th.w;
    let m = dc(1.0) - oh;
    let m2 = dmul(m, m);
    let m5 = dmul(dmul(m2, m2), m);
    let fr = dc(f0) + (1.0 - f0) * m5;
    let f = ddiv(ddiv(dmul(fr, dd_d(a2, ch)), dc(1.0) + lam_d(a2, ci) + lam_d(a2, co)), 4.0 * dmul(ci, co));
    let p2 = apdf * apdf;
    let pdf = ddiv(ddiv(dd_d(p2, ch), dc(1.0) + lam_d(p2, co)), 4.0 * co);
    return array<vec2<f32>, 2>(f, pdf);
}

// `interior::ggx_sample`: (wi, h) in the local frame.
fn ggx_sample_d(alpha: f32, wo: D3, u: vec2<f32>) -> array<D3, 2> {
    let vh = d3norm(D3(alpha * wo.x, alpha * wo.y, wo.z));
    let len2 = dmul(vh.x, vh.x) + dmul(vh.y, vh.y);
    var t1 = D3(dc(1.0), dc(0.0), dc(0.0));
    if (len2.x > 0.0) {
        let s = ddiv(dc(1.0), dsqrt(len2));
        t1 = D3(-dmul(vh.y, s), dmul(vh.x, s), dc(0.0));
    }
    let t2 = D3(
        dmul(vh.y, t1.z) - dmul(vh.z, t1.y),
        dmul(vh.z, t1.x) - dmul(vh.x, t1.z),
        dmul(vh.x, t1.y) - dmul(vh.y, t1.x),
    );
    let r = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    let p1 = r * cos(phi);
    let s = 0.5 * (dc(1.0) + vh.z);
    let p2 = (dc(1.0) - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * (r * sin(phi));
    let p3 = dsqrt(dmax0(dc(1.0 - p1 * p1) - dmul(p2, p2)));
    let nh = D3(
        p1 * t1.x + dmul(p2, t2.x) + dmul(p3, vh.x),
        p1 * t1.y + dmul(p2, t2.y) + dmul(p3, vh.y),
        p1 * t1.z + dmul(p2, t2.z) + dmul(p3, vh.z),
    );
    var nz = nh.z;
    if (!(nz.x > 1e-12)) { nz = dc(1e-12); }
    let h = d3norm(D3(alpha * nh.x, alpha * nh.y, nz));
    let oh = d3dot(wo, h);
    let wi = D3(2.0 * dmul(oh, h.x) - wo.x, 2.0 * dmul(oh, h.y) - wo.y, 2.0 * dmul(oh, h.z) - wo.z);
    return array<D3, 2>(wi, h);
}

// ---- the walk ----

// Σ_k δL_k ∂L_k/∂φ_j for path `i` of item `b`.
fn ipath(b: u32, i: u32, j: u32) -> f32 {
    let h = ihead[b];
    let nw = params.nw;
    // `Rng::new(seed, i)`
    var s = h.seed ^ mul64(vec2<u32>(i, 0u), GOLDEN);
    _ = rng_next(&s);
    let lam = lambdas_u(rand(&s));
    let w = params.size.x;
    let hh = params.size.y;
    let px = i / params.spp;
    let x = f32(px % w) + rand(&s);
    let y = f32(px / w) + rand(&s);
    let cb = b * (4u + 4u * cfg_np());
    let cj = cb + 4u + 4u * j;
    let eye = V(icam[cb].xyz, icam[cj].xyz);
    let th = vec2<f32>(icam[cb].w, icam[cj].w);
    let fwd = V(icam[cb + 1u].xyz, icam[cj + 1u].xyz);
    let rgt = V(icam[cb + 2u].xyz, icam[cj + 2u].xyz);
    let upv = V(icam[cb + 3u].xyz, icam[cj + 3u].xyz);
    let wf = f32(w);
    let hf = f32(hh);
    let sx = th * ((2.0 * x / wf - 1.0) * (wf / hf));
    let sy = th * (1.0 - 2.0 * y / hf);
    var o = eye;
    var o_tr = eye.v;
    var d = vnorm(vadd(fwd, vadd(vs(rgt, sx), vs(upv, sy))));
    var tpv = vec4<f32>(1.0);
    var tpd = vec4<f32>(0.0);
    var rv = vec4<f32>(0.0);
    var rd = vec4<f32>(0.0);
    var prev = dc(0.0);
    let alpha = params.alpha;
    for (var it = 0u; it < params.gres2.x; it = it + 1u) {
        let hit = item_trace(o_tr, d.v, false, h.root, h.ibase);
        if (hit.prim == NONE) {
            var wm = dc(1.0);
            if (params.nee != 0u && prev.x > 0.0) {
                wm = mis_dd(prev, env_pdf_d(d));
            }
            for (var k = 0u; k < nw; k = k + 1u) {
                let c = dmul(dmul(vec2<f32>(tpv[k], tpd[k]), env_rad_d(d, lam[k])), wm);
                rv[k] = rv[k] + c.x;
                rd[k] = rd[k] + c.y;
            }
            break;
        }
        let rec = h.ibase + 8u * hit.inst;
        let info = geo[rec + 3u];
        let pk = bitcast<u32>(geo[rec + 7u].x);
        let ca = ipoint(b, pk, j, geo[3u * hit.prim].xyz);
        let cbv = ipoint(b, pk, j, geo[3u * hit.prim + 1u].xyz);
        let cc = ipoint(b, pk, j, geo[3u * hit.prim + 2u].xyz);
        let e1 = vsub(cbv, ca);
        let e2 = vsub(cc, ca);
        let pv = vcross(d, e2);
        let det = vdot(e1, pv);
        let tv = vsub(o, ca);
        let qv = vcross(tv, e1);
        let t = ddiv(vdot(e2, qv), det);
        let xh = vadd(o, vs(d, t));
        var n = vnorm(vcross(e1, e2));
        if (dot(n.v, d.v) > 0.0) {
            n = vneg(n);
        }
        let nv = n.v;
        let tt = iattached(b, pk, j, basis_t(nv));
        let bb = iattached(b, pk, j, basis_b(nv));
        let wo = vneg(d);
        let ax = abs(xh.v);
        let ao = abs(o.v);
        let eps = max(max(ax.x, max(ax.y, ax.z)) / 32768.0, (max(ao.x, max(ao.y, ao.z)) + hit.t) / 131072.0);
        let xv = o_tr + d.v * hit.t;
        let origin_v = offset_ray(xv, nv, o_tr, hit.t);
        let origin = vadd(xh, vs(n, dc(eps)));
        var lit = false;
        var ld = vec3<f32>(0.0);
        var lpdf = 0.0;
        if (params.nee != 0u) {
            let u = vec3<f32>(rand(&s), rand(&s), rand(&s));
            ld = light_sample(u);
            lpdf = light_pdf(ld);
            lit = dot(ld, nv) > 0.0 && item_trace(origin_v, ld, true, h.root, h.ibase).prim == NONE;
        }
        let lo = D3(vdot(wo, tt), vdot(wo, bb), vdot(wo, n));
        if (!prim_conductor(hit.prim)) {
            let albedo = albedo_at(xv, info.w != 0.0) * info.z;
            if (lit) {
                let cosd = vdot(n, vc(ld));
                let wl = mis_dd(dc(lpdf), cosd * (1.0 / PI));
                for (var k = 0u; k < nw; k = k + 1u) {
                    let c = dmul(dmul(vec2<f32>(tpv[k], tpd[k]), cosd), wl) * (albedo / PI * sky(ld, lam[k]) / lpdf);
                    rv[k] = rv[k] + c.x;
                    rd[k] = rd[k] + c.y;
                }
            }
            let u1 = rand(&s);
            let u2 = rand(&s);
            let r = sqrt(u1);
            let ph = 2.0 * PI * u2;
            let cz = sqrt(max(1.0 - u1, 0.0));
            d = vadd(vs(tt, dc(r * cos(ph))), vadd(vs(bb, dc(r * sin(ph))), vs(n, dc(cz))));
            tpv = tpv * albedo;
            tpd = tpd * albedo;
            prev = dc(cz / PI);
            o = origin;
            o_tr = origin_v;
            continue;
        }
        if (lit && lo.z.x > 0.0) {
            let dv = vc(ld);
            let li = D3(vdot(dv, tt), vdot(dv, bb), vdot(dv, n));
            let hl = d3norm(D3(li.x + lo.x, li.y + lo.y, li.z + lo.z));
            let oh = d3dot(lo, hl);
            for (var k = 0u; k < nw; k = k + 1u) {
                let e = ggx_eval_d(alpha, band_weights(lam[k]), li.z, lo.z, hl.z, oh);
                let sl = ddiv(dmul(li.z, mis_dd(dc(lpdf), e[1])), dc(lpdf));
                let c = dmul(dmul(vec2<f32>(tpv[k], tpd[k]), sl), e[0]) * sky(ld, lam[k]);
                rv[k] = rv[k] + c.x;
                rd[k] = rd[k] + c.y;
            }
        }
        let u = vec2<f32>(rand(&s), rand(&s));
        let sm = ggx_sample_d(alpha, lo, u);
        let li = sm[0];
        let hs0 = sm[1];
        let oh0 = d3dot(lo, hs0);
        let pdf = ggx_eval_d(alpha, vec3<f32>(0.0), li.z, lo.z, hs0.z, oh0)[1];
        if (li.z.x <= 0.0 || lo.z.x <= 0.0 || !(pdf.x > 0.0) || !(pdf.x < 3.4e38)) {
            break;
        }
        let hs = d3norm(D3(li.x + lo.x, li.y + lo.y, li.z + lo.z));
        let ohs = d3dot(lo, hs);
        var alive = false;
        for (var k = 0u; k < nw; k = k + 1u) {
            let e = ggx_eval_d(alpha, band_weights(lam[k]), li.z, lo.z, hs.z, ohs);
            let nt = ddiv(dmul(dmul(vec2<f32>(tpv[k], tpd[k]), e[0]), li.z), pdf);
            tpv[k] = nt.x;
            tpd[k] = nt.y;
            alive = alive || nt.x > 0.0;
        }
        d = vnorm(vadd(vs(tt, li.x), vadd(vs(bb, li.y), vs(n, li.z))));
        prev = pdf;
        o = origin;
        o_tr = origin_v;
        if (!alive) { break; }
    }
    let q = 3u * (b * params.pixels + px);
    let gi = vec3<f32>(idl[q], idl[q + 1u], idl[q + 2u]);
    var g = 0.0;
    for (var k = 0u; k < nw; k = k + 1u) {
        g = g + dot(gi, lane_rgb(lam[k])) * rd[k];
    }
    return g;
}

@compute @workgroup_size(64)
fn interior(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 64u;
    let p64 = bitcast<u32>(icfg[1].z);
    let bj = idx / p64;
    let p = idx % p64;
    let np = cfg_np();
    let b = bj / np;
    var g = 0.0;
    if (b < bitcast<u32>(icfg[1].w) && p < params.total) {
        g = ipath(b, p, bj % np);
    }
    ired[li] = g;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (li < s) {
            ired[li] = ired[li] + ired[li + s];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        ipart[wid.x + wid.y * nwg.x] = ired[0];
    }
}
