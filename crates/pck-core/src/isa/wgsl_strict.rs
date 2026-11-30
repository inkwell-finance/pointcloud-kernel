//! `StrictDeterministic` WGSL ISA helpers: Cody-Waite + Payne-Hanek trig, precomputed DS
//! constants, `pck_fp_zero` error-free barriers, DS `dot2`/`cross`/`rotate`, and 24-hash `curl`.

/// `StrictDeterministic`-only WGSL helper definitions (appended after the shared common helpers).
pub(super) const WGSL_STRICT: &str = r#"
fn pck_curl(p: vec3<f32>) -> vec3<f32> {
    let g0 = pck_noise_grad(p);
    let g1 = pck_noise_grad(p + vec3<f32>(31.416, -47.853, 12.679));
    let g2 = pck_noise_grad(p + vec3<f32>(-233.145, -113.408, 185.31));
    return vec3<f32>(g2.y - g1.z, g0.z - g2.x, g1.x - g0.y);
}

fn pck_mul_hi_lo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(hi, lo);
}

fn pck_window(o: i32) -> vec2<u32> {
    var tbl = array<u32, 6>(0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u, 0x3C439041u);
    if (o < 0) {
        let u = u32(-o);
        return vec2<u32>(tbl[0] >> u, (tbl[0] << (32u - u)) | (tbl[1] >> u));
    }
    let wi = u32(o >> 5u);
    let sh = u32(o & 31);
    let a = tbl[wi];
    let b = tbl[wi + 1u];
    let c = tbl[wi + 2u];
    if (sh == 0u) {
        return vec2<u32>(a, b);
    }
    return vec2<u32>((a << sh) | (b >> (32u - sh)), (b << sh) | (c >> (32u - sh)));
}

struct PckTrigArg {
    r: f32,
    q: u32,
    flip_sin: bool,
}

fn pck_trig_arg(x: f32) -> PckTrigArg {
    let bits = bitcast<u32>(x);
    let ax = bits & 0x7fffffffu;
    if (ax < 0x3f490fdbu) {
        return PckTrigArg(x, 0u, false);
    }
    if (ax < 0x46800000u) {
        let qf = round(x * 0.6366197723675814);
        let r1 = fma(-qf, bitcast<f32>(0x3fc90000u), x);
        let r2 = fma(-qf, bitcast<f32>(0x39fd8000u), r1);
        let r = fma(-qf, 3.1391647e-7, r2);
        let q = u32(i32(qf)) & 3u;
        return PckTrigArg(r, q, false);
    }
    let m = (ax & 0x007fffffu) | 0x00800000u;
    let o = i32(ax >> 23u) - 152;
    let w = pck_window(o);
    let p = pck_mul_hi_lo(m, w.y);
    let qhi = p.x + m * w.x;
    let frac = ((qhi & 0x3fffffffu) << 2u) | (p.y >> 30u);
    let q = ((qhi >> 30u) + (frac >> 31u)) & 3u;
    let r = f32(bitcast<i32>(frac)) * (1.5707964 / 4294967296.0);
    return PckTrigArg(r, q, (bits >> 31u) == 1u);
}

fn pck_sin_poly(r: f32) -> f32 {
    let r2 = r * r;
    let ps = fma(fma(fma(r2, 0.0000027557319, -0.0001984127), r2, 0.008333333), r2, -0.16666667);
    return fma(r * r2, ps, r);
}

fn pck_cos_poly(r: f32) -> f32 {
    let r2 = r * r;
    let pc = fma(fma(fma(fma(r2, -0.0000002755732, 0.000024801588), r2, -0.0013888889), r2, 0.041666668), r2, -0.5);
    return fma(r2, pc, 1.0);
}

fn pck_sin(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let ax = bits & 0x7fffffffu;
    if (ax == 0u) {
        return x;
    }
    if (ax >= 0x7f800000u) {
        return bitcast<f32>(bits | 0x7fc00000u);
    }
    let t = pck_trig_arg(x);
    var v = select(pck_sin_poly(t.r), pck_cos_poly(t.r), (t.q & 1u) != 0u);
    if ((t.q & 2u) != 0u) {
        v = -v;
    }
    if (t.flip_sin) {
        v = -v;
    }
    return v;
}

fn pck_cos(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let ax = bits & 0x7fffffffu;
    if (ax == 0u) {
        return 1.0;
    }
    if (ax >= 0x7f800000u) {
        return bitcast<f32>(bits | 0x7fc00000u);
    }
    let t = pck_trig_arg(x);
    var v = select(pck_cos_poly(t.r), pck_sin_poly(t.r), (t.q & 1u) != 0u);
    if (t.q == 1u || t.q == 2u) {
        v = -v;
    }
    return v;
}

fn pck_sin2(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pck_sin(v.x), pck_sin(v.y));
}

fn pck_cos2(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pck_cos(v.x), pck_cos(v.y));
}

fn pck_sin3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(pck_sin(v.x), pck_sin(v.y), pck_sin(v.z));
}

fn pck_cos3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(pck_cos(v.x), pck_cos(v.y), pck_cos(v.z));
}

fn pck_sin4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(pck_sin(v.x), pck_sin(v.y), pck_sin(v.z), pck_sin(v.w));
}

fn pck_cos4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(pck_cos(v.x), pck_cos(v.y), pck_cos(v.z), pck_cos(v.w));
}

fn pck_dop3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let w = c * d;
    let e = fma(-c, d, w);
    let f = fma(a, b, -w);
    return f + e;
}

var<private> pck_fp_zero: u32;

fn pck_opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ pck_fp_zero);
}

fn pck_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = pck_opaque(a + b);
    let bb = pck_opaque(s - a);
    let t1 = pck_opaque(s - bb);
    let t2 = pck_opaque(a - t1);
    let t3 = pck_opaque(b - bb);
    return vec2<f32>(s, t2 + t3);
}

fn pck_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = pck_opaque(a + b);
    let t = pck_opaque(s - a);
    return vec2<f32>(s, b - t);
}

fn pck_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let e = fma(a, b, -p);
    return vec2<f32>(p, e);
}

fn pck_ds_add(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let s = pck_two_sum(x.x, y.x);
    let t = pck_two_sum(x.y, y.y);
    let e1 = s.y + t.x;
    let u = pck_quick_two_sum(s.x, e1);
    let e2 = u.y + t.y;
    return pck_quick_two_sum(u.x, e2);
}

fn pck_ds_mul(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let p = pck_two_prod(x.x, y.x);
    let e1 = fma(x.y, y.x, p.y);
    let e2 = fma(x.x, y.y, e1);
    return pck_quick_two_sum(p.x, e2);
}

fn pck_ds_mul_f(x: vec2<f32>, f: f32) -> vec2<f32> {
    let p = pck_two_prod(x.x, f);
    let e = fma(x.y, f, p.y);
    return pck_quick_two_sum(p.x, e);
}

fn pck_window3(o: i32) -> vec3<u32> {
    var tbl = array<u32, 7>(0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u, 0x3C439041u, 0xFE5163ABu);
    if (o < 0) {
        let u = u32(-o);
        return vec3<u32>(tbl[0] >> u, (tbl[0] << (32u - u)) | (tbl[1] >> u), (tbl[1] << (32u - u)) | (tbl[2] >> u));
    }
    let wi = u32(o >> 5u);
    let sh = u32(o & 31);
    let a = tbl[wi];
    let b = tbl[wi + 1u];
    let c = tbl[wi + 2u];
    let d = tbl[wi + 3u];
    if (sh == 0u) {
        return vec3<u32>(a, b, c);
    }
    let s2 = 32u - sh;
    return vec3<u32>((a << sh) | (b >> s2), (b << sh) | (c >> s2), (c << sh) | (d >> s2));
}

fn pck_sincos_ds(x: f32) -> vec4<f32> {
    let bits = bitcast<u32>(x);
    let ax = bits & 0x7fffffffu;
    if (ax >= 0x7f800000u) {
        let n = bitcast<f32>(bits | 0x7fc00000u);
        return vec4<f32>(n, n, n, n);
    }
    let reduced = ax >= 0x3f490fdbu;
    var q = 0u;
    var r = vec2<f32>(x, 0.0);
    if (reduced) {
        let m = (ax & 0x007fffffu) | 0x00800000u;
        let o = i32(ax >> 23u) - 152;
        let w = pck_window3(o);
        let p2 = pck_mul_hi_lo(m, w.z);
        let p1 = pck_mul_hi_lo(m, w.y);
        let l0 = m * w.x;
        let r0 = p2.y;
        let r1 = p2.x + p1.y;
        let c1 = select(0u, 1u, r1 < p2.x);
        let r2 = p1.x + l0 + c1;
        let fh = ((r2 & 0x3fffffffu) << 2u) | (r1 >> 30u);
        let fl = (r1 << 2u) | (r0 >> 30u);
        q = ((r2 >> 30u) + (fh >> 31u)) & 3u;
        let ih = bitcast<i32>(fh);
        let ihi = ih & -256;
        let ilo = ih & 255;
        let lo_sum = f32(ilo) + f32(fl) * (1.0 / 4294967296.0);
        let fds = pck_two_sum(f32(ihi), lo_sum);
        r = pck_ds_mul(fds, vec2<f32>(1.5707964 / 4294967296.0, -4.371139e-8 / 4294967296.0));
    }
    let r2 = pck_ds_mul(r, r);
    let rh = r.x;
    let r2h = r2.x;
    let r4 = r2h * r2h;
    let c1 = vec2<f32>(bitcast<f32>(0xbe2aaaabu), bitcast<f32>(0x31aaaaabu));
    let c2 = vec2<f32>(bitcast<f32>(0x3c088889u), bitcast<f32>(0xafeeeeefu));
    let c3 = vec2<f32>(bitcast<f32>(0xb9500d01u), bitcast<f32>(0x2c3fcbfdu));
    var p = pck_ds_add(pck_ds_mul(c3, r2), c2);
    p = pck_ds_add(pck_ds_mul(p, r2), c1);
    let t = pck_ds_mul(pck_ds_mul(r, r2), p);
    var sn = pck_ds_add(r, t);
    let ts = fma(r2h, 1.6059044e-10, -2.5052108e-8);
    let ts2 = fma(r2h, ts, 2.7557319e-6);
    sn = pck_ds_add(sn, vec2<f32>(rh * r4 * r4 * ts2, 0.0));
    let d4 = vec2<f32>(bitcast<f32>(0x3d2aaaabu), bitcast<f32>(0xb0aaaaabu));
    let d6 = vec2<f32>(bitcast<f32>(0xbab60b61u), bitcast<f32>(0x2e13e93fu));
    let d8 = vec2<f32>(bitcast<f32>(0x37d00d01u), bitcast<f32>(0xaabfcbfdu));
    var pc = pck_ds_add(pck_ds_mul(d8, r2), d6);
    pc = pck_ds_add(pck_ds_mul(pc, r2), d4);
    pc = pck_ds_add(pck_ds_mul(pc, r2), vec2<f32>(-0.5, 0.0));
    var cs = pck_ds_add(vec2<f32>(1.0, 0.0), pck_ds_mul(r2, pc));
    let tc = fma(r2h, -1.1470746e-11, 2.0876757e-9);
    let tc2 = fma(r2h, tc, -2.7557319e-7);
    cs = pck_ds_add(cs, vec2<f32>(r4 * r4 * r2h * tc2, 0.0));
    var so = sn;
    var co = cs;
    if (q == 1u) {
        so = cs;
        co = -sn;
    } else if (q == 2u) {
        so = -sn;
        co = -cs;
    } else if (q == 3u) {
        so = -cs;
        co = sn;
    }
    if (reduced && (bits >> 31u) == 1u) {
        so = -so;
    }
    return vec4<f32>(so.x, so.y, co.x, co.y);
}

fn pck_unit_div(axis: vec3<f32>, len: vec2<f32>) -> mat3x2<f32> {
    let qx = axis.x / len.x;
    let qy = axis.y / len.x;
    let qz = axis.z / len.x;
    let rx = pck_ds_add(vec2<f32>(axis.x, 0.0), -pck_ds_mul_f(len, qx));
    let ry = pck_ds_add(vec2<f32>(axis.y, 0.0), -pck_ds_mul_f(len, qy));
    let rz = pck_ds_add(vec2<f32>(axis.z, 0.0), -pck_ds_mul_f(len, qz));
    return mat3x2<f32>(
        pck_quick_two_sum(qx, rx.x / len.x),
        pck_quick_two_sum(qy, ry.x / len.x),
        pck_quick_two_sum(qz, rz.x / len.x));
}

fn pck_unit_axis(axis: vec3<f32>) -> mat3x2<f32> {
    let bx = bitcast<u32>(axis.x) & 0x7fffffffu;
    let by = bitcast<u32>(axis.y) & 0x7fffffffu;
    let bz = bitcast<u32>(axis.z) & 0x7fffffffu;
    if (bx >= 0x7f800000u || by >= 0x7f800000u || bz >= 0x7f800000u) {
        let n = bitcast<f32>(0x7fc00000u);
        return mat3x2<f32>(vec2<f32>(n, n), vec2<f32>(n, n), vec2<f32>(n, n));
    }
    let m = max(abs(axis.x), max(abs(axis.y), abs(axis.z)));
    let em = bitcast<u32>(m) >> 23u;
    if (em == 0u) {
        return pck_unit_div(axis, vec2<f32>(1e-20, 0.0));
    }
    let exp = clamp(254u - em, 1u, 253u);
    let scale = bitcast<f32>(exp << 23u);
    let inv_scale = bitcast<f32>((254u - exp) << 23u);
    let ax = axis * scale;
    let a0 = pck_two_prod(ax.x, ax.x);
    let a1 = pck_two_prod(ax.y, ax.y);
    let a2 = pck_two_prod(ax.z, ax.z);
    let l2 = pck_ds_add(pck_ds_add(a0, a1), a2);
    let s0 = sqrt(l2.x);
    if (s0 * inv_scale < 1e-20) {
        return pck_unit_div(axis, vec2<f32>(1e-20, 0.0));
    }
    let sq = pck_two_prod(s0, s0);
    let e = pck_ds_add(l2, -sq);
    let corr = e.x / (2.0 * s0);
    let len = pck_quick_two_sum(s0, corr);
    return pck_unit_div(ax, len);
}

fn pck_dot2(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let p0 = pck_two_prod(a.x, b.x);
    var p = p0.x;
    var s = p0.y;
    let p1 = pck_two_prod(a.y, b.y);
    let t1 = pck_two_sum(p, p1.x);
    p = t1.x;
    s = s + (t1.y + p1.y);
    let p2 = pck_two_prod(a.z, b.z);
    let t2 = pck_two_sum(p, p2.x);
    p = t2.x;
    s = s + (t2.y + p2.y);
    return p + s;
}

fn pck_cross(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return pck_dop3(a.yzx, b.zxy, a.zxy, b.yzx);
}

fn pck_rotate(v: vec3<f32>, axis: vec3<f32>, angle: f32) -> vec3<f32> {
    let k = pck_unit_axis(axis);
    let sc = pck_sincos_ds(angle);
    let s = sc.xy;
    let c = sc.zw;
    let omc = pck_ds_add(vec2<f32>(1.0, 0.0), -c);
    let kx = k[0];
    let ky = k[1];
    let kz = k[2];
    let kv = pck_ds_add(pck_ds_add(pck_ds_mul_f(kx, v.x), pck_ds_mul_f(ky, v.y)), pck_ds_mul_f(kz, v.z));
    let kd = pck_ds_mul(kv, omc);
    let cx = pck_ds_add(pck_ds_mul_f(ky, v.z), -pck_ds_mul_f(kz, v.y));
    let cy = pck_ds_add(pck_ds_mul_f(kz, v.x), -pck_ds_mul_f(kx, v.z));
    let cz = pck_ds_add(pck_ds_mul_f(kx, v.y), -pck_ds_mul_f(ky, v.x));
    let ox = pck_ds_add(pck_ds_add(pck_ds_mul_f(c, v.x), pck_ds_mul(cx, s)), pck_ds_mul(kx, kd));
    let oy = pck_ds_add(pck_ds_add(pck_ds_mul_f(c, v.y), pck_ds_mul(cy, s)), pck_ds_mul(ky, kd));
    let oz = pck_ds_add(pck_ds_add(pck_ds_mul_f(c, v.z), pck_ds_mul(cz, s)), pck_ds_mul(kz, kd));
    return vec3<f32>(ox.x + ox.y, oy.x + oy.y, oz.x + oz.y);
}
"#;
