//! Independent f64 golden values for every ISA op, written separately from the table's `cpu` functions.

use pck_core::isa::OpInfo;
/// Independent PCG3D (Jarzynski & Olano), written separately from `pck_core::hash`.
fn g_pcg(v: [u32; 3]) -> [u32; 3] {
    let mut x = v[0].wrapping_mul(1664525).wrapping_add(1013904223);
    let mut y = v[1].wrapping_mul(1664525).wrapping_add(1013904223);
    let mut z = v[2].wrapping_mul(1664525).wrapping_add(1013904223);
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    [x, y, z]
}

fn g_unit(x: u32) -> f64 {
    f64::from(x >> 8) / 16777216.0
}

/// Value noise evaluated exactly (f64) at a point given by f32 coordinates.
fn g_noise(p: [f64; 3]) -> f64 {
    let fl = p.map(f64::floor);
    let w = [0, 1, 2].map(|i| {
        let t = p[i] - fl[i];
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    });
    let cell = fl.map(|v| v as i32);
    let corner = |dx: i32, dy: i32, dz: i32| {
        let c = [
            cell[0].wrapping_add(dx) as u32,
            cell[1].wrapping_add(dy) as u32,
            cell[2].wrapping_add(dz) as u32,
        ];
        g_unit(g_pcg(c)[0]) * 2.0 - 1.0
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let mut v = [0.0f64; 2];
    for (dz, out) in v.iter_mut().enumerate() {
        let dz = dz as i32;
        let mut row = [0.0f64; 2];
        for (dy, r) in row.iter_mut().enumerate() {
            let dy = dy as i32;
            *r = lerp(corner(0, dy, dz), corner(1, dy, dz), w[0]);
        }
        *out = lerp(row[0], row[1], w[1]);
    }
    lerp(v[0], v[1], w[2])
}

/// Exact (f64) gradient of the value noise: `N = sum c_abc Wx_a Wy_b Wz_c` with
/// `W0 = 1 - w`, `W1 = w`, differentiated term by term (`w' = 30 f^2 (f-1)^2`).
fn g_noise_grad(p: [f64; 3]) -> [f64; 3] {
    let fl = p.map(f64::floor);
    let f = [0, 1, 2].map(|i| p[i] - fl[i]);
    let w = f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let dw = f.map(|t| 30.0 * t * t * (t - 1.0) * (t - 1.0));
    let cell = fl.map(|v| v as i32);
    let mut g = [0.0f64; 3];
    for corner in 0..8usize {
        let d = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
        let c = [0, 1, 2].map(|i| cell[i].wrapping_add(d[i] as i32) as u32);
        let val = g_unit(g_pcg(c)[0]) * 2.0 - 1.0;
        let base = |i: usize| if d[i] == 1 { w[i] } else { 1.0 - w[i] };
        let slope = |i: usize| if d[i] == 1 { dw[i] } else { -dw[i] };
        for (axis, ga) in g.iter_mut().enumerate() {
            let mut t = val * slope(axis);
            for other in (0..3).filter(|o| *o != axis) {
                t *= base(other);
            }
            *ga += t;
        }
    }
    g
}

/// Analytic curl of the potential `(N(p), N(p + OY), N(p + OZ))`. Sample positions `p + offset`
/// are f32 values (the shader forms them in f32); everything else is exact f64.
fn g_curl(p: [f32; 3]) -> [f64; 3] {
    let off: [[f32; 3]; 3] = [
        [0.0, 0.0, 0.0],
        [31.416, -47.853, 12.679],
        [-233.145, -113.408, 185.31],
    ];
    let g = off.map(|o| g_noise_grad([0, 1, 2].map(|i| f64::from(p[i] + o[i]))));
    [g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]]
}

fn g_rotate(v: [f64; 3], axis: [f64; 3], ang: f64) -> [f64; 3] {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
        .sqrt()
        .max(1e-20);
    let k = axis.map(|x| x / l);
    let (c, s) = (ang.cos(), ang.sin());
    let cr = [
        k[1] * v[2] - k[2] * v[1],
        k[2] * v[0] - k[0] * v[2],
        k[0] * v[1] - k[1] * v[0],
    ];
    let kd = (k[0] * v[0] + k[1] * v[1] + k[2] * v[2]) * (1.0 - c);
    [0, 1, 2].map(|i| v[i] * c + cr[i] * s + k[i] * kd)
}

/// Expected result of one op: the mathematical definition of the ISA table evaluated in f64 and
/// rounded to f32 once at the end. An op without an entry here fails the test.
pub fn golden(info: &OpInfo, set: &[[f32; 4]; 4], imm: &[u32]) -> [f32; 4] {
    let w = |v: [f32; 4]| v.map(f64::from);
    let (a, b, c, d) = (w(set[0]), w(set[1]), w(set[2]), w(set[3]));
    let safe = |x: f64| if x.abs() < 1e-20 { 1e-20 } else { x };
    let un = |f: &dyn Fn(f64) -> f64| [0, 1, 2, 3].map(|i| f(a[i]));
    let bi = |f: &dyn Fn(f64, f64) -> f64| [0, 1, 2, 3].map(|i| f(a[i], b[i]));
    let tri = |f: &dyn Fn(f64, f64, f64) -> f64| [0, 1, 2, 3].map(|i| f(a[i], b[i], c[i]));
    let bool1 = |t: bool| if t { 1.0 } else { 0.0 };
    // Neumaier-compensated sum of the (exact in f64) f32 products.
    let dot = {
        let (mut s, mut comp) = (0.0f64, 0.0f64);
        for t in [a[0] * b[0], a[1] * b[1], a[2] * b[2]] {
            let n = s + t;
            comp += if s.abs() >= t.abs() {
                (s - n) + t
            } else {
                (t - n) + s
            };
            s = n;
        }
        s + comp
    };
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let out: [f64; 4] = match info.name {
        "const4" => [0, 1, 2, 3].map(|i| f64::from(f32::from_bits(imm[i]))),
        "const1" => [f64::from(f32::from_bits(imm[0])); 4],
        "mov" => a,
        "add" => bi(&|x, y| x + y),
        "sub" => bi(&|x, y| x - y),
        "mul" => bi(&|x, y| x * y),
        "div" => bi(&|x, y| x / safe(y)),
        "min" => bi(&|x, y| x.min(y)),
        "max" => bi(&|x, y| x.max(y)),
        "neg" => un(&|x| -x),
        "abs" => un(&|x| x.abs()),
        "floor" => un(&|x| x.floor()),
        "fract" => un(&|x| x - x.floor()),
        "sqrt" => un(&|x| x.max(0.0).sqrt()),
        "sin" => un(&|x| x.sin()),
        "cos" => un(&|x| x.cos()),
        "exp" => un(&|x| x.min(80.0).exp()),
        "log" => un(&|x| x.max(1e-30).ln()),
        "pow" => bi(&|x, y| x.abs().max(1e-30).powf(y)),
        "mix" => tri(&|x, y, t| x + (y - x) * t),
        "clamp" => tri(&|x, lo, hi| x.max(lo).min(hi)),
        "smoothstep" => tri(&|e0, e1, x| {
            let t = ((x - e0) / safe(e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }),
        "step" => bi(&|e, x| bool1(x >= e)),
        "select" => tri(&|x, y, t| if t > 0.5 { x } else { y }),
        "dot3" => [dot; 4],
        "cross3" => [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
            0.0,
        ],
        "length3" => [len; 4],
        "normalize3" => {
            let l = len.max(1e-20);
            [a[0] / l, a[1] / l, a[2] / l, 0.0]
        }
        "swizzle" => {
            let m = imm[0] as usize;
            [0, 1, 2, 3].map(|i| a[(m >> (2 * i)) & 3])
        }
        "combine" => [a[0], b[0], c[0], d[0]],
        "lt" => bi(&|x, y| bool1(x < y)),
        "mod" => bi(&|x, y| x - y * (x / safe(y)).floor()),
        "atan2" => bi(&|y, x| y.atan2(x)),
        "sign" => un(&|x| bool1(x > 0.0) - bool1(x < 0.0)),
        "noise3" => [g_noise([a[0], a[1], a[2]]); 4],
        "curl3" => {
            let r = g_curl([set[0][0], set[0][1], set[0][2]]);
            [r[0], r[1], r[2], 0.0]
        }
        "rotate" => {
            let r = g_rotate([a[0], a[1], a[2]], [b[0], b[1], b[2]], c[0]);
            [r[0], r[1], r[2], a[3]]
        }
        "hash4" => {
            let hh = g_pcg([
                set[0][0].to_bits(),
                set[0][1].to_bits(),
                set[0][2].to_bits(),
            ]);
            let g = g_pcg(hh);
            [g_unit(hh[0]), g_unit(hh[1]), g_unit(hh[2]), g_unit(g[0])]
        }
        "ceil" => un(&|x| x.ceil()),
        "round" => un(&|x| x.round_ties_even()),
        "tanh" => un(&|x| x.tanh()),
        "xyz_w" => [a[0], a[1], a[2], b[3]],
        "mulk" => un(&|x| x * f64::from(f32::from_bits(imm[0]))),
        "addk" => un(&|x| x + f64::from(f32::from_bits(imm[0]))),
        "subk" => un(&|x| x - f64::from(f32::from_bits(imm[0]))),
        "rsubk" => un(&|x| f64::from(f32::from_bits(imm[0])) - x),
        "clampk" => un(&|x| {
            x.max(f64::from(f32::from_bits(imm[0])))
                .min(f64::from(f32::from_bits(imm[1])))
        }),
        other => panic!("no independent golden vector for op `{other}`; add one to golden()"),
    };
    out.map(|v| v as f32)
}
