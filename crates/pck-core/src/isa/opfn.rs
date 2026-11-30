//! Small CPU helpers shared by the rows of the op table.

/// Register operands A..D of one instruction.
pub(super) type Regs = [[f32; 4]; 4];

pub(super) fn safe(x: f32) -> f32 {
    if x.abs() < 1e-20 {
        1e-20
    } else {
        x
    }
}

pub(super) fn m1(a: &[f32; 4], f: fn(f32) -> f32) -> [f32; 4] {
    [f(a[0]), f(a[1]), f(a[2]), f(a[3])]
}

pub(super) fn m2(a: &[f32; 4], b: &[f32; 4], f: fn(f32, f32) -> f32) -> [f32; 4] {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

pub(super) fn m3(
    a: &[f32; 4],
    b: &[f32; 4],
    c: &[f32; 4],
    f: fn(f32, f32, f32) -> f32,
) -> [f32; 4] {
    [
        f(a[0], b[0], c[0]),
        f(a[1], b[1], c[1]),
        f(a[2], b[2], c[2]),
        f(a[3], b[3], c[3]),
    ]
}

pub(super) fn xyz(a: &[f32; 4]) -> [f32; 3] {
    [a[0], a[1], a[2]]
}

pub(super) fn imm_u(imm: &[u32], k: usize) -> u32 {
    imm.get(k).copied().unwrap_or(0)
}

/// Immediate `k` as an f32 (a literal, or the resolved constant-pool value of a pool immediate).
pub(super) fn kf(imm: &[u32], k: usize) -> f32 {
    f32::from_bits(imm_u(imm, k))
}

pub(super) fn dot3(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn flag(c: bool) -> f32 {
    if c {
        1.0
    } else {
        0.0
    }
}

pub(super) fn atan2_safe(y: f32, x: f32) -> f32 {
    if y == 0.0 && x == 0.0 {
        0.0
    } else {
        y.atan2(x)
    }
}

pub(super) fn tanh_clamped(x: f32) -> f32 {
    x.clamp(-20.0, 20.0).tanh()
}
