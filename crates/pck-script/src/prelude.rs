//! The standard library of the script language, written in the language itself.

/// Script source made only of `fn` items; parsed before the user's script so that user
/// functions of the same name replace these. Every builtin that is not an ISA op is defined here
/// in terms of ISA ops and other prelude functions.
pub const PRELUDE: &str = "
// Friendly names for ISA ops.
fn dot(a, b) = dot3(a, b);
fn cross(a, b) = cross3(a, b);
fn length(a) = length3(a);
fn normalize(a) = normalize3(a);
fn noise(p) = noise3(p);
fn curl(p) = curl3(p);
fn hash(p) = hash4(p);

// Scalar shaping.
fn saturate(x) = clamp(x, 0, 1);
fn quintic(x) = x*x*x*(x*(x*6-15)+10);
fn smooth(x) = x*x*(3-2*x);
fn pulse(x) = sin(PI*x);
fn sq(x) = x*x;
fn remap(x, a, b, c, d) = c + (x - a) * (d - c) / (b - a);

// Rotations about the coordinate axes (angle in radians, right-handed).
fn rotate_x(p, angle) = rotate(p, vec3(1, 0, 0), angle);
fn rotate_y(p, angle) = rotate(p, vec3(0, 1, 0), angle);
fn rotate_z(p, angle) = rotate(p, vec3(0, 0, 1), angle);

// Rec. 709 luma of a linear rgb color.
fn luma(c) = dot(c, vec3(0.2126, 0.7152, 0.0722));
";
