//! The compiled form of a script: the hand-off between the compiler and the runtime.

use pck_core::abi::VM_REGS;
use pck_core::isa;
use pck_core::CoreError;

/// Value type of a script expression. Every value lives in one `vec4` register;
/// scalars are splatted across all four lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// One float, splatted.
    Scalar,
    /// xy.
    Vec2,
    /// xyz.
    Vec3,
    /// xyzw.
    Vec4,
}

/// A named script parameter. Parameter `i` of a script occupies register `8 + i` (`p_i`);
/// a script has at most 8.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamDecl {
    /// Name used in the script.
    pub name: String,
    /// Declared type.
    pub ty: Ty,
    /// Initial value (scalars splatted).
    pub default: [f32; 4],
}

/// A timeline expression compiled to the shared ISA, evaluated on the CPU reference VM.
#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    /// ISA program.
    pub code: Vec<u32>,
    /// Register holding the result after execution.
    pub result: u8,
}

impl Expr {
    /// An expression that always yields `value`.
    pub fn constant(value: [f32; 4]) -> Self {
        let mut code = Vec::new();
        if let Some(op) = isa::op_by_name("const4") {
            let imm = [
                value[0].to_bits(),
                value[1].to_bits(),
                value[2].to_bits(),
                value[3].to_bits(),
            ];
            isa::encode(op, 16, &[], &imm, &mut code);
        }
        Self { code, result: 16 }
    }

    /// Evaluate with the object's current params (`p0..p7`) and object time.
    /// Register state on entry follows the point I/O contract with only `r7.y = time`
    /// and `r8..r15 = params` set; everything else is zero.
    pub fn eval(&self, params: &[[f32; 4]; 8], time: f32) -> Result<[f32; 4], CoreError> {
        let mut regs = [[0.0f32; 4]; VM_REGS as usize];
        regs[7] = [0.0, time, 0.0, 0.0];
        regs[8..16].copy_from_slice(params);
        isa::exec(&self.code, &mut regs, &[])?;
        regs.get(self.result as usize).copied().ok_or_else(|| {
            CoreError::InvalidProgram(format!("result register {} out of range", self.result))
        })
    }
}

/// Easing curve applied to a normalized progress value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ease {
    /// `x`.
    Linear,
    /// `x*x*(3-2x)`.
    Smooth,
    /// `x^3*(x*(6x-15)+10)`.
    Quintic,
    /// `x*x`.
    In,
    /// `1-(1-x)^2`.
    Out,
    /// Overshooting ease-out, `1 + c3*(x-1)^3 + c1*(x-1)^2` with `c1 = 1.70158`, `c3 = c1 + 1`.
    Back,
}

impl Ease {
    /// Parse the name used after the `ease` keyword.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "linear" => Some(Self::Linear),
            "smooth" | "cubic" => Some(Self::Smooth),
            "quintic" => Some(Self::Quintic),
            "in" => Some(Self::In),
            "out" => Some(Self::Out),
            "back" => Some(Self::Back),
            _ => None,
        }
    }

    /// Map progress `x` (clamped to [0, 1]) through the curve. `apply(0) == 0`, `apply(1) == 1`.
    pub fn apply(self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Self::Linear => x,
            Self::Smooth => x * x * (3.0 - 2.0 * x),
            Self::Quintic => x * x * x * (x * (x * 6.0 - 15.0) + 10.0),
            Self::In => x * x,
            Self::Out => 1.0 - (1.0 - x) * (1.0 - x),
            Self::Back => {
                if x >= 1.0 {
                    return 1.0;
                }
                let c1 = 1.70158f32;
                let c3 = c1 + 1.0;
                let m = x - 1.0;
                1.0 + c3 * m * m * m + c1 * m * m
            }
        }
    }
}

/// What a `set` or `tween` statement writes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// Script parameter by index into [`CompiledScript::params`].
    Param(u8),
    /// Object translation (vec3, world units).
    Position,
    /// Object rotation (vec3, Euler XYZ degrees).
    Rotation,
    /// Object scale (vec3; a scalar value scales uniformly).
    Scale,
    /// Sample density multiplier (scalar).
    Density,
    /// Additive energy multiplier (scalar).
    Energy,
}

/// One timeline statement.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    /// Suspend for `seconds` of object time.
    Wait(Expr),
    /// Await the target asset and its transport, tween morph `t` 0 to 1 over `duration`
    /// seconds through `ease`, then make the target the new source.
    Morph {
        /// Asset id of the morph target.
        target: String,
        /// Seconds.
        duration: Expr,
        /// Curve applied to `t`.
        ease: Ease,
    },
    /// Assign immediately.
    Set {
        /// Destination.
        target: Target,
        /// New value.
        value: Expr,
    },
    /// Interpolate from the current value to `to` over `duration` seconds; suspends until done.
    Tween {
        /// Destination.
        target: Target,
        /// End value, evaluated when the tween starts.
        to: Expr,
        /// Seconds.
        duration: Expr,
        /// Curve.
        ease: Ease,
    },
    /// Repeat forever.
    Loop(Vec<Stmt>),
    /// Repeat `count` times (rounded to nearest, negative counts as zero).
    Repeat {
        /// Iterations.
        count: Expr,
        /// Body.
        body: Vec<Stmt>,
    },
    /// Run the branches concurrently and continue when all have finished.
    Par(Vec<Vec<Stmt>>),
    /// Start the body as a detached concurrent task and continue immediately.
    Spawn(Vec<Stmt>),
    /// Request an asset and suspend until it is ready.
    Load(String),
    /// Raise a named signal visible to every object on the next step.
    Signal(String),
    /// Suspend until the named signal is raised.
    Await(String),
    /// Set this object's clock scale (1 = real time, 0 = paused).
    Speed(Expr),
    /// Install a continuous binding: from now on `target` is re-evaluated from `value` at every
    /// step (after the object's clock advances), until another `set`, `tween` or `bind` of the
    /// same target replaces it. Never suspends.
    Bind {
        /// Destination.
        target: Target,
        /// Expression of object `time` and params, evaluated every step.
        value: Expr,
    },
    /// Await the target asset and its transport, then install a continuous morph binding:
    /// at every step the object morphs toward `target` with `morph_t = clamp(t, 0, 1 - eps)`.
    /// The morph never completes on its own; a later `morph` or `bind morph` replaces it.
    BindMorph {
        /// Asset id of the morph target.
        target: String,
        /// Expression of object `time` and params giving the morph parameter.
        t: Expr,
    },
}

impl Drop for Stmt {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        drain_stmt(self, &mut stack);
        while let Some(mut node) = stack.pop() {
            drain_stmt(&mut node, &mut stack);
        }
    }
}

fn drain_stmt(stmt: &mut Stmt, stack: &mut Vec<Stmt>) {
    match stmt {
        Stmt::Loop(body) | Stmt::Spawn(body) => stack.extend(std::mem::take(body)),
        Stmt::Repeat { body, .. } => stack.extend(std::mem::take(body)),
        Stmt::Par(branches) => {
            for b in std::mem::take(branches) {
                stack.extend(b);
            }
        }
        _ => {}
    }
}

/// The GPU point program of a script.
#[derive(Clone, Debug, PartialEq)]
pub struct PointProgram {
    /// Shape program: ISA bytecode following the point I/O contract (ARCHITECTURE section 4.7)
    /// with every literal moved into `pool` by `isa::split_constants`.
    pub code: Vec<u32>,
    /// Constant pool of this script, four f32 words per entry.
    pub pool: Vec<u32>,
    /// `isa::shape_hash` of the program. Scripts that differ only in literals share it and
    /// therefore share one specialized GPU pipeline.
    pub shape_hash: u64,
    /// True when the program reads any `b.*` input, so the kernel must evaluate shape B.
    pub uses_b: bool,
    /// True when the program reads `time` (`r7.y`), so progressive accumulation must treat
    /// advancing object time as a frame change.
    pub reads_time: bool,
    /// Conservative bound on how far `pos` can leave the segment between `a.pos` and `b.pos`,
    /// as a fraction of the object's bounding radius. Used to inflate culling bounds.
    pub bound: f32,
}

/// A fully compiled object script.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledScript {
    /// Declared parameters in declaration order.
    pub params: Vec<ParamDecl>,
    /// Timeline statements; empty when the script has no `timeline` block.
    pub timeline: Vec<Stmt>,
    /// Point program; empty code renders shape A unchanged.
    pub point: PointProgram,
}
