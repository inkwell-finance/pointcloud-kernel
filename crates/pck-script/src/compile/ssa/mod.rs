//! Typed SSA IR for straight-line point programs and host timeline expressions.
//!
//! AST lowering emits an immutable sequence of typed SSA nodes with frequency stages
//! (`Const` < `ObjectFrame` < `Leaf` < `Sample`), tracking pre-fold raw op counts so
//! constant folding cannot bypass `VM_MAX_STEPS`. Optimization ([`opt`]) and linear-scan
//! register allocation ([`regalloc`]) operate directly on [`SsaFunc`].

pub(in crate::compile) mod opt;
pub(in crate::compile) mod regalloc;
mod schedule;

use pck_core::abi::VM_MAX_STEPS;
use pck_core::isa::{self, OpInfo};
use pck_core::CoreError;

use crate::error::ScriptError;
use crate::ir::Ty;

/// Index of a node inside [`SsaFunc::nodes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::compile) struct ValueId(pub u32);

impl ValueId {
    /// Converts this id to a slice index.
    #[inline]
    pub(in crate::compile) fn idx(self) -> usize {
        self.0 as usize
    }
}

/// Evaluation frequency of an SSA node, ordered from least to most frequent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(in crate::compile) enum Stage {
    /// Compile-time constant.
    Const = 0,
    /// Constant across all samples of one object in one frame (`t`, `time`, `param`).
    ObjectFrame = 1,
    /// Constant across one atom/leaf (`u_atom`).
    Leaf = 2,
    /// Varies per sample (`a.*`, `b.*`, `seed`, `u_point`, `size`).
    Sample = 3,
}

/// Entry-register input of a point program or host expression (ARCHITECTURE section 4.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::compile) enum InputId {
    /// `a.pos` (`r0.xyz`).
    APos,
    /// `a.normal` (`r1.xyz`).
    ANormal,
    /// `a.color` (`r2.xyz`).
    AColor,
    /// `a.alpha` (`r2.w`).
    AAlpha,
    /// `b.pos` (`r3.xyz`).
    BPos,
    /// `b.normal` (`r4.xyz`).
    BNormal,
    /// `b.color` (`r5.xyz`).
    BColor,
    /// `b.alpha` (`r5.w`).
    BAlpha,
    /// `seed` (`r6.xyzw`).
    Seed,
    /// `t` (`r7.x`).
    T,
    /// `time` (`r7.y`).
    Time,
    /// `u_atom` (`r7.z`).
    UAtom,
    /// `u_point` (`r7.w`).
    UPoint,
    /// `size` (`r0.w`).
    Size,
    /// Script parameter `i` (`r8 + i`, `0..8`).
    Param(u8),
}

impl InputId {
    /// Looks up a built-in point/host input by namespace (`""`, `"a"`, `"b"`) and field name.
    pub(in crate::compile) fn lookup(ns: &str, name: &str) -> Option<Self> {
        match (ns, name) {
            ("a", "pos") => Some(Self::APos),
            ("a", "normal") => Some(Self::ANormal),
            ("a", "color") => Some(Self::AColor),
            ("a", "alpha") => Some(Self::AAlpha),
            ("b", "pos") => Some(Self::BPos),
            ("b", "normal") => Some(Self::BNormal),
            ("b", "color") => Some(Self::BColor),
            ("b", "alpha") => Some(Self::BAlpha),
            ("", "seed") => Some(Self::Seed),
            ("", "t") => Some(Self::T),
            ("", "time") => Some(Self::Time),
            ("", "u_atom") => Some(Self::UAtom),
            ("", "u_point") => Some(Self::UPoint),
            ("", "size") => Some(Self::Size),
            _ => None,
        }
    }

    /// Entry register `r0..r15` holding this input.
    pub(in crate::compile) const fn entry_reg(self) -> u8 {
        match self {
            Self::APos | Self::Size => 0,
            Self::ANormal => 1,
            Self::AColor | Self::AAlpha => 2,
            Self::BPos => 3,
            Self::BNormal => 4,
            Self::BColor | Self::BAlpha => 5,
            Self::Seed => 6,
            Self::T | Self::Time | Self::UAtom | Self::UPoint => 7,
            Self::Param(i) => 8 + i,
        }
    }

    /// Lane index for inputs packed into a single lane of an entry register, or `None` when the
    /// input occupies its entry register directly.
    pub(in crate::compile) const fn entry_lane(self) -> Option<u8> {
        match self {
            Self::T => Some(0),
            Self::Time => Some(1),
            Self::UAtom => Some(2),
            Self::AAlpha | Self::BAlpha | Self::UPoint | Self::Size => Some(3),
            Self::APos
            | Self::ANormal
            | Self::AColor
            | Self::BPos
            | Self::BNormal
            | Self::BColor
            | Self::Seed
            | Self::Param(_) => None,
        }
    }

    /// Evaluation frequency stage of this input.
    pub(in crate::compile) const fn stage(self) -> Stage {
        match self {
            Self::T | Self::Time | Self::Param(_) => Stage::ObjectFrame,
            Self::UAtom => Stage::Leaf,
            Self::APos
            | Self::ANormal
            | Self::AColor
            | Self::AAlpha
            | Self::BPos
            | Self::BNormal
            | Self::BColor
            | Self::BAlpha
            | Self::Seed
            | Self::UPoint
            | Self::Size => Stage::Sample,
        }
    }

    /// Default script type of a built-in input (params supply their declared type separately).
    pub(in crate::compile) const fn default_ty(self) -> Ty {
        match self {
            Self::APos
            | Self::ANormal
            | Self::AColor
            | Self::BPos
            | Self::BNormal
            | Self::BColor => Ty::Vec3,
            Self::Seed => Ty::Vec4,
            Self::AAlpha
            | Self::BAlpha
            | Self::T
            | Self::Time
            | Self::UAtom
            | Self::UPoint
            | Self::Size
            | Self::Param(_) => Ty::Scalar,
        }
    }

    /// For packed lane-3 inputs sharing a full vector input register, returns that full input and
    /// its lane index.
    pub(in crate::compile) const fn full_parent(self) -> Option<(Self, u8)> {
        match self {
            Self::Size => Some((Self::APos, 3)),
            Self::AAlpha => Some((Self::AColor, 3)),
            Self::BAlpha => Some((Self::BColor, 3)),
            _ => None,
        }
    }
}

/// Operation computed by an [`SsaNode`].
#[derive(Clone, Copy)]
pub(in crate::compile) enum SsaOp {
    /// Compile-time constant; when `is_scalar` is true, all four lanes equal `val[0]` (`const1`).
    Const { val: [f32; 4], is_scalar: bool },
    /// Point or host entry register (direct or lane-splatted).
    Input(InputId),
    /// ISA instruction over `args[..nargs]` and an optional single immediate word (`swizzle` mask).
    Isa {
        op: &'static OpInfo,
        args: [ValueId; 4],
        nargs: u8,
        imm: u32,
    },
}

/// One typed SSA node.
#[derive(Clone, Copy)]
pub(in crate::compile) struct SsaNode {
    /// Operation.
    pub op: SsaOp,
    /// Value type.
    pub ty: Ty,
    /// Frequency stage (always `>=` every operand's stage).
    pub stage: Stage,
}

/// Final SSA outputs of a `point` block after default-morph filling.
#[derive(Clone, Copy, Debug)]
pub(in crate::compile) struct PointOutputs {
    /// `pos` (`r0.xyz`).
    pub pos: ValueId,
    /// `size` (`r0.w`).
    pub size: ValueId,
    /// `normal` (`r1.xyz`, or all of `r1` when assigned explicitly).
    pub normal: ValueId,
    /// True when `normal` came from the built-in default morph and must preserve `r1.w`.
    pub normal_preserve_w: bool,
    /// `color` (`r2.xyz`).
    pub color: ValueId,
    /// `alpha` (`r2.w`).
    pub alpha: ValueId,
}

/// Straight-line typed SSA function.
#[derive(Clone, Default)]
pub(in crate::compile) struct SsaFunc {
    /// Nodes in topological order (`args[k] < id`).
    pub nodes: Vec<SsaNode>,
    /// Pre-fold count of emitted ISA ops, checked against `VM_MAX_STEPS` during lowering.
    pub raw_ops: u32,
}

impl SsaFunc {
    /// Creates an empty SSA function.
    pub(in crate::compile) fn new() -> Self {
        Self::default()
    }

    /// Safe lookup by [`ValueId`].
    #[inline]
    pub(in crate::compile) fn node(&self, id: ValueId) -> Option<&SsaNode> {
        self.nodes.get(id.idx())
    }

    fn push_node(&mut self, node: SsaNode) -> Result<ValueId, ScriptError> {
        let idx = u32::try_from(self.nodes.len())
            .map_err(|_| ScriptError::Limit("SSA node count overflow".to_string()))?;
        self.nodes.push(node);
        Ok(ValueId(idx))
    }

    /// Appends a constant node.
    pub(in crate::compile) fn push_const(
        &mut self,
        val: [f32; 4],
        is_scalar: bool,
        ty: Ty,
    ) -> Result<ValueId, ScriptError> {
        self.push_node(SsaNode {
            op: SsaOp::Const { val, is_scalar },
            ty,
            stage: Stage::Const,
        })
    }

    /// Appends a splatted scalar constant node.
    pub(in crate::compile) fn push_const_scalar(
        &mut self,
        value: f32,
    ) -> Result<ValueId, ScriptError> {
        self.push_const([value; 4], true, Ty::Scalar)
    }

    /// Appends an entry-register input node.
    pub(in crate::compile) fn push_input(
        &mut self,
        id: InputId,
        ty: Ty,
    ) -> Result<ValueId, ScriptError> {
        self.push_node(SsaNode {
            op: SsaOp::Input(id),
            ty,
            stage: id.stage(),
        })
    }

    /// Appends an ISA op during AST lowering, enforcing the pre-fold `VM_MAX_STEPS` cap.
    pub(in crate::compile) fn push_isa(
        &mut self,
        op: &'static OpInfo,
        args: &[ValueId],
        imm: u32,
        ty: Ty,
    ) -> Result<ValueId, ScriptError> {
        let next_raw = self.raw_ops.saturating_add(1);
        if next_raw > VM_MAX_STEPS {
            return Err(ScriptError::Limit(format!(
                "program exceeds {VM_MAX_STEPS} instructions"
            )));
        }
        self.raw_ops = next_raw;
        self.push_isa_unchecked(op, args, imm, ty)
    }

    /// Appends an ISA op without modifying [`Self::raw_ops`] (used by optimizer rewrites).
    pub(in crate::compile) fn push_isa_unchecked(
        &mut self,
        op: &'static OpInfo,
        args: &[ValueId],
        imm: u32,
        ty: Ty,
    ) -> Result<ValueId, ScriptError> {
        let mut packed = [ValueId(0); 4];
        let mut stage = Stage::Const;
        for (slot, &arg) in packed.iter_mut().zip(args.iter()).take(4) {
            *slot = arg;
            if let Some(n) = self.node(arg) {
                stage = stage.max(n.stage);
            }
        }
        let nargs = u8::try_from(args.len().min(4))
            .map_err(|_| ScriptError::Limit("operand count overflow".to_string()))?;
        self.push_node(SsaNode {
            op: SsaOp::Isa {
                op,
                args: packed,
                nargs,
                imm: if op.imm_words > 0 { imm } else { 0 },
            },
            ty,
            stage,
        })
    }
}

/// Looks up a structural ISA op by name, returning a [`ScriptError::Core`] if absent.
pub(in crate::compile) fn op_by_name(name: &str) -> Result<&'static OpInfo, ScriptError> {
    isa::op_by_name(name).ok_or_else(|| {
        ScriptError::Core(CoreError::InvalidProgram(format!(
            "op table has no `{name}`"
        )))
    })
}
