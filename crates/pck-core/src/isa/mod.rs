//! Script ISA: one static op table drives the CPU VM, the generated GPU interpreter and the JIT.

pub mod ds;
pub mod noise;
mod opfn;
mod ops;
mod shape;
pub mod trig;
mod wgsl;
mod wgsl_emit;
mod wgsl_ssa;
mod wgsl_strict;

pub use ops::OPS;
pub use shape::{shape_hash, split_constants};
pub use wgsl::{wgsl_helpers, wgsl_jit, wgsl_vm, WGSL_HELPERS};
pub use wgsl_emit::{
    parse_wgsl_staged, wgsl_jit_scalar, wgsl_jit_staged, StagedWgsl, WGSL_JIT_SCALAR_MARKER,
    WGSL_JIT_STAGED_MARKER,
};

/// GPU shader math profile for the ISA helper library.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MathProfile {
    /// Default fast hardware GPU math (`sin`/`cos`, native `dot`/`cross`, fast `rotate`,
    /// lightweight `curl`, no `pck_fp_zero` barriers).
    #[default]
    FastGpu,
    /// Bit-faithful deterministic math (`StrictDeterministic`): Cody-Waite + Payne-Hanek trig,
    /// precomputed DS constants, `pck_fp_zero` barriers, DS `dot`/`cross`/`rotate`, 24-hash `curl`.
    StrictDeterministic,
}

use crate::abi::{VM_MAX_STEPS, VM_REGS};
use crate::error::CoreError;

/// Static description of one op; a new op is one new row in [`OPS`].
pub struct OpInfo {
    /// Mnemonic.
    pub name: &'static str,
    /// Opcode (low byte of the first instruction word).
    pub code: u8,
    /// Register operands, `0..=4` (A, B, C, D).
    pub operands: u8,
    /// Raw immediate words following the register words, `0..=4`.
    pub imm_words: u8,
    /// CPU reference semantics.
    pub cpu: fn(args: &[[f32; 4]; 4], imm: &[u32]) -> [f32; 4],
    /// WGSL expression of type `vec4<f32>` over `A..D`, `I0..I3` (f32) and `U0..U3` (u32).
    pub wgsl: &'static str,
    /// Script-level result type.
    pub result: ResultKind,
    /// When true the `imm_words` immediates are constant-pool slot indices of the executing
    /// object; the interpreters substitute the x word of each slot (a splat constant, as in `ldc`)
    /// before evaluating `cpu`/`wgsl`, so such an op equals `ldc` plus the plain op bit for bit.
    pub pool_imms: bool,
}

/// Script-level type of an op's result, used by the script compiler to expose ops as builtins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultKind {
    /// The widest operand type (per-component math).
    Broadcast,
    /// A scalar (splatted in the register).
    Scalar,
    /// A 3-vector.
    Vec3,
    /// A 4-vector.
    Vec4,
    /// Not callable from scripts.
    None,
}

/// A decoded instruction.
pub struct Instr {
    /// The op.
    pub op: &'static OpInfo,
    /// Destination register.
    pub dst: u8,
    /// Operand registers A..D; entries at or beyond `op.operands` are zero.
    pub regs: [u8; 4],
    /// Immediate words; entries at or beyond `op.imm_words` are zero.
    pub imm: [u32; 4],
}

/// Looks an op up by mnemonic.
pub fn op_by_name(name: &str) -> Option<&'static OpInfo> {
    OPS.iter().find(|o| o.name == name)
}

/// Looks an op up by opcode in O(1) on the dense [`OPS`] table (with linear fallback).
pub fn op_by_code(code: u8) -> Option<&'static OpInfo> {
    OPS.get(usize::from(code))
        .filter(|o| o.code == code)
        .or_else(|| OPS.iter().find(|o| o.code == code))
}

/// True for the op that terminates a program; the interpreters special-case it.
pub fn is_halt(op: &OpInfo) -> bool {
    op.name == "halt"
}

/// True for the op that loads the executing object's constant pool entry `U0`; the interpreters
/// special-case it.
pub fn is_ldc(op: &OpInfo) -> bool {
    op.name == "ldc"
}

/// Number of register words of an instruction (1, or 2 when it has three or more operands).
pub fn reg_words(op: &OpInfo) -> usize {
    if op.operands >= 3 {
        2
    } else {
        1
    }
}

/// Appends the encoding of one instruction to `out`. Missing operands or immediates encode as zero.
pub fn encode(op: &OpInfo, dst: u8, regs: &[u8], imm: &[u32], out: &mut Vec<u32>) {
    let mut r = [0u8; 4];
    for (slot, v) in r.iter_mut().zip(regs).take(usize::from(op.operands)) {
        *slot = *v;
    }
    out.push(
        u32::from(op.code)
            | (u32::from(dst) << 8)
            | (u32::from(r[0]) << 16)
            | (u32::from(r[1]) << 24),
    );
    if op.operands >= 3 {
        out.push(u32::from(r[2]) | (u32::from(r[3]) << 8));
    }
    for k in 0..usize::from(op.imm_words) {
        out.push(imm.get(k).copied().unwrap_or(0));
    }
}

fn err(pc: usize, msg: &str) -> CoreError {
    CoreError::InvalidProgram(format!("pc {pc}: {msg}"))
}

/// Decodes the instruction at `pc`, returning it and the next pc.
pub fn decode(words: &[u32], pc: usize) -> Result<(Instr, usize), CoreError> {
    let w0 = *words
        .get(pc)
        .ok_or_else(|| err(pc, "past end of program"))?;
    let code = (w0 & 0xff) as u8;
    let op = op_by_code(code).ok_or_else(|| err(pc, &format!("unknown opcode {code}")))?;
    let dst = ((w0 >> 8) & 0xff) as u8;
    let mut regs = [((w0 >> 16) & 0xff) as u8, ((w0 >> 24) & 0xff) as u8, 0, 0];
    let mut len = 1;
    if op.operands >= 3 {
        let w1 = *words
            .get(pc + 1)
            .ok_or_else(|| err(pc, "truncated instruction"))?;
        regs[2] = (w1 & 0xff) as u8;
        regs[3] = ((w1 >> 8) & 0xff) as u8;
        len = 2;
    }
    let mut imm = [0u32; 4];
    for (k, slot) in imm.iter_mut().take(usize::from(op.imm_words)).enumerate() {
        *slot = *words
            .get(pc + len + k)
            .ok_or_else(|| err(pc, "truncated instruction"))?;
    }
    for (k, r) in regs.iter_mut().enumerate() {
        if k >= usize::from(op.operands) {
            *r = 0;
        } else if u32::from(*r) >= VM_REGS {
            return Err(err(pc, &format!("register {r} out of range")));
        }
    }
    if u32::from(dst) >= VM_REGS {
        return Err(err(pc, &format!("destination register {dst} out of range")));
    }
    Ok((
        Instr { op, dst, regs, imm },
        pc + len + usize::from(op.imm_words),
    ))
}

/// Checks opcodes, register indices, truncation and the `VM_MAX_STEPS` instruction limit.
pub fn validate_program(words: &[u32]) -> Result<(), CoreError> {
    let (mut pc, mut count) = (0usize, 0u32);
    while pc < words.len() {
        count += 1;
        if count > VM_MAX_STEPS {
            return Err(err(pc, &format!("more than {VM_MAX_STEPS} instructions")));
        }
        pc = decode(words, pc)?.1;
    }
    Ok(())
}

fn reg(regs: &[[f32; 4]; 32], i: u8) -> [f32; 4] {
    regs.get(usize::from(i)).copied().unwrap_or([0.0; 4])
}

/// CPU reference VM: runs until the end of `words` or a halt. `pool` is the executing object's
/// constant pool (four f32 words per `ldc` entry).
pub fn exec(words: &[u32], regs: &mut [[f32; 4]; 32], pool: &[u32]) -> Result<(), CoreError> {
    let (mut pc, mut steps) = (0usize, 0u32);
    while pc < words.len() {
        steps += 1;
        if steps > VM_MAX_STEPS {
            return Err(err(pc, &format!("more than {VM_MAX_STEPS} instructions")));
        }
        let (ins, next) = decode(words, pc)?;
        if is_halt(ins.op) {
            return Ok(());
        }
        if is_ldc(ins.op) {
            let base = (ins.imm[0] as usize).saturating_mul(4);
            let entry = base
                .checked_add(4)
                .and_then(|end| pool.get(base..end))
                .ok_or_else(|| {
                    err(
                        pc,
                        &format!("ldc index {} outside constant pool", ins.imm[0]),
                    )
                })?;
            if let Some(slot) = regs.get_mut(usize::from(ins.dst)) {
                *slot = [0, 1, 2, 3].map(|k| f32::from_bits(entry[k]));
            }
            pc = next;
            continue;
        }
        let mut args = [[0.0f32; 4]; 4];
        for (slot, &i) in args
            .iter_mut()
            .zip(&ins.regs)
            .take(usize::from(ins.op.operands))
        {
            *slot = reg(regs, i);
        }
        let mut resolved = [0u32; 4];
        let n = usize::from(ins.op.imm_words);
        if ins.op.pool_imms {
            for (k, slot) in ins.imm.iter().take(n).enumerate() {
                let base = (*slot as usize).saturating_mul(4);
                let x = pool.get(base..base.saturating_add(4)).map(|e| e[0]);
                resolved[k] = x.ok_or_else(|| {
                    err(pc, &format!("constant slot {slot} outside constant pool"))
                })?;
            }
        } else {
            resolved[..n].copy_from_slice(&ins.imm[..n]);
        }
        let out = (ins.op.cpu)(&args, &resolved[..n]);
        if let Some(slot) = regs.get_mut(usize::from(ins.dst)) {
            *slot = out;
        }
        pc = next;
    }
    Ok(())
}
