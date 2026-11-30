//! Program shape: a script with its literal constants moved into a per-object pool.
//! Scripts that differ only in constants share one shape, hence one specialized pipeline.
//!
//! A scalar literal (`const1`) that is read by exactly one `mul`, `add`, `sub` or `clamp` (both
//! bounds) is folded into the matching constant-pool form (`mulk`, `addk`, `subk`, `rsubk`,
//! `clampk`) so the interpreter skips the separate `ldc` dispatch. The arithmetic is the same
//! expression as before (IEEE `+` and `*` are commutative), so results are bit-identical.

use super::{decode, encode, is_halt, op_by_name, validate_program, Instr, OpInfo};
use crate::error::CoreError;

/// Registers read after the program (the point output contract: position, normal, colour).
const OUTPUT_REGS: u8 = 3;

fn find(name: &str) -> Result<&'static OpInfo, CoreError> {
    op_by_name(name).ok_or_else(|| CoreError::InvalidProgram(format!("op table has no {name}")))
}

/// Index of the only instruction that reads the value `steps[i]` writes into its destination,
/// or `None` when there is no reader, more than one, a reader that reads it twice, or the value
/// is still live after the program (an output register that is never overwritten).
fn sole_reader(steps: &[Instr], i: usize) -> Option<usize> {
    let d = steps[i].dst;
    let mut reader = None;
    for (j, s) in steps.iter().enumerate().skip(i + 1) {
        if is_halt(s.op) {
            break;
        }
        let reads = s.regs[..usize::from(s.op.operands)]
            .iter()
            .filter(|&&r| r == d)
            .count();
        if reads > 0 {
            if reader.is_some() || reads > 1 {
                return None;
            }
            reader = Some(j);
        }
        if s.dst == d {
            return reader;
        }
    }
    if d < OUTPUT_REGS {
        return None;
    }
    reader
}

/// How a reader is rewritten: the k-form op, the remaining register operand and the constants
/// (indices of the `const1` steps) whose pool slots become its immediates.
struct Fold {
    kop: &'static str,
    a: u8,
    consts: [Option<usize>; 2],
}

/// Splits `words` into `(shape program, constant pool)`: every `const1`/`const4` becomes an `ldc`
/// of a fresh pool entry (identical four-word entries are shared; `const1` is stored splatted),
/// except scalar literals folded into the constant-pool arithmetic forms (see the module docs).
pub fn split_constants(words: &[u32]) -> Result<(Vec<u32>, Vec<u32>), CoreError> {
    validate_program(words)?;
    let ldc = find("ldc")?;
    let mut steps: Vec<Instr> = Vec::new();
    let mut pc = 0;
    while pc < words.len() {
        let (ins, next) = decode(words, pc)?;
        pc = next;
        let halt = is_halt(ins.op);
        steps.push(ins);
        if halt {
            break;
        }
    }
    let n = steps.len();
    let mut folds: Vec<Option<Fold>> = (0..n).map(|_| None).collect();
    let mut folded = vec![false; n];
    let mut clamp_bounds: Vec<[Option<usize>; 2]> = vec![[None; 2]; n];
    for i in 0..n {
        if steps[i].op.name != "const1" {
            continue;
        }
        let Some(j) = sole_reader(&steps, i) else {
            continue;
        };
        let d = steps[i].dst;
        let r = steps[j].regs;
        match steps[j].op.name {
            "mul" | "add" if folds[j].is_none() => {
                let (kop, other) = (
                    if steps[j].op.name == "mul" {
                        "mulk"
                    } else {
                        "addk"
                    },
                    if r[0] == d { r[1] } else { r[0] },
                );
                folds[j] = Some(Fold {
                    kop,
                    a: other,
                    consts: [Some(i), None],
                });
            }
            "sub" if folds[j].is_none() => {
                let (kop, other) = if r[1] == d {
                    ("subk", r[0])
                } else {
                    ("rsubk", r[1])
                };
                folds[j] = Some(Fold {
                    kop,
                    a: other,
                    consts: [Some(i), None],
                });
            }
            "clamp" if r[0] != d => {
                clamp_bounds[j][usize::from(r[1] != d)] = Some(i);
            }
            _ => {}
        }
    }
    for (j, bounds) in clamp_bounds.iter().enumerate() {
        if let [Some(lo), Some(hi)] = *bounds {
            folds[j] = Some(Fold {
                kop: "clampk",
                a: steps[j].regs[0],
                consts: [Some(lo), Some(hi)],
            });
        }
    }
    for fold in folds.iter().flatten() {
        for c in fold.consts.iter().flatten() {
            folded[*c] = true;
        }
    }
    let mut shape = Vec::with_capacity(words.len());
    let mut pool: Vec<u32> = Vec::new();
    let mut slot_of = vec![0u32; n];
    for (k, ins) in steps.iter().enumerate() {
        let entry = match ins.op.name {
            "const1" => Some([ins.imm[0]; 4]),
            "const4" => Some(ins.imm),
            _ => None,
        };
        if let Some(entry) = entry {
            let index = match pool.chunks_exact(4).position(|c| c == entry) {
                Some(i) => i,
                None => {
                    pool.extend_from_slice(&entry);
                    pool.len() / 4 - 1
                }
            };
            slot_of[k] = index as u32;
            if !folded[k] {
                encode(ldc, ins.dst, &[], &[index as u32], &mut shape);
            }
        } else if let Some(fold) = &folds[k] {
            let slots: Vec<u32> = fold.consts.iter().flatten().map(|c| slot_of[*c]).collect();
            encode(find(fold.kop)?, ins.dst, &[fold.a], &slots, &mut shape);
        } else {
            encode(ins.op, ins.dst, &ins.regs, &ins.imm, &mut shape);
        }
    }
    Ok((shape, pool))
}

/// FNV-1a 64 over the little-endian bytes of the shape program of `words`; 0 when `words` is
/// invalid.
pub fn shape_hash(words: &[u32]) -> u64 {
    let Ok((shape, _)) = split_constants(words) else {
        return 0;
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in shape.iter().flat_map(|w| w.to_le_bytes()) {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::isa::{exec, op_by_name};

    fn asm(items: &[(&str, u8, &[u8], &[u32])]) -> Vec<u32> {
        let mut out = Vec::new();
        for (name, dst, regs, imm) in items {
            encode(op_by_name(name).unwrap(), *dst, regs, imm, &mut out);
        }
        out
    }

    fn count(words: &[u32]) -> usize {
        let (mut pc, mut n) = (0, 0);
        while pc < words.len() {
            pc = decode(words, pc).unwrap().1;
            n += 1;
        }
        n
    }

    fn k(x: f32) -> [u32; 1] {
        [x.to_bits()]
    }

    /// A program shaped like the benchmark's point program: scalar literals feeding `mul`, `sub`,
    /// `clamp`, `add`, a literal with two readers, a literal left live in an output register.
    fn sample() -> Vec<u32> {
        asm(&[
            ("const1", 16, &[], &k(1.55)),
            ("mul", 17, &[8, 16], &[]),
            ("const1", 18, &[], &k(0.55)),
            ("sub", 19, &[17, 18], &[]),
            ("const1", 20, &[], &k(1.0)),
            ("sub", 21, &[20, 19], &[]),
            ("const1", 22, &[], &k(0.0)),
            ("const1", 23, &[], &k(1.0)),
            ("clamp", 24, &[21, 22, 23], &[]),
            ("const1", 25, &[], &k(6.0)),
            ("mul", 26, &[25, 24], &[]),
            ("const1", 27, &[], &k(0.1)),
            ("add", 28, &[27, 26], &[]),
            ("const1", 29, &[], &k(3.5)),
            ("mul", 30, &[29, 28], &[]),
            ("add", 31, &[29, 30], &[]),
            ("const1", 1, &[], &k(2.0)),
            ("mov", 0, &[31], &[]),
            ("xyz_w", 2, &[28, 9], &[]),
        ])
    }

    #[test]
    fn folding_removes_the_ldc_dispatches() {
        let words = sample();
        let (shape, pool) = split_constants(&words).unwrap();
        // 19 instructions; 7 scalar literals fold (1.55, 0.55, 1.0 left of sub, clamp bounds 0 and 1,
        // 6.0, 0.1); 3.5 has two readers and the literal in r1 is live-out, so two `ldc` remain.
        assert_eq!(count(&words), 19);
        assert_eq!(count(&shape), 19 - 7);
        let ldc = (0..shape.len())
            .scan(0, |pc, _| {
                if *pc >= shape.len() {
                    return None;
                }
                let (ins, next) = decode(&shape, *pc).unwrap();
                *pc = next;
                Some(ins.op.name)
            })
            .filter(|n| *n == "ldc")
            .count();
        assert_eq!(ldc, 2);
        assert!(!pool.is_empty());
    }

    #[test]
    fn folded_and_unfolded_programs_are_bitwise_identical() {
        let words = sample();
        let (shape, pool) = split_constants(&words).unwrap();
        for seed in 0..3000u32 {
            let mut a = [[0.0f32; 4]; 32];
            for (i, r) in a.iter_mut().enumerate() {
                let h = crate::hash::pcg3d([seed, i as u32, 5]);
                *r =
                    [0, 1, 2, 3].map(|l| (crate::hash::unit_f32(h[l % 3] ^ l as u32) - 0.5) * 40.0);
            }
            let mut b = a;
            exec(&words, &mut a, &[]).unwrap();
            exec(&shape, &mut b, &pool).unwrap();
            for r in 0..3 {
                assert_eq!(
                    a[r].map(f32::to_bits),
                    b[r].map(f32::to_bits),
                    "seed {seed} r{r}"
                );
            }
        }
    }

    #[test]
    fn scripts_differing_only_in_literals_share_a_folded_shape() {
        let a = asm(&[("const1", 16, &[], &k(2.0)), ("mul", 0, &[0, 16], &[])]);
        let b = asm(&[("const1", 16, &[], &k(9.0)), ("mul", 0, &[0, 16], &[])]);
        assert_eq!(shape_hash(&a), shape_hash(&b));
        let (shape, _) = split_constants(&a).unwrap();
        assert_eq!(count(&shape), 1);
    }
}
