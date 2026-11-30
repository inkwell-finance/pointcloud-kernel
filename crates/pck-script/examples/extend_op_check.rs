//! Worked example for docs/EXTENDING.md section 2: the CPU half of the op check, written for
//! any op in the table. `cargo run -p pck-script --example extend_op_check -- twice_plus_one`
//! compiles a one-line script calling the op on `seed`-derived arguments, runs it on the CPU VM
//! and compares every result lane bit for bit with the op's own `cpu` function.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::isa::{self, ResultKind, OPS};
use pck_script::compile;

type Regs = [[f32; 4]; 32];

/// Argument expressions of up to four operands, all derived from `seed` (register 6).
const ARGS: [&str; 4] = ["seed", "seed.wzyx", "seed.yzwx", "seed.zwxy"];

/// Seed vectors to run: the rubric's E2 input first, then an irregular one.
const SEEDS: [[f32; 4]; 2] = [[-2.0, -0.5, 0.0, 3.0], [0.37, -1.25, 2.5, 0.8]];

/// The point-program source calling `name` and where its lanes land.
fn source(name: &str, result: ResultKind, operands: usize) -> (String, usize) {
    let call = format!("{name}({})", ARGS[..operands].join(", "));
    match result {
        ResultKind::Broadcast | ResultKind::Vec4 => (
            format!("point {{ let r = {call}; pos = r.xyz; alpha = r.w; }}"),
            4,
        ),
        ResultKind::Vec3 => (format!("point {{ pos = {call}; }}"), 3),
        ResultKind::Scalar => (format!("point {{ alpha = {call}; }}"), 1),
        ResultKind::None => panic!("op `{name}` is not callable from scripts"),
    }
}

/// Reads the result lanes back out of the output registers (pos = r0, alpha = r2.w).
fn lanes(out: &Regs, count: usize) -> Vec<f32> {
    match count {
        4 => vec![out[0][0], out[0][1], out[0][2], out[2][3]],
        3 => out[0][..3].to_vec(),
        _ => vec![out[2][3]],
    }
}

fn main() {
    let name = std::env::args().nth(1).unwrap_or_else(|| "add".to_string());
    let Some(op) = isa::op_by_name(&name) else {
        let names: Vec<&str> = OPS.iter().map(|o| o.name).collect();
        panic!("unknown op `{name}`; the table has: {}", names.join(" "));
    };
    let operands = usize::from(op.operands);
    let (src, count) = source(&name, op.result, operands);
    let script = compile(&src).unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"));
    isa::validate_program(&script.point.code).unwrap();

    for seed in SEEDS {
        let mut regs: Regs = [[0.0; 4]; 32];
        regs[6] = seed;
        isa::exec(&script.point.code, &mut regs, &script.point.pool).unwrap();

        let swizzles = [[0, 1, 2, 3], [3, 2, 1, 0], [1, 2, 3, 0], [2, 3, 0, 1]];
        let mut args = [[0.0f32; 4]; 4];
        for (slot, s) in args.iter_mut().zip(swizzles) {
            *slot = s.map(|k| seed[k]);
        }
        let want = (op.cpu)(&args, &[]);

        let got = lanes(&regs, count);
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{name} lane {k} on seed {seed:?}: vm {g} cpu {w}"
            );
        }
        println!("{name}({seed:?}) = {got:?}");
        if name == "twice_plus_one" && seed == SEEDS[0] {
            assert_eq!(got, [-3.0, 0.0, 1.0, 7.0]);
        }
    }
    println!("{name}: script VM matches the table's cpu function ({src})");
}
