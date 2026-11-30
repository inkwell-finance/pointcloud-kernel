# Extending pointcloud-kernel

Every extension below is a worked case with a companion example that compiles and runs. Paths are
relative to the repository root. Nothing here edits a kernel shader, a compiler, or a dispatch
`match`.

| Extension | Production change | Companion example |
|---|---|---|
| File format (E1) | one new file + `pub mod` line + one registration line, or no pck-io edit at all | `crates/pck-io/examples/extend_importer.rs` |
| Script op (E2) | one row in `OPS` | `crates/pck-script/examples/extend_op_check.rs` |
| Generator (E3a) | one `Generator` impl + one `register_generator` call | `crates/pck-io/examples/extend_generator.rs` |
| Post pass (E3b) | one WGSL function + one `insert_after` call | `crates/pck-gpu/examples/extend_post_pass.rs` |

## 1. Add a file format (E1: `p9x`)

Format: magic `P9X1`, little-endian `u32` point count, then `count` packed records of three
little-endian `f32` (x, y, z) and three `u8` (r, g, b). Total size is exactly `8 + 15 * count`.

### 1.1 In-tree: one new file, two one-line edits

New file `crates/pck-io/src/formats/p9x.rs` (complete):

```rust
//! P9X importer: magic `P9X1`, a little-endian `u32` point count, then `count` records of
//! three little-endian `f32` (x, y, z) and three `u8` (r, g, b), packed without padding.

use crate::util::{self, parse_error};
use pck_core::asset::{PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use std::path::Path;

const FORMAT: &str = "p9x";
const MAGIC: &[u8] = b"P9X1";
const HEADER_LEN: usize = 8;
const RECORD_LEN: usize = 15;

/// Reader for `.p9x` point clouds.
pub struct P9xImporter;

impl Importer for P9xImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["p9x"]
    }

    fn sniff(&self, head: &[u8]) -> bool {
        head.starts_with(MAGIC)
    }

    fn import(&self, path: &Path, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        parse(&util::read_file(path)?, opts)
    }
}

fn f32_at(rec: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([rec[at], rec[at + 1], rec[at + 2], rec[at + 3]])
}

fn parse(data: &[u8], opts: &ImportOptions) -> Result<SceneAsset, IoError> {
    if !data.starts_with(MAGIC) {
        return Err(parse_error(FORMAT, 0, "missing P9X1 magic"));
    }
    let count_bytes: [u8; 4] = data
        .get(4..HEADER_LEN)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| parse_error(FORMAT, 4, "truncated header: no point count"))?;
    let count = u32::from_le_bytes(count_bytes) as usize;
    let expected = count
        .checked_mul(RECORD_LEN)
        .and_then(|n| n.checked_add(HEADER_LEN))
        .ok_or_else(|| parse_error(FORMAT, 4, format!("point count {count} overflows")))?;
    if data.len() != expected {
        return Err(parse_error(
            FORMAT,
            4,
            format!(
                "count {count} needs {expected} bytes, file has {}",
                data.len()
            ),
        ));
    }
    let mut positions = Vec::with_capacity(count);
    let mut colors = Vec::with_capacity(count);
    for rec in data[HEADER_LEN..].chunks_exact(RECORD_LEN) {
        positions.push([f32_at(rec, 0), f32_at(rec, 4), f32_at(rec, 8)]);
        colors.push([rec[12], rec[13], rec[14], 255]);
    }
    let stride = util::point_stride(count, opts.max_points);
    Ok(SceneAsset {
        points: vec![PointData {
            name: FORMAT.to_string(),
            positions: util::thin(&positions, stride),
            colors: Some(util::thin(&colors, stride)),
            ..PointData::default()
        }],
        source_format: FORMAT.to_string(),
        ..SceneAsset::default()
    })
}
```

Edit 1: add one line to `crates/pck-io/src/formats/mod.rs`, in alphabetical position after
`pub mod off;`:

```rust
pub mod p9x;
```

Edit 2: add one line to `Registry::with_defaults()` in `crates/pck-io/src/registry.rs`, as the last
importer registration (after the `PcdImporter` line, before the first `register_exporter`):

```rust
        r.register_importer(Box::new(crate::formats::p9x::P9xImporter));
```

That is the complete production diff: one new file, one module declaration, one registration call.
`Registry::import(path, &ImportOptions::default())` now loads `.p9x` files, validates the result
(`SceneAsset::validate`, so a non-finite coordinate is `IoError::Invalid`) and returns
`IoError::Parse { format: "p9x", offset: 4, .. }` for a count that disagrees with the file size.

### 1.2 Sniffing beats a wrong extension

`Registry::import` reads the first 512 bytes and asks every importer's `sniff`, last registered
first; only when none accepts does it fall back to the file extension (`importer_for` in
`registry.rs`). A `P9X1` file named `cloud.obj` or `cloud.bin` therefore loads through
`P9xImporter`, because the magic matches before the extension is consulted. Registering last also
makes the new importer win over any earlier importer whose `sniff` is loose. Write `sniff` as a
strict magic check and never inspect the extension in it.

### 1.3 Out of tree: no pck-io edit

An application registers the same type on its own `Registry`:

```rust
let mut registry = pck_io::Registry::with_defaults();
registry.register_importer(Box::new(P9xImporter));
let asset = registry.import(std::path::Path::new("cloud.bin"), &pck_io::ImportOptions::default())?;
```

`crates/pck-io/examples/extend_importer.rs` is this case in full: it contains the importer above
(with `pck_io::util` in place of `crate::util`), writes 1000 points to disk, and asserts that

- the default registry rejects `.p9x` with `IoError::Unsupported`,
- after `register_importer` the file loads by extension and also as `cloud.obj` (sniffing),
  with every position and colour equal to what was written and `max_points = 100` thinning to 100,
- a header count of `F + 5` over an `F`-point payload and a 6-byte file both give
  `IoError::Parse { format: "p9x", .. }`.

```
cargo run -p pck-io --example extend_importer
```

## 2. Add a script op (E2: `twice_plus_one(A) = 2A + 1`)

`OPS` in `crates/pck-core/src/isa/ops.rs` is the only definition of an op. The last row is `clampk`
at opcode 48 (after `ldc` at 42, `xyz_w` at 43, and the constant-pool forms at 44..=48), so the next free opcode is 49. Append exactly this row after the `clampk` row, before
the closing `];` (the helpers `row`, `m1` and `RB = ResultKind::Broadcast` already exist in that
file):

```rust
    row("twice_plus_one", 49, 1, 0, |a, _| m1(&a[0], |x| 2.0 * x + 1.0), "2.0 * A + 1.0", RB),
```

Arguments of `row(name, code, operands, imm_words, cpu, wgsl, result)`:
`operands = 1` (register A), `imm_words = 0`, `cpu` maps every lane of A, `wgsl` is a `vec4<f32>`
expression over `A..D`, `I0..I3`, `U0..U3`, and `ResultKind::Broadcast` means the script result
has the widest operand type with per-lane math.

### 2.1 Why nothing else changes

Every consumer iterates the table instead of switching on opcodes:

- CPU VM: `isa::exec` decodes with `op_by_code` and calls `op.cpu`.
- GPU interpreter: `isa::wgsl_vm()` generates its `switch` from every `OPS` row's `code` and `wgsl`.
- JIT: `isa::wgsl_jit(words)` splices the same `wgsl` strings into the specialised body.
- Script compiler: `call_op` in `crates/pck-script/src/compile/cg/calls.rs` resolves a call name with
  `isa::op_by_name`, checks `operands`, and takes the type from `result`.
- Tests: `crates/pck-core/tests/isa.rs` derives its checks from `OPS.len()`.

The production diff is that one row. There is no CPU switch, GPU switch, JIT table or compiler
edit to make.

### 2.2 A script that calls it

```
point {
  let r = twice_plus_one(seed);
  pos = r.xyz;
  alpha = r.w;
}
```

`seed` is register 6 (a vec4). With `seed = [-2, -0.5, 0, 3]` the result lanes are
`[-3, 0, 1, 7]`.

### 2.3 Three ways to check it

1. CPU VM (`isa::exec`), minimal form of `extend_op_check.rs`:

   ```rust
   use pck_core::isa;
   use pck_script::compile;

   let script = compile("point { let r = twice_plus_one(seed); pos = r.xyz; alpha = r.w; }")?;
   let mut regs = [[0.0f32; 4]; 32];
   regs[6] = [-2.0, -0.5, 0.0, 3.0];
   isa::exec(&script.point.code, &mut regs, &script.point.pool)?;
   assert_eq!([regs[0][0], regs[0][1], regs[0][2], regs[2][3]], [-3.0, 0.0, 1.0, 7.0]);
   ```

   The generic version takes any op name (default `add`), builds the call with as many
   `seed`-derived arguments as the op has operands, executes it on the CPU VM and compares every
   lane bit for bit with the op's own `cpu` function on two seeds, one of them `[-2, -0.5, 0, 3]`.
   For this op it also asserts `[-3, 0, 1, 7]`:

   ```
   cargo run -p pck-script --example extend_op_check -- twice_plus_one
   cargo run -p pck-script --example extend_op_check -- add
   ```

   An unknown name panics and lists every op in the table.

2. GPU VM (generic interpreter): `Probe::new(&ctx, &scene, &ShaderComposer::new())?` evaluates
   `(object, leaf, j)` queries through the generated interpreter.
3. GPU JIT (specialised): `Probe::with_program(&ctx, &scene, &composer, &isa::wgsl_jit(&words)?)?`
   replaces the `POINT_PROGRAM` slot with the program-specific body.

Paths 2 and 3 are already exercised for every row by one test; adding the row adds a case:

```
cargo test -p pck-gpu --test conformance_isa every_isa_op_matches_cpu_in_vm_and_jit
```

For each op it encodes `op r16 <- r8..; mov r0 <- r16; mov r2 <- r16`, feeds sixteen operand sets
through `params` (`p0..p3` are registers 8..11), runs them through `Probe::new` and through
`Probe::with_program`, and asserts both equal `(op.cpu)(set, imm)`. Together with step 1, which pins
`(op.cpu)` to `[-3, 0, 1, 7]` for `[-2, -0.5, 0, 3]`, the VM and JIT results follow.
To pin the exact vector on the GPU, add `[-2.0, -0.5, 0.0, 3.0]` replicated into the four lanes of
operand A as one more set in `op_inputs` of that test file.
To check that other ops are unchanged, run `cargo test -p pck-core --test isa` and
`cargo test -p pck-script --test compile` (the latter runs every callable op against its `cpu`).

## 3. Add a procedural generator (E3a: seeded triangular prism)

A generator is one `Generator` impl plus one registration call. No central name dispatch exists.

```rust
pub trait Generator: Send + Sync {
    fn name(&self) -> &'static str;      // the <name> in proc:<name>?key=value&...
    fn describe(&self) -> &'static str;  // one line listing parameters and defaults
    fn generate(&self, params: &Params) -> Result<SceneAsset, IoError>; // deterministic in params
}
```

`Params` offers `f32`, `u32`, `bool`, `color`, `seed()` (default 17), `has`, `raw` and
`unknown_keys`. `pck_io::procedural::Rng::new(seed)` is the deterministic stream (PCG3D of
`(draw index, seed)`); never use time or OS randomness.

Registration, in application code:

```rust
let mut registry = pck_io::Registry::with_defaults();
registry.register_generator(Box::new(Prism));
let asset = registry.import_uri("proc:prism?height=2.5&seed=17", &pck_io::ImportOptions::default())?;
```

`crates/pck-io/examples/extend_generator.rs` is the complete code. `Prism` accepts `height`
(default 1, must be positive), `color` (`rrggbb[aa]`) and `seed`; the three corner radii are
`1 +- 10%` draws from `Rng::new(seed)`. It emits eight flat-shaded triangles (24 vertices, 24
indices, per-vertex normals, each wound away from the origin) and ends with `asset.validate()?`.
The example:

- registers the prism, imports `proc:prism?height=2.5&seed=17` twice and asserts the positions,
  normals and indices are byte-identical, and that `seed=18` differs,
- validates the asset, asserts 24 vertices and a Y extent of 2.5,
- asserts `height=0`, an unknown key (`depth=1`) and `seed=x` are errors,
- prints vertex, triangle and byte counts.

```
cargo run -p pck-io --example extend_generator
```

To make it built in instead, put the impl in a new file under `crates/pck-io/src/procedural/` and add
it to `default_generators()` in `procedural/mod.rs`.

## 4. Add a post pass (E3b: RGB invert)

A post pass is WGSL that defines one function; `WgslPostPass` wraps it in the standard per-pixel
bind group. The body receives the pixel colour (linear), depth and integer coordinate:

```wgsl
fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32> {
    return vec4<f32>(vec3<f32>(1.0) - color.rgb, 1.0);
}
```

Rust side:

```rust
let mut composer = ShaderComposer::new();
PostIo::register_modules(&mut composer);
let invert = WgslPostPass::new(&ctx, &composer, "invert", INVERT_WGSL)?;
chain.insert_after("tonemap", Box::new(invert))?; // or chain.push(Box::new(invert))
```

`PostChain` API: `push`, `insert_before(name, pass)`, `insert_after(name, pass)` (both fail with
`GpuError::InvalidInput` for a missing anchor or a duplicate name), `remove`, `names`, `set_enabled`.
`PostChain::standard` is `hole_fill, edl, accumulate, energy, bloom, tonemap`; inserting after
`tonemap` puts the pass on the final linear colour, immediately before the sRGB output encode.
A pass with other needs implements `pck_gpu::post::PostPass` directly (`name`, `enabled`,
`set_enabled`, `encode`, `as_any_mut`); `WgslPostPass` is the reference implementation.

`crates/pck-gpu/examples/extend_post_pass.rs` builds a chain of `TonemapPass` in `Identity` mode plus
the inverter on a 16x16 target, uploads a known linear image (values `k/16`, exact in f16), runs the
chain with the pass disabled then enabled, and asserts on `PostChain::read_linear` that the identity
chain reproduces the input and that `rgb' = 1 - rgb` for every pixel within 2e-3. It needs a GPU
adapter:

```
cargo run -p pck-gpu --example extend_post_pass
```

No kernel shader is edited: the user body is injected through the `POST_BODY` slot of a clone of the
composer.

## 5. Add a GPU record

Declare it once with `pck_core::gpu_struct!`. The macro generates the `#[repr(C)]` Pod struct, the
WGSL text and the layout table from that single declaration; fields must need no padding.

```rust
pck_core::gpu_struct! {
    /// One tint request (32 bytes).
    pub struct GpuTint as "Tint" {
        /// Linear rgb plus weight.
        pub rgbw: [f32; 4] => "vec4<f32>",
        /// Center in world space.
        pub center: [f32; 3] => "vec3<f32>",
        /// Request id.
        pub id: u32 => "u32",
    }
}
```

Generated: `GpuTint::WGSL_NAME` (`"Tint"`), `GpuTint::wgsl()` (the `struct Tint { ... }` text, one field
per line) and `GpuTint::layout()` (`(field, byte offset, byte size)` per field). Register the text as
a shader-composer module and include it where used:

```rust
let mut composer = ShaderComposer::new();
composer.add_module("tint_record", &GpuTint::wgsl());
// in WGSL source that needs it:  //#include "tint_record"
```

Layout tests: `crates/pck-core/tests/abi_layout.rs` parses `wgsl_prelude()` with naga and compares
every struct returned by `abi_structs()` (`pck_core::abi`) field by field (offset and size) and total
size against Rust; a record owned by pck-gpu is listed in `record_structs()` in
`crates/pck-gpu/src/records.rs` and checked the same way in `crates/pck-gpu/tests/conformance.rs`.
For a new record, add one `(WGSL_NAME, size_of, layout())` entry to the list that owns it and one
`assert_eq!(size_of::<GpuTint>(), 32)` next to the existing size checks.

## 6. Scene files

Scene files are TOML and must start with `version = 1` (`SCENE_VERSION` in
`crates/pck-engine/src/scene.rs`):

```toml
version = 1
[assets.a]
proc = "sphere"
[[object]]
name = "o"
source = "a"
```

A missing `version` or a non-integer one is `EngineError::Scene`; any other integer is
`EngineError::UnsupportedVersion { found, supported }` ("unsupported scene version 2; this build reads
version 1"), returned before the rest of the file is interpreted. Unknown keys are rejected
(`deny_unknown_fields`). The schema is the serde types in `crates/pck-engine/src/scene.rs`
(`SceneDesc`, `AssetDesc`, `ObjectDesc`, `CameraDesc`, `RenderDesc`); the version gate and
validation tests are in `crates/pck-engine/tests/scene_file.rs`.

### Post passes shipped by a scene file

A scene file can ship its own look with `[[render.post_pass]]` entries (`name`, `after`, one of `wgsl` or `wgsl_file`, optional `enabled`): each body defines `fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32>` and may read `globals`, `src_color` and `src_depth`. The engine compiles each pass with `WgslPostPass` and inserts it after the named built-in pass (`hole_fill`, `coverage`, `edl`, `accumulate`, `energy`, `bloom`, `tonemap`) or an earlier user pass; a WGSL error fails scene creation with an error naming the pass.
