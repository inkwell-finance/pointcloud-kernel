# pointcloud-kernel (PCK) — Architecture Contract v1

Binding contract. Code must match this document. If code and document disagree, the document
wins until the document is changed first. Section numbers are referenced from work orders.

## 1. Goal and the honest definition of scale

PCK is a GPU-native point-cloud kernel. It turns any supported 3D file (mesh, point cloud,
whole scene) or procedural generator into an **implicit point field**, renders many such
objects at interactive rates, and morphs any object into any other. Each object runs its own
script; scripts run in parallel and asynchronously.

Scale is defined precisely and must never be overstated in docs, logs, or UI:

| Term | Definition |
|---|---|
| Logical point | A point with a permanent address `(object, leaf atom a, local index j)`. Its position on a shape is a pure function of the address. Never stored. |
| Logical count `N` | `N = M * n` per object, `M = 2^P` atoms, `n = 2^q` points per atom. Max `2^51` per object. |
| Sample | A logical point evaluated and rasterized in one frame. |
| Budget | Max samples per frame. Bounded by screen size and frame-time target, independent of `N`. |

"Trillions of points" means **logical count ≥ 1e12 with random access to every address,
frame cost independent of `N`, and a sample set that is a stratified prefix of the logical
set**. It does not mean 1e12 samples are rasterized per frame; no GPU can do that.

Prior work used for comparison (original files are not distributed here): `cube_diamond.html` and
`generative.html` (WebGL1, 16 000 stored points, CPU sampling, sort-key correspondence) and
`pointcloud-morph` (PyTorch CUDA, 220 000 stored directions, offline 1080p30 render).

## 2. Workspace and dependency DAG

```
crates/
  pck-core     contract: asset model, atlas, GPU ABI, hash, reference sampler, script ISA
  pck-io       importers, exporters, procedural generators, format registry
  pck-bake     asset -> atlas baking, surfel estimation, transport (morph correspondence)
  pck-script   script DSL compiler, CPU reference VM, async timeline runtime
  pck-gpu      wgpu kernel: scene buffers, cull/budget, compute raster, resolve, post
  pck-engine   scene files, async asset jobs, object state, Engine facade
  pck-verify   verification harness: workloads, CPU reference oracle, rubric suites, DAG check
  pck-bench    benchmark harness: paced R/D/L/memory benchmarks and throughput ceilings
  pck-cli      binary `pck`: view, render, bench, convert, info
```

Allowed dependency edges (anything else is a defect, enforced by a test in `pck-verify`):

```
pck-io, pck-bake, pck-script, pck-gpu  ->  pck-core
pck-engine  ->  pck-core, pck-io, pck-bake, pck-script, pck-gpu
pck-verify  ->  pck-core, pck-io, pck-bake, pck-script, pck-gpu, pck-engine
pck-bench   ->  pck-core, pck-io, pck-bake, pck-script, pck-gpu, pck-engine, pck-verify
pck-cli     ->  pck-core, pck-engine, pck-verify, pck-bench
```

No sideways edges among `pck-io`, `pck-bake`, `pck-script`, `pck-gpu`, including dev-dependencies.
Cross-crate tests live in `pck-engine`, `pck-verify`, and `pck-bench`. Hand-built atlases for
single-crate tests come from `pck_core::testing` (cargo feature `testing`).

### 2.1 Code conventions (all crates)

- Library code: no `unwrap`, `expect`, `panic!`, `todo!`, `unimplemented!`, `dbg!`, no
  `println!` (return values or `log`-free typed errors). Tests may use them. Integration test
  files start with `#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]`.
- Every public item has a doc comment. `unsafe` is denied workspace-wide.
- Errors: one `thiserror` enum per crate, re-exported at crate root.
- Files ≤ 600 lines. Split by responsibility, not by line count.
- Determinism: no wall-clock, no unseeded RNG in any data path. Seeds are explicit `u32`/`u64`.
- Gates the orchestrator runs: `cargo build --workspace`, `cargo test --workspace`,
  `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all --check`.

## 3. Conventions

- Right-handed, +Y up. View space looks down −Z. Depth `d` = positive view-space distance along −Z.
- Matrices are column-major `[[f32; 4]; 4]` (`glam::Mat4::to_cols_array_2d`), column vectors:
  `p_world = M * vec4(p, 1)`.
- Colors: assets and prims store sRGB8 + alpha packed `r | g<<8 | b<<16 | a<<24`. Shading and
  interpolation happen in linear space. Exact sRGB transfer:
  `lin = c <= 0.04045 ? c/12.92 : ((c+0.055)/1.055)^2.4`.
- Normals in prims are octahedral-encoded, 16 bits per axis in one `u32` (`x | y<<16`):
  `v = n.xy / (|n.x|+|n.y|+|n.z|)`; if `n.z < 0`: `v = (1 - |v.yx|) * sign(v.xy)` (sign(0)=+1);
  `enc = round((v*0.5+0.5)*65535)`. Decode is the exact inverse followed by normalize.

## 4. pck-core contract

Modules: `asset`, `abi`, `hash`, `atlas`, `sample`, `transport`, `isa`, `error`, `traits`,
`math` (Aabb, sphere helpers). Everything below is public API with these exact names.

### 4.1 Asset model (`asset.rs`) — CPU-side import result

```rust
pub struct MeshData {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,                 // triangle list, len % 3 == 0, all < positions.len()
    pub normals: Option<Vec<[f32; 3]>>,    // per vertex
    pub colors: Option<Vec<[u8; 4]>>,      // per vertex sRGB8 + alpha
    pub uvs: Option<Vec<[f32; 2]>>,        // per vertex
    pub material: Option<usize>,           // index into SceneAsset::materials
    pub weight: f32,                       // mass multiplier for sampling density; default 1.0 (area-proportional)
}
pub struct PointData {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub colors: Option<Vec<[u8; 4]>>,
    pub radii: Option<Vec<f32>>,           // surfel radius per point if known
    pub weight: f32,                       // mass multiplier; default 1.0
}
pub struct Material { pub name: String, pub base_color: [f32; 4] /* linear */, pub base_color_texture: Option<usize>, pub emissive: [f32; 3] }
pub struct Texture { pub width: u32, pub height: u32, pub rgba8: Vec<u8> /* sRGB, row-major, top-left origin */ }
pub enum Geometry { Mesh(usize), Points(usize) }
pub struct Node { pub name: String, pub parent: Option<usize>, pub local: glam::Mat4, pub geometry: Vec<Geometry> }
pub struct SceneAsset {
    pub meshes: Vec<MeshData>, pub points: Vec<PointData>,
    pub materials: Vec<Material>, pub textures: Vec<Texture>,
    pub nodes: Vec<Node>,                  // empty => every geometry instanced once at identity
    pub origin: [f64; 3],                  // world = origin + position (large-coordinate formats recenter here)
    pub source_format: String,             // importer name, e.g. "gltf"
}
```

`SceneAsset::validate(&self) -> Result<(), CoreError>` checks every invariant above (index
ranges, attribute lengths equal to position count, finite positions, parent indices acyclic).
`SceneAsset::world_transforms(&self) -> Vec<glam::Mat4>` returns the node world matrices.
`SceneAsset::single_mesh(mesh)`, `SceneAsset::single_points(points)` convenience constructors.

### 4.2 GPU ABI (`abi.rs`) — single source of truth for Rust and WGSL layouts

Every GPU struct is declared once with the `gpu_struct!` macro, which emits the `#[repr(C)]`
`bytemuck::Pod` Rust struct **and** the WGSL struct text:

```rust
gpu_struct! {
    /// doc
    pub struct GpuAtom as "Atom" {
        pub center: [f32; 3] => "vec3<f32>",
        pub radius: f32 => "f32",
        ...
    }
}
// generates: #[repr(C)] #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)] pub struct GpuAtom {..}
//            impl GpuAtom { pub const WGSL_NAME: &'static str = "Atom"; pub fn wgsl() -> String }
```

`abi::wgsl_prelude() -> String` returns all struct definitions plus all constants below as WGSL
`const` declarations. Shaders never hand-write these structs. A test parses the prelude with
`naga` and asserts each WGSL struct's size equals `size_of` of the Rust struct.

Structs (field order is the layout; sizes in bytes):

```
GpuPrim as "Prim" (64)
  p0: [f32;3] "vec3<f32>", c0: u32      // triangle: vertices p0, p0+e1, p0+e2, vertex colors c0,c1,c2
  e1: [f32;3] "vec3<f32>", c1: u32      // surfel: center p0, tangent half-axes e1,e2, color c0
  e2: [f32;3] "vec3<f32>", c2: u32
  n0: u32, n1: u32, n2: u32, flags: u32 // oct normals per vertex (surfel: n0), flags reserved = 0

GpuFragment as "Fragment" (16)
  prim: u32          // atlas-local prim index; bit 31 (PRIM_SURFEL) set => surfel
  s0: f32, s1: f32   // mass sub-range of the prim covered by this fragment, 0 <= s0 < s1 <= 1
  cdf_end: f32       // cumulative mass fraction inside its leaf atom at the end of this fragment; last = 1.0

GpuAtom as "Atom" (32)   // one node of the atom hierarchy (leaf or inner)
  center: [f32;3] "vec3<f32>", radius: f32   // bounding sphere, atlas-local space
  frag_start: u32, frag_count: u32            // atlas-local fragment range (inner node: union of its leaves)
  proxy_prim: u32                             // atlas-local prim index of this node's proxy surfel
  cone: u32                                   // oct mean normal (12+12 bits) | cos half-angle*255 << 24; 0xFFFFFFFF = none

GpuObject as "Object" (400)
  model_a: [[f32;4];4] "mat4x4<f32>"   // atlas A local -> world
  model_b: [[f32;4];4] "mat4x4<f32>"   // atlas B local -> world
  params: [[f32;4];8] "array<vec4<f32>, 8>"   // script params p0..p7
  atlas_a: [u32;4] "vec4<u32>"   // prim_base, frag_base, atom_base, atoms_log2 (P)
  atlas_b: [u32;4] "vec4<u32>"   // same for the morph target (== atlas_a when not morphing)
  ids:     [u32;4] "vec4<u32>"   // perm_base (NONE = identity), seed, program_pc, program_len
  lod:     [u32;4] "vec4<u32>"   // first_instance, level (L), instance_count, points_per_atom_log2 (q)
  mode:    [u32;4] "vec4<u32>"   // group, blend (0 opaque, 1 additive), flags, ident_base (NONE = identity)
  ext:     [u32;4] "vec4<u32>"   // const_base (NONE = no constant pool), reserved, reserved, reserved
  anim:    [f32;4] "vec4<f32>"   // morph_t, time, density_scale, max_displacement
  shade:   [f32;4] "vec4<f32>"   // leaf_area_a, leaf_area_b (world units^2 per leaf atom), point_size_px, energy
  bound:   [f32;4] "vec4<f32>"   // world bounding sphere xyz,r of everything this object can draw

GpuGlobals as "Globals" (304)
  view: mat4, proj: mat4, view_proj: mat4
  cam_pos:   [f32;4]  // xyz, time
  viewport:  [f32;4]  // width, height, focal_px (= proj[1][1]*height/2), near
  light:     [f32;4]  // world direction TO light xyz, ambient
  density:   [f32;4]  // target_spp, proxy_px, hq_depth_tolerance, edl_strength
  counts:    [u32;4]  // object_count, instance_count, frame, flags
  caps:      [u32;4]  // work_item_capacity, sample_budget, group_count, scramble_seed
  budget:    [u32;4]  // instance_capacity, block_capacity, capture_capacity, reserved

GpuWorkItem as "WorkItem" (16)
  object: u32   // object index; bit 31 (ITEM_PROXY) => sample the node proxy
  node: u32     // node index inside the object's LOD level
  tile: u32     // tile index inside the node's (residue block, iteration block) grid, section 7.6
  m: u32        // total samples this node draws this frame

GpuGroupParams as "GroupParams" (16)
  group: u32, pass_kind: u32, pad0: u32, pad1: u32
```

Constants (Rust `pub const` and WGSL `const` with the same names):

```
NONE: u32 = 0xFFFF_FFFF          PRIM_SURFEL: u32 = 1 << 31        ITEM_PROXY: u32 = 1 << 31
ITEM_SAMPLES: u32 = 2048         WORKGROUP_SIZE: u32 = 128         SAMPLES_PER_THREAD: u32 = 16
GROUP_ROW: u32 = 1024            MAX_GROUPS: u32 = 64              MAX_NODE_SAMPLES: u32 = 1 << 24
VM_REGS: u32 = 32                VM_MAX_STEPS: u32 = 512
OBJ_MORPHING: u32 = 1            OBJ_TWO_SIDED: u32 = 2            OBJ_UNLIT: u32 = 4
BLEND_OPAQUE: u32 = 0            BLEND_ADDITIVE: u32 = 1
GLOBAL_PROGRESSIVE: u32 = 1      ENERGY_SCALE: f32 = 4096.0        ACC_SCALE: f32 = 65535.0
STAT_REQUESTED: u32 = 0  STAT_ISSUED: u32 = 1  STAT_ITEMS: u32 = 2  STAT_OVERFLOW: u32 = 3
STAT_VALID: u32 = 4      STAT_PROXY: u32 = 5   STAT_SCALE_BITS: u32 = 6  STAT_VISIBLE: u32 = 7
COUNTER_GROUP_COUNT: u32 = 8     COUNTER_GROUP_BASE: u32 = 72      COUNTER_GROUP_CURSOR: u32 = 136
COUNTER_WORDS: u32 = 200         BUDGET_BLOCK: u32 = 64
```

`globals.counts.w` flags (`GLOBAL_PROGRESSIVE = 1`, `GLOBAL_HASHED_SAMPLER = 2`, `GLOBAL_ROUNDED_BUDGET = 4`
are ablation baselines as well, plus):

- `GLOBAL_PLAIN_TOLERANCE = 8`: ablation baseline; `HQ_COLOR` accumulates every sample within the depth
  tolerance regardless of facing (the behaviour before facing-consistent accumulation); `HQ_DEPTH` still
  writes the facing bit, so key layout and readers are unchanged.
- `GLOBAL_ORDINAL_ITEMS = 16`: ablation baseline; a work item covers `ITEM_SAMPLES_ORDINAL = 1024`
  consecutive ordinals (`k = tile * 1024 + s * WORKGROUP_SIZE + lid`, `s < SAMPLES_PER_THREAD_ORDINAL = 8`),
  items per node `ceil(m / 1024)`, and every sample fetches its leaf context; the set of ordinals `k < m` is
  identical to the tile enumeration, so images and counters agree.

### 4.3 Hashing (`hash.rs`) — bit-exact on CPU and GPU

```rust
pub fn pcg3d(v: [u32; 3]) -> [u32; 3]   // Jarzynski & Olano 2020
//  v = v*1664525 + 1013904223 (per component, wrapping)
//  x += y*z; y += z*x; z += x*y;   v ^= v >> 16;   x += y*z; y += z*x; z += x*y;
pub fn unit_f32(x: u32) -> f32          // (x >> 8) as f32 * (1.0 / 16777216.0), in [0, 1)
pub struct PointSeed { pub dir: [f32; 3], pub w: f32, pub r2: f32, pub r3: f32 }
pub fn point_seed(ident_leaf: u32, j: u32, object_seed: u32) -> PointSeed
pub fn lk_permute(x: u32, seed: u32) -> u32   // Laine-Karras nested permutation (Burley, JCGT 2020)
//  x += seed; x ^= x*0x6c50b47c; x ^= x*0xb82f1e52; x ^= x*0xc7afe638; x ^= x*0x8d22f6e6  (wrapping)
//  Output bit i depends only on input bits <= i, so reverse_bits(lk_permute(k, seed)) is an
//  Owen-scrambled van der Corput sequence: every power-of-two prefix stays stratified and the
//  bits below the stratified ones are pseudo-random.
//  h = pcg3d([j, ident_leaf, object_seed]);  g = pcg3d([h[2], j ^ 0x9E3779B9, ident_leaf]);
//  z = 2*unit_f32(h[0]) - 1; phi = TAU*unit_f32(h[1]); r = sqrt(max(0, 1 - z*z));
//  dir = (r*cos(phi), z, r*sin(phi)); w = unit_f32(h[2]); r2 = unit_f32(g[0]); r3 = unit_f32(g[1]);
```

`hash::WGSL: &str` holds the WGSL source of `pcg3d`, `unit_f32`, `point_seed` with identical
arithmetic. Integer results are bit-exact; float results agree within 1e-5.

### 4.4 Atlas (`atlas.rs`)

```rust
pub struct Atlas {
    pub prims: Vec<GpuPrim>,          // geometry prims first, then one proxy surfel per hierarchy node
    pub fragments: Vec<GpuFragment>,  // grouped by leaf atom, leaves in order
    pub atoms: Vec<GpuAtom>,          // all hierarchy levels concatenated, len = 2*M - 1
    pub atoms_log2: u32,              // P
    pub bounds: Aabb, pub total_area: f64,
    pub content_hash: u64,
}
```

- `M = 1 << P` leaf atoms. Every leaf holds exactly `total_area / M` mass.
- Leaves are ordered along a 3D Hilbert curve, so neighbouring indices are neighbouring patches.
- Hierarchy: level `L` has `M >> L` nodes; node `(L, g)` covers leaves `[g << L, (g+1) << L)`.
  `level_offset(P, L) = 2*M - ((2*M) >> L)`; level 0 starts at 0; the root is the last element.
- `Atlas::node(&self, level, g) -> &GpuAtom`, `Atlas::leaf_centers(&self) -> Vec<[f32;3]>`,
  `Atlas::validate(&self) -> Result<(), CoreError>` (fragment ranges contiguous and in bounds,
  each leaf's `cdf_end` strictly increasing and ending at exactly 1.0, `0 <= s0 < s1 <= 1`,
  prim indices in range, sphere of a parent contains both children).

### 4.5 Reference sampler (`sample.rs`) — the definition of a logical point

```rust
pub struct SurfacePoint { pub pos: [f32; 3], pub normal: [f32; 3], pub color: [f32; 4] /* linear rgb + a */ }

pub fn sample_prim(prim: &GpuPrim, surfel: bool, s: f32, r2: f32) -> SurfacePoint
//  triangle: su = sqrt(s); b1 = su*(1-r2); b2 = su*r2; b0 = 1 - su;
//            pos = p0 + e1*b1 + e2*b2; color = lin(c0)*b0 + lin(c1)*b1 + lin(c2)*b2;
//            normal = normalize(dec(n0)*b0 + dec(n1)*b1 + dec(n2)*b2), fallback normalize(cross(e1,e2))
//  surfel:   rr = sqrt(s); th = TAU*r2; pos = p0 + e1*(rr*cos th) + e2*(rr*sin th);
//            color = lin(c0); normal = dec(n0)

pub fn sample_leaf(atlas: &Atlas, leaf: u32, u: f32, r2: f32) -> SurfacePoint
//  frags = fragments[frag_start .. frag_start+frag_count] of leaf atom `leaf`
//  i = first index with cdf_end > u (binary search), clamped to frag_count-1
//  lo = (i == 0) ? 0 : frags[i-1].cdf_end;  v = clamp((u - lo) / max(frags[i].cdf_end - lo, 1e-20), 0, 1)
//  s = s0 + (s1 - s0) * v;  sample_prim(prims[prim & 0x7FFF_FFFF], prim >> 31 == 1, s, r2)

pub fn leaf_uv(j: u32, q: u32, seed: &PointSeed) -> (f32, f32)   // (u, r2), both in [0, 1)
//  jj = (q == 0) ? 0 : j << (32 - q);  a = compact1by1(jj >> 1);  b = compact1by1(jj)   // Morton, MSB first
//  u  = (a + seed.r3 * 2^(16 - (q+1)/2)) / 65536;  r2 = (b + seed.r2 * 2^(16 - q/2)) / 65536;  clamp <= 0.99999994
//  distinct leading bits of j => distinct cells of a jittered 2D grid at every even prefix depth

pub fn logical_point(atlas: &Atlas, leaf: u32, j: u32, q: u32, seed: &PointSeed) -> SurfacePoint
//  (u, r2) = leaf_uv(j, q, seed);  sample_leaf(atlas, leaf, u, r2)

pub fn select_logical(k: u32, level: u32, q: u32, scramble: u32) -> (u32 /*leaf_rel*/, u32 /*j*/)
//  x = reverse_bits(lk_permute(k, scramble))
//  leaf_rel = (level == 0) ? 0 : x >> (32 - level)
//  rest = (level == 0) ? x : x << level;  avail = 32 - level
//  if q == 0        { j = 0 }
//  else if q <= avail { j = rest >> (32 - q) }
//  else { low = q - avail; j = ((rest >> level) << low) | (pcg3d([k, scramble, 0x51ED270B])[0] & ((1 << low) - 1)) }
```

Properties that tests must prove:

1. **Prefix-stratified LOD.** For a node at level `L` with `L + q <= 32`, the map
   `k -> (leaf_rel, j)` restricted to `k < 2^(L+q)` is a bijection onto all logical points of
   the node, and for every `b <= L+q`, the first `2^b` ordinals hit `2^b` distinct equal-size
   cells of the node's logical index space. Raising density only adds points.
2. **Equal mass.** Uniform `(u, r2)` gives area-uniform points over the leaf.
3. **Determinism.** Same inputs, same bits for integers; floats within 1e-5 CPU vs GPU.

`sample::WGSL: &str` holds WGSL for `oct_decode`, `srgb_to_linear`, `unpack_color`,
`sample_prim`, `sample_leaf`, `select_logical`. WGSL signatures are fixed in §7.2.

### 4.6 Transport (`transport.rs`) — data only; algorithms live in pck-bake

```rust
pub struct Transport { pub perm: Vec<u32> /* leaf of A -> leaf of B, a permutation of 0..M */, pub mean_sq_cost: f64, pub identity_mean_sq_cost: f64 }
impl Transport { pub fn identity(m: u32) -> Self; pub fn validate(&self) -> Result<(), CoreError> /* is a permutation */; pub fn compose_ident(ident: &[u32], perm: &[u32]) -> Vec<u32> }
```

Morph correspondence is a bijection of logical points: `(a, j)` on A maps to `(perm[a], j)` on B.
Because every atom has equal mass and the same `n`, this is an exact bijection at any `N`.

Identity continuity across chained morphs: an object keeps `ident[leaf]` = the identity leaf id
of the logical points currently sitting on source leaf `leaf` (`NONE` buffer = identity).
`point_seed` is always computed from the identity leaf, so per-point randoms never pop when a
morph completes and the target becomes the source. After a morph with permutation `perm`
completes: `ident'[perm[a]] = ident[a]` (`compose_ident`).

### 4.7 Script ISA (`isa.rs`) — single source of truth for CPU VM, GPU VM, and JIT

- 32 registers, each `[f32; 4]`. Scalars are stored splatted in all four components.
- Instruction: `word0 = op | dst << 8 | a << 16 | b << 24`. If the op has ≥ 3 register
  operands a second word follows: `c | d << 8`. Then `imm_words` raw `u32` immediates.
- Straight-line only: no jumps, no loops. A program is at most `VM_MAX_STEPS` instructions.
- Entry register state (the point I/O contract):

| Reg | In | Out |
|---|---|---|
| r0 | A position xyz (world), w = object point size in pixels (`shade.z`) | final world position xyz, w = point size in pixels |
| r1 | A normal xyz (world) | final normal xyz |
| r2 | A color linear rgb, a | final color rgb, a = alpha (opaque) or energy scale (additive) |
| r3, r4, r5 | B position, normal, color (equal to A when not morphing) | — |
| r6 | seed: unit direction xyz, uniform w in [0,1) | — |
| r7 | morph_t, object time, u_atom = (ident_leaf+0.5)/M, u_point = (j+0.5)/n | — |
| r8..r15 | params p0..p7 | — |
| r16..r31 | zero | scratch |

The empty program renders shape A unchanged.

One static table defines every op:

```rust
pub struct OpInfo {
    pub name: &'static str, pub code: u8,
    pub operands: u8,      // register operands 0..=4 (A, B, C, D)
    pub imm_words: u8,     // 0..=4
    pub cpu: fn(args: &[[f32; 4]; 4], imm: &[u32]) -> [f32; 4],
    pub wgsl: &'static str, // WGSL expression of type vec4<f32> over A, B, C, D, I0..I3 (f32), U0..U3 (u32)
    pub result: ResultKind  // DSL result type: Broadcast (widest operand), Scalar, Vec3, Vec4, None (not callable from scripts)
}
pub static OPS: &[OpInfo];
pub fn op_by_name(name: &str) -> Option<&'static OpInfo>;  pub fn op_by_code(code: u8) -> Option<&'static OpInfo>;
pub fn encode(op: &OpInfo, dst: u8, regs: &[u8], imm: &[u32], out: &mut Vec<u32>);
pub fn decode(words: &[u32], pc: usize) -> Result<(Instr, usize /*next pc*/), CoreError>;
pub fn validate_program(words: &[u32]) -> Result<(), CoreError>;   // known ops, regs < 32, no truncation, <= VM_MAX_STEPS
pub fn exec(words: &[u32], regs: &mut [[f32; 4]; 32], pool: &[u32]) -> Result<(), CoreError>;  // CPU reference VM; pool = the object's constant pool
pub fn wgsl_vm() -> String;       // fn pck_vm(pc: u32, len: u32, pool_base: u32, r: ptr<function, array<vec4<f32>, 32>>), generated switch over OPS
pub fn wgsl_jit(words: &[u32]) -> Result<String, CoreError>;  // straight-line body over the same `r` (needs `pool_base: u32` in scope), generated from OPS[..].wgsl
pub fn split_constants(words: &[u32]) -> Result<(Vec<u32>, Vec<u32>), CoreError>;  // (shape program with const1/const4 -> ldc, pool words 4 per entry)
pub fn shape_hash(words: &[u32]) -> u64;  // FNV-1a 64 of the shape program: scripts differing only in literals share one GPU pipeline
pub const WGSL_HELPERS: &str;     // pck_safe(), pck_value_noise(), pck_curl(), pck_rotate(), pck_hash4() used by snippets
```

Adding an op is one `OpInfo` row (plus a helper if needed). The CPU VM, the generated GPU
interpreter, and the JIT all come from that row. Op table (code name(operands, imm) = result):

```
0 halt(0,0)   1 const4(0,4) = (I0,I1,I2,I3)   2 const1(0,1) = splat(I0)   3 mov(1) = A
4 add(2) 5 sub(2) 6 mul(2)   7 div(2) = A / safe(B)        8 min(2) 9 max(2)
10 neg(1) 11 abs(1) 12 floor(1) 13 fract(1) = A - floor(A)  14 sqrt(1) = sqrt(max(A,0))
15 sin(1) 16 cos(1) 17 exp(1) = exp(min(A,80))  18 log(1) = log(max(A,1e-30))
19 pow(2) = pow(max(abs(A),1e-30), B)           20 mix(3) = (C == 1) ? B : A + (B-A)*C   (exactly A at C=0 and B at C=1)
21 clamp(3) = min(max(A,B),C)                   22 smoothstep(3): t = clamp((C-A)/safe(B-A),0,1); t*t*(3-2t)
23 step(2) = B >= A ? 1 : 0                     24 select(3) = C > 0.5 ? A : B (per component)
25 dot3(2) = splat(dot(A.xyz,B.xyz))            26 cross3(2) = (cross(A.xyz,B.xyz), 0)
27 length3(1) = splat(length(A.xyz))            28 normalize3(1) = (A.xyz / max(length(A.xyz),1e-20), 0)
29 swizzle(1,1): out[i] = A[(U0 >> (2*i)) & 3]  30 combine(4) = (A.x, B.x, C.x, D.x)
31 lt(2) = A < B ? 1 : 0                        32 mod(2) = A - B*floor(A/safe(B))
33 atan2(2) = atan2(A, B) per component         34 sign(1)
35 noise3(1) = splat(value_noise(A.xyz))        36 curl3(1) = (curl(A.xyz), 0)
37 rotate(3) = (rodrigues(A.xyz, normalize(B.xyz), C.x), A.w)
38 hash4(1) = four uniforms in [0,1) from the bits of A.xyz
39 ceil(1)  40 round(1) (ties to even)  41 tanh(1)
42 ldc(0,1) = constant pool entry U0 of the executing object: the four f32 words at pool_base + 4*U0
   (`halt` and `ldc` are the two built-in ops the interpreters special-case; every other op is table-driven)
43 xyz_w(2) = (A.x, A.y, A.z, B.w)
44 mulk(1; slot) = A * splat(K0)   45 addk(1; slot) = A + splat(K0)
46 subk(1; slot) = A - splat(K0)   47 rsubk(1; slot) = splat(K0) - A
48 clampk(1; slot, slot) = min(max(A, splat(K0)), splat(K1))
   (K = the x word of the executing object's constant-pool slot, as in `ldc`. Constant splitting folds a
   scalar literal with exactly one reader into these forms; the arithmetic is the plain op's, so results
   are bit-identical and scripts that differ only in literals still share a shape.)
```

`safe(B) = |B| < 1e-20 ? 1e-20 : B` per component. `value_noise(p)`: `i = floor(p)`,
`f = p - i`, `w = f*f*f*(f*(f*6-15)+10)`, trilinear blend of `lattice(i + corner)` where
`lattice(c) = unit_f32(pcg3d(bitcast<u32>(c)).x)*2 - 1`. `curl(p)`: from the closed-form gradients
`g0, g1, g2` of the potential `(N(p), N(p + (31.416, -47.853, 12.679)), N(p + (-233.145, -113.408, 185.31)))`
(fade-weight derivative `30 (f (f - 1))^2`): `(g2.y - g1.z, g0.z - g2.x, g1.x - g0.y)`, evaluated in the
same operation order on CPU and GPU. `sin`, `cos` and `rotate` share one deterministic `sincos`:
Payne-Hanek range reduction in 32-bit integer arithmetic (a 64-bit window of 2/pi selected by the
exponent, the quadrant from the integer product, the remainder as 32-bit fixed point), which a shader
compiler cannot reassociate, followed by fixed polynomials evaluated with explicit fused
multiply-adds in identical order on CPU, VM and JIT. The absolute error is at most 2e-7 for every
finite f32 argument; non-finite arguments yield NaN. (The platform functions are not used: on the
development GPU they were off by 1.07e-5 at 127.5 and 1e-4 at 2500.) `cross3` and the cross product
inside `rotate` use Kahan's difference of products, so `cross3(v, v)` is exactly 0 whether or not the
device fuses multiply-add. `mod` corrects the floor formula so that exact multiples give exactly 0
and the sign follows the divisor however the division rounds. Results that cancel from large
operands must still be accurate relative to the result, so `rotate` evaluates its axis
normalisation, sine, cosine and the Rodrigues sum in double-single (two-float) arithmetic built from
error-free transformations and rounds to f32 once, and `dot3` is a compensated (Dot2) dot product;
`mix` is the single-precision form `a + (b - a) t` with `t == 1` returning `b`. Shader compilers may
simplify the sum-based error-free transformations away (measured on the development GPU: the
two-sum error term came back 0 for every input, while `fma` was truly fused), so the WGSL versions
pass their intermediates through `pck_opaque`, an exclusive-or with `pck_fp_zero`, which every
entry point loads from the reserved always-zero flag bit `GLOBAL_FP_OPAQUE_ZERO` of the globals
(a value the compiler cannot prove to be zero); `tests/fp_semantics.rs` asserts on the device that
the protected forms are exact. Conformance gates every lane of every op at
`1e-5 max(1, |expected|)` on CPU, VM and JIT with no exception class, including rotations and dot
products whose results cancel from operands of magnitude 1e6.
`hash4(A)`: `h = pcg3d(bits(A.xyz))`, `g = pcg3d(h)`; result `(unit(h.x), unit(h.y), unit(h.z), unit(g.x))`.

### 4.8 Errors and traits (`error.rs`, `traits.rs`)

```rust
pub enum CoreError { InvalidAsset(String), InvalidAtlas(String), InvalidProgram(String), InvalidTransport(String) }

pub struct ImportOptions { pub merge_nodes: bool /* default true */, pub max_points: Option<u64>, pub recenter: bool /* default true */ }
pub trait Importer: Send + Sync {
    fn name(&self) -> &'static str;                     // "obj", "gltf", ...
    fn extensions(&self) -> &'static [&'static str];   // lowercase, no dot
    fn sniff(&self, head: &[u8]) -> bool;              // magic-byte check on the first <= 512 bytes
    fn import(&self, path: &std::path::Path, opts: &ImportOptions) -> Result<SceneAsset, IoError>;
}
pub trait Exporter: Send + Sync {
    fn name(&self) -> &'static str;
    fn extensions(&self) -> &'static [&'static str];
    fn export(&self, asset: &SceneAsset, path: &std::path::Path) -> Result<(), IoError>;
}
pub enum IoError { Io(std::io::Error), Unsupported(String), Parse { format: &'static str, offset: u64, message: String }, Invalid(CoreError) }
```

## 5. pck-io

- `Registry` holds `Vec<Box<dyn Importer>>` and `Vec<Box<dyn Exporter>>`; `Registry::with_defaults()`
  registers everything; `import(path, opts)` picks by `sniff` first, extension second;
  `register_importer` / `register_exporter` add formats at runtime (the extensibility hook).
- Importers: OBJ (+MTL diffuse colors, polygons fan-triangulated, negative indices), STL (ASCII and
  binary, detected by content not by the `solid` prefix alone), PLY (ASCII, binary little and big
  endian; mesh or points; x/y/z, nx/ny/nz, red/green/blue/alpha as uchar or float; list faces),
  OFF/COFF, XYZ/CSV text (x y z [r g b] [nx ny nz], `#` comments, comma or whitespace),
  glTF 2.0 and GLB (node hierarchy, all triangle modes converted to lists, POINTS primitives as
  `PointData`, vertex colors, base-color factor and texture), LAS 1.2–1.4 point formats 0–3 and
  6–8 (scale/offset applied in f64, recentered into `origin`, RGB 16→8 bit), PCD (ASCII and binary;
  x y z, rgb/rgba packed float, normal_x/y/z).
- Procedural shapes implement `pck_io::procedural::Generator` (`name()`, `generate(&Params)`) and are
  addressed as `proc:<name>?key=value&...` (`proc:octahedron?radius=1&edge_share=0.2`): octahedron,
  sphere, torus. All generators are seeded (`seed=`) and deterministic. `edge_share` adds thin
  ribbon meshes along feature edges whose `weight` gives them that share of the total mass.
  `Registry::register_generator` adds generators at runtime; `Registry::import_uri` accepts paths and
  `proc:` URIs.
- Exporters: PLY (binary LE points + normals + colors, or mesh), XYZ, LAS 1.2 format 2, OBJ, GLB
  (POINTS or TRIANGLES).

## 6. pck-bake

### 6.1 Atlas baking — `bake_asset(asset, &BakeOptions) -> Result<Atlas, BakeError>`

`BakeOptions { atoms_log2: u32 = 14, max_prims: usize = 64_000_000, surfel_k: usize = 12, texel_subdivide: bool = true, prims_per_leaf: f32 = 1.0 }`

1. Flatten: apply node world transforms, merge all geometry into one prim soup.
   Mesh vertex color = vertex color × material base color × base-color texture at the vertex UV.
2. Meshes: drop degenerate triangles; subdivide (longest-edge bisection) until every triangle
   has area ≤ `total_area / (prims_per_leaf * M)` (`prims_per_leaf` in 0.25..=16) and, when `texel_subdivide`, covers ≤ 8 texels, never
   exceeding `max_prims`. Subdivision interpolates position, normal, UV, color.
3. Point clouds: estimate normal (PCA of `surfel_k` nearest neighbours, smallest eigenvector)
   and radius (distance to the k-th neighbour × 0.5, clamped to [0.25, 4] × median) where
   missing; each point becomes a surfel prim with mass `π r²`. Mass of every prim is its area
   times its geometry's `weight`.
4. Sort prims by the 3D Hilbert index (16 bits per axis, Skilling transform) of their centroid
   inside the asset bounds.
5. Accumulate mass in f64. Cut the cumulative mass at multiples of `total/M` into `M` leaves.
   A prim straddling a cut is split into fragments by its mass sub-range `[s0, s1)`.
6. Leaf bounding sphere from fragment geometry; inner nodes bottom-up (sphere of two spheres).
7. Proxy surfel per node (all levels): mass-weighted centroid, half-axes = 2σ along the two
   largest PCA directions of the node's mass, mass-weighted mean color and normal.
8. Cone: mass-weighted mean normal and the max angular deviation inside the node.
9. `content_hash`: FNV-1a 64 over prims, fragments, atoms bytes.

### 6.2 Transport — `compute_transport(a, xf_a, b, xf_b, &TransportOptions) -> Transport`

Input: leaf centers of A and B placed by their model matrices. Output: a permutation minimising
mean squared displacement, deterministic.

`TransportOptions { mode: TransportMode = Optimal, exact_max: u32 = 2048, block_log2: u32 = 6, sweeps: u32 = 6 }`

- `Optimal`, `M <= exact_max`: exact assignment on the full f64 cost matrix (Jonker-Volgenant /
  Hungarian with potentials).
- `Optimal`, larger `M` (a power of two): multiscale exact-block transport. Both atlases are
  Hilbert-ordered with equal-mass leaves, so the nodes of the atom hierarchy are index ranges.
  (1) Nodes at depth `min(P, 8)` are matched exactly on their centroids. (2) Descending in steps of
  `block_log2` levels, the descendants of every matched node pair are matched exactly on a
  `2^step x 2^step` matrix; all pairs of a level are independent and run in parallel. (3) After
  every level up to `sweeps` refinement sweeps re-solve, exactly, the assignment between a block of
  `2^block_log2` sources and the targets they currently hold, over a different deterministic
  partition each sweep (shifted index order, Hilbert order of pair midpoints and of targets, the
  three axes); a sweep never increases the cost and always keeps a bijection; sweeps stop early
  below 0.1% gain. The result does not depend on the thread count.
- `Hilbert`: identity coupling of the two Hilbert orders (the ablation baseline).
- `Index`: identity permutation for inputs with a known 1:1 leaf correspondence.
- Reports `mean_sq_cost` and the identity coupling's cost.

`BakeOptions::point_mass: PointMass = Area | Equal`: surfel mass `π r²` (uniform surface coverage)
or one unit per input point (preserves the measured point distribution).

Tests compare against the exact solver: the multiscale path at `n = 1024` (run with
`exact_max = 128`) is within 1.15x optimal, 64-leaf blocks cost at most 1.10x 256-leaf blocks,
sweeps are monotone, results are identical for 1 and 4 threads, and an atlas maps to itself by the
identity. The default path is exact up to `exact_max`. A transport is derived from its already
delivered reverse by inverting the permutation (same cost), without a second assignment job.

## 7. pck-gpu

Target: wgpu 30, backends Vulkan and DX12. Consult `https://docs.rs/wgpu/30.0.2/wgpu/` for exact
signatures; do not guess the API from older versions.

### 7.1 Device and memory ledger

`GpuContext::new(&ContextOptions) -> Result<GpuContext, GpuError>` (and `from_instance` for a
window surface): high-performance hardware adapter, never a software adapter; requests
`SHADER_INT64 | SHADER_INT64_ATOMIC_MIN_MAX | TIMESTAMP_QUERY` when supported and records
`GpuCaps { int64_atomics, timestamp_query, max_buffer_size, max_storage_binding, adapter_name, backend }`;
raises `max_storage_buffers_per_shader_stage` to 16 and buffer limits to the adapter's.
`ContextOptions { force_no_int64, memory_budget_bytes: Option<u64>, .. }`.

Every buffer and texture the kernel creates goes through the `MemoryLedger` owned by the context
(`ctx.create_buffer(..)`, `ctx.create_texture(..)`): it records label and byte size, tracks live and
peak bytes, and refuses an allocation that would exceed the budget with
`GpuError::Budget { requested, live, budget }` before touching the device. That includes readback
staging (`staging.*` ledger labels): readbacks stream through one tracked staging buffer of at most
4 MiB and return the budget error before allocating if that buffer does not fit; the profiler's
timestamp buffers are tracked too, and the profiler disables itself if the budget refuses them.

### 7.2 Shader modules and composer

`ShaderComposer` builds a shader from named modules: `//#include "name"`, `//#if NAME` /
`//#else` / `//#endif` (flat, no nesting), and `{{SLOT}}` replacement. Built-in modules:
`abi` (= `pck_core::abi::wgsl_prelude()`), `bindings` (= `WGSL_SCENE_BINDINGS`), `hash`, `sample`,
`isa_helpers`, `vm`, `point`. GPU records that only pck-gpu needs are declared with
`pck_core::gpu_struct!` too; no struct is written by hand in WGSL.

### 7.3 Point evaluation — module `point`, the GPU mirror of `pck_core::reference`

```wgsl
struct PointEval { pos: vec3<f32>, size: f32, normal: vec3<f32>, valid: u32, color: vec4<f32>,
                   leaf: u32, j: u32, ident_leaf: u32, leaf_b: u32, seed: vec4<f32> }
fn eval_address(object_index: u32, leaf: u32, j: u32, proxy_node: u32) -> PointEval   // proxy_node = NONE for exact sampling
fn eval_ordinal(object_index: u32, node: u32, k: u32, proxy: bool) -> PointEval
fn point_program(r: ptr<function, array<vec4<f32>, 32>>, object_index: u32, pool_base: u32)   // body = {{POINT_PROGRAM}}
```

Semantics are exactly `pck_core::reference::eval_address` / `eval_ordinal` (same order of
operations). The default `{{POINT_PROGRAM}}` body calls the generated interpreter
`pck_vm(o.ids.z, o.ids.w, pool_base, r)`; a specialized pipeline pastes `isa::wgsl_jit(shape)`.
`eval_ordinal` uses `scramble = 0` in stable mode and `pcg3d(frame, node ^ object*0x9E3779B9, scramble_seed).x`
when `GLOBAL_PROGRESSIVE` is set. Shaders access big structs through pointers
(`let o = &objects[i];`), never by value copy. `valid = 0` when any output is non-finite.

### 7.4 Bind groups

```
group 0 (scene):   0 uniform Globals | 1 objects: array<Object> | 2 atoms: array<Atom>
                   3 fragments: array<Fragment> | 4 prims0 | 6 prims1 | 7 prims2 | 8 prims3: array<Prim>
                   5 words: array<u32>   (read-only storage; prims0..3 are the prim pages)
group 1 (work):    0 work_items: array<WorkItem> (rw) | 1 counters: array<atomic<u32>> (rw)
                   2 budget: array<u32> (rw)
group 2 (targets): 0 vis: array<atomic<u64>> (FAST with int64) or depth32: array<atomic<u32>>
                   1 acc: array<atomic<u32>> (5 per pixel) | 2 energy: array<atomic<u32>> (4 per pixel)
group 3 (group):   0 uniform GroupParams (dynamic offset)
```

`words` is one `u32` heap: script shape programs, constant pools, transport permutations, identity maps.

**Prim pages.** One storage binding cannot exceed 2^31 - 4 bytes in wgpu and a prim is 64 bytes, so
prims live in up to `PRIM_PAGES = 4` page buffers of `PRIM_PAGE_PRIMS = 2^24` prims (1 GiB each;
64 M prims, about 4 GiB, the bake's `max_prims` default). Global prim index `i` is slot
`i & (2^24 - 1)` of page `i >> 24`; an atlas's `prim_base` is a global index and an atlas may span
pages. Pages are allocated on demand through the memory ledger (typed `Budget` error before
allocation, typed `TooLarge` past 4 pages, store unchanged on failure). Growing appends pages and
never copies full pages; only the last partial page grows (x1.5, capped at the page size). Unused
page bindings point to a one-prim dummy buffer. Bindings `prims0..prims3` are 4, 6, 7, 8; shaders
read prims only through `fn load_prim(i: u32) -> Prim` (declared with the bindings; by value, a
`switch` on the page). The page shift is `globals.budget.w` (0 means `PRIM_PAGE_SHIFT = 24`);
`SceneBuffers::with_page_prims` is the test-only way to shrink pages and `set_globals` stamps the
shift. The heaviest pipeline (raster) binds 13 storage buffers per stage: scene 8, work 2, targets 3;
context creation fails with `Unsupported` if the adapter allows fewer. Single-binding stores
(fragments, atoms, words, objects) return `TooLarge` before allocating when they would exceed
`max_storage_buffer_binding_size`.

`budget` regions, with `T = globals.budget.x` (instance capacity) and `Bk = globals.budget.y`
(block capacity): `req` (f32 bits) at `[0, T)`, `m` at `[T, 2T)` (bit 31 = proxy), `block_sum`
(f32 bits) at `[2T, 2T+Bk)`, `base_int` (u32) at `[2T+Bk, 2T+2Bk)`, `base_frac` (f32 bits) at
`[2T+2Bk, 2T+3Bk)`. Group 1 has two views: the budget passes bind all four buffers read-write
plus the indirect-args buffer; the raster passes bind `work_items` read-only and `counters`.

### 7.5 Frame — exact sample budget, no feedback from earlier frames

```
clear     targets and counters (all encodings make 0 mean "empty")
measure   per node instance i: req[i] = samples wanted (f32; 0 when culled); proxy decision
blocksum  per block of BUDGET_BLOCK instances: block_sum[b] = req summed in instance order
scan      one thread: total = sum of block_sum; scale = min(1, sample_budget * (1 - 2^-12) / total)
          (scale = 1 when sample_budget = 0); running (int, frac) over blocks with S_b = block_sum[b] * scale:
          base_int[b] = int, base_frac[b] = frac, then frac += fract(S_b), int += floor(S_b) + floor(frac), frac = fract(frac);
          STAT_REQUESTED (f32 bits of total), STAT_SCALE_BITS, STAT_ISSUED = final int
count     per instance: q0 = req summed in order over the instances before i in its block, q1 = q0 + req[i];
          m = u32(floor(base_frac + q1 * scale)) - u32(floor(base_frac + q0 * scale)); store m;
          atomicAdd(group_count[g], RB * IB)   (tile grid of section 7.6; ITEM_SAMPLES = 128 * 16 per item)
layout    one thread: clamp group counts so their sum fits work_item_capacity; group_base = prefix;
          indirect args (min(c, GROUP_ROW), ceil(c / GROUP_ROW), 1); zero cursors; STAT_ITEMS
emit      per instance: slot = atomicAdd(cursor[g], 1) per item (tile n = 0..RB*IB-1); slots at or past the clamped group count
          are dropped and counted in STAT_OVERFLOW, never written; others go to group_base[g] + slot
raster    per group: dispatch_workgroups_indirect; one workgroup = one WorkItem
resolve   targets -> color (rgba16float, linear) + depth (r32float); STAT_VISIBLE
post      ordered chain of post passes -> rgba8
```

Within a block the count pass repeats the blocksum additions in the same order, so its last
partial sum equals `block_sum` bit for bit and the per-block totals telescope exactly: issued
samples = `floor(sum of S_b) <= sample_budget` in every frame including the first, and
`>= sample_budget * (1 - 2^-11) - 1` whenever demand exceeds the budget. Fractional requests are
error-diffused along the instance order instead of rounded per node, and the integer/fraction
split keeps sub-sample requests alive at any total.

Node instance `i` of object `o` (found by binary search over `objects[..].lod.x`) at level
`L = o.lod.y` is node `g = i - o.lod.x`. Samples wanted:

```
morphing  = (o.mode.z & OBJ_MORPHING) != 0
sphere    = morphing ? o.bound : (model_a * node.center, node.radius * max_scale(model_a) + o.anim.w)
outside frustum                 -> req = 0
d         = max(view depth of the sphere centre, near)
leaf_area = morphing ? max(o.shade.x, o.shade.y) : o.shade.x      // independent of the morph phase
req       = min(target_spp * leaf_area * 2^L * (focal_px / d)^2 * o.anim.z, 2^min(L+q, 24))
proxy     = !morphing && proxy_px > 0 && sphere.radius * focal_px / d < proxy_px
```

The image is deterministic for a given frame state: `atomicMax` and `atomicAdd` commute, and the
set of issued samples does not depend on emit order.

### 7.6 Raster variants and targets

One shader template, variants by `//#if`: every variant enumerates the samples of its work item
(below), evaluates them with `leaf_begin` once per leaf and `eval_in_leaf` per sample (together
`eval_address`), shades and projects.

Work item enumeration (one-visit-per-leaf property). `select_logical` takes `leaf_rel` from the low
`L` bits of `k` only (`lk_permute` carries information from low to high bits), so all ordinals
`k = c + (i << L)` of a residue `c < 2^L` land in one leaf. A node with `m` samples at level
`L < 32` is the grid of residues `c < min(m, 2^L)` by iterations `i < I = ceil(m / 2^L)`. With
`Rl = min(L, 7)`, `R = 2^Rl`, `cols = WORKGROUP_SIZE / R`, `RB = ceil(min(m, 2^L) / R)` and
`IB = ceil(I / (SAMPLES_PER_THREAD * cols))` the node has `RB * IB` work items (0 when `m = 0`);
item `tile = n` has `rb = n % RB`, `ib = n / RB`. Lane `lid`, step `s`: `c = rb * R + (lid & (R - 1))`,
`i = ib * SAMPLES_PER_THREAD * cols + (lid >> Rl) + s * cols`, `k = c + (i << L)`, a sample iff
`c < 2^L` and `k < m`. Every `k < m` is produced exactly once (the lanes tile the grid without
overlap and the guards cut exactly the ordinals outside it), and a lane keeps one residue and so
one leaf for all its steps: the leaf's atom, fragment ranges, correspondence and identity are
fetched once per lane (`leaf_begin`); a leaf is visited by one work item per frame whenever
`I <= SAMPLES_PER_THREAD * cols`. The hashed sampler has no residue structure and fetches per sample.
`d` = view depth, `inv = ~bitcast<u32>(d)` (larger = nearer; 0 = empty).

| Variant | Writes |
|---|---|
| `FAST_U64` | `atomicMax(vis[pix], u64(inv) << 32 | srgb8(shaded))`, one dispatch |
| `FAST_DEPTH` + `FAST_COLOR` | portable FAST: `atomicMax(depth32[pix], inv)`, then store `srgb8` in `acc[5*pix]` where `inv` equals the stored depth |
| `HQ_DEPTH` + `HQ_COLOR` | `atomicMax(depth32[pix], key)` with `key = (inv & 0xFFFFFFFE) \| facing` (31 bits of inverted depth, then the facing bit `dot(n, cam_pos.xyz - pos) >= 0` of the final shading normal; the nearest sample's facing wins, an equal 31-bit depth resolves to front). Then a sample is accumulated only if `d <= dmin*(1+tol)` AND its facing bit equals the key's: `atomicAdd` linear `r,g,b * ACC_SCALE`, count, and `(d/dmin - 1) * 2^20` into `acc[5*pix ..]`; `dmin` decodes `~(key & 0xFFFFFFFE)`. A hidden back-facing neighbour next to a crease therefore never leaks into the visible face; no sample is culled, so open and two-sided surfaces still resolve |
| `ADDITIVE` | not occluded by opaque depth: for every pixel of the sprite footprint (diameter = point size, weight `smoothstep(1, 0, r)`), `atomicAdd` `rgb * a * w * ENERGY_SCALE` and `(a*w)^2 * ENERGY_SCALE` into `energy[4*pix ..]`; size <= 1 writes one pixel with weight 1 |
| `CAPTURE` | diagnostic: appends `(object, leaf, j, pix, depth bits)` of every in-bounds sample to the capture buffer and adds to `STAT_VALID`; never used in timed frames |

Shading per sample: `rgb * (ambient + (1 - ambient) * ndl)`, `ndl = max(0, n·l)` (`abs` with
`OBJ_TWO_SIDED`), unshaded with `OBJ_UNLIT`. Samples behind the near plane or outside the viewport
are discarded and are not valid samples. Without int64 atomics FAST runs as the two-dispatch
portable pair; HQ never needs int64.

### 7.7 Resolve and post chain

Resolve: FAST unpacks colour and depth; HQ divides sums by count, depth = `dmin * (1 + dsum/count/2^20)`, masking the facing bit (`key & 0xFFFFFFFE`) before decoding the depth (as does `reconcile`); `Targets::read_inv_hq` is the masked readback, FAST keys have no facing bit.
Post passes implement `PostPass` (`name`, `prepare`, `encode`) and run in order on ping-pong
`rgba16float` targets with the depth texture bound: `hole_fill` (depth-aware; fills only from
geometry depth, never from the image), `coverage` (HQ only; rule below), `edl`, `accumulate` (progressive), `energy`
(`AdditiveMode::Linear`: add linear energy; `Canvas`: display-space `clamp(E.rgb) * clamp(E.a)` like
WebGL `SRC_ALPHA, ONE` on a non-premultiplied canvas), `bloom`, `tonemap` (identity or filmic, then
exact sRGB encode). Each built-in pass has an enable flag. `WgslPostPass::new(name, body)` wraps a
user function `fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32>`;
`PostChain::insert_before(name, pass)` / `insert_after` register it without touching kernel shaders.

`coverage` (after `hole_fill`, enabled by default, high-quality mode; fast mode has no count and the pass
copies) reads the raw per-pixel sample count `n = acc[5 * pix + 3]` and never writes depth. With `tol =
globals.density.z`, a pixel `p` with geometry and `n > 0` is an *edge pixel* if at least one of its 8
neighbours is empty or has depth `> d_p * (1 + 2 * tol)`; other pixels are copied bit for bit. The reference
count `n_ref` is the mean raw count of the *interior* pixels (non-edge, geometry, raw count > 0, depth within
`2 * tol * d_p` of `d_p`) in the 5x5 window; with fewer than 3 such pixels `p` is unchanged. Then
`alpha = clamp(n / n_ref, 0, 1)` and the colour becomes `alpha * C_p + (1 - alpha) * C_behind`, where
`C_behind` is the mean over exactly the neighbours that made `p` an edge pixel: their linear colour when
farther, the chain background colour when empty. Hole-filled pixels have count 0 and are never blended. All
arithmetic is in linear light and independent of the frame counter.

### 7.8 Diagnostics

- `Probe`: batched random access. Queries `(object, leaf, j)` or `(object, node, k)` in any order
  return `PointEval` records (position, normal, colour, size, integer address fields, seed).
- Capture: one frame through the `CAPTURE` variant returns the per-sample address + pixel stream.
- `FrameStats`: requested, issued, valid (capture frames), proxy, items, overflow, visible pixels,
  budget scale, per-pass GPU timestamps, ledger live/peak bytes.
- Target readbacks: raw depth/colour before resolve, resolved colour/depth, final rgba8.

### 7.9 Public API

```rust
SceneBuffers::with_capacity(ctx, SceneCapacity)      begin_atlas(ctx, Arc<Atlas>) -> AtlasUpload
pump_uploads(ctx, byte_budget) -> u64                add_atlas(ctx, &Atlas) -> AtlasHandle (blocking convenience)
add_words / update_words / set_objects / set_globals
Kernel::new(ctx, KernelConfig { width, height, mode: RasterMode::{Fast, Hq}, work_item_capacity, capture_capacity })
Kernel::render(ctx, &SceneBuffers, &FrameParams)     Kernel::post_chain_mut() -> &mut PostChain
Kernel::read_pixels(ctx) -> Vec<u8>                  Kernel::stats(ctx) -> FrameStats
Kernel::capture(ctx, &SceneBuffers, &FrameParams) -> Vec<CaptureRecord>
Kernel::set_program(group, shape_hash, wgsl_body)    // specialized pipeline, compiled off the frame thread
```

## 8. pck-script

One script per object, two blocks, both optional:

```
param swirl = 1.6;                       // named scalars/vectors, packed into p0..p7, tweenable
fn quintic(x) = x*x*x*(x*(x*6-15)+10);   // pure inline functions

timeline {                               // host side, async, object-local clock
  loop {
    wait 0.5;
    morph "diamond" over 3.2;            // awaits the asset and the transport, then tweens t 0 -> 1
    tween swirl to 3.0 over 1.0 ease cubic;
    par { { wait 1; } { signal "beat"; } }   // concurrent branches, joins all
    await "beat";                        // cross-object signals
  }
}

point {                                  // GPU side, runs per sample
  let l = clamp(t * 1.55 - seed.w * 0.55, 0, 1);
  let e = quintic(l);
  pos = mix(a.pos, b.pos, e) + seed.xyz * sin(e * PI) * 0.1;
  color = mix(a.color, b.color, e);
}
```

- `compile(src) -> Result<CompiledScript, ScriptError>`; `CompiledScript { params, timeline, point: PointProgram { code, pool, shape_hash, uses_b, bound } }`.
  `code` is the shape program (literals moved to `pool` by `isa::split_constants`): scripts that
  differ only in literals share a `shape_hash` and therefore one specialized GPU pipeline.
- Builtin functions are table-driven: every `isa::OPS` row whose `result` is not `None` is callable
  by its name with `operands` arguments and the result type its `ResultKind` gives. Friendly names
  (`dot`, `cross`, `length`, `normalize`, `noise`, `curl`, `hash`, `saturate`, `quintic`, ...) are
  prelude functions written in the DSL. The compiler has no per-op code.
  Errors carry line and column.
- Point block inputs: `a.pos a.normal a.color a.alpha b.pos b.normal b.color b.alpha seed t time u_atom u_point`,
  params by name, `PI`, `TAU`. Outputs: `pos normal color alpha`. Types: scalar, vec2, vec3, vec4;
  scalars broadcast. Builtins are exactly the ISA ops plus prelude functions written in the DSL.
  When a `point` block assigns at least one of `pos`, `normal`, `color`, `alpha`, the outputs it never
  mentions take the default morph: `pos` and `color` are blended `mix(a.*, b.*, t)` and `normal` is
  `normalize(mix(a.normal, b.normal, t))`, falling back to the source normal when the blend is
  degenerate. `alpha` shares its register with `color`: it is blended only when `color` is unassigned
  too, otherwise it keeps its entry value. `pos.w`, `normal.w` and `size` keep their entry values. A
  block that assigns none of the four compiles as before.
- Timeline statements: `wait`, `morph .. over .. [ease ..]`, `set`, `tween .. to .. over .. [ease ..]`,
  `loop`, `repeat n`, `par`, `spawn`, `load`, `signal`, `await`, `speed`, plus transform targets
  `position`, `rotation` (euler degrees), `scale`.
- Runtime: a deterministic frame-stepped executor. Each object is an independent task with its own
  virtual clock and time scale. `step(dt)` advances every task; nothing blocks. Long work (import,
  bake, transport) runs on a thread pool and completes through handles the tasks await.

## 9. pck-engine and pck-cli

- Scene file (TOML): `version = 1` (anything else is a typed error), `[assets.<id>]` (`path` or
  `proc`, bake options), `[[object]]` (`source`, `points`, `blend`, `script` or `script_file`,
  transform, `fit`, `level`), `[camera]`, `[render]`.
- `Engine::new`, `load_scene`, `step(dt)`, `render`, `read_pixels`, `stats`, `probe`, `capture`.
- Canonical morph states: `t <= 0` renders the pure source field; `t >= 1` completes the morph in
  the same step (target becomes source, identity map composed, `t = 0`), so a morph at `t = 1` and
  the settled object are the same GPU state.
- Async jobs (import, bake, transport) run on a worker pool; completions are delivered to the
  script runtime at step boundaries. Uploads are pumped with a per-frame byte budget; the frame
  thread never waits on a job. `EventLog` records the step at which each completion and signal was
  delivered; replaying a log delivers them at the same steps, giving bit-identical script state.
- Per-object LOD level is chosen so a node receives about 1,024 samples, or fixed by `level`.
- Counts are always reported as three separate numbers: logical points, resident prims, samples per frame.
- Frame delivery of real-time loops (viewer, benchmarks, the G5 suite). Two shipping defaults,
  both switchable: the command line raises the process to the High priority class
  (`--priority normal` opts out: no OS call, the inherited class is kept), and frames start on an even time grid of `render.max_fps` per
  second (default 250, a 4 ms grid; `0` free-runs; `pace::Cadence` sleeps, it never busy-waits, and restarts
  the grid after a stall instead of bursting; when 16 of the last 24 frames were late (`pace::LATE_FRAMES`) it moves to the next whole multiple of the interval, as a display at half rate does, and moves
  back after a 240-frame window in which at least 95% of the frames would comfortably fit the faster
  grid; if the faster grid fails again within one window the number of windows required doubles, up
  to 8. The return must not need every frame to be fast: on a slow grid a lightly loaded graphics card
  lowers its clock, which makes frames slower still and would hold the cadence at half rate). Frames of one or two milliseconds are otherwise at
  the mercy of every preemption on a busy desktop; even delivery matters more than peak rate.
  Pacing changes when a frame starts, not what it does. GPU frame times are measured inside frames but are not independent of load and cadence (a lightly loaded card lowers its clock); every benchmark reports its free-running numbers
  next to the paced ones. Offline rendering of image sequences is never paced.
- Background work (import, bake, transport) runs in one engine-owned rayon pool at the lowest thread
  priority, sized `allowed CPUs - 2` where the allowed CPUs are the process's affinity mask
  (`os::allowed_cpus`), so jobs do not oversubscribe a confined process or preempt the frame thread.
  The command-line binary uses mimalloc so gigabyte allocations on worker threads do not contend with
  the frame thread on the process heap. An application embedding `pck-engine` can configure its
  own allocator the same way.
- The frame path is allocation-free on the engine side in the steady state: object records are
  cached per object and patched in place (only the phase, time, parameters and energy change per
  frame), the kernel creates no bind group or buffer per frame and encodes a fast-mode frame in
  four compute passes, and `Runtime::step` resumes sleeping tasks with a few arithmetic
  operations and asks the host about a waiting task only after a delivery.
- Mechanism toggles for measured ablations (all independent fields of `[render]`): sampler order
  (`owen` | `hashed`), transport mode, execution tier (`jit` | `vm`), budget allocation
  (`exact` | `rounded`), identity maps, work-item enumeration (`leaf` | `ordinal`),
  facing-consistent accumulation, coverage resolve.
- Viewer picking is pixel-exact for the sample records of one capture frame: `Engine::pick_exact(x, y)` runs one capture frame of the current state (no step, the last presented frame's camera and counter) and reduces the records on the pixel (else within 3 px, `PICK_RADIUS_PX`) by nearest depth, equal masked depths going to the lower object. A truncated capture (valid samples beyond the capture capacity) is an error, not a pick. It is not the visibility buffer of the displayed frame. One pick costs one extra capture frame; it is used on click only.
- `pck view | render | bench | verify | convert | info`. `view`, `render`, `bench` and `verify` use the same pipeline.
