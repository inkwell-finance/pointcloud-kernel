//! GPU ABI: single source of truth for Rust and WGSL struct layouts and constants.

use bytemuck::Zeroable;

/// Declares a `#[repr(C)]` Pod struct and its WGSL twin from a single declaration.
///
/// Besides the struct it generates `WGSL_NAME`, `wgsl()` (the WGSL struct text) and
/// `layout()` (field name, byte offset, byte size). Usable from downstream crates that
/// depend on `pck-core` (named `pck_core`) without a direct `bytemuck` dependency.
/// Fields must be laid out without padding.
///
/// ```
/// pck_core::gpu_struct! {
///     /// Example record.
///     pub struct Example as "Example" {
///         /// Position.
///         pub p: [f32; 3] => "vec3<f32>",
///         /// Id.
///         pub id: u32 => "u32",
///     }
/// }
/// assert_eq!(std::mem::size_of::<Example>(), 16);
/// assert_eq!(Example::wgsl(), "struct Example {\n    p: vec3<f32>,\n    id: u32,\n}\n");
/// assert_eq!(Example::layout()[1], ("id", 12, 4));
/// ```
#[macro_export]
macro_rules! gpu_struct {
    (
        $(#[$meta:meta])*
        pub struct $name:ident as $wgsl_name:literal {
            $(
                $(#[$fmeta:meta])*
                pub $field:ident : $ty:ty => $wty:literal
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(
            Clone,
            Copy,
            Debug,
            PartialEq,
            $crate::bytemuck::Pod,
            $crate::bytemuck::Zeroable
        )]
        #[bytemuck(crate = "pck_core::bytemuck")]
        pub struct $name {
            $(
                $(#[$fmeta])*
                pub $field: $ty,
            )*
        }

        impl $name {
            /// Name of the WGSL struct mirroring this type.
            pub const WGSL_NAME: &'static str = $wgsl_name;

            /// WGSL struct definition mirroring this type, one field per line.
            pub fn wgsl() -> String {
                let mut s = String::new();
                s.push_str("struct ");
                s.push_str($wgsl_name);
                s.push_str(" {\n");
                $(
                    s.push_str("    ");
                    s.push_str(stringify!($field));
                    s.push_str(": ");
                    s.push_str($wty);
                    s.push_str(",\n");
                )*
                s.push_str("}\n");
                s
            }

            /// `(field name, byte offset, byte size)` of every field in declaration order.
            pub fn layout() -> Vec<(&'static str, usize, usize)> {
                vec![
                    $((
                        stringify!($field),
                        ::core::mem::offset_of!($name, $field),
                        ::core::mem::size_of::<$ty>(),
                    ),)*
                ]
            }
        }
    };
}

/// Declares `u32` constants and a table used to emit WGSL.
macro_rules! u32_consts {
    ($($name:ident = $val:expr),* $(,)?) => {
        $(
            #[doc = concat!("ABI constant `", stringify!($name), "` (shared with WGSL).")]
            pub const $name: u32 = $val;
        )*
        const U32_CONSTS: &[(&str, u32)] = &[$((stringify!($name), $name)),*];
    };
}

/// Declares `f32` constants and a table used to emit WGSL.
macro_rules! f32_consts {
    ($($name:ident = $val:expr),* $(,)?) => {
        $(
            #[doc = concat!("ABI constant `", stringify!($name), "` (shared with WGSL).")]
            pub const $name: f32 = $val;
        )*
        const F32_CONSTS: &[(&str, f32)] = &[$((stringify!($name), $name)),*];
    };
}

u32_consts! {
    NONE = 0xFFFF_FFFF,
    PRIM_SURFEL = 1 << 31,
    ITEM_PROXY = 1 << 31,
    ITEM_SAMPLES = 2048,
    WORKGROUP_SIZE = 128,
    SAMPLES_PER_THREAD = 16,
    GROUP_ROW = 1024,
    MAX_GROUPS = 64,
    MAX_NODE_SAMPLES = 1 << 24,
    VM_REGS = 32,
    VM_MAX_STEPS = 512,
    OBJ_MORPHING = 1,
    OBJ_TWO_SIDED = 2,
    OBJ_UNLIT = 4,
    BLEND_OPAQUE = 0,
    BLEND_ADDITIVE = 1,
    GLOBAL_PROGRESSIVE = 1,
    GLOBAL_HASHED_SAMPLER = 2,
    GLOBAL_ROUNDED_BUDGET = 4,
    GLOBAL_PLAIN_TOLERANCE = 8,
    GLOBAL_ORDINAL_ITEMS = 16,
    // Reserved, always 0; shaders use it as a value the compiler cannot prove to be zero, which
    // keeps error-free floating-point transformations from being simplified away.
    GLOBAL_FP_OPAQUE_ZERO = 1 << 31,
    ITEM_SAMPLES_ORDINAL = 1024,
    SAMPLES_PER_THREAD_ORDINAL = 8,
    STAT_REQUESTED = 0,
    STAT_ISSUED = 1,
    STAT_ITEMS = 2,
    STAT_OVERFLOW = 3,
    STAT_VALID = 4,
    STAT_PROXY = 5,
    STAT_SCALE_BITS = 6,
    STAT_VISIBLE = 7,
    BUDGET_BLOCK = 64,
    COUNTER_GROUP_COUNT = 8,
    COUNTER_GROUP_BASE = 72,
    COUNTER_GROUP_CURSOR = 136,
    COUNTER_WORDS = 200,
    PRIM_PAGE_SHIFT = 24,
    PRIM_PAGE_PRIMS = 1 << PRIM_PAGE_SHIFT,
    PRIM_PAGES = 4,
    PRIM_LINEAR_RGB9E5 = 1 << 24,
}

f32_consts! {
    ENERGY_SCALE = 4096.0,
    ACC_SCALE = 65535.0,
}

gpu_struct! {
    /// One renderable primitive: a triangle or a surfel (64 bytes).
    pub struct GpuPrim as "Prim" {
        /// Triangle vertex 0 / surfel center.
        pub p0: [f32; 3] => "vec3<f32>",
        /// Packed color of vertex 0.
        pub c0: u32 => "u32",
        /// Triangle edge `p1 - p0` / surfel first tangent half-axis.
        pub e1: [f32; 3] => "vec3<f32>",
        /// Packed color of vertex 1.
        pub c1: u32 => "u32",
        /// Triangle edge `p2 - p0` / surfel second tangent half-axis.
        pub e2: [f32; 3] => "vec3<f32>",
        /// Packed color of vertex 2.
        pub c2: u32 => "u32",
        /// Octahedral normal of vertex 0 (surfel normal).
        pub n0: u32 => "u32",
        /// Octahedral normal of vertex 1.
        pub n1: u32 => "u32",
        /// Octahedral normal of vertex 2.
        pub n2: u32 => "u32",
        /// Bits 0..24: packed `[a0, a1, a2]` vertex alphas (`u8` each).
        /// Bit 24 (`PRIM_LINEAR_RGB9E5`): `1` = linear `RGB9E5` colors; `0` = legacy `sRGB8`.
        pub flags: u32 => "u32",
    }
}

gpu_struct! {
    /// A slice of a primitive's surface mass assigned to a leaf atom (16 bytes).
    pub struct GpuFragment as "Fragment" {
        /// Atlas-local prim index; bit 31 (`PRIM_SURFEL`) set for surfels.
        pub prim: u32 => "u32",
        /// Start of the covered mass sub-range, `0 <= s0 < s1 <= 1`.
        pub s0: f32 => "f32",
        /// End of the covered mass sub-range.
        pub s1: f32 => "f32",
        /// Cumulative mass fraction inside the leaf atom at the end of this fragment.
        pub cdf_end: f32 => "f32",
    }
}

gpu_struct! {
    /// One node of the atom hierarchy, leaf or inner (32 bytes).
    pub struct GpuAtom as "Atom" {
        /// Bounding sphere center in atlas-local space.
        pub center: [f32; 3] => "vec3<f32>",
        /// Bounding sphere radius.
        pub radius: f32 => "f32",
        /// First atlas-local fragment of this node.
        pub frag_start: u32 => "u32",
        /// Number of fragments of this node.
        pub frag_count: u32 => "u32",
        /// Atlas-local prim index of the node's proxy surfel.
        pub proxy_prim: u32 => "u32",
        /// Normal cone: octahedral mean normal and cos half-angle; `0xFFFFFFFF` = none.
        pub cone: u32 => "u32",
    }
}

gpu_struct! {
    /// Per-object GPU record (496 bytes).
    pub struct GpuObject as "Object" {
        /// Atlas A local to world.
        pub model_a: [[f32; 4]; 4] => "mat4x4<f32>",
        /// Atlas B local to world.
        pub model_b: [[f32; 4]; 4] => "mat4x4<f32>",
        /// Atlas A normal matrix `(M^-1)^T` (upper-left 3x3 as 3 `vec4` columns).
        pub norm_a: [[f32; 4]; 3] => "mat3x4<f32>",
        /// Atlas B normal matrix `(M^-1)^T` (upper-left 3x3 as 3 `vec4` columns).
        pub norm_b: [[f32; 4]; 3] => "mat3x4<f32>",
        /// Script parameters p0..p7.
        pub params: [[f32; 4]; 8] => "array<vec4<f32>, 8>",
        /// Atlas A: prim_base, frag_base, atom_base, atoms_log2.
        pub atlas_a: [u32; 4] => "vec4<u32>",
        /// Atlas B (equal to A when not morphing).
        pub atlas_b: [u32; 4] => "vec4<u32>",
        /// perm_base (`NONE` = identity), seed, program_pc, program_len.
        pub ids: [u32; 4] => "vec4<u32>",
        /// first_instance, level, instance_count, points_per_atom_log2.
        pub lod: [u32; 4] => "vec4<u32>",
        /// group, blend, flags, ident_base (`NONE` = identity).
        pub mode: [u32; 4] => "vec4<u32>",
        /// `const_base` (`NONE` = no constant pool), three reserved words.
        pub ext: [u32; 4] => "vec4<u32>",
        /// morph_t, time, density_scale, max_displacement.
        pub anim: [f32; 4] => "vec4<f32>",
        /// leaf_area_a, leaf_area_b, point_size_px, energy.
        pub shade: [f32; 4] => "vec4<f32>",
        /// World bounding sphere xyz, r of everything the object can draw.
        pub bound: [f32; 4] => "vec4<f32>",
    }
}

gpu_struct! {
    /// Per-frame global uniforms (304 bytes).
    pub struct GpuGlobals as "Globals" {
        /// World to view.
        pub view: [[f32; 4]; 4] => "mat4x4<f32>",
        /// View to clip.
        pub proj: [[f32; 4]; 4] => "mat4x4<f32>",
        /// World to clip.
        pub view_proj: [[f32; 4]; 4] => "mat4x4<f32>",
        /// Camera position xyz, time.
        pub cam_pos: [f32; 4] => "vec4<f32>",
        /// Width, height, focal_px, near.
        pub viewport: [f32; 4] => "vec4<f32>",
        /// World direction to the light xyz, ambient.
        pub light: [f32; 4] => "vec4<f32>",
        /// target_spp, proxy_px, hq_depth_tolerance, edl_strength.
        pub density: [f32; 4] => "vec4<f32>",
        /// object_count, instance_count, frame, flags.
        pub counts: [u32; 4] => "vec4<u32>",
        /// work_item_capacity, sample_budget, group_count, scramble_seed.
        pub caps: [u32; 4] => "vec4<u32>",
        /// `instance_capacity`, `block_capacity`, `capture_capacity`, prim page shift (0 = `PRIM_PAGE_SHIFT`).
        pub budget: [u32; 4] => "vec4<u32>",
    }
}

gpu_struct! {
    /// One unit of sampling work (16 bytes).
    pub struct GpuWorkItem as "WorkItem" {
        /// Object index; bit 31 (`ITEM_PROXY`) samples the node proxy.
        pub object: u32 => "u32",
        /// Node index inside the object's LOD level.
        pub node: u32 => "u32",
        /// Tile index inside the node's (residue block, iteration block) grid; see
        /// `ARCHITECTURE.md` section 7.5 (`tile = rb + RB * ib`).
        pub tile: u32 => "u32",
        /// Total samples this node draws this frame.
        pub m: u32 => "u32",
    }
}

gpu_struct! {
    /// Parameters of a per-group pass (16 bytes).
    pub struct GpuGroupParams as "GroupParams" {
        /// Group index.
        pub group: u32 => "u32",
        /// Pass kind selector.
        pub pass_kind: u32 => "u32",
        /// Padding.
        pub pad0: u32 => "u32",
        /// Padding.
        pub pad1: u32 => "u32",
    }
}

fn identity() -> [[f32; 4]; 4] {
    glam::Mat4::IDENTITY.to_cols_array_2d()
}

fn identity_3x4() -> [[f32; 4]; 3] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
}

impl Default for GpuObject {
    fn default() -> Self {
        let mut o: GpuObject = Zeroable::zeroed();
        o.model_a = identity();
        o.model_b = identity();
        o.norm_a = identity_3x4();
        o.norm_b = identity_3x4();
        o.ids[0] = NONE;
        o.mode[3] = NONE;
        o.ext[0] = NONE;
        o.anim[2] = 1.0;
        o
    }
}

impl Default for GpuGlobals {
    fn default() -> Self {
        let mut g: GpuGlobals = Zeroable::zeroed();
        g.view = identity();
        g.proj = identity();
        g.view_proj = identity();
        g
    }
}

/// The scene bind group (group 0) declarations shared by every shader.
///
/// Prims live in `PRIM_PAGES` page buffers of `PRIM_PAGE_PRIMS` prims (one storage binding
/// cannot exceed 2^31 - 4 bytes); `load_prim` resolves a global prim index. The page shift is
/// `globals.budget.w`, where 0 means `PRIM_PAGE_SHIFT` (tests shrink pages to exercise paging).
pub const WGSL_SCENE_BINDINGS: &str = "@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> objects: array<Object>;
@group(0) @binding(2) var<storage, read> atoms: array<Atom>;
@group(0) @binding(3) var<storage, read> fragments: array<Fragment>;
@group(0) @binding(4) var<storage, read> prims0: array<Prim>;
@group(0) @binding(5) var<storage, read> words: array<u32>;
@group(0) @binding(6) var<storage, read> prims1: array<Prim>;
@group(0) @binding(7) var<storage, read> prims2: array<Prim>;
@group(0) @binding(8) var<storage, read> prims3: array<Prim>;

fn load_prim(i: u32) -> Prim {
    var shift = globals.budget.w;
    if (shift == 0u) {
        shift = PRIM_PAGE_SHIFT;
    }
    let slot = i & ((1u << shift) - 1u);
    var p: Prim;
    switch (i >> shift) {
        case 1u: {
            p = prims1[slot];
        }
        case 2u: {
            p = prims2[slot];
        }
        case 3u: {
            p = prims3[slot];
        }
        default: {
            p = prims0[slot];
        }
    }
    return p;
}
";

/// Every GPU struct as `(WGSL name, size_of, layout())`, for tests and tools.
#[allow(clippy::type_complexity)]
pub fn abi_structs() -> Vec<(&'static str, usize, Vec<(&'static str, usize, usize)>)> {
    use std::mem::size_of as sz;
    vec![
        (GpuPrim::WGSL_NAME, sz::<GpuPrim>(), GpuPrim::layout()),
        (
            GpuFragment::WGSL_NAME,
            sz::<GpuFragment>(),
            GpuFragment::layout(),
        ),
        (GpuAtom::WGSL_NAME, sz::<GpuAtom>(), GpuAtom::layout()),
        (GpuObject::WGSL_NAME, sz::<GpuObject>(), GpuObject::layout()),
        (
            GpuGlobals::WGSL_NAME,
            sz::<GpuGlobals>(),
            GpuGlobals::layout(),
        ),
        (
            GpuWorkItem::WGSL_NAME,
            sz::<GpuWorkItem>(),
            GpuWorkItem::layout(),
        ),
        (
            GpuGroupParams::WGSL_NAME,
            sz::<GpuGroupParams>(),
            GpuGroupParams::layout(),
        ),
    ]
}

/// WGSL constants and struct definitions for the whole ABI.
pub fn wgsl_prelude() -> String {
    let mut s = String::new();
    for (name, v) in U32_CONSTS {
        s.push_str(&format!("const {name}: u32 = {v}u;\n"));
    }
    for (name, v) in F32_CONSTS {
        s.push_str(&format!("const {name}: f32 = {v:?};\n"));
    }
    s.push_str(&GpuPrim::wgsl());
    s.push_str(&GpuFragment::wgsl());
    s.push_str(&GpuAtom::wgsl());
    s.push_str(&GpuObject::wgsl());
    s.push_str(&GpuGlobals::wgsl());
    s.push_str(&GpuWorkItem::wgsl());
    s.push_str(&GpuGroupParams::wgsl());
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prelude_contents() {
        let p = wgsl_prelude();
        assert!(p.contains("const NONE: u32 = 4294967295u;\n"));
        assert!(p.contains("const PRIM_SURFEL: u32 = 2147483648u;\n"));
        assert!(p.contains("const COUNTER_WORDS: u32 = 200u;\n"));
        assert!(p.contains("const ENERGY_SCALE: f32 = 4096.0;\n"));
        assert!(p.contains("struct Fragment {\n    prim: u32,\n    s0: f32,\n"));
        assert!(p.contains("    params: array<vec4<f32>, 8>,\n"));
    }

    #[test]
    fn defaults() {
        let o = GpuObject::default();
        assert_eq!(o.ids[0], NONE);
        assert_eq!(o.mode[3], NONE);
        assert_eq!(o.anim, [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(o.model_a[2][2], 1.0);
        assert_eq!(o.model_b[3][3], 1.0);
        assert_eq!(o.norm_a[2][2], 1.0);
        assert_eq!(o.norm_b[2][2], 1.0);
        assert_eq!(GpuGlobals::default().view_proj[1][1], 1.0);
        assert_eq!(GpuGlobals::default().counts, [0; 4]);
    }
}
