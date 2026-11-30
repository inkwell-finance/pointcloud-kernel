//! GPU ABI layout tests: Rust `#[repr(C)]` records against naga's reflection of the generated WGSL.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::*;
use pck_core::hash;
use std::mem::size_of;

#[test]
fn rust_sizes() {
    assert_eq!(size_of::<GpuPrim>(), 64);
    assert_eq!(size_of::<GpuFragment>(), 16);
    assert_eq!(size_of::<GpuAtom>(), 32);
    assert_eq!(size_of::<GpuObject>(), 496);
    assert_eq!(size_of::<GpuGlobals>(), 304);
    assert_eq!(size_of::<GpuWorkItem>(), 16);
    assert_eq!(size_of::<GpuGroupParams>(), 16);
}

#[test]
fn wgsl_structs_match_rust_layout() {
    let module = naga::front::wgsl::parse_str(&wgsl_prelude()).unwrap();
    let structs = abi_structs();
    assert_eq!(structs.len(), 7);
    for (name, size, layout) in structs {
        let ty = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("type {name} missing"))
            .1;
        let naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("{name} is not a struct");
        };
        assert_eq!(*span as usize, size, "{name} span");
        assert_eq!(members.len(), layout.len(), "{name} member count");
        for (m, (fname, offset, fsize)) in members.iter().zip(layout) {
            assert_eq!(m.name.as_deref(), Some(fname), "{name} member name");
            assert_eq!(m.offset as usize, offset, "{name}.{fname} offset");
            let msize = module.types[m.ty].inner.size(module.to_ctx());
            assert_eq!(msize as usize, fsize, "{name}.{fname} size");
        }
    }
}

#[test]
fn prelude_bindings_and_hash_validate() {
    let src = format!("{}{}{}", wgsl_prelude(), WGSL_SCENE_BINDINGS, hash::WGSL);
    let module = naga::front::wgsl::parse_str(&src).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
}
