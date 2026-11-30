//! Tier 5 white-box adversarial GPU tests:
//! - BUG-1: `point.wgsl` unscripted morph `mt == 1.0` exact endpoint parity vs CPU/ISA
//! - BUG-2: `Engine::add_object` validation parity with `SceneDesc::validate`
//! - Single-sided mirrored PLY (`two_sided = false`) GPU front/back culling
//! - Multi-node mixed `det < 0` + textured + surfel `FastGpu` vs `StrictDeterministic`
//! - Isolated uniform `[1, 1, 1, 255]` patch & HDR `PRIM_LINEAR_RGB9E5` + `TonemapDesc::{Filmic, Exposure}`
//! - `Kernel::resize(0, 0)` typed error & invalid-input safety

mod e2e;

use std::collections::BTreeMap;

use e2e::tier5::{
    make_obj, ok, prim, quad_atlas, render_one, single_leaf_atlas, small_kernel, test_globals,
};
use glam::{Mat4, Vec3};
use pck_bake::{bake_asset, BakeOptions};
use pck_core::abi::{GpuGlobals, GpuObject, NONE, OBJ_MORPHING};
use pck_core::asset::{Geometry, Material, MeshData, Node, PointData, SceneAsset, Texture};
use pck_core::isa;
use pck_core::math::{pack_prim_linear_flags, pack_rgb9e5, pack_rgba8, srgb_to_linear};
use pck_core::reference::{eval_address, RefObject};
use pck_core::MathProfile;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{
    AssetDesc, BlendDesc, CameraDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc,
};
use pck_gpu::kernel::{Blend, RasterMode};
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::probe::Probe;
use pck_gpu::records::GpuProbeQuery;
use pck_gpu::{ContextOptions, GpuContext, SceneBuffers, ShaderComposer};
use pck_io::Registry;

#[test]
fn t5_gpu_01_unscripted_morph_t1_matches_cpu_and_isa_bitwise() -> Result<(), String> {
    let ctx = ok(GpuContext::new_blocking(&ContextOptions::default()), "ctx")?;
    let a_prim = prim(
        [1_000_000.0, -1_000_000.0, 1_000_000.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        pack_rgba8([255, 0, 0, 255]),
        [0.0, 0.0, 1.0],
        0,
    );
    let b_prim = prim(
        [0.12345679, 0.00012345679, 0.0009876543],
        [0.001, 0.0, 0.0],
        [0.0, 0.001, 0.0],
        pack_rgba8([1, 2, 3, 255]),
        [0.0, 1.0, 0.0],
        0,
    );
    let atlas_a = single_leaf_atlas(vec![a_prim]);
    let atlas_b = single_leaf_atlas(vec![b_prim]);
    let mut prog = Vec::new();
    let swz = isa::op_by_name("swizzle").ok_or_else(|| "swizzle missing".to_string())?;
    let mix_op = isa::op_by_name("mix").ok_or_else(|| "mix missing".to_string())?;
    isa::encode(swz, 16, &[7], &[0], &mut prog);
    isa::encode(mix_op, 0, &[0, 3, 16], &[], &mut prog);
    isa::encode(mix_op, 1, &[1, 4, 16], &[], &mut prog);
    isa::encode(mix_op, 2, &[2, 5, 16], &[], &mut prog);

    let mut scene = ok(SceneBuffers::new(&ctx), "scene")?;
    let ha = ok(scene.add_atlas(&ctx, &atlas_a), "add_atlas a")?;
    let hb = ok(scene.add_atlas(&ctx, &atlas_b), "add_atlas b")?;
    let words: Vec<u32> = std::iter::once(0u32).chain(prog.iter().copied()).collect();
    let base = ok(scene.add_words(&ctx, &words), "add_words")?;

    let obj_unscripted = GpuObject {
        atlas_a: ha.as_abi(),
        atlas_b: hb.as_abi(),
        lod: [0, 0, 1, 10],
        ids: [base, 17, base + 1, 0],
        mode: [0, 0, OBJ_MORPHING, NONE],
        anim: [1.0, 0.0, 1.0, 0.0],
        ..GpuObject::default()
    };
    let obj_isa = GpuObject {
        ids: [base, 17, base + 1, prog.len() as u32],
        ..obj_unscripted
    };
    ok(
        scene.set_objects(&ctx, &[obj_unscripted, obj_isa]),
        "set_objects",
    )?;
    scene.set_globals(&ctx, &GpuGlobals::default());

    let probe = ok(Probe::new(&ctx, &scene, &ShaderComposer::new()), "probe")?;
    let qs = vec![
        GpuProbeQuery {
            object: 0,
            a: 0,
            b: 13,
            flags: 0,
        },
        GpuProbeQuery {
            object: 1,
            a: 0,
            b: 13,
            flags: 0,
        },
    ];
    let out = ok(probe.run(&ctx, &scene, &qs), "probe run")?;
    let ref_obj = RefObject {
        object: &obj_unscripted,
        atlas_a: &atlas_a,
        atlas_b: &atlas_b,
        words: &words,
    };
    let cpu = ok(eval_address(&ref_obj, 0, 13, None), "eval_address")?;
    for k in 0..3 {
        assert_eq!(
            out[0].pos[k].to_bits(),
            cpu.pos[k].to_bits(),
            "unscripted mt=1.0 pos[{k}] drifted: gpu {} vs cpu {}",
            out[0].pos[k],
            cpu.pos[k]
        );
        assert_eq!(
            out[0].pos[k].to_bits(),
            out[1].pos[k].to_bits(),
            "unscripted vs ISA mix mismatch on axis {k}"
        );
        assert!(
            (out[0].color[k] - cpu.color[k]).abs() <= 1e-7,
            "unscripted mt=1.0 color[{k}] drifted: gpu {} vs cpu {}",
            out[0].color[k],
            cpu.color[k]
        );
    }
    Ok(())
}

#[test]
fn t5_gpu_02_engine_add_object_enforces_validation_rules() -> Result<(), String> {
    let ctx = ok(GpuContext::new_blocking(&ContextOptions::default()), "ctx")?;
    let mut assets = BTreeMap::new();
    assets.insert(
        "s".to_string(),
        AssetDesc {
            proc: Some("sphere".to_string()),
            ..AssetDesc::default()
        },
    );
    let scene = SceneDesc {
        version: 1,
        assets,
        objects: vec![ObjectDesc {
            name: "base".to_string(),
            source: "s".to_string(),
            q: Some(4),
            ..ObjectDesc::default()
        }],
        render: RenderDesc {
            width: 32,
            height: 32,
            atoms_log2: 6,
            ..RenderDesc::default()
        },
        camera: CameraDesc::default(),
    };
    ok(scene.validate(), "base scene validate")?;
    let mut eng = ok(Engine::new(ctx, scene, EngineOptions::default()), "engine")?;
    ok(eng.settle(10_000), "settle")?;

    let mk = |name: &str| ObjectDesc {
        name: name.into(),
        source: "s".into(),
        ..Default::default()
    };
    let invalid = [
        ObjectDesc {
            scale: [0.0, 1.0, 1.0],
            ..mk("z")
        },
        ObjectDesc {
            q: Some(32),
            ..mk("q")
        },
        ObjectDesc {
            level: Some(7),
            ..mk("l")
        },
        ObjectDesc {
            position: [f32::NAN, 0.0, 0.0],
            ..mk("n")
        },
        ObjectDesc {
            energy: -1.0,
            ..mk("e")
        },
        ObjectDesc {
            fit: Some(0.0),
            ..mk("f")
        },
        ObjectDesc {
            script: Some("timeline { morph \"missing\" over 1; }".into()),
            ..mk("m")
        },
    ];
    for desc in invalid {
        let name = desc.name.clone();
        assert!(
            eng.add_object(desc).is_err(),
            "Engine::add_object must reject invalid object `{name}` just like SceneDesc::validate"
        );
    }
    Ok(())
}

#[test]
fn t5_gpu_03_single_sided_mirrored_ply_renders_front_and_culls_back() -> Result<(), String> {
    let ctx = ok(GpuContext::new_blocking(&ContextOptions::default()), "ctx")?;
    let tmp = e2e::TempDir::new("t5_mirror_ply");
    let mesh = MeshData {
        name: "quad".to_string(),
        positions: vec![
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        normals: None,
        colors: Some(vec![[220, 60, 60, 255]; 4]),
        uvs: None,
        material: None,
        weight: 1.0,
    };
    let mirrored = SceneAsset {
        meshes: vec![mesh],
        nodes: vec![Node {
            name: "mirrored".to_string(),
            parent: None,
            local: Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
            geometry: vec![Geometry::Mesh(0)],
        }],
        ..SceneAsset::default()
    };
    let ply_path = tmp.join("mirrored.ply");
    let reg = Registry::with_defaults();
    ok(reg.export(&mirrored, &ply_path), "export mirrored ply")?;
    let re = ok(
        reg.import(&ply_path, &Default::default()),
        "import mirrored ply",
    )?;
    let atlas = ok(
        bake_asset(
            &re,
            &BakeOptions {
                atoms_log2: 4,
                ..BakeOptions::default()
            },
        ),
        "bake mirrored ply",
    )?;
    let mut scene = ok(SceneBuffers::new(&ctx), "scene")?;
    let h = ok(scene.add_atlas(&ctx, &atlas), "atlas")?;
    let obj = make_obj(h, 16, 10, atlas.total_area as f32 / 16.0, 1.0);
    ok(scene.set_objects(&ctx, &[obj]), "set_objects")?;
    let mut kernel = small_kernel(&ctx, &scene, 64, MathProfile::FastGpu)?;

    let mut render_dir = |eye_z: f32| -> Result<(usize, u32), String> {
        let g = test_globals(64, 64, eye_z, 4.0);
        render_one(
            &mut kernel,
            &ctx,
            &scene,
            g,
            Blend::Opaque,
            RasterMode::Fast,
            16,
        )?;
        let depth = ok(kernel.read_resolved_depth(&ctx), "depth")?;
        let st = ok(kernel.stats(&ctx), "stats")?;
        Ok((depth.iter().filter(|&&d| d > 0.0).count(), st.issued))
    };
    let (front_cov, front_issued) = render_dir(2.5)?;
    let (back_cov, back_issued) = render_dir(-2.5)?;
    assert!(
        front_cov > 400 && front_issued > 0,
        "front failed: cov={front_cov} issued={front_issued}"
    );
    assert_eq!((back_cov, back_issued), (0, 0), "back face was not culled");
    Ok(())
}

#[test]
fn t5_gpu_04_multinode_mixed_det_textured_surfel_strict_vs_fast_parity() -> Result<(), String> {
    let ctx = ok(GpuContext::new_blocking(&ContextOptions::default()), "ctx")?;
    let tex_mesh = MeshData {
        name: "sq".to_string(),
        positions: vec![
            [-0.4, -0.4, 0.0],
            [0.4, -0.4, 0.0],
            [0.4, 0.4, 0.0],
            [-0.4, 0.4, 0.0],
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        normals: None,
        colors: None,
        uvs: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        material: Some(0),
        weight: 1.0,
    };
    let pts = PointData {
        name: "pts".to_string(),
        positions: (0..25)
            .map(|i| [(i % 5) as f32 * 0.2 - 0.4, (i / 5) as f32 * 0.2 - 0.4, 0.0])
            .collect(),
        normals: None,
        colors: Some(vec![[40, 200, 120, 255]; 25]),
        radii: None,
        weight: 1.0,
    };
    let multi = SceneAsset {
        meshes: vec![tex_mesh],
        points: vec![pts],
        materials: vec![Material {
            name: "mat".to_string(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_color_texture: Some(0),
            emissive: [0.0; 3],
        }],
        textures: vec![Texture {
            width: 2,
            height: 2,
            rgba8: vec![
                255, 40, 40, 255, 40, 255, 40, 255, 40, 40, 255, 255, 255, 255, 40, 255,
            ],
        }],
        nodes: vec![
            Node {
                name: "pos_det".to_string(),
                parent: None,
                local: Mat4::from_translation(Vec3::new(-0.6, 0.0, 0.0)),
                geometry: vec![Geometry::Mesh(0)],
            },
            Node {
                name: "neg_det_mesh".to_string(),
                parent: None,
                local: Mat4::from_translation(Vec3::new(0.6, 0.0, 0.0))
                    * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
                geometry: vec![Geometry::Mesh(0)],
            },
            Node {
                name: "neg_det_pts".to_string(),
                parent: None,
                local: Mat4::from_translation(Vec3::new(0.0, 0.6, 0.0))
                    * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
                geometry: vec![Geometry::Points(0)],
            },
        ],
        ..SceneAsset::default()
    };
    let bake_opts = BakeOptions {
        atoms_log2: 5,
        surfel_k: 6,
        ..Default::default()
    };
    let atlas = ok(bake_asset(&multi, &bake_opts), "bake")?;
    let mut imgs = Vec::new();
    for prof in [MathProfile::FastGpu, MathProfile::StrictDeterministic] {
        let mut scene = ok(SceneBuffers::new(&ctx), "scene")?;
        let h = ok(scene.add_atlas(&ctx, &atlas), "atlas")?;
        let mut obj = make_obj(h, 32, 10, atlas.total_area as f32 / 32.0, 2.0);
        obj.ids[1] = 7;
        ok(scene.set_objects(&ctx, &[obj]), "objs")?;
        let mut kernel = small_kernel(&ctx, &scene, 64, prof)?;
        let g = test_globals(64, 64, 3.0, 16.0);
        render_one(
            &mut kernel,
            &ctx,
            &scene,
            g,
            Blend::Opaque,
            RasterMode::Hq,
            32,
        )?;
        let d = ok(kernel.read_resolved_depth(&ctx), "depth")?;
        let ds = &d;
        let cov_l = (0..64)
            .flat_map(|y| (0..28).map(move |x| ds[y * 64 + x]))
            .filter(|&v| v > 0.0)
            .count();
        let cov_r = (0..64)
            .flat_map(|y| (36..64).map(move |x| ds[y * 64 + x]))
            .filter(|&v| v > 0.0)
            .count();
        let cov_top = (0..24)
            .flat_map(|y| (0..64).map(move |x| ds[y * 64 + x]))
            .filter(|&v| v > 0.0)
            .count();
        assert!(
            cov_l > 400 && cov_r > 400 && cov_top > 400,
            "{prof:?}: l={cov_l} r={cov_r} top={cov_top}"
        );
        imgs.push(ok(kernel.read_resolved_color(&ctx), "color")?);
    }
    let max_diff = imgs[0]
        .iter()
        .zip(&imgs[1])
        .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs()))
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-4,
        "FastGpu vs StrictDeterministic diverged: {max_diff}"
    );
    Ok(())
}

#[test]
fn t5_gpu_05_isolated_srgb_1_patch_and_hdr_tonemap_curves() -> Result<(), String> {
    let ctx = ok(GpuContext::new_blocking(&ContextOptions::default()), "ctx")?;
    let u1 = quad_atlas(pack_rgba8([1, 1, 1, 255]), 0);
    let g = test_globals(32, 32, 2.0, 8.0);
    for mode in [RasterMode::Fast, RasterMode::Hq] {
        let mut scene = ok(SceneBuffers::new(&ctx), "scene")?;
        let h = ok(scene.add_atlas(&ctx, &u1), "atlas")?;
        ok(
            scene.set_objects(&ctx, &[make_obj(h, 1, 10, 2.56, 1.5)]),
            "objs",
        )?;
        let mut kernel = small_kernel(&ctx, &scene, 32, MathProfile::FastGpu)?;
        kernel
            .post_chain_mut()
            .typed_mut::<TonemapPass>("tonemap")
            .ok_or_else(|| "no tonemap".to_string())?
            .set_mode(TonemapMode::Identity);
        render_one(&mut kernel, &ctx, &scene, g, Blend::Opaque, mode, 1)?;
        let lin = ok(kernel.read_resolved_color(&ctx), "lin")?;
        let px = ok(kernel.read_pixels(&ctx), "px")?;
        let ci = 16 * 32 + 16;
        let exp_lin = srgb_to_linear(1.0 / 255.0);
        assert!(
            (lin[ci][0] - exp_lin).abs() <= 5e-6,
            "{mode:?}: {}",
            lin[ci][0]
        );
        assert_eq!(
            &px[ci * 4..ci * 4 + 4],
            &[1, 1, 1, 255],
            "{mode:?} sRGB mismatch"
        );
    }

    // Direct Kernel HDR GpuPrim with PRIM_LINEAR_RGB9E5 under Blend::Additive + TonemapMode
    let hdr_atlas = quad_atlas(
        pack_rgb9e5([4.0, 2.0, 0.5]),
        pack_prim_linear_flags([255, 255, 255]),
    );
    let mut hdr_scene = ok(SceneBuffers::new(&ctx), "hdr scene")?;
    let hdr_h = ok(hdr_scene.add_atlas(&ctx, &hdr_atlas), "hdr atlas")?;
    ok(
        hdr_scene.set_objects(&ctx, &[make_obj(hdr_h, 1, 10, 2.56, 1.5)]),
        "hdr objs",
    )?;
    let mut hdr_kernel = small_kernel(&ctx, &hdr_scene, 32, MathProfile::FastGpu)?;
    let mut kernel_max = Vec::new();
    for tm in [
        TonemapMode::Identity,
        TonemapMode::Filmic,
        TonemapMode::Exposure,
    ] {
        {
            let tp = hdr_kernel
                .post_chain_mut()
                .typed_mut::<TonemapPass>("tonemap")
                .ok_or_else(|| "no tonemap".to_string())?;
            tp.set_mode(tm);
            tp.set_exposure(0.1);
        }
        render_one(
            &mut hdr_kernel,
            &ctx,
            &hdr_scene,
            g,
            Blend::Additive,
            RasterMode::Fast,
            1,
        )?;
        let lin = ok(hdr_kernel.read_linear(&ctx), "hdr lin")?;
        let peak = lin.iter().fold([0.0f32; 3], |m, p| {
            [m[0].max(p[0]), m[1].max(p[1]), m[2].max(p[2])]
        });
        kernel_max.push(peak);
    }
    assert!(
        kernel_max[0][0] > 4.0
            && kernel_max[0][0] > kernel_max[0][1]
            && kernel_max[0][1] > kernel_max[0][2],
        "PRIM_LINEAR_RGB9E5 Additive Identity lost HDR ratio: {:?}",
        kernel_max[0]
    );
    assert!(
        kernel_max[1][0] > 0.5
            && kernel_max[1][0] < 1.0
            && kernel_max[1][0] < kernel_max[0][0]
            && kernel_max[1][2] < kernel_max[1][0],
        "Filmic failed to compress HDR RGB9E5: {:?}",
        kernel_max[1]
    );
    assert!(
        kernel_max[2][0] > 0.5 && kernel_max[2][0] < 1.0,
        "Exposure failed to compress HDR RGB9E5: {:?}",
        kernel_max[2]
    );

    // Engine HDR Additive > 1.0 with TonemapDesc::Identity vs Filmic vs Exposure
    let mut assets = BTreeMap::new();
    assets.insert(
        "s".to_string(),
        AssetDesc {
            proc: Some("sphere".to_string()),
            ..Default::default()
        },
    );
    let mut max_vals = Vec::new();
    for tm in [
        TonemapDesc::Identity,
        TonemapDesc::Filmic,
        TonemapDesc::Exposure,
    ] {
        let sc = SceneDesc {
            version: 1,
            assets: assets.clone(),
            objects: vec![ObjectDesc {
                name: "hdr".into(),
                source: "s".into(),
                q: Some(6),
                blend: BlendDesc::Additive,
                unlit: true,
                energy: 4.0,
                ..Default::default()
            }],
            render: RenderDesc {
                width: 64,
                height: 64,
                atoms_log2: 6,
                mode: ModeDesc::Hq,
                tonemap: tm,
                exposure: 0.1,
                edl: false,
                bloom: false,
                ..Default::default()
            },
            camera: CameraDesc {
                eye: [0.0, 0.0, 2.5],
                ..Default::default()
            },
        };
        let c = ok(GpuContext::new_blocking(&ContextOptions::default()), "ctx")?;
        let mut eng = ok(Engine::new(c, sc, EngineOptions::default()), "eng")?;
        ok(eng.settle(10_000), "settle")?;
        ok(eng.render(), "render")?;
        let lin = ok(eng.read_linear(), "lin")?;
        max_vals.push(lin.iter().fold(0.0f32, |m, p| m.max(p[0])));
    }
    assert!(
        max_vals[0] > 2.0,
        "Additive HDR Identity lost >1.0 range: {}",
        max_vals[0]
    );
    assert!(
        max_vals[1] > 0.5 && max_vals[1] < 1.0,
        "Filmic failed to compress HDR: {}",
        max_vals[1]
    );
    assert!(
        max_vals[2] > 0.5 && max_vals[2] <= 1.0,
        "Exposure failed to compress HDR: {}",
        max_vals[2]
    );
    Ok(())
}

#[test]
fn t5_gpu_06_kernel_zero_resize_rejected_cleanly() -> Result<(), String> {
    let ctx = ok(GpuContext::new_blocking(&ContextOptions::default()), "ctx")?;
    let scene = ok(SceneBuffers::new(&ctx), "scene")?;
    let mut kernel = small_kernel(&ctx, &scene, 32, MathProfile::FastGpu)?;
    assert!(kernel.resize(&ctx, &scene, 0, 0).is_err());
    assert!(kernel.resize(&ctx, &scene, 32, 0).is_err());
    assert!(kernel.resize(&ctx, &scene, 0, 32).is_err());
    Ok(())
}
