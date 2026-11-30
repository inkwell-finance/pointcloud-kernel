//! Engine example: build the rubric's workload R, render it and check the sample budget.
//!
//! `cargo run --release -p pck-engine --example engine_r_frame -- [width height frames jit|vm [atoms_log2 level]]`
//!
//! Builds the two R surfaces, morphs between them with the per-point script, renders `frames`
//! frames with at most two in flight and asserts that the last frame issued between 85% and
//! 100% of the sample budget `B = width * height` while the object addresses `2^41` logical
//! points. Prints the three scale numbers separately and the measured frame rate.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use pck_engine::core::asset::{MeshData, SceneAsset};
use pck_engine::gpu::{ContextOptions, GpuContext};
use pck_engine::io::Registry;
use pck_engine::pace::FramePacer;
use pck_engine::scene::{
    AssetDesc, CameraDesc, ExecDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc,
};
use pck_engine::{Engine, EngineOptions};

fn r_grid(nu: u32, nv: u32) -> (MeshData, MeshData) {
    let mut out = Vec::with_capacity(6 * nu as usize * nv as usize);
    for j in 0..nv {
        for i in 0..nu {
            let v00 = j * (nu + 1) + i;
            let v10 = v00 + 1;
            let v01 = (j + 1) * (nu + 1) + i;
            let v11 = v01 + 1;
            if (i + j) % 2 == 0 {
                out.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
            } else {
                out.extend_from_slice(&[v00, v10, v01, v10, v11, v01]);
            }
        }
    }
    let count = (nu as usize + 1) * (nv as usize + 1);
    let (mut src_pos, mut dst_pos, mut src_col, mut dst_col) = (
        Vec::with_capacity(count),
        Vec::with_capacity(count),
        Vec::with_capacity(count),
        Vec::with_capacity(count),
    );
    let byte = |x: f64| (255.0 * x).round().clamp(0.0, 255.0) as u8;
    for j in 0..=nv {
        for i in 0..=nu {
            let (u, v) = (f64::from(i) / f64::from(nu), f64::from(j) / f64::from(nv));
            let (x, y) = (3.2 * (u - 0.5), 1.8 * (v - 0.5));
            let z = 0.08 * (6.0 * PI * u).sin() * (4.0 * PI * v).cos();
            src_pos.push([x as f32, y as f32, z as f32]);
            dst_pos.push([
                (x + 0.05 * (2.0 * PI * v).sin()) as f32,
                (y + 0.04 * (2.0 * PI * u).sin()) as f32,
                (z + 0.16 * (8.0 * PI * u).cos() * (6.0 * PI * v).sin()) as f32,
            ]);
            let (r, g, b) = (byte(u), byte(v), byte(0.25 + 0.5 * u * v));
            src_col.push([r, g, b, 255]);
            dst_col.push([b, g, r, 255]);
        }
    }
    let normals = |positions: &[[f32; 3]], indices: &[u32]| -> Vec<[f32; 3]> {
        let mut sums = vec![[0.0f64; 3]; positions.len()];
        for tri in indices.chunks_exact(3) {
            let p = |k: usize| positions[tri[k] as usize].map(f64::from);
            let (a, b, c) = (p(0), p(1), p(2));
            let (e1, e2) = (
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
            );
            let area = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            for &idx in tri {
                for (s, val) in sums[idx as usize].iter_mut().zip(area) {
                    *s += val;
                }
            }
        }
        sums.iter()
            .map(|s| {
                let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                let k = if len > 0.0 {
                    if s[2] < 0.0 {
                        -1.0 / len
                    } else {
                        1.0 / len
                    }
                } else {
                    0.0
                };
                [(s[0] * k) as f32, (s[1] * k) as f32, (s[2] * k) as f32]
            })
            .collect()
    };
    let dst_idx: Vec<u32> = out.chunks_exact(3).rev().flatten().copied().collect();
    let src = MeshData {
        name: "source".into(),
        normals: Some(normals(&src_pos, &out)),
        positions: src_pos,
        indices: out,
        colors: Some(src_col),
        ..MeshData::default()
    };
    let dst = MeshData {
        name: "target".into(),
        normals: Some(normals(&dst_pos, &dst_idx)),
        positions: dst_pos,
        indices: dst_idx,
        colors: Some(dst_col),
        ..MeshData::default()
    };
    (src, dst)
}

fn build_r_scene(dir: &Path, width: u32, height: u32, q: u32) -> SceneDesc {
    std::fs::create_dir_all(dir).expect("create temp dir");
    let abs = std::path::absolute(dir).expect("abs temp dir");
    let (source, target) = r_grid(256, 144);
    let source_path = abs.join("r_source.ply");
    let target_path = abs.join("r_target.ply");
    let registry = Registry::with_defaults();
    registry
        .export(&SceneAsset::single_mesh(source), &source_path)
        .expect("export source");
    registry
        .export(&SceneAsset::single_mesh(target), &target_path)
        .expect("export target");
    let script = "timeline {\n  bind morph \"target\" = 0.5 + 0.25 * sin(TAU * time / 2);\n}\n\n\
        point {\n  let l = clamp(1.55 * t - 0.55 * seed.w, 0, 1);\n  \
        let e = l * l * l * (l * (6 * l - 15) + 10);\n  \
        pos = mix(a.pos, b.pos, e) + 0.1 * seed.xyz * sin(PI * e);\n  \
        color = mix(a.color, b.color, e);\n  \
        normal = normalize(mix(a.normal, b.normal, e));\n}\n"
        .to_string();
    let mut scene = SceneDesc {
        camera: CameraDesc::default(),
        render: RenderDesc {
            width,
            height,
            mode: ModeDesc::Fast,
            atoms_log2: 19,
            target_spp: Some(4.0),
            sample_budget: Some(u64::from(width) * u64::from(height)),
            proxy_px: 0.0,
            edl: true,
            bloom: false,
            tonemap: TonemapDesc::Filmic,
            progressive: false,
            light_dir: [1.0, 2.0, 3.0],
            ambient: 0.25,
            seed: 17,
            dt: 1.0 / 120.0,
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    };
    for (k, path) in [("source", source_path), ("target", target_path)] {
        scene.assets.insert(
            k.into(),
            AssetDesc {
                path: Some(path.to_string_lossy().into_owned()),
                ..AssetDesc::default()
            },
        );
    }
    scene.objects.push(ObjectDesc {
        name: "surface".into(),
        source: "source".into(),
        q: Some(q),
        level: Some(8),
        script: Some(script),
        ..ObjectDesc::default()
    });
    scene.validate().expect("scene validates");
    scene
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default: u32| -> u32 {
        args.get(i)
            .map(|s| s.parse().expect("numeric argument"))
            .unwrap_or(default)
    };
    let (width, height, frames) = (number(0, 640), number(1, 360), number(2, 240));
    let exec = match args.get(3).map(String::as_str) {
        Some("vm") => ExecDesc::Vm,
        _ => ExecDesc::Jit,
    };

    let dir = std::env::temp_dir().join(format!("pck_engine_r_frame_{}", std::process::id()));
    let mut scene = build_r_scene(&dir, width, height, 22);
    scene.render.exec = exec;
    // Optional: a coarser atlas with the node level adjusted by the caller (diagnostics only;
    // the reference run uses the recipe's P = 19, level 8).
    let atoms_log2 = number(4, 19);
    let level = number(5, 8);
    scene.render.atoms_log2 = atoms_log2;
    for object in &mut scene.objects {
        object.level = Some(level);
    }
    let dt = scene.render.dt;
    let budget = scene.render.resolved_sample_budget();

    let ctx = GpuContext::new_blocking(&ContextOptions::default()).expect("a hardware GPU");
    println!("adapter: {} ({})", ctx.caps.adapter_name, ctx.caps.backend);
    let mut engine = Engine::new(ctx, scene, EngineOptions::default()).expect("engine builds");
    assert!(
        engine.settle(2_000_000).expect("assets load"),
        "scene settles"
    );

    // Warm-up: pipelines compiled, atlases resident.
    for _ in 0..60 {
        engine.step(dt).expect("step");
        engine.render().expect("render");
    }
    let mut pacer = FramePacer::new(2);
    pacer.drain(engine.ctx()).expect("drain");

    let start = Instant::now();
    for frame in 0..u64::from(frames) {
        engine.step(dt).expect("step");
        pacer.wait_for_slot(engine.ctx()).expect("pace");
        engine.render().expect("render");
        let index = engine.last_submission().expect("a submission").clone();
        pacer.submitted(engine.ctx(), frame, index);
    }
    pacer.drain(engine.ctx()).expect("drain");
    let seconds = start.elapsed().as_secs_f64();
    assert_eq!(
        pacer.completed().len(),
        frames as usize,
        "every frame completed"
    );

    let stats = engine.stats().expect("stats");
    println!(
        "logical points (addressable): 2^{}",
        stats.logical_points.ilog2()
    );
    println!("resident prims (stored):      {}", stats.resident_prims);
    println!(
        "samples issued (last frame):  {} of budget {budget}",
        stats.samples_issued
    );
    println!(
        "visible pixels: {} of {}; groups {}, jit groups {}",
        stats.frame.visible,
        width * height,
        stats.groups,
        stats.jit_groups
    );
    println!(
        "{frames} frames in {seconds:.3} s = {:.1} fps ({width}x{height}, {exec:?})",
        f64::from(frames) / seconds
    );

    assert_eq!(
        stats.logical_points,
        1u128 << (atoms_log2 + 22),
        "N = 2^P * 2^22"
    );
    let issued = u64::from(stats.samples_issued);
    assert!(
        issued <= budget && issued * 100 >= budget * 85,
        "issued {issued} outside [0.85 B, B] for B = {budget}"
    );
    assert!(
        u64::from(stats.frame.visible) * 5 >= u64::from(width * height),
        "geometry depth on less than 20% of the pixels"
    );
    let _ = std::fs::remove_dir_all(&dir);
    println!("engine_r_frame: all checks passed");
}
