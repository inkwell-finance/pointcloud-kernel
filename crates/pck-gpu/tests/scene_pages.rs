//! Paged prim store on a real GPU: atlases straddling page boundaries, growth by appending
//! pages, the page-count limit and the memory budget. Pages are shrunk to 256 prims so no test
//! allocates more than a few KiB; the shader reads the page shift from `globals.budget.w`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::{GpuGlobals, GpuObject, NONE, PRIM_PAGES};
use pck_core::atlas::Atlas;
use pck_core::hash::pcg3d;
use pck_core::reference::{eval_address, PointEval, RefObject};
use pck_core::testing::{grid_atlas, square_atlas};
use pck_gpu::probe::Probe;
use pck_gpu::records::{GpuPointEval, GpuProbeQuery};
use pck_gpu::scene::{AtlasHandle, SceneCapacity};
use pck_gpu::{ContextOptions, GpuContext, GpuError, SceneBuffers, ShaderComposer};

const PAGE: u64 = 256;
const MAX_PRIMS: u64 = PAGE * PRIM_PAGES as u64;
const POINTS_LOG2: u32 = 10;

fn ctx_with(opts: &ContextOptions) -> GpuContext {
    GpuContext::new_blocking(opts)
        .unwrap_or_else(|e| panic!("paged scene tests need a hardware GPU adapter: {e}"))
}

fn ctx() -> GpuContext {
    ctx_with(&ContextOptions::default())
}

fn small_cap() -> SceneCapacity {
    SceneCapacity {
        prims: PAGE,
        fragments: 1024,
        atoms: 1024,
        words: 64,
        objects: 4,
    }
}

fn paged(ctx: &GpuContext) -> SceneBuffers {
    SceneBuffers::with_page_prims(ctx, small_cap(), PAGE).unwrap()
}

fn object(h: &AtlasHandle, seed: u32) -> GpuObject {
    GpuObject {
        atlas_a: h.as_abi(),
        atlas_b: h.as_abi(),
        lod: [0, 0, 1, POINTS_LOG2],
        ids: [NONE, seed, 0, 0],
        ..GpuObject::default()
    }
}

/// One object per handle, plus pseudo-random `(leaf, j)` address queries for each.
fn objects_and_queries(
    handles: &[AtlasHandle],
    atlases: &[&Atlas],
) -> (Vec<GpuObject>, Vec<GpuProbeQuery>) {
    let objs: Vec<GpuObject> = handles
        .iter()
        .zip(1u32..)
        .map(|(h, s)| object(h, s))
        .collect();
    let mut qs = Vec::new();
    for (o, a) in (0u32..).zip(atlases) {
        let leaves = 1u32 << a.atoms_log2;
        for i in 0..300u32 {
            qs.push(GpuProbeQuery {
                object: o,
                a: pcg3d([i, o, 1])[0] % leaves,
                b: pcg3d([i, o, 2])[0] % (1 << POINTS_LOG2),
                flags: 0,
            });
        }
    }
    (objs, qs)
}

fn gpu_points(
    ctx: &GpuContext,
    scene: &mut SceneBuffers,
    objs: &[GpuObject],
    qs: &[GpuProbeQuery],
) -> Vec<GpuPointEval> {
    scene.set_objects(ctx, objs).unwrap();
    scene.set_globals(ctx, &GpuGlobals::default());
    let probe = Probe::new(ctx, scene, &ShaderComposer::new()).unwrap();
    let out = probe.run(ctx, scene, qs).unwrap();
    assert_eq!(out.len(), qs.len());
    assert!(ctx.take_device_error().is_none());
    out
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * b.abs().max(1.0)
}

fn check_cpu(objs: &[GpuObject], atlases: &[&Atlas], qs: &[GpuProbeQuery], gpu: &[GpuPointEval]) {
    let words = [0u32];
    for (q, g) in qs.iter().zip(gpu) {
        let i = q.object as usize;
        let ro = RefObject {
            object: &objs[i],
            atlas_a: atlases[i],
            atlas_b: atlases[i],
            words: &words,
        };
        let c: PointEval = eval_address(&ro, q.a, q.b, None).unwrap();
        assert_eq!((g.leaf, g.j, g.valid), (c.leaf, c.j, 1), "{q:?}");
        let pairs = g
            .pos
            .iter()
            .zip(c.pos)
            .chain(g.normal.iter().zip(c.normal))
            .chain(g.color.iter().zip(c.color))
            .chain([(&g.size, c.size)]);
        for (a, b) in pairs {
            assert!(near(*a, b), "{q:?}: gpu {a} cpu {b}");
        }
    }
}

fn fill(ctx: &GpuContext, scene: &mut SceneBuffers, atlases: &[&Atlas]) -> Vec<AtlasHandle> {
    let handles = atlases
        .iter()
        .map(|a| scene.add_atlas(ctx, a).unwrap())
        .collect();
    assert_eq!(scene.add_words(ctx, &[0]).unwrap(), 0);
    handles
}

fn page_bytes(atlas_prims: usize) -> u64 {
    (atlas_prims * 64) as u64
}

#[test]
fn straddling_atlases_match_single_page_store_and_cpu() {
    let ctx = ctx();
    let (sq, grid) = (square_atlas(), grid_atlas(6, 2));
    let total = (sq.prims.len() + grid.prims.len()) as u64;
    assert!(
        total > PAGE && (sq.prims.len() as u64) < PAGE,
        "fixture must straddle"
    );
    let atlases = [&sq, &grid];

    let mut single = SceneBuffers::new(&ctx).unwrap();
    let hs = fill(&ctx, &mut single, &atlases);
    let mut multi = paged(&ctx);
    let hp = fill(&ctx, &mut multi, &atlases);

    assert_eq!(hs, hp, "bases are global prim indices in both stores");
    assert_eq!(single.buffers().prim_pages.len(), 1);
    assert_eq!(multi.buffers().prim_pages.len(), 2);
    let g = &hp[1];
    assert!(u64::from(g.prim_base) < PAGE && u64::from(g.prim_base + g.prim_count) > PAGE);

    let (objs, qs) = objects_and_queries(&hp, &atlases);
    let from_single = gpu_points(&ctx, &mut single, &objs, &qs);
    let from_paged = gpu_points(&ctx, &mut multi, &objs, &qs);
    assert_eq!(
        from_single, from_paged,
        "paged store must sample bit-identically"
    );
    check_cpu(&objs, &atlases, &qs, &from_paged);

    // The bytes read back across the page boundary are the atlas bytes.
    let bytes = multi.read_prims(&ctx, g.prim_base, g.prim_count).unwrap();
    assert_eq!(bytes, bytemuck::cast_slice::<_, u8>(&grid.prims));
}

#[test]
fn growing_from_one_page_to_three_keeps_results_and_reallocates_nothing() {
    let ctx = ctx();
    let (sq, grid, small) = (square_atlas(), grid_atlas(6, 2), grid_atlas(6, 1));
    let mut scene = paged(&ctx);
    let h0 = scene.add_atlas(&ctx, &sq).unwrap();
    assert_eq!(scene.add_words(&ctx, &[0]).unwrap(), 0);
    assert_eq!(scene.buffers().prim_pages.len(), 1);

    let (objs0, qs0) = objects_and_queries(&[h0], &[&sq]);
    let before = gpu_points(&ctx, &mut scene, &objs0, &qs0);
    let page0 = scene.buffers().prim_pages[0].clone();
    let (gen0, live0) = (scene.generation(), ctx.ledger.live_bytes());

    let h1 = scene.add_atlas(&ctx, &grid).unwrap();
    let h2 = scene.add_atlas(&ctx, &small).unwrap();
    assert!(scene.generation() > gen0);
    assert_eq!(scene.buffers().prim_pages.len(), 3);
    assert_eq!(
        *scene.buffers().prim_pages[0],
        page0,
        "page 0 was reallocated"
    );
    let used = scene.used().prims;
    assert!(used > 2 * PAGE && used < 3 * PAGE);
    // Only new pages were paid for: page 1 full, page 2 holding the rest.
    assert_eq!(
        ctx.ledger.live_bytes() - live0,
        page_bytes(usize::try_from(PAGE + used - 2 * PAGE).unwrap())
    );
    let labels: Vec<String> = ctx.ledger.report().into_iter().map(|(l, _)| l).collect();
    for k in 0..3 {
        assert!(
            labels.contains(&format!("scene.prims.page{k}")),
            "{labels:?}"
        );
    }

    let after = gpu_points(&ctx, &mut scene, &objs0, &qs0);
    assert_eq!(before, after, "earlier atlas changed after growth");

    let atlases = [&sq, &grid, &small];
    let (objs, qs) = objects_and_queries(&[h0, h1, h2], &atlases);
    let all = gpu_points(&ctx, &mut scene, &objs, &qs);
    check_cpu(&objs, &atlases, &qs, &all);
    assert_eq!(
        scene.read_prims(&ctx, h2.prim_base, h2.prim_count).unwrap(),
        bytemuck::cast_slice::<_, u8>(&small.prims)
    );
}

#[test]
fn exceeding_the_page_count_is_a_typed_error_and_changes_nothing() {
    let ctx = ctx();
    let mut scene = paged(&ctx);
    let big = grid_atlas(8, 2);
    assert!(big.prims.len() as u64 > MAX_PRIMS);
    let (live, gen, cap, used) = (
        ctx.ledger.live_bytes(),
        scene.generation(),
        scene.capacity(),
        scene.used(),
    );
    match scene.add_atlas(&ctx, &big).unwrap_err() {
        GpuError::TooLarge { what, bytes, limit } => {
            assert_eq!(what, "scene.prims");
            assert_eq!(bytes, page_bytes(big.prims.len()));
            assert_eq!(limit, MAX_PRIMS * 64);
        }
        other => panic!("expected TooLarge, got {other}"),
    }
    let too_many = SceneCapacity {
        prims: MAX_PRIMS + 1,
        ..small_cap()
    };
    assert!(matches!(
        scene.reserve(&ctx, too_many),
        Err(GpuError::TooLarge { .. })
    ));
    assert_eq!(
        (
            ctx.ledger.live_bytes(),
            scene.generation(),
            scene.capacity(),
            scene.used()
        ),
        (live, gen, cap, used)
    );

    // Exactly the maximum is fine and fills all four pages; one more is not.
    let full = SceneCapacity {
        prims: MAX_PRIMS,
        ..small_cap()
    };
    scene.reserve(&ctx, full).unwrap();
    assert_eq!(scene.buffers().prim_pages.len(), PRIM_PAGES as usize);
    assert_eq!(scene.capacity().prims, MAX_PRIMS);
    assert!(matches!(
        scene.reserve(&ctx, too_many),
        Err(GpuError::TooLarge { .. })
    ));
    assert_eq!(scene.buffers().prim_pages.len(), PRIM_PAGES as usize);
}

#[test]
fn budget_below_the_next_page_fails_before_allocating() {
    let probe_ctx = ctx();
    let scene = paged(&probe_ctx);
    let base = probe_ctx.ledger.live_bytes();
    drop(scene);

    let budget = base + PAGE * 64 / 4;
    let ctx = ctx_with(&ContextOptions {
        memory_budget_bytes: Some(budget),
        ..ContextOptions::default()
    });
    let mut scene = paged(&ctx);
    assert_eq!(ctx.ledger.live_bytes(), base);
    let gen = scene.generation();

    let two_pages = SceneCapacity {
        prims: 2 * PAGE,
        ..small_cap()
    };
    match scene.reserve(&ctx, two_pages).unwrap_err() {
        GpuError::Budget {
            requested,
            live,
            budget: b,
        } => assert_eq!((requested, live, b), (PAGE * 64, base, budget)),
        other => panic!("expected Budget, got {other}"),
    }
    let grid = grid_atlas(6, 2);
    assert!(matches!(
        scene.add_atlas(&ctx, &grid),
        Err(GpuError::Budget { .. })
    ));
    assert_eq!(ctx.ledger.live_bytes(), base);
    assert_eq!(scene.generation(), gen);
    assert_eq!(scene.used().prims, 0);
    assert_eq!(scene.buffers().prim_pages.len(), 1);

    // The scene stays usable inside the first page.
    let sq = square_atlas();
    let h = scene.add_atlas(&ctx, &sq).unwrap();
    assert_eq!(
        scene.read_prims(&ctx, h.prim_base, h.prim_count).unwrap(),
        bytemuck::cast_slice::<_, u8>(&sq.prims)
    );
}
