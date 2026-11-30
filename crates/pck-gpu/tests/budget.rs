//! Real-GPU tests of the exact sample budget passes (ARCHITECTURE section 7.5) against a CPU
//! mirror of measure, scan and count written from the same formulas.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "budget/support.rs"]
mod support;

use glam::Vec3;
use pck_core::abi::{ITEM_PROXY, MAX_GROUPS, OBJ_MORPHING};
use pck_gpu::work::WorkBuffers;
use support::*;

// ---------------------------------------------------------------------- tests

#[test]
fn unlimited_budget_issues_the_diffused_total() {
    let mut r = rig(4096, 256);
    let objs = [obj(&r, 0, 0, 64, 12, 0)];
    let g = globals(&r, (4.0, 0.0, 0, 1, 4096), &objs);
    let out = run(&mut r, &objs, &g);
    assert_req_matches(&out, &cpu_measure(&r.atlas, &objs, &g).0);
    assert!(out.req.iter().all(|&q| q > 2000.0), "{:?}", &out.req[..4]);
    let total: f64 = out.req.iter().map(|&q| f64::from(q)).sum();
    assert_eq!(out.stats.scale, 1.0);
    assert!((f64::from(out.stats.requested) / total - 1.0).abs() < 1e-5);
    assert!((f64::from(out.stats.issued) - total.floor()).abs() <= 1.0);
    let cpu = cpu_scan(&out.req, 0);
    assert!((i64::from(out.stats.issued) - i64::from(cpu.issued)).abs() <= 1);
    assert_m_matches(&out, &cpu);
    assert_eq!(sum_m(&out), u64::from(out.stats.issued));
    check_complete(&out, &objs);
}

fn budget_frame(r: &mut Rig, budget: u32) {
    let mut b = obj(r, 64, 1, 32, 12, 0);
    at(&mut b, Vec3::new(-1.0, 0.0, 0.0));
    let objs = [obj(r, 0, 0, 64, 12, 0), b];
    let g = globals(r, (4.0, 0.0, budget, 1, 4096), &objs);
    let out = run(r, &objs, &g);
    assert!(
        out.stats.requested > 3.0 * budget as f32,
        "{}",
        out.stats.requested
    );
    assert!(out.stats.issued <= budget, "issued {}", out.stats.issued);
    let floor = f64::from(budget) * (1.0 - 2f64.powi(-11)) - 1.0;
    assert!(
        f64::from(out.stats.issued) >= floor,
        "issued {}",
        out.stats.issued
    );
    assert_eq!(sum_m(&out), u64::from(out.stats.issued));
    let cpu = cpu_scan(&out.req, budget);
    assert!(
        rel(out.stats.scale, cpu.scale) < 1e-6,
        "{} {}",
        out.stats.scale,
        cpu.scale
    );
    assert!(out.stats.scale < 0.2);
    assert_m_matches(&out, &cpu);
    check_complete(&out, &objs);
}

#[test]
fn budget_is_held_from_the_very_first_frame() {
    for _ in 0..2 {
        let mut r = rig(4096, 256);
        budget_frame(&mut r, 20_000);
        budget_frame(&mut r, 20_000);
    }
}

#[test]
fn tiny_requests_survive_error_diffusion() {
    let mut r = rig(4096, 64);
    assert!(r.work.ensure_instances(ctx(), 17 * 64).unwrap());
    assert_eq!(r.work.instance_capacity(), 17 * 64);
    assert_eq!(r.work.block_capacity(), 17);
    assert!(!r.work.ensure_instances(ctx(), 100).unwrap());
    let base = 1.0 / 64.0 * (focal() / 3.0).powi(2);
    let mut objs = vec![obj(&r, 0, 0, 64, 16, 0)];
    objs[0].anim[2] = 15_625.0 / base;
    for k in 1..=16u32 {
        let mut o = obj(&r, 64 * k, 0, 64, 16, 0);
        o.anim[2] = 0.05 / base;
        objs.push(o);
    }
    let g = globals(&r, (1.0, 0.0, 0, 1, 4096), &objs);
    let out = run(&mut r, &objs, &g);
    let head: f32 = out.req[..64].iter().sum();
    let tail: f32 = out.req[64..].iter().sum();
    assert!(rel(head, 1.0e6) < 1e-3, "{head}");
    assert!(out.req[64..].iter().all(|&q| (q - 0.05).abs() < 1e-3));
    assert!((tail - 51.2).abs() < 0.5);
    let tail_m: u64 = out.m[64..].iter().map(|&w| u64::from(w & MASK)).sum();
    assert!((30..=70).contains(&tail_m), "tail received {tail_m}");
    assert_eq!(sum_m(&out), u64::from(out.stats.issued));
    check_complete(&out, &objs);
}

#[test]
fn groups_partition_the_items_and_indirect_args() {
    let mut r = rig(8192, 256);
    let mut b = obj(&r, 64, 0, 64, 16, 2);
    at(&mut b, Vec3::new(-1.0, 0.0, 0.0));
    let objs = [obj(&r, 0, 0, 64, 16, 0), b];
    let c = (40.0, 0.0, 0, 3, 8192);
    let g = globals(&r, c, &objs);
    let out = run(&mut r, &objs, &g);
    check_complete(&out, &objs);
    let per = counts_of(&out, &objs);
    let (c0, c2): (u32, u32) = (per[..64].iter().sum(), per[64..].iter().sum());
    assert!(c0 > 256 && c2 > 256, "{c0} {c2}");
    assert_eq!(out.stats.group_counts[..4], [c0, 0, c2, 0]);
    assert_eq!(out.stats.group_bases[..4], [0, c0, c0, c0 + c2]);
    for (grp, c) in [(0usize, c0), (1, 0), (2, c2)] {
        let want = if c == 0 {
            [0, 0, 0]
        } else {
            [c.min(1024), c.div_ceil(1024), 1]
        };
        assert_eq!(out.indirect[3 * grp..3 * grp + 3], want, "group {grp}");
    }
    assert!(out.indirect[9..].iter().all(|&w| w == 0));
    for (idx, it) in out.items.iter().enumerate() {
        assert_eq!((it[0] & MASK) == 1, idx as u32 >= c0);
    }
}

#[test]
fn overflow_drops_items_and_never_writes_past_capacity() {
    let mut r = rig(4096, 256);
    let mut b = obj(&r, 64, 0, 64, 12, 1);
    at(&mut b, Vec3::new(-1.0, 0.0, 0.0));
    let objs = [obj(&r, 0, 0, 64, 12, 0), b];
    let mut c = (4.0, 0.0, 0, 2, 4096);
    let g = globals(&r, c, &objs);
    let full = run(&mut r, &objs, &g);
    let demanded = full.stats.items;
    assert_eq!(demanded, counts_of(&full, &objs).iter().sum::<u32>());
    let per_group = demanded / 2;
    assert!(demanded > 150 && full.stats.group_counts[..2] == [per_group, per_group]);
    for (cap, want) in [
        (demanded / 4, [demanded / 4, 0]),
        (demanded * 3 / 4, [per_group, demanded * 3 / 4 - per_group]),
    ] {
        let fill = vec![FILL; 4096 * 4];
        ctx()
            .queue
            .write_buffer(r.work.items_buffer(), 0, bytemuck::cast_slice(&fill));
        c.4 = cap;
        let g = globals(&r, c, &objs);
        let out = run(&mut r, &objs, &g);
        assert_eq!(out.stats.items, cap);
        assert_eq!(out.stats.overflow, demanded - cap);
        assert_eq!(out.stats.group_counts[..2], want);
        let all = rd(r.work.items_buffer(), 4096 * 16);
        assert!(all[cap as usize * 4..].iter().all(|&w| w == FILL));
        assert_eq!(out.items.len() as u32, cap);
        check_items(&out, &objs);
    }
}

#[test]
fn culling_and_proxy_follow_the_frustum_and_projected_size() {
    let mut r = rig(4096, 256);
    let mut far = obj(&r, 64, 0, 64, 12, 0);
    at(&mut far, Vec3::new(0.0, 0.0, -1000.0));
    let mut behind = obj(&r, 128, 0, 64, 12, 0);
    at(&mut behind, Vec3::new(0.0, 0.0, 10.0));
    let mut side = obj(&r, 192, 0, 64, 12, 0);
    at(&mut side, Vec3::new(100.0, 0.0, 0.0));
    let objs = [obj(&r, 0, 0, 64, 12, 0), far, behind, side];
    let mut c = (1000.0, 4.0, 0, 1, 4096);
    let g = globals(&r, c, &objs);
    let out = run(&mut r, &objs, &g);
    let (req, proxy) = cpu_measure(&r.atlas, &objs, &g);
    assert_req_matches(&out, &req);
    assert!(out.req[..128].iter().all(|&q| q > 0.0));
    assert!(out.req[128..].iter().all(|&q| q == 0.0));
    assert!(out.m[128..].iter().all(|&w| w == 0));
    assert!(proxy[..64].iter().all(|p| !p) && proxy[64..128].iter().all(|p| *p));
    for (i, p) in proxy.iter().enumerate() {
        assert_eq!(
            out.m[i] >> 31 == 1,
            *p && i < 128,
            "proxy bit of instance {i}"
        );
    }
    let far_m: u64 = out.m[64..128].iter().map(|&w| u64::from(w & MASK)).sum();
    assert!(far_m > 100);
    assert_eq!(u64::from(out.stats.proxy), far_m);
    assert!(out.items.iter().any(|i| i[0] & ITEM_PROXY != 0));
    assert!(out.items.iter().all(|i| i[0] & MASK <= 1));
    check_complete(&out, &objs);
    c.1 = 0.0;
    let g = globals(&r, c, &objs);
    let out = run(&mut r, &objs, &g);
    assert!(out.m.iter().all(|&w| w >> 31 == 0));
    assert_eq!(out.stats.proxy, 0);
    assert!(out.items.iter().all(|i| i[0] & ITEM_PROXY == 0));
}

#[test]
fn morphing_objects_use_bound_and_larger_leaf_area() {
    let mut r = rig(4096, 256);
    let mut m1 = obj(&r, 0, 0, 64, 12, 0);
    m1.mode[2] = OBJ_MORPHING;
    m1.shade = [1.0 / 64.0, 4.0 / 64.0, 1.0, 1.0];
    m1.anim[0] = 0.5;
    at(&mut m1, Vec3::new(0.0, 0.0, -1000.0));
    // Bound far off to the side: culled even though the node spheres are in view.
    let mut m2 = obj(&r, 64, 0, 64, 12, 0);
    m2.mode[2] = OBJ_MORPHING;
    m2.bound = [100.0, 0.0, 0.0, 1.0];
    // Not morphing: a bogus bound is ignored, the node spheres decide.
    let mut n = obj(&r, 128, 0, 64, 12, 0);
    n.bound = [1000.0, 0.0, 0.0, 1.0];
    let objs = [m1, m2, n];
    let c = (1000.0, 4.0, 0, 1, 4096);
    let g = globals(&r, c, &objs);
    let out = run(&mut r, &objs, &g);
    // The request uses the larger endpoint area whatever the morph phase is.
    let want = 1000.0 * (4.0 / 64.0) * (focal() / 1003.0).powi(2);
    assert!(
        out.req[..64].iter().all(|q| rel(*q, want) < 1e-4),
        "{} vs {want}",
        out.req[0]
    );
    assert!(out.req[64..128].iter().all(|&q| q == 0.0));
    assert!(out.req[128..].iter().all(|&q| q > 0.0));
    assert_req_matches(&out, &cpu_measure(&r.atlas, &objs, &g).0);
    assert!(out.m.iter().all(|&w| w >> 31 == 0));
    assert_eq!(out.stats.proxy, 0);
    check_complete(&out, &objs);
}

#[test]
fn instances_map_to_objects_and_nodes() {
    let mut r = rig(4096, 256);
    let mut c = obj(&r, 64, 2, 16, 12, 0);
    at(&mut c, Vec3::new(-1.0, 0.0, 0.0));
    let objs = [obj(&r, 0, 0, 64, 12, 0), obj(&r, 64, 1, 0, 12, 0), c];
    let g = globals(&r, (4.0, 0.0, 0, 1, 4096), &objs);
    assert_eq!(g.counts[1], 80);
    let out = run(&mut r, &objs, &g);
    assert_req_matches(&out, &cpu_measure(&r.atlas, &objs, &g).0);
    assert!(out.req.iter().all(|&q| q > 0.0));
    assert!(out.items.iter().all(|i| i[0] & MASK != 1));
    for o in [0u32, 2] {
        assert!(out.items.iter().any(|i| i[0] & MASK == o));
    }
    check_complete(&out, &objs);
}

#[test]
fn zero_instances_still_zero_the_indirect_args() {
    let mut r = rig(64, 64);
    let junk = vec![0xFFFF_FFFFu32; 3 * MAX_GROUPS as usize];
    let buf = r.work.indirect_buffer();
    ctx()
        .queue
        .write_buffer(buf, 0, bytemuck::cast_slice(&junk));
    let g = globals(&r, (4.0, 0.0, 100, 2, 64), &[]);
    let out = run(&mut r, &[], &g);
    assert!(out.indirect.iter().all(|&w| w == 0));
    assert_eq!(
        (out.stats.items, out.stats.issued, out.stats.overflow),
        (0, 0, 0)
    );
    assert_eq!(WorkBuffers::group_offset(3), 768);
    assert_eq!(WorkBuffers::indirect_offset(5), 60);
}

#[test]
fn objects_beyond_the_far_plane_are_culled() {
    let mut r = rig(4096, 256);
    let mut beyond_far = obj(&r, 64, 0, 64, 12, 0);
    at(&mut beyond_far, Vec3::new(0.0, 0.0, -20_000.0));
    let objs = [obj(&r, 0, 0, 64, 12, 0), beyond_far];
    let g = globals(&r, (100.0, 0.0, 0, 1, 4096), &objs);
    let out = run(&mut r, &objs, &g);
    let (req, _) = cpu_measure(&r.atlas, &objs, &g);
    assert_req_matches(&out, &req);
    assert!(out.req[..64].iter().all(|&q| q > 0.0));
    assert!(out.req[64..].iter().all(|&q| q == 0.0));
    assert!(out.m[64..].iter().all(|&w| w == 0));
}
