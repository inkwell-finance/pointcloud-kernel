//! The D(64) workload fingerprint is independent of the output directory and tracks the frame size.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bench::bench::d::workload_fingerprint;

#[test]
fn fingerprint_ignores_the_directory_and_follows_the_size() {
    let base = std::env::temp_dir().join("pck_d_settings_fp");
    let a = workload_fingerprint(64, 1920, 1080, &base.join("bench/d64")).unwrap();
    let b = workload_fingerprint(64, 1920, 1080, &base.join("g5/g5_assets/select")).unwrap();
    assert_eq!(a, b);
    let c = workload_fingerprint(64, 1280, 720, &base.join("bench/d64")).unwrap();
    assert_ne!(a, c);
    std::fs::remove_dir_all(&base).ok();
}
