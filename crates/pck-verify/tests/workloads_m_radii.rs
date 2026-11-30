//! Workload M clouds carry the prescribed 0.04 surfel radius in their in-memory form.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_engine::EngineError;
use pck_verify::workloads::workload_m_memory_asset;

#[test]
fn every_m_cloud_has_radius_004() {
    let mut clouds = 0;
    for name in ["cloud", "cloud2", "scene"] {
        let asset = workload_m_memory_asset(name).unwrap();
        assert_eq!(asset.points.len(), 1, "{name}");
        for set in &asset.points {
            assert_eq!(set.positions.len(), 4096);
            let radii = set.radii.as_ref().expect("explicit radii");
            assert_eq!(radii.len(), 4096);
            assert!(radii.iter().all(|r| (r - 0.04).abs() < 1e-6), "{name}");
            clouds += 1;
        }
    }
    assert_eq!(clouds, 3);
    for name in ["cube", "torus"] {
        assert!(workload_m_memory_asset(name).unwrap().points.is_empty());
    }
    assert!(matches!(
        workload_m_memory_asset("sphere"),
        Err(EngineError::UnknownAsset(_))
    ));
}
