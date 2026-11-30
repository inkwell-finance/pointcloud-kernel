//! Worked example for docs/EXTENDING.md section 1: a `p9x` importer registered from application
//! code with `Registry::register_importer`, loaded by extension, by sniffing under a wrong
//! extension, and rejected with a typed error on a bad count.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::asset::{PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use pck_io::util::{self, parse_error};
use pck_io::Registry;
use std::path::{Path, PathBuf};

const FORMAT: &str = "p9x";
const MAGIC: &[u8] = b"P9X1";
const HEADER_LEN: usize = 8;
const RECORD_LEN: usize = 15;

/// Reader for `.p9x` point clouds (the same code docs/EXTENDING.md puts in `formats/p9x.rs`).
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

type Sample = ([f32; 3], [u8; 3]);

/// Encodes `points` in the P9X layout with the given header count.
fn encode(points: &[Sample], count: u32) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&count.to_le_bytes());
    for (p, c) in points {
        for v in p {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(c);
    }
    out
}

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("pck_extend_importer_{}_{name}", std::process::id()))
}

fn main() {
    const F: u32 = 1000;
    let points: Vec<Sample> = (0..F)
        .map(|i| {
            let f = i as f32;
            (
                [f * 0.01, (f * 0.37).sin(), -f * 0.5],
                [(i % 256) as u8, (i * 7 % 256) as u8, (i * 13 % 256) as u8],
            )
        })
        .collect();
    let good = encode(&points, F);
    let opts = ImportOptions::default();

    let by_extension = temp("cloud.p9x");
    let wrong_extension = temp("cloud.obj");
    let bad_count = temp("bad_count.p9x");
    std::fs::write(&by_extension, &good).unwrap();
    std::fs::write(&wrong_extension, &good).unwrap();
    std::fs::write(&bad_count, encode(&points, F + 5)).unwrap();

    // Without the registration call the format is unknown.
    let defaults = Registry::with_defaults();
    let err = defaults.import(&by_extension, &opts).unwrap_err();
    assert!(matches!(err, IoError::Unsupported(_)), "{err}");

    // The single registration call.
    let mut registry = Registry::with_defaults();
    registry.register_importer(Box::new(P9xImporter));

    for path in [&by_extension, &wrong_extension] {
        let asset = registry.import(path, &opts).unwrap();
        assert_eq!(asset.source_format, FORMAT);
        assert_eq!(asset.points.len(), 1);
        let cloud = &asset.points[0];
        assert_eq!(cloud.positions.len(), F as usize);
        for ((p, c), (want_p, want_c)) in cloud
            .positions
            .iter()
            .zip(cloud.colors.as_ref().unwrap())
            .zip(&points)
        {
            assert_eq!(p, want_p);
            assert_eq!(c, &[want_c[0], want_c[1], want_c[2], 255]);
        }
        println!(
            "{}: {} points, format {}",
            path.file_name().unwrap().to_string_lossy(),
            cloud.positions.len(),
            asset.source_format
        );
    }

    // `.obj` extension, P9X1 content: sniffing wins over the extension.
    let capped = registry
        .import(
            &wrong_extension,
            &ImportOptions {
                max_points: Some(100),
                ..ImportOptions::default()
            },
        )
        .unwrap();
    assert_eq!(capped.points[0].positions.len(), 100);

    // A count that disagrees with the payload is a typed parse error.
    let err = registry.import(&bad_count, &opts).unwrap_err();
    assert!(
        matches!(
            err,
            IoError::Parse {
                format: "p9x",
                offset: 4,
                ..
            }
        ),
        "{err}"
    );
    println!("bad count rejected: {err}");

    let truncated = temp("truncated.p9x");
    std::fs::write(&truncated, &good[..6]).unwrap();
    let err = registry.import(&truncated, &opts).unwrap_err();
    assert!(matches!(err, IoError::Parse { format: "p9x", .. }), "{err}");

    for path in [by_extension, wrong_extension, bad_count, truncated] {
        std::fs::remove_file(path).unwrap();
    }
    println!("extend_importer ok");
}
