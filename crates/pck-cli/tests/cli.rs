//! End-to-end tests of the `pck` binary: info, convert, render, error reporting and help text.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/fixtures");

/// A fresh working directory removed on drop.
struct Work(PathBuf);

impl Work {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("pck-cli-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn pck(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_pck"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let out = self.pck(args);
        assert!(
            out.status.success(),
            "pck {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

/// The value after `key: ` on the line starting with `key:`.
fn field<'a>(text: &'a str, key: &str) -> &'a str {
    text.lines()
        .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix(": ")))
        .unwrap_or_else(|| panic!("no `{key}:` line in\n{text}"))
        .trim()
}

fn manifest_entry(name: &str) -> serde_json::Value {
    let text = std::fs::read_to_string(format!("{FIXTURES}/manifest.json")).unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&text).unwrap();
    manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"] == name)
        .unwrap_or_else(|| panic!("{name} not in manifest"))
        .clone()
}

/// Checks `info` against the manifest. Meshes compare triangles and distinct positions (an OBJ
/// importer emits one vertex per position/normal/uv tuple); `exact_vertices` also requires the
/// vertex count itself to equal the manifest's. Point clouds compare the point count.
fn check_counts(info: &str, name: &str, exact_vertices: bool) {
    let entry = manifest_entry(name);
    let expect = |key: &str| entry[key].as_u64().unwrap().to_string();
    assert_eq!(field(info, "triangles"), expect("triangle_count"), "{name}");
    assert_eq!(field(info, "points"), expect("point_count"), "{name}");
    if entry["point_count"].as_u64() == Some(0) {
        assert_eq!(
            field(info, "distinct positions"),
            expect("vertex_count"),
            "{name}"
        );
    }
    if exact_vertices {
        assert_eq!(field(info, "vertices"), expect("vertex_count"), "{name}");
    }
}

#[test]
fn info_reports_manifest_counts() {
    let w = Work::new("info");
    for name in ["cube.obj", "sphere_le.ply", "cloud_be.ply"] {
        let info = w.ok(&["info", &fixture(name)]);
        check_counts(&info, name, name.ends_with(".ply"));
    }
}

#[test]
fn info_bake_labels_the_counts() {
    let w = Work::new("bake");
    let info = w.ok(&[
        "info",
        &fixture("cube.obj"),
        "--bake",
        "--atoms-log2",
        "8",
        "--q",
        "10",
    ]);
    assert!(info.contains("resident prims"), "{info}");
    assert!(info.contains("logical points (addressable)"), "{info}");
    assert_eq!(
        field(&info, "logical points (addressable)")
            .split(" = ")
            .nth(1)
            .map(|s| s.split(' ').next().unwrap()),
        Some("262144")
    );
}

#[test]
fn convert_round_trips_counts_and_bounds() {
    let w = Work::new("convert");
    let ply = w.path("cube.ply");
    w.ok(&["convert", &fixture("cube.obj"), ply.to_str().unwrap()]);
    let before = w.ok(&["info", &fixture("cube.obj")]);
    let after = w.ok(&["info", ply.to_str().unwrap()]);
    check_counts(&after, "cube.obj", false);
    assert_eq!(field(&before, "triangles"), field(&after, "triangles"));
    assert_eq!(
        field(&before, "distinct positions"),
        field(&after, "distinct positions")
    );
    assert_eq!(field(&before, "bounds min"), field(&after, "bounds min"));
    assert_eq!(field(&before, "bounds max"), field(&after, "bounds max"));
}

#[test]
fn convert_rejects_unknown_extension() {
    let w = Work::new("badext");
    let out = w.pck(&["convert", &fixture("cube.obj"), "cube.nope"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).starts_with("error:"));
}

fn decode(path: &Path) -> image::RgbaImage {
    image::open(path).unwrap().to_rgba8()
}

#[test]
fn render_torus_is_non_empty_and_deterministic() {
    let w = Work::new("render");
    let args = |out: &str| {
        w.ok(&[
            "render",
            "proc:torus",
            "--out",
            out,
            "--width",
            "256",
            "--height",
            "144",
            "--stats",
        ])
    };
    let stats = args("a.png");
    args("b.png");
    assert!(stats.contains("logical points (addressable)"), "{stats}");
    assert!(stats.contains("resident prims (stored)"), "{stats}");
    assert!(stats.contains("samples issued (this frame)"), "{stats}");
    let image = decode(&w.path("a.png"));
    assert_eq!(image.dimensions(), (256, 144));
    let lit = image
        .pixels()
        .filter(|p| p.0[0] > 0 || p.0[1] > 0 || p.0[2] > 0)
        .count();
    assert!(
        lit * 50 >= 256 * 144,
        "only {lit} of {} pixels are non-black",
        256 * 144
    );
    assert_eq!(
        std::fs::read(w.path("a.png")).unwrap(),
        std::fs::read(w.path("b.png")).unwrap()
    );
}

#[test]
fn missing_input_fails_with_error_line() {
    let w = Work::new("missing");
    for args in [
        vec!["info", "no-such-file.obj"],
        vec!["render", "no-such-file.obj", "--out", "x.png"],
    ] {
        let out = w.pck(&args);
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("error:"),
            "{args:?}"
        );
    }
}

#[test]
fn help_lists_every_subcommand() {
    let w = Work::new("help");
    let help = w.ok(&["--help"]);
    for name in ["info", "convert", "render", "view", "verify", "bench"] {
        assert!(
            help.lines().any(|l| l.trim_start().starts_with(name)),
            "{name} missing from\n{help}"
        );
    }
    for args in [["view", "--help"], ["bench", "r"]] {
        let mut a = args.to_vec();
        if a[1] != "--help" {
            a.push("--help");
        }
        let text = w.ok(&a);
        for flag in ["--max-fps", "--priority"] {
            assert!(text.contains(flag), "{flag} missing from {a:?}\n{text}");
        }
    }
    let bench = w.ok(&["bench", "--help"]);
    for name in ["r", "sweep", "d", "overflow", "l", "memory", "ceiling"] {
        assert!(
            bench
                .lines()
                .any(|l| l.split_whitespace().next() == Some(name)),
            "bench {name} missing from\n{bench}"
        );
    }
}

#[test]
fn offline_sequence_with_morph_is_deterministic() {
    let w = Work::new("seq");
    std::fs::write(
        w.path("m.toml"),
        "version = 1\n[assets.a]\nproc = \"sphere\"\n[assets.b]\nproc = \"torus\"\n[[object]]\nname = \"o\"\nsource = \"a\"\nq = 6\nfit = 1.0\nscript = \"timeline { wait 0.05; morph \\\"b\\\" over 0.2; }\"\n[render]\nwidth = 64\nheight = 36\natoms_log2 = 8\n",
    )
    .unwrap();
    for dir in ["s1", "s2"] {
        w.ok(&[
            "render",
            "m.toml",
            "--sequence",
            dir,
            "--frames",
            "8",
            "--dt",
            "0.05",
        ]);
    }
    for i in 0..8 {
        let name = format!("frame_{i:05}.png");
        assert_eq!(
            std::fs::read(w.path("s1").join(&name)).unwrap(),
            std::fs::read(w.path("s2").join(&name)).unwrap(),
            "{name}"
        );
    }
    assert_ne!(
        std::fs::read(w.path("s1/frame_00000.png")).unwrap(),
        std::fs::read(w.path("s1/frame_00007.png")).unwrap(),
        "the morph never showed"
    );
}
