//! Scene file schema: defaults, round trip, version gate, validation rules and `load`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_engine::error::EngineError;
use pck_engine::scene::*;

const MIN: &str = r#"
version = 1
[assets.a]
proc = "sphere"
[[object]]
name = "o"
source = "a"
"#;

fn parse(extra_obj: &str, extra_top: &str) -> Result<SceneDesc, EngineError> {
    SceneDesc::from_toml_str(&format!(
        "version = 1\n[assets.a]\nproc = \"sphere\"\n{extra_top}\n[[object]]\nname = \"o\"\nsource = \"a\"\n{extra_obj}\n"
    ))
}

fn scene_err(r: Result<SceneDesc, EngineError>, needle: &str) {
    match r {
        Err(EngineError::Scene(m)) => assert!(m.contains(needle), "`{m}` lacks `{needle}`"),
        other => panic!("expected Scene error naming `{needle}`, got {other:?}"),
    }
}

#[test]
fn minimal_scene_defaults() {
    let s = SceneDesc::from_toml_str(MIN).unwrap();
    assert_eq!(s.version, 1);
    assert_eq!(s.objects.len(), 1);
    let o = &s.objects[0];
    assert_eq!(o.scale, [1.0, 1.0, 1.0]);
    assert_eq!(o.seed, 17);
    assert_eq!(o.speed, 1.0);
    assert!(o.visible);
    assert_eq!(o.blend, BlendDesc::Opaque);
    assert_eq!(o.points_per_atom_log2(14), 26);
    assert_eq!(o.logical_points(14), 1u128 << 40);
    assert_eq!(s.render.mode, ModeDesc::Hq);
    assert_eq!(s.render.width, 1920);
    assert_eq!(s.render.atoms_log2, 14);
    assert_eq!(s.render.resolved_target_spp(), 8.0);
    assert_eq!(s.render.resolved_sample_budget(), 16 * 1920 * 1080);
    assert_eq!(s.render.tonemap, TonemapDesc::Filmic);
    assert!(s.render.edl && s.render.hole_fill && !s.render.bloom);
    assert_eq!(s.render.ambient, 0.25);
    assert_eq!(s.camera.eye, [0.0, 0.0, 3.0]);
    assert_eq!(s.camera.fov_y_deg, 45.0);
    assert_eq!(s.render.dt, 1.0 / 120.0);
    assert_eq!(s.assets["a"].point_mass, PointMassDesc::Area);
}

#[test]
fn fast_mode_defaults_and_explicit_budget() {
    let s = SceneDesc::from_toml_str(&format!(
        "{MIN}\n[render]\nmode = \"fast\"\nwidth = 100\nheight = 50\n"
    ))
    .unwrap();
    assert_eq!(s.render.resolved_target_spp(), 4.0);
    assert_eq!(s.render.resolved_sample_budget(), 5000);
    let s = SceneDesc::from_toml_str(&format!(
        "{MIN}\n[render]\nsample_budget = 77\ntarget_spp = 2.5\n"
    ))
    .unwrap();
    assert_eq!(s.render.resolved_sample_budget(), 77);
    assert_eq!(s.render.resolved_target_spp(), 2.5);
}

#[test]
fn q_overrides_points() {
    let s = parse("q = 22", "[render]\natoms_log2 = 19").unwrap();
    assert_eq!(s.objects[0].logical_points(19), 1u128 << 41);
    let s = parse("points = 1000.0\nq = 5", "").unwrap();
    assert_eq!(s.objects[0].points_per_atom_log2(14), 5);
    let s = parse("points = 16385.0", "").unwrap();
    assert_eq!(s.objects[0].points_per_atom_log2(14), 1);
}

const FULL: &str = r#"
version = 1
[assets.a]
path = "a.obj"
point_mass = "equal"
surfel_k = 12
texel_subdivide = true
max_points = 1000000
max_prims = 500
[assets.b]
proc = "torus"
[[object]]
name = "first"
source = "a"
points = 1e9
q = 7
blend = "additive"
script = "timeline { morph \"b\" over 2; }"
position = [1.0, 2.0, 3.0]
rotation = [10.0, 20.0, 30.0]
scale = [2.0, 3.0, 4.0]
fit = 1.5
level = 3
seed = 99
phase = 0.5
speed = 2.0
two_sided = true
unlit = true
point_size = 2.0
energy = 3.0
density = 0.5
visible = false
[[object]]
name = "second"
source = "b"
[camera]
eye = [1.0, 2.0, 5.0]
target = [0.0, 0.5, 0.0]
up = [0.0, 0.0, 1.0]
fov_y_deg = 60.0
near = 0.5
far = 50.0
[render]
width = 640
height = 360
mode = "fast"
atoms_log2 = 12
target_spp = 3.0
sample_budget = 123456
budget_per_pixel = 2.0
proxy_px = 0.0
hq_depth_tolerance = 0.02
work_item_capacity = 4096
memory_budget_mib = 512
hole_fill = false
edl = false
edl_strength = 2.0
bloom = true
bloom_strength = 0.5
tonemap = "exposure"
exposure = 1.5
additive = "canvas"
progressive = true
background = [0.25, 0.5, 0.75]
light_dir = [0.0, 1.0, 0.0]
ambient = 0.5
sampler = "hashed"
budget = "rounded"
exec = "vm"
identity_maps = false
transport = "hilbert"
seed = 5
dt = 0.0625
upload_mib_per_frame = 4.0
"#;

#[test]
fn full_scene_round_trips() {
    let s = SceneDesc::from_toml_str(FULL).unwrap();
    assert_eq!(s.objects[0].q, Some(7));
    assert_eq!(s.objects[0].blend, BlendDesc::Additive);
    assert_eq!(s.render.transport, TransportDesc::Hilbert);
    assert_eq!(s.render.sample_budget, Some(123456));
    let text = s.to_toml_string().unwrap();
    let back = SceneDesc::from_toml_str(&text).unwrap();
    assert_eq!(s, back);
    let default = SceneDesc::from_toml_str(MIN).unwrap();
    assert_eq!(
        default,
        SceneDesc::from_toml_str(&default.to_toml_string().unwrap()).unwrap()
    );
}

#[test]
fn conversions() {
    use pck_bake::types::{PointMass, TransportMode};
    assert_eq!(PointMass::from(PointMassDesc::Equal), PointMass::Equal);
    assert_eq!(PointMass::from(PointMassDesc::Area), PointMass::Area);
    assert_eq!(
        TransportMode::from(TransportDesc::Index),
        TransportMode::Index
    );
    assert_eq!(
        TransportMode::from(TransportDesc::Optimal),
        TransportMode::Optimal
    );
}

#[test]
fn version_gate() {
    let r = SceneDesc::from_toml_str("version = 2\nfuture_key = 1\n[mystery]\nx = 1\n");
    assert!(
        matches!(
            r,
            Err(EngineError::UnsupportedVersion {
                found: 2,
                supported: 1
            })
        ),
        "{r:?}"
    );
    scene_err(SceneDesc::from_toml_str("[render]\nwidth = 4\n"), "version");
    scene_err(SceneDesc::from_toml_str("version = \"1\"\n"), "version");
    scene_err(SceneDesc::from_toml_str("version = = 1"), "");
}

#[test]
fn unknown_keys_rejected() {
    scene_err(parse("colour = 3", ""), "colour");
    scene_err(parse("", "[render]\nbogus_setting = 1"), "bogus_setting");
    scene_err(parse("", "[camera]\nzoom = 1"), "zoom");
}

#[test]
fn asset_needs_exactly_one_source() {
    scene_err(
        SceneDesc::from_toml_str("version = 1\n[assets.both]\npath = \"x\"\nproc = \"y\"\n"),
        "both",
    );
    scene_err(
        SceneDesc::from_toml_str("version = 1\n[assets.none]\n"),
        "none",
    );
}

#[test]
fn unknown_source_asset() {
    let r = SceneDesc::from_toml_str("version = 1\n[[object]]\nname = \"o\"\nsource = \"ghost\"\n");
    assert!(
        matches!(&r, Err(EngineError::UnknownAsset(a)) if a == "ghost"),
        "{r:?}"
    );
}

#[test]
fn object_name_rules() {
    scene_err(
        parse("", "").and_then(|mut s| {
            s.objects[0].name.clear();
            s.validate()?;
            Ok(s)
        }),
        "name",
    );
    let dup = format!("{MIN}\n[[object]]\nname = \"o\"\nsource = \"a\"\n");
    scene_err(SceneDesc::from_toml_str(&dup), "`o`");
}

#[test]
fn script_and_script_file_exclusive() {
    scene_err(
        parse("script = \"\"\nscript_file = \"x.pck\"", ""),
        "script_file",
    );
}

#[test]
fn object_range_rules() {
    scene_err(parse("points = 0.5", ""), "points");
    scene_err(parse("points = nan", ""), "points");
    scene_err(parse("q = 32", ""), "`q`");
    scene_err(parse("level = 15", ""), "level");
    scene_err(parse("fit = 0.0", ""), "fit");
    scene_err(parse("fit = -1.0", ""), "fit");
    scene_err(parse("scale = [1.0, 0.0, 1.0]", ""), "scale");
    scene_err(parse("energy = -1.0", ""), "energy");
    scene_err(parse("point_size = inf", ""), "point_size");
    scene_err(parse("density = -0.5", ""), "density");
    scene_err(parse("position = [nan, 0.0, 0.0]", ""), "position");
    assert!(parse("level = 14", "").is_ok());
}

#[test]
fn render_range_rules() {
    scene_err(parse("", "[render]\natoms_log2 = 0"), "atoms_log2");
    scene_err(parse("", "[render]\natoms_log2 = 21"), "atoms_log2");
    scene_err(parse("", "[render]\nwidth = 0"), "width");
    scene_err(parse("", "[render]\nheight = 16385"), "height");
    scene_err(
        parse("", "[render]\nlight_dir = [0.0, 0.0, 0.0]"),
        "light_dir",
    );
    scene_err(parse("", "[render]\nambient = 1.5"), "ambient");
    scene_err(parse("", "[render]\nambient = -0.1"), "ambient");
    scene_err(parse("", "[render]\ndt = 0.0"), "dt");
    scene_err(parse("", "[render]\nexposure = -1.0"), "exposure");
    scene_err(parse("", "[render]\nedl_strength = nan"), "edl_strength");
    scene_err(parse("", "[render]\nproxy_px = -1.0"), "proxy_px");
    scene_err(parse("", "[render]\ntarget_spp = -2.0"), "target_spp");
    assert!(parse("", "[render]\nwidth = 16384\nheight = 16384").is_ok());
}

#[test]
fn camera_rules() {
    scene_err(parse("", "[camera]\nfov_y_deg = 0.0"), "fov_y_deg");
    scene_err(parse("", "[camera]\nnear = 0.0"), "near");
    scene_err(parse("", "[camera]\nnear = 2.0\nfar = 1.0"), "far");
    scene_err(parse("", "[camera]\neye = [0.0, 0.0, 0.0]"), "eye");
}

#[test]
fn script_errors() {
    let r = parse("script = \"timeline { wait ; \"", "");
    assert!(matches!(r, Err(EngineError::Script(_))), "{r:?}");
    let r = parse("script = \"timeline { morph \\\"nope\\\" over 1; }\"", "");
    assert!(
        matches!(&r, Err(EngineError::UnknownAsset(a)) if a == "nope"),
        "{r:?}"
    );
    let r = parse(
        "script = \"timeline { loop { par { { load \\\"deep\\\"; } { wait 1; } } } }\"",
        "",
    );
    assert!(
        matches!(&r, Err(EngineError::UnknownAsset(a)) if a == "deep"),
        "{r:?}"
    );
    assert!(parse("script = \"timeline { morph \\\"a\\\" over 1; }\"", "").is_ok());
}

#[test]
fn bind_morph_target_is_checked() {
    let r = parse(
        "script = \"timeline { bind morph \\\"nope\\\" = 0.5; }\"",
        "",
    );
    assert!(
        matches!(&r, Err(EngineError::UnknownAsset(a)) if a == "nope"),
        "{r:?}"
    );
    assert!(parse("script = \"timeline { bind morph \\\"a\\\" = 0.5; }\"", "").is_ok());
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("pck_scene_file_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn load_inlines_scripts_and_resolves_paths() {
    let dir = temp_dir("load");
    std::fs::write(dir.join("m.pck"), "timeline { morph \"a\" over 1; }").unwrap();
    std::fs::write(
        dir.join("s.toml"),
        "version = 1\n[assets.a]\npath = \"models/a.obj\"\n[[object]]\nname = \"o\"\nsource = \"a\"\nscript_file = \"m.pck\"\n",
    )
    .unwrap();
    let s = SceneDesc::load(&dir.join("s.toml")).unwrap();
    let o = &s.objects[0];
    assert_eq!(
        o.script.as_deref(),
        Some("timeline { morph \"a\" over 1; }")
    );
    assert!(o.script_file.is_none());
    let p = std::path::PathBuf::from(s.assets["a"].path.clone().unwrap());
    assert_eq!(p, dir.join("models/a.obj"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn load_missing_files_are_file_errors() {
    let dir = temp_dir("missing");
    let r = SceneDesc::load(&dir.join("nope.toml"));
    assert!(matches!(r, Err(EngineError::File { .. })), "{r:?}");
    std::fs::write(
        dir.join("s.toml"),
        "version = 1\n[assets.a]\nproc = \"x\"\n[[object]]\nname = \"o\"\nsource = \"a\"\nscript_file = \"gone.pck\"\n",
    )
    .unwrap();
    let r = SceneDesc::load(&dir.join("s.toml"));
    assert!(matches!(r, Err(EngineError::File { .. })), "{r:?}");
    std::fs::remove_dir_all(&dir).ok();
}

const BODY: &str =
    "fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32> { return color; }";

fn pass(extra: &str) -> String {
    format!("[render]\n[[render.post_pass]]\n{extra}\n")
}

#[test]
fn inline_post_pass_parses_with_defaults() {
    let s = parse("", &pass(&format!("name = \"look\"\nwgsl = '{BODY}'"))).unwrap();
    let p = &s.render.post_passes[0];
    assert_eq!(
        (p.name.as_str(), p.after.as_str(), p.enabled),
        ("look", "energy", true)
    );
    assert_eq!(p.wgsl.as_deref(), Some(BODY));
    assert!(SceneDesc::default().render.post_passes.is_empty());
    let back = SceneDesc::from_toml_str(&s.to_toml_string().unwrap()).unwrap();
    assert_eq!(back, s);
}

#[test]
fn post_pass_file_is_inlined_by_load() {
    let dir = temp_dir("post_pass");
    std::fs::write(dir.join("look.wgsl"), BODY).unwrap();
    std::fs::write(
        dir.join("s.toml"),
        format!(
            "version = 1\n[assets.a]\nproc = \"sphere\"\n{}[[object]]\nname = \"o\"\nsource = \"a\"\n",
            pass("name = \"look\"\nafter = \"tonemap\"\nwgsl_file = \"look.wgsl\"")
        ),
    )
    .unwrap();
    let s = SceneDesc::load(&dir.join("s.toml")).unwrap();
    let p = &s.render.post_passes[0];
    assert_eq!(p.wgsl.as_deref(), Some(BODY));
    assert!(p.wgsl_file.is_none());
    assert_eq!(p.after, "tonemap");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn post_pass_validation_rules() {
    let two = |a: &str, b: &str| format!("{}[[render.post_pass]]\n{b}\n", pass(a));
    let ok = |n: &str| format!("name = \"{n}\"\nwgsl = '{BODY}'");
    scene_err(
        parse("", &two(&ok("x"), &ok("x"))),
        "duplicate post pass name `x`",
    );
    scene_err(parse("", &pass(&ok("tonemap"))), "collides");
    scene_err(parse("", &pass(&ok(""))), "empty name");
    scene_err(
        parse("", &pass(&format!("{}\nafter = \"nope\"", ok("x")))),
        "unknown pass `nope`",
    );
    scene_err(
        parse(
            "",
            &two(&format!("{}\nafter = \"later\"", ok("first")), &ok("later")),
        ),
        "unknown pass `later`",
    );
    parse(
        "",
        &two(
            &ok("first"),
            &format!("{}\nafter = \"first\"", ok("second")),
        ),
    )
    .unwrap();
    scene_err(
        parse("", &pass(&format!("{}\nwgsl_file = \"a.wgsl\"", ok("x")))),
        "exactly one of `wgsl` and `wgsl_file`",
    );
    scene_err(
        parse("", &pass("name = \"x\"")),
        "exactly one of `wgsl` and `wgsl_file`",
    );
}
