//! Source conventions enforced over the whole workspace tree: size, forbidden constructs, docs.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::path::{Path, PathBuf};

const MAX_LINES: usize = 600;

const FORBIDDEN: &[(&str, &str)] = &[
    (".unwrap()", "forbidden .unwrap()"),
    (".expect(", "forbidden .expect("),
    ("panic!(", "forbidden panic!"),
    ("todo!(", "forbidden todo!"),
    ("unimplemented!(", "forbidden unimplemented!"),
    ("dbg!(", "forbidden dbg!"),
    ("println!(", "forbidden println!/eprintln!"),
    ("print!(", "forbidden print!/eprint!"),
    ("static mut ", "forbidden static mut"),
];

const GLOBAL_TYPES: &[&str] = &["Mutex", "RwLock", "Atomic", "OnceLock", "RefCell"];

/// A rule hit: 1-based line and a rule description.
#[derive(Debug, PartialEq, Eq)]
struct Finding {
    line: usize,
    rule: String,
}

/// Blanks the content between double quotes (char literal `'"'` is neutralised first).
fn strip_strings(line: &str) -> String {
    let line = line.replace("'\"'", "' '");
    let mut out = String::new();
    let mut inside = false;
    let mut escaped = false;
    for c in line.chars() {
        if inside {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                inside = false;
            }
        } else if c == '"' {
            inside = true;
        } else {
            out.push(c);
        }
    }
    out
}

/// Code part of a line: strings removed and trailing `//` comment cut off.
fn code_part(line: &str) -> String {
    let s = strip_strings(line);
    match s.find("//") {
        Some(i) => s[..i].to_string(),
        None => s,
    }
}

fn has_unsafe_token(code: &str) -> bool {
    let bytes = code.as_bytes();
    code.match_indices("unsafe").any(|(i, _)| {
        let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let before = i == 0 || !ident(bytes[i - 1]);
        let after = bytes.get(i + 6).is_none_or(|b| !ident(*b));
        before && after
    })
}

fn is_global_static(code: &str) -> bool {
    let t = code.trim_start();
    let t = t.strip_prefix("pub").map_or(t, |r| {
        let r = r.trim_start();
        if r.starts_with('(') {
            r.find(')').map_or(r, |i| r[i + 1..].trim_start())
        } else {
            r
        }
    });
    t.starts_with("static ") && GLOBAL_TYPES.iter().any(|ty| code.contains(ty))
}

/// Scans library source (everything before the first `#[cfg(test)]` line).
fn scan_library(src: &str, allow_print: bool) -> Vec<Finding> {
    let mut out = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        if raw.starts_with("#[cfg(test)]") {
            break;
        }
        let line = idx + 1;
        if raw.trim_start().starts_with("//") {
            continue;
        }
        let code = code_part(raw);
        let mut hit = |rule: &str| {
            out.push(Finding {
                line,
                rule: rule.to_string(),
            })
        };
        for (pat, rule) in FORBIDDEN {
            let is_print = pat.contains("print");
            if code.contains(pat) && !(allow_print && is_print) {
                hit(rule);
            }
        }
        if has_unsafe_token(&code) {
            hit("forbidden unsafe");
        }
        if code.contains("lazy_static!") {
            hit("forbidden lazy_static!");
        }
        if code.contains("thread_local!") {
            hit("forbidden thread_local!");
        }
        if is_global_static(&code) {
            hit("mutable global state (static with interior mutability)");
        }
    }
    out
}

fn doc_header_missing(src: &str) -> bool {
    src.lines()
        .find(|l| !l.trim().is_empty())
        .is_none_or(|l| !l.starts_with("//!"))
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            walk(&p, out);
        } else if matches!(p.extension().and_then(|e| e.to_str()), Some("rs" | "wgsl")) {
            out.push(p);
        }
    }
}

fn workspace_findings() -> Vec<String> {
    let crates = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../")).to_path_buf();
    let mut findings = Vec::new();
    let mut crate_dirs: Vec<PathBuf> = fs::read_dir(&crates)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    crate_dirs.sort();
    let mut scanned = 0usize;
    for cdir in crate_dirs {
        let cname = cdir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        for sub in ["src", "tests"] {
            let mut files = Vec::new();
            walk(&cdir.join(sub), &mut files);
            for f in files {
                scanned += 1;
                let text = fs::read_to_string(&f).unwrap();
                let shown = f.to_string_lossy().replace('\\', "/");
                let n = text.lines().count();
                if n > MAX_LINES {
                    findings.push(format!("{shown}:{n}: file longer than {MAX_LINES} lines"));
                }
                if f.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                if doc_header_missing(&text) {
                    findings.push(format!("{shown}:1: missing leading //! doc line"));
                }
                if sub == "src" {
                    for fd in scan_library(&text, cname == "pck-cli") {
                        findings.push(format!("{shown}:{}: {}", fd.line, fd.rule));
                    }
                }
            }
        }
    }
    assert!(
        scanned > 0,
        "no source files found under {}",
        crates.display()
    );
    findings
}

#[test]
fn workspace_follows_conventions() {
    let findings = workspace_findings();
    assert!(
        findings.is_empty(),
        "{} convention findings:\n{}",
        findings.len(),
        findings.join("\n")
    );
}

fn rules(src: &str) -> Vec<String> {
    scan_library(src, false)
        .into_iter()
        .map(|f| f.rule)
        .collect()
}

#[test]
fn forbidden_calls_fire_on_positives() {
    let cases = [
        ("let a = x.unwrap();", ".unwrap()"),
        ("let a = x.expect(\"m\");", ".expect("),
        ("panic!(\"no\");", "panic!"),
        ("todo!();", "todo!"),
        ("unimplemented!();", "unimplemented!"),
        ("dbg!(x);", "dbg!"),
        ("println!(\"hi\");", "println!"),
        ("eprintln!(\"hi\");", "println!"),
        ("print!(\"hi\");", "print!"),
        ("static mut N: u32 = 0;", "static mut"),
    ];
    for (src, needle) in cases {
        let r = rules(src);
        assert!(r.iter().any(|m| m.contains(needle)), "{src}: {r:?}");
    }
}

#[test]
fn near_miss_names_are_not_findings() {
    for src in [
        "let a = x.unwrap_or(1);",
        "let a = x.unwrap_or_else(|| 1);",
        "let a = x.unwrap_or_default();",
        "let a = r.expect_err_free();",
        "let unsafety = 1;",
        "fn my_unsafe_name() {}",
        "let s: &'static str = \"a\";",
    ] {
        assert_eq!(rules(src), Vec::<String>::new(), "{src}");
    }
}

#[test]
fn unsafe_token_fires() {
    for src in [
        "unsafe { f() }",
        "pub unsafe fn f() {}",
        "unsafe impl Send for X {}",
    ] {
        assert!(
            rules(src).contains(&"forbidden unsafe".to_string()),
            "{src}"
        );
    }
}

#[test]
fn comments_strings_and_test_modules_are_ignored() {
    let src = "// x.unwrap()\n/// panic!(\"doc\")\nlet s = \"call .unwrap() and unsafe {\";\nlet c = '\"'; let t = 1; // dbg!(t)\n";
    assert_eq!(scan_library(src, false), vec![]);
    let src = "fn ok() {}\n#[cfg(test)]\nmod tests {\n    fn t() { Some(1).unwrap(); panic!(\"x\"); }\n}\n";
    assert_eq!(scan_library(src, false), vec![]);
}

#[test]
fn finding_reports_the_right_line() {
    let src = "fn a() {}\n\nfn b() { x.unwrap(); }\n";
    assert_eq!(
        scan_library(src, false),
        vec![Finding {
            line: 3,
            rule: "forbidden .unwrap()".into()
        }]
    );
}

#[test]
fn print_rule_is_exempt_only_for_cli() {
    let src = "println!(\"x\");\neprintln!(\"y\");\nprint!(\"z\");\n";
    assert_eq!(scan_library(src, true), vec![]);
    assert_eq!(scan_library(src, false).len(), 3);
    let both = "println!(\"x\"); x.unwrap();";
    assert_eq!(scan_library(both, true).len(), 1);
}

#[test]
fn mutable_global_state_fires() {
    for src in [
        "lazy_static! { static ref X: u32 = 1; }",
        "thread_local! { static X: u32 = 1; }",
        "static COUNTER: AtomicUsize = AtomicUsize::new(0);",
        "pub static CELL: OnceLock<u32> = OnceLock::new();",
        "pub(crate) static M: Mutex<u32> = Mutex::new(0);",
        "static R: RwLock<u32> = RwLock::new(0);",
        "static C: RefCell<u32> = RefCell::new(0);",
    ] {
        assert!(!rules(src).is_empty(), "{src}");
    }
}

#[test]
fn plain_statics_and_lifetimes_are_fine() {
    for src in [
        "static NAMES: [&str; 2] = [\"a\", \"b\"];",
        "pub static TABLE: &[(u32, u32)] = &[];",
        "fn f(x: &'static str) -> Option<Mutex<u32>> { None }",
        "let atomic_like = 1;",
    ] {
        assert_eq!(rules(src), Vec::<String>::new(), "{src}");
    }
}

#[test]
fn doc_header_rule() {
    assert!(!doc_header_missing("\n//! Doc.\nfn a() {}\n"));
    assert!(doc_header_missing("fn a() {}\n//! late\n"));
    assert!(doc_header_missing("// plain\n//! doc\n"));
    assert!(doc_header_missing(""));
}
