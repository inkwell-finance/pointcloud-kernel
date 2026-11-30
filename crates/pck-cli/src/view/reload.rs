//! Live script reload: watches the scene file and the script files it references.
//!
//! Once per second the modification times are polled (a metadata call per file; a file is read
//! only when its time changed). Changed script text is compiled and swapped into the running
//! objects through `Engine::replace_script`; a compile error is printed and the old script keeps
//! running. Any other change (assets, objects, camera, render settings) is reported as
//! "restart to apply" and ignored.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use pck_engine::scene::SceneDesc;
use pck_engine::script::ScriptError;
use pck_engine::{Engine, EngineError};

/// Interval between polls of the file times.
const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Watches one scene file and its `script_file` references.
pub struct Reloader {
    scene_path: PathBuf,
    /// The scene as last read from disk, with scripts updated only where they were applied.
    baseline: SceneDesc,
    /// Watched files and their last seen modification times.
    files: Vec<(PathBuf, Option<SystemTime>)>,
    /// Object name to the script file it references.
    script_files: BTreeMap<String, PathBuf>,
    last_poll: Instant,
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The script file each object references, resolved against the scene file's directory.
fn script_files(scene_path: &Path, raw: &SceneDesc) -> BTreeMap<String, PathBuf> {
    let dir = scene_path.parent().unwrap_or_else(|| Path::new("."));
    raw.objects
        .iter()
        .filter_map(|o| Some((o.name.clone(), dir.join(o.script_file.as_ref()?))))
        .collect()
}

/// Script text with line endings and trailing whitespace normalized, so that an editor that
/// rewrites line endings or strips trailing blanks does not count as a script change.
fn normalized(script: Option<&str>) -> String {
    let text = script.unwrap_or("");
    let mut lines: Vec<&str> = text.lines().map(str::trim_end).collect();
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

/// Names of the objects present in both scenes whose script text differs (after
/// normalization), in the order of `new`.
fn changed_scripts<'a>(old: &SceneDesc, new: &'a SceneDesc) -> Vec<&'a str> {
    new.objects
        .iter()
        .filter(|n| {
            old.objects
                .iter()
                .find(|o| o.name == n.name)
                .is_some_and(|o| normalized(o.script.as_deref()) != normalized(n.script.as_deref()))
        })
        .map(|o| o.name.as_str())
        .collect()
}

/// Line (1-based) of the scene file on which the inline `script` of an object starts, if the
/// text can be found in `raw`.
fn inline_start_line(raw: &str, script: &str) -> Option<usize> {
    let (skip, first) = script
        .lines()
        .enumerate()
        .find(|(_, l)| !l.trim().is_empty())?;
    let rest = &script[script.find(first)?..];
    let pos = raw
        .match_indices(first)
        .map(|(p, _)| p)
        .find(|p| raw[*p..].starts_with(rest))?;
    (raw[..pos].matches('\n').count() + 1).checked_sub(skip)
}

/// Inline `script = '''...'''` (or `\"\"\"`) bodies of a scene text: `(body, 1-based scene line of
/// the body's first line, object name)`. A newline directly after the opening delimiter is not
/// part of the body (TOML), so the body starts on the next line.
fn inline_scripts(raw: &str) -> Vec<(&str, usize, String)> {
    let mut out = Vec::new();
    for (at, _) in raw.match_indices("script") {
        let after = raw[at + "script".len()..].trim_start();
        let Some(after) = after.strip_prefix('=') else {
            continue;
        };
        let after = after.trim_start();
        let Some(delim) = ["'''", "\"\"\""].into_iter().find(|d| after.starts_with(d)) else {
            continue;
        };
        let mut body = &after[delim.len()..];
        if let Some(rest) = body
            .strip_prefix("\r\n")
            .or_else(|| body.strip_prefix('\n'))
        {
            body = rest;
        }
        let Some(end) = body.find(delim) else {
            continue;
        };
        let body_offset = body.as_ptr() as usize - raw.as_ptr() as usize;
        let line = raw[..body_offset].matches('\n').count() + 1;
        let table = raw[..at].rfind("[[object]]").unwrap_or(0);
        let table_end = raw[body_offset + end..]
            .find("[[")
            .map_or(raw.len(), |e| body_offset + end + e);
        let name = raw[table..table_end]
            .lines()
            .find_map(|l| {
                let rest = l
                    .trim()
                    .strip_prefix("name")?
                    .trim_start()
                    .strip_prefix('=')?;
                let rest = rest.trim().trim_matches(['"', '\'']);
                Some(rest.to_string())
            })
            .unwrap_or_default();
        out.push((&body[..end], line, name));
    }
    out
}

/// The message for a failed scene load. A script error of an inline script is attributed to its
/// object and to the line of the scene file; anything else is reported as is.
fn describe_load_error(raw: &str, scene: &Path, error: &EngineError) -> String {
    let plain = format!("error: reload {}: {error}", scene.display());
    let EngineError::Script(
        ScriptError::Parse { line, col, message } | ScriptError::Type { line, col, message },
    ) = error
    else {
        return plain;
    };
    let found = inline_scripts(raw).into_iter().find(|(body, _, _)| {
        pck_engine::script::compile(body)
            .err()
            .is_some_and(|e| e.to_string() == error.to_string().trim_start_matches("script: "))
    });
    match found {
        Some((_, start, name)) => format!(
            "error: {}:{}:{col}: script of object `{name}`: {message}",
            scene.display(),
            start + *line as usize - 1
        ),
        None => plain,
    }
}

/// Names of the parts of `new` that differ from `old` other than object scripts.
fn non_script_changes(old: &SceneDesc, new: &SceneDesc) -> Vec<&'static str> {
    let strip = |s: &SceneDesc| {
        s.objects
            .iter()
            .cloned()
            .map(|mut o| {
                o.script = None;
                o
            })
            .collect::<Vec<_>>()
    };
    let mut out = Vec::new();
    if old.assets != new.assets {
        out.push("assets");
    }
    if strip(old) != strip(new) {
        out.push("objects");
    }
    if old.camera != new.camera {
        out.push("camera");
    }
    if old.render != new.render {
        out.push("render settings");
    }
    out
}

impl Reloader {
    /// Reads the scene at `scene_path` as the baseline and starts watching it.
    ///
    /// # Errors
    /// The scene file cannot be read or parsed.
    pub fn new(scene_path: &Path) -> Result<Self, EngineError> {
        let baseline = SceneDesc::load(scene_path)?;
        let mut reloader = Self {
            scene_path: scene_path.to_path_buf(),
            baseline,
            files: Vec::new(),
            script_files: BTreeMap::new(),
            last_poll: Instant::now(),
        };
        reloader.rescan();
        Ok(reloader)
    }

    /// Rebuilds the watch list from the scene file's current text.
    fn rescan(&mut self) {
        self.script_files = std::fs::read_to_string(&self.scene_path)
            .ok()
            .and_then(|text| SceneDesc::from_toml_str(&text).ok())
            .map(|raw| script_files(&self.scene_path, &raw))
            .unwrap_or_default();
        let mut paths = vec![self.scene_path.clone()];
        paths.extend(self.script_files.values().cloned());
        paths.dedup();
        self.files = paths
            .into_iter()
            .map(|p| {
                let time = modified(&p);
                (p, time)
            })
            .collect();
    }

    /// Polls the file times (at most once per second) and applies script changes to `engine`.
    /// Everything is reported on stderr; nothing here is fatal.
    pub fn poll(&mut self, engine: &mut Engine) {
        if self.last_poll.elapsed() < POLL_INTERVAL {
            return;
        }
        self.last_poll = Instant::now();
        if self.files.iter().all(|(p, t)| modified(p) == *t) {
            return;
        }
        self.rescan();
        let new = match SceneDesc::load(&self.scene_path) {
            Ok(scene) => scene,
            Err(e) => {
                let raw = std::fs::read_to_string(&self.scene_path).unwrap_or_default();
                eprintln!("{}", describe_load_error(&raw, &self.scene_path, &e));
                return;
            }
        };
        let changes = non_script_changes(&self.baseline, &new);
        if !changes.is_empty() {
            eprintln!(
                "reload: restart to apply changes to {} (ignored)",
                changes.join(", ")
            );
        }
        let raw = std::fs::read_to_string(&self.scene_path).unwrap_or_default();
        for name in changed_scripts(&self.baseline, &new) {
            let Some(object) = new.objects.iter().find(|o| o.name == name) else {
                continue;
            };
            let Some(slot) = self.baseline.objects.iter_mut().find(|o| o.name == name) else {
                continue;
            };
            let file = self
                .script_files
                .get(&object.name)
                .unwrap_or(&self.scene_path);
            match engine.replace_script(&object.name, object.script.as_deref().unwrap_or("")) {
                Ok(()) => {
                    eprintln!("reload: replaced the script of `{}`", object.name);
                    slot.script.clone_from(&object.script);
                }
                Err(e) => {
                    let inline = !self.script_files.contains_key(&object.name);
                    let start = inline
                        .then(|| inline_start_line(&raw, object.script.as_deref().unwrap_or("")))
                        .flatten();
                    match (&e, start) {
                        (
                            EngineError::Script(
                                ScriptError::Parse { line, col, message }
                                | ScriptError::Type { line, col, message },
                            ),
                            Some(start),
                        ) => eprintln!(
                            "error: {}:{}:{col}: script of object `{}`: {message}",
                            file.display(),
                            start + *line as usize - 1,
                            object.name
                        ),
                        _ if inline => eprintln!(
                            "error: {}: in the script of object `{}`: {e}",
                            file.display(),
                            object.name
                        ),
                        _ => eprintln!("error: {}: {e}", file.display()),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pck_engine::scene::ObjectDesc;

    fn scene(scripts: &[(&str, &str)]) -> SceneDesc {
        SceneDesc {
            objects: scripts
                .iter()
                .map(|(name, script)| ObjectDesc {
                    name: (*name).to_string(),
                    script: Some((*script).to_string()),
                    ..ObjectDesc::default()
                })
                .collect(),
            ..SceneDesc::default()
        }
    }

    #[test]
    fn unchanged_scripts_are_not_reported() {
        let a = scene(&[
            ("left", "timeline { wait 1; }\n"),
            ("right", "timeline { }"),
        ]);
        assert!(changed_scripts(&a, &a).is_empty());
        let crlf = scene(&[
            ("left", "timeline { wait 1; }  \r\n\r\n"),
            ("right", "timeline { }"),
        ]);
        assert!(changed_scripts(&a, &crlf).is_empty());
    }

    #[test]
    fn one_changed_script_reports_exactly_that_object() {
        let old = scene(&[("left", "a"), ("middle", "b"), ("right", "c")]);
        let new = scene(&[("left", "a2"), ("middle", "b"), ("right", "c")]);
        assert_eq!(changed_scripts(&old, &new), vec!["left"]);
    }

    #[test]
    fn broken_inline_script_is_attributed_to_object_and_scene_line() {
        let script = "timeline {\n  morph morph morph;\n}\n";
        let raw = format!(
            "version = 1\n[[object]]\nname = \"left\"\nscript = '''\n{script}'''\n[[object]]\nname = \"right\"\n"
        );
        let script_error = pck_engine::script::compile(script).unwrap_err();
        let ScriptError::Parse { line, col, .. } = script_error else {
            panic!("expected a parse error, got {script_error}");
        };
        let error = EngineError::from(pck_engine::script::compile(script).unwrap_err());
        let message = describe_load_error(&raw, Path::new("s.toml"), &error);
        assert!(message.contains("`left`"), "{message}");
        // the body starts on scene line 5
        assert!(
            message.contains(&format!("s.toml:{}:{col}", 4 + line)),
            "{message}"
        );
    }

    #[test]
    fn inline_script_start_line_is_found() {
        let raw = "x = 1\n[[object]]\nscript = \'\'\'\ntimeline {\n  wait 1;\n}\n\'\'\'\n";
        let script = "timeline {\n  wait 1;\n}\n";
        assert_eq!(inline_start_line(raw, script), Some(4));
        assert_eq!(inline_start_line(raw, "other"), None);
    }
}
