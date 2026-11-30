//! Shader composer: named modules, `//#include`, flat `//#if`/`//#else`/`//#endif`, and `{{SLOT}}`
//! replacement (ARCHITECTURE section 7.2).

use std::collections::{BTreeMap, BTreeSet};

use pck_core::MathProfile;

use crate::context::GpuContext;
use crate::error::GpuError;
use crate::records::wgsl_records;

/// Default text of the `POINT_PROGRAM` slot: the generated interpreter.
const DEFAULT_POINT_PROGRAM: &str =
    "let o = &objects[object_index]; pck_vm((*o).ids.z, (*o).ids.w, pool_base, r);";

/// Builds shaders from named modules.
#[derive(Clone, Debug)]
pub struct ShaderComposer {
    modules: BTreeMap<String, String>,
    defines: BTreeSet<String>,
    slots: BTreeMap<String, String>,
    math_profile: MathProfile,
}

impl Default for ShaderComposer {
    fn default() -> Self {
        Self::new()
    }
}

/// Conditional state of the flat `//#if` block being processed.
struct Cond {
    active: bool,
    seen_else: bool,
}

fn shader_err(name: &str, line: usize, message: &str) -> GpuError {
    GpuError::Shader {
        name: name.to_string(),
        message: format!("line {line}: {message}"),
    }
}

/// Parses `//#include "name"`; `None` when the line is not an include directive.
fn parse_include(trimmed: &str) -> Option<Option<&str>> {
    let rest = trimmed.strip_prefix("//#include")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim();
    Some(
        rest.strip_prefix('"')
            .and_then(|r| r.strip_suffix('"'))
            .filter(|n| !n.is_empty() && !n.contains('"')),
    )
}

impl ShaderComposer {
    /// A composer holding the built-in modules (`FastGpu` math profile) and the default
    /// `POINT_PROGRAM` slot.
    pub fn new() -> Self {
        Self::with_profile(MathProfile::FastGpu)
    }

    /// A composer configured for `profile` (`FastGpu` or `StrictDeterministic`).
    pub fn with_profile(profile: MathProfile) -> Self {
        let mut c = Self {
            modules: BTreeMap::new(),
            defines: BTreeSet::new(),
            slots: BTreeMap::new(),
            math_profile: profile,
        };
        c.add_module("abi", &pck_core::abi::wgsl_prelude());
        c.add_module("bindings", pck_core::abi::WGSL_SCENE_BINDINGS);
        c.add_module("hash", pck_core::hash::WGSL);
        c.add_module("sample", pck_core::sample::WGSL);
        c.add_module("vm", &pck_core::isa::wgsl_vm());
        c.add_module("records", &wgsl_records());
        c.add_module("point", include_str!("shaders/point.wgsl"));
        c.set_slot("POINT_PROGRAM", DEFAULT_POINT_PROGRAM);
        c.set_math_profile(profile);
        c
    }

    /// Active math profile.
    pub fn math_profile(&self) -> MathProfile {
        self.math_profile
    }

    /// Switches the active math profile, swapping `isa_helpers` and `sample` and syncing `STRICT_MATH`.
    pub fn set_math_profile(&mut self, profile: MathProfile) {
        self.math_profile = profile;
        self.add_module("isa_helpers", &pck_core::isa::wgsl_helpers(profile));
        self.add_module("sample", &pck_core::sample::wgsl_for(profile));
        match profile {
            MathProfile::FastGpu => {
                self.defines.remove("STRICT_MATH");
            }
            MathProfile::StrictDeterministic => {
                self.defines.insert("STRICT_MATH".to_string());
            }
        }
    }

    /// Registers (or replaces) a module.
    pub fn add_module(&mut self, name: &str, source: &str) {
        self.modules.insert(name.to_string(), source.to_string());
    }

    /// Turns the `//#if NAME` condition on.
    pub fn define(&mut self, name: &str) {
        if name == "STRICT_MATH" {
            self.set_math_profile(MathProfile::StrictDeterministic);
        } else {
            self.defines.insert(name.to_string());
        }
    }

    /// Turns the `//#if NAME` condition off.
    pub fn undefine(&mut self, name: &str) {
        if name == "STRICT_MATH" {
            self.set_math_profile(MathProfile::FastGpu);
        } else {
            self.defines.remove(name);
        }
    }

    /// Sets the text that replaces `{{NAME}}`.
    pub fn set_slot(&mut self, name: &str, text: &str) {
        self.slots.insert(name.to_string(), text.to_string());
    }

    /// Expands module `root` into one WGSL source string.
    pub fn compose(&self, root: &str) -> Result<String, GpuError> {
        let mut included = BTreeSet::new();
        let mut out = String::new();
        self.expand(root, &mut included, &mut out)?;
        Ok(out)
    }

    fn replace_slots(&self, module: &str, line_no: usize, line: &str) -> Result<String, GpuError> {
        let mut out = String::with_capacity(line.len());
        let mut rest = line;
        while let Some(open) = rest.find("{{") {
            let (head, tail) = rest.split_at(open);
            out.push_str(head);
            let Some(close) = tail.find("}}") else {
                return Err(shader_err(module, line_no, "unterminated `{{` slot"));
            };
            let slot = tail[2..close].trim();
            let text = self
                .slots
                .get(slot)
                .ok_or_else(|| shader_err(module, line_no, &format!("slot `{slot}` is not set")))?;
            out.push_str(text);
            rest = &tail[close + 2..];
        }
        out.push_str(rest);
        Ok(out)
    }

    fn expand(
        &self,
        name: &str,
        included: &mut BTreeSet<String>,
        out: &mut String,
    ) -> Result<(), GpuError> {
        let source = self.modules.get(name).ok_or_else(|| GpuError::Shader {
            name: name.to_string(),
            message: "unknown module".to_string(),
        })?;
        included.insert(name.to_string());
        let mut cond: Option<Cond> = None;
        for (index, line) in source.lines().enumerate() {
            let line_no = index + 1;
            let trimmed = line.trim();
            if let Some(flag) = trimmed.strip_prefix("//#if ") {
                if cond.is_some() {
                    return Err(shader_err(name, line_no, "nested `//#if` is not allowed"));
                }
                cond = Some(Cond {
                    active: self.defines.contains(flag.trim()),
                    seen_else: false,
                });
                continue;
            }
            if trimmed == "//#else" {
                match cond.as_mut() {
                    Some(c) if !c.seen_else => {
                        c.active = !c.active;
                        c.seen_else = true;
                    }
                    Some(_) => return Err(shader_err(name, line_no, "duplicate `//#else`")),
                    None => return Err(shader_err(name, line_no, "`//#else` without `//#if`")),
                }
                continue;
            }
            if trimmed == "//#endif" {
                if cond.take().is_none() {
                    return Err(shader_err(name, line_no, "`//#endif` without `//#if`"));
                }
                continue;
            }
            if cond.as_ref().is_some_and(|c| !c.active) {
                continue;
            }
            if let Some(target) = parse_include(trimmed) {
                let target =
                    target.ok_or_else(|| shader_err(name, line_no, "malformed `//#include`"))?;
                if !self.modules.contains_key(target) {
                    return Err(shader_err(
                        name,
                        line_no,
                        &format!("unknown include `{target}`"),
                    ));
                }
                if !included.contains(target) {
                    self.expand(target, included, out)?;
                }
                continue;
            }
            out.push_str(&self.replace_slots(name, line_no, line)?);
            out.push('\n');
        }
        if cond.is_some() {
            return Err(shader_err(
                name,
                source.lines().count(),
                "`//#if` without `//#endif`",
            ));
        }
        Ok(())
    }

    /// Composes `root` and compiles it, reporting a validation failure as [`GpuError::Shader`].
    pub fn create_module(
        &self,
        ctx: &GpuContext,
        label: &str,
        root: &str,
    ) -> Result<wgpu::ShaderModule, GpuError> {
        let source = self.compose(root)?;
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        match pollster::block_on(scope.pop()) {
            Some(error) => Err(GpuError::Shader {
                name: label.to_string(),
                message: error.to_string(),
            }),
            None => Ok(module),
        }
    }
}
