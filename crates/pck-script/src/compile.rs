//! The script compiler: source text to a [`CompiledScript`].
//!
//! The prelude and the user script are parsed, user functions are laid over prelude functions,
//! `param` defaults are evaluated, the timeline is translated to host expressions and the
//! `point` block is generated as one straight-line program in the shared ISA. The compiler holds
//! no per-op knowledge: calls resolve to `fn` definitions first and to the op table second.

mod cg;
mod point;
mod ssa;
mod timeline;
mod util;

use std::collections::{HashMap, HashSet};

use pck_core::isa;

use crate::error::ScriptError;
use crate::ir::{CompiledScript, ParamDecl, PointProgram, Ty};
use crate::parser::{self, Ast, AstKind, FnDef, ParamItem};
use crate::prelude::PRELUDE;
use util::{ncomp, type_err};

/// Maximum number of `param` declarations (registers `r8..r15`).
const MAX_PARAMS: usize = 8;
/// Maximum expanded AST node weight allowed across inlined `fn` call graphs.
const MAX_INLINE_NODES: usize = 8192;

/// Names of transform targets of `set` and `tween`; a param may not use them.
const TARGET_NAMES: [&str; 6] = [
    "morph", "position", "rotation", "scale", "density", "energy",
];

/// Compiles `src` into a point program and a timeline.
///
/// # Errors
/// [`ScriptError::Parse`] for syntax errors, [`ScriptError::Type`] for ill-typed or unresolved
/// code, [`ScriptError::Limit`] for more than eight params, recursive or too deeply nested
/// functions, or programs that do not fit the scratch registers or the instruction limit.
pub fn compile(src: &str) -> Result<CompiledScript, ScriptError> {
    let prelude = parser::parse(PRELUDE)?;
    let user = parser::parse(src)?;
    let mut fns: HashMap<String, FnDef> = prelude
        .fns
        .into_iter()
        .map(|f| (f.name.clone(), f))
        .collect();
    let mut defined = HashSet::new();
    for f in user.fns {
        if !defined.insert(f.name.clone()) {
            return Err(type_err(
                (f.line, f.col),
                format!("function `{}` is defined twice", f.name),
            ));
        }
        fns.insert(f.name.clone(), f);
    }
    check_calls(&fns)?;
    let params = declare_params(&fns, &user.params)?;
    let timeline = match &user.timeline {
        Some(block) => timeline::compile_block(&fns, &params, block)?,
        None => Vec::new(),
    };
    let point = match &user.point {
        Some(block) => point::compile_point(&fns, &params, block)?,
        None => PointProgram {
            code: Vec::new(),
            pool: Vec::new(),
            shape_hash: isa::shape_hash(&[]),
            uses_b: false,
            reads_time: false,
            bound: 0.0,
        },
    };
    Ok(CompiledScript {
        params,
        timeline,
        point,
    })
}

fn declare_params(
    fns: &HashMap<String, FnDef>,
    items: &[ParamItem],
) -> Result<Vec<ParamDecl>, ScriptError> {
    let mut decls: Vec<ParamDecl> = Vec::new();
    for item in items {
        let at = (item.line, item.col);
        if decls.len() >= MAX_PARAMS {
            return Err(ScriptError::Limit(format!(
                "at most {MAX_PARAMS} params; `{}` is number {}",
                item.name,
                decls.len() + 1
            )));
        }
        if TARGET_NAMES.contains(&item.name.as_str()) {
            return Err(type_err(
                at,
                format!(
                    "`{}` is a set/tween target and cannot be a param",
                    item.name
                ),
            ));
        }
        if decls.iter().any(|d| d.name == item.name) {
            return Err(type_err(
                at,
                format!("param `{}` is declared twice", item.name),
            ));
        }
        let (expr, ty) = timeline::host_expr(fns, &decls, &item.value)?;
        let mut earlier = [[0.0f32; 4]; MAX_PARAMS];
        for (slot, d) in earlier.iter_mut().zip(&decls) {
            *slot = d.default;
        }
        let mut default = expr.eval(&earlier, 0.0)?;
        if ty == Ty::Scalar {
            default = [default[0]; 4];
        } else {
            for lane in default.iter_mut().skip(ncomp(ty)) {
                *lane = 0.0;
            }
        }
        decls.push(ParamDecl {
            name: item.name.clone(),
            ty,
            default,
        });
    }
    Ok(decls)
}

fn collect_calls(ast: &Ast) -> (Vec<&str>, usize) {
    let mut calls = Vec::new();
    let mut nodes = 0usize;
    let mut stack = vec![ast];
    while let Some(cur) = stack.pop() {
        nodes = nodes.saturating_add(1);
        match &cur.kind {
            AstKind::Num(_) | AstKind::Ident(_) => {}
            AstKind::Call { name, args } => {
                calls.push(name.as_str());
                for a in args {
                    stack.push(a);
                }
            }
            AstKind::Neg(inner) => stack.push(inner),
            AstKind::Binary { lhs, rhs, .. } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            AstKind::Member { base, .. } => stack.push(base),
        }
    }
    (calls, nodes)
}

struct ChainFrame<'a> {
    name: &'a str,
    calls: Vec<&'a str>,
    next_call: usize,
    depth: usize,
    weight: usize,
}

fn push_chain_frame<'a>(
    name: &'a str,
    def: &'a FnDef,
    stack: &mut Vec<ChainFrame<'a>>,
    on_stack: &mut HashSet<&'a str>,
) -> Result<(), ScriptError> {
    let (calls, body_nodes) = collect_calls(&def.body);
    if body_nodes > MAX_INLINE_NODES {
        return Err(ScriptError::Limit(format!(
            "function `{name}` expands beyond {MAX_INLINE_NODES} inline nodes"
        )));
    }
    on_stack.insert(name);
    stack.push(ChainFrame {
        name,
        calls,
        next_call: 0,
        depth: 1,
        weight: body_nodes,
    });
    Ok(())
}

/// Longest chain and expanded AST node weight of nested `fn` calls starting at `name`;
/// recursion or exponential DAG expansion is a [`ScriptError::Limit`].
fn chain_depth<'a>(
    name: &'a str,
    fns: &'a HashMap<String, FnDef>,
    memo: &mut HashMap<&'a str, (usize, usize)>,
    stack: &mut Vec<ChainFrame<'a>>,
    on_stack: &mut HashSet<&'a str>,
) -> Result<(usize, usize), ScriptError> {
    if let Some(&res) = memo.get(name) {
        return Ok(res);
    }
    let Some(root_def) = fns.get(name) else {
        return Ok((0, 0));
    };

    stack.clear();
    on_stack.clear();
    push_chain_frame(name, root_def, stack, on_stack)?;

    loop {
        let stack_len = stack.len();
        let Some(top) = stack.last_mut() else {
            break;
        };
        if let Some(&callee) = top.calls.get(top.next_call) {
            top.next_call += 1;
            if on_stack.contains(callee) {
                return Err(ScriptError::Limit(format!(
                    "function `{callee}` is recursive"
                )));
            }
            if let Some(&(cd, cw)) = memo.get(callee) {
                top.depth = top.depth.max(1 + cd);
                top.weight = top.weight.saturating_add(cw);
                if top.weight > MAX_INLINE_NODES {
                    return Err(ScriptError::Limit(format!(
                        "function `{}` expands beyond {MAX_INLINE_NODES} inline nodes",
                        top.name
                    )));
                }
                if top.depth > cg::MAX_INLINE_DEPTH {
                    return Err(ScriptError::Limit(format!(
                        "function `{}` nests inline calls deeper than {}",
                        top.name,
                        cg::MAX_INLINE_DEPTH
                    )));
                }
                continue;
            }
            let Some(def) = fns.get(callee) else {
                continue;
            };
            if stack_len >= cg::MAX_INLINE_DEPTH {
                return Err(ScriptError::Limit(format!(
                    "function `{name}` nests inline calls deeper than {}",
                    cg::MAX_INLINE_DEPTH
                )));
            }
            push_chain_frame(callee, def, stack, on_stack)?;
            continue;
        }

        let Some(finished) = stack.pop() else {
            break;
        };
        on_stack.remove(finished.name);
        if finished.depth > cg::MAX_INLINE_DEPTH {
            return Err(ScriptError::Limit(format!(
                "function `{}` nests inline calls deeper than {}",
                finished.name,
                cg::MAX_INLINE_DEPTH
            )));
        }
        if finished.weight > MAX_INLINE_NODES {
            return Err(ScriptError::Limit(format!(
                "function `{}` expands beyond {MAX_INLINE_NODES} inline nodes",
                finished.name
            )));
        }
        memo.insert(finished.name, (finished.depth, finished.weight));
        if let Some(parent) = stack.last_mut() {
            parent.depth = parent.depth.max(1 + finished.depth);
            parent.weight = parent.weight.saturating_add(finished.weight);
            if parent.weight > MAX_INLINE_NODES {
                return Err(ScriptError::Limit(format!(
                    "function `{}` expands beyond {MAX_INLINE_NODES} inline nodes",
                    parent.name
                )));
            }
        } else {
            return Ok((finished.depth, finished.weight));
        }
    }

    Ok((0, 0))
}

/// Rejects recursion and inline nesting beyond the limit among all functions.
fn check_calls(fns: &HashMap<String, FnDef>) -> Result<(), ScriptError> {
    let mut names: Vec<&str> = fns.keys().map(String::as_str).collect();
    names.sort_unstable();
    let mut memo = HashMap::new();
    let mut stack = Vec::new();
    let mut on_stack = HashSet::new();
    for name in names {
        chain_depth(name, fns, &mut memo, &mut stack, &mut on_stack)?;
    }
    Ok(())
}
