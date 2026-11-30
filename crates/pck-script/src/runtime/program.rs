//! Per-script constants shared by every object that runs the script: a table of statement
//! blocks addressed by small ids (so task frames need no heap-allocated paths) and expressions
//! folded to constants once.

use pck_core::isa;

use std::sync::Arc;

use crate::ir::{CompiledScript, Expr, Stmt};

/// Registers an expression may read from its environment: `r7` (time) and `r8..r15` (params).
const ENV_REGS: std::ops::RangeInclusive<u8> = 7..=15;

/// Statement blocks of one script. Block 0 is the timeline; every `loop`, `repeat`, `spawn`
/// body and `par` branch is a further block.
#[derive(Debug)]
pub(super) struct Program {
    /// The script itself.
    pub script: CompiledScript,
    /// Flat `(statement index, branch index)` pairs leading from the timeline to each block.
    paths: Vec<Vec<usize>>,
    /// First fold slot of each block; a statement owns two consecutive slots.
    slot_base: Vec<usize>,
    /// Constant value of each expression slot, when the expression reads no params or time.
    folds: Vec<Option<[f32; 4]>>,
    /// `(block, statement, branch, child block)`, sorted.
    children: Vec<(u32, usize, usize, u32)>,
    /// Interned asset or signal name of each statement (first slot of its pair).
    names: Vec<Option<Arc<str>>>,
}

/// True when `e` can only produce one value: it never reads time or a param register.
fn is_constant(e: &Expr) -> bool {
    let mut pc = 0;
    while pc < e.code.len() {
        let Ok((ins, next)) = isa::decode(&e.code, pc) else {
            return false;
        };
        if ins.regs.iter().any(|r| ENV_REGS.contains(r)) {
            return false;
        }
        pc = next;
    }
    true
}

fn fold(e: &Expr) -> Option<[f32; 4]> {
    if is_constant(e) {
        e.eval(&[[0.0; 4]; 8], 0.0).ok()
    } else {
        None
    }
}

/// The asset or signal name a statement refers to.
fn stmt_name(stmt: &Stmt) -> Option<&str> {
    match stmt {
        Stmt::Morph { target, .. } | Stmt::BindMorph { target, .. } => Some(target.as_str()),
        Stmt::Load(n) | Stmt::Signal(n) | Stmt::Await(n) => Some(n.as_str()),
        _ => None,
    }
}

/// The expressions of a statement, in the order of their fold slots.
fn exprs(stmt: &Stmt) -> [Option<&Expr>; 2] {
    match stmt {
        Stmt::Wait(e) | Stmt::Speed(e) => [Some(e), None],
        Stmt::Morph { duration, .. } => [Some(duration), None],
        Stmt::Set { value, .. } | Stmt::Bind { value, .. } => [Some(value), None],
        Stmt::Tween { to, duration, .. } => [Some(to), Some(duration)],
        Stmt::Repeat { count, .. } => [Some(count), None],
        Stmt::BindMorph { t, .. } => [Some(t), None],
        _ => [None, None],
    }
}

fn resolve<'s>(root: &'s [Stmt], path: &[usize]) -> Option<&'s [Stmt]> {
    let mut block = root;
    for pair in path.chunks(2) {
        let [si, bi] = pair else { return None };
        block = match block.get(*si)? {
            Stmt::Loop(b) | Stmt::Spawn(b) => b.as_slice(),
            Stmt::Repeat { body, .. } => body.as_slice(),
            Stmt::Par(v) => v.get(*bi)?.as_slice(),
            _ => return None,
        };
    }
    Some(block)
}

impl Program {
    /// Index the blocks of `script` and fold its constant expressions.
    pub fn new(script: &CompiledScript) -> Self {
        let mut p = Self {
            script: script.clone(),
            paths: Vec::new(),
            slot_base: Vec::new(),
            folds: Vec::new(),
            children: Vec::new(),
            names: Vec::new(),
        };
        p.add_blocks(&script.timeline);
        p.children.sort_unstable();
        p
    }

    fn add_blocks(&mut self, root: &[Stmt]) {
        struct Work<'a> {
            stmts: &'a [Stmt],
            path: Vec<usize>,
            parent: Option<(u32, usize, usize)>,
        }
        let mut stack = vec![Work {
            stmts: root,
            path: Vec::new(),
            parent: None,
        }];
        while let Some(Work {
            stmts,
            path,
            parent,
        }) = stack.pop()
        {
            let id = u32::try_from(self.paths.len()).unwrap_or(u32::MAX);
            if let Some((pid, si, bi)) = parent {
                self.children.push((pid, si, bi, id));
            }
            self.paths.push(path.clone());
            self.slot_base.push(self.folds.len());
            for stmt in stmts {
                for e in exprs(stmt) {
                    self.folds.push(e.and_then(fold));
                }
                self.names.push(stmt_name(stmt).map(Arc::from));
                self.names.push(None);
            }
            let base = stack.len();
            for (i, stmt) in stmts.iter().enumerate() {
                let bodies: &[Vec<Stmt>] = match stmt {
                    Stmt::Loop(b) | Stmt::Spawn(b) => std::slice::from_ref(b),
                    Stmt::Repeat { body, .. } => std::slice::from_ref(body),
                    Stmt::Par(v) => v.as_slice(),
                    _ => continue,
                };
                for (j, body) in bodies.iter().enumerate() {
                    let mut child_path = path.clone();
                    child_path.push(i);
                    child_path.push(j);
                    stack.push(Work {
                        stmts: body.as_slice(),
                        path: child_path,
                        parent: Some((id, i, j)),
                    });
                }
            }
            stack[base..].reverse();
        }
    }

    /// The statements of block `id`.
    pub fn block(&self, id: u32) -> Option<&[Stmt]> {
        let path = self.paths.get(usize::try_from(id).ok()?)?;
        resolve(&self.script.timeline, path)
    }

    /// The block started by statement `stmt` of `block` (branch `branch` of a `par`).
    pub fn child(&self, block: u32, stmt: usize, branch: usize) -> Option<u32> {
        self.children
            .binary_search_by_key(&(block, stmt, branch), |c| (c.0, c.1, c.2))
            .ok()
            .map(|i| self.children[i].3)
    }

    /// The folded value of expression slot `k` (0 or 1) of statement `stmt` in `block`.
    pub fn fold(&self, block: u32, stmt: usize, k: usize) -> Option<[f32; 4]> {
        let base = *self.slot_base.get(usize::try_from(block).ok()?)?;
        self.folds.get(base + 2 * stmt + k).copied().flatten()
    }

    /// The interned name (asset or signal) of statement `stmt` in `block`.
    pub fn name(&self, block: u32, stmt: usize) -> Option<&Arc<str>> {
        let base = *self.slot_base.get(usize::try_from(block).ok()?)?;
        self.names.get(base + 2 * stmt)?.as_ref()
    }
}
