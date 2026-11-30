//! Iterative AST code generator with an explicit frame stack.

use std::collections::HashMap;

use pck_core::isa::OpInfo;

use super::calls::{lookup_op, parse_ctor};
use super::{Cg, Own, Val, MAX_DEPTH, MAX_GEN_WORK, MAX_INLINE_DEPTH};
use crate::compile::util::{pos_of, swizzle_indices, type_err};
use crate::error::ScriptError;
use crate::ir::Ty;
use crate::parser::{Ast, AstKind, BinOp, FnDef};

enum GenFrame<'a> {
    Neg,
    BinaryLhs {
        op: BinOp,
        rhs: &'a Ast,
        at: (u32, u32),
    },
    BinaryRhs {
        op: BinOp,
        l: Val,
        at: (u32, u32),
    },
    Member {
        node: &'a Ast,
        name: &'a str,
    },
    FnArgs {
        def: &'a FnDef,
        args: &'a [Ast],
        next: usize,
        vals: Vec<Val>,
    },
    FnBody {
        vals: Vec<Val>,
    },
    ConstructArgs {
        node: &'a Ast,
        ty: Ty,
        args: &'a [Ast],
        next: usize,
        vals: Vec<Val>,
    },
    OpArgs {
        node: &'a Ast,
        op: &'static OpInfo,
        args: &'a [Ast],
        next: usize,
        vals: Vec<Val>,
    },
}

enum Step<'a> {
    Enter(&'a Ast),
    Complete(Val),
}

impl<'a> Cg<'a> {
    /// Generates code for `ast` iteratively and returns where its value lives.
    pub(in crate::compile) fn gen(&mut self, ast: &Ast) -> Result<Val, ScriptError> {
        let saved_depth = self.gen_depth;
        let saved_scopes = self.scopes.len();
        let res = self.gen_iter(ast);
        if res.is_err() {
            self.gen_depth = saved_depth;
            self.scopes.truncate(saved_scopes);
        }
        res
    }

    fn gen_iter<'b>(&mut self, root: &'b Ast) -> Result<Val, ScriptError>
    where
        'a: 'b,
    {
        let mut stack: Vec<GenFrame<'b>> = Vec::new();
        let mut step = Step::Enter(root);

        loop {
            match step {
                Step::Enter(ast) => {
                    if self.gen_depth >= MAX_DEPTH {
                        return Err(ScriptError::Limit(format!(
                            "expression nesting depth exceeds {MAX_DEPTH}"
                        )));
                    }
                    if self.gen_work >= MAX_GEN_WORK {
                        return Err(ScriptError::Limit(format!(
                            "expression exceeds {MAX_GEN_WORK} AST operations"
                        )));
                    }
                    self.gen_depth += 1;
                    self.gen_work += 1;

                    match &ast.kind {
                        AstKind::Num(v) => {
                            let val = self.constant(*v)?;
                            self.gen_depth -= 1;
                            step = Step::Complete(val);
                        }
                        AstKind::Ident(name) => {
                            let val = self.ident(ast, name)?;
                            self.gen_depth -= 1;
                            step = Step::Complete(val);
                        }
                        AstKind::Neg(inner) => {
                            stack.push(GenFrame::Neg);
                            step = Step::Enter(inner);
                        }
                        AstKind::Binary { op, lhs, rhs } => {
                            stack.push(GenFrame::BinaryLhs {
                                op: *op,
                                rhs,
                                at: pos_of(ast),
                            });
                            step = Step::Enter(lhs);
                        }
                        AstKind::Member { base, name } => {
                            if let Some(val) = self.try_input_member(ast, base, name)? {
                                self.gen_depth -= 1;
                                step = Step::Complete(val);
                            } else {
                                stack.push(GenFrame::Member { node: ast, name });
                                step = Step::Enter(base);
                            }
                        }
                        AstKind::Call { name, args } => {
                            step = self.enter_call(ast, name, args, &mut stack)?;
                        }
                    }
                }
                Step::Complete(val) => match stack.pop() {
                    None => return Ok(val),
                    Some(GenFrame::Neg) => {
                        self.release(val);
                        let dst = self.alloc()?;
                        self.emit("neg", dst, &[val.reg], &[])?;
                        self.gen_depth -= 1;
                        step = Step::Complete(Val {
                            reg: dst,
                            ty: val.ty,
                            own: Own::Temp,
                        });
                    }
                    Some(GenFrame::BinaryLhs { op, rhs, at }) => {
                        stack.push(GenFrame::BinaryRhs { op, l: val, at });
                        step = Step::Enter(rhs);
                    }
                    Some(GenFrame::BinaryRhs { op, l, at }) => {
                        let res = self.binary(op, l, val, at)?;
                        self.gen_depth -= 1;
                        step = Step::Complete(res);
                    }
                    Some(GenFrame::Member { node, name }) => {
                        let idx = swizzle_indices(name, pos_of(node))?;
                        let res = self.swizzle(val, &idx, pos_of(node))?;
                        self.gen_depth -= 1;
                        step = Step::Complete(res);
                    }
                    Some(GenFrame::FnArgs {
                        def,
                        args,
                        next,
                        mut vals,
                    }) => {
                        vals.push(val);
                        if let Some(arg) = args.get(next) {
                            stack.push(GenFrame::FnArgs {
                                def,
                                args,
                                next: next + 1,
                                vals,
                            });
                            step = Step::Enter(arg);
                        } else {
                            let scope = def
                                .params
                                .iter()
                                .zip(&vals)
                                .map(|(n, v)| {
                                    (
                                        n.clone(),
                                        Val {
                                            own: Own::Borrowed,
                                            ..*v
                                        },
                                    )
                                })
                                .collect();
                            self.scopes.push(scope);
                            stack.push(GenFrame::FnBody { vals });
                            step = Step::Enter(&def.body);
                        }
                    }
                    Some(GenFrame::FnBody { vals }) => {
                        self.scopes.pop();
                        let res = self.finish_call_fn(val, vals);
                        self.gen_depth -= 1;
                        step = Step::Complete(res);
                    }
                    Some(GenFrame::ConstructArgs {
                        node,
                        ty,
                        args,
                        next,
                        mut vals,
                    }) => {
                        vals.push(val);
                        if let Some(arg) = args.get(next) {
                            stack.push(GenFrame::ConstructArgs {
                                node,
                                ty,
                                args,
                                next: next + 1,
                                vals,
                            });
                            step = Step::Enter(arg);
                        } else {
                            let res = self.finish_construct(node, ty, &vals)?;
                            self.gen_depth -= 1;
                            step = Step::Complete(res);
                        }
                    }
                    Some(GenFrame::OpArgs {
                        node,
                        op,
                        args,
                        next,
                        mut vals,
                    }) => {
                        vals.push(val);
                        if let Some(arg) = args.get(next) {
                            stack.push(GenFrame::OpArgs {
                                node,
                                op,
                                args,
                                next: next + 1,
                                vals,
                            });
                            step = Step::Enter(arg);
                        } else {
                            let res = self.finish_call_op(node, op, vals)?;
                            self.gen_depth -= 1;
                            step = Step::Complete(res);
                        }
                    }
                },
            }
        }
    }

    fn enter_call<'b>(
        &mut self,
        node: &'b Ast,
        name: &str,
        args: &'b [Ast],
        stack: &mut Vec<GenFrame<'b>>,
    ) -> Result<Step<'b>, ScriptError>
    where
        'a: 'b,
    {
        if let Some(def) = self.fns.get(name) {
            if args.len() != def.params.len() {
                return Err(type_err(
                    pos_of(node),
                    format!(
                        "`{}` takes {} arguments, {} given",
                        def.name,
                        def.params.len(),
                        args.len()
                    ),
                ));
            }
            if self.scopes.len() > MAX_INLINE_DEPTH {
                return Err(ScriptError::Limit(format!(
                    "inline function depth exceeds {MAX_INLINE_DEPTH} at `{}`",
                    def.name
                )));
            }
            return if let Some(first) = args.first() {
                stack.push(GenFrame::FnArgs {
                    def,
                    args,
                    next: 1,
                    vals: Vec::with_capacity(args.len()),
                });
                Ok(Step::Enter(first))
            } else {
                self.scopes.push(HashMap::new());
                stack.push(GenFrame::FnBody { vals: Vec::new() });
                Ok(Step::Enter(&def.body))
            };
        }
        if let Some(ty) = parse_ctor(name) {
            return if let Some(first) = args.first() {
                stack.push(GenFrame::ConstructArgs {
                    node,
                    ty,
                    args,
                    next: 1,
                    vals: Vec::with_capacity(args.len()),
                });
                Ok(Step::Enter(first))
            } else {
                let val = self.finish_construct(node, ty, &[])?;
                self.gen_depth -= 1;
                Ok(Step::Complete(val))
            };
        }
        let op = lookup_op(node, name, args.len())?;
        if let Some(first) = args.first() {
            stack.push(GenFrame::OpArgs {
                node,
                op,
                args,
                next: 1,
                vals: Vec::with_capacity(args.len()),
            });
            Ok(Step::Enter(first))
        } else {
            let val = self.finish_call_op(node, op, Vec::new())?;
            self.gen_depth -= 1;
            Ok(Step::Complete(val))
        }
    }
}
