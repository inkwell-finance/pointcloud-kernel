//! Iterative expression parser with an explicit frame stack.

use super::{Ast, AstKind, BinOp, PResult, Parser, Token, TokenKind, MAX_DEPTH};

enum Pending {
    Root,
    Paren,
    Call {
        name: String,
        line: u32,
        col: u32,
        args: Vec<Ast>,
    },
}

struct ExprFrame {
    saved_depth: usize,
    cmp: Option<(BinOp, Token, Ast)>,
    add: Option<(BinOp, Token, Ast)>,
    add_saved_depth: Option<usize>,
    mul: Option<(BinOp, Token, Ast)>,
    mul_saved_depth: Option<usize>,
    negs: Vec<Token>,
    unary_saved_depth: Option<usize>,
    pending: Pending,
}

impl ExprFrame {
    fn new(saved_depth: usize, pending: Pending) -> Self {
        Self {
            saved_depth,
            cmp: None,
            add: None,
            add_saved_depth: None,
            mul: None,
            mul_saved_depth: None,
            negs: Vec::new(),
            unary_saved_depth: None,
            pending,
        }
    }
}

enum Phase {
    Operand,
    Reduce(Ast),
}

impl Parser {
    pub(super) fn expr(&mut self) -> PResult<Ast> {
        if self.depth >= MAX_DEPTH {
            return Err(self.depth_err());
        }
        let saved = self.depth;
        let res = self.expr_iter();
        self.depth = saved;
        res
    }

    fn expr_iter(&mut self) -> PResult<Ast> {
        let root_saved = self.depth;
        self.depth += 1;
        let mut frame = ExprFrame::new(root_saved, Pending::Root);
        let mut stack: Vec<ExprFrame> = Vec::new();
        let mut phase = Phase::Operand;

        loop {
            match phase {
                Phase::Operand => {
                    if self.is_sym("-") {
                        let saved_u = self.depth;
                        let mut negs = Vec::new();
                        while self.is_sym("-") {
                            if self.depth >= MAX_DEPTH {
                                return Err(self.depth_err());
                            }
                            self.depth += 1;
                            negs.push(self.bump());
                        }
                        frame.unary_saved_depth = Some(saved_u);
                        frame.negs = negs;
                    }

                    let t = self.tok().clone();
                    match &t.kind {
                        TokenKind::Number(v) => {
                            let v = *v;
                            self.bump();
                            phase = Phase::Reduce(Ast {
                                kind: AstKind::Num(v),
                                line: t.line,
                                col: t.col,
                            });
                        }
                        TokenKind::Ident(name) => {
                            let name = name.clone();
                            self.bump();
                            if !self.eat_sym("(") {
                                phase = Phase::Reduce(Ast {
                                    kind: AstKind::Ident(name),
                                    line: t.line,
                                    col: t.col,
                                });
                            } else if self.eat_sym(")") {
                                phase = Phase::Reduce(Ast {
                                    kind: AstKind::Call {
                                        name,
                                        args: Vec::new(),
                                    },
                                    line: t.line,
                                    col: t.col,
                                });
                            } else {
                                if self.depth >= MAX_DEPTH {
                                    return Err(self.depth_err());
                                }
                                let child_saved = self.depth;
                                self.depth += 1;
                                let parent = std::mem::replace(
                                    &mut frame,
                                    ExprFrame::new(
                                        child_saved,
                                        Pending::Call {
                                            name,
                                            line: t.line,
                                            col: t.col,
                                            args: Vec::new(),
                                        },
                                    ),
                                );
                                stack.push(parent);
                                phase = Phase::Operand;
                            }
                        }
                        TokenKind::Sym("(") => {
                            self.bump();
                            if self.depth >= MAX_DEPTH {
                                return Err(self.depth_err());
                            }
                            let child_saved = self.depth;
                            self.depth += 1;
                            let parent = std::mem::replace(
                                &mut frame,
                                ExprFrame::new(child_saved, Pending::Paren),
                            );
                            stack.push(parent);
                            phase = Phase::Operand;
                        }
                        _ => return self.fail("an expression"),
                    }
                }
                Phase::Reduce(mut e) => {
                    let saved_post = self.depth;
                    while self.eat_sym(".") {
                        if self.depth >= MAX_DEPTH {
                            return Err(self.depth_err());
                        }
                        self.depth += 1;
                        let (name, line, col) = self.ident()?;
                        e = Ast {
                            kind: AstKind::Member {
                                base: Box::new(e),
                                name,
                            },
                            line,
                            col,
                        };
                    }
                    self.depth = saved_post;

                    if let Some(saved_u) = frame.unary_saved_depth.take() {
                        self.depth = saved_u;
                        for t in frame.negs.drain(..).rev() {
                            e = Ast {
                                kind: AstKind::Neg(Box::new(e)),
                                line: t.line,
                                col: t.col,
                            };
                        }
                    }

                    if let Some((op, t, lhs)) = frame.mul.take() {
                        e = binary(op, lhs, e, &t);
                    }
                    if let Some(op) = match &self.tok().kind {
                        TokenKind::Sym("*") => Some(BinOp::Mul),
                        TokenKind::Sym("/") => Some(BinOp::Div),
                        _ => None,
                    } {
                        if frame.mul_saved_depth.is_none() {
                            frame.mul_saved_depth = Some(self.depth);
                        }
                        if self.depth >= MAX_DEPTH {
                            return Err(self.depth_err());
                        }
                        self.depth += 1;
                        let t = self.bump();
                        frame.mul = Some((op, t, e));
                        phase = Phase::Operand;
                        continue;
                    }
                    if let Some(saved_m) = frame.mul_saved_depth.take() {
                        self.depth = saved_m;
                    }

                    if let Some((op, t, lhs)) = frame.add.take() {
                        e = binary(op, lhs, e, &t);
                    }
                    if let Some(op) = match &self.tok().kind {
                        TokenKind::Sym("+") => Some(BinOp::Add),
                        TokenKind::Sym("-") => Some(BinOp::Sub),
                        _ => None,
                    } {
                        if frame.add_saved_depth.is_none() {
                            frame.add_saved_depth = Some(self.depth);
                        }
                        if self.depth >= MAX_DEPTH {
                            return Err(self.depth_err());
                        }
                        self.depth += 1;
                        let t = self.bump();
                        frame.add = Some((op, t, e));
                        phase = Phase::Operand;
                        continue;
                    }
                    if let Some(saved_a) = frame.add_saved_depth.take() {
                        self.depth = saved_a;
                    }

                    if let Some((op, t, lhs)) = frame.cmp.take() {
                        e = binary(op, lhs, e, &t);
                    } else if let Some(op) = match &self.tok().kind {
                        TokenKind::Sym("<") => Some(BinOp::Lt),
                        TokenKind::Sym(">") => Some(BinOp::Gt),
                        TokenKind::Sym("<=") => Some(BinOp::Le),
                        TokenKind::Sym(">=") => Some(BinOp::Ge),
                        _ => None,
                    } {
                        let t = self.bump();
                        frame.cmp = Some((op, t, e));
                        phase = Phase::Operand;
                        continue;
                    }

                    self.depth = frame.saved_depth;
                    match frame.pending {
                        Pending::Root => return Ok(e),
                        Pending::Paren => {
                            self.expect_sym(")")?;
                            let Some(parent) = stack.pop() else {
                                return self.fail("an expression");
                            };
                            frame = parent;
                            phase = Phase::Reduce(e);
                        }
                        Pending::Call {
                            name,
                            line,
                            col,
                            mut args,
                        } => {
                            args.push(e);
                            if self.eat_sym(",") {
                                if self.depth >= MAX_DEPTH {
                                    return Err(self.depth_err());
                                }
                                let child_saved = self.depth;
                                self.depth += 1;
                                frame.saved_depth = child_saved;
                                frame.pending = Pending::Call {
                                    name,
                                    line,
                                    col,
                                    args,
                                };
                                phase = Phase::Operand;
                            } else {
                                self.expect_sym(")")?;
                                let call_ast = Ast {
                                    kind: AstKind::Call { name, args },
                                    line,
                                    col,
                                };
                                let Some(parent) = stack.pop() else {
                                    return self.fail("an expression");
                                };
                                frame = parent;
                                phase = Phase::Reduce(call_ast);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn binary(op: BinOp, lhs: Ast, rhs: Ast, at: &Token) -> Ast {
    Ast {
        kind: AstKind::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        line: at.line,
        col: at.col,
    }
}
