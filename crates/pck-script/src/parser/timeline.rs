//! Iterative timeline block and statement parsing with explicit frame stack.

use super::{Ast, Ease, PResult, Parser, ScriptError, TStmt, TStmtKind, MAX_DEPTH};

enum Frame {
    Loop {
        outer: Vec<TStmt>,
        line: u32,
        col: u32,
    },
    Repeat {
        outer: Vec<TStmt>,
        count: Ast,
        line: u32,
        col: u32,
    },
    Spawn {
        outer: Vec<TStmt>,
        line: u32,
        col: u32,
    },
    Par {
        outer: Vec<TStmt>,
        branches: Vec<Vec<TStmt>>,
        line: u32,
        col: u32,
    },
}

impl Parser {
    pub(super) fn block(&mut self) -> PResult<Vec<TStmt>> {
        let saved_depth = self.depth;
        let res = self.block_iter();
        self.depth = saved_depth;
        res
    }

    fn block_iter(&mut self) -> PResult<Vec<TStmt>> {
        if self.depth >= MAX_DEPTH {
            return Err(self.depth_err());
        }
        self.depth += 1;
        self.expect_sym("{")?;
        let mut cur = Vec::new();
        let mut stack: Vec<Frame> = Vec::new();
        loop {
            if self.eat_sym("}") {
                match stack.pop() {
                    None => return Ok(cur),
                    Some(Frame::Loop {
                        mut outer,
                        line,
                        col,
                    }) => {
                        outer.push(TStmt {
                            kind: TStmtKind::Loop(cur),
                            line,
                            col,
                        });
                        cur = outer;
                        self.depth -= 1;
                    }
                    Some(Frame::Repeat {
                        mut outer,
                        count,
                        line,
                        col,
                    }) => {
                        outer.push(TStmt {
                            kind: TStmtKind::Repeat { count, body: cur },
                            line,
                            col,
                        });
                        cur = outer;
                        self.depth -= 1;
                    }
                    Some(Frame::Spawn {
                        mut outer,
                        line,
                        col,
                    }) => {
                        outer.push(TStmt {
                            kind: TStmtKind::Spawn(cur),
                            line,
                            col,
                        });
                        cur = outer;
                        self.depth -= 1;
                    }
                    Some(Frame::Par {
                        mut outer,
                        mut branches,
                        line,
                        col,
                    }) => {
                        branches.push(cur);
                        if self.eat_sym("}") {
                            outer.push(TStmt {
                                kind: TStmtKind::Par(branches),
                                line,
                                col,
                            });
                            cur = outer;
                            self.depth -= 1;
                        } else {
                            self.expect_sym("{")?;
                            stack.push(Frame::Par {
                                outer,
                                branches,
                                line,
                                col,
                            });
                            cur = Vec::new();
                        }
                    }
                }
                continue;
            }
            let (line, col) = (self.tok().line, self.tok().col);
            let (word, _, _) = self
                .ident()
                .or_else(|_| self.fail("a timeline statement"))?;
            match word.as_str() {
                "loop" => {
                    if self.depth >= MAX_DEPTH {
                        return Err(self.depth_err());
                    }
                    self.expect_sym("{")?;
                    self.depth += 1;
                    stack.push(Frame::Loop {
                        outer: std::mem::take(&mut cur),
                        line,
                        col,
                    });
                }
                "repeat" => {
                    let count = self.expr()?;
                    if self.depth >= MAX_DEPTH {
                        return Err(self.depth_err());
                    }
                    self.expect_sym("{")?;
                    self.depth += 1;
                    stack.push(Frame::Repeat {
                        outer: std::mem::take(&mut cur),
                        count,
                        line,
                        col,
                    });
                }
                "spawn" => {
                    if self.depth >= MAX_DEPTH {
                        return Err(self.depth_err());
                    }
                    self.expect_sym("{")?;
                    self.depth += 1;
                    stack.push(Frame::Spawn {
                        outer: std::mem::take(&mut cur),
                        line,
                        col,
                    });
                }
                "par" => {
                    self.expect_sym("{")?;
                    if self.eat_sym("}") {
                        cur.push(TStmt {
                            kind: TStmtKind::Par(Vec::new()),
                            line,
                            col,
                        });
                    } else {
                        if self.depth >= MAX_DEPTH {
                            return Err(self.depth_err());
                        }
                        self.expect_sym("{")?;
                        self.depth += 1;
                        stack.push(Frame::Par {
                            outer: std::mem::take(&mut cur),
                            branches: Vec::new(),
                            line,
                            col,
                        });
                    }
                }
                _ => {
                    let kind = self.leaf_tstmt(&word, line, col)?;
                    cur.push(TStmt { kind, line, col });
                }
            }
        }
    }

    fn ease(&mut self) -> PResult<Ease> {
        if !self.eat_kw("ease") {
            return Ok(Ease::Linear);
        }
        let (name, line, col) = self.ident()?;
        Ease::from_name(&name).ok_or_else(|| ScriptError::Parse {
            line,
            col,
            message: format!("unknown ease `{name}`"),
        })
    }

    fn leaf_tstmt(&mut self, word: &str, line: u32, col: u32) -> PResult<TStmtKind> {
        let kind = match word {
            "wait" => {
                let e = self.expr()?;
                self.expect_sym(";")?;
                TStmtKind::Wait(e)
            }
            "morph" => {
                let target = self.string()?;
                self.expect_kw("over")?;
                let duration = self.expr()?;
                let ease = self.ease()?;
                self.expect_sym(";")?;
                TStmtKind::Morph {
                    target,
                    duration,
                    ease,
                }
            }
            "set" => {
                let (target, _, _) = self.ident()?;
                self.expect_sym("=")?;
                let value = self.expr()?;
                self.expect_sym(";")?;
                TStmtKind::Set { target, value }
            }
            "tween" => {
                let (target, _, _) = self.ident()?;
                self.expect_kw("to")?;
                let to = self.expr()?;
                self.expect_kw("over")?;
                let duration = self.expr()?;
                let ease = self.ease()?;
                self.expect_sym(";")?;
                TStmtKind::Tween {
                    target,
                    to,
                    duration,
                    ease,
                }
            }
            "load" => {
                let s = self.string()?;
                self.expect_sym(";")?;
                TStmtKind::Load(s)
            }
            "signal" => {
                let s = self.string()?;
                self.expect_sym(";")?;
                TStmtKind::Signal(s)
            }
            "await" => {
                let s = self.string()?;
                self.expect_sym(";")?;
                TStmtKind::Await(s)
            }
            "speed" => {
                let e = self.expr()?;
                self.expect_sym(";")?;
                TStmtKind::Speed(e)
            }
            "bind" => {
                if self.eat_kw("morph") {
                    let target = self.string()?;
                    self.expect_sym("=")?;
                    let t = self.expr()?;
                    self.expect_sym(";")?;
                    TStmtKind::BindMorph { target, t }
                } else {
                    let (target, _, _) = self.ident()?;
                    self.expect_sym("=")?;
                    let value = self.expr()?;
                    self.expect_sym(";")?;
                    TStmtKind::Bind { target, value }
                }
            }
            _ => {
                return Err(ScriptError::Parse {
                    line,
                    col,
                    message: format!("unknown timeline statement `{word}`"),
                })
            }
        };
        Ok(kind)
    }
}
