//! Parser: tokens to the script syntax tree (no name resolution, no types).

mod ast;
mod expr;
mod timeline;

use crate::error::ScriptError;
use crate::ir::Ease;
use crate::lexer::{lex, Token, TokenKind};

pub use ast::{
    AssignOp, Ast, AstKind, BinOp, FnDef, OutKind, PStmt, PStmtKind, ParamItem, PointBlock, Script,
    TStmt, TStmtKind,
};

/// Maximum expression/block nesting depth before rejecting the script.
const MAX_DEPTH: usize = 128;

/// Lexes and parses `src`.
pub fn parse(src: &str) -> Result<Script, ScriptError> {
    let mut p = Parser {
        toks: lex(src)?,
        at: 0,
        depth: 0,
    };
    p.script()
}

struct Parser {
    toks: Vec<Token>,
    at: usize,
    depth: usize,
}

type PResult<T> = Result<T, ScriptError>;

impl Parser {
    fn depth_err(&self) -> ScriptError {
        let t = self.tok();
        ScriptError::Limit(format!(
            "nesting depth exceeds {MAX_DEPTH} at line {}, col {}",
            t.line, t.col
        ))
    }

    fn tok(&self) -> &Token {
        // `lex` always ends with Eof and `bump` never moves past it.
        &self.toks[self.at.min(self.toks.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let t = self.tok().clone();
        if self.at + 1 < self.toks.len() {
            self.at += 1;
        }
        t
    }

    fn describe(kind: &TokenKind) -> String {
        match kind {
            TokenKind::Ident(s) => format!("`{s}`"),
            TokenKind::Number(v) => format!("number {v}"),
            TokenKind::Str(s) => format!("string \"{s}\""),
            TokenKind::Sym(s) => format!("`{s}`"),
            TokenKind::Eof => "end of input".to_string(),
        }
    }

    fn fail<T>(&self, expected: &str) -> PResult<T> {
        let t = self.tok();
        Err(ScriptError::Parse {
            line: t.line,
            col: t.col,
            message: format!("expected {expected}, found {}", Self::describe(&t.kind)),
        })
    }

    fn is_sym(&self, s: &str) -> bool {
        matches!(&self.tok().kind, TokenKind::Sym(x) if *x == s)
    }

    fn is_kw(&self, s: &str) -> bool {
        matches!(&self.tok().kind, TokenKind::Ident(x) if x == s)
    }

    fn eat_sym(&mut self, s: &str) -> bool {
        let hit = self.is_sym(s);
        if hit {
            self.bump();
        }
        hit
    }

    fn eat_kw(&mut self, s: &str) -> bool {
        let hit = self.is_kw(s);
        if hit {
            self.bump();
        }
        hit
    }

    fn expect_sym(&mut self, s: &str) -> PResult<Token> {
        if self.is_sym(s) {
            Ok(self.bump())
        } else {
            self.fail(&format!("`{s}`"))
        }
    }

    fn expect_kw(&mut self, s: &str) -> PResult<()> {
        if self.eat_kw(s) {
            Ok(())
        } else {
            self.fail(&format!("`{s}`"))
        }
    }

    fn ident(&mut self) -> PResult<(String, u32, u32)> {
        if let TokenKind::Ident(s) = &self.tok().kind {
            let s = s.clone();
            let t = self.bump();
            Ok((s, t.line, t.col))
        } else {
            self.fail("an identifier")
        }
    }

    fn string(&mut self) -> PResult<String> {
        if let TokenKind::Str(s) = &self.tok().kind {
            let s = s.clone();
            self.bump();
            Ok(s)
        } else {
            self.fail("a string")
        }
    }

    fn script(&mut self) -> PResult<Script> {
        let mut s = Script::default();
        while self.tok().kind != TokenKind::Eof {
            let (line, col) = (self.tok().line, self.tok().col);
            if self.eat_kw("param") {
                let (name, nl, nc) = self.ident()?;
                self.expect_sym("=")?;
                let value = self.expr()?;
                self.expect_sym(";")?;
                s.params.push(ParamItem {
                    name,
                    value,
                    line: nl,
                    col: nc,
                });
            } else if self.eat_kw("fn") {
                s.fns.push(self.fn_def()?);
            } else if self.eat_kw("timeline") {
                if s.timeline.is_some() {
                    return Err(ScriptError::Parse {
                        line,
                        col,
                        message: "duplicate `timeline` block".to_string(),
                    });
                }
                s.timeline = Some(self.block()?);
            } else if self.eat_kw("point") {
                if s.point.is_some() {
                    return Err(ScriptError::Parse {
                        line,
                        col,
                        message: "duplicate `point` block".to_string(),
                    });
                }
                s.point = Some(self.point_block()?);
            } else {
                return self.fail("`param`, `fn`, `timeline` or `point`");
            }
        }
        Ok(s)
    }

    fn fn_def(&mut self) -> PResult<FnDef> {
        let (name, line, col) = self.ident()?;
        self.expect_sym("(")?;
        let mut params = Vec::new();
        if !self.is_sym(")") {
            loop {
                params.push(self.ident()?.0);
                if !self.eat_sym(",") {
                    break;
                }
            }
        }
        self.expect_sym(")")?;
        self.expect_sym("=")?;
        let body = self.expr()?;
        self.expect_sym(";")?;
        Ok(FnDef {
            name,
            params,
            body,
            line,
            col,
        })
    }

    fn point_block(&mut self) -> PResult<PointBlock> {
        let mut bound = None;
        if self.eat_sym("(") {
            self.expect_kw("bound")?;
            self.expect_sym("=")?;
            if let TokenKind::Number(v) = self.tok().kind {
                self.bump();
                bound = Some(v);
            } else {
                return self.fail("a number");
            }
            self.expect_sym(")")?;
        }
        self.expect_sym("{")?;
        let mut stmts = Vec::new();
        while !self.is_sym("}") {
            stmts.push(self.pstmt()?);
        }
        self.expect_sym("}")?;
        Ok(PointBlock { bound, stmts })
    }

    fn pstmt(&mut self) -> PResult<PStmt> {
        let (line, col) = (self.tok().line, self.tok().col);
        let (word, _, _) = self
            .ident()
            .or_else(|_| self.fail("`let` or an output name"))?;
        let kind = if word == "let" {
            let (name, _, _) = self.ident()?;
            self.expect_sym("=")?;
            let value = self.expr()?;
            PStmtKind::Let { name, value }
        } else {
            let out = match word.as_str() {
                "pos" => OutKind::Pos,
                "normal" => OutKind::Normal,
                "color" => OutKind::Color,
                "alpha" => OutKind::Alpha,
                "size" => OutKind::Size,
                _ => {
                    return Err(ScriptError::Parse {
                        line,
                        col,
                        message: format!(
                            "expected `let` or an output (pos, normal, color, alpha, size), found `{word}`"
                        ),
                    })
                }
            };
            let op = if self.eat_sym("=") {
                AssignOp::Set
            } else if self.eat_sym("+=") {
                AssignOp::Add
            } else if self.eat_sym("-=") {
                AssignOp::Sub
            } else if self.eat_sym("*=") {
                AssignOp::Mul
            } else {
                return self.fail("`=`, `+=`, `-=` or `*=`");
            };
            let value = self.expr()?;
            PStmtKind::Assign { out, op, value }
        };
        self.expect_sym(";")?;
        Ok(PStmt { kind, line, col })
    }
}
