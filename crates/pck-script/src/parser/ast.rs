//! Syntax tree of a script: plain data produced by the parser and consumed by the compiler.

use crate::ir::Ease;

/// Binary operator of an expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `<`
    Lt,
    /// `>`
    Gt,
    /// `<=`
    Le,
    /// `>=`
    Ge,
}

/// Expression node shape.
#[derive(Clone, Debug, PartialEq)]
pub enum AstKind {
    /// Numeric literal.
    Num(f32),
    /// Name: variable, parameter, input or constant.
    Ident(String),
    /// Function call `name(args)`.
    Call {
        /// Callee name.
        name: String,
        /// Argument expressions.
        args: Vec<Ast>,
    },
    /// Unary minus.
    Neg(Box<Ast>),
    /// Binary operation; the node position is the operator's.
    Binary {
        /// Operator.
        op: BinOp,
        /// Left operand.
        lhs: Box<Ast>,
        /// Right operand.
        rhs: Box<Ast>,
    },
    /// `base.name`: an input namespace member or a swizzle; the node position is `name`'s.
    Member {
        /// Expression before the dot.
        base: Box<Ast>,
        /// Identifier after the dot.
        name: String,
    },
}

/// Expression node with its source position.
#[derive(Clone, Debug, PartialEq)]
pub struct Ast {
    /// Shape.
    pub kind: AstKind,
    /// 1-based line.
    pub line: u32,
    /// 1-based column.
    pub col: u32,
}

impl Drop for Ast {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        drain_ast(self, &mut stack);
        while let Some(mut node) = stack.pop() {
            drain_ast(&mut node, &mut stack);
        }
    }
}

fn drain_ast(ast: &mut Ast, stack: &mut Vec<Ast>) {
    match std::mem::replace(&mut ast.kind, AstKind::Num(0.0)) {
        AstKind::Num(_) | AstKind::Ident(_) => {}
        AstKind::Call { args, .. } => stack.extend(args),
        AstKind::Neg(inner) => stack.push(*inner),
        AstKind::Binary { lhs, rhs, .. } => {
            stack.push(*lhs);
            stack.push(*rhs);
        }
        AstKind::Member { base, .. } => stack.push(*base),
    }
}

/// A `param name = expr;` item.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamItem {
    /// Parameter name.
    pub name: String,
    /// Default value expression.
    pub value: Ast,
    /// Line of the name.
    pub line: u32,
    /// Column of the name.
    pub col: u32,
}

/// A `fn name(params) = expr;` item.
#[derive(Clone, Debug, PartialEq)]
pub struct FnDef {
    /// Function name.
    pub name: String,
    /// Parameter names.
    pub params: Vec<String>,
    /// Body expression.
    pub body: Ast,
    /// Line of the name.
    pub line: u32,
    /// Column of the name.
    pub col: u32,
}

/// Timeline statement shape.
#[derive(Clone, Debug, PartialEq)]
pub enum TStmtKind {
    /// `wait expr;`
    Wait(Ast),
    /// `morph "id" over expr [ease name];`
    Morph {
        /// Target asset id.
        target: String,
        /// Duration expression.
        duration: Ast,
        /// Curve.
        ease: Ease,
    },
    /// `set name = expr;`
    Set {
        /// Target name.
        target: String,
        /// Value.
        value: Ast,
    },
    /// `tween name to expr over expr [ease name];`
    Tween {
        /// Target name.
        target: String,
        /// End value.
        to: Ast,
        /// Duration expression.
        duration: Ast,
        /// Curve.
        ease: Ease,
    },
    /// `loop { .. }`
    Loop(Vec<TStmt>),
    /// `repeat expr { .. }`
    Repeat {
        /// Iteration count.
        count: Ast,
        /// Body.
        body: Vec<TStmt>,
    },
    /// `par { { .. } { .. } }`
    Par(Vec<Vec<TStmt>>),
    /// `spawn { .. }`
    Spawn(Vec<TStmt>),
    /// `load "id";`
    Load(String),
    /// `signal "name";`
    Signal(String),
    /// `await "name";`
    Await(String),
    /// `speed expr;`
    Speed(Ast),
    /// `bind target = expr;`
    Bind {
        /// Target name.
        target: String,
        /// Value.
        value: Ast,
    },
    /// `bind morph "id" = expr;`
    BindMorph {
        /// Target asset id.
        target: String,
        /// Morph parameter.
        t: Ast,
    },
}

/// Timeline statement with its position (of the keyword).
#[derive(Clone, Debug, PartialEq)]
pub struct TStmt {
    /// Shape.
    pub kind: TStmtKind,
    /// 1-based line.
    pub line: u32,
    /// 1-based column.
    pub col: u32,
}

impl Drop for TStmt {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        drain_tstmt(self, &mut stack);
        while let Some(mut node) = stack.pop() {
            drain_tstmt(&mut node, &mut stack);
        }
    }
}

fn drain_tstmt(stmt: &mut TStmt, stack: &mut Vec<TStmt>) {
    match std::mem::replace(&mut stmt.kind, TStmtKind::Load(String::new())) {
        TStmtKind::Loop(body) | TStmtKind::Spawn(body) => stack.extend(body),
        TStmtKind::Repeat { body, .. } => stack.extend(body),
        TStmtKind::Par(branches) => {
            for b in branches {
                stack.extend(b);
            }
        }
        _ => {}
    }
}

/// A point-block output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutKind {
    /// `pos`
    Pos,
    /// `normal`
    Normal,
    /// `color`
    Color,
    /// `alpha`
    Alpha,
    /// `size`
    Size,
}

/// Assignment operator of an output statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignOp {
    /// `=`
    Set,
    /// `+=`
    Add,
    /// `-=`
    Sub,
    /// `*=`
    Mul,
}

/// Point-block statement shape.
#[derive(Clone, Debug, PartialEq)]
pub enum PStmtKind {
    /// `let name = expr;`
    Let {
        /// Bound name.
        name: String,
        /// Value.
        value: Ast,
    },
    /// `out (=|+=|-=|*=) expr;`
    Assign {
        /// Output written.
        out: OutKind,
        /// Operator.
        op: AssignOp,
        /// Right-hand side.
        value: Ast,
    },
}

/// Point-block statement with its position (of its first token).
#[derive(Clone, Debug, PartialEq)]
pub struct PStmt {
    /// Shape.
    pub kind: PStmtKind,
    /// 1-based line.
    pub line: u32,
    /// 1-based column.
    pub col: u32,
}

/// The `point` block.
#[derive(Clone, Debug, PartialEq)]
pub struct PointBlock {
    /// Declared `bound`, if any.
    pub bound: Option<f32>,
    /// Statements in order.
    pub stmts: Vec<PStmt>,
}

/// A parsed script.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Script {
    /// `param` items in order.
    pub params: Vec<ParamItem>,
    /// `fn` items in order.
    pub fns: Vec<FnDef>,
    /// The `timeline` block, if present.
    pub timeline: Option<Vec<TStmt>>,
    /// The `point` block, if present.
    pub point: Option<PointBlock>,
}
