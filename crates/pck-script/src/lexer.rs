//! Lexer: script source text to positioned tokens.

use crate::error::ScriptError;

/// What a token is.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    /// Identifier or keyword.
    Ident(String),
    /// Numeric literal.
    Number(f32),
    /// Double-quoted string literal (without the quotes).
    Str(String),
    /// Punctuation or operator, e.g. `{`, `<=`, `+=`.
    Sym(&'static str),
    /// End of input.
    Eof,
}

/// A token with its 1-based source position.
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    /// The token.
    pub kind: TokenKind,
    /// 1-based line.
    pub line: u32,
    /// 1-based column (in characters).
    pub col: u32,
}

fn parse_err(line: u32, col: u32, message: impl Into<String>) -> ScriptError {
    ScriptError::Parse {
        line,
        col,
        message: message.into(),
    }
}

fn single(c: char) -> Option<&'static str> {
    Some(match c {
        '{' => "{",
        '}' => "}",
        '(' => "(",
        ')' => ")",
        ';' => ";",
        ',' => ",",
        '.' => ".",
        '=' => "=",
        '+' => "+",
        '-' => "-",
        '*' => "*",
        '/' => "/",
        '<' => "<",
        '>' => ">",
        _ => return None,
    })
}

fn double(a: char, b: char) -> Option<&'static str> {
    Some(match (a, b) {
        ('<', '=') => "<=",
        ('>', '=') => ">=",
        ('+', '=') => "+=",
        ('-', '=') => "-=",
        ('*', '=') => "*=",
        _ => return None,
    })
}

struct Cursor {
    chars: Vec<char>,
    i: usize,
    line: u32,
    col: u32,
}

impl Cursor {
    fn peek(&self, k: usize) -> Option<char> {
        self.chars.get(self.i + k).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek(0)?;
        self.i += 1;
        if c == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(c)
    }
}

fn skip_trivia(cur: &mut Cursor) -> Result<(), ScriptError> {
    loop {
        match (cur.peek(0), cur.peek(1)) {
            (Some(c), _) if c.is_whitespace() => {
                cur.bump();
            }
            (Some('/'), Some('/')) => {
                while cur.peek(0).is_some_and(|c| c != '\n') {
                    cur.bump();
                }
            }
            (Some('/'), Some('*')) => {
                let (line, col) = (cur.line, cur.col);
                cur.bump();
                cur.bump();
                loop {
                    match (cur.peek(0), cur.peek(1)) {
                        (Some('*'), Some('/')) => {
                            cur.bump();
                            cur.bump();
                            break;
                        }
                        (Some(_), _) => {
                            cur.bump();
                        }
                        (None, _) => {
                            return Err(parse_err(line, col, "unterminated block comment"))
                        }
                    }
                }
            }
            _ => return Ok(()),
        }
    }
}

fn lex_number(cur: &mut Cursor, line: u32, col: u32) -> Result<Token, ScriptError> {
    let mut text = String::new();
    while let Some(c) = cur.peek(0).filter(char::is_ascii_digit) {
        text.push(c);
        cur.bump();
    }
    if cur.peek(0) == Some('.') && cur.peek(1).is_some_and(|c| c.is_ascii_digit()) {
        text.push('.');
        cur.bump();
        while let Some(c) = cur.peek(0).filter(char::is_ascii_digit) {
            text.push(c);
            cur.bump();
        }
    }
    if matches!(cur.peek(0), Some('e' | 'E')) {
        let signed = matches!(cur.peek(1), Some('+' | '-'));
        let digit_at = if signed { 2 } else { 1 };
        if cur.peek(digit_at).is_some_and(|c| c.is_ascii_digit()) {
            for _ in 0..digit_at {
                if let Some(c) = cur.bump() {
                    text.push(c);
                }
            }
            while let Some(c) = cur.peek(0).filter(char::is_ascii_digit) {
                text.push(c);
                cur.bump();
            }
        }
    }
    let value = text
        .parse::<f32>()
        .map_err(|_| parse_err(line, col, format!("invalid number `{text}`")))?;
    if !value.is_finite() {
        return Err(parse_err(
            line,
            col,
            format!("number `{text}` is out of range"),
        ));
    }
    Ok(Token {
        kind: TokenKind::Number(value),
        line,
        col,
    })
}

/// Splits `src` into tokens, ending with one [`TokenKind::Eof`]. Handles `//` and `/* */`
/// comments. Errors are [`ScriptError::Parse`] with the offending position.
pub fn lex(src: &str) -> Result<Vec<Token>, ScriptError> {
    let mut cur = Cursor {
        chars: src.chars().collect(),
        i: 0,
        line: 1,
        col: 1,
    };
    let mut out = Vec::new();
    loop {
        skip_trivia(&mut cur)?;
        let (line, col) = (cur.line, cur.col);
        let Some(c) = cur.peek(0) else {
            out.push(Token {
                kind: TokenKind::Eof,
                line,
                col,
            });
            return Ok(out);
        };
        let kind = if c.is_ascii_digit()
            || (c == '.' && cur.peek(1).is_some_and(|d| d.is_ascii_digit()))
        {
            out.push(lex_number(&mut cur, line, col)?);
            continue;
        } else if c.is_alphabetic() || c == '_' {
            let mut s = String::new();
            while let Some(d) = cur.peek(0).filter(|d| d.is_alphanumeric() || *d == '_') {
                s.push(d);
                cur.bump();
            }
            TokenKind::Ident(s)
        } else if c == '"' {
            cur.bump();
            let mut s = String::new();
            loop {
                match cur.bump() {
                    Some('"') => break,
                    Some('\n') | None => return Err(parse_err(line, col, "unterminated string")),
                    Some(d) => s.push(d),
                }
            }
            TokenKind::Str(s)
        } else if let Some(sym) = cur.peek(1).and_then(|d| double(c, d)) {
            cur.bump();
            cur.bump();
            TokenKind::Sym(sym)
        } else if let Some(sym) = single(c) {
            cur.bump();
            TokenKind::Sym(sym)
        } else {
            return Err(parse_err(line, col, format!("unexpected character `{c}`")));
        };
        out.push(Token { kind, line, col });
    }
}
