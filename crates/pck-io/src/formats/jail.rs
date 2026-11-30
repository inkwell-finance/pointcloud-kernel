//! Path-traversal jailing, bounded file reading, and strict URI/base64 helpers.

use crate::util::parse_error;
use pck_core::error::IoError;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Normalizes an empty parent directory (`""` from `Path::new("file").parent()`) to `"."`.
pub(crate) fn normalize_base_dir(dir: &Path) -> &Path {
    if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    }
}

/// Lexically validates that `raw` is a safe relative file path with no traversal or absolute/drive components.
pub(crate) fn validate_rel_path<'a>(
    raw: &'a str,
    format: &'static str,
    offset: u64,
) -> Result<&'a Path, IoError> {
    let bad = |msg: &str| parse_error(format, offset, format!("{msg}: '{raw}'"));
    if raw.is_empty() {
        return Err(bad("empty relative path"));
    }
    if raw.contains('\0') {
        return Err(bad("NUL byte in path"));
    }
    if raw.contains("://") {
        return Err(bad("URI scheme is not allowed in relative path"));
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(bad("absolute or rooted path is not allowed"));
    }
    if raw.split(['/', '\\']).any(|seg| seg == "..") {
        return Err(bad("parent directory traversal '..' is not allowed"));
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(bad("absolute path is not allowed"));
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir | Component::ParentDir => {
                return Err(bad("disallowed path component"));
            }
        }
    }
    if path.file_name().is_none() {
        return Err(bad("relative path must name a file"));
    }
    Ok(path)
}

/// Resolves `rel` inside `base_dir` via `canonicalize`, returning `Ok(None)` when missing and
/// `Err(IoError::Parse)` if the resolved path escapes `base_dir` (e.g. via symlink).
pub(crate) fn resolve_in_dir(
    base_dir: &Path,
    rel: &Path,
    format: &'static str,
    offset: u64,
) -> Result<Option<PathBuf>, IoError> {
    let base = normalize_base_dir(base_dir);
    let canon_base = std::fs::canonicalize(base)?;
    let cand = base.join(rel);
    match std::fs::canonicalize(&cand) {
        Ok(canon_cand) => {
            if canon_cand.starts_with(&canon_base) {
                Ok(Some(canon_cand))
            } else {
                Err(parse_error(
                    format,
                    offset,
                    format!("path '{}' escapes base directory", rel.display()),
                ))
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(IoError::Io(e)),
    }
}

/// Reads `path` up to `max_bytes`, failing with [`IoError::Parse`] if larger.
pub(crate) fn read_bounded(
    path: &Path,
    max_bytes: u64,
    format: &'static str,
    offset: u64,
) -> Result<Vec<u8>, IoError> {
    let file = std::fs::File::open(path)?;
    let meta_len = file.metadata()?.len();
    if meta_len > max_bytes {
        return Err(parse_error(
            format,
            offset,
            format!(
                "file '{}' exceeds {max_bytes} byte limit ({meta_len} bytes)",
                path.display()
            ),
        ));
    }
    let cap = usize::try_from(meta_len.min(1024 * 1024)).unwrap_or(1024 * 1024);
    let mut buf = Vec::with_capacity(cap);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)?;
    if (buf.len() as u64) > max_bytes {
        return Err(parse_error(
            format,
            offset,
            format!("file '{}' exceeds {max_bytes} byte limit", path.display()),
        ));
    }
    Ok(buf)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Percent-decodes a URI component into UTF-8, rejecting malformed escapes and NUL bytes.
pub(crate) fn percent_decode_utf8(
    s: &str,
    format: &'static str,
    offset: u64,
) -> Result<String, IoError> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%' {
            let Some(&hi) = bytes.get(i + 1) else {
                return Err(parse_error(
                    format,
                    offset,
                    "truncated percent-escape in URI",
                ));
            };
            let Some(&lo) = bytes.get(i + 2) else {
                return Err(parse_error(
                    format,
                    offset,
                    "truncated percent-escape in URI",
                ));
            };
            let (Some(hi), Some(lo)) = (hex_val(hi), hex_val(lo)) else {
                return Err(parse_error(format, offset, "invalid percent-escape in URI"));
            };
            let decoded = (hi << 4) | lo;
            if decoded == 0 {
                return Err(parse_error(format, offset, "NUL byte in URI"));
            }
            out.push(decoded);
            i += 3;
        } else {
            if b == 0 {
                return Err(parse_error(format, offset, "NUL byte in URI"));
            }
            out.push(b);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| parse_error(format, offset, "URI is not valid UTF-8"))
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decodes standard RFC 4648 base64 (ignoring ASCII whitespace) up to `max_bytes`.
pub(crate) fn decode_base64_bounded(
    b64: &str,
    max_bytes: usize,
    format: &'static str,
    offset: u64,
) -> Result<Vec<u8>, IoError> {
    let clean: Vec<u8> = b64.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err(parse_error(format, offset, "invalid base64 length"));
    }
    let groups = clean.len() / 4;
    let pad = if clean.ends_with(b"==") {
        2usize
    } else if clean.ends_with(b"=") {
        1usize
    } else {
        0usize
    };
    let decoded_len = groups
        .checked_mul(3)
        .and_then(|n| n.checked_sub(pad))
        .ok_or_else(|| parse_error(format, offset, "base64 size overflows"))?;
    if decoded_len > max_bytes {
        return Err(parse_error(
            format,
            offset,
            format!("base64 payload ({decoded_len} bytes) exceeds {max_bytes} byte limit"),
        ));
    }
    let mut out = Vec::with_capacity(decoded_len);
    for (gi, chunk) in clean.chunks_exact(4).enumerate() {
        let is_last = gi + 1 == groups;
        let a = b64_val(chunk[0])
            .ok_or_else(|| parse_error(format, offset, "invalid base64 character"))?;
        let b = b64_val(chunk[1])
            .ok_or_else(|| parse_error(format, offset, "invalid base64 character"))?;
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err(parse_error(format, offset, "invalid base64 padding"));
            }
            out.push((a << 2) | (b >> 4));
        } else {
            let c = b64_val(chunk[2])
                .ok_or_else(|| parse_error(format, offset, "invalid base64 character"))?;
            if chunk[3] == b'=' {
                if !is_last {
                    return Err(parse_error(format, offset, "invalid base64 padding"));
                }
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
            } else {
                let d = b64_val(chunk[3])
                    .ok_or_else(|| parse_error(format, offset, "invalid base64 character"))?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}
