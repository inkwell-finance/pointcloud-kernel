//! PCD (Point Cloud Library) importer: `ascii`, `binary` and `binary_compressed` data.
//!
//! Fields may appear in any order; unknown fields are skipped by size and count. Rows with
//! a non-finite x, y or z are dropped.

use std::path::Path;

use pck_core::asset::{PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};

use crate::util::{parse_error, read_file};

const FORMAT: &str = "pcd";
const MAX_PCD_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;
const INITIAL_PCD_PREALLOC: usize = 64 * 1024;

/// Importer for PCD point clouds.
pub struct PcdImporter;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Ascii,
    Binary,
    Compressed,
}

struct Field {
    name: String,
    size: usize,
    ty: u8,
    count: usize,
}

struct Header {
    fields: Vec<Field>,
    points: usize,
    encoding: Encoding,
    data_start: usize,
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

fn err(offset: usize, message: impl Into<String>) -> IoError {
    parse_error(FORMAT, offset as u64, message)
}

fn parse_numbers(offset: usize, key: &str, toks: &[&str]) -> Result<Vec<usize>, IoError> {
    toks.iter()
        .map(|t| {
            t.parse::<usize>()
                .map_err(|_| err(offset, format!("{key}: invalid number '{t}'")))
        })
        .collect()
}

fn parse_header(data: &[u8]) -> Result<Header, IoError> {
    let mut names: Vec<String> = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    let mut types: Vec<u8> = Vec::new();
    let mut counts: Option<Vec<usize>> = None;
    let (mut width, mut height, mut points) = (None, None, None);
    let mut pos = 0usize;
    loop {
        if pos >= data.len() {
            return Err(err(pos, "header ended before a DATA line"));
        }
        let end = data[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(data.len(), |p| pos + p);
        let line = std::str::from_utf8(&data[pos..end])
            .map_err(|_| err(pos, "header is not valid UTF-8"))?
            .trim();
        let line_pos = pos;
        pos = end + 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut toks = line.split_whitespace();
        let key = toks.next().unwrap_or("");
        let rest: Vec<&str> = toks.collect();
        match key {
            "FIELDS" => names = rest.iter().map(|s| (*s).to_string()).collect(),
            "SIZE" => sizes = parse_numbers(line_pos, key, &rest)?,
            "TYPE" => {
                types = rest
                    .iter()
                    .map(|t| match t.as_bytes() {
                        [c @ (b'F' | b'I' | b'U')] => Ok(*c),
                        _ => Err(err(line_pos, format!("TYPE: invalid type '{t}'"))),
                    })
                    .collect::<Result<_, _>>()?;
            }
            "COUNT" => counts = Some(parse_numbers(line_pos, key, &rest)?),
            "WIDTH" => width = parse_numbers(line_pos, key, &rest)?.first().copied(),
            "HEIGHT" => height = parse_numbers(line_pos, key, &rest)?.first().copied(),
            "POINTS" => points = parse_numbers(line_pos, key, &rest)?.first().copied(),
            "DATA" => {
                let encoding = match rest.first().copied() {
                    Some("ascii") => Encoding::Ascii,
                    Some("binary") => Encoding::Binary,
                    Some("binary_compressed") => Encoding::Compressed,
                    other => {
                        return Err(err(line_pos, format!("unknown DATA mode {other:?}")));
                    }
                };
                let counts = counts.unwrap_or_else(|| vec![1; names.len()]);
                if names.is_empty()
                    || names.len() != sizes.len()
                    || names.len() != types.len()
                    || names.len() != counts.len()
                {
                    return Err(err(line_pos, "FIELDS, SIZE, TYPE and COUNT lengths differ"));
                }
                let fields = names
                    .into_iter()
                    .zip(sizes)
                    .zip(types)
                    .zip(counts)
                    .map(|(((name, size), ty), count)| Field {
                        name,
                        size,
                        ty,
                        count,
                    })
                    .collect();
                let points = match (points, width, height) {
                    (Some(p), _, _) => p,
                    (None, Some(w), h) => w
                        .checked_mul(h.unwrap_or(1))
                        .ok_or_else(|| err(line_pos, "WIDTH * HEIGHT overflows"))?,
                    _ => return Err(err(line_pos, "missing POINTS and WIDTH")),
                };
                return Ok(Header {
                    fields,
                    points,
                    encoding,
                    data_start: pos.min(data.len()),
                });
            }
            _ => {}
        }
    }
}

/// Decodes one little-endian scalar to `f64`.
fn scalar(bytes: &[u8], ty: u8) -> Option<f64> {
    Some(match (ty, bytes.len()) {
        (b'F', 4) => f64::from(f32::from_le_bytes(bytes.try_into().ok()?)),
        (b'F', 8) => f64::from_le_bytes(bytes.try_into().ok()?),
        (b'I', 1) => f64::from(i8::from_le_bytes(bytes.try_into().ok()?)),
        (b'I', 2) => f64::from(i16::from_le_bytes(bytes.try_into().ok()?)),
        (b'I', 4) => f64::from(i32::from_le_bytes(bytes.try_into().ok()?)),
        (b'I', 8) => i64::from_le_bytes(bytes.try_into().ok()?) as f64,
        (b'U', 1) => f64::from(bytes[0]),
        (b'U', 2) => f64::from(u16::from_le_bytes(bytes.try_into().ok()?)),
        (b'U', 4) => f64::from(u32::from_le_bytes(bytes.try_into().ok()?)),
        (b'U', 8) => u64::from_le_bytes(bytes.try_into().ok()?) as f64,
        _ => return None,
    })
}

/// Column indices of the fields the importer consumes.
struct Columns {
    xyz: [usize; 3],
    normal: Option<[usize; 3]>,
    /// Index of the packed colour field and whether it carries alpha.
    color: Option<(usize, bool)>,
}

fn find(fields: &[Field], name: &str) -> Option<usize> {
    fields.iter().position(|f| f.name == name)
}

fn find_columns(fields: &[Field]) -> Result<Columns, IoError> {
    let triple =
        |a: &str, b: &str, c: &str| Some([find(fields, a)?, find(fields, b)?, find(fields, c)?]);
    let xyz = triple("x", "y", "z").ok_or_else(|| err(0, "missing x, y or z field"))?;
    let normal = triple("normal_x", "normal_y", "normal_z");
    let color = find(fields, "rgba")
        .map(|i| (i, true))
        .or_else(|| find(fields, "rgb").map(|i| (i, false)));
    for &i in xyz.iter().chain(normal.iter().flatten()) {
        let f = &fields[i];
        if f.count == 0 {
            return Err(err(0, format!("field {} has COUNT 0", f.name)));
        }
        if !matches!(f.size, 1 | 2 | 4 | 8) || scalar(&[0u8; 8][..f.size], f.ty).is_none() {
            return Err(IoError::Unsupported(format!(
                "pcd field {} has unsupported type/size {}{}",
                f.name,
                char::from(f.ty),
                f.size
            )));
        }
    }
    if let Some((i, _)) = color {
        if fields[i].size != 4 || fields[i].count == 0 {
            return Err(IoError::Unsupported(format!(
                "pcd colour field {} must be 4 bytes with COUNT >= 1",
                fields[i].name
            )));
        }
    }
    Ok(Columns { xyz, normal, color })
}

/// Accumulates rows, dropping those with a non-finite position.
struct Collector {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[u8; 4]>,
}

impl Collector {
    fn push(&mut self, xyz: [f64; 3], normal: Option<[f64; 3]>, color: Option<(u32, bool)>) {
        if !xyz.iter().all(|c| c.is_finite()) {
            return;
        }
        self.positions
            .push([xyz[0] as f32, xyz[1] as f32, xyz[2] as f32]);
        if let Some(n) = normal {
            let f = |v: f64| if v.is_finite() { v as f32 } else { 0.0 };
            self.normals.push([f(n[0]), f(n[1]), f(n[2])]);
        }
        if let Some((v, alpha)) = color {
            let a = if alpha { (v >> 24) as u8 } else { 255 };
            self.colors
                .push([(v >> 16) as u8, (v >> 8) as u8, v as u8, a]);
        }
    }
}

fn lzf_decompress(input: &[u8], out_len: usize) -> Result<Vec<u8>, String> {
    if out_len > MAX_PCD_DECOMPRESSED_BYTES {
        return Err("LZF output exceeds maximum allowed size".into());
    }
    let mut out: Vec<u8> = Vec::with_capacity(out_len.min(INITIAL_PCD_PREALLOC));
    let mut i = 0usize;
    while i < input.len() {
        let ctrl = usize::from(input[i]);
        i += 1;
        if ctrl < 32 {
            let run = ctrl + 1;
            let end = i.checked_add(run).ok_or("LZF input index overflows")?;
            let src = input
                .get(i..end)
                .ok_or("LZF literal run past end of input")?;
            if out.len().checked_add(run).is_none_or(|n| n > out_len) {
                return Err("LZF output exceeds declared size".into());
            }
            out.extend_from_slice(src);
            i = end;
        } else {
            let mut len = ctrl >> 5;
            if len == 7 {
                len += usize::from(*input.get(i).ok_or("LZF truncated length byte")?);
                i += 1;
            }
            len += 2;
            let low = usize::from(*input.get(i).ok_or("LZF truncated offset byte")?);
            i += 1;
            let offset = ((ctrl & 0x1f) << 8) + low + 1;
            if offset > out.len() {
                return Err("LZF back-reference before start of output".into());
            }
            if out.len().checked_add(len).is_none_or(|n| n > out_len) {
                return Err("LZF output exceeds declared size".into());
            }
            let start = out.len() - offset;
            for k in 0..len {
                let v = out[start + k];
                out.push(v);
            }
        }
    }
    if out.len() == out_len {
        Ok(out)
    } else {
        Err(format!(
            "LZF produced {} bytes, expected {out_len}",
            out.len()
        ))
    }
}

/// Field-major random access into binary row data.
struct BinaryView<'a> {
    data: &'a [u8],
    fields: &'a [Field],
    field_off: Vec<usize>,
    row: usize,
    points: usize,
    soa: bool,
}

impl BinaryView<'_> {
    fn elem(&self, f: usize, i: usize, c: usize) -> Result<&[u8], IoError> {
        let fld = &self.fields[f];
        let at = if self.soa {
            self.points
                .checked_mul(self.field_off[f])
                .and_then(|a| {
                    i.checked_mul(fld.count)
                        .and_then(|ic| ic.checked_add(c))
                        .and_then(|ic| ic.checked_mul(fld.size))
                        .and_then(|b| a.checked_add(b))
                })
                .ok_or_else(|| err(0, "point offset overflows"))?
        } else {
            i.checked_mul(self.row)
                .and_then(|a| a.checked_add(self.field_off[f]))
                .and_then(|a| c.checked_mul(fld.size).and_then(|b| a.checked_add(b)))
                .ok_or_else(|| err(0, "point offset overflows"))?
        };
        let end = at
            .checked_add(fld.size)
            .ok_or_else(|| err(at, "point data ends early"))?;
        self.data
            .get(at..end)
            .ok_or_else(|| err(at, "point data ends early"))
    }

    fn num(&self, f: usize, i: usize) -> Result<f64, IoError> {
        scalar(self.elem(f, i, 0)?, self.fields[f].ty).ok_or_else(|| {
            IoError::Unsupported(format!("pcd field {} type/size", self.fields[f].name))
        })
    }
}

fn read_binary(
    h: &Header,
    cols: &Columns,
    data: &[u8],
    out: &mut Collector,
) -> Result<(), IoError> {
    let mut field_off = Vec::with_capacity(h.fields.len());
    let mut row = 0usize;
    for f in &h.fields {
        field_off.push(row);
        row = f
            .size
            .checked_mul(f.count)
            .and_then(|s| row.checked_add(s))
            .ok_or_else(|| err(0, "row size overflows"))?;
    }
    let body = data.get(h.data_start..).unwrap_or(&[]);
    let owned;
    let (bytes, soa): (&[u8], bool) = if h.encoding == Encoding::Compressed {
        let head = body
            .get(..8)
            .ok_or_else(|| err(h.data_start, "missing compressed size header"))?;
        let csize = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let usize_ = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let data_off = h.data_start.saturating_add(8);
        let comp_end = 8usize
            .checked_add(csize)
            .ok_or_else(|| err(h.data_start, "compressed size overflows"))?;
        let comp = body
            .get(8..comp_end)
            .ok_or_else(|| err(data_off, "compressed data is truncated"))?;
        if usize_ > MAX_PCD_DECOMPRESSED_BYTES
            || usize_ > csize.saturating_mul(264).saturating_add(264)
        {
            return Err(err(h.data_start, "implausible uncompressed size"));
        }
        owned = lzf_decompress(comp, usize_).map_err(|m| err(data_off, m))?;
        (owned.as_slice(), true)
    } else {
        (body, false)
    };
    let need = row
        .checked_mul(h.points)
        .ok_or_else(|| err(0, "data size overflows"))?;
    if bytes.len() < need {
        return Err(err(
            h.data_start,
            format!("expected {need} bytes of point data, found {}", bytes.len()),
        ));
    }
    let view = BinaryView {
        data: bytes,
        fields: &h.fields,
        field_off,
        row,
        points: h.points,
        soa,
    };
    for i in 0..h.points {
        let xyz = [
            view.num(cols.xyz[0], i)?,
            view.num(cols.xyz[1], i)?,
            view.num(cols.xyz[2], i)?,
        ];
        let normal = match cols.normal {
            Some(n) => Some([view.num(n[0], i)?, view.num(n[1], i)?, view.num(n[2], i)?]),
            None => None,
        };
        let color = match cols.color {
            Some((f, alpha)) => {
                let b = view.elem(f, i, 0)?;
                Some((u32::from_le_bytes([b[0], b[1], b[2], b[3]]), alpha))
            }
            None => None,
        };
        out.push(xyz, normal, color);
    }
    Ok(())
}

fn ascii_color(tok: &str, ty: u8, line: usize) -> Result<u32, IoError> {
    let bad = || err(line, format!("invalid colour value '{tok}'"));
    let looks_float = tok.contains(['.', 'e', 'E', 'n', 'N', 'i', 'I']);
    if ty == b'F' && looks_float {
        return tok.parse::<f32>().map(f32::to_bits).map_err(|_| bad());
    }
    if let Ok(v) = tok.parse::<u32>() {
        return Ok(v);
    }
    if let Ok(v) = tok.parse::<i64>() {
        return Ok(v as u32);
    }
    tok.parse::<f32>().map(f32::to_bits).map_err(|_| bad())
}

fn read_ascii(h: &Header, cols: &Columns, data: &[u8], out: &mut Collector) -> Result<(), IoError> {
    let text = std::str::from_utf8(data.get(h.data_start..).unwrap_or(&[]))
        .map_err(|_| err(h.data_start, "ASCII point data is not valid UTF-8"))?;
    let mut tok_off = Vec::with_capacity(h.fields.len());
    let mut total = 0usize;
    for f in &h.fields {
        tok_off.push(total);
        total = total
            .checked_add(f.count)
            .ok_or_else(|| err(0, "field count sum overflows"))?;
    }
    let mut rows = 0usize;
    for (ln, line) in text.lines().enumerate() {
        if rows == h.points {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < total {
            return Err(err(
                ln,
                format!("row has {} values, expected {total}", toks.len()),
            ));
        }
        let num = |f: usize| -> Result<f64, IoError> {
            let t = toks[tok_off[f]];
            t.parse::<f64>()
                .map_err(|_| err(ln, format!("invalid number '{t}'")))
        };
        let xyz = [num(cols.xyz[0])?, num(cols.xyz[1])?, num(cols.xyz[2])?];
        let normal = match cols.normal {
            Some(n) => Some([num(n[0])?, num(n[1])?, num(n[2])?]),
            None => None,
        };
        let color = match cols.color {
            Some((f, alpha)) => Some((ascii_color(toks[tok_off[f]], h.fields[f].ty, ln)?, alpha)),
            None => None,
        };
        out.push(xyz, normal, color);
        rows += 1;
    }
    if rows < h.points {
        return Err(err(
            h.data_start,
            format!(
                "header declares {} points but only {rows} rows exist",
                h.points
            ),
        ));
    }
    Ok(())
}

impl Importer for PcdImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["pcd"]
    }

    fn sniff(&self, head: &[u8]) -> bool {
        head.starts_with(b"# .PCD") || (contains(head, b"VERSION") && contains(head, b"FIELDS"))
    }

    fn import(&self, path: &Path, _opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        let data = read_file(path)?;
        let header = parse_header(&data)?;
        let cols = find_columns(&header.fields)?;
        let mut out = Collector {
            positions: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
        };
        match header.encoding {
            Encoding::Ascii => read_ascii(&header, &cols, &data, &mut out)?,
            Encoding::Binary | Encoding::Compressed => {
                read_binary(&header, &cols, &data, &mut out)?
            }
        }
        let name = path
            .file_stem()
            .map_or_else(|| "pcd".to_string(), |s| s.to_string_lossy().into_owned());
        let points = PointData {
            name,
            positions: out.positions,
            normals: cols.normal.map(|_| out.normals),
            colors: cols.color.map(|_| out.colors),
            radii: None,
            weight: 1.0,
        };
        let mut asset = SceneAsset::single_points(points);
        asset.source_format = FORMAT.to_string();
        asset.validate()?;
        Ok(asset)
    }
}
