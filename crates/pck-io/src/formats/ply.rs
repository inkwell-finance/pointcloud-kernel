//! PLY importer: ASCII, binary little endian and binary big endian.
//!
//! Elements and properties may come in any order; unknown properties and elements (lists
//! included) are skipped. A file without faces is a point cloud, otherwise a triangle mesh.

use crate::util::{self, earcut_triangulate, lines, localize, parse_error, unit_to_u8, ByteReader};
use pck_core::asset::{MeshData, PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use std::path::Path;
use std::str::SplitAsciiWhitespace;

const FORMAT: &str = "ply";

/// PLY reader (`.ply`).
pub struct PlyImporter;

impl Importer for PlyImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["ply"]
    }

    fn sniff(&self, head: &[u8]) -> bool {
        head.starts_with(b"ply")
    }

    fn import(&self, path: &Path, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        parse(&util::read_file(path)?, opts)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Scalar(Scalar),
    List(Scalar, Scalar),
}

#[derive(Debug)]
struct Property {
    name: String,
    kind: Kind,
}

#[derive(Debug)]
struct Element {
    name: String,
    count: usize,
    props: Vec<Property>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Ascii,
    Little,
    Big,
}

struct Header {
    format: Format,
    elements: Vec<Element>,
    body: usize,
}

fn parse_header(data: &[u8]) -> Result<Header, IoError> {
    let mut format = None;
    let mut elements: Vec<Element> = Vec::new();
    for (n, (off, line)) in lines(data).enumerate() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if n == 0 {
            if t.first() != Some(&"ply") {
                return Err(parse_error(FORMAT, 0, "missing 'ply' magic"));
            }
            continue;
        }
        let bad = |m: String| parse_error(FORMAT, off, m);
        match t.first().copied() {
            None | Some("comment" | "obj_info") => {}
            Some("format") => {
                format = Some(match t.get(1).copied() {
                    Some("ascii") => Format::Ascii,
                    Some("binary_little_endian") => Format::Little,
                    Some("binary_big_endian") => Format::Big,
                    other => return Err(bad(format!("unknown format {other:?}"))),
                });
            }
            Some("element") => {
                let count = t
                    .get(2)
                    .and_then(|c| c.parse::<usize>().ok())
                    .ok_or_else(|| bad("bad element count".to_string()))?;
                let name = t
                    .get(1)
                    .ok_or_else(|| bad("element without name".to_string()))?;
                elements.push(Element {
                    name: (*name).to_string(),
                    count,
                    props: Vec::new(),
                });
            }
            Some("property") => {
                let el = elements
                    .last_mut()
                    .ok_or_else(|| bad("property before element".to_string()))?;
                let ty = |s: Option<&&str>| {
                    s.and_then(|s| Scalar::from_name(s))
                        .ok_or_else(|| bad(format!("unknown property type {s:?}")))
                };
                let prop = if t.get(1) == Some(&"list") {
                    Property {
                        name: t.get(4).unwrap_or(&"").to_string(),
                        kind: Kind::List(ty(t.get(2))?, ty(t.get(3))?),
                    }
                } else {
                    Property {
                        name: t.get(2).unwrap_or(&"").to_string(),
                        kind: Kind::Scalar(ty(t.get(1))?),
                    }
                };
                if prop.name.is_empty() {
                    return Err(bad("property without name".to_string()));
                }
                el.props.push(prop);
            }
            Some("end_header") => {
                let start = usize::try_from(off).unwrap_or(data.len());
                let body = data[start..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(data.len(), |p| start + p + 1);
                let format = format.ok_or_else(|| bad("missing format line".to_string()))?;
                return Ok(Header {
                    format,
                    elements,
                    body,
                });
            }
            Some(other) => return Err(bad(format!("unknown header keyword '{other}'"))),
        }
    }
    Err(parse_error(
        FORMAT,
        data.len() as u64,
        "end_header not found",
    ))
}

enum Src<'a> {
    Ascii(SplitAsciiWhitespace<'a>),
    Binary(ByteReader<'a>, bool),
}

struct Body<'a> {
    data: &'a [u8],
    src: Src<'a>,
}

impl Body<'_> {
    fn offset_of(&self, tok: &str) -> u64 {
        (tok.as_ptr() as usize).saturating_sub(self.data.as_ptr() as usize) as u64
    }

    fn scalar(&mut self, t: Scalar) -> Result<f64, IoError> {
        match &mut self.src {
            Src::Ascii(it) => {
                let Some(tok) = it.next() else {
                    return Err(parse_error(
                        FORMAT,
                        self.data.len() as u64,
                        "unexpected end of data",
                    ));
                };
                tok.parse::<f64>().map_err(|_| {
                    let off = (tok.as_ptr() as usize).saturating_sub(self.data.as_ptr() as usize);
                    parse_error(FORMAT, off as u64, format!("bad number '{tok}'"))
                })
            }
            Src::Binary(r, le) => {
                let le = *le;
                Ok(match t {
                    Scalar::I8 => f64::from(r.i8()?),
                    Scalar::U8 => f64::from(r.u8()?),
                    Scalar::I16 => f64::from(r.i16(le)?),
                    Scalar::U16 => f64::from(r.u16(le)?),
                    Scalar::I32 => f64::from(r.i32(le)?),
                    Scalar::U32 => f64::from(r.u32(le)?),
                    Scalar::F32 => f64::from(r.f32(le)?),
                    Scalar::F64 => r.f64(le)?,
                })
            }
        }
    }

    fn here(&self) -> u64 {
        match &self.src {
            Src::Ascii(it) => it
                .clone()
                .next()
                .map_or(self.data.len() as u64, |t| self.offset_of(t)),
            Src::Binary(r, _) => r.pos(),
        }
    }

    fn count(&mut self, t: Scalar) -> Result<usize, IoError> {
        let at = self.here();
        let v = self.scalar(t)?;
        if v < 0.0 || v.fract() != 0.0 || v > 4.0e9 {
            return Err(parse_error(FORMAT, at, format!("bad list count {v}")));
        }
        Ok(v as usize)
    }

    fn skip_list(&mut self, ct: Scalar, it: Scalar) -> Result<(), IoError> {
        let n = self.count(ct)?;
        for _ in 0..n {
            self.scalar(it)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Role {
    Skip,
    Pos(usize),
    Normal(usize),
    Color(usize),
}

fn vertex_role(name: &str) -> Role {
    match name {
        "x" => Role::Pos(0),
        "y" => Role::Pos(1),
        "z" => Role::Pos(2),
        "nx" | "normal_x" => Role::Normal(0),
        "ny" | "normal_y" => Role::Normal(1),
        "nz" | "normal_z" => Role::Normal(2),
        "red" | "r" | "diffuse_red" => Role::Color(0),
        "green" | "g" | "diffuse_green" => Role::Color(1),
        "blue" | "b" | "diffuse_blue" => Role::Color(2),
        "alpha" | "a" | "diffuse_alpha" => Role::Color(3),
        _ => Role::Skip,
    }
}

#[derive(Default)]
struct Vertices {
    pos: Vec<[f64; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[u8; 4]>,
}

fn read_vertices(body: &mut Body<'_>, el: &Element, off: u64) -> Result<Vertices, IoError> {
    let roles: Vec<Role> = el.props.iter().map(|p| vertex_role(&p.name)).collect();
    let has = |f: fn(&Role) -> Option<usize>| {
        (0..3).all(|k| {
            roles
                .iter()
                .zip(&el.props)
                .any(|(r, p)| f(r) == Some(k) && matches!(p.kind, Kind::Scalar(_)))
        })
    };
    let has_pos = has(|r| if let Role::Pos(k) = r { Some(*k) } else { None });
    let has_normal = has(|r| {
        if let Role::Normal(k) = r {
            Some(*k)
        } else {
            None
        }
    });
    let has_color = roles.iter().any(|r| matches!(r, Role::Color(k) if *k < 3));
    if !has_pos {
        return Err(parse_error(FORMAT, off, "vertex element lacks x, y or z"));
    }
    let cap = el.count.min(1 << 20);
    let mut v = Vertices {
        pos: Vec::with_capacity(cap),
        ..Vertices::default()
    };
    for _ in 0..el.count {
        let mut p = [0.0f64; 3];
        let mut n = [0.0f32; 3];
        let mut c = [0u8, 0, 0, 255];
        for (prop, role) in el.props.iter().zip(&roles) {
            match prop.kind {
                Kind::List(ct, it) => body.skip_list(ct, it)?,
                Kind::Scalar(t) => {
                    let x = body.scalar(t)?;
                    match *role {
                        Role::Skip => {}
                        Role::Pos(k) => p[k] = x,
                        Role::Normal(k) => n[k] = x as f32,
                        Role::Color(k) => {
                            c[k] = if t.is_float() {
                                unit_to_u8(x as f32)
                            } else if t == Scalar::U16 {
                                if x.is_nan() {
                                    0
                                } else {
                                    (x.clamp(0.0, 65535.0) * (255.0 / 65535.0)).round() as u8
                                }
                            } else if x.is_nan() {
                                0
                            } else {
                                x.clamp(0.0, 255.0).round() as u8
                            };
                        }
                    }
                }
            }
        }
        v.pos.push(p);
        if has_normal {
            v.normals.push(n);
        }
        if has_color {
            v.colors.push(c);
        }
    }
    Ok(v)
}

fn read_faces(
    body: &mut Body<'_>,
    el: &Element,
    vertex_count: usize,
    pos: Option<&[[f64; 3]]>,
    indices: &mut Vec<u32>,
    deferred: &mut Vec<Vec<u32>>,
) -> Result<(), IoError> {
    if el.props.is_empty() {
        return Ok(());
    }
    let mut poly: Vec<u32> = Vec::new();
    for _ in 0..el.count {
        for prop in &el.props {
            match prop.kind {
                Kind::Scalar(t) => {
                    body.scalar(t)?;
                }
                Kind::List(ct, it) => {
                    if prop.name == "vertex_indices" || prop.name == "vertex_index" {
                        poly.clear();
                        let n = body.count(ct)?;
                        for _ in 0..n {
                            let at = body.here();
                            let x = body.scalar(it)?;
                            if x < 0.0 || x.fract() != 0.0 || x >= vertex_count as f64 {
                                return Err(parse_error(
                                    FORMAT,
                                    at,
                                    format!(
                                        "face index {x} out of range ({vertex_count} vertices)"
                                    ),
                                ));
                            }
                            let idx = u32::try_from(x as u64).map_err(|_| {
                                parse_error(FORMAT, at, format!("face index {x} overflows u32"))
                            })?;
                            poly.push(idx);
                        }
                        if let Some(pos) = pos {
                            earcut_triangulate(&poly, |idx| pos[idx as usize], indices);
                        } else {
                            deferred.push(poly.clone());
                        }
                    } else {
                        body.skip_list(ct, it)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn skip_element(body: &mut Body<'_>, el: &Element) -> Result<(), IoError> {
    if el.props.is_empty() {
        return Ok(());
    }
    for _ in 0..el.count {
        for prop in &el.props {
            match prop.kind {
                Kind::Scalar(t) => {
                    body.scalar(t)?;
                }
                Kind::List(ct, it) => body.skip_list(ct, it)?,
            }
        }
    }
    Ok(())
}

fn parse(data: &[u8], opts: &ImportOptions) -> Result<SceneAsset, IoError> {
    let header = parse_header(data)?;
    let payload = &data[header.body..];
    let src = match header.format {
        Format::Ascii => {
            let text = std::str::from_utf8(payload).map_err(|e| {
                parse_error(
                    FORMAT,
                    (header.body + e.valid_up_to()) as u64,
                    "invalid UTF-8",
                )
            })?;
            Src::Ascii(text.split_ascii_whitespace())
        }
        f => {
            let mut r = ByteReader::new(data, FORMAT);
            r.seek(header.body as u64)?;
            Src::Binary(r, f == Format::Little)
        }
    };
    let mut body = Body { data, src };
    let vertex_count = header
        .elements
        .iter()
        .find(|e| e.name == "vertex")
        .map_or(0, |e| e.count);
    let mut verts: Option<Vertices> = None;
    let mut indices: Vec<u32> = Vec::new();
    let mut deferred: Vec<Vec<u32>> = Vec::new();
    for el in &header.elements {
        match el.name.as_str() {
            "vertex" if verts.is_none() => {
                verts = Some(read_vertices(&mut body, el, header.body as u64)?);
            }
            "face" => read_faces(
                &mut body,
                el,
                vertex_count,
                verts.as_ref().map(|v| v.pos.as_slice()),
                &mut indices,
                &mut deferred,
            )?,
            _ => skip_element(&mut body, el)?,
        }
    }
    let verts =
        verts.ok_or_else(|| parse_error(FORMAT, header.body as u64, "no vertex element"))?;
    for poly in &deferred {
        earcut_triangulate(poly, |idx| verts.pos[idx as usize], &mut indices);
    }
    let (origin, positions) = localize(&verts.pos, opts.recenter);
    let normals = (!verts.normals.is_empty()).then_some(verts.normals);
    let colors = (!verts.colors.is_empty()).then_some(verts.colors);
    let mut asset = SceneAsset {
        origin,
        source_format: FORMAT.to_string(),
        ..SceneAsset::default()
    };
    if indices.is_empty() {
        let stride = util::point_stride(positions.len(), opts.max_points);
        asset.points.push(PointData {
            name: "ply".to_string(),
            positions: util::thin(&positions, stride),
            normals: normals.map(|n| util::thin(&n, stride)),
            colors: colors.map(|c| util::thin(&c, stride)),
            ..PointData::default()
        });
    } else {
        asset.meshes.push(MeshData {
            name: "ply".to_string(),
            positions,
            indices,
            normals,
            colors,
            ..MeshData::default()
        });
    }
    Ok(asset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_points_with_unknown_list_skipped() {
        let src = "ply\nformat ascii 1.0\nelement vertex 2\nproperty float z\nproperty list uchar int junk\nproperty float x\nproperty float y\nend_header\n3 2 7 8 1 2\n6 0 4 5\n";
        let a = parse(src.as_bytes(), &ImportOptions::default()).unwrap();
        assert_eq!(
            a.points[0].positions,
            vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        );
    }

    #[test]
    fn truncated_binary_reports_offset() {
        let mut d = b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_vec();
        let body = d.len();
        d.extend_from_slice(&[0u8; 20]);
        let e = parse(&d, &ImportOptions::default()).unwrap_err();
        assert!(matches!(e, IoError::Parse { offset, .. } if offset == (body + 20) as u64));
    }
}
