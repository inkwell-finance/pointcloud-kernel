//! Independent decoders for the F-pack round-trip tests: binary little-endian PLY, GLB, LAS 1.2,
//! OBJ and XYZ/CSV. They share no code with `pck_io`; each one is written from the format
//! specification and is deliberately minimal (only what the exporters produce).

#![allow(dead_code)]

use serde_json::Value;

/// One decoded or expected vertex/point: position, optional sRGB8+alpha colour, normal and uv.
#[derive(Clone, Debug, Default)]
pub struct Gv {
    pub p: [f64; 3],
    pub c: Option<[u8; 4]>,
    pub n: Option<[f64; 3]>,
    pub uv: Option<[f64; 2]>,
}

/// Linear value in [0, 1] to an sRGB8 code.
pub fn srgb8(l: f64) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let v = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (v * 255.0 + 0.5).floor() as u8
}

fn take<const N: usize>(d: &[u8], at: usize) -> Result<[u8; N], String> {
    d.get(at..at + N)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("short read of {N} bytes at byte {at}"))
}

fn u16_at(d: &[u8], at: usize) -> Result<u16, String> {
    Ok(u16::from_le_bytes(take::<2>(d, at)?))
}

fn u32_at(d: &[u8], at: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(take::<4>(d, at)?))
}

fn i32_at(d: &[u8], at: usize) -> Result<i32, String> {
    Ok(i32::from_le_bytes(take::<4>(d, at)?))
}

fn f64_at(d: &[u8], at: usize) -> Result<f64, String> {
    Ok(f64::from_le_bytes(take::<8>(d, at)?))
}

// ------------------------------------------------------------------------------------- PLY

/// A decoded PLY: vertices plus the face index lists.
pub struct Ply {
    pub verts: Vec<Gv>,
    pub faces: Vec<Vec<usize>>,
}

fn ply_scalar(ty: &str, d: &[u8], at: &mut usize) -> Result<f64, String> {
    let (v, size) = match ty {
        "char" | "int8" => (f64::from(i8::from_le_bytes(take::<1>(d, *at)?)), 1),
        "uchar" | "uint8" => (f64::from(take::<1>(d, *at)?[0]), 1),
        "short" | "int16" => (f64::from(i16::from_le_bytes(take::<2>(d, *at)?)), 2),
        "ushort" | "uint16" => (f64::from(u16_at(d, *at)?), 2),
        "int" | "int32" => (f64::from(i32_at(d, *at)?), 4),
        "uint" | "uint32" => (f64::from(u32_at(d, *at)?), 4),
        "float" | "float32" => (f64::from(f32::from_le_bytes(take::<4>(d, *at)?)), 4),
        "double" | "float64" => (f64_at(d, *at)?, 8),
        other => return Err(format!("unknown PLY type {other}")),
    };
    *at += size;
    Ok(v)
}

/// Decodes a binary little-endian PLY (any property order, list properties on faces).
pub fn read_ply_le(d: &[u8]) -> Result<Ply, String> {
    let marker = b"end_header\n";
    let end = d
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or("no end_header")?
        + marker.len();
    let head = std::str::from_utf8(&d[..end]).map_err(|e| e.to_string())?;
    if !head.contains("binary_little_endian") {
        return Err("not binary_little_endian".into());
    }
    // (element name, count, [(property, type, list count type)])
    let mut els: Vec<(String, usize, Vec<(String, String, Option<String>)>)> = Vec::new();
    for line in head.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("element") => {
                let n = t
                    .get(2)
                    .and_then(|s| s.parse().ok())
                    .ok_or("bad element count")?;
                els.push((t.get(1).copied().unwrap_or("").to_string(), n, Vec::new()));
            }
            Some("property") => {
                let el = els.last_mut().ok_or("property before element")?;
                if t.get(1) == Some(&"list") {
                    el.2.push((t[4].into(), t[3].into(), Some(t[2].into())));
                } else {
                    el.2.push((t[2].into(), t[1].into(), None));
                }
            }
            _ => {}
        }
    }
    let mut at = end;
    let mut out = Ply {
        verts: Vec::new(),
        faces: Vec::new(),
    };
    for (name, n, props) in &els {
        for _ in 0..*n {
            let mut vals: Vec<(&str, f64)> = Vec::new();
            let mut list: Vec<usize> = Vec::new();
            for (pname, ty, count_ty) in props {
                match count_ty {
                    Some(ct) => {
                        let cnt = ply_scalar(ct, d, &mut at)? as usize;
                        let mut l = Vec::with_capacity(cnt);
                        for _ in 0..cnt {
                            l.push(ply_scalar(ty, d, &mut at)? as usize);
                        }
                        if pname.starts_with("vertex_ind") {
                            list = l;
                        }
                    }
                    None => vals.push((pname.as_str(), ply_scalar(ty, d, &mut at)?)),
                }
            }
            let g = |k: &str| vals.iter().find(|(n, _)| *n == k).map(|(_, v)| *v);
            if name == "vertex" {
                let p = [
                    g("x").ok_or("vertex without x")?,
                    g("y").ok_or("vertex without y")?,
                    g("z").ok_or("vertex without z")?,
                ];
                let c = match (g("red"), g("green"), g("blue")) {
                    (Some(r), Some(gr), Some(b)) => Some([
                        r as u8,
                        gr as u8,
                        b as u8,
                        g("alpha").unwrap_or(255.0) as u8,
                    ]),
                    _ => None,
                };
                let n = match (g("nx"), g("ny"), g("nz")) {
                    (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                    _ => None,
                };
                out.verts.push(Gv { p, c, n, uv: None });
            } else if name == "face" {
                out.faces.push(list);
            }
        }
    }
    if at != d.len() {
        return Err(format!(
            "{} trailing bytes after the last element",
            d.len() - at
        ));
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------- GLB

/// One decoded glTF primitive (positions are node-local; the node translation is separate).
pub struct Prim {
    pub mode: u64,
    pub pos: Vec<[f64; 3]>,
    pub nrm: Option<Vec<[f64; 3]>>,
    pub col: Option<Vec<[u8; 4]>>,
    pub idx: Vec<usize>,
}

/// A decoded GLB with a single mesh node.
pub struct Glb {
    pub prims: Vec<Prim>,
    pub translation: [f64; 3],
}

fn accessor(doc: &Value, bin: &[u8], i: usize) -> Result<Vec<Vec<f64>>, String> {
    let a = &doc["accessors"][i];
    let view = a["bufferView"]
        .as_u64()
        .ok_or("accessor without bufferView")? as usize;
    let v = &doc["bufferViews"][view];
    let ct = a["componentType"].as_u64().unwrap_or(0);
    let nc = match a["type"].as_str() {
        Some("SCALAR") => 1,
        Some("VEC2") => 2,
        Some("VEC3") => 3,
        Some("VEC4") => 4,
        other => return Err(format!("accessor type {other:?}")),
    };
    let (size, norm) = match ct {
        5121 => (1, 255.0),
        5123 => (2, 65535.0),
        5125 | 5126 => (4, 1.0),
        other => return Err(format!("component type {other}")),
    };
    let stride = v["byteStride"].as_u64().map_or(size * nc, |s| s as usize);
    let base = v["byteOffset"].as_u64().unwrap_or(0) as usize
        + a["byteOffset"].as_u64().unwrap_or(0) as usize;
    let normalized = a["normalized"].as_bool().unwrap_or(false);
    let count = a["count"].as_u64().ok_or("accessor without count")? as usize;
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let mut row = Vec::with_capacity(nc);
        for j in 0..nc {
            let at = base + k * stride + j * size;
            let x = match ct {
                5121 => f64::from(take::<1>(bin, at)?[0]),
                5123 => f64::from(u16_at(bin, at)?),
                5125 => f64::from(u32_at(bin, at)?),
                _ => f64::from(f32::from_le_bytes(take::<4>(bin, at)?)),
            };
            row.push(if normalized { x / norm } else { x });
        }
        out.push(row);
    }
    Ok(out)
}

fn vec3(r: &[f64]) -> [f64; 3] {
    [r[0], r[1], r[2]]
}

/// Decodes a GLB (12-byte header, JSON chunk, BIN chunk) holding one node with one mesh.
pub fn read_glb(d: &[u8]) -> Result<Glb, String> {
    if d.get(..4) != Some(b"glTF") || u32_at(d, 4)? != 2 {
        return Err("not a GLB 2 file".into());
    }
    if u32_at(d, 8)? as usize != d.len() {
        return Err("GLB length field differs from the file size".into());
    }
    let jl = u32_at(d, 12)? as usize;
    if u32_at(d, 16)? != 0x4E4F_534A {
        return Err("first chunk is not JSON".into());
    }
    let json = d.get(20..20 + jl).ok_or("JSON chunk past end")?;
    let doc: Value = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let bl = u32_at(d, 20 + jl)? as usize;
    if u32_at(d, 24 + jl)? != 0x004E_4942 {
        return Err("second chunk is not BIN".into());
    }
    let bin = d.get(28 + jl..28 + jl + bl).ok_or("BIN chunk past end")?;
    let mut translation = [0.0; 3];
    if let Some(t) = doc["nodes"][0]["translation"].as_array() {
        for (dst, s) in translation.iter_mut().zip(t) {
            *dst = s.as_f64().unwrap_or(0.0);
        }
    }
    let mut prims = Vec::new();
    for p in doc["meshes"][0]["primitives"]
        .as_array()
        .ok_or("no primitives")?
    {
        let at = &p["attributes"];
        let pos = accessor(
            &doc,
            bin,
            at["POSITION"].as_u64().ok_or("no POSITION")? as usize,
        )?
        .iter()
        .map(|r| vec3(r))
        .collect();
        let nrm = match at["NORMAL"].as_u64() {
            Some(i) => Some(
                accessor(&doc, bin, i as usize)?
                    .iter()
                    .map(|r| vec3(r))
                    .collect(),
            ),
            None => None,
        };
        let col = match at["COLOR_0"].as_u64() {
            Some(i) => Some(
                accessor(&doc, bin, i as usize)?
                    .iter()
                    .map(|r| {
                        let a = r.get(3).copied().unwrap_or(1.0);
                        [
                            srgb8(r[0]),
                            srgb8(r[1]),
                            srgb8(r[2]),
                            (a * 255.0 + 0.5).floor() as u8,
                        ]
                    })
                    .collect(),
            ),
            None => None,
        };
        let idx = match p["indices"].as_u64() {
            Some(i) => accessor(&doc, bin, i as usize)?
                .iter()
                .map(|r| r[0] as usize)
                .collect(),
            None => Vec::new(),
        };
        prims.push(Prim {
            mode: p["mode"].as_u64().unwrap_or(4),
            pos,
            nrm,
            col,
            idx,
        });
    }
    Ok(Glb { prims, translation })
}

// ------------------------------------------------------------------------------------- LAS

/// Decodes LAS 1.x point formats 0-3 (positions via scale/offset, 16-bit RGB >> 8).
pub fn read_las(d: &[u8]) -> Result<Vec<Gv>, String> {
    if d.get(..4) != Some(b"LASF") {
        return Err("missing LASF signature".into());
    }
    let off = u32_at(d, 96)? as usize;
    let pdrf = take::<1>(d, 104)?[0];
    let rec = u16_at(d, 105)? as usize;
    let n = u32_at(d, 107)? as usize;
    let (want_rec, rgb_at) = match pdrf {
        0 => (20, None),
        1 => (28, None),
        2 => (26, Some(20)),
        3 => (34, Some(28)),
        other => return Err(format!("point format {other} not supported by this reader")),
    };
    if rec != want_rec || d.len() != off + n * rec {
        return Err(format!(
            "LAS sizes inconsistent: record {rec}, {n} points, offset {off}, file {}",
            d.len()
        ));
    }
    let scale = [f64_at(d, 131)?, f64_at(d, 139)?, f64_at(d, 147)?];
    let offs = [f64_at(d, 155)?, f64_at(d, 163)?, f64_at(d, 171)?];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = off + i * rec;
        let q = [i32_at(d, b)?, i32_at(d, b + 4)?, i32_at(d, b + 8)?];
        let p = [0, 1, 2].map(|k| f64::from(q[k]) * scale[k] + offs[k]);
        let c = match rgb_at {
            Some(o) => Some([
                (u16_at(d, b + o)? >> 8) as u8,
                (u16_at(d, b + o + 2)? >> 8) as u8,
                (u16_at(d, b + o + 4)? >> 8) as u8,
                255,
            ]),
            None => None,
        };
        out.push(Gv {
            p,
            c,
            n: None,
            uv: None,
        });
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------- OBJ

/// A decoded OBJ: vertices (with optional `v x y z r g b` colours), faces and `p` points.
pub struct Obj {
    pub v: Vec<Gv>,
    pub vn: Vec<[f64; 3]>,
    pub faces: Vec<Vec<(usize, Option<usize>)>>,
    pub points: Vec<usize>,
}

fn obj_index(tok: &str, len: usize) -> Result<usize, String> {
    let k: i64 = tok.parse().map_err(|_| format!("bad OBJ index {tok}"))?;
    let i = if k > 0 { k - 1 } else { len as i64 + k };
    usize::try_from(i).map_err(|_| format!("OBJ index {tok} out of range"))
}

fn floats(t: &[&str]) -> Result<Vec<f64>, String> {
    t.iter()
        .map(|s| s.parse::<f64>().map_err(|_| format!("bad number {s}")))
        .collect()
}

/// Decodes an OBJ with positive or negative indices, `v//vn` and `v/vt/vn` corners.
pub fn read_obj(text: &str) -> Result<Obj, String> {
    let mut o = Obj {
        v: Vec::new(),
        vn: Vec::new(),
        faces: Vec::new(),
        points: Vec::new(),
    };
    for line in text.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("v") => {
                let f = floats(&t[1..])?;
                let c = (f.len() >= 6)
                    .then(|| [0, 1, 2].map(|k| (f[3 + k] * 255.0 + 0.5).floor() as u8))
                    .map(|c| [c[0], c[1], c[2], 255]);
                o.v.push(Gv {
                    p: [f[0], f[1], f[2]],
                    c,
                    n: None,
                    uv: None,
                });
            }
            Some("vn") => {
                let f = floats(&t[1..])?;
                o.vn.push([f[0], f[1], f[2]]);
            }
            Some("f") => {
                let mut face = Vec::new();
                for tok in &t[1..] {
                    let parts: Vec<&str> = tok.split('/').collect();
                    let vi = obj_index(parts[0], o.v.len())?;
                    let ni = match parts.get(2) {
                        Some(s) if !s.is_empty() => Some(obj_index(s, o.vn.len())?),
                        _ => None,
                    };
                    face.push((vi, ni));
                }
                o.faces.push(face);
            }
            Some("p") => {
                for tok in &t[1..] {
                    o.points.push(obj_index(tok, o.v.len())?);
                }
            }
            _ => {}
        }
    }
    Ok(o)
}

// ------------------------------------------------------------------------------------- XYZ

/// Decodes whitespace or comma separated `x y z [r g b] [nx ny nz]` rows with an optional header.
pub fn read_xyz(text: &str) -> Result<Vec<Gv>, String> {
    let mut names: Option<Vec<String>> = None;
    let mut out = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let toks: Vec<&str> = line
            .split([',', ' ', '\t'])
            .filter(|s| !s.is_empty())
            .collect();
        if toks[0].parse::<f64>().is_err() {
            names = Some(toks.iter().map(|s| s.to_ascii_lowercase()).collect());
            continue;
        }
        let f = floats(&toks).map_err(|e| format!("line {}: {e}", ln + 1))?;
        let cols: Vec<String> = names.clone().unwrap_or_else(|| {
            ["x", "y", "z", "r", "g", "b", "nx", "ny", "nz"]
                .iter()
                .take(f.len())
                .map(|s| (*s).to_string())
                .collect()
        });
        let get = |k: &str| {
            cols.iter()
                .position(|c| c == k)
                .and_then(|i| f.get(i).copied())
        };
        let c = match (get("r"), get("g"), get("b")) {
            (Some(r), Some(g), Some(b)) => Some([r as u8, g as u8, b as u8, 255]),
            _ => None,
        };
        let n = match (get("nx"), get("ny"), get("nz")) {
            (Some(x), Some(y), Some(z)) => Some([x, y, z]),
            _ => None,
        };
        out.push(Gv {
            p: [
                get("x").ok_or("no x")?,
                get("y").ok_or("no y")?,
                get("z").ok_or("no z")?,
            ],
            c,
            n,
            uv: None,
        });
    }
    Ok(out)
}
