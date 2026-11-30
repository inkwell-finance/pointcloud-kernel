//! Shared helpers for importers and exporters: file reading, a bounds-checked byte reader,
//! polygon triangulation, large-coordinate recentering and text line iteration.

use pck_core::asset::SceneAsset;
use pck_core::error::IoError;
use std::path::Path;

/// Coordinate magnitude above which text/binary importers recenter in f64.
pub const LARGE_COORDINATE: f64 = 1.0e5;

/// Reads a whole file into memory.
pub fn read_file(path: &Path) -> Result<Vec<u8>, IoError> {
    Ok(std::fs::read(path)?)
}

/// Builds an [`IoError::Parse`].
pub fn parse_error(format: &'static str, offset: u64, message: impl Into<String>) -> IoError {
    IoError::Parse {
        format,
        offset,
        message: message.into(),
    }
}

/// A bounds-checked cursor over a byte slice.
///
/// Every read that would run past the end fails with a parse error
/// `"unexpected end of data"` at the current offset.
#[derive(Debug, Clone)]
pub struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
    format: &'static str,
}

impl<'a> ByteReader<'a> {
    /// Creates a reader at offset 0; `format` names the format in error messages.
    pub fn new(data: &'a [u8], format: &'static str) -> Self {
        Self {
            data,
            pos: 0,
            format,
        }
    }

    /// Current byte offset.
    pub fn pos(&self) -> u64 {
        self.pos as u64
    }

    /// Number of unread bytes.
    pub fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn eof(&self) -> IoError {
        parse_error(self.format, self.pos as u64, "unexpected end of data")
    }

    /// Moves to the absolute offset `pos` (which may equal the data length).
    pub fn seek(&mut self, pos: u64) -> Result<(), IoError> {
        match usize::try_from(pos) {
            Ok(p) if p <= self.data.len() => {
                self.pos = p;
                Ok(())
            }
            _ => Err(self.eof()),
        }
    }

    /// Skips `n` bytes.
    pub fn skip(&mut self, n: usize) -> Result<(), IoError> {
        self.take(n).map(|_| ())
    }

    /// Returns the next `n` bytes and advances.
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], IoError> {
        if n > self.remaining() {
            return Err(self.eof());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], IoError> {
        let s = self.take(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }

    /// Reads a `u8`.
    pub fn u8(&mut self) -> Result<u8, IoError> {
        Ok(self.array::<1>()?[0])
    }

    /// Reads an `i8`.
    pub fn i8(&mut self) -> Result<i8, IoError> {
        Ok(i8::from_le_bytes(self.array::<1>()?))
    }

    /// Reads a `u16`; `le` selects little endian.
    pub fn u16(&mut self, le: bool) -> Result<u16, IoError> {
        let a = self.array::<2>()?;
        Ok(if le {
            u16::from_le_bytes(a)
        } else {
            u16::from_be_bytes(a)
        })
    }

    /// Reads an `i16`; `le` selects little endian.
    pub fn i16(&mut self, le: bool) -> Result<i16, IoError> {
        let a = self.array::<2>()?;
        Ok(if le {
            i16::from_le_bytes(a)
        } else {
            i16::from_be_bytes(a)
        })
    }

    /// Reads a `u32`; `le` selects little endian.
    pub fn u32(&mut self, le: bool) -> Result<u32, IoError> {
        let a = self.array::<4>()?;
        Ok(if le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        })
    }

    /// Reads an `i32`; `le` selects little endian.
    pub fn i32(&mut self, le: bool) -> Result<i32, IoError> {
        let a = self.array::<4>()?;
        Ok(if le {
            i32::from_le_bytes(a)
        } else {
            i32::from_be_bytes(a)
        })
    }

    /// Reads a `u64`; `le` selects little endian.
    pub fn u64(&mut self, le: bool) -> Result<u64, IoError> {
        let a = self.array::<8>()?;
        Ok(if le {
            u64::from_le_bytes(a)
        } else {
            u64::from_be_bytes(a)
        })
    }

    /// Reads an `f32`; `le` selects little endian.
    pub fn f32(&mut self, le: bool) -> Result<f32, IoError> {
        let a = self.array::<4>()?;
        Ok(if le {
            f32::from_le_bytes(a)
        } else {
            f32::from_be_bytes(a)
        })
    }

    /// Reads an `f64`; `le` selects little endian.
    pub fn f64(&mut self, le: bool) -> Result<f64, IoError> {
        let a = self.array::<8>()?;
        Ok(if le {
            f64::from_le_bytes(a)
        } else {
            f64::from_be_bytes(a)
        })
    }
}

pub use crate::earcut::earcut_triangulate;

/// Fan-triangulates `polygon` as `(v0, vi, vi+1)`, preserving winding.
///
/// Polygons with fewer than three vertices add nothing.
pub fn fan_triangulate(polygon: &[u32], out: &mut Vec<u32>) {
    if polygon.len() < 3 {
        return;
    }
    let first = polygon[0];
    for pair in polygon[1..].windows(2) {
        out.extend_from_slice(&[first, pair[0], pair[1]]);
    }
}

/// Validates the asset, mapping failures to [`IoError::Invalid`].
pub fn finish(asset: SceneAsset) -> Result<SceneAsset, IoError> {
    asset.validate()?;
    Ok(asset)
}

/// Recenters f64 positions: the origin is the centre of their f64 bounding box and the
/// returned positions are `(p - origin) as f32`.
pub fn recenter_f64(points: &[[f64; 3]]) -> ([f64; 3], Vec<[f32; 3]>) {
    if points.is_empty() {
        return ([0.0; 3], Vec::new());
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for ((l, h), c) in lo.iter_mut().zip(hi.iter_mut()).zip(p.iter()) {
            *l = l.min(*c);
            *h = h.max(*c);
        }
    }
    let origin = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let out = points
        .iter()
        .map(|p| {
            [
                (p[0] - origin[0]) as f32,
                (p[1] - origin[1]) as f32,
                (p[2] - origin[2]) as f32,
            ]
        })
        .collect();
    (origin, out)
}

/// Converts f64 positions to f32 local positions plus the asset origin.
///
/// When `recenter` is set and any |coordinate| exceeds [`LARGE_COORDINATE`] the positions
/// are recentered in f64 ([`recenter_f64`]); otherwise the origin is zero and the
/// positions are plain casts.
pub fn localize(points: &[[f64; 3]], recenter: bool) -> ([f64; 3], Vec<[f32; 3]>) {
    let large = points
        .iter()
        .any(|p| p.iter().any(|c| c.abs() > LARGE_COORDINATE));
    if recenter && large {
        recenter_f64(points)
    } else {
        let out = points
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        ([0.0; 3], out)
    }
}

/// Deterministic stride that keeps at most `max` of `n` points: `ceil(n / max)`, at least 1.
pub fn point_stride(n: usize, max: Option<u64>) -> usize {
    match max {
        Some(m) if m > 0 => {
            let m = usize::try_from(m).unwrap_or(usize::MAX);
            n.div_ceil(m).max(1)
        }
        _ => 1,
    }
}

/// Keeps every `stride`-th element starting with the first.
pub fn thin<T: Clone>(items: &[T], stride: usize) -> Vec<T> {
    items.iter().step_by(stride.max(1)).cloned().collect()
}

/// Converts a unit-range float to a byte: clamp to `[0, 1]`, scale by 255, round.
pub fn unit_to_u8(v: f32) -> u8 {
    let v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    (v * 255.0).round() as u8
}

/// Iterates `(byte offset, line)` with the CR/LF terminator removed.
///
/// Lines that are not valid UTF-8 yield `""`.
pub fn lines(data: &[u8]) -> impl Iterator<Item = (u64, &str)> {
    data.split(|&b| b == b'\n').scan(0u64, |off, raw| {
        let start = *off;
        *off += raw.len() as u64 + 1;
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        Some((start, std::str::from_utf8(raw).unwrap_or("")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_reads_and_fails_at_end() {
        let data = [1u8, 0, 0, 0, 0xAB, 0xCD];
        let mut r = ByteReader::new(&data, "t");
        assert_eq!(r.u32(true).unwrap(), 1);
        assert_eq!(r.u16(false).unwrap(), 0xABCD);
        let e = r.u8().unwrap_err();
        assert!(matches!(e, IoError::Parse { offset: 6, .. }));
        r.seek(0).unwrap();
        assert_eq!(r.u32(false).unwrap(), 0x0100_0000);
        assert!(r.seek(7).is_err());
    }

    #[test]
    fn fan_preserves_winding() {
        let mut out = Vec::new();
        fan_triangulate(&[4, 5, 6, 7, 8], &mut out);
        assert_eq!(out, vec![4, 5, 6, 4, 6, 7, 4, 7, 8]);
        out.clear();
        fan_triangulate(&[1, 2], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn recenter_uses_bbox_centre() {
        let (o, p) = recenter_f64(&[[1.0e6, 0.0, -2.0], [1.0e6 + 2.0, 4.0, 2.0]]);
        assert_eq!(o, [1.0e6 + 1.0, 2.0, 0.0]);
        assert_eq!(p, vec![[-1.0, -2.0, -2.0], [1.0, 2.0, 2.0]]);
    }

    #[test]
    fn unit_to_u8_rounds_and_clamps() {
        assert_eq!(unit_to_u8(-1.0), 0);
        assert_eq!(unit_to_u8(2.0), 255);
        assert_eq!(unit_to_u8(0.5), 128);
        assert_eq!(unit_to_u8(0.2), 51);
    }

    #[test]
    fn lines_report_offsets() {
        let v: Vec<_> = lines(b"ab\r\ncd\nef").collect();
        assert_eq!(v, vec![(0, "ab"), (4, "cd"), (7, "ef")]);
    }

    #[test]
    fn stride_is_ceil() {
        assert_eq!(point_stride(10, Some(3)), 4);
        assert_eq!(point_stride(10, None), 1);
        assert_eq!(thin(&[0, 1, 2, 3, 4], 2), vec![0, 2, 4]);
    }
}
