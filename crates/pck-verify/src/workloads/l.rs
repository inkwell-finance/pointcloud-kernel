//! Workload L: streamed PLY fixtures of arbitrary size (grid mesh and cell-centre points).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use super::common::{file_err, prepare_dir};
use pck_engine::error::EngineError;

/// Cells per grid row.
const WIDTH: u64 = 2500;
/// Grid spacing.
const STEP: f64 = 0.01;
/// Vertices per full grid row.
const ROW_VERTICES: u64 = WIDTH + 1;
/// Output buffer size in bytes.
const BUFFER: usize = 1 << 20;

/// Surface height `z = 0.1 sin(0.1 x) cos(0.1 y)`.
fn surface_z(x: f64, y: f64) -> f32 {
    (0.1 * (0.1 * x).sin() * (0.1 * y).cos()) as f32
}

/// Streams a file through a [`BufWriter`] and flushes it.
fn stream(
    path: &Path,
    body: impl FnOnce(&mut BufWriter<File>) -> std::io::Result<()>,
) -> Result<(), EngineError> {
    let file = File::create(path).map_err(|e| file_err(path, e))?;
    let mut out = BufWriter::with_capacity(BUFFER, file);
    body(&mut out)
        .and_then(|()| out.flush())
        .map_err(|e| file_err(path, e))
}

/// Vertex layout of the first `cells` cells: row-major with full rows except the topmost,
/// which holds only the vertices the last cell row reaches.
struct Layout {
    /// Highest cell row.
    top_cell_row: u64,
    /// Vertices in the partial top vertex row (and in row 0 when it is the only cell row).
    partial: u64,
}

impl Layout {
    fn new(cells: u64) -> Self {
        let last = cells - 1;
        Layout {
            top_cell_row: last / WIDTH,
            partial: last % WIDTH + 2,
        }
    }

    /// Number of vertices in vertex row `y`.
    fn row_len(&self, y: u64) -> u64 {
        if y > self.top_cell_row || self.top_cell_row == 0 {
            self.partial
        } else {
            ROW_VERTICES
        }
    }

    /// Index of the first vertex of row `y`.
    fn row_start(&self, y: u64) -> u64 {
        if y <= self.top_cell_row {
            y * ROW_VERTICES
        } else {
            self.top_cell_row * ROW_VERTICES + self.row_len(self.top_cell_row)
        }
    }

    fn vertex(&self, x: u64, y: u64) -> u32 {
        (self.row_start(y) + x) as u32
    }

    fn vertex_count(&self) -> u64 {
        self.row_start(self.top_cell_row + 1) + self.row_len(self.top_cell_row + 1)
    }
}

/// Writes a binary little-endian indexed PLY mesh of exactly `triangles` triangles of the
/// L grid (2,500 cells per row, spacing 0.01, `z = 0.1 sin(0.1 x) cos(0.1 y)`, two triangles
/// per cell with alternating diagonals, a last incomplete row when needed) and returns its
/// path. The file is streamed through a buffered writer.
///
/// Only the vertices the triangles reach are written. An odd `triangles` ends with half a
/// cell: its first triangle.
///
/// # Errors
/// [`EngineError::Config`] for zero triangles or more than `2^31` vertices;
/// [`EngineError::File`] when the file cannot be written.
pub fn workload_l_mesh(dir: &Path, triangles: u64) -> Result<PathBuf, EngineError> {
    if triangles == 0 {
        return Err(EngineError::Config(
            "workload L needs at least one triangle".into(),
        ));
    }
    let dir = prepare_dir(dir)?;
    let path = dir.join(format!("l_mesh_{triangles}.ply"));
    let cells = triangles.div_ceil(2);
    let layout = Layout::new(cells);
    let vertices = layout.vertex_count();
    if vertices >= 1 << 31 {
        return Err(EngineError::Config(format!(
            "{triangles} triangles need {vertices} vertices; PLY indices are signed 32-bit"
        )));
    }
    stream(&path, |out| {
        write!(
            out,
            "ply\nformat binary_little_endian 1.0\ncomment pointcloud-kernel workload L\n\
             element vertex {vertices}\nproperty float x\nproperty float y\nproperty float z\n\
             element face {triangles}\nproperty list uchar int vertex_indices\nend_header\n"
        )?;
        for y in 0..=layout.top_cell_row + 1 {
            for x in 0..layout.row_len(y) {
                let (wx, wy) = (x as f64 * STEP, y as f64 * STEP);
                let record = [wx as f32, wy as f32, surface_z(wx, wy)];
                for c in record {
                    out.write_all(&c.to_le_bytes())?;
                }
            }
        }
        let mut written = 0u64;
        for cell in 0..cells {
            let (cx, cy) = (cell % WIDTH, cell / WIDTH);
            let v00 = layout.vertex(cx, cy);
            let v10 = layout.vertex(cx + 1, cy);
            let v01 = layout.vertex(cx, cy + 1);
            let v11 = layout.vertex(cx + 1, cy + 1);
            let tris: [[u32; 3]; 2] = if (cx + cy) % 2 == 0 {
                [[v00, v10, v11], [v00, v11, v01]]
            } else {
                [[v00, v10, v01], [v10, v11, v01]]
            };
            for tri in tris {
                if written == triangles {
                    break;
                }
                out.write_all(&[3])?;
                for v in tri {
                    out.write_all(&v.to_le_bytes())?;
                }
                written += 1;
            }
        }
        Ok(())
    })?;
    Ok(path)
}

/// Writes a binary little-endian PLY of `points` points of the L grid (centres of the first
/// cells in row-major order, `+Z` normals, colours `(i mod 251, floor(i / 251) mod 241, 127)`)
/// and returns its path. The file is streamed through a buffered writer, so 50 million points
/// never sit in memory.
///
/// # Errors
/// [`EngineError::Config`] for zero points; [`EngineError::File`] when the file cannot be
/// written.
pub fn workload_l_points(dir: &Path, points: u64) -> Result<PathBuf, EngineError> {
    if points == 0 {
        return Err(EngineError::Config(
            "workload L needs at least one point".into(),
        ));
    }
    let dir = prepare_dir(dir)?;
    let path = dir.join(format!("l_points_{points}.ply"));
    stream(&path, |out| {
        write!(
            out,
            "ply\nformat binary_little_endian 1.0\ncomment pointcloud-kernel workload L\n\
             element vertex {points}\nproperty float x\nproperty float y\nproperty float z\n\
             property float nx\nproperty float ny\nproperty float nz\n\
             property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )?;
        let mut record = [0u8; 27];
        record[20..24].copy_from_slice(&1.0f32.to_le_bytes());
        for i in 0..points {
            let (wx, wy) = ((i % WIDTH) as f64 + 0.5, (i / WIDTH) as f64 + 0.5);
            let (wx, wy) = (wx * STEP, wy * STEP);
            record[0..4].copy_from_slice(&(wx as f32).to_le_bytes());
            record[4..8].copy_from_slice(&(wy as f32).to_le_bytes());
            record[8..12].copy_from_slice(&surface_z(wx, wy).to_le_bytes());
            record[24] = (i % 251) as u8;
            record[25] = ((i / 251) % 241) as u8;
            record[26] = 127;
            out.write_all(&record)?;
        }
        Ok(())
    })?;
    Ok(path)
}
