# tools

## gen_fixtures.py

Writes small deterministic 3D test files (OBJ, STL, PLY, OFF/COFF, XYZ/CSV, glTF/GLB, LAS 1.2/1.4, PCD)
plus `manifest.json` into `assets/fixtures/`. It is an independent oracle for the Rust importers: Python 3.11
standard library only, each format written from its public specification, no shared code with the parsers.
No `random` module is used; pseudo-random values come from a fixed-seed 32-bit LCG, so output is byte-stable.

Run from the repo root:

```
python tools/gen_fixtures.py [--out DIR]
```

Default output is `<repo>/assets/fixtures`. One line is printed per file; any error exits non-zero.

## manifest.json

`{ "version": 1, "files": [ ... ] }`, one entry per fixture (not for `cube.mtl` / `cube.bin`):

| field | meaning |
|---|---|
| `name` | file name |
| `format` | `obj stl ply off xyz gltf las pcd` (`.csv` is `xyz`, `.coff` is `off`, `.glb` is `gltf`) |
| `kind` | `mesh`, `points`, or `scene` |
| `vertex_count` | mesh vertices as stored (STL: 3 per triangle; 0 for pure point clouds; for `scene.glb` only triangle-mesh vertices) |
| `triangle_count` | triangles after fan triangulation of polygons |
| `point_count` | number of points (point clouds; POINTS primitives) |
| `bounds_min`, `bounds_max` | world-space AABB after node transforms (LAS: absolute, quantized, including the offset) |
| `has_normals`, `has_colors` | whether per-vertex/point normals / colors are present |
| `first_position` | world position of the first vertex or point |
| `first_color` | RGBA 0-255 of the first vertex or point, or `null` |
| `position_sum` | sum of all stored coordinates (world space) as 3 floats; compare with a tolerance |
| `notes` | free-text description of the content |

`scene.glb` additionally has `mesh_count`, `node_count`, `texture_size`.
