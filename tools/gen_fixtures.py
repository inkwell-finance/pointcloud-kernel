#!/usr/bin/env python3
"""Deterministic 3D fixture generator: an independent oracle for the Rust importers.

Standard library only. Every format is written from its public specification and
shares no code with the Rust parsers. See tools/README.md.
"""
import argparse
import base64  # noqa: F401  (part of the sanctioned toolbox; kept for data-URI experiments)
import json
import math
import struct
import sys
import zlib
from pathlib import Path

TAU = 2.0 * math.pi


def f32(v):
    """Round a Python float to the nearest float32 value."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def g9(v):
    """Shortest-enough text for a float32 that parses back exactly."""
    return "%.9g" % v


def byte_of(v):
    """Deterministic 0..255 from a unit-range float (floor(v*255 + 0.5))."""
    return max(0, min(255, int(math.floor(v * 255.0 + 0.5))))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def normalize(v):
    n = math.sqrt(dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n)


def f3(v):
    return tuple(f32(c) for c in v)


class Lcg:
    """32-bit LCG (Numerical Recipes constants)."""

    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFF

    def unit(self):
        self.s = (self.s * 1664525 + 1013904223) & 0xFFFFFFFF
        return (self.s >> 8) / float(1 << 24)


# ---------------------------------------------------------------- shapes
def make_cube():
    pos = [(x - 0.5, y - 0.5, z - 0.5) for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)]
    # index = x + 2y + 4z; quads are CCW seen from outside
    faces = [[1, 3, 7, 5], [0, 4, 6, 2], [2, 6, 7, 3], [0, 1, 5, 4], [4, 5, 7, 6], [0, 2, 3, 1]]
    fnormals = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    colors = [[byte_of(p[0] + 0.5), byte_of(p[1] + 0.5), byte_of(p[2] + 0.5), 255] for p in pos]
    smooth = [f3(normalize(p)) for p in pos]
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    return {"pos": pos, "faces": faces, "fnormals": fnormals, "colors": colors,
            "smooth": smooth, "uvs": uvs}


def fan(faces):
    out = []
    for f in faces:
        for i in range(1, len(f) - 1):
            out.append((f[0], f[i], f[i + 1]))
    return out


def make_sphere(segments=16, rings=8):
    pos = [(0.0, 1.0, 0.0)]
    for r in range(1, rings):
        th = math.pi * r / rings
        for s in range(segments):
            ph = TAU * s / segments
            pos.append((math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)))
    pos.append((0.0, -1.0, 0.0))
    pos = [f3(p) for p in pos]
    bottom = len(pos) - 1

    def ring(r, s):
        return 1 + (r - 1) * segments + (s % segments)

    tris = []
    for s in range(segments):
        tris.append((0, ring(1, s + 1), ring(1, s)))
        tris.append((bottom, ring(rings - 1, s), ring(rings - 1, s + 1)))
    for r in range(1, rings - 1):
        for s in range(segments):
            a, b, c, d = ring(r, s), ring(r, s + 1), ring(r + 1, s + 1), ring(r + 1, s)
            tris.append((a, b, c))
            tris.append((a, c, d))
    fixed = []
    for t in tris:  # force outward winding
        p0, p1, p2 = pos[t[0]], pos[t[1]], pos[t[2]]
        n = cross(sub(p1, p0), sub(p2, p0))
        c = ((p0[0] + p1[0] + p2[0]), (p0[1] + p1[1] + p2[1]), (p0[2] + p1[2] + p2[2]))
        fixed.append(t if dot(n, c) > 0 else (t[0], t[2], t[1]))
    nrm = [f3(normalize(p)) for p in pos]
    return {"pos": pos, "nrm": nrm, "tris": fixed}


def make_cloud(n=1000, radius=2.0):
    rng = Lcg(12345)
    pos, nrm, col = [], [], []
    for _ in range(n):
        z = 2.0 * rng.unit() - 1.0
        ph = TAU * rng.unit()
        r = math.sqrt(max(0.0, 1.0 - z * z))
        d = (r * math.cos(ph), r * math.sin(ph), z)
        p = f3((d[0] * radius, d[1] * radius, d[2] * radius))
        pos.append(p)
        nrm.append(f3(normalize(p)))
        col.append([byte_of(p[i] / (2 * radius) + 0.5) for i in range(3)] + [255])
    return {"pos": pos, "nrm": nrm, "col": col}


# ---------------------------------------------------------------- manifest
MANIFEST = []


def record(name, fmt, kind, world, *, vc, tc, pc, normals, colors, fc, notes, **extra):
    mn = [min(p[i] for p in world) for i in range(3)]
    mx = [max(p[i] for p in world) for i in range(3)]
    e = {
        "name": name, "format": fmt, "kind": kind,
        "vertex_count": vc, "triangle_count": tc, "point_count": pc,
        "bounds_min": mn, "bounds_max": mx,
        "has_normals": normals, "has_colors": colors,
        "first_position": list(world[0]), "first_color": fc,
        "position_sum": [math.fsum(p[i] for p in world) for i in range(3)],
        "notes": notes,
    }
    e.update(extra)
    MANIFEST.append(e)


class Out:
    def __init__(self, root):
        self.root = root

    def text(self, name, s):
        (self.root / name).write_bytes(s.encode("utf-8"))
        print("wrote", name)

    def blob(self, name, b):
        (self.root / name).write_bytes(bytes(b))
        print("wrote", name)


# ---------------------------------------------------------------- OBJ / STL / PLY / OFF / XYZ
def write_obj(o, cube, sphere):
    pos = cube["pos"]
    L = ["# cube.obj generated by gen_fixtures.py", "mtllib cube.mtl"]
    L += ["v %s %s %s" % tuple(g9(c) for c in p) for p in pos]
    L += ["vt %s %s" % (g9(u), g9(v)) for u, v in cube["uvs"]]
    L += ["vn %d %d %d" % n for n in cube["fnormals"]]
    L.append("usemtl red")
    for fi, f in enumerate(cube["faces"]):
        L.append("f " + " ".join("%d/%d/%d" % (vi + 1, k + 1, fi + 1) for k, vi in enumerate(f)))
    o.text("cube.obj", "\n".join(L) + "\n")
    o.text("cube.mtl", "newmtl red\nKd 0.8 0.2 0.1\nKa 0 0 0\nKs 0 0 0\n")
    record("cube.obj", "obj", "mesh", pos, vc=8, tc=12, pc=0, normals=True, colors=False, fc=None,
           notes="6 quads, v/vt/vn, mtllib cube.mtl (Kd 0.8 0.2 0.1); no per-vertex colors; 4 vt, 6 vn")

    tris = fan(cube["faces"])
    L = ["# cube_neg.obj: negative relative indices"]
    L += ["v %s %s %s" % tuple(g9(c) for c in p) for p in pos]
    L += ["vn %d %d %d" % n for n in cube["fnormals"]]
    nv, nn = len(pos), len(cube["fnormals"])
    for ti, t in enumerate(tris):
        fi = ti // 2  # two triangles per quad
        L.append("f " + " ".join("%d//%d" % (vi - nv, fi - nn) for vi in t))
    o.text("cube_neg.obj", "\n".join(L) + "\n")
    record("cube_neg.obj", "obj", "mesh", pos, vc=8, tc=12, pc=0, normals=True, colors=False, fc=None,
           notes="12 triangles, negative relative indices, v//vn syntax, 6 vn")

    sp = sphere["pos"]
    L = ["# sphere.obj"]
    L += ["v %s %s %s" % tuple(g9(c) for c in p) for p in sp]
    L += ["vn %s %s %s" % tuple(g9(c) for c in p) for p in sphere["nrm"]]
    L += ["f " + " ".join("%d//%d" % (i + 1, i + 1) for i in t) for t in sphere["tris"]]
    o.text("sphere.obj", "\n".join(L) + "\n")
    record("sphere.obj", "obj", "mesh", sp, vc=len(sp), tc=len(sphere["tris"]), pc=0, normals=True,
           colors=False, fc=None, notes="UV sphere r=1, 16 segments x 8 rings, per-vertex vn, v//vn")


def tri_normal(a, b, c):
    n = cross(sub(b, a), sub(c, a))
    return f3(normalize(n))


def write_stl(o, cube):
    pos = cube["pos"]
    tris = fan(cube["faces"])
    world = [pos[i] for t in tris for i in t]
    L = ["solid cube"]
    for t in tris:
        n = tri_normal(pos[t[0]], pos[t[1]], pos[t[2]])
        L.append("  facet normal %s %s %s" % tuple(g9(c) for c in n))
        L.append("    outer loop")
        for i in t:
            L.append("      vertex %s %s %s" % tuple(g9(c) for c in pos[i]))
        L.append("    endloop")
        L.append("  endfacet")
    L.append("endsolid cube")
    o.text("cube_ascii.stl", "\n".join(L) + "\n")
    common = dict(vc=36, tc=12, pc=0, normals=True, colors=False, fc=None)
    record("cube_ascii.stl", "stl", "mesh", world, notes="ASCII STL, 12 facets, vertex_count = 3 per triangle", **common)

    def binary(header):
        b = bytearray(header.ljust(80, b" ")[:80])
        b += struct.pack("<I", len(tris))
        for t in tris:
            n = tri_normal(pos[t[0]], pos[t[1]], pos[t[2]])
            b += struct.pack("<3f", *n)
            for i in t:
                b += struct.pack("<3f", *pos[i])
            b += struct.pack("<H", 0)
        return b

    o.blob("cube_binary.stl", binary(b"binary stl generated by gen_fixtures.py"))
    record("cube_binary.stl", "stl", "mesh", world, notes="binary STL, 50-byte records, 12 triangles", **common)
    o.blob("cube_binary_solid.stl", binary(b"solid cube but actually binary"))
    record("cube_binary_solid.stl", "stl", "mesh", world,
           notes="binary STL whose 80-byte header begins with 'solid' (size check must disambiguate)", **common)


def write_ply(o, cube, sphere, cloud):
    pos, col = cube["pos"], cube["colors"]
    H = ["ply", "format ascii 1.0", "comment cube", "element vertex 8",
         "property float x", "property float y", "property float z",
         "property uchar red", "property uchar green", "property uchar blue",
         "element face 6", "property list uchar int vertex_indices", "end_header"]
    L = H + ["%s %s %s %d %d %d" % (g9(p[0]), g9(p[1]), g9(p[2]), c[0], c[1], c[2]) for p, c in zip(pos, col)]
    L += ["4 " + " ".join(str(i) for i in f) for f in cube["faces"]]
    o.text("cube_ascii.ply", "\n".join(L) + "\n")
    record("cube_ascii.ply", "ply", "mesh", pos, vc=8, tc=12, pc=0, normals=False, colors=True,
           fc=col[0], notes="ASCII PLY, 6 quads, uchar rgb, list uchar int")

    sp, sn, st = sphere["pos"], sphere["nrm"], sphere["tris"]
    h = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
         "property float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
         "element face %d\nproperty list uchar uint vertex_indices\nend_header\n" % (len(sp), len(st)))
    b = bytearray(h.encode("ascii"))
    for p, n in zip(sp, sn):
        b += struct.pack("<6f", *p, *n)
    for t in st:
        b += struct.pack("<B3I", 3, *t)
    o.blob("sphere_le.ply", b)
    record("sphere_le.ply", "ply", "mesh", sp, vc=len(sp), tc=len(st), pc=0, normals=True, colors=False, fc=None,
           notes="binary_little_endian, float nx ny nz, list uchar uint faces")

    cp, cn, cc = cloud["pos"], cloud["nrm"], cloud["col"]
    h = ("ply\nformat binary_big_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
         "property float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
         "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
         "end_header\n" % len(cp))
    b = bytearray(h.encode("ascii"))
    for p, n, c in zip(cp, cn, cc):
        b += struct.pack(">6f4B", *p, *n, *c)
    o.blob("cloud_be.ply", b)
    record("cloud_be.ply", "ply", "points", cp, vc=0, tc=0, pc=len(cp), normals=True, colors=True, fc=cc[0],
           notes="binary_big_endian, no faces, normals, uchar rgba (alpha 255)")

    h = ("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
         "property float red\nproperty float green\nproperty float blue\nend_header\n" % len(cp))
    L = [h.rstrip("\n")]
    for p, c in zip(cp, cc):
        L.append("%s %s %s %s %s %s" % (g9(p[0]), g9(p[1]), g9(p[2]),
                                        g9(f32(c[0] / 255.0)), g9(f32(c[1] / 255.0)), g9(f32(c[2] / 255.0))))
    o.text("cloud_float_color.ply", "\n".join(L) + "\n")
    record("cloud_float_color.ply", "ply", "points", cp, vc=0, tc=0, pc=len(cp), normals=False, colors=True,
           fc=cc[0], notes="ASCII, float red/green/blue in [0,1] = byte/255; first_color is the byte value")


def write_off_xyz(o, cube, cloud):
    pos, col = cube["pos"], cube["colors"]
    L = ["OFF", "8 6 0"] + ["%s %s %s" % tuple(g9(c) for c in p) for p in pos]
    L += ["4 " + " ".join(str(i) for i in f) for f in cube["faces"]]
    o.text("cube.off", "\n".join(L) + "\n")
    record("cube.off", "off", "mesh", pos, vc=8, tc=12, pc=0, normals=False, colors=False, fc=None,
           notes="OFF, 6 quads")
    L = ["COFF", "8 6 0"] + ["%s %s %s %d %d %d %d" % (g9(p[0]), g9(p[1]), g9(p[2]), *c) for p, c in zip(pos, col)]
    L += ["4 " + " ".join(str(i) for i in f) for f in cube["faces"]]
    o.text("cube.coff", "\n".join(L) + "\n")
    record("cube.coff", "off", "mesh", pos, vc=8, tc=12, pc=0, normals=False, colors=True, fc=col[0],
           notes="COFF, per-vertex RGBA 0-255, 6 quads")

    cp, cn, cc = cloud["pos"], cloud["nrm"], cloud["col"]
    L = ["# cloud.xyz generated by gen_fixtures.py", "# columns: x y z r g b"]
    L += ["%s %s %s %d %d %d" % (g9(p[0]), g9(p[1]), g9(p[2]), c[0], c[1], c[2]) for p, c in zip(cp, cc)]
    o.text("cloud.xyz", "\n".join(L) + "\n")
    record("cloud.xyz", "xyz", "points", cp, vc=0, tc=0, pc=len(cp), normals=False, colors=True, fc=cc[0],
           notes="whitespace separated x y z r g b, two '#' comment lines")
    L = ["x,y,z,nx,ny,nz"]
    L += ["%s,%s,%s,%s,%s,%s" % tuple(g9(c) for c in (*p, *n)) for p, n in zip(cp, cn)]
    o.text("cloud.csv", "\n".join(L) + "\n")
    record("cloud.csv", "xyz", "points", cp, vc=0, tc=0, pc=len(cp), normals=True, colors=False, fc=None,
           notes="comma separated x,y,z,nx,ny,nz with one header line")


# ---------------------------------------------------------------- glTF / GLB
class GltfBuf:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, blob, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        v = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(blob)}
        if target is not None:
            v["target"] = target
        self.data += blob
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, view, ctype, count, typ, **kw):
        a = {"bufferView": view, "byteOffset": 0, "componentType": ctype, "count": count, "type": typ}
        a.update(kw)
        self.accessors.append(a)
        return len(self.accessors) - 1

    def finish(self):
        while len(self.data) % 4:
            self.data.append(0)
        return bytes(self.data)


def gltf_prim(buf, pos, nrm=None, col=None, uv=None, tris=None, material=None, mode=None):
    attrs = {}
    flat = [c for p in pos for c in p]
    mn = [min(p[i] for p in pos) for i in range(3)]
    mx = [max(p[i] for p in pos) for i in range(3)]
    v = buf.view(struct.pack("<%df" % len(flat), *flat), 34962)
    attrs["POSITION"] = buf.accessor(v, 5126, len(pos), "VEC3", min=mn, max=mx)
    if nrm is not None:
        fl = [c for p in nrm for c in p]
        v = buf.view(struct.pack("<%df" % len(fl), *fl), 34962)
        attrs["NORMAL"] = buf.accessor(v, 5126, len(nrm), "VEC3")
    if uv is not None:
        fl = [c for p in uv for c in p]
        v = buf.view(struct.pack("<%df" % len(fl), *fl), 34962)
        attrs["TEXCOORD_0"] = buf.accessor(v, 5126, len(uv), "VEC2")
    if col is not None:
        fl = [c for p in col for c in p]
        v = buf.view(struct.pack("<%dB" % len(fl), *fl), 34962)
        attrs["COLOR_0"] = buf.accessor(v, 5121, len(col), "VEC4", normalized=True)
    prim = {"attributes": attrs}
    if tris is not None:
        fl = [i for t in tris for i in t]
        v = buf.view(struct.pack("<%dH" % len(fl), *fl), 34963)
        prim["indices"] = buf.accessor(v, 5123, len(fl), "SCALAR")
    if material is not None:
        prim["material"] = material
    if mode is not None:
        prim["mode"] = mode
    return prim


def xform(pts, s, t):
    return [(p[0] * s + t[0], p[1] * s + t[1], p[2] * s + t[2]) for p in pts]


def write_gltf(o, cube):
    pos, tris = cube["pos"], fan(cube["faces"])
    buf = GltfBuf()
    prim = gltf_prim(buf, pos, nrm=cube["smooth"], col=cube["colors"], tris=tris)
    data = buf.finish()
    doc = {
        "asset": {"version": "2.0", "generator": "gen_fixtures.py"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"translation": [10.0, 0.0, 0.0], "children": [1]}, {"scale": [2.0, 2.0, 2.0], "mesh": 0}],
        "meshes": [{"primitives": [prim]}],
        "accessors": buf.accessors, "bufferViews": buf.views,
        "buffers": [{"uri": "cube.bin", "byteLength": len(data)}],
    }
    o.blob("cube.bin", data)
    o.text("cube.gltf", json.dumps(doc, indent=1) + "\n")
    world = xform(pos, 2.0, (10.0, 0.0, 0.0))
    record("cube.gltf", "gltf", "scene", world, vc=8, tc=12, pc=0, normals=True, colors=True,
           fc=cube["colors"][0], notes="root node translate (10,0,0), child node scale 2 holding the mesh; "
           "indexed TRIANGLES uint16, COLOR_0 normalized ubyte vec4; external cube.bin")


def png_rgb(w, h, pixels):
    def chunk(tag, body):
        c = struct.pack(">I", len(body)) + tag + body
        return c + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw += bytes(pixels[y * w + x])
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def write_glb(o, cube, sphere, cloud):
    buf = GltfBuf()
    t_sphere, t_cube, t_pts = (0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (-6.0, 0.0, 0.0)
    p0 = gltf_prim(buf, sphere["pos"], nrm=sphere["nrm"], tris=sphere["tris"], material=0)
    cube_tris = fan(cube["faces"])
    uv = [(float(i & 1), float((i >> 1) & 1)) for i in range(8)]
    p1 = gltf_prim(buf, cube["pos"], nrm=cube["smooth"], uv=uv, tris=cube_tris, material=1)
    pp, pc_ = cloud["pos"][:100], cloud["col"][:100]
    p2 = gltf_prim(buf, pp, col=pc_, mode=0)
    px = [[(255, 255, 255), (30, 30, 30)][(x + y) & 1] if (x + y) % 3 else (200, 40, 40)
          for y in range(4) for x in range(4)]
    png = png_rgb(4, 4, px)
    img_view = buf.view(png)
    data = buf.finish()
    doc = {
        "asset": {"version": "2.0", "generator": "gen_fixtures.py"},
        "scene": 0, "scenes": [{"nodes": [0, 1, 2]}],
        "nodes": [{"name": "sphere", "mesh": 0, "translation": list(t_sphere)},
                  {"name": "cube", "mesh": 1, "translation": list(t_cube)},
                  {"name": "points", "mesh": 2, "translation": list(t_pts)}],
        "meshes": [{"primitives": [p0]}, {"primitives": [p1]}, {"primitives": [p2]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.4, 0.8, 1.0]}},
                      {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": img_view, "mimeType": "image/png"}],
        "accessors": buf.accessors, "bufferViews": buf.views,
        "buffers": [{"byteLength": len(data)}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    bn = data + b"\x00" * (-len(data) % 4)
    total = 12 + 8 + len(js) + 8 + len(bn)
    glb = (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
           + struct.pack("<II", len(bn), 0x004E4942) + bn)
    o.blob("scene.glb", glb)
    world = (xform(sphere["pos"], 1.0, t_sphere) + xform(cube["pos"], 1.0, t_cube) + xform(pp, 1.0, t_pts))
    nv = len(sphere["pos"]) + 8
    record("scene.glb", "gltf", "scene", world, vc=nv, tc=len(sphere["tris"]) + 12, pc=100,
           normals=True, colors=True, fc=None,
           notes="GLB; nodes: sphere (baseColorFactor 0.2 0.4 0.8 1) at origin, cube (4x4 PNG base-color texture, "
           "TEXCOORD_0) translated (4,0,0), POINTS node (first 100 cloud points, COLOR_0) translated (-6,0,0); "
           "vertex_count counts triangle-mesh vertices only; first_color null (first vertex is the uncolored "
           "sphere pole); position_sum covers mesh vertices and points",
           mesh_count=3, node_count=3, texture_size=4)


# ---------------------------------------------------------------- LAS
def write_las(o, cloud):
    scale = 0.001
    off = (500000.0, 4100000.0, 100.0)
    cp, cc = cloud["pos"], cloud["col"]
    ints = [tuple(int(math.floor((p[i] + off[i] - off[i]) / scale + 0.5)) for i in range(3)) for p in cp]
    world = [tuple(q[i] * scale + off[i] for i in range(3)) for q in ints]
    mn = [min(w[i] for w in world) for i in range(3)]
    mx = [max(w[i] for w in world) for i in range(3)]
    n = len(cp)
    mm = (mx[0], mn[0], mx[1], mn[1], mx[2], mn[2])
    sysid = b"gen_fixtures".ljust(32, b"\x00")
    soft = b"pointcloud-kernel tools".ljust(32, b"\x00")

    fmt12 = "<4sHHIHH8sBB32s32sHHHIIBHI5I3d3d6d"
    assert struct.calcsize(fmt12) == 227
    h = struct.pack(fmt12, b"LASF", 0, 0, 0, 0, 0, b"\x00" * 8, 1, 2, sysid, soft, 1, 2024, 227, 227, 0,
                    2, 26, n, n, 0, 0, 0, 0, *([scale] * 3), *off, *mm)
    b = bytearray(h)
    for q, c in zip(ints, cc):
        b += struct.pack("<iiiHBBbBHHHH", q[0], q[1], q[2], 0, 0x09, 0, 0, 0, 0,
                         c[0] * 257, c[1] * 257, c[2] * 257)
    o.blob("cloud_12.las", b)
    common = dict(vc=0, tc=0, pc=n, normals=False, colors=True, fc=cc[0])
    record("cloud_12.las", "las", "points", world, notes="LAS 1.2, PDRF 2 (26 bytes), scale 0.001, offset "
           "(500000,4100000,100); 16-bit rgb = byte*257; bounds/sum use the quantized stored coordinates",
           **common)

    fmt14 = fmt12 + "QQIQ15Q"
    assert struct.calcsize(fmt14) == 375
    h = struct.pack(fmt14, b"LASF", 0, 16, 0, 0, 0, b"\x00" * 8, 1, 4, sysid, soft, 1, 2024, 375, 375, 0,
                    7, 36, 0, 0, 0, 0, 0, 0, *([scale] * 3), *off, *mm,
                    0, 0, 0, n, n, *([0] * 14))
    b = bytearray(h)
    for i, (q, c) in enumerate(zip(ints, cc)):
        b += struct.pack("<iiiHBBBBhHdHHH", q[0], q[1], q[2], 0, 0x11, 0, 0, 0, 0, 0, float(i),
                         c[0] * 257, c[1] * 257, c[2] * 257)
    o.blob("cloud_14.las", b)
    record("cloud_14.las", "las", "points", world, notes="LAS 1.4, PDRF 7 (36 bytes), 375-byte header, 64-bit "
           "point count = N; legacy 32-bit count and legacy by-return fields are 0 as the spec requires for "
           "PDRF 6-10; global encoding WKT bit set, no CRS VLR; same content as cloud_12.las", **common)


# ---------------------------------------------------------------- PCD
def write_pcd(o, cloud):
    cp, cn, cc = cloud["pos"], cloud["nrm"], cloud["col"]
    n = len(cp)
    hdr = ("# .PCD v.7 - Point Cloud Data file format\nVERSION .7\nFIELDS %s\nSIZE %s\nTYPE %s\nCOUNT %s\n"
           "WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA %s\n")
    L = [hdr % ("x y z rgb", "4 4 4 4", "F F F F", "1 1 1 1", n, n, "ascii")]
    L[0] = L[0].rstrip("\n")
    for p, c in zip(cp, cc):
        packed = (c[0] << 16) | (c[1] << 8) | c[2]
        fv = struct.unpack("<f", struct.pack("<I", packed))[0]
        L.append("%s %s %s %s" % (g9(p[0]), g9(p[1]), g9(p[2]), g9(fv)))
    o.text("cloud_ascii.pcd", "\n".join(L) + "\n")
    record("cloud_ascii.pcd", "pcd", "points", cp, vc=0, tc=0, pc=n, normals=False, colors=True, fc=cc[0],
           notes="FIELDS x y z rgb; rgb is the uint32 0x00RRGGBB bit pattern reinterpreted as float32 "
           "(values are tiny denormals), written as ASCII floats")
    h = hdr % ("x y z normal_x normal_y normal_z", "4 4 4 4 4 4", "F F F F F F", "1 1 1 1 1 1", n, n, "binary")
    b = bytearray(h.encode("ascii"))
    for p, nn in zip(cp, cn):
        b += struct.pack("<6f", *p, *nn)
    o.blob("cloud_binary.pcd", b)
    record("cloud_binary.pcd", "pcd", "points", cp, vc=0, tc=0, pc=n, normals=True, colors=False, fc=None,
           notes="DATA binary, FIELDS x y z normal_x normal_y normal_z, little endian float32")


def main():
    default = Path(__file__).resolve().parent.parent / "assets" / "fixtures"
    ap = argparse.ArgumentParser(description="Generate deterministic 3D fixture files and manifest.json")
    ap.add_argument("--out", type=Path, default=default, help="output directory (default: %(default)s)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    o = Out(args.out)
    cube, sphere, cloud = make_cube(), make_sphere(), make_cloud()
    write_obj(o, cube, sphere)
    write_stl(o, cube)
    write_ply(o, cube, sphere, cloud)
    write_off_xyz(o, cube, cloud)
    write_gltf(o, cube)
    write_glb(o, cube, sphere, cloud)
    write_las(o, cloud)
    write_pcd(o, cloud)
    o.text("manifest.json", json.dumps({"version": 1, "files": MANIFEST}, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print("error: %s" % exc, file=sys.stderr)
        sys.exit(1)
