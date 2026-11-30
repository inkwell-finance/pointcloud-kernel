#!/usr/bin/env python3
"""Independent import/export pack ("F pack") generator for pointcloud-kernel.

Pure standard library; imports and calls nothing from this repository and reads no file an
importer wrote. Every format is written from its public specification and then re-read by a
small decoder in this same script; the decoded result must equal the in-memory truth, which is
also what `manifest.json` records (the truth is captured BEFORE serialisation).

Usage:
    python tools/gen_f_pack.py --out assets/f_pack
    python tools/gen_f_pack.py --holdout-seed 20261123 --out assets/f_pack_holdout_20261123

Holdout recipe (deterministic SplitMix64 from the seed, draws in this exact order):
  1. Fisher-Yates shuffle (i = n-1 .. 1, j = next() % (i+1)) of the 5 mesh vertices,
  2. of the 9 points, 3. of the 3 STL triangles,
  4. axis permutation index = next() % 6 over itertools.permutations(range(3)),
  5. sign mask = next() % 8 (bit k set -> axis k negated); if det(M) = -1 axis 0's sign flips,
     so M is a proper rotation:  M(v)[i] = sign[i] * v[perm[i]],
  6. RGB channel permutation index = next() % 6 (out[i] = in[chan[i]]).
Geometry local coordinates are M(p); node translations become M(t); the parent (root) node gets
+(3, 5, 7); colours, texture texels, the base colour factor and Kd have their channels permuted.
All truth is recomputed from those transformed definitions.
"""
import argparse
import base64
import itertools
import json
import math
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path

MASK64 = (1 << 64) - 1
TOL = 1e-5
LAS_UNIT = 0.001
LAS_ORIGIN = (600000.0, 5200000.0, 100.0)
BASE_MESH = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0), (0, 0, 3)]
UV = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75), (0.75, 0.25)]
TEX_BASE = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]  # row-major, top row first
PARENT_T = (3.0, -2.0, 5.0)
CHILD_B_T = (4.0, 0.0, 0.0)
ALPHA = 200  # alpha written by every RGBA variant


class GenError(Exception):
    """Self-check or generation failure."""


# ------------------------------------------------------------------ numeric helpers
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul3(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit3(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


def s2l(c8):
    v = c8 / 255.0
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def l2s8(x):
    x = min(max(x, 0.0), 1.0)
    v = x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
    return int(math.floor(v * 255.0 + 0.5))


def fan(poly):
    return [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]


def lst(v):
    return [float(c) for c in v]


def g9(x):
    return "%.9g" % x


def perm_parity(p):
    inv = sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
    return -1 if inv % 2 else 1


class SplitMix64:
    def __init__(self, seed):
        self.s = seed & MASK64

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def below(self, n):
        return self.next() % n

    def shuffle(self, items):
        items = list(items)
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]
        return items


# ------------------------------------------------------------------ the in-memory truth model
class Model:
    """All payload data after the (optional) holdout transform, in file storage order."""

    def __init__(self, seed):
        self.seed = seed
        perms = list(itertools.permutations(range(3)))
        if seed is None:
            mesh_order, pt_order, tri_order = list(range(5)), list(range(9)), [0, 1, 2]
            perm, signs, chan, shift = (0, 1, 2), [1, 1, 1], (0, 1, 2), (0.0, 0.0, 0.0)
        else:
            r = SplitMix64(seed)
            mesh_order = r.shuffle(range(5))
            pt_order = r.shuffle(range(9))
            tri_order = r.shuffle(range(3))
            perm = perms[r.below(6)]
            mask = r.below(8)
            signs = [-1 if (mask >> k) & 1 else 1 for k in range(3)]
            if perm_parity(perm) * signs[0] * signs[1] * signs[2] < 0:
                signs[0] = -signs[0]
            chan = perms[r.below(6)]
            shift = (3.0, 5.0, 7.0)
        self.perm, self.signs, self.chan, self.shift = perm, signs, chan, shift
        self.tri_order = tri_order
        self.mesh_order, self.pt_order = mesh_order, pt_order

        def mat(v):
            return tuple(float(signs[i] * v[perm[i]]) for i in range(3))

        def chn(v):
            return tuple(v[chan[i]] for i in range(3))

        self.mat, self.chn = mat, chn
        new = {o: k for k, o in enumerate(mesh_order)}
        self.mesh_pos = [mat(BASE_MESH[o]) for o in mesh_order]
        self.quad = [new[i] for i in (0, 1, 2, 3)]
        self.tri = [new[i] for i in (0, 1, 4)]
        self.mesh_col = [list(chn((13 * o, 255 - 17 * o, 19 * o))) for o in mesh_order]
        self.mesh_nrm = [
            tuple(f32(c) for c in mat(unit3(sub3(BASE_MESH[o], (0.7, 0.4, 0.9))))) for o in mesh_order
        ]
        self.mesh_uv = [UV[o] for o in mesh_order]
        corners = sorted(
            (x, y, z) for x in (-2.0, 2.0) for y in (-1.0, 1.0) for z in (1.0, 4.0)
        ) + [(0.0, 0.0, 0.0)]
        base_pts = sorted(corners)  # lexicographic enumeration of all nine points
        self.pts = [mat(base_pts[o]) for o in pt_order]
        self.pt_col = [list(chn((13 * o, 255 - 17 * o, 19 * o))) for o in pt_order]
        self.pt_nrm = [tuple(f32(c) for c in mat((0.0, 0.0, 1.0))) for _ in pt_order]
        self.tex = [list(chn(p)) for p in TEX_BASE]
        self.factor = list(chn((0.5, 1.0, 1.0))) + [1.0]
        self.kd = chn((0.8, 0.2, 0.1))
        # scene hierarchy (translation, uniform scale); parent first
        self.nodes = [
            {"name": "parent", "parent": None, "t": add3(mat(PARENT_T), shift), "s": 1.0, "mesh": False},
            {"name": "childA", "parent": 0, "t": mat((0.0, 0.0, 0.0)), "s": 1.0, "mesh": True},
            {"name": "childB", "parent": 0, "t": mat(CHILD_B_T), "s": 2.0, "mesh": True},
        ]
        self.root_t = shift  # single-node files: the root node translation

    def holdout_info(self):
        if self.seed is None:
            return None
        m = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            m[i][self.perm[i]] = float(self.signs[i])
        return {
            "seed": self.seed, "axis_permutation": list(self.perm), "signs": list(self.signs),
            "matrix_rows": m, "translation_added_to_parent": list(self.shift),
            "channel_permutation": list(self.chan), "mesh_vertex_order": self.mesh_order,
            "point_order": self.pt_order, "stl_triangle_order": self.tri_order,
        }


def world_nodes(m):
    """[(scale, translation, mesh?)] world transforms of the scene nodes (world = s*p + t)."""
    out = []
    for n in m.nodes:
        if n["parent"] is None:
            out.append((n["s"], n["t"]))
        else:
            ps, pt = out[n["parent"]]
            out.append((ps * n["s"], add3(mul3(n["t"], ps), pt)))
    return out


def wpos(p, inst):
    return add3(mul3(p, inst[0]), inst[1])


# ------------------------------------------------------------------ truth entries
def vtx(p, c=None, n=None, uv=None):
    return {"p": lst(p), "c": None if c is None else [int(x) for x in c],
            "n": None if n is None else lst(n), "uv": None if uv is None else lst(uv)}


def mesh_truth(m, insts, col=None, nrm=None, uv=None, corners=False, tri_order=None):
    """(vertices, polygons) of every instance; `corners` stores one vertex per triangle corner."""
    verts, polys = [], []
    for inst in insts:
        w = [wpos(p, inst) for p in m.mesh_pos]

        def one(k):
            return vtx(w[k], col[k] if col else None, nrm[k] if nrm else None, uv[k] if uv else None)

        if corners:
            tris = fan(m.quad) + fan(m.tri)
            if tri_order:
                tris = [tris[i] for i in tri_order]
            for t in tris:
                verts += [one(k) for k in t]
                polys.append([w[k] for k in t])
        else:
            verts += [one(k) for k in range(len(w))]
            polys += [[w[k] for k in m.quad], [w[k] for k in m.tri]]
    return verts, polys


def pts_truth(m, pos=None, col=None, nrm=None, origin=(0.0, 0.0, 0.0)):
    pos = m.pts if pos is None else pos
    return [vtx(add3(p, origin), col[i] if col else None, nrm[i] if nrm else None) for i, p in enumerate(pos)]


def make_entry(rel, family, kind, enc, rule, verts=(), polys=(), pts=(), tol=TOL, **extra):
    tris = [t for poly in polys for t in fan([tuple(p) for p in poly])]
    allp = [v["p"] for v in verts] + [p["p"] for p in pts]
    e = {
        "path": rel, "family": family, "kind": kind, "encoding": enc, "color_rule": rule,
        "position_tolerance": tol,
        "vertices": list(verts), "polygons": [[lst(p) for p in poly] for poly in polys],
        "triangles": [[lst(p) for p in t] for t in tris], "points": list(pts),
        "triangle_count": len(tris), "point_count": len(pts),
        "world_bounds": {"min": [min(p[i] for p in allp) for i in range(3)],
                         "max": [max(p[i] for p in allp) for i in range(3)]},
    }
    e.update(extra)
    return e


# ------------------------------------------------------------------ output sink
class Pack:
    def __init__(self, out):
        self.out = out
        self.entries = []
        self.truncated = []
        self.sizes = {}

    def put(self, rel, data):
        p = self.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes(data))
        self.sizes[rel] = len(data)
        print("wrote %s (%d bytes)" % (rel, len(data)))

    def add(self, rel, data, entry, cut=None, copy_side=None, side=None):
        """Write `data`, record `entry`. `cut` = (file_rel, bytes_data, start, length, record)
        names a binary payload; truncate_at lies strictly inside it."""
        self.put(rel, data)
        if cut:
            frel, blob, start, length, rec = cut
            at = start + length * 11 // 20
            if rec and (at - start) % rec == 0:
                at += 1
            assert start < at < start + length
            entry["truncate_at"] = at
            entry["truncate_file"] = frel
            if copy_side is not None:  # truncated copy under truncated/
                tname = "truncated/" + rel.replace("/", "__")
                if frel == rel:
                    self.put(tname, blob[:at])
                else:  # side file (external glTF buffer): cut it and repoint the URI at the copy
                    side_name = "truncated/" + frel.replace("/", "__")
                    self.put(side_name, blob[:at])
                    doc = json.loads(data)
                    doc["buffers"][0]["uri"] = side_name.split("/")[-1]
                    self.put(tname, json.dumps(doc).encode())
                self.truncated.append({"path": tname, "source": rel, "cut_at": at,
                                       "family": entry["family"], "expect": "typed error"})
        self.entries.append(entry)


# ------------------------------------------------------------------ glTF writer
class GB:
    def __init__(self):
        self.bin = bytearray()
        self.views = []
        self.accs = []

    def view(self, data, target=None, stride=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            v["target"] = target
        if stride:
            v["byteStride"] = stride
        self.bin += data
        self.views.append(v)
        return len(self.views) - 1

    def acc(self, view, ctype, typ, count, offset=0, normalized=False, minmax=None):
        a = {"bufferView": view, "byteOffset": offset, "componentType": ctype, "count": count, "type": typ}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"], a["max"] = minmax
        self.accs.append(a)
        return len(self.accs) - 1

    def data(self, data, ctype, typ, count, target=34962, **kw):
        return self.acc(self.view(data, target), ctype, typ, count, **kw)


def pk(fmt, vals):
    return struct.pack("<%d%s" % (len(vals), fmt), *vals)


def png_rgba(w, h, rows):
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def lin_rgba(c):
    return [s2l(c[0]), s2l(c[1]), s2l(c[2]), 1.0 if len(c) < 4 else c[3] / 255.0]


def gltf_variant(m, name):
    """(document dict, builder, entry parts) for one glTF variant."""
    g = GB()
    pos = m.mesh_pos
    mm = ([min(p[i] for p in pos) for i in range(3)], [max(p[i] for p in pos) for i in range(3)])
    q, t = m.quad, m.tri
    lst_idx = [q[0], q[1], q[2], q[0], q[2], q[3], t[0], t[1], t[2]]
    a255 = [c + [255] for c in m.mesh_col]
    doc = {"asset": {"version": "2.0", "generator": "gen_f_pack.py"}}
    col_t = None  # truth colours
    nrm_t = m.mesh_nrm
    uv_t = None
    materials = None
    prims = []
    corners = False
    pa = None
    if name in ("tri_list", "scene_trs", "scene_matrix"):
        pa = g.data(pk("f", [c for p in pos for c in p]), 5126, "VEC3", 5, minmax=mm)
        na = g.data(pk("f", [c for n in m.mesh_nrm for c in n]), 5126, "VEC3", 5)
        ca = g.data(pk("f", [c for col in a255 for c in lin_rgba(col)]), 5126, "VEC4", 5)
        ia = g.data(pk("H", lst_idx), 5123, "SCALAR", 9, target=34963)
        prims = [{"attributes": {"POSITION": pa, "NORMAL": na, "COLOR_0": ca}, "indices": ia, "mode": 4}]
        col_t = a255
    elif name == "tri_unindexed":
        tl = fan(q) + fan(t)
        ex = [pos[i] for tr in tl for i in tr]
        pa = g.data(pk("f", [c for p in ex for c in p]), 5126, "VEC3", 9,
                    minmax=([min(p[i] for p in ex) for i in range(3)], [max(p[i] for p in ex) for i in range(3)]))
        na = g.data(pk("f", [c for tr in tl for i in tr for c in m.mesh_nrm[i]]), 5126, "VEC3", 9)
        prims = [{"attributes": {"POSITION": pa, "NORMAL": na}}]
        corners = True
    elif name == "tri_strip":
        pa = g.data(pk("f", [c for p in pos for c in p]), 5126, "VEC3", 5, minmax=mm)
        na = g.data(pk("f", [c for n in m.mesh_nrm for c in n]), 5126, "VEC3", 5)
        u16 = [[int(math.floor(s2l(c) * 65535 + 0.5)) for c in col] + [c3 * 257] for col, c3 in
               ((col, 255) for col in m.mesh_col)]
        ca = g.data(pk("H", [v for u in u16 for v in u]), 5123, "VEC4", 5, normalized=True)
        col_t = [[l2s8(u[0] / 65535.0), l2s8(u[1] / 65535.0), l2s8(u[2] / 65535.0), 255] for u in u16]
        attrs = {"POSITION": pa, "NORMAL": na, "COLOR_0": ca}
        i1 = g.data(pk("I", [q[3], q[0], q[2], q[1]]), 5125, "SCALAR", 4, target=34963)
        i2 = g.data(pk("I", t), 5125, "SCALAR", 3, target=34963)
        prims = [{"attributes": attrs, "indices": i1, "mode": 5}, {"attributes": attrs, "indices": i2, "mode": 5}]
    elif name == "tri_fan":
        pa = g.data(pk("f", [c for p in pos for c in p]), 5126, "VEC3", 5, minmax=mm)
        na = g.data(pk("f", [c for n in m.mesh_nrm for c in n]), 5126, "VEC3", 5)
        ca = g.data(pk("f", [c for col in m.mesh_col for c in lin_rgba(col)[:3]]), 5126, "VEC3", 5)
        attrs = {"POSITION": pa, "NORMAL": na, "COLOR_0": ca}
        i1 = g.data(pk("B", q), 5121, "SCALAR", 4, target=34963)
        i2 = g.data(pk("B", t), 5121, "SCALAR", 3, target=34963)
        prims = [{"attributes": attrs, "indices": i1, "mode": 6}, {"attributes": attrs, "indices": i2, "mode": 6}]
        col_t = a255
    elif name == "tri_interleaved":
        inter = b"".join(pk("f", list(pos[i]) + list(m.mesh_nrm[i])) for i in range(5))
        v = g.view(inter, 34962, stride=24)
        pa = g.acc(v, 5126, "VEC3", 5, offset=0, minmax=mm)
        na = g.acc(v, 5126, "VEC3", 5, offset=12)
        ca = g.data(pk("f", [c for col in m.mesh_col for c in lin_rgba(col)[:3]]), 5126, "VEC3", 5)
        ia = g.data(pk("H", lst_idx), 5123, "SCALAR", 9, target=34963)
        prims = [{"attributes": {"POSITION": pa, "NORMAL": na, "COLOR_0": ca}, "indices": ia, "mode": 4}]
        col_t = a255
    elif name == "points":
        pts = m.pts
        pa = g.data(pk("f", [c for p in pts for c in p]), 5126, "VEC3", 9,
                    minmax=([min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]))
        na = g.data(pk("f", [c for n in m.pt_nrm for c in n]), 5126, "VEC3", 9)
        u8 = [[int(math.floor(s2l(c) * 255 + 0.5)) for c in col] + [ALPHA] for col in m.pt_col]
        ca = g.data(pk("B", [v for u in u8 for v in u]), 5121, "VEC4", 9, normalized=True)
        col_t = [[l2s8(u[0] / 255.0), l2s8(u[1] / 255.0), l2s8(u[2] / 255.0), ALPHA] for u in u8]
        nrm_t = m.pt_nrm
        prims = [{"attributes": {"POSITION": pa, "NORMAL": na, "COLOR_0": ca}, "mode": 0}]
    elif name in ("material_factor", "material_texture"):
        pa = g.data(pk("f", [c for p in pos for c in p]), 5126, "VEC3", 5, minmax=mm)
        na = g.data(pk("f", [c for n in m.mesh_nrm for c in n]), 5126, "VEC3", 5)
        ia = g.data(pk("H", lst_idx), 5123, "SCALAR", 9, target=34963)
        attrs = {"POSITION": pa, "NORMAL": na}
        mat = {"baseColorFactor": m.factor, "metallicFactor": 0.0, "roughnessFactor": 1.0}
        tex_truth = None
        if name == "material_texture":
            ua = g.data(pk("f", [c for u in m.mesh_uv for c in u]), 5126, "VEC2", 5)
            attrs["TEXCOORD_0"] = ua
            uv_t = m.mesh_uv
            mat["baseColorTexture"] = {"index": 0, "texCoord": 0}
            png = png_rgba(2, 2, [[tuple(m.tex[0]) + (255,), tuple(m.tex[1]) + (255,)],
                                  [tuple(m.tex[2]) + (255,), tuple(m.tex[3]) + (255,)]])
            doc["samplers"] = [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}]
            doc["textures"] = [{"source": 0, "sampler": 0}]
            doc["__png"] = png
            tex_truth = {"width": 2, "height": 2,
                         "rgba8": [c for px in m.tex for c in list(px) + [255]]}
        doc["materials"] = [{"pbrMetallicRoughness": mat}]
        prims = [{"attributes": attrs, "indices": ia, "mode": 4, "material": 0}]
        materials = [{"base_color_linear": lst(m.factor), "texture": tex_truth, "tex_coord": 0}]
    else:
        raise GenError("unknown gltf variant " + name)
    doc["meshes"] = [{"primitives": prims}]
    doc["accessors"], doc["bufferViews"] = g.accs, g.views
    return doc, g, {"col": col_t, "nrm": None if name in ("tri_strip_never",) else nrm_t, "uv": uv_t,
                    "materials": materials, "corners": corners}


def node_json(n, matrix_form, idx_children):
    d = {"name": n["name"]}
    if n["mesh"]:
        d["mesh"] = 0
    if idx_children:
        d["children"] = idx_children
    s, t = n["s"], n["t"]
    if matrix_form:
        d["matrix"] = [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, t[0], t[1], t[2], 1.0]
    else:
        if any(t):
            d["translation"] = lst(t)
        if s != 1.0:
            d["scale"] = [s, s, s]
    return d


def write_gltf_family(pk_, m):
    variants = ["tri_list", "tri_unindexed", "tri_strip", "tri_fan", "tri_interleaved", "points",
                "scene_trs", "scene_matrix", "material_factor", "material_texture"]
    for v in variants:
        doc, g, info = gltf_variant(m, v)
        scene_form = v.startswith("scene")
        if scene_form:
            kids = {0: [1, 2]}
            doc["nodes"] = [node_json(n, v == "scene_matrix", kids.get(i)) for i, n in enumerate(m.nodes)]
            wn = world_nodes(m)
            insts = [wn[i] for i, n in enumerate(m.nodes) if n["mesh"]]
            nodes_truth = [{"name": n["name"], "parent": n["parent"], "translation": lst(n["t"]),
                            "scale": n["s"], "has_mesh": n["mesh"],
                            "world_matrix": [wn[i][0], 0, 0, 0, 0, wn[i][0], 0, 0, 0, 0, wn[i][0], 0,
                                             wn[i][1][0], wn[i][1][1], wn[i][1][2], 1.0]}
                           for i, n in enumerate(m.nodes)]
            doc["scenes"] = [{"nodes": [0]}]
        else:
            root = {"name": "root", "mesh": 0}
            if any(m.root_t):
                root["translation"] = lst(m.root_t)
            doc["nodes"] = [root]
            doc["scenes"] = [{"nodes": [0]}]
            insts = [(1.0, m.root_t)]
            nodes_truth = [{"name": "root", "parent": None, "translation": lst(m.root_t), "scale": 1.0,
                            "has_mesh": True,
                            "world_matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0] + lst(m.root_t) + [1.0]}]
        doc["scene"] = 0
        png = doc.pop("__png", None)
        for container in ("gltf", "glb"):
            d = json.loads(json.dumps(doc))  # private copy per container
            b = bytearray(g.bin)
            if png is not None:
                if container == "gltf" and v == "material_texture":
                    d["images"] = [{"uri": "data:image/png;base64," + base64.b64encode(png).decode(),
                                    "mimeType": "image/png"}]
                else:
                    gb = GB()
                    gb.bin = b
                    gb.views = d["bufferViews"]
                    vi = gb.view(png)
                    d["images"] = [{"bufferView": vi, "mimeType": "image/png"}]
                    b = gb.bin
            while len(b) % 4:
                b.append(0)
            name = "gltf/%s.%s" % (v, container)
            if v == "points":
                pts = [vtx(wpos(p, insts[0]), info["col"][i], info["nrm"][i]) for i, p in enumerate(m.pts)]
                verts, polys = [], []
                kind = "points"
            else:
                pts = []
                verts, polys = mesh_truth(m, insts, info["col"], info["nrm"], info["uv"], corners=info["corners"])
                kind = "scene" if scene_form else "mesh"
            if v == "tri_unindexed":
                polys = polys  # corner mode already lists triangles
            rule = ("COLOR_0 holds linear values; expected sRGB8 = round(255*linear_to_srgb(value)); "
                    "per-vertex colours only where the variant stores COLOR_0") \
                if info["col"] else "no per-vertex colours"
            if info["materials"]:
                rule = "materials are checked separately (factor linear, texture sRGB8 RGBA, uv); no per-vertex colour"
            enc = "glTF 2.0 %s, variant %s" % ("external .bin" if container == "gltf" else "GLB", v)
            e = make_entry(name, "gltf", kind, enc, rule, verts, polys, pts, node_count=len(nodes_truth),
                           nodes=nodes_truth, materials=info["materials"])
            if container == "glb":
                js = json.dumps(d, separators=(",", ":")).encode()
                js += b" " * (-len(js) % 4)
                d["buffers"] = [{"byteLength": len(b)}]
                js = json.dumps(d, separators=(",", ":")).encode()
                js += b" " * (-len(js) % 4)
                total = 12 + 8 + len(js) + 8 + len(b)
                data = (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                        + struct.pack("<II", len(b), 0x004E4942) + bytes(b))
                start = 12 + 8 + len(js) + 8
                trunc = (name, bytes(data), start, len(b), 0) if v in ("tri_strip", "points") else None
                pk_.add(name, data, e, cut=trunc, copy_side=True if trunc else None)
            else:
                binrel = "gltf/%s.bin" % v
                d["buffers"] = [{"uri": "%s.bin" % v, "byteLength": len(b)}]
                data = json.dumps(d, indent=1).encode()
                pk_.put(binrel, bytes(b))
                trunc = (binrel, bytes(b), 0, len(b), 0) if v == "tri_list" else None
                pk_.add(name, data, e, cut=trunc, copy_side=True if trunc else None)


# ------------------------------------------------------------------ OBJ / STL / OFF / XYZ writers
def write_obj_family(pk_, m):
    pos, nrm, col = m.mesh_pos, m.mesh_nrm, m.mesh_col
    ident = [(1.0, (0.0, 0.0, 0.0))]

    def vlines(colors=False):
        return ["v %s %s %s%s" % (g9(p[0]), g9(p[1]), g9(p[2]),
                                  (" %s %s %s" % tuple(g9(c / 255.0) for c in col[i])) if colors else "")
                for i, p in enumerate(pos)]

    vnl = ["vn %s %s %s" % tuple(g9(c) for c in n) for n in nrm]
    vtl = ["vt %s %s" % (g9(u[0]), g9(u[1])) for u in m.mesh_uv]
    q, t = m.quad, m.tri

    def mtl(name):
        return ("newmtl mat\nKd %s %s %s\nKa 0 0 0\nKs 0 0 0\nd 1\n" % tuple(g9(c) for c in m.kd)).encode()

    kd_truth = [{"kd_srgb8": [int(math.floor(c * 255 + 0.5)) for c in m.kd]}]
    # 1. triangulated, positive indices, v//vn
    tl = fan(q) + fan(t)
    txt = ["# triangles.obj"] + vlines() + vnl + ["f " + " ".join("%d//%d" % (i + 1, i + 1) for i in tr) for tr in tl]
    v_, p_ = mesh_truth(m, ident, nrm=nrm)
    p_ = [[pos[i] for i in tr] for tr in tl]
    pk_.add("obj/triangles.obj", ("\n".join(txt) + "\n").encode(),
            make_entry("obj/triangles.obj", "obj", "mesh", "OBJ, 3 triangles, positive indices, v//vn", "no colours",
                       v_, p_, ()))
    # 2. quad as polygon + MTL Kd + vt/vn
    txt = ["# quad_polygon.obj", "mtllib quad_polygon.mtl"] + vlines() + vtl + vnl + ["usemtl mat"] + [
        "f " + " ".join("%d/%d/%d" % (i + 1, i + 1, i + 1) for i in q),
        "f " + " ".join("%d/%d/%d" % (i + 1, i + 1, i + 1) for i in t)]
    v_, p_ = mesh_truth(m, ident, nrm=nrm, uv=m.mesh_uv)
    pk_.put("obj/quad_polygon.mtl", mtl("mat"))
    pk_.add("obj/quad_polygon.obj", ("\n".join(txt) + "\n").encode(),
            make_entry("obj/quad_polygon.obj", "obj", "mesh",
                       "OBJ + MTL, quad as one polygon (fan triangulation expected), v/vt/vn, Kd in mtllib",
                       "material Kd (sRGB8 = round(255*Kd), importer converts to linear); no per-vertex colours",
                       v_, p_, (), materials=kd_truth))
    # 3. negative relative indices: all five v/vt/vn are defined before the faces, so -5 is the
    #    first vertex and -1 the last
    lines = ["# negative_indices.obj", "mtllib negative_indices.mtl", "usemtl mat"] + vlines() + vtl + vnl

    def rel(i):
        return "%d/%d/%d" % ((i - 5,) * 3)

    lines.append("f " + " ".join(rel(i) for i in q))
    lines.append("f " + " ".join(rel(i) for i in t))
    pk_.put("obj/negative_indices.mtl", mtl("mat"))
    v_, p_ = mesh_truth(m, ident, nrm=nrm, uv=m.mesh_uv)
    pk_.add("obj/negative_indices.obj", ("\n".join(lines) + "\n").encode(),
            make_entry("obj/negative_indices.obj", "obj", "mesh",
                       "OBJ + MTL, negative relative indices v/vt/vn, quad polygon + triangle", "material Kd as above",
                       v_, p_, (), materials=kd_truth))
    # 4. vertex colours extension
    txt = ["# vertex_colors.obj"] + vlines(True) + ["f " + " ".join(str(i + 1) for i in tr) for tr in tl]
    v_, _ = mesh_truth(m, ident, col=[c + [255] for c in col])
    p_ = [[pos[i] for i in tr] for tr in tl]
    pk_.add("obj/vertex_colors.obj", ("\n".join(txt) + "\n").encode(),
            make_entry("obj/vertex_colors.obj", "obj", "mesh", "OBJ, `v x y z r g b` colour extension, triangles",
                       "colour floats in [0,1]; sRGB8 = round(255*value)", v_, p_, ()))
    # 5. points only
    txt = ["# points_colors.obj"] + ["v %s %s %s %s %s %s" % (g9(p[0]), g9(p[1]), g9(p[2]),
                                      *[g9(c / 255.0) for c in m.pt_col[i]]) for i, p in enumerate(m.pts)]
    pk_.add("obj/points_colors.obj", ("\n".join(txt) + "\n").encode(),
            make_entry("obj/points_colors.obj", "obj", "points", "OBJ, vertices only with colour extension",
                       "colour floats in [0,1]; sRGB8 = round(255*value)", (), (),
                       pts_truth(m, col=[c + [255] for c in m.pt_col])))


def tri_normal(a, b, c):
    return tuple(f32(x) for x in unit3(cross3(sub3(b, a), sub3(c, a))))


def write_stl_family(pk_, m):
    pos = m.mesh_pos
    tl = fan(m.quad) + fan(m.tri)
    tl = [tl[i] for i in m.tri_order]
    corner = [[pos[i] for i in tr] for tr in tl]
    nrm = [tri_normal(*c) for c in corner]
    verts = [vtx(p) for c in corner for p in c]

    def entry(rel, enc):
        return make_entry(rel, "stl", "mesh", enc, "no colours; normals are per-triangle (see triangle_normals)",
                          verts, corner, (), triangle_normals=[lst(n) for n in nrm])

    lines = ["solid f_pack"]
    for c, n in zip(corner, nrm):
        lines.append("  facet normal %s %s %s" % tuple(g9(x) for x in n))
        lines.append("    outer loop")
        lines += ["      vertex %s %s %s" % tuple(g9(x) for x in p) for p in c]
        lines += ["    endloop", "  endfacet"]
    lines.append("endsolid f_pack")
    pk_.add("stl/ascii.stl", ("\n".join(lines) + "\n").encode(), entry("stl/ascii.stl", "STL ASCII, 3 facets"))

    def binary(hdr):
        b = bytearray(hdr.ljust(80, b" ")[:80])
        b += struct.pack("<I", len(corner))
        for c, n in zip(corner, nrm):
            b += struct.pack("<3f", *n)
            for p in c:
                b += struct.pack("<3f", *p)
            b += struct.pack("<H", 0)
        return bytes(b)

    d = binary(b"binary stl written by gen_f_pack.py")
    pk_.add("stl/binary.stl", d, entry("stl/binary.stl", "STL binary, 80-byte header, 50-byte records"),
            cut=("stl/binary.stl", d, 84, 50 * 3, 50), copy_side=True)
    d = binary(b"solid binary but the header starts with solid")
    pk_.add("stl/binary_solid_header.stl", d,
            entry("stl/binary_solid_header.stl", "STL binary whose 80-byte header starts with `solid`"),
            cut=("stl/binary_solid_header.stl", d, 84, 50 * 3, 50), copy_side=True)


def write_off_family(pk_, m):
    pos, col, nrm = m.mesh_pos, [c + [ALPHA] for c in m.mesh_col], m.mesh_nrm
    ident = [(1.0, (0.0, 0.0, 0.0))]
    faces = ["4 " + " ".join(map(str, m.quad)), "3 " + " ".join(map(str, m.tri))]

    def vl(extra):
        return [" ".join([g9(c) for c in p] + extra(i)) for i, p in enumerate(pos)]

    v_, p_ = mesh_truth(m, ident)
    txt = ["OFF", "# mesh", "5 2 0"] + vl(lambda i: []) + faces
    pk_.add("off/mesh.off", ("\n".join(txt) + "\n").encode(),
            make_entry("off/mesh.off", "off", "mesh", "OFF, quad polygon + triangle", "no colours", v_, p_, ()))
    v_, p_ = mesh_truth(m, ident, col=col)
    txt = ["COFF", "5 2 0"] + vl(lambda i: [str(c) for c in col[i]]) + faces
    pk_.add("off/mesh.coff", ("\n".join(txt) + "\n").encode(),
            make_entry("off/mesh.coff", "off", "mesh", "COFF, per-vertex RGBA 0-255", "integers 0-255 sRGB8", v_, p_, ()))
    v_, p_ = mesh_truth(m, ident, col=col, nrm=nrm)
    txt = ["CNOFF", "5 2 0"] + vl(lambda i: [g9(c) for c in nrm[i]] + [str(c) for c in col[i]]) + faces
    pk_.add("off/mesh_cnoff.off", ("\n".join(txt) + "\n").encode(),
            make_entry("off/mesh_cnoff.off", "off", "mesh", "CNOFF: position, normal, RGBA per vertex",
                       "integers 0-255 sRGB8", v_, p_, ()))


def write_xyz_family(pk_, m):
    pts, col, nrm = m.pts, [c + [255] for c in m.pt_col], m.pt_nrm

    def row(i, parts, sep):
        return sep.join(parts)

    rows = [" ".join([g9(c) for c in p] + [str(c) for c in col[i][:3]]) for i, p in enumerate(pts)]
    pk_.add("xyz/points_rgb.xyz", ("\n".join(["# f_pack xyz", "# x y z r g b"] + rows) + "\n").encode(),
            make_entry("xyz/points_rgb.xyz", "xyz", "points", "XYZ whitespace x y z r g b, two # comment lines",
                       "integers 0-255 sRGB8", (), (), pts_truth(m, col=col)))
    rows = [" ".join([g9(c) for c in p] + [str(c) for c in col[i][:3]] + [g9(c) for c in nrm[i]])
            for i, p in enumerate(pts)]
    pk_.add("xyz/points_rgb_normals.xyz", ("\n".join(rows) + "\n").encode(),
            make_entry("xyz/points_rgb_normals.xyz", "xyz", "points", "XYZ nine columns x y z r g b nx ny nz",
                       "integers 0-255 sRGB8", (), (), pts_truth(m, col=col, nrm=nrm)))
    rows = [" ".join([g9(c) for c in p] + [g9(f32(c / 255.0)) for c in col[i][:3]]) for i, p in enumerate(pts)]
    pk_.add("xyz/points_unit_rgb.xyz", ("\n".join(rows) + "\n").encode(),
            make_entry("xyz/points_unit_rgb.xyz", "xyz", "points", "XYZ x y z with unit-float colours",
                       "floats in [0,1] (largest is exactly 1.0); sRGB8 = round(255*value)", (), (),
                       pts_truth(m, col=col)))
    rows = ["x,y,z,r,g,b"] + [",".join([g9(c) for c in p] + [str(c) for c in col[i][:3]]) for i, p in enumerate(pts)]
    pk_.add("xyz/points_header.csv", ("\n".join(rows) + "\n").encode(),
            make_entry("xyz/points_header.csv", "xyz", "points", "CSV with header x,y,z,r,g,b", "integers 0-255 sRGB8",
                       (), (), pts_truth(m, col=col)))
    rows = ["g,b,z,y,x,nx,ny,nz,r"] + [
        ",".join([str(col[i][1]), str(col[i][2]), g9(p[2]), g9(p[1]), g9(p[0])] + [g9(c) for c in nrm[i]]
                 + [str(col[i][0])]) for i, p in enumerate(pts)]
    pk_.add("xyz/points_header_reordered.csv", ("\n".join(rows) + "\n").encode(),
            make_entry("xyz/points_header_reordered.csv", "xyz", "points",
                       "CSV, header names columns in a shuffled order (g,b,z,y,x,nx,ny,nz,r)", "integers 0-255 sRGB8",
                       (), (), pts_truth(m, col=col, nrm=nrm)))


# ------------------------------------------------------------------ PLY writer
PLY_CODE = {"char": "b", "int8": "b", "uchar": "B", "uint8": "B", "short": "h", "int16": "h", "ushort": "H",
            "uint16": "H", "int": "i", "int32": "i", "uint": "I", "uint32": "I", "float": "f", "float32": "f",
            "double": "d", "float64": "d"}


def ply_bytes(fmt, vprops, vrows, fprops, frows):
    fl = {"ascii": "ascii 1.0", "le": "binary_little_endian 1.0", "be": "binary_big_endian 1.0"}[fmt]
    h = ["ply", "format " + fl, "comment gen_f_pack.py", "element vertex %d" % len(vrows)]
    h += ["property %s %s" % (t, n) for n, t in vprops]
    if fprops:
        h.append("element face %d" % len(frows))
        for n, t in fprops:
            h.append("property list %s %s %s" % (t[0], t[1], n) if isinstance(t, tuple) else "property %s %s" % (t, n))
    h.append("end_header")
    out = bytearray(("\n".join(h) + "\n").encode())
    endian = "<" if fmt != "be" else ">"

    def enc(t, v):
        code = PLY_CODE[t]
        if fmt == "ascii":
            if code in "fd":
                return ("%.17g" if code == "d" else "%.9g") % v
            return str(int(v))
        return struct.pack(endian + code, v if code in "fd" else int(v))

    def emit(vals):
        if fmt == "ascii":
            out.extend((" ".join(vals) + "\n").encode())
        else:
            out.extend(b"".join(vals))

    for row in vrows:
        emit([enc(t, v) for (n, t), v in zip(vprops, row)])
    for row in frows:
        vals = []
        for (n, t), v in zip(fprops, row):
            if isinstance(t, tuple):
                vals += [enc(t[0], len(v))] + [enc(t[1], x) for x in v]
            else:
                vals.append(enc(t, v))
        emit(vals)
    return bytes(out), len(("\n".join(h) + "\n").encode())


def write_ply_family(pk_, m):
    ident = [(1.0, (0.0, 0.0, 0.0))]
    faces_poly = [m.quad, m.tri]

    def mesh_rows(order, kinds, alpha):
        """order: list of property names; kinds: dict name -> type"""
        rows = []
        for i, p in enumerate(m.mesh_pos):
            vals = {"x": p[0], "y": p[1], "z": p[2], "nx": m.mesh_nrm[i][0], "ny": m.mesh_nrm[i][1],
                    "nz": m.mesh_nrm[i][2], "confidence": 0.5, "junk": 7,
                    "red": m.mesh_col[i][0], "green": m.mesh_col[i][1], "blue": m.mesh_col[i][2], "alpha": alpha}
            row = []
            for n in order:
                v = vals[n]
                if n in ("red", "green", "blue", "alpha") and kinds[n] in ("float", "float32"):
                    v = f32(v / 255.0)
                row.append(v)
            rows.append(row)
        return rows

    def pts_rows(order, kinds, alpha):
        rows = []
        for i, p in enumerate(m.pts):
            vals = {"x": p[0], "y": p[1], "z": p[2], "nx": m.pt_nrm[i][0], "ny": m.pt_nrm[i][1],
                    "nz": m.pt_nrm[i][2], "confidence": 0.5, "junk": 7,
                    "red": m.pt_col[i][0], "green": m.pt_col[i][1], "blue": m.pt_col[i][2], "alpha": alpha}
            row = []
            for n in order:
                v = vals[n]
                if n in ("red", "green", "blue", "alpha") and kinds[n] in ("float", "float32"):
                    v = f32(v / 255.0)
                row.append(v)
            rows.append(row)
        return rows

    # (name, fmt, order, kinds, has_alpha, has_normals, face list type, face extra scalar, enc note)
    mesh_specs = [
        ("mesh_ascii", "ascii", ["x", "y", "z", "red", "green", "blue", "alpha"],
         {"x": "float", "y": "float", "z": "float", "red": "uchar", "green": "uchar", "blue": "uchar",
          "alpha": "uchar"}, ("uchar", "int"), True, "RGBA8 uchar after position; face scalar `flags` before the list"),
        ("mesh_le", "le", ["red", "green", "blue", "confidence", "x", "y", "z", "nx", "ny", "nz"],
         {"x": "float", "y": "float", "z": "float", "nx": "float", "ny": "float", "nz": "float",
          "confidence": "float", "red": "uchar", "green": "uchar", "blue": "uchar"}, ("uchar", "uint"), False,
         "colour BEFORE position, unknown float `confidence` to skip, normals"),
        ("mesh_be", "be", ["junk", "x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "alpha"],
         {"junk": "short", "x": "double", "y": "double", "z": "double", "nx": "float", "ny": "float", "nz": "float",
          "red": "float", "green": "float", "blue": "float", "alpha": "float"}, ("uint8", "int32"), True,
         "double positions, unknown short first, normalised float RGBA, list `vertex_index` aliases"),
    ]
    for name, fmt, order, kinds, ft, has_alpha, note in mesh_specs:
        alpha = ALPHA
        vprops = [(n, kinds[n]) for n in order]
        fname = "vertex_index" if name == "mesh_be" else "vertex_indices"
        fprops = [("flags", "uchar"), (fname, ft)] if name == "mesh_ascii" else [(fname, ft)]
        frows = [[1, f] if name == "mesh_ascii" else [f] for f in faces_poly]
        data, hl = ply_bytes(fmt, vprops, mesh_rows(order, kinds, alpha), fprops, frows)
        col = None
        if "red" in order:
            col = [c + [alpha if "alpha" in order else 255] for c in m.mesh_col]
        nrm = m.mesh_nrm if "nx" in order else None
        v_, p_ = mesh_truth(m, ident, col=col, nrm=nrm)
        rule = ("uchar colours are sRGB8; float colours are unit values, sRGB8 = round(255*value)")
        e = make_entry("ply/%s.ply" % name, "ply", "mesh", "PLY %s faces, %s" % (fmt, note), rule, v_, p_, ())
        cut = None
        if fmt != "ascii":
            cut = ("ply/%s.ply" % name, data, hl, len(data) - hl, 0)
        pk_.add("ply/%s.ply" % name, data, e, cut=cut, copy_side=True if fmt != "ascii" else None)
    pt_specs = [
        ("points_ascii", "ascii", ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "alpha"],
         {"x": "float", "y": "float", "z": "float", "nx": "float", "ny": "float", "nz": "float", "red": "uchar",
          "green": "uchar", "blue": "uchar", "alpha": "uchar"}, "ascii, RGBA8 uchar, normals"),
        ("points_le", "le", ["red", "green", "blue", "junk", "z", "y", "x", "nx", "ny", "nz"],
         {"x": "float", "y": "float", "z": "float", "nx": "float", "ny": "float", "nz": "float", "junk": "short",
          "red": "uchar", "green": "uchar", "blue": "uchar"}, "LE, colour first, unknown short, z y x order"),
        ("points_be", "be", ["x", "y", "z", "red", "green", "blue", "alpha", "nx", "ny", "nz"],
         {"x": "double", "y": "double", "z": "double", "nx": "float", "ny": "float", "nz": "float", "red": "float",
          "green": "float", "blue": "float", "alpha": "float"}, "BE, double positions, normalised float RGBA"),
        ("points_float_color", "ascii", ["x", "y", "z", "red", "green", "blue"],
         {"x": "float", "y": "float", "z": "float", "red": "float", "green": "float", "blue": "float"},
         "ascii, normalised float RGB only"),
    ]
    for name, fmt, order, kinds, note in pt_specs:
        vprops = [(n, kinds[n]) for n in order]
        data, hl = ply_bytes(fmt, vprops, pts_rows(order, kinds, ALPHA), [], [])
        col = [c + [ALPHA if "alpha" in order else 255] for c in m.pt_col]
        nrm = m.pt_nrm if "nx" in order else None
        e = make_entry("ply/%s.ply" % name, "ply", "points", "PLY points (no faces), " + note,
                       "uchar colours are sRGB8; float colours are unit values, sRGB8 = round(255*value)",
                       (), (), pts_truth(m, col=col, nrm=nrm))
        cut = ("ply/%s.ply" % name, data, hl, len(data) - hl, 0) if fmt != "ascii" else None
        pk_.add("ply/%s.ply" % name, data, e, cut=cut, copy_side=True if (fmt == "be") else None)


# ------------------------------------------------------------------ LAS writer
LAS_REC = {0: 20, 1: 28, 2: 26, 3: 34, 6: 30, 7: 36, 8: 38}
LAS_RGB_AT = {2: 20, 3: 28, 7: 30, 8: 30}


def las_bytes(m, pdrf):
    ver = (1, 2) if pdrf < 6 else (1, 4)
    hsize = 227 if ver[1] == 2 else 375
    rec = LAS_REC[pdrf]
    n = len(m.pts)
    ints = [tuple(int(math.floor(p[i] / LAS_UNIT + 0.5)) for i in range(3)) for p in m.pts]
    wq = [tuple(q[i] * LAS_UNIT + LAS_ORIGIN[i] for i in range(3)) for q in ints]
    mx = [max(w[i] for w in wq) for i in range(3)]
    mn = [min(w[i] for w in wq) for i in range(3)]
    legacy = n if pdrf < 6 else 0
    head = struct.pack("<4sHH4sHH8sBB32s32sHHHIIBHI5I3d3d6d", b"LASF", 0, 16 if ver[1] == 4 else 0, b"\0" * 4, 0, 0,
                       b"\0" * 8, ver[0], ver[1], b"gen_f_pack".ljust(32, b"\0"), b"gen_f_pack.py".ljust(32, b"\0"),
                       1, 2026, hsize, hsize, 0, pdrf, rec, legacy, legacy, 0, 0, 0, 0,
                       LAS_UNIT, LAS_UNIT, LAS_UNIT, *LAS_ORIGIN, mx[0], mn[0], mx[1], mn[1], mx[2], mn[2])
    if ver[1] == 4:
        head += struct.pack("<QQIQ15Q", 0, 0, 0, n, n, *([0] * 14))
    assert len(head) == hsize, (len(head), hsize)
    body = bytearray()
    for i, q in enumerate(ints):
        c = m.pt_col[i]
        if pdrf < 6:
            r = struct.pack("<iiiHBBbBH", q[0], q[1], q[2], 1000 + i, 0x09, 2, 0, 0, 7)
        else:
            r = struct.pack("<iiiHBBBBhH", q[0], q[1], q[2], 1000 + i, 0x11, 0, 2, 0, 0, 7)
        if pdrf in (1, 3):
            r += struct.pack("<d", i * 0.5)
        if pdrf in (6, 7, 8):
            r += struct.pack("<d", i * 0.5)
        if pdrf in LAS_RGB_AT:
            r += struct.pack("<HHH", c[0] * 257, c[1] * 257, c[2] * 257)
        if pdrf == 8:
            r += struct.pack("<H", 1000)
        assert len(r) == rec, (pdrf, len(r), rec)
        body += r
    return head + bytes(body), hsize, rec


def write_las_family(pk_, m):
    for pdrf in (0, 1, 2, 3, 6, 7, 8):
        data, hsize, rec = las_bytes(m, pdrf)
        col = [c + [255] for c in m.pt_col] if pdrf in LAS_RGB_AT else None
        name = "las/%s_pdrf%d.las" % ("v12" if pdrf < 6 else "v14", pdrf)
        e = make_entry(name, "las", "points",
                       "LAS %s point format %d, scale 0.001, header offset (600000,5200000,100), points = payload + origin"
                       % ("1.2" if pdrf < 6 else "1.4", pdrf),
                       "16-bit RGB = 8-bit*257; sRGB8 = value>>8" if col else "no colour in this point format",
                       (), (), pts_truth(m, col=col, origin=LAS_ORIGIN), tol=0.0011,
                       las_origin=list(LAS_ORIGIN), las_scale=LAS_UNIT, las_point_format=pdrf)
        cut = (name, data, hsize, rec * len(m.pts), rec) if pdrf in (2, 7) else None
        pk_.add(name, data, e, cut=cut, copy_side=True if cut else None)


# ------------------------------------------------------------------ PCD writer
def pcd_bytes(mode, fields, rows):
    """fields: [(name, type, size, count)]; rows: list of lists of per-field value lists."""
    h = ["# .PCD v.7 - Point Cloud Data file format", "VERSION .7",
         "FIELDS " + " ".join(f[0] for f in fields), "SIZE " + " ".join(str(f[2]) for f in fields),
         "TYPE " + " ".join(f[1] for f in fields), "COUNT " + " ".join(str(f[3]) for f in fields),
         "WIDTH %d" % len(rows), "HEIGHT 1", "VIEWPOINT 0 0 0 1 0 0 0", "POINTS %d" % len(rows), "DATA " + mode]
    head = ("\n".join(h) + "\n").encode()
    if mode == "ascii":
        lines = []
        for row in rows:
            toks = []
            for f, vals in zip(fields, row):
                for v in vals:
                    if isinstance(v, tuple):  # raw packed bits for a float field
                        toks.append(g9(struct.unpack("<f", struct.pack("<I", v[0]))[0]))
                    elif f[1] == "F":
                        toks.append(("%.17g" if f[2] == 8 else "%.9g") % v)
                    else:
                        toks.append(str(int(v)))
            lines.append(" ".join(toks))
        return head + ("\n".join(lines) + "\n").encode(), len(head)
    body = bytearray()
    code = {("F", 4): "f", ("F", 8): "d", ("U", 1): "B", ("U", 4): "I", ("I", 4): "i"}
    for row in rows:
        for f, vals in zip(fields, row):
            for v in vals:
                if isinstance(v, tuple):
                    body += struct.pack("<I", v[0])
                else:
                    body += struct.pack("<" + code[(f[1], f[2])], v if f[1] == "F" else int(v))
    return head + bytes(body), len(head)


def write_pcd_family(pk_, m):
    def packed(c, alpha=None):
        return (c[0] << 16) | (c[1] << 8) | c[2] | ((alpha << 24) if alpha is not None else 0)

    specs = [
        ("ascii_rgb", "ascii", "rgb"), ("ascii_rgba", "ascii", "rgba"), ("binary_rgb", "binary", "rgb"),
        ("binary_rgba", "binary", "rgba"), ("binary_reordered", "binary", "rgb"), ("ascii_reordered", "ascii", "rgba"),
    ]
    for name, mode, kind in specs:
        reordered = name.endswith("reordered")
        rows, fields = [], []
        alpha = ALPHA if kind == "rgba" else None
        if reordered:
            fields = [("label", "U", 1, 1), ("curvature", "F", 4, 1), ("y", "F", 4, 1), ("z", "F", 4, 1),
                      ("x", "F", 4, 1), (kind, "U" if kind == "rgba" else "F", 4, 1), ("normal_x", "F", 4, 1),
                      ("normal_y", "F", 4, 1), ("normal_z", "F", 4, 1)]
        else:
            fields = [("x", "F", 4, 1), ("y", "F", 4, 1), ("z", "F", 4, 1),
                      (kind, "U" if kind == "rgba" else "F", 4, 1)]
        for i, p in enumerate(m.pts):
            c = packed(m.pt_col[i], alpha)
            cv = [c] if kind == "rgba" else [(c,)]
            if reordered:
                n = m.pt_nrm[i]
                rows.append([[i], [0.25], [p[1]], [p[2]], [p[0]], cv, [n[0]], [n[1]], [n[2]]])
            else:
                rows.append([[p[0]], [p[1]], [p[2]], cv])
        data, hl = pcd_bytes(mode, fields, rows)
        col = [c + [alpha if alpha is not None else 255] for c in m.pt_col]
        nrm = m.pt_nrm if reordered else None
        rel = "pcd/%s.pcd" % name
        rule = ("rgb: float field whose uint32 bits are 0x00RRGGBB (alpha 255); rgba: uint32 0xAARRGGBB")
        e = make_entry(rel, "pcd", "points", "PCD %s, packed `%s`%s" % (mode, kind,
                       ", fields reordered with unknown label/curvature" if reordered else ""), rule, (), (),
                       pts_truth(m, col=col, nrm=nrm))
        cut = (rel, data, hl, len(data) - hl, sum(f[2] * f[3] for f in fields)) if mode == "binary" else None
        pk_.add(rel, data, e, cut=cut, copy_side=True if (mode == "binary" and name == "binary_rgba") else None)


# ------------------------------------------------------------------ independent decoders (self-check)
def vk(p, c=None, n=None, uv=None):
    return {"p": list(p), "c": c, "n": n, "uv": uv}


def mat_mul(a, b):
    return [sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4)) for c in range(4) for r in range(4)]


def mat_pt(a, p):
    return [a[0 + 0] * p[0] + a[4] * p[1] + a[8] * p[2] + a[12], a[1] * p[0] + a[5] * p[1] + a[9] * p[2] + a[13],
            a[2] * p[0] + a[6] * p[1] + a[10] * p[2] + a[14]]


def r_png(blob):
    pos, idat, hdr = 8, b"", None
    while pos < len(blob):
        n, tag = struct.unpack(">I4s", blob[pos:pos + 8])
        body = blob[pos + 8:pos + 8 + n]
        if struct.unpack(">I", blob[pos + 8 + n:pos + 12 + n])[0] != zlib.crc32(tag + body) & 0xFFFFFFFF:
            raise GenError("png crc")
        if tag == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        if tag == b"IDAT":
            idat += body
        pos += 12 + n
    w, h = hdr[0], hdr[1]
    raw = zlib.decompress(idat)
    out = []
    for y in range(h):
        row = raw[y * (1 + 4 * w):(y + 1) * (1 + 4 * w)]
        if row[0] != 0:
            raise GenError("png filter")
        out += list(row[1:])
    return w, h, out


def r_gltf(path):
    data = path.read_bytes()
    glbbin = None
    if data[:4] == b"glTF":
        pos, doc = 12, None
        while pos < len(data):
            ln, tag = struct.unpack("<II", data[pos:pos + 8])
            chunk = data[pos + 8:pos + 8 + ln]
            if tag == 0x4E4F534A:
                doc = json.loads(chunk)
            else:
                glbbin = chunk
            pos += 8 + ln
    else:
        doc = json.loads(data)
    bufs = []
    for b in doc["buffers"]:
        if "uri" not in b:
            bufs.append(glbbin)
        elif b["uri"].startswith("data:"):
            bufs.append(base64.b64decode(b["uri"].split(",", 1)[1]))
        else:
            bufs.append((path.parent / b["uri"]).read_bytes())
    code = {5120: ("b", 127), 5121: ("B", 255), 5122: ("h", 32767), 5123: ("H", 65535), 5125: ("I", 0),
            5126: ("f", 0)}
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        c, norm = code[a["componentType"]]
        nc = ncomp[a["type"]]
        size = struct.calcsize(c)
        stride = v.get("byteStride", size * nc)
        base = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        out = []
        for k in range(a["count"]):
            vals = list(struct.unpack_from("<%d%s" % (nc, c), bufs[v["buffer"]], base + k * stride))
            if a.get("normalized"):
                vals = [max(x / norm, -1.0) for x in vals]
            out.append(vals if nc > 1 else vals[0])
        return out

    def local(n):
        if "matrix" in n:
            return list(n["matrix"])
        t, s = n.get("translation", [0, 0, 0]), n.get("scale", [1, 1, 1])
        if n.get("rotation", [0, 0, 0, 1]) != [0, 0, 0, 1]:
            raise GenError("reader does not support rotation")
        return [s[0], 0, 0, 0, 0, s[1], 0, 0, 0, 0, s[2], 0, t[0], t[1], t[2], 1.0]

    verts, polys, pts = [], [], []
    ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1.0]

    def visit(i, parent):
        n = doc["nodes"][i]
        w = mat_mul(parent, local(n))
        if "mesh" in n:
            for pr in doc["meshes"][n["mesh"]]["primitives"]:
                at = pr["attributes"]
                p = [mat_pt(w, q) for q in acc(at["POSITION"])]
                nrm = acc(at["NORMAL"]) if "NORMAL" in at else None
                col = None
                if "COLOR_0" in at:
                    raw = acc(at["COLOR_0"])
                    col = [[l2s8(x[0]), l2s8(x[1]), l2s8(x[2]), int(math.floor((x[3] if len(x) > 3 else 1.0) * 255 + 0.5))]
                           for x in raw]
                uv = acc(at["TEXCOORD_0"]) if "TEXCOORD_0" in at else None
                items = [vk(p[k], col[k] if col else None, nrm[k] if nrm else None, uv[k] if uv else None)
                         for k in range(len(p))]
                mode = pr.get("mode", 4)
                if mode == 0:
                    pts.extend(items)
                    continue
                verts.extend(items)
                idx = acc(pr["indices"]) if "indices" in pr else list(range(len(p)))
                tris = []
                if mode == 4:
                    tris = [idx[k:k + 3] for k in range(0, len(idx) - 2, 3)]
                elif mode == 5:
                    tris = [[idx[k], idx[k + 1 + (k % 2)], idx[k + 2 - (k % 2)]] for k in range(len(idx) - 2)]
                elif mode == 6:
                    tris = [[idx[k + 1], idx[k + 2], idx[0]] for k in range(len(idx) - 2)]
                polys.extend([[p[j] for j in t] for t in tris])
        for c in n.get("children", []):
            visit(c, w)

    for r in doc["scenes"][doc["scene"]]["nodes"]:
        visit(r, ident)
    mats = []
    for mt in doc.get("materials", []):
        pbr = mt["pbrMetallicRoughness"]
        tex = None
        if "baseColorTexture" in pbr:
            im = doc["images"][doc["textures"][pbr["baseColorTexture"]["index"]]["source"]]
            if "bufferView" in im:
                v = doc["bufferViews"][im["bufferView"]]
                blob = bufs[v["buffer"]][v["byteOffset"]:v["byteOffset"] + v["byteLength"]]
            else:
                blob = base64.b64decode(im["uri"].split(",", 1)[1])
            w, h, px = r_png(blob)
            tex = {"width": w, "height": h, "rgba8": px}
        mats.append({"base_color_linear": pbr.get("baseColorFactor", [1, 1, 1, 1]), "texture": tex})
    return {"verts": verts, "polys": polys, "points": pts, "nodes": len(doc["nodes"]), "materials": mats or None}


def r_obj(path):
    v, vt, vn, cols, faces, mtl = [], [], [], [], [], None
    for line in path.read_text().splitlines():
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        if t[0] == "v":
            v.append([float(x) for x in t[1:4]])
            cols.append([int(math.floor(float(x) * 255 + 0.5)) for x in t[4:7]] + [255] if len(t) >= 7 else None)
        elif t[0] == "vt":
            vt.append([float(x) for x in t[1:3]])
        elif t[0] == "vn":
            vn.append([float(x) for x in t[1:4]])
        elif t[0] == "mtllib":
            mtl = path.parent / t[1]
        elif t[0] == "f":
            face = []
            for tok in t[1:]:
                parts = tok.split("/")

                def res(s, n):
                    k = int(s)
                    return k - 1 if k > 0 else n + k

                face.append((res(parts[0], len(v)), res(parts[1], len(vt)) if len(parts) > 1 and parts[1] else None,
                             res(parts[2], len(vn)) if len(parts) > 2 and parts[2] else None))
            faces.append(face)
    verts, polys, pts = [], [], []
    seen = {}
    for f in faces:
        for c in f:
            if c not in seen:
                seen[c] = len(verts)
                verts.append(vk(v[c[0]], cols[c[0]], vn[c[2]] if c[2] is not None else None,
                                vt[c[1]] if c[1] is not None else None))
        polys.append([v[c[0]] for c in f])
    if not faces:
        pts = [vk(v[i], cols[i]) for i in range(len(v))]
    mats = None
    if mtl and mtl.exists():
        for line in mtl.read_text().splitlines():
            t = line.split()
            if t and t[0] == "Kd":
                mats = [{"kd_srgb8": [int(math.floor(float(x) * 255 + 0.5)) for x in t[1:4]]}]
    return {"verts": verts, "polys": polys, "points": pts, "nodes": None, "materials": mats}


def r_stl(path):
    d = path.read_bytes()
    tri, nrm = [], []
    if len(d) >= 84 and 84 + 50 * struct.unpack_from("<I", d, 80)[0] == len(d):
        for i in range(struct.unpack_from("<I", d, 80)[0]):
            f = struct.unpack_from("<12f", d, 84 + 50 * i)
            nrm.append(list(f[:3]))
            tri.append([list(f[3:6]), list(f[6:9]), list(f[9:12])])
    else:
        cur = []
        for line in d.decode().splitlines():
            t = line.split()
            if t[:2] == ["facet", "normal"]:
                nrm.append([float(x) for x in t[2:5]])
                cur = []
            elif t[:1] == ["vertex"]:
                cur.append([float(x) for x in t[1:4]])
            elif t[:1] == ["endfacet"]:
                tri.append(cur)
    verts = [vk(p) for t in tri for p in t]
    return {"verts": verts, "polys": tri, "points": [], "nodes": None, "materials": None, "tri_normals": nrm}


def r_ply(path):
    d = path.read_bytes()
    end = d.index(b"end_header\n") + len(b"end_header\n")
    hdr = d[:end].decode().splitlines()
    fmt, els = None, []
    for line in hdr:
        t = line.split()
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            els.append({"name": t[1], "n": int(t[2]), "props": []})
        elif t[0] == "property":
            els[-1]["props"].append(("list", t[2], t[3], t[4]) if t[1] == "list" else ("s", t[1], t[2]))
    body = d[end:]
    endian = ">" if fmt == "binary_big_endian" else "<"
    toks = body.decode().split() if fmt == "ascii" else None
    pos = 0

    def rd(t):
        nonlocal pos
        code = PLY_CODE[t]
        if toks is not None:
            x = toks[pos]
            pos += 1
            return float(x) if code in "fd" else int(x)
        sz = struct.calcsize(code)
        (x,) = struct.unpack_from(endian + code, body, pos)
        pos += sz
        return x

    verts, faces = [], []
    for el in els:
        for _ in range(el["n"]):
            vals = {}
            for pr in el["props"]:
                if pr[0] == "list":
                    n = rd(pr[1])
                    vals[pr[3]] = [rd(pr[2]) for _ in range(n)]
                else:
                    vals[pr[2]] = (rd(pr[1]), pr[1])
            if el["name"] == "vertex":
                verts.append(vals)
            elif el["name"] == "face":
                faces.append(vals.get("vertex_indices") or vals.get("vertex_index"))

    def build(v):
        p = [v["x"][0], v["y"][0], v["z"][0]]
        c = None
        if "red" in v:
            def cc(k):
                x, t = v[k]
                return int(math.floor(x * 255 + 0.5)) if t.startswith("float") else int(x)
            c = [cc("red"), cc("green"), cc("blue"), cc("alpha") if "alpha" in v else 255]
        n = [v["nx"][0], v["ny"][0], v["nz"][0]] if "nx" in v else None
        return vk(p, c, n)

    vs = [build(v) for v in verts]
    if faces:
        return {"verts": vs, "polys": [[vs[i]["p"] for i in f] for f in faces], "points": [], "nodes": None,
                "materials": None}
    return {"verts": [], "polys": [], "points": vs, "nodes": None, "materials": None}


def r_las(path):
    d = path.read_bytes()
    if d[:4] != b"LASF":
        raise GenError("LASF")
    ver = (d[24], d[25])
    hsize, off = struct.unpack_from("<HI", d, 94)
    pdrf, rec = d[104], struct.unpack_from("<H", d, 105)[0]
    n = struct.unpack_from("<I", d, 107)[0]
    if ver == (1, 4):
        n = n or struct.unpack_from("<Q", d, 247)[0]
    sc = struct.unpack_from("<3d", d, 131)
    of = struct.unpack_from("<3d", d, 155)
    if off != hsize or rec != LAS_REC[pdrf] or len(d) != off + n * rec:
        raise GenError("las header sizes inconsistent")
    pts = []
    for i in range(n):
        b = off + i * rec
        x, y, z = struct.unpack_from("<3i", d, b)
        p = [x * sc[0] + of[0], y * sc[1] + of[1], z * sc[2] + of[2]]
        c = None
        if pdrf in LAS_RGB_AT:
            r, g, bl = struct.unpack_from("<3H", d, b + LAS_RGB_AT[pdrf])
            c = [r >> 8, g >> 8, bl >> 8, 255]
        pts.append(vk(p, c))
    return {"verts": [], "polys": [], "points": pts, "nodes": None, "materials": None}


def r_pcd(path):
    d = path.read_bytes()
    pos, h = 0, {}
    while True:
        e = d.index(b"\n", pos)
        t = d[pos:e].decode().split()
        pos = e + 1
        if t and not t[0].startswith("#"):
            h[t[0]] = t[1:]
            if t[0] == "DATA":
                break
    names, sizes, types, counts = h["FIELDS"], [int(x) for x in h["SIZE"]], h["TYPE"], [int(x) for x in h["COUNT"]]
    n = int(h["POINTS"][0])
    rows = []
    if h["DATA"][0] == "ascii":
        for line in d[pos:].decode().split("\n")[:n]:
            tk, k, row = line.split(), 0, {}
            for nm, sz, ty, ct in zip(names, sizes, types, counts):
                row[nm] = (tk[k], ty, sz)
                k += ct
            rows.append(row)
    else:
        rs = sum(s * c for s, c in zip(sizes, counts))
        if len(d) - pos != rs * n:
            raise GenError("pcd binary size")
        for i in range(n):
            b, row = pos + i * rs, {}
            for nm, sz, ty, ct in zip(names, sizes, types, counts):
                row[nm] = (d[b:b + sz], ty, sz)
                b += sz * ct
            rows.append(row)
    pts = []
    for row in rows:
        def num(k):
            raw, ty, sz = row[k]
            if isinstance(raw, str):
                return float(raw)
            return struct.unpack("<" + {("F", 4): "f", ("U", 4): "I", ("U", 1): "B"}[(ty, sz)], raw)[0]

        def bits(k):
            raw, ty, sz = row[k]
            if ty == "F":
                f = float(raw) if isinstance(raw, str) else struct.unpack("<f", raw)[0]
                return struct.unpack("<I", struct.pack("<f", f))[0]
            return int(raw) if isinstance(raw, str) else struct.unpack("<I", raw)[0]

        c = None
        if "rgba" in row:
            b = bits("rgba")
            c = [(b >> 16) & 255, (b >> 8) & 255, b & 255, b >> 24]
        elif "rgb" in row:
            b = bits("rgb")
            c = [(b >> 16) & 255, (b >> 8) & 255, b & 255, 255]
        nr = [num("normal_x"), num("normal_y"), num("normal_z")] if "normal_x" in row else None
        pts.append(vk([num("x"), num("y"), num("z")], c, nr))
    return {"verts": [], "polys": [], "points": pts, "nodes": None, "materials": None}


def r_xyz(path):
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    cols = None
    if not lines[0].replace(",", " ").split()[0].replace(".", "").replace("-", "").isdigit():
        cols = lines.pop(0).split(",")
    rows = [[float(x) for x in ln.replace(",", " ").split()] for ln in lines]
    cols = cols or ["x", "y", "z", "r", "g", "b", "nx", "ny", "nz"][:len(rows[0])]
    big = max((v for r in rows for c, v in zip(cols, r) if c in ("r", "g", "b")), default=0) > 1.0
    pts = []
    for r in rows:
        g = dict(zip(cols, r))
        c = None
        if "r" in g:
            c = [int(math.floor((g[k] if big else g[k] * 255) + 0.5)) for k in "rgb"] + [255]
        n = [g["nx"], g["ny"], g["nz"]] if "nx" in g else None
        pts.append(vk([g["x"], g["y"], g["z"]], c, n))
    return {"verts": [], "polys": [], "points": pts, "nodes": None, "materials": None}


def r_off(path):
    toks = [ln.split("#")[0].split() for ln in path.read_text().splitlines()]
    toks = [t for t in toks if t]
    head = toks.pop(0)[0]
    nv, nf = int(toks[0][0]), int(toks[0][1])
    toks.pop(0)
    hasn, hasc = "N" in head[:-3], "C" in head[:-3]
    verts = []
    for t in toks[:nv]:
        p, k, n, c = [float(x) for x in t[:3]], 3, None, None
        if hasn:
            n = [float(x) for x in t[k:k + 3]]
            k += 3
        if hasc:
            c = [int(x) for x in t[k:k + 4]]
        verts.append(vk(p, c, n))
    polys = [[verts[int(i)]["p"] for i in t[1:1 + int(t[0])]] for t in toks[nv:nv + nf]]
    return {"verts": verts, "polys": polys, "points": [], "nodes": None, "materials": None}


READERS = {"gltf": r_gltf, "obj": r_obj, "stl": r_stl, "ply": r_ply, "las": r_las, "pcd": r_pcd, "xyz": r_xyz,
           "off": r_off}


# ------------------------------------------------------------------ comparison (self-check)
def rk(p):
    return tuple(int(math.floor(c * 100 + 0.5)) for c in p)


def tkey(t):
    ks = [rk(p) for p in t]
    i = ks.index(min(ks))
    return tuple(ks[i:] + ks[:i])


def near(a, b, tol):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def check_entry(e, got, root):
    rel = e["path"]

    def fail(msg):
        raise GenError("%s: %s" % (rel, msg))

    exp = Counter()
    gtris = [t for poly in got["polys"] for t in fan(poly)]
    for poly in e["polygons"]:
        for t in fan(poly):
            exp[tkey(t)] += 1
    gc = Counter(tkey(t) for t in gtris)
    for poly in e["polygons"]:
        if len(poly) == 4:
            a, b, c, d = poly
            t1, t2, u1, u2 = (a, b, c), (a, c, d), (b, c, d), (b, d, a)
            if gc[tkey(u1)] and gc[tkey(u2)] and not (gc[tkey(t1)] and gc[tkey(t2)]):
                exp[tkey(t1)] -= 1
                exp[tkey(t2)] -= 1
                exp[tkey(u1)] += 1
                exp[tkey(u2)] += 1
    exp = +exp
    if exp != gc:
        fail("triangle sets differ; first missing %s, first extra %s" % (
            next(iter((exp - gc).keys()), None), next(iter((gc - exp).keys()), None)))
    tol = e["position_tolerance"]
    if len(gtris) != e["triangle_count"]:
        fail("triangle count")
    if len(got["points"]) != e["point_count"]:
        fail("point count %d != %d" % (len(got["points"]), e["point_count"]))
    for what, glist, elist in (("vertex", got["verts"], e["vertices"]), ("point", got["points"], e["points"])):
        for g in glist:
            m = next((x for x in elist if near(g["p"], x["p"], tol)), None)
            if m is None:
                fail("%s %s has no expected match" % (what, g["p"]))
            if m["c"] is not None:
                if g["c"] is None or any(abs(a - b) > 1 for a, b in zip(g["c"], m["c"])):
                    fail("%s %s colour %s != %s" % (what, g["p"], g["c"], m["c"]))
            if m["n"] is not None:
                if g["n"] is None or not near(g["n"], m["n"], 1e-3):
                    fail("%s %s normal %s != %s" % (what, g["p"], g["n"], m["n"]))
            if m["uv"] is not None and (g["uv"] is None or not near(g["uv"], m["uv"], 1e-5)):
                fail("%s %s uv" % (what, g["p"]))
        for x in elist:
            if not any(near(g["p"], x["p"], tol) for g in glist):
                fail("expected %s %s missing" % (what, x["p"]))
    allp = [v["p"] for v in got["verts"]] + [p["p"] for p in got["points"]]
    for i in range(3):
        if abs(min(p[i] for p in allp) - e["world_bounds"]["min"][i]) > tol or \
                abs(max(p[i] for p in allp) - e["world_bounds"]["max"][i]) > tol:
            fail("bounds axis %d" % i)
    if "triangle_normals" in e:
        lookup = {tkey(t): n for t, n in zip(e["triangles"], e["triangle_normals"])}
        for t, n in zip(got["polys"], got["tri_normals"]):
            if not near(n, lookup[tkey(t)], 1e-3):
                fail("triangle normal")
    if e.get("node_count") is not None and got["nodes"] != e["node_count"]:
        fail("node count %s != %s" % (got["nodes"], e["node_count"]))
    if e.get("materials") and got["materials"]:
        for gm, em in zip(got["materials"], e["materials"]):
            if "kd_srgb8" in em and gm["kd_srgb8"] != em["kd_srgb8"]:
                fail("Kd")
            if "base_color_linear" in em:
                if not near(gm["base_color_linear"], em["base_color_linear"], 1e-6):
                    fail("base colour factor")
                if (em["texture"] is None) != (gm["texture"] is None):
                    fail("texture presence")
                if em["texture"] and (gm["texture"]["rgba8"] != em["texture"]["rgba8"]
                                      or gm["texture"]["width"] != em["texture"]["width"]):
                    fail("texture pixels")
    elif e.get("materials") and not got["materials"]:
        fail("materials missing")


def self_check(pk_):
    for e in pk_.entries:
        got = READERS[e["family"]](pk_.out / e["path"])
        check_entry(e, got, pk_.out)
    for t in pk_.truncated:
        src = pk_.sizes[t["source"]]
        if not 0 < t["cut_at"] < max(src, 1) + 4096:
            raise GenError("bad truncation record " + t["path"])


# ------------------------------------------------------------------ main
SCHEMA = {
    "path": "file relative to the pack directory",
    "family": "gltf | obj | stl | ply | las | pcd | xyz | off (glb and gltf share `gltf`, csv is `xyz`)",
    "kind": "mesh | points | scene",
    "encoding": "encoding notes", "color_rule": "how stored colour maps to the expected sRGB8 colour",
    "position_tolerance": "world units (1e-5; LAS 0.0011)",
    "vertices": "[{p, c(RGBA8|null), n(unit|null), uv|null}] world-space mesh vertex instances "
                "(a vertex may be duplicated by the importer; every expected one must appear)",
    "polygons": "world-space polygons (3 or 4 positions, oriented); a quad accepts either fan diagonal",
    "triangles": "polygons fan-triangulated at vertex 0, oriented",
    "points": "[{p, c, n, uv}] world positions (LAS: origin included)",
    "triangle_count/point_count": "expected counts", "node_count/nodes": "glTF only: node list with TRS and world matrix",
    "materials": "glTF: [{base_color_linear, texture{width,height,rgba8}|null}]; OBJ: [{kd_srgb8}]",
    "world_bounds": "{min, max} over all vertices and points",
    "truncate_at/truncate_file": "binary families: byte offset strictly inside the payload of truncate_file",
    "triangle_normals": "STL only: per-triangle normals aligned with `triangles`",
}


def main():
    ap = argparse.ArgumentParser(description="Generate the independent F import/export pack")
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--holdout-seed", type=int, default=None)
    args = ap.parse_args()
    seed = args.holdout_seed
    if seed is not None and not 0 <= seed < 2 ** 32:
        raise GenError("holdout seed must be a u32")
    out = args.out or root / "assets" / ("f_pack" if seed is None else "f_pack_holdout_%d" % seed)
    out.mkdir(parents=True, exist_ok=True)
    m = Model(seed)
    pk_ = Pack(out)
    write_gltf_family(pk_, m)
    write_obj_family(pk_, m)
    write_stl_family(pk_, m)
    write_ply_family(pk_, m)
    write_las_family(pk_, m)
    write_pcd_family(pk_, m)
    write_xyz_family(pk_, m)
    write_off_family(pk_, m)
    self_check(pk_)
    manifest = {"version": 1, "generator": "tools/gen_f_pack.py", "holdout": m.holdout_info(),
                "schema": SCHEMA, "files": pk_.entries, "truncated": pk_.truncated}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote manifest.json: %d files, %d truncated copies, self-check passed"
          % (len(pk_.entries), len(pk_.truncated)))


if __name__ == "__main__":
    try:
        main()
    except (GenError, AssertionError, KeyError, ValueError, OSError, IndexError, struct.error) as exc:
        print("error: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        sys.exit(1)
