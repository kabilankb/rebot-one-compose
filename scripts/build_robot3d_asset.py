#!/usr/bin/env python3
"""Build teleop/static/robot3d/b601.bin, the simplified reBot B601-RS model the dashboard's 3D view draws.

Inputs (both from Seeed Studio's MIT-licensed reBot releases):
  --urdf   00-arm-rs_asm-v3.urdf  (github.com/Seeed-Projects/lerobot-robot-seeed-b601, assets/)
  --usd    geometries.usd          the same part meshes as USD (converted from
                                   github.com/Seeed-Projects/reBot-Isaacsim urdf/00-arm-rs_asm-v3/meshes)
           or --meshes <dir of the original .STL files>

The source meshes are about 1 M triangles (66 MB of STL). Each part is simplified by vertex
clustering to a shared grid size chosen so the whole arm is about --triangles triangles.

File layout: b"RB3D" | uint32 json_len | json (padded to 4 bytes) | float32 xyz[] | uint32 indices[]
json: {"links": {name: [{"color": [r,g,b], "v0", "vn", "i0", "in"}]}, "joints": [{name, type, parent, child,
       xyz, rpy, axis, lower, upper}], "root": "base_link", "source": ...}

Needs numpy; --usd also needs pxr (usd-core, or any Isaac Sim / Isaac Lab Python).
"""
import argparse
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# The URDF gives every part the same grey; colour the parts the way the real arm looks.
COLORS = {"green": (0.74, 0.85, 0.22), "black": (0.09, 0.09, 0.10), "motor": (0.14, 0.15, 0.16),
          "cnc": (0.80, 0.81, 0.83), "pla": (0.09, 0.09, 0.10), "": (0.62, 0.64, 0.66)}


def color_for(name: str):
    for key in ("green", "black", "motor", "cnc", "pla"):
        if key in name:
            return COLORS[key]
    return COLORS[""]


def parse_urdf(path: Path):
    root = ET.fromstring(path.read_text().replace("\r", ""))
    links = {}
    for link in root.findall("link"):
        parts = [Path(v.find("geometry/mesh").get("filename")).stem for v in link.findall("visual")]
        if len(parts) > 1:  # some releases list the merged link mesh as well as its parts
            parts = [p for p in parts if p != link.get("name")]
        links[link.get("name")] = list(dict.fromkeys(parts))
    joints = []
    for j in root.findall("joint"):
        f = lambda el, at, d: [float(x) for x in (j.find(el).get(at, d) if j.find(el) is not None else d).split()]
        lim = j.find("limit")
        joints.append({"name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                       "child": j.find("child").get("link"), "xyz": f("origin", "xyz", "0 0 0"),
                       "rpy": f("origin", "rpy", "0 0 0"), "axis": f("axis", "xyz", "0 0 1"),
                       "lower": float(lim.get("lower")) if lim is not None else 0.0,
                       "upper": float(lim.get("upper")) if lim is not None else 0.0})
    children = {j["child"] for j in joints}
    return links, joints, next(n for n in links if n not in children)


def load_usd(path: Path, names):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(path))
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    out = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.GetName() not in names:
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), np.float64)
        m = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        pts = (np.c_[pts, np.ones(len(pts))] @ m)[:, :3] * scale
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        if not (counts == 3).all():  # fan-triangulate polygons
            tris, o = [], 0
            for c in counts:
                tris += [(idx[o], idx[o + k], idx[o + k + 1]) for k in range(1, c - 1)]
                o += c
            idx = np.asarray(tris)
        out[prim.GetName()] = (pts, idx.reshape(-1, 3))
    return out


def load_stl(folder: Path, names):
    out = {}
    for n in names:
        raw = (folder / f"{n}.STL").read_bytes()
        count = struct.unpack("<I", raw[80:84])[0]
        rec = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=count, offset=84)
        pts = rec["v"].reshape(-1, 3).astype(np.float64)
        out[n] = (pts, np.arange(len(pts)).reshape(-1, 3))
    return out


def cluster(pts, tris, cell):
    """Vertex clustering: one vertex (the mean) per occupied grid cell, degenerate triangles dropped."""
    keys = np.floor(pts / cell).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = inv.max() + 1
    new = np.zeros((n, 3))
    np.add.at(new, inv, pts)
    new /= np.bincount(inv, minlength=n)[:, None]
    t = inv[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    _, first = np.unique(np.sort(t, axis=1), axis=0, return_index=True)
    t = t[np.sort(first)]
    used, remap = np.unique(t, return_inverse=True)
    return new[used], remap.reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", required=True, type=Path)
    ap.add_argument("--usd", type=Path)
    ap.add_argument("--meshes", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "teleop/static/robot3d/b601.bin")
    ap.add_argument("--triangles", type=int, default=90000)
    a = ap.parse_args()
    links, joints, root = parse_urdf(a.urdf)
    names = sorted({p for parts in links.values() for p in parts})
    raw = load_usd(a.usd, names) if a.usd else load_stl(a.meshes, names)
    missing = [n for n in names if n not in raw]
    if missing:
        raise SystemExit(f"meshes not found: {missing}")
    total = sum(len(t) for _, t in raw.values())
    lo, hi = 0.0002, 0.02  # bisect the grid size (m)
    for _ in range(18):
        cell = (lo * hi) ** 0.5
        n = sum(len(cluster(p, t, cell)[1]) for p, t in raw.values())
        lo, hi = (cell, hi) if n > a.triangles else (lo, cell)
    cell = hi
    header = {"links": {}, "joints": joints, "root": root, "cell_m": round(cell, 5),
              "source": "Seeed Studio reBot Arm B601-RS URDF (00-arm-rs_asm-v3), MIT License, simplified"}
    verts, idxs, v0, i0 = [], [], 0, 0
    for link, parts in links.items():
        header["links"][link] = []
        for p in parts:
            pts, tris = cluster(*raw[p], cell)
            header["links"][link].append({"part": p, "color": color_for(p), "v0": v0, "vn": len(pts), "i0": i0, "in": tris.size})
            verts.append(pts.astype("<f4"))
            idxs.append((tris + v0).astype("<u4").reshape(-1))
            v0 += len(pts)
            i0 += tris.size
    js = json.dumps(header, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(b"RB3D" + struct.pack("<I", len(js)) + js + np.concatenate(verts).tobytes() + np.concatenate(idxs).tobytes())
    print(f"{total} -> {i0 // 3} triangles, {v0} vertices, grid {cell * 1000:.2f} mm, {a.out} {a.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
