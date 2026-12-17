"""Pure-Python MuJoCo & analytic-primitive exporter for `jig` models.

Converts any `jig.Model` into a deterministic `MujocoAsset` composed of exact
analytic `MujocoBox` / `MujocoCylinder` primitives and exact per-part convex
`MujocoHull` vertex clouds (no external convex decomposition needed), plus
named `MujocoSlot` frames and articulated `MujocoJoint` specs (`hinge`/`slide`).

Zero hard `mujoco` dependency: MJCF XML and JSON export work with pure NumPy;
`to_mjspec()` imports `mujoco` lazily only when called.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Literal
import xml.etree.ElementTree as ET

import numpy as np

from . import _plane, glb as _glb
from .scene import Model, PlacedPut

UpAxis = Literal["z", "y"]

# Right-handed rotation mapping jig (+X right, +Y up, +Z front)
# to MuJoCo / Ribcage (+X right, +Y front, +Z up): p' = (-x, z, y), det = +1.
_R_Z_FROM_Y = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
_R_IDENTITY = np.eye(3, dtype=np.float64)


def _up_rotation(up: UpAxis) -> np.ndarray:
    if up == "z":
        return _R_Z_FROM_Y
    if up == "y":
        return _R_IDENTITY
    raise ValueError(f"up must be 'z' or 'y', got {up!r}")


def _clean_float(v: float, decimals: int = 6) -> float:
    r = round(float(v), decimals)
    return 0.0 if r == 0.0 else r


def _vec3(arr: np.ndarray, decimals: int = 6) -> tuple[float, float, float]:
    return (_clean_float(arr[0], decimals), _clean_float(arr[1], decimals), _clean_float(arr[2], decimals))


def _mat_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 right-handed rotation matrix to a deterministic unit `(x, y, z, w)` quaternion."""
    m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    # Canonical hemisphere: prefer w > 0; for 180-deg rotations (w ~ 0), first non-zero component > 0.
    if w < -1e-12 or (abs(w) <= 1e-12 and next((c for c in (x, y, z) if abs(c) > 1e-12), 1.0) < 0.0):
        x, y, z, w = -x, -y, -z, -w
    if abs(x) < 1e-9 and abs(y) < 1e-9 and abs(z) < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    # Quantize before final normalization for cross-platform determinism while keeping exact float64 unit length.
    qx = 0.0 if abs(x) < 1e-12 else round(x, 9)
    qy = 0.0 if abs(y) < 1e-12 else round(y, 9)
    qz = 0.0 if abs(z) < 1e-12 else round(z, 9)
    qw = 0.0 if abs(w) < 1e-12 else round(w, 9)
    qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qnorm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (
        0.0 if qx == 0.0 else qx / qnorm,
        0.0 if qy == 0.0 else qy / qnorm,
        0.0 if qz == 0.0 else qz / qnorm,
        0.0 if qw == 0.0 else qw / qnorm,
    )


def _quat_xyzw_to_wxyz(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (q[3], q[0], q[1], q[2])


def _quat_xyzw_to_mat(q: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _basis_with_z(w: np.ndarray) -> np.ndarray:
    """Build a right-handed 3x3 orthonormal basis whose +Z column equals unit vector `w`."""
    z_ax = w / np.linalg.norm(w)
    if float(z_ax[2]) >= 1.0 - 1e-6:
        return np.eye(3, dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(z_ax[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_ax = np.cross(ref, z_ax)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    return np.column_stack((x_ax, y_ax, z_ax))


# All 24 proper right-handed signed axis permutations `(perm, signs)` of an oriented box.
_BOX_SYMMETRIES: tuple[tuple[tuple[int, int, int], tuple[float, float, float]], ...] = (
    ((0, 1, 2), (1.0, 1.0, 1.0)),
    ((0, 1, 2), (1.0, -1.0, -1.0)),
    ((0, 1, 2), (-1.0, 1.0, -1.0)),
    ((0, 1, 2), (-1.0, -1.0, 1.0)),
    ((0, 2, 1), (1.0, 1.0, -1.0)),
    ((0, 2, 1), (1.0, -1.0, 1.0)),
    ((0, 2, 1), (-1.0, 1.0, 1.0)),
    ((0, 2, 1), (-1.0, -1.0, -1.0)),
    ((1, 0, 2), (1.0, 1.0, -1.0)),
    ((1, 0, 2), (1.0, -1.0, 1.0)),
    ((1, 0, 2), (-1.0, 1.0, 1.0)),
    ((1, 0, 2), (-1.0, -1.0, -1.0)),
    ((1, 2, 0), (1.0, 1.0, 1.0)),
    ((1, 2, 0), (1.0, -1.0, -1.0)),
    ((1, 2, 0), (-1.0, 1.0, -1.0)),
    ((1, 2, 0), (-1.0, -1.0, 1.0)),
    ((2, 0, 1), (1.0, 1.0, 1.0)),
    ((2, 0, 1), (1.0, -1.0, -1.0)),
    ((2, 0, 1), (-1.0, 1.0, -1.0)),
    ((2, 0, 1), (-1.0, -1.0, 1.0)),
    ((2, 1, 0), (1.0, 1.0, -1.0)),
    ((2, 1, 0), (1.0, -1.0, 1.0)),
    ((2, 1, 0), (-1.0, 1.0, 1.0)),
    ((2, 1, 0), (-1.0, -1.0, -1.0)),
)


def _canonicalize_box(
    R: np.ndarray,
    size: tuple[float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Pick the equivalent right-handed box frame closest to identity (exact identity if axis-aligned)."""
    best_trace = -4.0
    best_perm = (0, 1, 2)
    best_signs = (1.0, 1.0, 1.0)
    for perm, signs in _BOX_SYMMETRIES:
        tr = (
            signs[0] * float(R[0, perm[0]])
            + signs[1] * float(R[1, perm[1]])
            + signs[2] * float(R[2, perm[2]])
        )
        if tr > best_trace + 1e-12:
            best_trace = tr
            best_perm = perm
            best_signs = signs

    R_can = np.column_stack(
        (
            best_signs[0] * R[:, best_perm[0]],
            best_signs[1] * R[:, best_perm[1]],
            best_signs[2] * R[:, best_perm[2]],
        )
    )
    s_can = (size[best_perm[0]], size[best_perm[1]], size[best_perm[2]])
    if (
        float(R_can[0, 0]) >= 1.0 - 1e-6
        and float(R_can[1, 1]) >= 1.0 - 1e-6
        and float(R_can[2, 2]) >= 1.0 - 1e-6
    ):
        R_can = np.eye(3, dtype=np.float64)
    return R_can, s_can


@dataclass(frozen=True)
class MujocoBox:
    """Analytic oriented box primitive (`size` is full extents `(sx, sy, sz)` in meters)."""

    name: str
    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    material: str
    poses: tuple[str, ...] = ()
    kind: Literal["box"] = "box"


@dataclass(frozen=True)
class MujocoCylinder:
    """Analytic oriented cylinder primitive (`height` is full length along local `+Z`)."""

    name: str
    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    radius: float
    height: float
    rgba: tuple[float, float, float, float]
    material: str
    poses: tuple[str, ...] = ()
    kind: Literal["cylinder"] = "cylinder"


@dataclass(frozen=True)
class MujocoHull:
    """Exact per-part convex hull primitive (`vertices` are local `(x, y, z)` points around `pos`)."""

    name: str
    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    vertices: tuple[tuple[float, float, float], ...]
    rgba: tuple[float, float, float, float]
    material: str
    poses: tuple[str, ...] = ()
    kind: Literal["hull"] = "hull"


MujocoGeom = MujocoBox | MujocoCylinder | MujocoHull


@dataclass(frozen=True)
class MujocoSlot:
    """Named attachment slot frame exported from `p.slot(...)`."""

    name: str
    pos: tuple[float, float, float]
    normal: tuple[float, float, float]
    size_uv: tuple[float, float]
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MujocoJoint:
    """Articulated joint exported from `with p.pose(...)` (`hinge` range/ref in deg; `slide` in m)."""

    name: str
    kind: Literal["hinge", "slide"]
    pos: tuple[float, float, float]
    axis: tuple[float, float, float]
    range_min: float
    range_max: float
    initial_at: float = 0.0
    ref: float = 0.0


def _geom_bounds(g: MujocoGeom) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(g.pos, dtype=np.float64)
    R = _quat_xyzw_to_mat(g.quat_xyzw)
    if isinstance(g, MujocoBox):
        he = np.asarray(g.size, dtype=np.float64) * 0.5
        ext = np.abs(R) @ he
        return p - ext, p + ext
    if isinstance(g, MujocoCylinder):
        axis = R[:, 2]
        half_h = 0.5 * g.height
        ext = np.abs(axis) * half_h + np.sqrt(np.clip(1.0 - axis * axis, 0.0, 1.0)) * g.radius
        return p - ext, p + ext
    verts = np.asarray(g.vertices, dtype=np.float64)
    w_verts = verts @ R.T + p
    return w_verts.min(axis=0), w_verts.max(axis=0)


def _geom_to_dict(g: MujocoGeom) -> dict[str, Any]:
    base: dict[str, Any] = {
        "kind": g.kind,
        "name": g.name,
        "pos": list(g.pos),
        "quat_xyzw": list(g.quat_xyzw),
        "rgba": list(g.rgba),
        "material": g.material,
        "poses": list(g.poses),
    }
    if isinstance(g, MujocoBox):
        base["size"] = list(g.size)
    elif isinstance(g, MujocoCylinder):
        base["radius"] = g.radius
        base["height"] = g.height
    else:
        base["vertices"] = [list(v) for v in g.vertices]
    return base


def _geom_from_dict(d: Mapping[str, Any]) -> MujocoGeom:
    kind = d["kind"]
    pos = (float(d["pos"][0]), float(d["pos"][1]), float(d["pos"][2]))
    quat = (float(d["quat_xyzw"][0]), float(d["quat_xyzw"][1]), float(d["quat_xyzw"][2]), float(d["quat_xyzw"][3]))
    rgba = (float(d["rgba"][0]), float(d["rgba"][1]), float(d["rgba"][2]), float(d["rgba"][3]))
    poses = tuple(str(x) for x in d.get("poses", ()))
    if kind == "box":
        sz = (float(d["size"][0]), float(d["size"][1]), float(d["size"][2]))
        return MujocoBox(str(d["name"]), pos, quat, sz, rgba, str(d["material"]), poses)
    if kind == "cylinder":
        return MujocoCylinder(
            str(d["name"]), pos, quat, float(d["radius"]), float(d["height"]), rgba, str(d["material"]), poses
        )
    if kind == "hull":
        verts = tuple((float(v[0]), float(v[1]), float(v[2])) for v in d["vertices"])
        return MujocoHull(str(d["name"]), pos, quat, verts, rgba, str(d["material"]), poses)
    raise ValueError(f"Unknown MujocoGeom kind: {kind!r}")


def _fmt_floats(vals: tuple[float, ...] | list[float], sig: int = 6) -> str:
    return " ".join(f"{v:.{sig}g}" for v in vals)


@dataclass(frozen=True)
class MujocoAsset:
    """Deterministic primitive + convex-hull representation of a `jig.Model` for MuJoCo & sim engines."""

    name: str
    digest: str
    up: UpAxis
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    geoms: tuple[MujocoGeom, ...]
    slots: tuple[MujocoSlot, ...] = ()
    joints: tuple[MujocoJoint, ...] = ()

    @property
    def size(self) -> tuple[float, float, float]:
        return (
            _clean_float(self.bounds_max[0] - self.bounds_min[0]),
            _clean_float(self.bounds_max[1] - self.bounds_min[1]),
            _clean_float(self.bounds_max[2] - self.bounds_min[2]),
        )

    @property
    def counts(self) -> dict[str, int]:
        n_box = sum(1 for g in self.geoms if isinstance(g, MujocoBox))
        n_cyl = sum(1 for g in self.geoms if isinstance(g, MujocoCylinder))
        n_hull = sum(1 for g in self.geoms if isinstance(g, MujocoHull))
        return {"box": n_box, "cylinder": n_cyl, "hull": n_hull, "total": len(self.geoms)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "jig.mujoco.v1",
            "name": self.name,
            "digest": self.digest,
            "up": self.up,
            "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
            "geoms": [_geom_to_dict(g) for g in self.geoms],
            "slots": [
                {
                    "name": s.name,
                    "pos": list(s.pos),
                    "normal": list(s.normal),
                    "size_uv": list(s.size_uv),
                    **({"extras": s.extras} if s.extras else {}),
                }
                for s in self.slots
            ],
            "joints": [
                {
                    "name": j.name,
                    "kind": j.kind,
                    "pos": list(j.pos),
                    "axis": list(j.axis),
                    "range_min": j.range_min,
                    "range_max": j.range_max,
                    "initial_at": j.initial_at,
                    "ref": j.ref,
                }
                for j in self.joints
            ],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MujocoAsset:
        fmt = data.get("format")
        if fmt != "jig.mujoco.v1":
            raise ValueError(f"Unsupported MujocoAsset format: {fmt!r}")
        geoms = tuple(_geom_from_dict(g) for g in data.get("geoms", ()))
        slots = tuple(
            MujocoSlot(
                name=str(s["name"]),
                pos=(float(s["pos"][0]), float(s["pos"][1]), float(s["pos"][2])),
                normal=(float(s["normal"][0]), float(s["normal"][1]), float(s["normal"][2])),
                size_uv=(float(s["size_uv"][0]), float(s["size_uv"][1])),
                extras=dict(s.get("extras", {})),
            )
            for s in data.get("slots", ())
        )
        joints = tuple(
            MujocoJoint(
                name=str(j["name"]),
                kind="slide" if j["kind"] == "slide" else "hinge",
                pos=(float(j["pos"][0]), float(j["pos"][1]), float(j["pos"][2])),
                axis=(float(j["axis"][0]), float(j["axis"][1]), float(j["axis"][2])),
                range_min=float(j["range_min"]),
                range_max=float(j["range_max"]),
                initial_at=float(j.get("initial_at", 0.0)),
                ref=float(j.get("ref", 0.0)),
            )
            for j in data.get("joints", ())
        )
        bmin = data["bounds_min"]
        bmax = data["bounds_max"]
        return cls(
            name=str(data["name"]),
            digest=str(data["digest"]),
            up="y" if data.get("up") == "y" else "z",
            bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            geoms=geoms,
            slots=slots,
            joints=joints,
        )

    @classmethod
    def from_json(cls, text: str) -> MujocoAsset:
        return cls.from_dict(json.loads(text))

    def to_mjcf(
        self,
        *,
        standalone: bool = True,
        floor_plane: bool = False,
        articulated: bool = True,
    ) -> str:
        """Serialize this asset to clean, human-readable MJCF XML.

        Args:
            standalone: Include `<statistic>` camera hint and overhead `<light>`.
            floor_plane: Include a static ground plane when `standalone=True`.
            articulated: When `True` (default), emit child `<body>` + `<joint>` elements for
                `with p.pose(...)` hinges/slides. Set `False` to bake all geoms statically into
                the root body (zero physics DOFs).
        """
        root = ET.Element("mujoco", {"model": self.name})
        ET.SubElement(root, "compiler", {"angle": "degree"})
        if standalone:
            cx = 0.5 * (self.bounds_min[0] + self.bounds_max[0])
            cy = 0.5 * (self.bounds_min[1] + self.bounds_max[1])
            cz = 0.5 * (self.bounds_min[2] + self.bounds_max[2])
            ext = max(1.0, math.hypot(*self.size) * 1.1)
            ET.SubElement(root, "statistic", {"center": _fmt_floats((cx, cy, cz)), "extent": f"{ext:.4g}"})

        hulls = [g for g in self.geoms if isinstance(g, MujocoHull)]
        if hulls:
            asset_el = ET.SubElement(root, "asset")
            for h in hulls:
                flat = " ".join(f"{v[0]:.6g} {v[1]:.6g} {v[2]:.6g}" for v in h.vertices)
                ET.SubElement(asset_el, "mesh", {"name": f"{h.name}_mesh", "vertex": flat})

        worldbody = ET.SubElement(root, "worldbody")
        if standalone:
            ET.SubElement(worldbody, "light", {"pos": "0 0 3", "dir": "0 0 -1", "directional": "true"})
            if floor_plane:
                ET.SubElement(
                    worldbody,
                    "geom",
                    {"name": "floor", "type": "plane", "size": "0 0 0.05", "rgba": "0.28 0.31 0.35 1"},
                )

        body_el = ET.SubElement(worldbody, "body", {"name": self.name})
        joint_by_name = {j.name: j for j in self.joints}
        pose_bodies: dict[str, ET.Element] = {}

        def _append_geom(parent: ET.Element, g: MujocoGeom) -> None:
            attrs: dict[str, str] = {
                "name": g.name,
                "pos": _fmt_floats(g.pos),
                "quat": _fmt_floats(_quat_xyzw_to_wxyz(g.quat_xyzw), sig=9),
                "rgba": _fmt_floats(g.rgba),
            }
            if isinstance(g, MujocoBox):
                attrs["type"] = "box"
                attrs["size"] = _fmt_floats((0.5 * g.size[0], 0.5 * g.size[1], 0.5 * g.size[2]))
            elif isinstance(g, MujocoCylinder):
                attrs["type"] = "cylinder"
                attrs["size"] = _fmt_floats((g.radius, 0.5 * g.height))
            else:
                attrs["type"] = "mesh"
                attrs["mesh"] = f"{g.name}_mesh"
            ET.SubElement(parent, "geom", attrs)

        for g in self.geoms:
            pose_key = g.poses[-1] if (articulated and g.poses and g.poses[-1] in joint_by_name) else None
            if pose_key is None:
                _append_geom(body_el, g)
                continue
            if pose_key not in pose_bodies:
                j = joint_by_name[pose_key]
                sub_body = ET.SubElement(body_el, "body", {"name": f"{self.name}_{pose_key}"})
                j_attrs: dict[str, str] = {
                    "name": f"{self.name}_{j.name}",
                    "type": j.kind,
                    "pos": _fmt_floats(j.pos),
                    "axis": _fmt_floats(j.axis),
                    "damping": "0.4",
                }
                if j.range_max > j.range_min + 1e-6:
                    j_attrs["limited"] = "true"
                    j_attrs["range"] = _fmt_floats((j.range_min, j.range_max))
                if abs(j.ref) > 1e-6:
                    j_attrs["ref"] = f"{j.ref:.6g}"
                ET.SubElement(sub_body, "joint", j_attrs)
                pose_bodies[pose_key] = sub_body
            _append_geom(pose_bodies[pose_key], g)

        for idx, s in enumerate(self.slots):
            sx = max(0.01, 0.5 * s.size_uv[0]) if s.size_uv[0] > 0 else 0.02
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": f"slot_{s.name}_{idx}",
                    "pos": _fmt_floats(s.pos),
                    "size": f"{min(sx, 0.03):.4g}",
                    "group": "4",
                    "rgba": "0.2 0.85 0.45 0.6",
                },
            )

        ET.indent(root, space="  ")
        return ET.tostring(root, encoding="unicode") + "\n"


# ---------------------------------------------------------------------------
# Half-space convex subtraction & analytic primitive recognition
# ---------------------------------------------------------------------------


def _rot_planes(planes: list[tuple[Any, ...]], R: np.ndarray) -> list[tuple[Any, ...]]:
    return [(R @ np.asarray(n, dtype=np.float64), float(d), st, sm) for n, d, st, sm in planes]


def _part_aabb(planes: list[tuple[Any, ...]]) -> tuple[np.ndarray, np.ndarray] | None:
    faces, bounded = _plane._faces_bounded(planes)
    if not bounded or not faces:
        return None
    pts = np.array([pt for _, poly in faces for pt in poly], dtype=np.float64)
    return pts.min(axis=0), pts.max(axis=0)


def _aabb_overlap(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], eps: float = 1e-6) -> bool:
    return bool(np.all(a[0] <= b[1] + eps) and np.all(b[0] <= a[1] + eps))


def _prune_planes(planes: list[tuple[Any, ...]], faces: list[tuple[int, list[tuple[float, float, float]]]]) -> list[tuple[Any, ...]]:
    return [planes[idx] for idx, _ in faces]


def _subtract_convex_part(part: list[tuple[Any, ...]], cutter: list[tuple[Any, ...]], cutter_aabb: tuple[np.ndarray, np.ndarray] | None) -> list[list[tuple[Any, ...]]]:
    """Exact convex decomposition of `part \\ cutter` via half-space splitting."""
    pa = _part_aabb(part)
    if pa is None:
        return []
    if cutter_aabb is None or not _aabb_overlap(pa, cutter_aabb):
        return [part]

    # Exact disjointness check: avoid splitting `part` if `part ∩ cutter` is empty.
    inter_faces, inter_bounded = _plane._faces_bounded([*part, *cutter])
    if not inter_bounded or not inter_faces:
        return [part]

    kept: list[list[tuple[Any, ...]]] = []
    rem = list(part)
    for n, d, *_ in cutter:
        n_arr = np.asarray(n, dtype=np.float64)
        outside = [*rem, (-n_arr, -float(d), False, None)]
        out_faces, out_bounded = _plane._faces_bounded(outside)
        if out_bounded and out_faces:
            kept.append(_prune_planes(outside, out_faces))
        rem_next = [*rem, (n_arr, float(d), False, None)]
        in_faces, in_bounded = _plane._faces_bounded(rem_next)
        if not in_bounded or not in_faces:
            break
        rem = _prune_planes(rem_next, in_faces)
    return kept


def _apply_cuts(parts: list[list[tuple[Any, ...]]], cutters: list[list[tuple[Any, ...]]]) -> list[list[tuple[Any, ...]]]:
    current = list(parts)
    for cutter in cutters:
        ca = _part_aabb(cutter)
        if ca is None:
            continue
        nxt: list[list[tuple[Any, ...]]] = []
        for p in current:
            nxt.extend(_subtract_convex_part(p, cutter, ca))
        current = nxt
        if not current:
            break
    return current


def _unique_vertices(faces: list[tuple[int, list[tuple[float, float, float]]]], tol: float = 1e-5) -> np.ndarray:
    seen: dict[tuple[int, int, int], np.ndarray] = {}
    inv = 1.0 / tol
    for _, poly in faces:
        for pt in poly:
            key = (round(pt[0] * inv), round(pt[1] * inv), round(pt[2] * inv))
            if key not in seen:
                seen[key] = np.array(pt, dtype=np.float64)
    if not seen:
        return np.zeros((0, 3), dtype=np.float64)
    return np.stack(list(seen.values()), axis=0)


def _try_box(
    planes: list[tuple[Any, ...]],
    faces: list[tuple[int, list[tuple[float, float, float]]]],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float]] | None:
    """Recognize an exact oriented 6-face rectangular box from its active half-space faces."""
    if len(faces) != 6:
        return None
    active = [(np.asarray(planes[idx][0], dtype=np.float64), float(planes[idx][1])) for idx, _ in faces]
    used = [False] * 6
    pairs: list[tuple[np.ndarray, float, float]] = []
    for i in range(6):
        if used[i]:
            continue
        ni, di = active[i]
        match_j = -1
        for j in range(i + 1, 6):
            if not used[j] and float(np.dot(ni, active[j][0])) < -1.0 + 1e-4:
                match_j = j
                break
        if match_j < 0:
            return None
        used[i] = used[match_j] = True
        pairs.append((ni, di, active[match_j][1]))
    if len(pairs) != 3:
        return None

    axes = [p[0] for p in pairs]
    if (
        abs(float(np.dot(axes[0], axes[1]))) > 1e-4
        or abs(float(np.dot(axes[0], axes[2]))) > 1e-4
        or abs(float(np.dot(axes[1], axes[2]))) > 1e-4
    ):
        return None

    u, d_up, d_un = pairs[0]
    v, d_vp, d_vn = pairs[1]
    w, d_wp, d_wn = pairs[2]
    if float(np.dot(np.cross(u, v), w)) < 0.0:
        w, d_wp, d_wn = -w, d_wn, d_wp

    sx = d_up + d_un
    sy = d_vp + d_vn
    sz = d_wp + d_wn
    if sx <= 1e-6 or sy <= 1e-6 or sz <= 1e-6:
        return None

    center = 0.5 * (d_up - d_un) * u + 0.5 * (d_vp - d_vn) * v + 0.5 * (d_wp - d_wn) * w
    R = np.column_stack((u, v, w))
    R, (sx, sy, sz) = _canonicalize_box(R, (sx, sy, sz))
    return _vec3(center), _mat_to_quat_xyzw(R), (_clean_float(sx), _clean_float(sy), _clean_float(sz))


def _try_cylinder(
    planes: list[tuple[Any, ...]],
    faces: list[tuple[int, list[tuple[float, float, float]]]],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], float, float] | None:
    """Recognize an exact regular cylindrical prism (`N >= 6` side faces + 2 parallel caps)."""
    if len(faces) < 8:
        return None
    active = [(np.asarray(planes[idx][0], dtype=np.float64), float(planes[idx][1]), poly) for idx, poly in faces]

    # Locate the unique opposing pair of cap faces perpendicular to all other side faces.
    cap_pair: tuple[int, int] | None = None
    for i in range(len(active)):
        ni = active[i][0]
        for j in range(i + 1, len(active)):
            if float(np.dot(ni, active[j][0])) >= -1.0 + 1e-4:
                continue
            if all(
                abs(float(np.dot(ni, active[k][0]))) < 1e-4
                for k in range(len(active))
                if k != i and k != j
            ):
                cap_pair = (i, j)
                break
        if cap_pair is not None:
            break
    if cap_pair is None:
        return None

    ci, cj = cap_pair
    w, d_pos, poly_pos = active[ci]
    _, d_neg, _ = active[cj]
    height = d_pos + d_neg
    if height <= 1e-6:
        return None

    side_indices = [k for k in range(len(active)) if k != ci and k != cj]
    if len(side_indices) < 6:
        return None

    cap_pts = np.asarray(poly_pos, dtype=np.float64)
    c_cap = cap_pts.mean(axis=0)
    # Shift center along w to midpoint between caps.
    c_mid = c_cap + (0.5 * (d_pos - d_neg) - float(np.dot(c_cap, w))) * w

    # Check uniform perpendicular distance to every side plane and vertex ring regularity.
    apothems = np.array([active[k][1] - float(np.dot(active[k][0], c_mid)) for k in side_indices], dtype=np.float64)
    mean_a = float(apothems.mean())
    if mean_a <= 1e-5:
        return None
    if float(apothems.max() - apothems.min()) > max(2e-3, 0.03 * mean_a):
        return None

    rel = cap_pts - c_cap
    rel_perp = rel - np.outer(rel @ w, w)
    v_radii = np.linalg.norm(rel_perp, axis=1)
    mean_v = float(v_radii.mean())
    if float(v_radii.max() - v_radii.min()) > max(3e-3, 0.08 * mean_v):
        return None

    # Area-equivalent cylinder radius: exact inverse of `jig.cyl(..., r)` and tight fit for `ngon`.
    n_sides = len(side_indices)
    radius = _clean_float(math.sqrt(n_sides * mean_a * mean_v * math.sin(math.pi / n_sides) / math.pi))
    # Canonicalize cylinder axis sign (largest-magnitude component positive, preferring +Z).
    dom = int(np.argmax(np.abs(w)))
    if float(w[dom]) < 0.0:
        w = -w
    R = _basis_with_z(w)
    return _vec3(c_mid), _mat_to_quat_xyzw(R), radius, _clean_float(height)


def _is_nondegenerate_3d(verts: np.ndarray, tol: float = 1e-5) -> bool:
    """Return True if `(K, 3)` vertices span non-zero 3D volume suitable for a MuJoCo convex hull."""
    if len(verts) < 4:
        return False
    centered = verts - verts.mean(axis=0)
    s = np.linalg.svd(centered, compute_uv=False)
    return bool(len(s) == 3 and float(s[2]) > tol)


def _fit_tight_obb(verts: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float]]:
    """Compute a tight oriented bounding box around `(K, 3)` convex hull vertices."""
    mean = verts.mean(axis=0)
    centered = verts - mean
    cov = centered.T @ centered
    _, eigvecs = np.linalg.eigh(cov)
    R = eigvecs[:, ::-1]
    if float(np.linalg.det(R)) < 0.0:
        R[:, 2] *= -1.0
    local = centered @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    size = np.maximum(hi - lo, 1e-4)
    center = mean + R @ (0.5 * (lo + hi))
    R, (sx, sy, sz) = _canonicalize_box(R, (float(size[0]), float(size[1]), float(size[2])))
    return _vec3(center), _mat_to_quat_xyzw(R), (_clean_float(sx), _clean_float(sy), _clean_float(sz))


def _mat_rgba(model: Model, mat_id: int) -> tuple[float, float, float, float]:
    mat = model.palette.material_of(mat_id)
    return (
        _clean_float(mat.rgb[0] / 255.0, 4),
        _clean_float(mat.rgb[1] / 255.0, 4),
        _clean_float(mat.rgb[2] / 255.0, 4),
        _clean_float(mat.alpha, 4),
    )


def _compute_digest(
    name: str,
    up: UpAxis,
    geoms: tuple[MujocoGeom, ...],
    slots: tuple[MujocoSlot, ...],
    joints: tuple[MujocoJoint, ...],
) -> str:
    payload = {
        "name": name,
        "up": up,
        "geoms": [_geom_to_dict(g) for g in geoms],
        "slots": [
            {"name": s.name, "pos": list(s.pos), "normal": list(s.normal), "size_uv": list(s.size_uv), "extras": s.extras}
            for s in slots
        ],
        "joints": [
            {
                "name": j.name,
                "kind": j.kind,
                "pos": list(j.pos),
                "axis": list(j.axis),
                "range": [j.range_min, j.range_max],
                "at": j.initial_at,
                "ref": j.ref,
            }
            for j in joints
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(b"jig-mj-v1\0" + raw).hexdigest()[:16]


def export_mujoco(
    model: Model,
    *,
    name: str = "model",
    up: UpAxis = "z",
    recognize_cylinders: bool = True,
    allow_hulls: bool = True,
    box_fallback: bool = False,
) -> MujocoAsset:
    """Export a `jig.Model` into a deterministic `MujocoAsset` (boxes, cylinders, convex hulls, slots, joints).

    Args:
        model: Built `jig.Model` instance.
        name: Root asset/body name.
        up: Target up axis: `"z"` (default, MuJoCo/Ribcage Z-up with `+Y` front) or `"y"` (raw jig Y-up).
        recognize_cylinders: Recognize regular prismatic cylinders as analytic `MujocoCylinder`s.
        allow_hulls: Emit exact `MujocoHull` convex vertex clouds for non-box/non-cylinder convex parts.
        box_fallback: If `True` (or when `allow_hulls=False`), approximate non-box/non-cylinder parts
            as tight oriented `MujocoBox`es so the output contains strictly analytic primitives.
    """
    R_up = _up_rotation(up)
    puts: list[PlacedPut] = model.resolved_puts()

    # Pre-rotate all cuts once in target coordinates.
    cuts_by_idx: list[tuple[int, frozenset[int] | None, list[list[tuple[Any, ...]]]]] = []
    for put in puts:
        if put.material_id is None:
            cuts_by_idx.append((put.index, put.cut_of, [_rot_planes(c, R_up) for c in put.parts]))

    geoms: list[MujocoGeom] = []
    geom_counter = 0
    use_hulls = allow_hulls and not box_fallback

    for put in puts:
        if put.material_id is None or put.mark:
            continue
        rgba = _mat_rgba(model, put.material_id)
        mat_name = put.material_name or "body"
        rotated_parts = [_rot_planes(p, R_up) for p in put.parts]

        # Apply any later cuts targeting this put.
        applicable_cutters: list[list[tuple[Any, ...]]] = []
        for c_idx, c_of, c_parts in cuts_by_idx:
            if c_idx > put.index and (c_of is None or put.index in c_of):
                applicable_cutters.extend(c_parts)
        if applicable_cutters:
            rotated_parts = _apply_cuts(rotated_parts, applicable_cutters)

        for planes in rotated_parts:
            faces, bounded = _plane._faces_bounded(planes)
            if not bounded or not faces:
                continue
            gname = f"{name}_{mat_name}_{geom_counter}"
            geom_counter += 1

            box_hit = _try_box(planes, faces)
            if box_hit is not None:
                pos, quat, size = box_hit
                geoms.append(MujocoBox(gname, pos, quat, size, rgba, mat_name, put.poses))
                continue

            if recognize_cylinders:
                cyl_hit = _try_cylinder(planes, faces)
                if cyl_hit is not None:
                    pos, quat, rad, height = cyl_hit
                    geoms.append(MujocoCylinder(gname, pos, quat, rad, height, rgba, mat_name, put.poses))
                    continue

            verts = _unique_vertices(faces)
            if not _is_nondegenerate_3d(verts):
                continue
            if use_hulls:
                center = verts.mean(axis=0)
                local_verts = tuple(_vec3(v - center) for v in verts)
                geoms.append(MujocoHull(gname, _vec3(center), (0.0, 0.0, 0.0, 1.0), local_verts, rgba, mat_name, put.poses))
            else:
                pos, quat, size = _fit_tight_obb(verts)
                geoms.append(MujocoBox(gname, pos, quat, size, rgba, mat_name, put.poses))

    # Export organic QuadCage sculpts as convex hulls (or tight OBBs under box_fallback).
    for cage, mat_spec, smooth, _line in model.sculpts:
        pos_arr, _, pnt_arr, tri_arr = cage.to_mesh(mat_spec, model.palette, smooth=smooth)
        if len(pos_arr) < 4 or len(tri_arr) == 0:
            continue
        mat_id = int(pnt_arr[tri_arr[0, 0]]) if len(pnt_arr) else 1
        mat_name = model.palette.name_of(mat_id)
        rgba = _mat_rgba(model, mat_id)
        w_pts = np.asarray(pos_arr, dtype=np.float64) @ R_up.T
        if not _is_nondegenerate_3d(w_pts):
            continue
        gname = f"{name}_{mat_name}_{geom_counter}"
        geom_counter += 1
        if use_hulls:
            center = w_pts.mean(axis=0)
            # Deduplicate vertices cleanly at 1 mm resolution for compact MJCF convex hulls.
            uniq = {
                (round(float(v[0]) * 1000), round(float(v[1]) * 1000), round(float(v[2]) * 1000)): v
                for v in (w_pts - center)
            }
            dedup_arr = np.array(list(uniq.values()), dtype=np.float64)
            if not _is_nondegenerate_3d(dedup_arr):
                dedup_arr = w_pts - center
            local_verts = tuple(_vec3(v) for v in dedup_arr)
            geoms.append(MujocoHull(gname, _vec3(center), (0.0, 0.0, 0.0, 1.0), local_verts, rgba, mat_name, ()))
        else:
            pos, quat, size = _fit_tight_obb(w_pts)
            geoms.append(MujocoBox(gname, pos, quat, size, rgba, mat_name, ()))

    # Export declared slots in target coordinates.
    slots: list[MujocoSlot] = []
    for entry in model.named:
        nm, at_raw, nor_raw, sz_raw, ex = _glb._unpack_slot(entry)
        at_v = R_up @ np.asarray(at_raw, dtype=np.float64)
        nor_v = R_up @ np.asarray(nor_raw, dtype=np.float64)
        nlen = float(np.linalg.norm(nor_v))
        if nlen > 1e-12:
            nor_v = nor_v / nlen
        sz_arr = np.asarray(sz_raw, dtype=np.float64).reshape(-1)
        slots.append(
            MujocoSlot(
                name=str(nm),
                pos=_vec3(at_v),
                normal=_vec3(nor_v),
                size_uv=(_clean_float(float(sz_arr[0])), _clean_float(float(sz_arr[1]))),
                extras=dict(ex) if ex else {},
            )
        )

    # Export articulated pose joints in target coordinates.
    joints: list[MujocoJoint] = []
    for jname, spec in model.pose_specs.items():
        pos_v = R_up @ np.asarray(spec["pos"], dtype=np.float64)
        axis_v = R_up @ np.asarray(spec["axis"], dtype=np.float64)
        alen = float(np.linalg.norm(axis_v))
        if alen > 1e-12:
            axis_v = axis_v / alen
        lo, hi = float(spec["range"][0]), float(spec["range"][1])
        at_val = float(spec.get("at", 0.0))
        ref_val = float(spec.get("ref", lo + (hi - lo) * at_val))
        joints.append(
            MujocoJoint(
                name=jname,
                kind="slide" if spec["kind"] == "slide" else "hinge",
                pos=_vec3(pos_v),
                axis=_vec3(axis_v),
                range_min=_clean_float(min(lo, hi)),
                range_max=_clean_float(max(lo, hi)),
                initial_at=_clean_float(at_val),
                ref=_clean_float(ref_val),
            )
        )

    geoms_t = tuple(geoms)
    slots_t = tuple(slots)
    joints_t = tuple(joints)
    if geoms_t:
        lo_all = np.min([_geom_bounds(g)[0] for g in geoms_t], axis=0)
        hi_all = np.max([_geom_bounds(g)[1] for g in geoms_t], axis=0)
        bmin, bmax = _vec3(lo_all), _vec3(hi_all)
    else:
        bmin, bmax = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    digest = _compute_digest(name, up, geoms_t, slots_t, joints_t)
    return MujocoAsset(
        name=name,
        digest=digest,
        up=up,
        bounds_min=bmin,
        bounds_max=bmax,
        geoms=geoms_t,
        slots=slots_t,
        joints=joints_t,
    )


def write_mjcf(
    path: str | os.PathLike[str],
    asset: MujocoAsset,
    *,
    standalone: bool = True,
    floor_plane: bool = False,
    articulated: bool = True,
) -> int:
    """Write `asset.to_mjcf(...)` to `path` and return bytes written."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = asset.to_mjcf(standalone=standalone, floor_plane=floor_plane, articulated=articulated)
    dest.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def write_mujoco_json(path: str | os.PathLike[str], asset: MujocoAsset, *, indent: int | None = 2) -> int:
    """Write `asset.to_json(...)` to `path` and return bytes written."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = asset.to_json(indent=indent) + "\n"
    dest.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def to_mjspec(
    asset: MujocoAsset,
    *,
    standalone: bool = True,
    floor_plane: bool = False,
    articulated: bool = True,
) -> Any:
    """Compile a `MujocoAsset` into a `mujoco.MjSpec` (lazily imports optional `mujoco`)."""
    try:
        import mujoco  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "jig.mujoco.to_mjspec requires the optional `mujoco` package (`pip install 'jig3d[mujoco]'`)."
        ) from exc
    return mujoco.MjSpec.from_string(
        asset.to_mjcf(standalone=standalone, floor_plane=floor_plane, articulated=articulated)
    )


__all__ = [
    "MujocoAsset",
    "MujocoBox",
    "MujocoCylinder",
    "MujocoGeom",
    "MujocoHull",
    "MujocoJoint",
    "MujocoSlot",
    "UpAxis",
    "export_mujoco",
    "to_mjspec",
    "write_mjcf",
    "write_mujoco_json",
]
