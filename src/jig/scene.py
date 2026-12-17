"""Unified Model builder combining hard-surface CAD (`Solid`) and organic SubD (`QuadCage`)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
import copy
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any, overload

import numpy as np

from . import _lay, _places, _plane, glb as _glb
from ._features import Features, Part, painted
from .materials import Palette
from .sculpt import QuadCage
from .solid import contains as _solid_contains

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _caller():
    f = sys._getframe(1)
    while f.f_back and os.path.dirname(os.path.abspath(f.f_code.co_filename)) == _PKG_DIR:
        f = f.f_back
    return f


def _rotation(axis, angle):
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _rigid(parts, R, t):
    out = []
    for part in parts:
        q = []
        for n, d, st, sm in part:
            rn = R @ np.asarray(n, float)
            sm = sm if sm is None else (R @ np.asarray(sm[0], float) + t, R @ np.asarray(sm[1], float))
            q.append((rn, float(d + rn @ t), st, sm))
        out.append(q)
    return out


def _about_y(at, turn):
    at_v = np.asarray(at, float)
    if turn % 360 in (0, 180):
        half = turn % 360 == 180
        R = np.diag([-1.0, 1.0, -1.0]) if half else np.eye(3)
        return R, at_v
    R = _rotation(np.array([0.0, 1.0, 0.0]), math.radians(turn))
    return R, at_v


def _xf_painted(entry, R, t):
    kind, what, role = entry
    if kind == "face":
        ftris, fn, fd, host = what
        rn = R @ np.asarray(fn, float)
        return (
            "face",
            (np.asarray(ftris, float) @ R.T + t, rn, float(fd + rn @ t), host),
            role,
        )
    if kind == "cut_of":
        cparts, host_roles = what
        return ("cut_of", (_places.xf_parts(cparts, R, t), host_roles), role)
    return (kind, _places.xf_parts(what, R, t), role)


def _canonical_float(value: float) -> float:
    fv = float(value) + 0.0
    return 0.0 if fv == 0.0 else fv


def _canonical_array(arr, decimals: int = 5) -> np.ndarray:
    out = np.round(np.asarray(arr, dtype=np.float64), decimals)
    out[out == 0.0] = 0.0
    return out.astype("<f4")


@dataclass(frozen=True)
class PlacedPut:
    """One world-space half-space statement resolved from `Model.resolved_puts()`.

    - `index`: 0-based statement order (later entries override earlier ones).
    - `parts`: list of convex polyhedra, each a list of `(n, d, strict, smooth)` half-space planes.
    - `material`: raw material spec passed to `p.put(...)`, or `None` for a boolean cut.
    - `material_id`: resolved `uint16` palette ID (`>= 1`), or `None` for a cut.
    - `material_name`: resolved canonical `Material.name`, or `None` for a cut.
    - `cut_of`: for scoped cuts (`p.cut(..., of=...)`), `frozenset` of target `index` values; `None` for unscoped cuts or solids.
    - `mark`: `True` for 0.3 mm proud `p.mark(...)` surface patches.
    - `poses`: tuple of enclosing `with p.pose(...)` names.
    - `line`: `(filename, lineno)` source provenance.
    """

    index: int
    parts: list[list[tuple]]
    material: object
    material_id: int | None
    material_name: str | None
    cut_of: frozenset[int] | None
    mark: bool
    poses: tuple[str, ...]
    line: tuple[str, int]

    def contains(self, points, *, tol: float = 1e-9) -> np.ndarray:
        """Test whether `(..., 3)` points lie inside this placed put's half-space `parts`."""
        return _solid_contains(self.parts, points, tol=tol)


class Model(Features):
    """Stateful procedural model builder passed as `p` into `def model(p, **knobs):` (or `def shape(p):`)."""

    def __init__(self, laid: bool = True, palette: Palette | None = None, overrides: str | os.PathLike | dict | None = None):
        self.laid = laid
        self.palette = palette if palette is not None else Palette(overrides=overrides)
        self.statements: list[tuple] = []  # (kind, parts, paint, options, (file, line))
        self.sculpts: list[tuple] = []  # (QuadCage, material, smooth, (file, line))
        self.points: list[tuple] = []
        self.pinned: tuple | None = None
        self.triangles: int | None = None  # optional budget
        self.hinges: dict = {}
        self.pose_specs: dict[str, dict] = {}
        self._poses: list[tuple] = []  # (name, part_xf, pt_xf, R, t)
        self._mesh_epoch: int = 0
        self._mesh_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._mesh_cache_key_stored: tuple | None = None
        self._csg_cache = None
        self._csg_cache_key: tuple | None = None
        self._features_init()

    def _invalidate_mesh(self) -> None:
        self._mesh_epoch += 1
        self._mesh_cache = None
        self._mesh_cache_key_stored = None
        self._csg_cache = None
        self._csg_cache_key = None

    def _mesh_cache_key(self) -> tuple:
        return (
            self._mesh_epoch,
            bool(self.laid),
            self.pinned,
            id(self.palette),
            tuple(id(x) for x in self.statements),
            tuple(id(x) for x in self.sculpts),
            tuple(id(x) for x in self.painted),
        )

    def _state(self, kind, solid, paint=None, **options):
        parts = solid.parts if hasattr(solid, "parts") else solid
        for _, move, *_ in reversed(self._poses):
            parts = move(parts)
        f = _caller()
        line = getattr(solid, "line", None) or (f.f_code.co_filename, f.f_lineno)
        options["poses"] = tuple(name for name, *_ in self._poses)
        self.statements.append((kind, parts, paint, options, line))
        self._invalidate_mesh()

    @overload
    def put(self, solid_or_cage: QuadCage, material: Any, smooth: bool = False) -> QuadCage: ...

    @overload
    def put(self, solid_or_cage: Any, material: Any, smooth: bool = False) -> Part: ...

    def put(self, solid_or_cage: Any, material: Any, smooth: bool = False) -> Part | QuadCage:
        """Draw a hard-surface `Solid` (or list of Solids) OR an organic `QuadCage` in `material`."""
        if isinstance(solid_or_cage, QuadCage):
            return self.sculpt(solid_or_cage, material, smooth=smooth)
        return self._draw("put", solid_or_cage, material)

    def sculpt(self, cage: QuadCage, material: Any, smooth: bool = False) -> QuadCage:
        """Emit an organic `QuadCage` into the model, honoring active `with p.on`, `with p.mirror`, and `with p.pose`."""
        f = _caller()
        line = (f.f_code.co_filename, f.f_lineno)
        c = cage
        if self._frames:
            c = c._xf(*self._frames[-1])
        copies = [c]
        for R, t in self._mirrors:
            copies += [x._xf(R, t) for x in copies]
        for _, _, _, R, t in reversed(self._poses):
            copies = [x._xf(R, t) for x in copies]
        for x in copies:
            self.sculpts.append((x, material, smooth, line))
        self._invalidate_mesh()
        return copies[0]

    def cut(
        self,
        solid: Any,
        role: Any = None,
        mouth: float = 0.0,
        of: Part | Iterable[Part] | None = None,
    ) -> Part:
        """Boolean-subtract `solid` from earlier puts (or only `of=` Parts); `mouth` adds a 45° bevel rim."""
        return self._cut(solid, role, mouth, of=of)

    def detail(self, solid: Any, material: Any) -> Part:
        """Alias for `put` (compatibility with scripts distinguishing thin surface details)."""
        return self.put(solid, material)

    def _place_transforms(self, at, turn) -> list[tuple[np.ndarray, np.ndarray]]:
        R, t = _about_y(at, turn)
        if self._frames:
            R_f, t_f = self._frames[-1]
            R, t = R_f @ R, R_f @ t + t_f
        transforms = [(R, t)]
        for R_m, t_m in self._mirrors:
            transforms += [(R_m @ R_i, R_m @ t_i + t_m) for R_i, t_i in transforms]
        for _, _, _, R_p, t_p in reversed(self._poses):
            transforms = [(R_p @ R_i, R_p @ t_i + t_p) for R_i, t_i in transforms]
        return transforms

    def place(
        self,
        sub: Callable[..., Any],
        at: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        turn: float = 0.0,
        **knobs: Any,
    ) -> None:
        """Place a reusable sub-model function `sub(p, **knobs)` at `at`, turned `turn` degrees about Y."""
        child = Model(laid=self.laid, palette=self.palette)
        sub(child, **knobs)
        transforms = self._place_transforms(at, turn)
        outer = tuple(name for name, *_ in self._poses)

        part_maps: list[dict] = [{} for _ in transforms]
        for _, _, _, options, _ in child.statements:
            orig_part = options.get("part")
            if orig_part is not None:
                for pmap in part_maps:
                    pmap.setdefault(orig_part, object())

        for kind, parts, paint, options, line in child.statements:
            orig_part = options.get("part")
            orig_of = options.get("of")
            poses = outer + options["poses"]
            for (R, t), pmap in zip(transforms, part_maps):
                opts = {**options, "poses": poses}
                if orig_part is not None:
                    opts["part"] = pmap[orig_part]
                if orig_of is not None:
                    opts["of"] = tuple(pmap.get(target, target) for target in orig_of)
                self.statements.append((kind, _places.xf_parts(parts, R, t), paint, opts, line))

        for entry in child.painted:
            for R, t in transforms:
                self.painted.append(_xf_painted(entry, R, t))

        for cage, mat, sm, line in child.sculpts:
            for R, t in transforms:
                self.sculpts.append((cage._xf(R, t), mat, sm, line))

        R0, t0 = transforms[0]
        for name, hinge in child.hinges.items():
            self.hinges[name] = None if hinge is None else tuple(R0 @ np.asarray(v, float) + t0 for v in hinge)
        for name, spec in child.pose_specs.items():
            if spec["kind"] == "hinge":
                self.pose_specs[name] = {
                    **spec,
                    "pos": (R0 @ np.asarray(spec["pos"], float) + t0).tolist(),
                    "axis": (R0 @ np.asarray(spec["axis"], float)).tolist(),
                }
            else:
                self.pose_specs[name] = {
                    **spec,
                    "axis": (R0 @ np.asarray(spec["axis"], float)).tolist(),
                }

        for name, v, fits, on in child.points:
            v_arr = np.asarray(v, float)
            for R, t in transforms:
                self.points.append((name, R @ v_arr + t, fits, on))

        for entry in child.named:
            nm, a, m, sz, ex = _glb._unpack_slot(entry)
            a_v = np.asarray(a, float)
            m_v = np.asarray(m, float)
            for R, t in transforms:
                if ex:
                    self.named.append((nm, R @ a_v + t, R @ m_v, sz, copy.deepcopy(ex)))
                else:
                    self.named.append((nm, R @ a_v + t, R @ m_v, sz))

        self._invalidate_mesh()

    @contextmanager
    def pose(
        self,
        name: str,
        hinge: tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray] | None = None,
        turn: tuple[float, float] = (0.0, 0.0),
        at: float = 0.0,
        slide: Sequence[float] | np.ndarray | None = None,
    ) -> Iterator[None]:
        """Articulate everything inside around a hinge line `(a, b)` or along a `slide` vector at parameter `at` in 0..1."""
        if slide is not None:
            self.hinges[name] = None
            slide_v = np.asarray(slide, float)
            slide_len = float(np.linalg.norm(slide_v))
            axis = (slide_v / slide_len) if slide_len > 1e-12 else np.array([0.0, 0.0, 1.0])
            self.pose_specs[name] = {
                "kind": "slide",
                "pos": [0.0, 0.0, 0.0],
                "axis": axis.tolist(),
                "range": [0.0, slide_len],
                "at": float(at),
                "ref": float(slide_len * at),
            }
            t = slide_v * at
            R = np.eye(3)
        else:
            if hinge is None:
                raise ValueError(f"pose({name!r}): pass either hinge=(a, b) or slide=(dx, dy, dz)")
            self.hinges[name] = tuple(np.asarray(v, float) for v in hinge)
            a, b = (np.asarray(v, float) for v in hinge)
            axis_raw = b - a
            axis_len = float(np.linalg.norm(axis_raw))
            axis = (axis_raw / axis_len) if axis_len > 1e-12 else np.array([0.0, 1.0, 0.0])
            ref_deg = float(turn[0] + (turn[1] - turn[0]) * at)
            self.pose_specs[name] = {
                "kind": "hinge",
                "pos": a.tolist(),
                "axis": axis.tolist(),
                "range": [float(turn[0]), float(turn[1])],
                "at": float(at),
                "ref": ref_deg,
            }
            R = _rotation(axis_raw, math.radians(ref_deg))
            t = a - R @ a
        self._poses.append((name, lambda parts: _rigid(parts, R, t), lambda v: R @ np.asarray(v, float) + t, R, t))
        try:
            yield
        finally:
            self._poses.pop()

    def point(
        self,
        name: str,
        at: Sequence[float] | np.ndarray,
        fits: Any = None,
        on: Any = None,
    ) -> None:
        v = np.asarray(at, float)
        if self._frames:
            R, t = self._frames[-1]
            v = R @ v + t
        self._point(name, v, fits, on)

    def _point(self, name: str, v: np.ndarray, fits: Any, on: Any) -> None:
        for _, _, spot, *_ in reversed(self._poses):
            v = spot(v)
        self.points.append((name, v, fits, on))

    def budget(self, n: int) -> None:
        """Declare a target triangle budget for this model."""
        self.triangles = int(n)

    def box(self, lo: Sequence[float] | np.ndarray, hi: Sequence[float] | np.ndarray) -> None:
        """Pin the CSG bounding box to `lo..hi`."""
        self.pinned = (tuple(lo), tuple(hi))
        self._invalidate_mesh()

    def _resolve_cut_of(self) -> dict[int, frozenset[int]]:
        by_part: dict = {}
        cut_of: dict[int, tuple] = {}
        for idx, (_, _, _, options, _) in enumerate(self.statements):
            part = options.get("part")
            if part is not None:
                by_part.setdefault(part, []).append(idx)
            if options.get("of") is not None:
                cut_of[idx] = options["of"]
        if not cut_of:
            return {}
        missing = [t for targets in cut_of.values() for t in targets if t not in by_part]
        if missing:
            raise ValueError(f"cut(of=...) target was not drawn in this model: {missing[0]!r}")
        return {c: frozenset(i for p in targets for i in by_part[p]) for c, targets in cut_of.items()}

    def resolved_puts(self) -> list[PlacedPut]:
        """Return world-space placed half-space puts/cuts with resolved material IDs and scoped `cut_of` indices."""
        resolved_cut_of = self._resolve_cut_of()
        out: list[PlacedPut] = []
        for idx, (_, parts, paint, options, line) in enumerate(self.statements):
            if paint is None:
                mat_id, mat_name = None, None
            elif isinstance(paint, (int, np.integer)):
                mat_id = int(paint)
                mat_name = self.palette.name_of(mat_id)
            else:
                mat_id, mat = self.palette.resolve(paint)
                mat_name = mat.name
            out.append(
                PlacedPut(
                    index=idx,
                    parts=parts,
                    material=paint,
                    material_id=mat_id,
                    material_name=mat_name,
                    cut_of=resolved_cut_of.get(idx),
                    mark=bool(options.get("mark", False)),
                    poses=tuple(options.get("poses", ())),
                    line=line,
                )
            )
        return out

    def _csg_mesh_obj(self):
        if not self.statements:
            return None
        if self.pinned:
            lo, hi = self.pinned
        else:
            got = _plane.bounds(
                part
                for _, parts, paint, _, _ in self.statements
                if paint is not None
                for part in parts
            )
            if got is None:
                return None
            lo, hi = got
        m = (_lay.Laid if self.laid else _lay.Mesh)(lo, hi, palette=self.palette)
        for _, parts, paint, _, line in self.statements:
            m.puts.append((parts, paint))
            m.lines.append(line)
        cut_of = self._resolve_cut_of()
        if cut_of:
            m.cut_of = cut_of
        return painted(m, self.painted)

    def _get_csg_mesh_obj(self):
        key = self._mesh_cache_key()
        if self._csg_cache_key == key:
            return self._csg_cache
        csg = self._csg_mesh_obj()
        self._csg_cache = csg
        self._csg_cache_key = self._mesh_cache_key()
        return csg

    def _compile_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos_list, nor_list, pnt_list, tri_list = [], [], [], []
        base = 0
        csg = self._get_csg_mesh_obj()
        if csg is not None:
            p, n, q, t = csg.mesh()
            if len(t):
                pos_list.append(p)
                nor_list.append(n)
                pnt_list.append(q)
                tri_list.append(t)
                base += len(p)
        for cage, mat, sm, _ in self.sculpts:
            p, n, q, t = cage.to_mesh(mat, self.palette, smooth=sm)
            if len(t):
                pos_list.append(p)
                nor_list.append(n)
                pnt_list.append(q)
                tri_list.append(t + base)
                base += len(p)
        if not pos_list:
            raise ValueError("empty model: no geometry was emitted")
        return (
            np.concatenate(pos_list).astype(np.float32),
            np.concatenate(nor_list).astype(np.float32),
            np.concatenate(pnt_list).astype(np.uint16),
            np.concatenate(tri_list).astype(np.uint32),
        )

    def _cached_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = self._mesh_cache_key()
        if self._mesh_cache is not None and self._mesh_cache_key_stored == key:
            return self._mesh_cache
        self._mesh_cache = None
        self._mesh_cache_key_stored = None
        mesh = self._compile_mesh()
        post_key = self._mesh_cache_key()
        if self._csg_cache is not None:
            self._csg_cache_key = post_key
        self._mesh_cache = mesh
        self._mesh_cache_key_stored = post_key
        return mesh

    def build_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compile all CSG solids and QuadCage sculpts into `(pos f32, nor f32, mat_ids u16, tri u32)`."""
        pos, nor, pnt, tri = self._cached_mesh()
        return pos.copy(), nor.copy(), pnt.copy(), tri.copy()

    def digest(
        self,
        mesh: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        *,
        vertex_colors: bool = False,
        pbr_vertex_colors: bool = False,
        export_mode: str | None = None,
    ) -> str:
        """Deterministic content hash of compiled geometry, resolved used materials, slots, and export mode."""
        if vertex_colors and pbr_vertex_colors:
            raise ValueError("cannot combine vertex_colors=True and pbr_vertex_colors=True")
        if export_mode is None:
            if pbr_vertex_colors:
                mode = "pbr+vertex_colors"
            elif vertex_colors:
                mode = "vertex_colors"
            else:
                mode = "pbr"
        else:
            if vertex_colors and export_mode != "vertex_colors":
                raise ValueError(f"conflicting export_mode={export_mode!r} and vertex_colors=True")
            if pbr_vertex_colors and export_mode != "pbr+vertex_colors":
                raise ValueError(f"conflicting export_mode={export_mode!r} and pbr_vertex_colors=True")
            mode = str(export_mode)

        pos, nor, pnt, tri = self._cached_mesh() if mesh is None else mesh
        pos_a = np.asarray(pos, dtype=np.float32).reshape(-1, 3)
        nor_a = np.asarray(nor, dtype=np.float32).reshape(-1, 3)
        pnt_a = np.asarray(pnt, dtype=np.uint16).reshape(-1)
        tri_a = np.asarray(tri, dtype=np.uint32).reshape(-1, 3)

        used_ids = sorted({int(x) for x in np.unique(pnt_a[tri_a])} - {0}) if len(tri_a) else []
        canon_ids = sorted(used_ids, key=lambda mid: self.palette.material_of(mid).name)
        remap = np.zeros(int(pnt_a.max()) + 1 if len(pnt_a) else 1, dtype="<u2")
        mat_records = []
        for canon_idx, mid in enumerate(canon_ids, start=1):
            remap[mid] = canon_idx
            mat = self.palette.material_of(mid)
            mat_records.append(
                {
                    "name": mat.name,
                    "rgb": [int(mat.rgb[0]), int(mat.rgb[1]), int(mat.rgb[2])],
                    "metallic": _canonical_float(mat.metallic),
                    "roughness": _canonical_float(mat.roughness),
                    "emissive": bool(mat.emissive),
                    "emissive_strength": _canonical_float(mat.emissive_strength),
                    "alpha": _canonical_float(mat.alpha),
                    "double_sided": bool(mat.double_sided),
                }
            )
        canon_pnt = remap[pnt_a] if len(pnt_a) else np.zeros((0,), dtype="<u2")

        h = hashlib.sha1(b"jig-v2")
        h.update(struct.pack("<III", len(pos_a), len(tri_a), len(self.named)))
        h.update(b"\0pos")
        h.update(_canonical_array(pos_a, 5).tobytes())
        h.update(b"\0nor")
        h.update(_canonical_array(nor_a, 5).tobytes())
        h.update(b"\0mat")
        h.update(canon_pnt.astype("<u2").tobytes())
        h.update(b"\0tri")
        h.update(tri_a.astype("<u4").tobytes())
        h.update(b"\0slots")
        for entry in self.named:
            nm, a, m, sz, ex = _glb._unpack_slot(entry)
            nm_b = nm.encode("utf-8")
            h.update(struct.pack("<I", len(nm_b)) + nm_b)
            h.update(_canonical_array(a, 5).tobytes())
            h.update(_canonical_array(m, 5).tobytes())
            h.update(_canonical_array(sz, 5).tobytes())
            if ex:
                h.update(b"\0extras")
                h.update(json.dumps(ex, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        h.update(b"\0meta")
        meta_json = json.dumps(
            {"export_mode": mode, "materials": mat_records},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        h.update(meta_json)
        return h.hexdigest()[:16]

    def cost(self) -> dict[tuple[str, int], int]:
        """Per-source-line triangle counts across both CSG puts and QuadCage sculpts."""
        out: dict[tuple[str, int], int] = defaultdict(int)
        csg = self._get_csg_mesh_obj()
        if csg is not None and hasattr(csg, "cost"):
            for k, v in csg.cost().items():
                out[k] += v
        elif csg is not None:
            _, _, _, t = csg.mesh()
            out[("<welded>", 0)] += len(t)
        for cage, mat, sm, line in self.sculpts:
            _, _, _, t = cage.to_mesh(mat, self.palette, smooth=sm)
            out[line] += len(t)
        return dict(out)

    def warnings(self) -> list[tuple[tuple[str, int], str]]:
        csg = self._get_csg_mesh_obj()
        if csg is not None and hasattr(csg, "warnings"):
            return csg.warnings()
        return []

    def describe_lines(self, line: int | None = None) -> list[str]:
        """Human/agent-readable breakdown of size, triangles, materials, slots, warnings, and faces."""
        mesh = self._cached_mesh()
        pos, _, pnt, tri = mesh
        lo, hi = pos.min(0).astype(float), pos.max(0).astype(float)
        size = hi - lo
        if line is not None:
            rows = []
            for (_, ln), part in self.drawn_parts:
                if ln == line and part.role is not None:
                    faces = [
                        (f.name, round(f.w, 3), round(f.h, 3), tuple(round(float(c), 3) for c in f.origin))
                        for f in part.faces()
                        if f.name != "chamfer"
                    ]
                    rows.append(f":{ln} {part.role}: {len(faces)} faces (chamfers omitted)")
                    rows += [f"  {name:<18} {w:.3f} x {h:.3f}  at {at}" for name, w, h, at in faces]
            return rows or [f"no part is stated on line {line}"]

        roles: dict[str, int] = defaultdict(int)
        for q in pnt[tri[:, 0]]:
            roles[self.palette.name_of(int(q))] += 1
        budget_str = f" / budget {self.triangles:,}" if self.triangles else ""
        rows = [
            f"size {size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f} m   bounds [{lo[0]:.3f}..{hi[0]:.3f}, {lo[1]:.3f}..{hi[1]:.3f}, {lo[2]:.3f}..{hi[2]:.3f}]",
            f"triangles {len(tri):,}{budget_str} ({'laid' if self.laid else 'welded'})   digest {self.digest(mesh=mesh)}",
            "by material:  " + "  ".join(f"{k} {v:,}" for k, v in sorted(roles.items(), key=lambda kv: -kv[1])),
        ]
        cost_items = sorted(self.cost().items(), key=lambda kv: -kv[1])
        src_cache: dict[str, list[str]] = {}
        for (f, ln), v in cost_items[:12]:
            if f not in src_cache:
                src_cache[f] = open(f).read().split("\n") if os.path.isfile(f) else []
            txt = src_cache[f][ln - 1].strip()[:76] if 0 < ln <= len(src_cache[f]) else ""
            rows.append(f"  {v:5d}  :{ln:<4d} {txt}")
        if len(cost_items) > 12:
            rows.append(f"  {sum(v for _, v in cost_items[12:]):5d}  ({len(cost_items) - 12} more lines)")
        for (_, ln), text in self.warnings():
            rows.append(f"warning :{ln} {text}")
        if self.named:
            rows.append("slots:")
            for entry in self.named:
                nm, a, m, sz, ex = _glb._unpack_slot(entry)
                suffix = f"  extras {json.dumps(ex, sort_keys=True)}" if ex else ""
                rows.append(
                    f"  {nm:<14} at ({a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f})  normal ({m[0]:.2f}, {m[1]:.2f}, {m[2]:.2f})  size {sz[0]:.3f} x {sz[1]:.3f}{suffix}"
                )
        if self.drawn_parts:
            rows.append("parts by line (pass LINE to inspect face sizes):")
            last = None
            for (_, ln), part in self.drawn_parts:
                if part.role is None:
                    continue
                words = ", ".join(sorted({f.name for f in part.faces() if f.name != "chamfer"}))
                if last and last[0] == (ln, str(part.role), words):
                    last[1] += 1
                    rows[-1] = f"  :{ln} {part.role} x{last[1]}: {words}"
                    continue
                last = [(ln, str(part.role), words), 1]
                rows.append(f"  :{ln} {part.role}: {words}")
        return rows


# --- Script loading helpers ---


def load_script(path: str | os.PathLike):
    """Load a `.py` model script fresh as a Python module."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"model script not found: {path}")
    spec = importlib.util.spec_from_file_location(f"jig_model_{p.stem}", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Allow local sibling imports cleanly
    parent = str(p.parent)
    added = parent not in sys.path
    if added:
        sys.path.insert(0, parent)
    try:
        spec.loader.exec_module(mod)
    finally:
        if added and parent in sys.path:
            sys.path.remove(parent)
    return mod


def script_variants(mod, default_name: str) -> dict[str, dict]:
    """Extract `{variant_name: kwargs}` from `VARIANTS` or `PIECES`, defaulting to `{stem: {}}`."""
    return getattr(mod, "VARIANTS", None) or getattr(mod, "PIECES", None) or {default_name: {}}


def run_script(
    path: str | os.PathLike,
    variant: str | None = None,
    palette: str | os.PathLike | dict | None = None,
    laid: bool | None = None,
) -> tuple[Model, str, object]:
    """Execute a model script's `model(p, **knobs)` (or `shape(p, **knobs)`) and return `(Model, variant_name, mod)`."""
    p = Path(path).resolve()
    mod = load_script(p)
    fn = getattr(mod, "model", None) or getattr(mod, "shape", None)
    if fn is None:
        raise AttributeError(f"{p.name}: must define `def model(p, ...):` (or `def shape(p, ...):`)")
    variants = script_variants(mod, p.stem)
    if variant is None:
        vname = next(iter(variants))
    else:
        if variant not in variants:
            raise KeyError(f"{p.name}: unknown variant {variant!r}; available: {', '.join(variants)}")
        vname = variant
    knobs = variants[vname]
    use_laid = laid if laid is not None else getattr(mod, "LAID", True)
    use_overrides = palette if palette is not None else getattr(mod, "PALETTE", None)
    extra_mats = getattr(mod, "MATERIALS", None)
    pal = Palette(overrides=use_overrides, extra=extra_mats)
    m = Model(laid=use_laid, palette=pal)
    fn(m, **knobs)
    return m, vname, mod
