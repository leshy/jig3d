"""Half-space convex solid primitives (pure NumPy, voxel-free)."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from . import _plane

BIG = _plane.BIG
AXES = {"x": (0, 1, 2), "y": (1, 0, 2), "z": (2, 0, 1)}


def plane(n: Any, d: float, strict: bool = True, smooth: Any = None) -> tuple[np.ndarray, float, bool, Any]:
    """Create a normalized half-space plane `(unit_normal, offset, strict, smooth)`."""
    n = np.asarray(n, float)
    k = float(np.linalg.norm(n))
    return (n / k, float(d) / k, strict, smooth)


def _unit(a, s=1.0):
    e = np.zeros(3)
    e[a] = s
    return e


def _span(axis, a0, a1):
    a = AXES[axis][0]
    return [plane(_unit(a, -1), -a0, False), plane(_unit(a), a1)]


def contains(parts, points, *, tol: float = 1e-9) -> np.ndarray:
    """Test whether 3D points lie inside a half-space solid (`parts`, `Shape`, `Solid`, or `PlacedPut`).

    `parts` may be a raw list of convex half-space plane lists (`list[list[Plane]]`) or any object
    exposing `.parts` (`Shape`, `Solid`, `PlacedPut`).
    `points` is array-like of shape `(..., 3)` (e.g. `(3,)`, `(N, 3)`, or 3D voxel grids `(X, Y, Z, 3)`).
    Returns a `bool` `np.ndarray` of shape `points.shape[:-1]`.

    A point `p` is inside a convex part iff for every plane `(n, d, strict, smooth)` in that part,
    `n @ p < d - tol` when `strict` is truthy and `n @ p <= d + tol` when `strict` is falsy. Where
    two parts of the same solid meet on an internal shared plane (`(n, d, True)` and `(-n, -d, True)`,
    as in convex decompositions of concave extrusions, bands, lofts, lathes, and sweeps), the later
    part's opposing strict plane is treated as non-strict so points on the internal seam are not lost.
    A point is inside `parts` iff it is inside at least one part (empty `parts` returns all `False`).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim < 1 or pts.shape[-1] != 3:
        raise ValueError(f"contains: expected points with shape (..., 3), got {pts.shape}")
    out_shape = pts.shape[:-1]
    out_flat = np.zeros(pts.size // 3, dtype=bool)
    raw_parts = parts.parts if hasattr(parts, "parts") else parts
    if not isinstance(raw_parts, (list, tuple)):
        raw_parts = list(raw_parts)
    if not raw_parts or out_flat.size == 0:
        return out_flat.reshape(out_shape)

    P = np.ascontiguousarray(pts.reshape(-1, 3))
    tol_f = float(tol)
    max_elems = 262_144  # ~2 MB float64 scratch cap per batch
    seen_strict: set[tuple[tuple[float, float, float], float]] = set()

    for part in raw_parts:
        if len(part) == 0:
            out_flat[:] = True
            break

        if out_flat.any():
            active = np.flatnonzero(~out_flat)
            if active.size == 0:
                break
        else:
            active = None

        n_planes = len(part)
        N_arr = np.empty((n_planes, 3), dtype=np.float64)
        D_arr = np.empty(n_planes, dtype=np.float64)
        S_arr = np.empty(n_planes, dtype=bool)
        part_strict_keys: list[tuple[tuple[float, float, float], float]] = []

        for k, pl in enumerate(part):
            n, d, strict = pl[0], pl[1], bool(pl[2])
            nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
            df = float(d)
            if strict:
                opp = (
                    (round(-nx, 9) + 0.0, round(-ny, 9) + 0.0, round(-nz, 9) + 0.0),
                    round(-df, 9) + 0.0,
                )
                if opp in seen_strict:
                    strict = False
                else:
                    part_strict_keys.append(
                        ((round(nx, 9) + 0.0, round(ny, 9) + 0.0, round(nz, 9) + 0.0), round(df, 9) + 0.0)
                    )
            N_arr[k, 0] = nx
            N_arr[k, 1] = ny
            N_arr[k, 2] = nz
            D_arr[k] = df - tol_f if strict else df + tol_f
            S_arr[k] = strict

        seen_strict.update(part_strict_keys)

        k0 = 0
        while k0 < n_planes:
            n_act = P.shape[0] if active is None else active.size
            if n_act == 0:
                break
            step = max(1, max_elems // n_act)
            k1 = min(n_planes, k0 + step)
            P_cur = P if active is None else P[active]
            vals = P_cur @ N_arr[k0:k1].T
            D_sub = D_arr[k0:k1]
            S_sub = S_arr[k0:k1]
            if S_sub.all():
                keep = (vals < D_sub).all(axis=1)
            elif not S_sub.any():
                keep = (vals <= D_sub).all(axis=1)
            else:
                keep = np.where(S_sub, vals < D_sub, vals <= D_sub).all(axis=1)
            if active is None:
                active = np.flatnonzero(keep)
            else:
                active = active[keep]
            k0 = k1

        if active is not None and active.size > 0:
            out_flat[active] = True

    return out_flat.reshape(out_shape)


def _clip_parts(parts, n, d, *, strict: bool = False) -> list[list[tuple]]:
    """Clip each convex part in `parts` to `n @ p <= d` (or `< d` if `strict`), pruning redundant planes."""
    n_arr = np.asarray(n, dtype=float)
    if n_arr.shape != (3,) or not np.all(np.isfinite(n_arr)) or not math.isfinite(float(d)):
        raise ValueError("clip plane requires a finite 3D normal and finite offset")
    norm = float(np.linalg.norm(n_arr))
    if norm == 0.0:
        raise ValueError("clip plane normal must be non-zero")
    unit_n = tuple(float(c) for c in (n_arr / norm))
    clip_pl = (unit_n, float(d) / norm, bool(strict), None)

    kept_parts: list[list[tuple]] = []
    for part in parts:
        planes = [
            (
                tuple(float(c) for c in pl[0]),
                float(pl[1]),
                bool(pl[2]) if len(pl) > 2 else True,
                pl[3] if len(pl) > 3 else None,
            )
            for pl in part
        ]
        planes.append(clip_pl)
        deduped = _plane._dedup(planes)
        faces = _plane._faces(deduped)
        if not faces:
            continue
        kept_parts.append(
            [
                (
                    np.asarray(deduped[k][0], dtype=float),
                    float(deduped[k][1]),
                    deduped[k][2],
                    deduped[k][3],
                )
                for k, _ in faces
            ]
        )
    return kept_parts


def clip_shape(shape, n, d, *, strict: bool = False) -> Shape | None:
    """Clip a `Shape`, `Solid`, `PlacedPut`, or raw `parts` list to half-space `n @ p <= d` (`< d` if `strict=True`).

    Prunes redundant planes per convex part and drops empty pieces; returns `None` if no volume remains.
    """
    if isinstance(shape, Shape):
        return shape.clip(n, d, strict=strict)
    raw = shape.parts if hasattr(shape, "parts") else shape
    kept = _clip_parts(raw, n, d, strict=strict)
    return Shape(kept) if kept else None


class Shape:
    """A solid represented as a union of convex half-space polyhedra (`parts`)."""

    def __init__(self, parts: list[list[tuple[Any, ...]]]) -> None:
        self.parts = parts

    __array_ufunc__ = None

    def contains(self, points: Any, *, tol: float = 1e-9) -> np.ndarray:
        """Test whether `(..., 3)` points lie inside this half-space solid."""
        return contains(self.parts, points, tol=tol)

    def clip(self, n: Any, d: float, *, strict: bool = False) -> Shape | None:
        """Return the portion where `n @ p <= d` (`< d` if `strict=True`), pruning redundant planes, or `None` if empty."""
        kept = _clip_parts(self.parts, n, d, strict=strict)
        return Shape(kept) if kept else None

    def __and__(self, o: object) -> Shape:
        if not isinstance(o, Shape):
            return NotImplemented
        return Shape([a + b for a in self.parts for b in o.parts])

    def __or__(self, o: object) -> Shape:
        if not isinstance(o, Shape):
            return NotImplemented
        return Shape(self.parts + o.parts)


def box_shape(x0, x1, y0, y1, z0, z1) -> Shape:
    """Axis-aligned box `x0..x1, y0..y1, z0..z1` as a Shape."""
    lo, hi = (x0, y0, z0), (x1, y1, z1)
    planes = []
    for a in range(3):
        planes += [plane(_unit(a, -1), -lo[a], False), plane(_unit(a), hi[a])]
    return Shape([planes])


def sym(axis, h, c=0.0) -> Shape:
    """Slab `|axis - c| < h` centred on `c`."""
    a = "xyz".index(axis)
    return Shape([[plane(_unit(a), c + h), plane(_unit(a, -1), h - c)]])


def slab(axis, a0, a1) -> Shape:
    """Slab `a0 <= axis < a1`."""
    a = "xyz".index(axis)
    return Shape([[plane(_unit(a, -1), -a0, False), plane(_unit(a), a1)]])


def half(axis, sign, d, strict: bool = True) -> Shape:
    """Half-space `sign * axis < d` (or `<= d` when `strict=False`)."""
    return Shape([[plane(_unit("xyz".index(axis), sign), d, strict)]])


def _poly_planes(axis, pts, smooth=None):
    _, ua, va = AXES[axis]
    pts = [np.asarray(p, float) for p in pts]
    area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    out = []
    for i, (p, q) in enumerate(zip(pts, pts[1:] + pts[:1])):
        e = q - p
        if not e.any():
            continue
        nu, nv = (e[1], -e[0]) if area > 0 else (-e[1], e[0])
        n = np.zeros(3)
        n[ua], n[va] = nu, nv
        out.append(plane(n, nu * p[0] + nv * p[1], True, smooth[i] if smooth else None))
    return out


def prism(axis, pts, a0, a1) -> Shape:
    """Convex polygon `pts` across `axis` from `a0` to `a1`."""
    return Shape([_span(axis, a0, a1) + _poly_planes(axis, pts)])


def between(axis, a0, a1, us, lo, hi, u=None) -> Shape:
    """Extruded band along `axis` from `a0..a1` between polylines `(us, lo)` and `(us, hi)`."""
    lo = [float(lo(np.float64(x))) for x in us] if callable(lo) else lo
    hi = [float(hi(np.float64(x))) for x in us] if callable(hi) else hi
    _, ua, va = AXES[axis]
    if u is not None and "xyz".index(u) != ua:
        ua, va = va, ua
    parts = []
    for i in range(len(us) - 1):
        u0, u1 = us[i], us[i + 1]
        planes = []
        for (v0, v1), sign in (((lo[i], lo[i + 1]), -1), ((hi[i], hi[i + 1]), 1)):
            n = np.zeros(3)
            n[ua], n[va] = -(v1 - v0) * sign, (u1 - u0) * sign
            planes.append(plane(n, n[ua] * u0 + n[va] * v0, sign > 0))
        planes += [plane(_unit(ua, -1), -u0, False), plane(_unit(ua), u1)]
        parts.append(_span(axis, a0, a1) + planes)
    return Shape(parts)


def cyl(axis, cu, cv, r, a0, a1, n=None, smooth=True) -> Shape:
    """Cylinder along `axis` centred at `(cu, cv)` with radius `r` and `n` sides."""
    n = n or (12 if r < 0.05 else 24)
    _, ua, va = AXES[axis]
    k = r * np.sqrt(2 * np.pi / (n * np.sin(2 * np.pi / n)))
    ang = (np.arange(n) + 0.5) * 2 * np.pi / n
    pts = [(cu + k * np.cos(t), cv + k * np.sin(t)) for t in ang]
    c3, ax = np.zeros(3), _unit(AXES[axis][0])
    c3[ua], c3[va] = cu, cv
    sm = [(c3, ax)] * n if smooth else None
    return Shape([_span(axis, a0, a1) + _poly_planes(axis, pts, sm)])


def annulus(axis, cu, cv, r0, r1, a0, a1, n=32) -> Shape:
    """Hollow ring of radii `r0..r1` around `(cu, cv)` along `axis` from `a0..a1`."""
    k = 1 / np.cos(np.pi / n)
    parts = []
    for i in range(n):
        t0, t1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
        pts = [(cu + r * np.cos(t), cv + r * np.sin(t)) for r, t in ((r0, t0), (r1 * k, t0), (r1 * k, t1), (r0, t1))]
        parts.append(_span(axis, a0, a1) + _poly_planes(axis, pts))
    return Shape(parts)


def _strips(outline):
    pts = [tuple(map(float, p)) for p in outline]
    edges = [(a, b) for a, b in zip(pts, pts[1:] + pts[:1]) if a[1] != b[1]]
    out = []
    vs = sorted({p[1] for p in pts})
    for v0, v1 in zip(vs, vs[1:]):
        vm = (v0 + v1) / 2
        at = lambda a, b, v: a[0] + (v - a[1]) * (b[0] - a[0]) / (b[1] - a[1])  # noqa: E731
        cross = sorted((at(a, b, vm), (at(a, b, v0), at(a, b, v1))) for a, b in edges if (a[1] > vm) != (b[1] > vm))
        for (_, left), (_, right) in zip(cross[::2], cross[1::2]):
            out.append((v0, v1, left, right))
    return out


def revolved(axis, centre, outline, n=24) -> Shape:
    """Profile `[(radius, t), ...]` revolved around `axis` (0/1/2 or 'x'/'y'/'z') through `centre`."""
    if isinstance(axis, str):
        axis = "xyz".index(axis)
    c = np.asarray(centre, float)
    ax = _unit(axis)
    e0, e1 = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
    parts = []
    for t0, t1, (l0, l1), (r0, r1) in _strips(outline):
        l0, l1 = max(l0, 0.0), max(l1, 0.0)
        for k in range(n):
            a0, a1 = 2 * np.pi * k / n, 2 * np.pi * (k + 1) / n
            d0, d1 = np.cos(a0) * e0 + np.sin(a0) * e1, np.cos(a1) * e0 + np.sin(a1) * e1
            planes = [plane(-ax, -(ax @ c) - t0, False), plane(ax, ax @ c + t1)]
            planes += [
                plane(-np.cross(ax, d0), -(np.cross(ax, d0) @ c), False),
                plane(np.cross(ax, d1), np.cross(ax, d1) @ c),
            ]
            for (q0, q1), outer in (((r0, r1), True), ((l0, l1), False)):
                if not outer and q0 <= 1e-9 and q1 <= 1e-9:
                    continue
                p00, p10 = c + q0 * d0 + t0 * ax, c + q0 * d1 + t0 * ax
                p01, p11 = c + q1 * d0 + t1 * ax, c + q1 * d1 + t1 * ax
                nn = np.cross(p10 - p00, p01 - p00)
                if np.linalg.norm(nn) < 1e-12:
                    nn = np.cross(p01 - p00, p11 - p00)
                mid = (d0 + d1) / 2
                if (nn @ mid > 0) != outer:
                    nn = -nn
                if np.linalg.norm(nn) < 1e-12:
                    continue
                smooth = (c, ax) if abs(q0 - q1) < 1e-9 else None
                planes.append(plane(nn, nn @ p00, True, smooth))
            parts.append(planes)
    return Shape(parts)


_DIRS = [np.array(d, float) / np.linalg.norm(d) for d in np.ndindex(3, 3, 3) for d in [np.array(d) - 1] if d.any()]


def rounded_box(lo, hi, r, flat=()) -> Shape:
    """Box `lo..hi` with edges and corners rounded by `r` (45° facets), except sides in `flat` (`'y0'`, `'x1'`, ...)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    glo, ghi = lo.copy(), hi.copy()
    for f in flat:
        k = "xyz".index(f[0])
        (glo if f[1] == "0" else ghi)[k] += -r if f[1] == "0" else r
    mid, half_ = (glo + ghi) / 2, (ghi - glo) / 2
    planes = box_shape(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]).parts[0]
    for d in _DIRS:
        planes.append(plane(d, d @ mid + np.abs(d) @ (half_ - r) + r))
    return Shape([planes])


def rounded(axis, a0, a1, u0, u1, v0, v1, r, corners, n=6) -> Shape:
    """Bar along `axis` with listed corners (`'u0v1'`, `'u1v1'`, ...) rounded at radius `r` in `n` facets."""
    _, ua, va = AXES[axis]
    planes = _span(axis, a0, a1)
    planes += [
        plane(_unit(ua, -1), -u0, False),
        plane(_unit(ua), u1),
        plane(_unit(va, -1), -v0, False),
        plane(_unit(va), v1),
    ]
    for c in corners:
        du, dv = (1 if c[1] == "1" else -1), (1 if c[3] == "1" else -1)
        cu, cv = (u1 if du > 0 else u0) - du * r, (v1 if dv > 0 else v0) - dv * r
        c3 = np.zeros(3)
        c3[ua], c3[va] = cu, cv
        ta, tb = np.arctan2(0, du), np.arctan2(dv, 0)
        tb += 2 * np.pi * (tb - ta < -np.pi) - 2 * np.pi * (tb - ta > np.pi)
        t = np.linspace(ta, tb, n + 1)
        for s0, s1 in zip(t, t[1:]):
            m = (s0 + s1) / 2
            nn = np.zeros(3)
            nn[ua], nn[va] = np.cos(m), np.sin(m)
            planes.append(plane(nn, nn @ c3 + r * np.cos((s1 - s0) / 2), True, (c3, _unit(AXES[axis][0]))))
    return Shape([planes])


def _tube(a, b, r, n=12, smooth=True):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = (b - a) / np.linalg.norm(b - a)
    u = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    k = r * np.sqrt(np.pi / n / np.tan(np.pi / n))
    planes = [plane(-ax, -(ax @ a), False), plane(ax, ax @ b)]
    for t in (np.arange(n) + 0.5) * 2 * np.pi / n:
        nn = np.cos(t) * u + np.sin(t) * v
        planes.append(plane(nn, nn @ a + k, True, (a, ax) if smooth else None))
    return planes


def rod(a, b, r, n=8, smooth=False) -> Shape:
    """An n-sided bar/strut from point `a` to `b` of radius `r`."""
    return Shape([_tube(a, b, r, n=n, smooth=smooth)])


def frustum(bottom, top, y0, y1) -> Shape:
    """Tapered block from rectangle `bottom=(x0, x1, z0, z1)` at `y0` to `top` at `y1`."""
    planes = [plane((0, -1, 0), -y0, False), plane((0, 1, 0), y1)]
    h = y1 - y0
    for axis, k0, k1 in ((0, 0, 1), (2, 2, 3)):
        for sign, kb, kt in ((-1, bottom[k0], top[k0]), (1, bottom[k1], top[k1])):
            n = np.zeros(3)
            n[axis], n[1] = sign, -sign * (kt - kb) / h
            planes.append(plane(n, sign * kb - sign * (kt - kb) / h * y0))
    return Shape([planes])


def flat_poly(pts, t=0.002) -> Shape:
    """Thin convex planar plate thickened by `t` along its normal."""
    pts = [np.array(v, float) for v in pts]
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    n /= np.linalg.norm(n)
    cen = sum(pts) / len(pts)
    planes = [plane(n, n @ cen + t / 2), plane(-n, -(n @ cen) + t / 2)]
    for p, q in zip(pts, pts[1:] + pts[:1]):
        e = np.cross(q - p, n)
        if e @ (cen - p) > 0:
            e = -e
        planes.append(plane(e, e @ p))
    return Shape([planes])


_HULLS: dict = {}
_HULL_CACHE_LIMIT = 2048


class _HullFace:
    __slots__ = ("fid", "v0", "v1", "v2", "nx", "ny", "nz", "d", "outside", "furthest_pt", "furthest_dist")

    def __init__(self, fid: int, v0: int, v1: int, v2: int, nx: float, ny: float, nz: float, d: float):
        self.fid = fid
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.d = d
        self.outside: list[int] = []
        self.furthest_pt: int = -1
        self.furthest_dist: float = 0.0


def _face_plane(
    a: int, b: int, c: int, Q: np.ndarray, ox: float, oy: float, oz: float
) -> tuple[float, float, float, float] | None:
    ax, ay, az = float(Q[a, 0]), float(Q[a, 1]), float(Q[a, 2])
    e1x, e1y, e1z = float(Q[b, 0]) - ax, float(Q[b, 1]) - ay, float(Q[b, 2]) - az
    e2x, e2y, e2z = float(Q[c, 0]) - ax, float(Q[c, 1]) - ay, float(Q[c, 2]) - az
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    norm_sq = nx * nx + ny * ny + nz * nz
    e1_sq = e1x * e1x + e1y * e1y + e1z * e1z
    e2_sq = e2x * e2x + e2y * e2y + e2z * e2z
    if norm_sq <= 1e-48 or norm_sq <= 1e-24 * e1_sq * e2_sq:
        return None
    inv = 1.0 / math.sqrt(norm_sq)
    nx *= inv
    ny *= inv
    nz *= inv
    d = nx * ax + ny * ay + nz * az
    if d - (nx * ox + ny * oy + nz * oz) <= 1e-14:
        return None
    return nx, ny, nz, d


def _assign_points(
    point_indices: np.ndarray,
    target_faces: list[_HullFace],
    Q: np.ndarray,
    eps: float,
    conflict_faces: set[int],
) -> None:
    if len(point_indices) == 0 or not target_faces:
        return
    N_arr = np.array([(f.nx, f.ny, f.nz) for f in target_faces], dtype=np.float64)
    D_arr = np.array([f.d for f in target_faces], dtype=np.float64)
    dists = Q[point_indices] @ N_arr.T - D_arr
    best_k = np.argmax(dists, axis=1)
    best_d = dists[np.arange(len(point_indices)), best_k]
    keep = np.flatnonzero(best_d > eps)
    for idx in keep.tolist():
        pt = int(point_indices[idx])
        dist = float(best_d[idx])
        f = target_faces[int(best_k[idx])]
        f.outside.append(pt)
        if dist > f.furthest_dist or (dist == f.furthest_dist and (f.furthest_pt < 0 or pt < f.furthest_pt)):
            f.furthest_dist = dist
            f.furthest_pt = pt
        conflict_faces.add(f.fid)


def _hull_points_array(pts) -> np.ndarray:
    if not isinstance(pts, (np.ndarray, list, tuple)):
        pts = list(pts)
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"hull: expected an (N, 3) sequence of 3D points, got shape {arr.shape}")
    if len(arr) < 4:
        raise ValueError(f"hull: at least 4 non-coplanar points are required, got {len(arr)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("hull: input points must all be finite")
    return np.ascontiguousarray(arr + 0.0, dtype=np.float64)


def hull_parts(pts: Any) -> list[list[tuple[Any, ...]]]:
    """Convex hull of 3D points as one convex part (list of canonical half-space planes)."""
    arr = _hull_points_array(pts)
    key = (arr.shape, arr.tobytes())
    cached = _HULLS.get(key)
    if cached is None:
        cached = _hull(arr)
        if len(_HULLS) >= _HULL_CACHE_LIMIT:
            _HULLS.clear()
        _HULLS[key] = cached
    return [[(n.copy(), d, st, sm) for n, d, st, sm in cached]]


def _hull(pts):
    P = _hull_points_array(pts)
    # Deduplicate exact duplicate points while preserving deterministic first-occurrence order
    _, first_idx = np.unique(P, axis=0, return_index=True)
    if len(first_idx) < len(P):
        P = P[np.sort(first_idx)]
    if len(P) < 4:
        raise ValueError(f"hull: at least 4 unique non-coplanar points are required, got {len(P)}")

    lo = P.min(axis=0)
    hi = P.max(axis=0)
    center = 0.5 * (lo + hi)
    scale = float(np.max(hi - lo))
    if scale <= 0.0:
        raise ValueError("hull: degenerate point cloud (all points are coincident)")

    Q = (P - center) / scale
    n_pts = len(Q)

    # 1. Pick maximal-volume initial tetrahedron deterministically
    ext = [
        int(np.argmin(Q[:, 0])),
        int(np.argmax(Q[:, 0])),
        int(np.argmin(Q[:, 1])),
        int(np.argmax(Q[:, 1])),
        int(np.argmin(Q[:, 2])),
        int(np.argmax(Q[:, 2])),
    ]
    best_pair = (0, 1)
    best_d2 = -1.0
    for i in range(len(ext)):
        a = ext[i]
        for j in range(i + 1, len(ext)):
            b = ext[j]
            if a == b:
                continue
            diff = Q[b] - Q[a]
            d2 = float(diff @ diff)
            if d2 > best_d2:
                best_d2 = d2
                best_pair = (a, b)
    if best_d2 <= 1e-24:
        raise ValueError("hull: degenerate point cloud (all points are coincident)")
    v0, v1 = best_pair

    d01 = Q[v1] - Q[v0]
    cr0 = np.cross(Q - Q[v0], d01)
    line_d2 = np.einsum("ij,ij->i", cr0, cr0)
    v2 = int(np.argmax(line_d2))
    if float(line_d2[v2]) <= 1e-24 * best_d2:
        raise ValueError("hull: degenerate point cloud (points are collinear)")

    n0 = np.cross(Q[v1] - Q[v0], Q[v2] - Q[v0])
    n0_len = float(np.linalg.norm(n0))
    if n0_len <= 1e-24:
        raise ValueError("hull: degenerate point cloud (points are collinear)")
    n0 = n0 / n0_len
    plane_dist = np.abs((Q - Q[v0]) @ n0)
    v3 = int(np.argmax(plane_dist))
    if float(plane_dist[v3]) <= 1e-12:
        raise ValueError("hull: degenerate point cloud (points are coplanar)")

    if float((Q[v3] - Q[v0]) @ n0) > 0.0:
        v1, v2 = v2, v1

    O = 0.25 * (Q[v0] + Q[v1] + Q[v2] + Q[v3])
    ox, oy, oz = float(O[0]), float(O[1]), float(O[2])

    # 2. Initialize closed 2-manifold tetrahedron with half-edge adjacency
    faces: dict[int, _HullFace] = {}
    edge_to_face: dict[tuple[int, int], int] = {}
    conflict_faces: set[int] = set()
    next_fid = 0

    def add_face(a: int, b: int, c: int, pl: tuple[float, float, float, float]) -> _HullFace:
        nonlocal next_fid
        fid = next_fid
        next_fid += 1
        f = _HullFace(fid, a, b, c, pl[0], pl[1], pl[2], pl[3])
        faces[fid] = f
        edge_to_face[(a, b)] = fid
        edge_to_face[(b, c)] = fid
        edge_to_face[(c, a)] = fid
        return f

    def remove_face(fid: int) -> _HullFace:
        f = faces.pop(fid)
        del edge_to_face[(f.v0, f.v1)]
        del edge_to_face[(f.v1, f.v2)]
        del edge_to_face[(f.v2, f.v0)]
        conflict_faces.discard(fid)
        return f

    init_faces: list[_HullFace] = []
    for a, b, c in ((v0, v1, v2), (v0, v3, v1), (v1, v3, v2), (v2, v3, v0)):
        pl = _face_plane(a, b, c, Q, ox, oy, oz)
        if pl is None:
            raise ValueError("hull: degenerate point cloud (initial simplex failed)")
        init_faces.append(add_face(a, b, c, pl))

    eps = 1e-11
    init_set = {v0, v1, v2, v3}
    rem = np.array([i for i in range(n_pts) if i not in init_set], dtype=np.int64)
    _assign_points(rem, init_faces, Q, eps, conflict_faces)

    # 3. Deterministic 3D Quickhull with topology-enforced horizon repair & self-verification
    skipped_pts: set[int] = set()

    def expand_bfs(visible: set[int], seeds: list[int], px: float, py: float, pz: float) -> None:
        stack = list(seeds)
        while stack:
            cur = stack.pop()
            fc = faces[cur]
            for eu, ev in ((fc.v0, fc.v1), (fc.v1, fc.v2), (fc.v2, fc.v0)):
                nb = edge_to_face[(ev, eu)]
                if nb not in visible:
                    gn = faces[nb]
                    if px * gn.nx + py * gn.ny + pz * gn.nz - gn.d > eps:
                        visible.add(nb)
                        stack.append(nb)

    for _verify_pass in range(5):
        while conflict_faces:
            seed_fid = max(conflict_faces, key=lambda fid: (faces[fid].furthest_dist, -fid))
            seed_face = faces[seed_fid]
            p = seed_face.furthest_pt
            px, py, pz = float(Q[p, 0]), float(Q[p, 1]), float(Q[p, 2])

            visible: set[int] = {seed_fid}
            expand_bfs(visible, [seed_fid], px, py, pz)

            ordered_horizon: list[tuple[int, int, int]] | None = None
            new_planes: list[tuple[float, float, float, float]] | None = None

            while True:
                if len(visible) == len(faces):
                    ordered_horizon = None
                    break

                horizon: list[tuple[int, int, int]] = []
                for fid in visible:
                    f = faces[fid]
                    for u, v in ((f.v0, f.v1), (f.v1, f.v2), (f.v2, f.v0)):
                        nbr = edge_to_face[(v, u)]
                        if nbr not in visible:
                            horizon.append((u, v, nbr))

                if not horizon:
                    ordered_horizon = None
                    break

                # Check topology: must form a single simple closed cycle
                out_map: dict[int, list[tuple[int, int]]] = {}
                for u, v, nbr in horizon:
                    out_map.setdefault(u, []).append((v, nbr))

                pinched = [u for u, lst in out_map.items() if len(lst) > 1]
                if pinched:
                    u0 = min(pinched)
                    pick = max(
                        (nbr for _, nbr in out_map[u0]),
                        key=lambda fid: (
                            px * faces[fid].nx + py * faces[fid].ny + pz * faces[fid].nz - faces[fid].d,
                            -fid,
                        ),
                    )
                    visible.add(pick)
                    expand_bfs(visible, [pick], px, py, pz)
                    continue

                visited_u: set[int] = set()
                cycles: list[list[tuple[int, int, int]]] = []
                for u_start in sorted(out_map):
                    if u_start in visited_u:
                        continue
                    cyc: list[tuple[int, int, int]] = []
                    cur_u = u_start
                    while cur_u not in visited_u:
                        visited_u.add(cur_u)
                        nxt_v, nbr = out_map[cur_u][0]
                        cyc.append((cur_u, nxt_v, nbr))
                        cur_u = nxt_v
                    cycles.append(cyc)

                if len(cycles) > 1:
                    best_cyc = max(
                        cycles,
                        key=lambda c: max(
                            px * faces[nb].nx + py * faces[nb].ny + pz * faces[nb].nz - faces[nb].d
                            for _, _, nb in c
                        ),
                    )
                    pick = max(
                        (nb for _, _, nb in best_cyc),
                        key=lambda fid: (
                            px * faces[fid].nx + py * faces[fid].ny + pz * faces[fid].nz - faces[fid].d,
                            -fid,
                        ),
                    )
                    visible.add(pick)
                    expand_bfs(visible, [pick], px, py, pz)
                    continue

                cyc = cycles[0]

                # Check non-degeneracy, outward orientation, and convexity against each horizon neighbor
                bad_nbrs: list[int] = []
                cand_planes: list[tuple[float, float, float, float]] = []
                for u, v, nbr in cyc:
                    pl = _face_plane(u, v, p, Q, ox, oy, oz)
                    if pl is None:
                        bad_nbrs.append(nbr)
                        continue
                    nx, ny, nz, nd = pl
                    g = faces[nbr]
                    w = g.v0 if (g.v0 != u and g.v0 != v) else (g.v1 if (g.v1 != u and g.v1 != v) else g.v2)
                    if float(Q[w, 0]) * nx + float(Q[w, 1]) * ny + float(Q[w, 2]) * nz - nd > eps:
                        bad_nbrs.append(nbr)
                        continue
                    cand_planes.append(pl)

                if bad_nbrs:
                    added: list[int] = []
                    for nb in bad_nbrs:
                        if nb not in visible:
                            visible.add(nb)
                            added.append(nb)
                    expand_bfs(visible, added, px, py, pz)
                    continue

                ordered_horizon = cyc
                new_planes = cand_planes
                break

            if ordered_horizon is None or new_planes is None:
                # Numerical guard: point p could not validly extend hull; discard it from seed_face
                skipped_pts.add(p)
                seed_face.outside = [pt for pt in seed_face.outside if pt != p]
                if not seed_face.outside:
                    seed_face.furthest_pt = -1
                    seed_face.furthest_dist = 0.0
                    conflict_faces.discard(seed_fid)
                else:
                    pts_arr = np.array(seed_face.outside, dtype=np.int64)
                    ds = (
                        Q[pts_arr, 0] * seed_face.nx
                        + Q[pts_arr, 1] * seed_face.ny
                        + Q[pts_arr, 2] * seed_face.nz
                        - seed_face.d
                    )
                    best_i = int(np.argmax(ds))
                    seed_face.furthest_pt = int(pts_arr[best_i])
                    seed_face.furthest_dist = float(ds[best_i])
                continue

            orphan_list: list[int] = []
            for fid in sorted(visible):
                f = remove_face(fid)
                if f.outside:
                    for pt in f.outside:
                        if pt != p:
                            orphan_list.append(pt)

            new_faces = [add_face(u, v, p, pl) for (u, v, _), pl in zip(ordered_horizon, new_planes)]
            if orphan_list:
                orphans = np.array(orphan_list, dtype=np.int64)
                _assign_points(orphans, new_faces, Q, eps, conflict_faces)

        # Self-verification: confirm no input point lies > 1e-9 outside any active face
        active_list = list(faces.values())
        N_act = np.array([(f.nx, f.ny, f.nz) for f in active_list], dtype=np.float64)
        D_act = np.array([f.d for f in active_list], dtype=np.float64)
        over = Q @ N_act.T - D_act
        best_f = np.argmax(over, axis=1)
        best_d = over[np.arange(n_pts), best_f]
        missed = [int(i) for i in np.flatnonzero(best_d > 1e-9).tolist() if int(i) not in skipped_pts]
        if not missed:
            break
        for pt in missed:
            f = active_list[int(best_f[pt])]
            dist = float(best_d[pt])
            f.outside.append(pt)
            if dist > f.furthest_dist or (dist == f.furthest_dist and (f.furthest_pt < 0 or pt < f.furthest_pt)):
                f.furthest_dist = dist
                f.furthest_pt = pt
            conflict_faces.add(f.fid)

    # 4. Extract world-space planes, merge coplanar facets cleanly (largest triangle first), canonicalize
    O_world = 0.25 * (P[v0] + P[v1] + P[v2] + P[v3])
    candidates: list[tuple[float, tuple[float, float, float, float], np.ndarray, float, float, tuple[int, int, int]]] = []
    min_area2 = 1e-24 * scale * scale
    for f in faces.values():
        a, b, c = f.v0, f.v1, f.v2
        pa = P[a]
        cr = np.cross(P[b] - pa, P[c] - pa)
        area2 = float(np.linalg.norm(cr))
        if area2 <= min_area2:
            continue
        n = cr / area2
        if float((pa - O_world) @ n) < 0.0:
            n = -n
        d = float(n @ pa)
        dc = d - float(n @ center)
        tie = (
            round(float(n[0]), 9) + 0.0,
            round(float(n[1]), 9) + 0.0,
            round(float(n[2]), 9) + 0.0,
            round(dc / scale, 9) + 0.0,
        )
        candidates.append((area2, tie, n, d, dc, (a, b, c)))

    candidates.sort(key=lambda item: (-item[0], item[1]))

    # O(F) spatial-hashed coplanar plane deduplication (translation- and scale-invariant)
    tol_n = 1e-6
    tol_d = 1e-7 * scale
    bin_n = 1e-4
    bin_d = 1e-5
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    kept: list[tuple[np.ndarray, float, float]] = []

    def _bucket_ranges(val: float, step: float, tol: float) -> tuple[int, ...]:
        k = math.floor(val / step)
        res = [k]
        if val - k * step < tol:
            res.append(k - 1)
        if (k + 1) * step - val < tol:
            res.append(k + 1)
        return tuple(res)

    for _, _, n, d, dc, verts in candidates:
        dc_s = dc / scale
        rx = _bucket_ranges(float(n[0]), bin_n, tol_n)
        ry = _bucket_ranges(float(n[1]), bin_n, tol_n)
        rz = _bucket_ranges(float(n[2]), bin_n, tol_n)
        rd = _bucket_ranges(dc_s, bin_d, 1e-7)
        matched = False
        seen_k: set[int] = set()
        for bx in rx:
            for by in ry:
                for bz in rz:
                    for bd in rd:
                        for ki in buckets.get((bx, by, bz, bd), ()):
                            if ki in seen_k:
                                continue
                            seen_k.add(ki)
                            kn, kd, kdc = kept[ki]
                            if (
                                abs(dc - kdc) < tol_d
                                and float(np.max(np.abs(n - kn))) < tol_n
                                and max(abs(float(P[v] @ kn) - kd) for v in verts) < tol_d
                            ):
                                matched = True
                                break
                        if matched:
                            break
                    if matched:
                        break
                if matched:
                    break
            if matched:
                break
        if not matched:
            ki = len(kept)
            kept.append((n, d, dc))
            key_b = (
                math.floor(float(n[0]) / bin_n),
                math.floor(float(n[1]) / bin_n),
                math.floor(float(n[2]) / bin_n),
                math.floor(dc_s / bin_d),
            )
            buckets.setdefault(key_b, []).append(ki)

    if len(kept) < 4:
        raise ValueError("hull: degenerate point cloud (fewer than 4 distinct hull planes)")

    # Guarantee every input point satisfies n @ p <= d (closes tiny float rounding gaps on coplanar faces)
    N_kept = np.array([kn for kn, _, _ in kept], dtype=np.float64)
    D_max = (P @ N_kept.T).max(axis=0)
    out = []
    for idx_k, (kn, kd, _) in enumerate(kept):
        d_final = max(kd, float(D_max[idx_k]))
        kn_clean = kn + 0.0
        out.append(plane(kn_clean, d_final + 0.0))

    # Canonical deterministic plane ordering
    out.sort(
        key=lambda pl: (
            round(float(pl[0][0]), 9) + 0.0,
            round(float(pl[0][1]), 9) + 0.0,
            round(float(pl[0][2]), 9) + 0.0,
            round(float(pl[1]), 9) + 0.0,
        )
    )
    return out


def moved(parts: Sequence[Sequence[tuple[Any, ...]]], at: Any, half_turn: bool = False) -> list[list[tuple[Any, ...]]]:
    """Move convex parts by `at`, optionally turning 180° around Y first."""
    out = []
    at_v = np.asarray(at, float)
    for part in parts:
        q = []
        for n, d, st, sm in part:
            n_arr = np.array([-n[0], n[1], -n[2]], float) if half_turn else np.asarray(n, float)
            q.append((n_arr, float(d + n_arr @ at_v), st, sm))
        out.append(q)
    return out


def bevelled(x0, x1, y0, y1, z0, z1, b, edges) -> Shape:
    """Box with listed edges (`'+z-x'`, `'+y+x'`, ...) cut at 45° by `b`."""
    planes = list(box_shape(x0, x1, y0, y1, z0, z1).parts[0])
    lo, hi = (x0, y0, z0), (x1, y1, z1)
    for e in edges:
        n, corner = np.zeros(3), np.zeros(3)
        for sign, axis in ((e[0], e[1]), (e[2], e[3])):
            a = "xyz".index(axis)
            n[a] = 1.0 if sign == "+" else -1.0
            corner[a] = hi[a] if sign == "+" else lo[a]
        n /= math.sqrt(2)
        planes.append(plane(n, n @ corner - b / math.sqrt(2)))
    return Shape([planes])
