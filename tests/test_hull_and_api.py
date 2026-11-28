"""Tests for fast deterministic 3D convex hull (`hull` / `hull_parts`) and public Python library API."""

from __future__ import annotations

import itertools
import json
import math
import time

import numpy as np
import pytest

import jig
from jig import (
    BUILTIN_MATERIALS,
    THEMES,
    Material,
    Model,
    Palette,
    Part,
    PlacedPut,
    Shape,
    Solid,
    block,
    bounds_of_gltf,
    box,
    contains,
    extract_slots,
    extrude,
    half,
    hull,
    hull_parts,
    lathe,
    load_palette_overrides,
    load_script,
    loft,
    pack_glb,
    plane,
    read_glb_parts,
    rect,
    run_script,
    script_variants,
    tris,
    volume,
    write_glb,
)
from jig.cli import main as cli_main


# --- Reference brute-force O(N^4) hull for exact small-cloud equivalence tests ---


def _brute_force_hull_planes(pts: np.ndarray) -> list[tuple[np.ndarray, float]]:
    P = np.asarray(pts, dtype=np.float64)
    _, idx = np.unique(P + 0.0, axis=0, return_index=True)
    P = P[np.sort(idx)]
    cen = P.mean(axis=0)
    tri = np.array(list(itertools.combinations(range(len(P)), 3)), dtype=int).reshape(-1, 3)
    a = P[tri[:, 0]]
    n = np.cross(P[tri[:, 1]] - a, P[tri[:, 2]] - a)
    size = np.sqrt((n * n).sum(1))
    over = P @ n.T - (a * n).sum(1)
    over = np.where(((cen - a) * n).sum(1) > 0, -over, over)
    t = np.flatnonzero((size >= 1e-12) & (over <= 4e-9 * size).all(0))
    n = n[t] / size[t, None]
    n = np.where((((cen - a[t]) * n).sum(1) > 0)[:, None], -n, n)
    d = (n * a[t]).sum(1)
    valid = np.flatnonzero((P @ n.T <= d + 1e-9).all(0))
    # Deduplicate coplanar planes
    dedup: list[tuple[np.ndarray, float]] = []
    for k in valid:
        nk, dk = n[k], float(d[k])
        if not any(np.max(np.abs(nk - qn)) < 1e-6 and abs(dk - qd) < 1e-6 for qn, qd in dedup):
            dedup.append((nk, dk))
    return dedup


def _assert_valid_hull_planes(pts: np.ndarray, planes: list[tuple], *, tol_rel: float = 1e-7) -> None:
    P = np.asarray(pts, dtype=np.float64)
    scale = max(float(np.max(P.max(axis=0) - P.min(axis=0))), 1.0)
    tol = tol_rel * scale
    assert len(planes) >= 4
    N = np.array([pl[0] for pl in planes], dtype=np.float64)
    D = np.array([pl[1] for pl in planes], dtype=np.float64)
    # Unit normals
    assert np.allclose(np.linalg.norm(N, axis=1), 1.0, atol=1e-9)
    # Every input point lies inside every half-space
    over = P @ N.T - D
    assert float(over.max()) <= tol, f"point outside hull by {over.max()}"
    # Every facet is supported by >= 3 input points
    on_counts = (np.abs(over) <= max(1e-6 * scale, 1e-9)).sum(axis=0)
    assert (on_counts >= 3).all(), f"facet with <3 supporting points: min={on_counts.min()}"
    # No duplicate coplanar planes
    center = 0.5 * (P.min(axis=0) + P.max(axis=0))
    dc = D - (N @ center)
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            same_n = float(np.max(np.abs(N[i] - N[j]))) < 1e-6
            same_d = abs(float(dc[i] - dc[j])) < 1e-7 * scale
            assert not (same_n and same_d), f"duplicate coplanar planes {i} and {j}"


def _fibonacci_sphere(n: int, radius: float = 1.0, center=(0.0, 0.0, 0.0)) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64)
    phi = np.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * (idx + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * idx
    pts = np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=1) * radius
    return pts + np.asarray(center, dtype=np.float64)


def _dogmesh_multi_ring_body(n_rings: int, sides: int, length: float = 0.8, rx: float = 0.18, ry: float = 0.14) -> np.ndarray:
    """Convex tapered multi-ring hull shaped like a robot-dog torso / nacelle."""
    zs = np.linspace(-length / 2, length / 2, n_rings)
    ang = (np.arange(sides) + 0.5) * 2.0 * np.pi / sides
    pts = []
    for z in zs:
        u = z / (length / 2)
        s = math.sqrt(max(0.15, 1.0 - 0.72 * u * u))
        ring_x = np.cos(ang) * rx * s
        ring_y = np.sin(ang) * ry * s
        pts.append(np.stack([ring_x, ring_y, np.full(sides, z)], axis=1))
    return np.concatenate(pts, axis=0)


# --- Small-cloud exact equivalence tests ---


def test_small_clouds_match_brute_force():
    rng = np.random.default_rng(42)
    cube = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    tetra = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    ang = np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
    prism_pts = np.vstack([
        np.column_stack([np.cos(ang), np.sin(ang), np.zeros(6)]),
        np.column_stack([np.cos(ang), np.sin(ang), np.full(6, 0.5)]),
    ])
    # Coplanar-heavy 3x3x3 grid box (27 points, 9 per face)
    grid_box = np.array([[x, y, z] for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0) for z in (0.0, 0.5, 1.0)])
    # Tapered frustum
    frustum_pts = np.array([
        [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
        [-0.4, -0.3, 1.5], [0.4, -0.3, 1.5], [0.4, 0.3, 1.5], [-0.4, 0.3, 1.5],
    ], dtype=float)
    # Tilted and off-origin cloud
    theta = 0.73
    rot = np.array([
        [math.cos(theta), -math.sin(theta), 0.0],
        [math.sin(theta), math.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    tilted_offset = (frustum_pts @ rot.T) + np.array([12.5, -7.2, 33.1])
    rand1 = rng.normal(size=(24, 3))
    rand2 = rng.uniform(-5.0, 5.0, size=(30, 3)) + np.array([25.0, -10.0, 4.0])

    cases = [
        ("cube", cube, 6),
        ("tetra", tetra, 4),
        ("octa", octa, 8),
        ("prism", prism_pts, 8),
        ("grid_box", grid_box, 6),
        ("frustum", frustum_pts, 6),
        ("tilted_offset", tilted_offset, 6),
        ("rand1", rand1, None),
        ("rand2", rand2, None),
    ]

    for name, pts, expected_planes in cases:
        got = hull_parts(pts)[0]
        ref = _brute_force_hull_planes(pts)
        _assert_valid_hull_planes(pts, got)
        if expected_planes is not None:
            assert len(got) == expected_planes, f"{name}: got {len(got)} planes, expected {expected_planes}"
        assert len(got) == len(ref), f"{name}: plane count mismatch {len(got)} vs brute-force {len(ref)}"

        # Match every reference plane against our planes
        for rn, rd in ref:
            assert any(
                float(np.max(np.abs(pl[0] - rn))) < 1e-6 and abs(pl[1] - rd) < 1e-6 for pl in got
            ), f"{name}: missing plane {rn}, {rd}"

        # Matching volume and bounds via Solid
        s_got = hull(pts)
        s_ref = Solid([[plane(rn, rd) for rn, rd in ref]])
        assert volume(s_got) == pytest.approx(volume(s_ref), rel=1e-5, abs=1e-7), f"{name}: volume mismatch"


def test_lathe_profiles_and_coplanar_dedup():
    # Open cylinder, tapered cone with duplicated apex points, multi-stage nozzle
    for prof, sides in (
        ([(0, 0.05), (0.1, 0.05)], 12),
        ([(0, 0.05), (0.1, 0.05), (0.16, 0.0)], 16),
        ([(0, 0.08), (0.04, 0.12), (0.14, 0.12), (0.20, 0.04)], 24),
    ):
        s = lathe(prof, sides)
        assert volume(s) > 0.0
        assert tris(s) > 0

    # 5x5x5 coplanar-heavy box (125 points) must collapse cleanly to 6 planes
    g = np.linspace(-0.2, 0.6, 5)
    pts = np.array([[x, y, z] for x in g for y in g for z in g])
    planes = hull_parts(pts)[0]
    assert len(planes) == 6
    _assert_valid_hull_planes(pts, planes)
    assert volume(hull(pts)) == pytest.approx(0.8**3, rel=1e-6)


# --- >100-point hull scaling, accuracy, determinism, and speed ---


@pytest.mark.parametrize("n_pts", [150, 300, 500])
def test_large_point_cloud_spheres_and_timings(n_pts):
    pts = _fibonacci_sphere(n_pts, radius=1.0)
    # Bypass cache with fresh shifted points for an honest uncached timing measurement
    pts = pts + np.array([0.001 * n_pts, 0.0, 0.0])

    t0 = time.perf_counter()
    planes = hull_parts(pts)[0]
    dt = time.perf_counter() - t0

    _assert_valid_hull_planes(pts, planes)
    # Every vertex on a Fibonacci sphere is extreme: Euler gives ~2N - 4 faces
    assert 2 * n_pts - 20 <= len(planes) <= 2 * n_pts - 4

    # CI-safe algorithmic regression guard (target is < 100 ms; guard at 1.5 s for 300 pts)
    if n_pts <= 300:
        assert dt < 1.5, f"300-point sphere hull took {dt:.3f}s (expected << 1.5s)"
    else:
        assert dt < 3.0, f"500-point sphere hull took {dt:.3f}s"

    # Verify volume converges near sphere volume 4/3 * pi * r^3 (inscribed polyhedron is slightly smaller)
    if n_pts <= 300:
        s = hull(pts)
        vol = volume(s)
        sphere_vol = 4.0 / 3.0 * math.pi
        assert 0.88 * sphere_vol < vol <= sphere_vol + 1e-4


def test_large_dogmesh_body_noisy_box_and_scales():
    # 1. dogmesh-style multi-ring curved body: 12 rings x 28 sides = 336 points
    body_pts = _dogmesh_multi_ring_body(12, 28, length=0.9, rx=0.22, ry=0.16)
    t0 = time.perf_counter()
    body_planes = hull_parts(body_pts)[0]
    dt = time.perf_counter() - t0
    assert dt < 1.5, f"336-point multi-ring body hull took {dt:.3f}s"
    _assert_valid_hull_planes(body_pts, body_planes)

    p = Model(laid=True)
    p.put(hull(body_pts), "body")
    pos, nor, mat_ids, tri = p.build_mesh()
    assert len(tri) > 0
    assert np.allclose(pos.min(0), body_pts.min(0), atol=1e-3)
    assert np.allclose(pos.max(0), body_pts.max(0), atol=1e-3)
    # Deterministic byte-identical GLB across repeated builds and shuffled point order
    glb1 = pack_glb(pos, nor, mat_ids, tri, p.palette, name="dog_body", digest=p.digest())
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(body_pts))
    p2 = Model(laid=True)
    p2.put(hull(body_pts[perm]), "body")
    pos2, nor2, mat_ids2, tri2 = p2.build_mesh()
    glb2 = pack_glb(pos2, nor2, mat_ids2, tri2, p2.palette, name="dog_body", digest=p2.digest())
    assert glb1 == glb2

    # 2. Noisy box with 300 coplanar/near-coplanar face points
    rng = np.random.default_rng(123)
    u = rng.uniform(-1.0, 1.0, size=(50, 2))
    faces_pts = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            arr = np.zeros((50, 3))
            other = [a for a in range(3) if a != axis]
            arr[:, other[0]] = u[:, 0]
            arr[:, other[1]] = u[:, 1]
            arr[:, axis] = sign + rng.normal(0.0, 1e-4, size=50)
            faces_pts.append(arr)
    noisy_box = np.vstack(faces_pts)  # 300 points
    noisy_planes = hull_parts(noisy_box)[0]
    _assert_valid_hull_planes(noisy_box, noisy_planes)
    s_noisy = hull(noisy_box)
    assert volume(s_noisy) == pytest.approx(8.0, rel=0.05)

    # 3. Small ~0.01 m scale cloud (150 points)
    small_pts = _fibonacci_sphere(150, radius=0.006, center=(0.012, -0.008, 0.005))
    small_planes = hull_parts(small_pts)[0]
    _assert_valid_hull_planes(small_pts, small_planes)
    assert volume(hull(small_pts)) == pytest.approx(4.0 / 3.0 * math.pi * 0.006**3, rel=0.08)

    # 4. Large >100 m station-scale off-origin cloud (200 points)
    station_pts = _dogmesh_multi_ring_body(10, 20, length=240.0, rx=32.0, ry=26.0) + np.array([420.0, -180.0, 610.0])
    station_planes = hull_parts(station_pts)[0]
    _assert_valid_hull_planes(station_pts, station_planes)
    ps = Model(laid=True)
    ps.put(hull(station_pts), "body")
    pos_s, _, _, tri_s = ps.build_mesh()
    assert len(tri_s) > 0
    assert np.allclose(pos_s.min(0), station_pts.min(0), atol=1e-2)
    assert np.allclose(pos_s.max(0), station_pts.max(0), atol=1e-2)

    # 5. Multi-ring cylinder (6 rings x 64 sides = 384 points) deduplicates cleanly to 66 planes
    ang = np.linspace(0.0, 2.0 * np.pi, 65)[:-1]
    cyl_pts = np.vstack([np.column_stack([np.cos(ang), np.sin(ang), np.full(64, z)]) for z in np.linspace(0.0, 2.0, 6)])
    cyl_planes = hull_parts(cyl_pts)[0]
    assert len(cyl_planes) == 66
    _assert_valid_hull_planes(cyl_pts, cyl_planes)

    # 6. 500-point multi-ring body compiles cleanly through Model.build_mesh() into a closed mesh
    body_500 = _dogmesh_multi_ring_body(20, 25, length=1.2, rx=0.25, ry=0.20)
    assert len(body_500) == 500
    p500 = Model(laid=True)
    p500.put(hull(body_500), "body")
    pos5, nor5, _, tri5 = p500.build_mesh()
    assert len(tri5) > 0 and np.all(np.isfinite(pos5)) and np.all(np.isfinite(nor5))
    a, b, c = (pos5[tri5[:, k]].astype(float) for k in range(3))
    signed_vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    assert signed_vol > 0.05

    # 7. High-coplanarity integer grid + thin plate + tiny off-origin cloud
    int_pts = np.random.default_rng(17).integers(-3, 4, size=(200, 3)).astype(float)
    _assert_valid_hull_planes(int_pts, hull_parts(int_pts)[0])

    plate = np.array([[x, y, z] for x in np.linspace(0.0, 200.0, 5) for y in np.linspace(0.0, 200.0, 5) for z in (0.0, 0.01)])
    assert len(hull_parts(plate)[0]) == 6

    tiny_far = np.random.default_rng(7).normal(0.0, 0.005, size=(120, 3)) + np.array([500.0, -500.0, 500.0])
    _assert_valid_hull_planes(tiny_far, hull_parts(tiny_far)[0])


# --- Edge cases & degenerate input handling ---


def test_hull_duplicates_generators_and_degenerate_errors():
    # Exact duplicates and generator input
    base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    with_dups = np.vstack([base, base, base[:2]])
    pl_base = hull_parts(base)[0]
    pl_dups = hull_parts(with_dups)[0]
    pl_gen = hull_parts(tuple(p) for p in base)[0]
    assert len(pl_base) == len(pl_dups) == len(pl_gen) == 4
    assert volume(hull(with_dups)) == pytest.approx(1.0 / 6.0, rel=1e-6)

    # < 4 points
    for bad in ([], [(0, 0, 0)], [(0, 0, 0), (1, 0, 0)], [(0, 0, 0), (1, 0, 0), (0, 1, 0)]):
        with pytest.raises(ValueError):
            hull_parts(bad)

    # Duplicates collapsing to < 4 unique points
    with pytest.raises(ValueError):
        hull_parts([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)])

    # Wrong shape / non-finite
    with pytest.raises(ValueError):
        hull_parts([(0, 0), (1, 0), (0, 1), (1, 1)])
    with pytest.raises(ValueError):
        hull_parts([(0, 0, 0), (1, 0, 0), (0, 1, 0), (float("nan"), 0, 1)])
    with pytest.raises(ValueError):
        hull_parts([(0, 0, 0), (1, 0, 0), (0, 1, 0), (float("inf"), 0, 1)])

    # All coincident
    with pytest.raises(ValueError):
        hull_parts([(2.0, 3.0, 4.0)] * 10)

    # Collinear points
    with pytest.raises(ValueError):
        hull_parts([(t, 2.0 * t - 1.0, -0.5 * t + 3.0) for t in range(15)])

    # Coplanar 2D clouds (axis-aligned and tilted)
    with pytest.raises(ValueError):
        hull_parts([(x, y, 5.0) for x in range(4) for y in range(4)])
    with pytest.raises(ValueError):
        hull_parts([(u, v, 0.4 * u - 0.9 * v + 2.0) for u in range(5) for v in range(5)])


# --- Public Python library API contract tests (strictly top-level `jig` imports, zero `jig._*`) ---


def test_public_all_and_top_level_exports():
    required = {
        "Model",
        "PlacedPut",
        "Part",
        "Material",
        "Palette",
        "load_palette_overrides",
        "BUILTIN_MATERIALS",
        "THEMES",
        "run_script",
        "load_script",
        "script_variants",
        "pack_glb",
        "write_glb",
        "read_glb_parts",
        "extract_slots",
        "bounds_of_gltf",
        "hull",
        "hull_parts",
        "contains",
        "Solid",
        "Shape",
        "plane",
    }
    assert required <= set(jig.__all__)
    for name in jig.__all__:
        assert hasattr(jig, name), f"{name!r} listed in jig.__all__ but missing on module"
    assert len(BUILTIN_MATERIALS) >= 20
    assert {"default", "light", "dark", "industrial", "warm"} <= set(THEMES)


def test_public_library_workflow_statements_resolved_puts_and_glb_modes(tmp_path):
    # Palette overrides from JSON file + dict via public load_palette_overrides
    pal_file = tmp_path / "palette.json"
    pal_file.write_text(
        json.dumps({"body": "#707880", "custom_led": {"rgb": "#00e0ff", "emissive": True, "emissive_strength": 1.8}}),
        encoding="utf-8",
    )
    overrides = load_palette_overrides(pal_file)
    assert "body" in overrides and "custom_led" in overrides
    pal = Palette(overrides=overrides)
    assert isinstance(pal.material_of(pal["custom_led"]), Material)
    assert pal.material_of(pal["custom_led"]).emissive is True

    m = Model(laid=True, palette=pal)
    inner = m.put(box(-0.2, 0.2, 0.0, 0.2, 0.0, 0.1), "body")
    outer = m.put(box(-0.2, 0.2, 0.0, 0.2, 0.08, 0.2), "panel")
    assert isinstance(inner, Part) and isinstance(outer, Part)
    m.cut(box(-0.08, 0.08, 0.04, 0.16, 0.05, 0.25), of=outer)
    front = outer.face("front")
    m.mark(front, rect(0.12, 0.02), "custom_led")
    m.slot("mount", front)

    # Verify Model.statements stable 5-tuple contract
    assert len(m.statements) == 4
    for stmt in m.statements:
        assert len(stmt) == 5
        kind, parts, paint, options, line = stmt
        assert kind == "put"
        assert isinstance(parts, list) and len(parts) >= 1
        assert isinstance(options, dict) and "poses" in options
        assert isinstance(line, tuple) and len(line) == 2

    # Verify Model.resolved_puts() resolves materials, cut_of indices, and mark flag cleanly
    resolved = m.resolved_puts()
    assert len(resolved) == 4
    assert all(isinstance(r, PlacedPut) for r in resolved)
    assert resolved[0].index == 0 and resolved[0].material_name == "body" and resolved[0].material_id == pal["body"]
    assert resolved[1].index == 1 and resolved[1].material_name == "panel"
    assert resolved[2].material is None and resolved[2].material_id is None and resolved[2].cut_of == frozenset({1})
    assert resolved[3].mark is True and resolved[3].material_name == "custom_led"

    # Verify resolved_puts() keeps scoped cut_of targets isolated across mirrored/placed copies
    def sub_unit(sp):
        h = sp.put(block(0.1, 0.1, 0.1), "body")
        sp.cut(block(0.04, 0.04, 0.12).move(0, 0, -0.01), of=h)

    pm = Model(laid=True)
    with pm.mirror("x"):
        pm.place(sub_unit, at=(0.2, 0.0, 0.0))
    rp = pm.resolved_puts()
    assert len(rp) == 4
    assert rp[2].cut_of == frozenset({0}) and rp[3].cut_of == frozenset({1})

    # Verify Model.build_mesh() array shapes, dtypes, and copy isolation
    pos, nor, mat_ids, tri = m.build_mesh()
    assert pos.ndim == 2 and pos.shape[1] == 3 and pos.dtype == np.float32
    assert nor.ndim == 2 and nor.shape == pos.shape and nor.dtype == np.float32
    assert mat_ids.ndim == 1 and len(mat_ids) == len(pos) and mat_ids.dtype == np.uint16
    assert tri.ndim == 2 and tri.shape[1] == 3 and tri.dtype == np.uint32
    assert len(m.named) == 1 and m.named[0][0] == "mount"

    # Digest stability and mode differentiation
    d_pbr = m.digest()
    d_vc = m.digest(vertex_colors=True)
    d_pbr_vc = m.digest(pbr_vertex_colors=True)
    assert len(d_pbr) == 16 and len({d_pbr, d_vc, d_pbr_vc}) == 3

    # Pack & read back all three GLB modes via top-level public API
    glb_pbr = pack_glb(pos, nor, mat_ids, tri, m.palette, name="unit", slots=m.named, digest=d_pbr)
    glb_vc = pack_glb(pos, nor, mat_ids, tri, m.palette, name="unit", slots=m.named, digest=d_vc, vertex_colors=True)
    glb_pbr_vc = pack_glb(
        pos, nor, mat_ids, tri, m.palette, name="unit", slots=m.named, digest=d_pbr_vc, pbr_vertex_colors=True
    )

    out_path = tmp_path / "unit.glb"
    assert write_glb(out_path, glb_pbr) == len(glb_pbr)

    doc_pbr, _ = read_glb_parts(out_path.read_bytes())
    assert "materials" in doc_pbr
    assert extract_slots(doc_pbr)[0][0] == "mount"
    lo, hi = bounds_of_gltf(doc_pbr)
    assert np.allclose(lo, (-0.2, 0.0, 0.0), atol=1e-3)
    assert np.allclose(hi, (0.2, 0.2, 0.2003), atol=1e-3)

    doc_vc, _ = read_glb_parts(glb_vc)
    assert "materials" not in doc_vc
    assert len(doc_vc["meshes"][0]["primitives"]) == 1
    assert "COLOR_0" in doc_vc["meshes"][0]["primitives"][0]["attributes"]

    doc_pbr_vc, _ = read_glb_parts(glb_pbr_vc)
    assert "materials" in doc_pbr_vc
    for prim in doc_pbr_vc["meshes"][0]["primitives"]:
        assert "COLOR_0" in prim["attributes"]


def test_script_helpers_and_cli_slots_json(tmp_path, capsys):
    script = tmp_path / "widget.py"
    script.write_text(
        """
from jig import *

VARIANTS = {"a": {"w": 0.3}, "b": {"w": 0.5}}

def model(p, w=0.3):
    b = p.put(block(w, 0.2, 0.1), "body")
    p.slot("front_mount", b.face("front"))
""".lstrip(),
        encoding="utf-8",
    )
    mod = load_script(script)
    assert set(script_variants(mod, "widget")) == {"a", "b"}
    m, vname, _ = run_script(script, variant="b")
    assert vname == "b" and len(m.named) == 1

    # CLI `jig slots --json` on .py
    capsys.readouterr()
    assert cli_main(["slots", str(script), "--variant", "b", "--json"]) == 0
    slots_py = json.loads(capsys.readouterr().out)
    assert len(slots_py) == 1
    assert slots_py[0]["name"] == "front_mount"
    assert np.allclose(slots_py[0]["at"], [0.0, 0.0, 0.1], atol=1e-5)
    assert np.allclose(slots_py[0]["normal"], [0.0, 0.0, 1.0], atol=1e-5)
    assert np.allclose(slots_py[0]["size"], [0.5, 0.2], atol=1e-5)

    # CLI `jig slots --json` on .glb
    glb_path = tmp_path / "widget.glb"
    assert cli_main(["build", str(script), "--variant", "b", "-o", str(glb_path)]) == 0
    capsys.readouterr()
    assert cli_main(["slots", str(glb_path), "--json"]) == 0
    slots_glb = json.loads(capsys.readouterr().out)
    assert slots_glb == slots_py


# --- Half-space point-inclusion (`contains`) and `build_mesh()` paint-ID -> role-name tests ---


def test_contains_shapes_methods_grids_and_validation():
    b_solid = box(0.0, 1.0, 0.0, 2.0, 0.0, 3.0)
    b_shape = Shape(b_solid.parts)
    m = Model(laid=True)
    m.put(b_solid, "body")
    rp = m.resolved_puts()[0]
    assert isinstance(rp, PlacedPut)

    # Single point (3,) -> 0-d bool ndarray
    pt_in = [0.5, 1.0, 1.5]
    pt_out = [1.5, 1.0, 1.5]
    for fn in (
        lambda pts: jig.contains(b_solid.parts, pts),
        lambda pts: jig.contains(b_solid, pts),
        lambda pts: jig.solid.contains(b_shape, pts),
        lambda pts: jig.solid.contains(rp, pts),
        lambda pts: contains(rp.parts, pts),
        b_shape.contains,
        b_solid.contains,
        rp.contains,
    ):
        res_in = fn(pt_in)
        res_out = fn(pt_out)
        assert isinstance(res_in, np.ndarray) and res_in.dtype == np.bool_ and res_in.shape == ()
        assert isinstance(res_out, np.ndarray) and res_out.dtype == np.bool_ and res_out.shape == ()
        assert bool(res_in) is True
        assert bool(res_out) is False

    # (N, 3) point list
    pts_n = np.array([
        [0.0, 0.0, 0.0],     # on closed low faces (strict=False) -> True
        [1.0, 0.5, 0.5],     # on open high x face (strict=True) -> False
        [0.5, 2.0, 0.5],     # on open high y face (strict=True) -> False
        [0.5, 0.5, 3.0],     # on open high z face (strict=True) -> False
        [0.99, 1.99, 2.99],  # interior -> True
        [-0.01, 0.5, 0.5],   # outside -> False
    ])
    expected_n = np.array([True, False, False, False, True, False], dtype=bool)
    mask_n = b_solid.contains(pts_n)
    assert isinstance(mask_n, np.ndarray) and mask_n.dtype == np.bool_ and mask_n.shape == (6,)
    assert np.array_equal(mask_n, expected_n)
    assert np.array_equal(jig.contains(b_solid.parts, pts_n), expected_n)
    assert np.array_equal(rp.contains(pts_n), expected_n)

    # 3D voxel grid (32, 32, 32, 3)
    xs = np.linspace(-0.25, 1.25, 32)
    ys = np.linspace(-0.25, 2.25, 32)
    zs = np.linspace(-0.25, 3.25, 32)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    assert grid.shape == (32, 32, 32, 3)

    t0 = time.perf_counter()
    mask_g = b_solid.contains(grid)
    dt = time.perf_counter() - t0
    assert isinstance(mask_g, np.ndarray) and mask_g.dtype == np.bool_ and mask_g.shape == (32, 32, 32)
    ref_g = (
        (grid[..., 0] >= -1e-9)
        & (grid[..., 0] < 1.0 - 1e-9)
        & (grid[..., 1] >= -1e-9)
        & (grid[..., 1] < 2.0 - 1e-9)
        & (grid[..., 2] >= -1e-9)
        & (grid[..., 2] < 3.0 - 1e-9)
    )
    assert np.array_equal(mask_g, ref_g)
    assert dt < 0.5, f"32x32x32 voxel grid contains took {dt:.3f}s"

    # Empty parts and empty point arrays
    empty_shape = Shape([])
    res_empty_pt = empty_shape.contains([0.0, 0.0, 0.0])
    assert isinstance(res_empty_pt, np.ndarray) and res_empty_pt.shape == () and bool(res_empty_pt) is False
    res_empty_grid = jig.contains([], grid)
    assert res_empty_grid.shape == (32, 32, 32) and not res_empty_grid.any()
    res_zero_pts = b_solid.contains(np.zeros((0, 3)))
    assert res_zero_pts.shape == (0,) and res_zero_pts.dtype == np.bool_
    res_zero_grid = b_solid.contains(np.zeros((2, 0, 4, 3)))
    assert res_zero_grid.shape == (2, 0, 4) and res_zero_grid.dtype == np.bool_

    # Invalid point shapes raise ValueError (even when parts is empty)
    for bad_pts in (
        1.0,
        [],
        [1.0, 2.0],
        [1.0, 2.0, 3.0, 4.0],
        np.zeros((5, 2)),
        np.zeros((4, 4, 4)),
    ):
        with pytest.raises(ValueError):
            jig.contains(b_solid, bad_pts)
        with pytest.raises(ValueError):
            jig.contains([], bad_pts)


def test_contains_strict_planes_tolerance_unions_seams_and_hulls():
    # Strict vs non-strict planes and boundary tolerance
    h_strict = half("x", 1, 0.5, strict=True)
    h_closed = half("x", 1, 0.5, strict=False)
    p_strict = Shape([[plane((1.0, 0.0, 0.0), 0.5, strict=True)]])
    p_closed = Shape([[plane((1.0, 0.0, 0.0), 0.5, strict=False)]])

    probe = np.array([
        [0.5 - 1e-6, 0.0, 0.0],   # clearly inside
        [0.5 - 5e-10, 0.0, 0.0],  # within default tol=1e-9 of plane (inside side)
        [0.5, 0.0, 0.0],          # exactly on plane
        [0.5 + 5e-10, 0.0, 0.0],  # within default tol=1e-9 of plane (outside side)
        [0.5 + 1e-6, 0.0, 0.0],   # clearly outside
    ])
    assert np.array_equal(h_strict.contains(probe), [True, False, False, False, False])
    assert np.array_equal(p_strict.contains(probe), [True, False, False, False, False])
    assert np.array_equal(h_closed.contains(probe), [True, True, True, True, False])
    assert np.array_equal(p_closed.contains(probe), [True, True, True, True, False])

    # Custom tolerance
    assert np.array_equal(h_strict.contains(probe, tol=0.0), [True, True, False, False, False])
    assert np.array_equal(h_closed.contains(probe, tol=0.0), [True, True, True, False, False])
    assert np.array_equal(h_strict.contains(probe, tol=1e-5), [False, False, False, False, False])
    assert np.array_equal(h_closed.contains(probe, tol=1e-5), [True, True, True, True, True])

    # Multi-part union solid (disjoint + touching boxes)
    u = box(0.0, 0.5, 0.0, 0.5, 0.0, 0.5) | box(0.5, 1.0, 0.0, 0.5, 0.0, 0.5) | box(2.0, 2.5, 0.0, 0.5, 0.0, 0.5)
    assert len(u.parts) == 3
    u_pts = np.array([
        [0.25, 0.25, 0.25],  # part 0
        [0.50, 0.25, 0.25],  # exact seam between box 0 and box 1 -> True
        [0.75, 0.25, 0.25],  # part 1
        [1.50, 0.25, 0.25],  # gap between part 1 and part 2 -> False
        [2.25, 0.25, 0.25],  # part 2
    ])
    assert np.array_equal(u.contains(u_pts), [True, True, True, False, True])

    # Multi-part solid with internal strict/strict decomposition seams (band + multi-section loft)
    frame_band = extrude(rect(0.2, 0.2).band(0.04), 0.1)
    assert len(frame_band.parts) == 4
    band_pts = np.array([
        [0.08, 0.08, 0.05],    # on +x/+y 45-degree mitre seam inside frame wall
        [0.08, -0.08, 0.05],   # on +x/-y mitre seam
        [-0.08, 0.08, 0.05],   # on -x/+y mitre seam
        [-0.08, -0.08, 0.05],  # on -x/-y mitre seam
        [0.0, 0.0, 0.05],      # center hole -> False
        [0.15, 0.0, 0.05],     # outside -> False
    ])
    assert np.array_equal(frame_band.contains(band_pts), [True, True, True, True, False, False])

    stepped = loft((0.0, rect(0.2, 0.2)), (0.1, rect(0.2, 0.2)), (0.2, rect(0.1, 0.1)))
    assert len(stepped.parts) == 2
    assert bool(stepped.contains([0.0, 0.0, 0.1])) is True  # exact internal z=0.1 seam

    # hull(points) solid: sphere-like 120-point hull tested on a 3D grid
    sphere_pts = _fibonacci_sphere(120, radius=0.5, center=(0.2, -0.1, 0.3))
    h_solid = hull(sphere_pts)
    assert bool(h_solid.contains([0.2, -0.1, 0.3])) is True
    assert bool(h_solid.contains([0.2 + 0.4, -0.1, 0.3])) is True
    assert bool(h_solid.contains([0.2 + 0.6, -0.1, 0.3])) is False
    # Vectorized grid over hull matches raw plane evaluation
    gx = np.linspace(-0.4, 0.8, 16)
    gy = np.linspace(-0.7, 0.5, 16)
    gz = np.linspace(-0.3, 0.9, 16)
    hgrid = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1)
    hmask = h_solid.contains(hgrid)
    assert hmask.shape == (16, 16, 16) and hmask.dtype == np.bool_
    # Compare with brute-force plane test
    N = np.array([pl[0] for pl in h_solid.parts[0]], dtype=np.float64)
    D = np.array([pl[1] for pl in h_solid.parts[0]], dtype=np.float64)
    ref_hmask = (hgrid @ N.T < D - 1e-9).all(axis=-1)
    assert np.array_equal(hmask, ref_hmask)


def test_build_mesh_mat_ids_to_role_names_via_public_palette():
    pal = Palette(
        overrides={
            "body": "#606870",
            "signal_custom": {"rgb": "#ff3040", "emissive": True, "emissive_strength": 1.6},
        }
    )
    m = Model(laid=True, palette=pal)
    base = m.put(block(0.4, 0.3, 0.2), "body")
    m.put(block(0.12, 0.12, 0.05).on(base.face("top")), "panel")
    # Repaint front face via p.paint(...)
    m.paint(base.face("front"), "accent")
    # Cut with role= repaint via p.cut(..., role=...)
    m.cut(block(0.14, 0.08, 0.06).into(base.face("right"), lift=0.002), role="trim")
    # Cut with custom palette role via p.inset(..., role=...)
    m.inset(base.face("left"), rect(0.08, 0.08), 0.03, role="signal_custom")
    # Mark with hex colour
    m.mark(base.face("back"), rect(0.1, 0.04), "#22aa88")

    # Resolve mesh strictly through public Model.build_mesh() and Model.palette
    pos, nor, mat_ids, tri = m.build_mesh()
    assert len(tri) > 0 and mat_ids.dtype == np.uint16

    tri_mids = mat_ids[tri[:, 0]]
    unique_mids = [int(mid) for mid in np.unique(tri_mids)]
    assert all(mid >= 1 for mid in unique_mids)

    roles_by_id = {mid: m.palette.name_of(mid) for mid in unique_mids}
    mats_by_id = {mid: m.palette.material_of(mid) for mid in unique_mids}

    expected_roles = {"body", "panel", "accent", "trim", "signal_custom", "color_22aa88"}
    assert set(roles_by_id.values()) == expected_roles

    for mid, role in roles_by_id.items():
        mat = mats_by_id[mid]
        assert isinstance(mat, Material)
        assert mat.name == role
        assert m.palette.id_of(role) == mid

    assert mats_by_id[m.palette.id_of("signal_custom")].emissive is True
    assert mats_by_id[m.palette.id_of("color_22aa88")].rgb == (0x22, 0xAA, 0x88)

    # Cross-check with PlacedPut.material_name / material_id from m.resolved_puts()
    resolved = m.resolved_puts()
    put_roles = {rp.material_id: rp.material_name for rp in resolved if rp.material_id is not None}
    for mid, name in put_roles.items():
        assert m.palette.name_of(mid) == name
        assert m.palette.material_of(mid).name == name
    # Every triangle's paint ID resolves to a non-empty role name via palette.name_of
    tri_role_names = [m.palette.name_of(int(mid)) for mid in tri_mids]
    assert set(tri_role_names) == expected_roles
