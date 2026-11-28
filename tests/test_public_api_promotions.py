"""Tests for promoted SP3 geometry, meshing, and adapter helpers in `jig.__all__`, plus `Model.box`/`Model.pinned`."""

from __future__ import annotations

import math

import numpy as np
import pytest

import jig
from jig import (
    Features,
    Laid,
    Mesh,
    Model,
    Palette,
    Part,
    Shape,
    Solid,
    axes,
    block,
    bounds,
    box,
    clip_shape,
    cyl,
    digest,
    extrude,
    frame,
    half,
    mesh,
    mesh_solid,
    painted,
    plane,
    poly,
    rect,
    repaint,
    slab,
    volume,
)


PROMOTED_SYMBOLS = (
    "bounds",
    "clip_shape",
    "mesh_solid",
    "mesh",
    "digest",
    "Mesh",
    "Laid",
    "Features",
    "painted",
    "repaint",
    "axes",
)

FORBIDDEN_INTERNALS = (
    "_plane",
    "_lay",
    "_features",
    "_places",
    "_dot",
    "_sub",
    "_cross",
    "_clip",
    "_quad",
    "_dedup",
    "_faces",
    "_split",
    "_union",
    "_merge",
    "_hull2",
    "_islands",
    "_vec",
)


def test_promoted_symbols_in_all_and_no_private_leaks():
    all_set = set(jig.__all__)
    for name in PROMOTED_SYMBOLS:
        assert name in all_set, f"{name!r} missing from jig.__all__"
        assert hasattr(jig, name), f"{name!r} missing on jig module"
    for forbidden in FORBIDDEN_INTERNALS:
        assert forbidden not in all_set, f"private internal {forbidden!r} must not be in jig.__all__"
    assert all(not name.startswith("_") for name in jig.__all__)
    # Backwards compatibility: legacy private submodules remain importable until SP3 migrates (#1201)
    for mod_name in ("_plane", "_lay", "_features", "_places"):
        assert hasattr(jig, mod_name), f"legacy private module jig.{mod_name} must remain intact"


# --- bounds() ---


def test_bounds_accepts_shape_solid_placed_put_and_raw_parts():
    b = box(-0.2, 0.4, 0.1, 0.5, -0.3, 0.2)
    s = Shape(b.parts)
    m = Model()
    m.put(b, "body")
    placed = m.resolved_puts()[0]

    for obj in (b, s, placed, b.parts, (p for p in b.parts)):
        got = bounds(obj)
        assert got is not None
        lo, hi = got
        assert lo.dtype == np.float64 and hi.dtype == np.float64
        assert np.allclose(lo, (-0.2, 0.1, -0.3))
        assert np.allclose(hi, (0.4, 0.5, 0.2))

    assert bounds([]) is None
    assert bounds(Shape([])) is None


def test_bounds_unbounded_and_large_scale():
    got = bounds(slab("y", 0.0, 2.0), fallback_half=10.0)
    assert got is not None
    lo, hi = got
    assert np.allclose(lo, (-10.0, 0.0, -10.0))
    assert np.allclose(hi, (10.0, 2.0, 10.0))

    far_box = box(120.0, 140.0, -5.0, 15.0, 200.0, 250.0)
    got_far = bounds(far_box)
    assert got_far is not None
    assert np.allclose(got_far[0], (120.0, -5.0, 200.0))
    assert np.allclose(got_far[1], (140.0, 15.0, 250.0))


def test_bounds_clip_box_matches_legacy_part_clip():
    # Partial overlap with clip_box (shapevox._part_slices / piecekit.solid._cells pattern)
    part = box(-0.5, 1.5, -0.2, 0.8, 0.0, 1.0).parts[0]
    clip_lo, clip_hi = (0.0, 0.0, 0.0), (1.0, 0.5, 0.5)
    got = bounds([part], clip_box=(clip_lo, clip_hi))
    assert got is not None
    assert np.allclose(got[0], (0.0, 0.0, 0.0))
    assert np.allclose(got[1], (1.0, 0.5, 0.5))

    # Unbounded half-space clipped to clip_box
    h = half("x", 1, 0.3)
    got_h = bounds(h, clip_box=((0.0, -1.0, -2.0), (1.0, 1.0, 2.0)))
    assert got_h is not None
    assert np.allclose(got_h[0], (0.0, -1.0, -2.0))
    assert np.allclose(got_h[1], (0.3, 1.0, 2.0))

    # Disjoint clip_box returns None
    assert bounds([part], clip_box=((5.0, 5.0, 5.0), (6.0, 6.0, 6.0))) is None

    # Inverted/zero-width clip_box returns None
    assert bounds([part], clip_box=((1.0, 0.0, 0.0), (0.0, 1.0, 1.0))) is None
    assert bounds([part], clip_box=((0.0, 0.0, 0.0), (0.0, 1.0, 1.0))) is None

    # Large-scale clip_box (> 100 m) works without artificial clipping at BIG
    big = box(100.0, 160.0, 0.0, 50.0, 0.0, 50.0)
    got_big = bounds(big, clip_box=((110.0, 10.0, 5.0), (150.0, 40.0, 45.0)))
    assert got_big is not None
    assert np.allclose(got_big[0], (110.0, 10.0, 5.0))
    assert np.allclose(got_big[1], (150.0, 40.0, 45.0))

    # Validation errors on bad clip_box
    with pytest.raises(ValueError):
        bounds([part], clip_box=((0, 0), (1, 1)))
    with pytest.raises(ValueError):
        bounds([part], clip_box=((0, 0, float("nan")), (1, 1, 1)))
    with pytest.raises(ValueError):
        bounds([part], clip_box=((0, 0, 0),))


# --- mesh_solid() ---


def test_mesh_solid_accepts_shape_solid_placed_put_and_raw_parts():
    s = block(0.4, 0.3, 0.2).chamfer(0.02)
    sh = Shape(s.parts)
    m = Model()
    m.put(s, "steel")
    placed = m.resolved_puts()[0]

    ref = jig._plane.mesh_solid(s.parts)
    for obj in (s, sh, placed, s.parts):
        pos, nor, mid, tri = mesh_solid(obj)
        assert pos.dtype == np.float32
        assert mid.dtype == np.uint16 and (mid == 1).all()
        assert tri.dtype == np.uint32 and len(tri) > 0
        assert np.array_equal(pos, ref[0])
        assert np.array_equal(nor, ref[1])
        assert np.array_equal(mid, ref[2])
        assert np.array_equal(tri, ref[3])

    empty = mesh_solid([])
    assert empty[0].shape == (0, 3) and empty[3].shape == (0, 3)

    large = box(100.0, 110.0, 0.0, 10.0, 0.0, 10.0)
    lpos, _, _, ltri = mesh_solid(large)
    assert lpos.dtype == np.float64 and len(ltri) == 12


# --- clip_shape() / Shape.clip() / Solid.clip() ---


def test_clip_shape_and_shape_clip_semantics():
    sh = Shape([[(np.asarray(n, float), float(d), False, None) for n, d, _, _ in box(0, 1, 0, 1, 0, 1).parts[0]]])

    # Cut in half along +x: x <= 0.4
    half_x = sh.clip((1, 0, 0), 0.4)
    assert isinstance(half_x, Shape)
    assert len(half_x.parts) == 1 and len(half_x.parts[0]) == 6  # redundant x<=1 plane pruned
    lo, hi = bounds(half_x)
    assert np.allclose(lo, (0, 0, 0)) and np.allclose(hi, (0.4, 1, 1))

    # clip_shape agrees identically with Shape.clip and accepts unnormalized normals
    half_x2 = clip_shape(sh, (2, 0, 0), 0.8)
    assert half_x2 is not None
    lo2, hi2 = bounds(half_x2)
    assert np.allclose(lo2, lo) and np.allclose(hi2, hi)

    # Accepts raw parts too
    half_raw = clip_shape(sh.parts, (1, 0, 0), 0.4)
    assert half_raw is not None and np.allclose(bounds(half_raw)[1], (0.4, 1, 1))

    # Empty / zero-volume clips return None
    assert sh.clip((1, 0, 0), 0.0) is None
    assert sh.clip((1, 0, 0), -0.5) is None
    assert sh.clip((-1, 0, 0), -1.0) is None

    # No-op clip far outside prunes the redundant clip plane and keeps 6 faces
    same = sh.clip((1, 0, 0), 5.0)
    assert same is not None and len(same.parts[0]) == 6
    assert np.allclose(bounds(same)[1], (1, 1, 1))

    # strict=True sets strict flag on the newly added clip plane
    strict_cut = sh.clip((1, 0, 0), 0.5, strict=True)
    assert strict_cut is not None
    assert not strict_cut.contains((0.5, 0.5, 0.5), tol=0.0)
    assert half_x.contains((0.4, 0.5, 0.5), tol=0.0)

    # Sequential 5-way box carve matches dogmesh.py:carve
    lo_c, hi_c = np.array([0.25, 0.25, 0.25]), np.array([0.75, 0.75, 0.75])
    pieces, rest = [], sh
    for a, side in ((0, -1), (1, -1), (1, 1), (2, -1), (2, 1)):
        n = np.zeros(3)
        n[a] = 1.0
        if side < 0:
            piece, rest = rest.clip(n, lo_c[a]), rest.clip(-n, -lo_c[a])
        else:
            piece, rest = rest.clip(-n, -hi_c[a]), rest.clip(n, hi_c[a])
        if piece is not None:
            pieces.append(piece)
        if rest is None:
            break
    assert len(pieces) == 5
    vol_sum = sum(volume(Solid(pc.parts)) for pc in pieces)
    assert math.isclose(vol_sum, 1.0 - 0.75 * 0.5 * 0.5, rel_tol=1e-6)


def test_solid_clip_preserves_type_metadata_and_handles_multipart_and_smooth():
    # Multi-part concave L-shape: clipping drops one part and keeps the other
    L = extrude(poly([(0, 0), (0.3, 0), (0.3, 0.1), (0.1, 0.1), (0.1, 0.3), (0, 0.3)]), 0.2)
    assert len(L.parts) == 2
    clipped = L.clip((-1, 0, 0), -0.15)  # keep x >= 0.15
    assert isinstance(clipped, Solid)
    assert len(clipped.parts) == 1
    assert math.isclose(volume(clipped), 0.15 * 0.1 * 0.2, rel_tol=1e-6)

    # Smooth cylinder retains smooth metadata on curved side walls after clipping
    c = cyl("z", 0.0, 0.0, 0.2, 0.0, 0.5, n=12)
    c_half = c.clip((1, 0, 0), 0.0)
    assert c_half is not None
    assert any(pl[3] is not None for pl in c_half.parts[0]), "smooth cylinder sides keep smooth tuple"

    # Invalid clip plane normals raise ValueError
    with pytest.raises(ValueError):
        c.clip((0, 0, 0), 0.5)
    with pytest.raises(ValueError):
        c.clip((1, 0), 0.5)
    with pytest.raises(ValueError):
        c.clip((1, 0, float("nan")), 0.5)


# --- mesh() & digest() ---


def test_low_level_mesh_and_digest():
    pal = Palette()
    a = box(0, 0.4, 0, 0.4, 0, 0.2)
    b = box(0.1, 0.3, 0.1, 0.3, 0.1, 0.3)
    puts = [(a.parts, "body"), (b.parts, None)]
    lo, hi = (-1, -1, -1), (1, 1, 1)

    pos, nor, mid, tri = mesh(puts, lo, hi, palette=pal)
    assert pos.dtype == np.float32 and nor.dtype == np.float32
    assert mid.dtype == np.uint16 and tri.dtype == np.uint32
    assert len(tri) > 12 and (mid == pal.id_of("body")).all()

    # Scoped cut_of leaves untargeted put untouched
    c = box(0, 0.4, 0, 0.4, 0.15, 0.3)
    puts_scoped = [(a.parts, 1), (c.parts, 2), (b.parts, None)]
    _, _, mid_sc, tri_sc = mesh(puts_scoped, lo, hi, cut_of={2: frozenset({1})})
    assert (mid_sc[tri_sc[:, 0]] == 1).any() and (mid_sc[tri_sc[:, 0]] == 2).any()

    d1 = digest(puts, lo, hi)
    d2 = digest(puts, lo, hi)
    d3 = digest([(a.parts, "panel"), (b.parts, None)], lo, hi)
    assert isinstance(d1, str) and len(d1) == 16 and d1 == d2 and d1 != d3

    # Regression for zero-area sliver join (formerly tested via private _mesh._union/_merge in SP3)
    sliver_a = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    sliver_b = [(2.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    assert jig._plane._union(sliver_a, sliver_b, (0.0, 0.0, 1.0)) is None
    assert len(jig._plane._merge([sliver_a, sliver_b], (0.0, 0.0, 1.0))) == 2


# --- Mesh & Laid ---


def test_mesh_and_laid_containers_and_proud():
    assert math.isclose(Mesh.PROUD, 0.1)
    assert math.isclose(Laid.PROUD, 0.1)

    pal = Palette()
    m = Mesh((0, 0, 0), (0.5, 0.5, 0.5), palette=pal)
    assert np.allclose(m.lo, (-0.1, -0.1, -0.1)) and np.allclose(m.hi, (0.6, 0.6, 0.6))
    m.put(box(0, 0.5, 0, 0.5, 0, 0.1).parts, "body")
    m.put(box(0.2, 0.3, 0.2, 0.3, 0.1, 0.15).parts, "trim")
    pos_w, _, mid_w, tri_w = m.mesh()
    assert len(tri_w) > 22

    ld = Laid((0, 0, 0), (0.5, 0.5, 0.5), palette=pal)
    ld.puts = list(m.puts)
    ld.lines = [("test.py", 1), ("test.py", 2)]
    pos_l, _, mid_l, tri_l = ld.mesh()
    assert len(tri_l) == 12 + 10  # laid skips re-cutting host face and drops buried bolt seat
    assert ld.warnings() == []
    assert ld.cost() == {("test.py", 1): 12, ("test.py", 2): 10}
    assert ld.digest() != m.digest()
    rep = ld.report()
    assert rep and "triangles 22 (laid)" in rep[0]

    # Subclassing Mesh and Laid works cleanly (lowpoly.Mesh / piecekit._lay.Laid pattern)
    class CustomMesh(Mesh):
        pass

    class CustomLaid(Laid, CustomMesh):
        pass

    cl = CustomLaid((0, 0, 0), (0.5, 0.5, 0.5), palette=pal)
    cl.puts = list(m.puts)
    cl.lines = [("test.py", 1), ("test.py", 2)]
    assert len(cl.mesh()[3]) == 22


# --- Features, painted, repaint ---


def test_features_mixin_painted_and_repaint():
    class MiniBuilder(Features):
        def __init__(self):
            self.statements = []
            self.points = []
            self._features_init()

        def _state(self, kind, solid, paint=None, **options):
            parts = solid.parts if hasattr(solid, "parts") else solid
            self.statements.append((kind, parts, paint, options, ("mini.py", len(self.statements) + 1)))

        def _point(self, name, v, fits, on):
            self.points.append((name, v, fits, on))

        def put(self, solid, paint):
            return self._draw("put", solid, paint)

        def cut(self, solid, role=None, mouth=0.0, of=None):
            return self._cut(solid, role, mouth, of=of)

    b = MiniBuilder()
    with b.mirror("x"):
        part = b.put(block(0.2, 0.2, 0.1).move(0.2, 0, 0), "body")
        assert isinstance(part, Part)
        b.paint(part.face("front"), "accent")
        fl = b.inset(part.face("right"), 0.03, 0.02, role="screen")
        b.slot(("r_slot", "l_slot"), fl)

    assert [nm for nm, *_ in b.named] == ["r_slot", "l_slot"]

    pal = Palette()
    m = Laid((-1, -1, -1), (1, 1, 1), palette=pal)
    for _, parts, paint, _, line in b.statements:
        m.puts.append((parts, paint))
        m.lines.append(line)
    raw_dig = m.digest()
    raw_mesh = m.mesh()

    # Direct repaint() with a minimal custom .id_of() palette adapter
    custom_idx = {"body": 1, "accent": 7, "screen": 9}

    class _IdxPal:
        def id_of(self, role):
            return custom_idx[role]

    remapped_pnt = np.full_like(raw_mesh[2], 1)
    rp_pos, rp_nor, rp_pnt, rp_tri = repaint((raw_mesh[0], raw_mesh[1], remapped_pnt, raw_mesh[3]), b.painted, _IdxPal())
    assert (rp_pnt == 7).any() and (rp_pnt == 9).any()

    # painted() wrapper applies repaints on .mesh() and changes .digest()
    wrapped = painted(m, b.painted)
    assert wrapped.digest() != raw_dig
    _, _, wpnt, wtri = wrapped.mesh()
    tri_roles = wpnt[wtri[:, 0]]
    assert (tri_roles == pal.id_of("accent")).any()
    assert (tri_roles == pal.id_of("screen")).any()


# --- axes() ---


def test_axes_orthonormal_right_handed_basis():
    for n_in in ((0, 0, 1), (0, 0, -1), (1, 0, 0), (0, 1, 0), (0, -1, 0), (3, 4, 0), (1, 1, 1)):
        x, y = axes(n_in)
        n = np.asarray(n_in, float)
        n /= np.linalg.norm(n)
        assert math.isclose(float(np.linalg.norm(x)), 1.0, abs_tol=1e-9)
        assert math.isclose(float(np.linalg.norm(y)), 1.0, abs_tol=1e-9)
        assert abs(float(x @ y)) < 1e-9
        assert abs(float(x @ n)) < 1e-9
        assert abs(float(y @ n)) < 1e-9
        assert np.allclose(np.cross(x, y), n, atol=1e-9)

    # Level faces (+y, -y): y points away from front (-z)
    _, y_top = axes((0, 1, 0))
    assert np.allclose(y_top, (0, 0, -1))
    # Upright front face (+z): x right (+x), y up (+y)
    x_front, y_front = axes((0, 0, 1))
    assert np.allclose(x_front, (1, 0, 0)) and np.allclose(y_front, (0, 1, 0))
    # Matches frame(z=...)
    f = frame(at=(0, 0, 0), z="+x")
    x_r, y_r = axes((1, 0, 0))
    assert np.allclose(f.x, x_r) and np.allclose(f.y, y_r)


# --- Model.box() & Model.pinned ---


@pytest.mark.parametrize("laid", [True, False])
def test_model_box_and_pinned(laid):
    m = Model(laid=laid)
    assert m.pinned is None

    m.put(box(0, 1, 0, 1, 0, 1), "body")
    pos_unpinned, _, _, _ = m.build_mesh()
    assert np.allclose(pos_unpinned.min(0), (0, 0, 0))
    assert np.allclose(pos_unpinned.max(0), (1, 1, 1))

    # Pinning box sets m.pinned, invalidates cache, and clips CSG outside lo..hi +- Mesh.PROUD
    m.box((0.0, 0.0, 0.0), (0.3, 0.3, 0.3))
    assert m.pinned == ((0.0, 0.0, 0.0), (0.3, 0.3, 0.3))
    pos_pinned, _, _, _ = m.build_mesh()
    assert np.allclose(pos_pinned.min(0), (0.0, 0.0, 0.0))
    assert np.allclose(pos_pinned.max(0), (0.3 + Mesh.PROUD, 0.3 + Mesh.PROUD, 0.3 + Mesh.PROUD), atol=1e-5)

    # Expanding pinned box invalidates cache again and restores full 1 m cube
    m.box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert m.pinned == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    pos_full, _, _, _ = m.build_mesh()
    assert np.allclose(pos_full.max(0), (1.0, 1.0, 1.0))
