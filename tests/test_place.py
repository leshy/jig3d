"""Tests for Model.place(): face/cut repaints and active on/mirror/pose scopes."""

from __future__ import annotations

import numpy as np
import pytest

from jig import Model, QuadCage, Solid, block, box, cyl, frame, pack_glb, rect
from jig import glb as glb_mod


def _role_triangles(model: Model, pos: np.ndarray, pnt: np.ndarray, tri: np.ndarray, role: str):
    """Return `(centroids, normals)` for all triangles carrying `role`."""
    mat_id = model.palette.id_of(role)
    mask = pnt[tri[:, 0]] == mat_id
    if not np.any(mask):
        return np.zeros((0, 3), float), np.zeros((0, 3), float)
    verts = pos[tri[mask]].astype(float)
    centroids = verts.mean(axis=1)
    normals = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    return centroids, normals


def _panel_module(p: Model, w: float = 0.20, h: float = 0.16, d: float = 0.08, face_role: str = "slate"):
    """Reusable sub-model using paint(), inset(role=...), slots(role=...), mark(), and slot()."""
    body = p.put(block(w, h, d), "body")
    front = body.face("front")
    p.paint(body.face("top"), face_role)
    well = p.inset(front, rect(w * 0.5, h * 0.4), 0.015, role="screen", mouth=0.003)
    p.slots(front.at(0.0, -h * 0.3), rect(w * 0.5, h * 0.16), 2, depth=0.01, role="ink")
    p.mark(well, rect(w * 0.3, 0.01), "glow")
    p.slot("front_port", well)
    p.point("anchor", (0.0, h * 0.5, d))


@pytest.mark.parametrize("laid", [True, False])
def test_place_preserves_paint_inset_slots_under_at_turn_on_mirror_and_pose(laid):
    # 1. Direct at + turn (90 deg about Y: +Z -> +X, +Y -> +Y)
    m = Model(laid=laid)
    m.place(_panel_module, at=(0.5, 0.2, -0.1), turn=90)
    pos, _, pnt, tri = m.build_mesh()
    used = {m.palette.name_of(int(i)) for i in np.unique(pnt[tri])}
    assert {"body", "slate", "screen", "ink", "glow"} <= used

    # Top face repainted "slate" sits at y = 0.2 + 0.08 = 0.28 with +Y normal
    c_top, n_top = _role_triangles(m, pos, pnt, tri, "slate")
    assert len(c_top) >= 2
    assert np.allclose(c_top[:, 1], 0.28, atol=1e-4)
    assert np.allclose(n_top, (0.0, 1.0, 0.0), atol=1e-4)

    # Inset floor repainted "screen" faces +X after 90-deg Y turn, at x = 0.5 + 0.08 - 0.015 = 0.565
    c_scr, n_scr = _role_triangles(m, pos, pnt, tri, "screen")
    assert len(c_scr) >= 2
    assert np.allclose(c_scr[:, 0], 0.565, atol=1e-4)
    assert np.allclose(n_scr, (1.0, 0.0, 0.0), atol=1e-4)
    assert m.warnings() == []

    # 2. Active `with p.on(frame(...))` shifts and rotates geometry, repaints, and slots
    m_on = Model(laid=laid)
    with m_on.on(frame(at=(1.0, 0.5, -0.3), z="+x")):
        m_on.place(_panel_module, at=(0.0, 0.0, 0.1))
    pos_on, _, pnt_on, tri_on = m_on.build_mesh()
    assert pos_on[:, 0].min() == pytest.approx(1.1, abs=1e-4)
    assert pos_on[:, 0].max() == pytest.approx(1.18, abs=1e-4)
    c_scr_on, n_scr_on = _role_triangles(m_on, pos_on, pnt_on, tri_on, "screen")
    assert len(c_scr_on) >= 2
    assert np.allclose(c_scr_on[:, 0], 1.165, atol=1e-4)
    assert np.allclose(n_scr_on, (1.0, 0.0, 0.0), atol=1e-4)
    c_top_on, n_top_on = _role_triangles(m_on, pos_on, pnt_on, tri_on, "slate")
    assert len(c_top_on) >= 2
    assert np.allclose(c_top_on[:, 1], 0.58, atol=1e-4)
    assert np.allclose(n_top_on, (0.0, 1.0, 0.0), atol=1e-4)
    assert len(m_on.named) == 1
    assert np.allclose(m_on.named[0][1], (1.165, 0.5, -0.3), atol=1e-4)
    assert np.allclose(m_on.named[0][2], (1.0, 0.0, 0.0), atol=1e-4)
    assert m_on.warnings() == []

    # 3. Active `with p.mirror("x")` doubles offset sub-model with mirrored repaints and slots
    m_single = Model(laid=laid)
    m_single.place(_panel_module, at=(0.35, 0.0, 0.0), turn=90)
    _, _, _, tri_single = m_single.build_mesh()

    m_mir = Model(laid=laid)
    with m_mir.mirror("x"):
        m_mir.place(_panel_module, at=(0.35, 0.0, 0.0), turn=90)
    pos_mir, _, pnt_mir, tri_mir = m_mir.build_mesh()
    assert len(tri_mir) == 2 * len(tri_single)
    assert pos_mir[:, 0].min() == pytest.approx(-pos_mir[:, 0].max(), abs=1e-4)
    c_scr_m, n_scr_m = _role_triangles(m_mir, pos_mir, pnt_mir, tri_mir, "screen")
    pos_side = c_scr_m[:, 0] > 0.0
    neg_side = c_scr_m[:, 0] < 0.0
    assert np.any(pos_side) and np.any(neg_side)
    assert np.allclose(c_scr_m[pos_side, 0], 0.415, atol=1e-4)
    assert np.allclose(c_scr_m[neg_side, 0], -0.415, atol=1e-4)
    assert np.allclose(n_scr_m[pos_side], (1.0, 0.0, 0.0), atol=1e-4)
    assert np.allclose(n_scr_m[neg_side], (-1.0, 0.0, 0.0), atol=1e-4)
    assert len(m_mir.named) == 2
    slot_xs = sorted(float(s[1][0]) for s in m_mir.named)
    assert np.allclose(slot_xs, (-0.415, 0.415), atol=1e-4)
    slot_nx = sorted(float(s[2][0]) for s in m_mir.named)
    assert np.allclose(slot_nx, (-1.0, 1.0), atol=1e-4)
    assert m_mir.warnings() == []

    # 4. Active `with p.pose(...)` (hinge rotation and slide) preserves repaints
    m_pose = Model(laid=laid)
    with m_pose.pose("swing", hinge=((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), turn=(0, 90), at=1.0):
        with m_pose.pose("lift", slide=(0.0, 0.4, 0.0), at=1.0):
            m_pose.place(_panel_module, at=(0.0, 0.0, 0.2))
    pos_p, _, pnt_p, tri_p = m_pose.build_mesh()
    c_scr_p, n_scr_p = _role_triangles(m_pose, pos_p, pnt_p, tri_p, "screen")
    assert len(c_scr_p) >= 2
    assert np.allclose(c_scr_p[:, 0], 0.265, atol=1e-4)
    assert np.allclose(c_scr_p[:, 1], 0.4, atol=0.05)
    assert np.allclose(n_scr_p, (1.0, 0.0, 0.0), atol=1e-4)
    c_top_p, n_top_p = _role_triangles(m_pose, pos_p, pnt_p, tri_p, "slate")
    assert len(c_top_p) >= 2
    assert np.allclose(c_top_p[:, 1], 0.48, atol=1e-4)
    assert np.allclose(n_top_p, (0.0, 1.0, 0.0), atol=1e-4)
    assert m_pose.warnings() == []


@pytest.mark.parametrize("laid", [True, False])
def test_place_cut_role_and_cut_of_scoping_preserved_under_mirror(laid):
    def bracket_sub(p: Model):
        # Two adjacent parts on +X; scoped cutter deliberately extends across X = 0
        # so if cut(of=...) weren't remapped per mirror copy, copy 0's cutter would
        # wrongly slice copy 1's collar.
        base = p.put(box(0.20, 0.40, 0.00, 0.20, 0.00, 0.10), "body")
        collar = p.put(box(0.24, 0.36, 0.04, 0.16, 0.10, 0.16), "panel")
        # Unscoped through-hole on base with copper interior walls
        p.cut(box(0.26, 0.34, 0.06, 0.14, -0.02, 0.05), role="copper")
        # Scoped cut on collar ONLY: extends from x=-0.50 to x=0.32 and deep into base (z=0.02..0.20)
        p.cut(box(-0.50, 0.32, 0.07, 0.13, 0.02, 0.20), role="trim", of=collar)
        assert base.role == "body"

    m = Model(laid=laid)
    with m.mirror("x"):
        m.place(bracket_sub)
    pos, _, pnt, tri = m.build_mesh()

    # Unscoped copper cut walls exist on both +X and -X
    c_cop, _ = _role_triangles(m, pos, pnt, tri, "copper")
    assert np.any(c_cop[:, 0] > 0.2) and np.any(c_cop[:, 0] < -0.2)

    # Scoped trim cut walls exist on BOTH +X and -X collars, strictly at z >= 0.10 (never cutting base)
    c_trm, _ = _role_triangles(m, pos, pnt, tri, "trim")
    assert np.any(c_trm[:, 0] > 0.2) and np.any(c_trm[:, 0] < -0.2)
    assert c_trm[:, 2].min() >= 0.10 - 1e-4

    # Both mirrored collars keep their outer slab x in [0.32..0.36] and [-0.36..-0.32]
    # (would be completely wiped out if opposite copy's cutter [-0.50..0.32] weren't per-copy isolated)
    c_pan, _ = _role_triangles(m, pos, pnt, tri, "panel")
    assert c_pan[:, 0].max() > 0.34
    assert c_pan[:, 0].min() < -0.34
    assert m.warnings() == []

    # Sub-model cutting a parent Part passed via knob (`of=target`) must also resolve cleanly
    def punch_sub(p: Model, target):
        p.cut(box(-0.03, 0.03, -0.03, 0.03, 0.05, 0.15), role="accent", of=target)

    m_parent = Model(laid=laid)
    plate = m_parent.put(box(-0.3, 0.3, -0.1, 0.1, 0.0, 0.1), "body")
    untouched = m_parent.put(box(-0.3, 0.3, -0.1, 0.1, 0.1, 0.14), "panel")
    with m_parent.mirror("x"):
        m_parent.place(punch_sub, at=(0.15, 0.0, 0.0), target=plate)
    pos_p, _, pnt_p, tri_p = m_parent.build_mesh()
    c_acc, _ = _role_triangles(m_parent, pos_p, pnt_p, tri_p, "accent")
    assert np.any(c_acc[:, 0] > 0.1) and np.any(c_acc[:, 0] < -0.1)
    assert c_acc[:, 2].max() <= 0.10 + 1e-4
    assert untouched.role == "panel"


def test_place_multi_axis_mirror_and_nested_on_scopes():
    def badge_sub(p: Model):
        part = p.put(block(0.10, 0.08, 0.04), "body")
        p.paint(part.face("front"), "accent")
        p.slot("badge", part.face("front"))

    # 1. Double mirror (X and Z) -> 4 symmetric copies, 4x tris, 4 slots, 4 repainted faces
    m1 = Model(laid=True)
    m1.place(badge_sub, at=(0.25, 0.0, 0.30))
    _, _, _, tri1 = m1.build_mesh()

    m4 = Model(laid=True)
    with m4.mirror("x"):
        with m4.mirror("z"):
            m4.place(badge_sub, at=(0.25, 0.0, 0.30))
    pos4, _, pnt4, tri4 = m4.build_mesh()
    assert len(tri4) == 4 * len(tri1)
    assert pos4[:, 0].min() == pytest.approx(-pos4[:, 0].max(), abs=1e-4)
    assert pos4[:, 2].min() == pytest.approx(-pos4[:, 2].max(), abs=1e-4)

    c_acc, n_acc = _role_triangles(m4, pos4, pnt4, tri4, "accent")
    quadrants = {(1 if c[0] > 0 else -1, 1 if c[2] > 0 else -1) for c in c_acc}
    assert quadrants == {(1, 1), (-1, 1), (1, -1), (-1, -1)}
    for qx, qz in quadrants:
        qmask = ((c_acc[:, 0] > 0) == (qx > 0)) & ((c_acc[:, 2] > 0) == (qz > 0))
        assert np.allclose(n_acc[qmask], (0.0, 0.0, float(qz)), atol=1e-4)

    assert len(m4.named) == 4
    slot_quads = {(1 if s[1][0] > 0 else -1, 1 if s[1][2] > 0 else -1) for s in m4.named}
    assert slot_quads == quadrants
    assert len(m4.points) == 4
    assert m4.warnings() == []

    # 2. `with p.on(offset_frame): with p.mirror("x"):` mirrors across the frame's X=0.5 plane
    m_local_mir = Model(laid=True)
    with m_local_mir.on(frame(at=(0.5, 0.0, 0.0), z="+z")):
        with m_local_mir.mirror("x"):
            m_local_mir.place(badge_sub, at=(0.2, 0.0, 0.0))
    pos_lm, _, pnt_lm, tri_lm = m_local_mir.build_mesh()
    c_lm, _ = _role_triangles(m_local_mir, pos_lm, pnt_lm, tri_lm, "accent")
    left_m = c_lm[:, 0] < 0.5
    right_m = c_lm[:, 0] > 0.5
    assert np.any(left_m) and np.any(right_m)
    assert c_lm[left_m, 0].mean() == pytest.approx(0.3, abs=1e-4)
    assert c_lm[right_m, 0].mean() == pytest.approx(0.7, abs=1e-4)
    assert sorted(round(float(s[1][0]), 2) for s in m_local_mir.named) == [0.3, 0.7]

    # 3. `with p.mirror("x"): with p.on(rotated_frame):` mirrors the entire rotated frame across world X=0
    m_rot_mir = Model(laid=True)
    with m_rot_mir.mirror("x"):
        with m_rot_mir.on(frame(at=(0.5, 0.0, 0.0), z="+x")):
            m_rot_mir.place(badge_sub, at=(0.0, 0.0, 0.1))
    pos_rm, _, pnt_rm, tri_rm = m_rot_mir.build_mesh()
    c_rm, n_rm = _role_triangles(m_rot_mir, pos_rm, pnt_rm, tri_rm, "accent")
    pos_m = c_rm[:, 0] > 0.0
    neg_m = c_rm[:, 0] < 0.0
    assert np.allclose(c_rm[pos_m, 0], 0.64, atol=1e-4)
    assert np.allclose(c_rm[neg_m, 0], -0.64, atol=1e-4)
    assert np.allclose(n_rm[pos_m], (1.0, 0.0, 0.0), atol=1e-4)
    assert np.allclose(n_rm[neg_m], (-1.0, 0.0, 0.0), atol=1e-4)

    # 4. Nested `with p.on(outer): with p.on(inner):`
    m_nested_on = Model(laid=True)
    with m_nested_on.on(frame(at=(1.0, 0.0, 0.0), z="+x")):
        with m_nested_on.on(frame(at=(0.0, 0.2, 0.1), z="+z")):
            m_nested_on.place(badge_sub)
    pos_no, _, pnt_no, tri_no = m_nested_on.build_mesh()
    c_no, n_no = _role_triangles(m_nested_on, pos_no, pnt_no, tri_no, "accent")
    assert np.allclose(c_no[:, 0], 1.14, atol=1e-4)
    assert np.allclose(c_no[:, 1], 0.20, atol=0.05)
    assert np.allclose(n_no, (1.0, 0.0, 0.0), atol=1e-4)


def test_nested_place_with_quadcage_sculpts_repaints_and_scopes():
    def leaf_pod(p: Model):
        hull = p.put(block(0.10, 0.10, 0.12), "body")
        p.paint(hull.face("front"), "accent")
        p.cut(block(0.04, 0.04, 0.06).into(hull.face("top"), lift=0.005), role="trim", of=hull)
        dome = QuadCage.ellipsoid(0.04, 0.04, 0.04, center=(0.0, 0.0, 0.16), nu=8, nv=6).subdivide(1)
        p.sculpt(dome, "glass")
        p.slot("pod_tip", hull.face("front"))

    def wing_assembly(p: Model):
        spar = p.put(block(0.08, 0.06, 0.20).move(0.0, 0.0, -0.20), "panel")
        p.paint(spar.face("top"), "hazard")
        with p.on(frame(at=(0.0, 0.0, 0.0), z="+z")):
            p.place(leaf_pod, at=(0.0, 0.0, 0.0))

    m = Model(laid=True)
    with m.pose("deploy", slide=(0.0, 0.3, 0.0), at=1.0):
        with m.mirror("x"):
            with m.on(frame(at=(0.4, 0.0, 0.0), z="+x")):
                m.place(wing_assembly)

    pos, _, pnt, tri = m.build_mesh()
    used = {m.palette.name_of(int(i)) for i in np.unique(pnt[tri])}
    assert {"body", "panel", "accent", "trim", "hazard", "glass"} <= used

    # Repaints from BOTH leaf and wing land symmetrically on both sides at y ~ 0.3
    for role in ("accent", "trim", "hazard", "glass"):
        c_r, _ = _role_triangles(m, pos, pnt, tri, role)
        assert np.any(c_r[:, 0] > 0.2) and np.any(c_r[:, 0] < -0.2), f"{role} missing on one mirrored side"
        assert c_r[:, 1].mean() == pytest.approx(0.3, abs=0.06)

    # Every mirrored QuadCage sculpt keeps outward watertight winding (positive signed volume)
    assert len(m.sculpts) == 2
    for cage, _, _, _ in m.sculpts:
        ok, vol = cage.is_watertight()
        assert ok and vol > 0.0

    # Slots from nested leaf_pod are mirrored to both sides and lifted by pose
    assert len(m.named) == 2
    xs = sorted(float(s[1][0]) for s in m.named)
    assert np.allclose(xs, (-0.52, 0.52), atol=1e-4)
    for _, at_v, _, _ in m.named:
        assert at_v[1] == pytest.approx(0.3, abs=1e-4)
    assert m.warnings() == []
    assert sum(m.cost().values()) == len(tri)


def test_place_transforms_child_hinges_and_smooth_cylinder_normals():
    def hinged_roller(p: Model):
        with p.pose("flap", hinge=((0.0, 0.1, 0.0), (0.0, 0.1, 0.2)), turn=(0, 30), at=0.5):
            p.put(block(0.1, 0.02, 0.1), "panel")
        p.put(Solid(cyl("y", 0.0, 0.0, 0.05, 0.0, 0.1, n=12, smooth=True).parts), "steel")

    m = Model(laid=True)
    with m.on(frame(at=(1.0, 0.5, 0.0), z="+z")):
        m.place(hinged_roller, at=(0.2, 0.0, 0.0), turn=180)

    assert "flap" in m.hinges and m.hinges["flap"] is not None
    a, b = m.hinges["flap"]
    assert np.allclose(a, (1.2, 0.6, 0.0), atol=1e-5)
    assert np.allclose(b, (1.2, 0.6, -0.2), atol=1e-5)

    # Verify smooth cylinder normals point radially outward from cylinder axis at (1.2, y, 0.0)
    pos, nor, pnt, tri = m.build_mesh()
    steel_id = m.palette.id_of("steel")
    steel_tris = tri[pnt[tri[:, 0]] == steel_id]
    v = pos[steel_tris].reshape(-1, 3)
    nv = nor[steel_tris].reshape(-1, 3)
    side_mask = np.abs(nv[:, 1]) < 0.5
    assert np.any(side_mask)
    radial = v[side_mask] - np.array([1.2, 0.0, 0.0])
    radial[:, 1] = 0.0
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    assert np.all((nv[side_mask] * radial).sum(axis=1) > 0.99)


def test_place_glb_export_digest_determinism_and_cache_invalidation():
    def build_model(face_role: str = "slate") -> Model:
        m = Model(laid=True)
        with m.on(frame(at=(0.0, 0.1, 0.0), z="+z")):
            with m.mirror("x"):
                m.place(_panel_module, at=(0.3, 0.0, 0.0), face_role=face_role)
        return m

    m1 = build_model("slate")
    m2 = build_model("slate")
    m3 = build_model("copper")

    pos1, nor1, pnt1, tri1 = m1.build_mesh()
    d1 = m1.digest()
    d2 = m2.digest()
    d3 = m3.digest()
    assert d1 == d2
    assert d1 != d3

    glb1 = pack_glb(pos1, nor1, pnt1, tri1, m1.palette, name="placed", slots=m1.named, digest=d1)
    pos2, nor2, pnt2, tri2 = m2.build_mesh()
    glb2 = pack_glb(pos2, nor2, pnt2, tri2, m2.palette, name="placed", slots=m2.named, digest=d2)
    assert glb1 == glb2

    doc, _ = glb_mod.read_glb_parts(glb1)
    mat_names = {mat["name"] for mat in doc["materials"]}
    assert {"body", "slate", "screen", "ink", "glow"} <= mat_names
    slots = glb_mod.extract_slots(doc)
    assert len(slots) == 2
    assert sorted(round(float(s[1][0]), 3) for s in slots) == [-0.3, 0.3]

    # Calling place() after build_mesh() invalidates mesh cache cleanly
    def extra_paint_sub(p: Model):
        part = p.put(block(0.05, 0.05, 0.05), "body")
        p.paint(part.face("front"), "led_red")

    m1.place(extra_paint_sub, at=(0.0, 0.5, 0.0))
    _, _, pnt_after, _ = m1.build_mesh()
    assert m1.palette.id_of("led_red") in set(int(x) for x in np.unique(pnt_after))
    assert m1.digest() != d1
