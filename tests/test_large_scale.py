"""Tests for large-scale (100-1000 m) and off-origin CSG models, precision, and unbounded fallbacks."""

from __future__ import annotations

import numpy as np
import pytest

from jig import (
    Model,
    QuadCage,
    Solid,
    block,
    body,
    box,
    extrude,
    half,
    hull,
    lathe,
    loft,
    poly,
    project_cage,
    rect,
    ring,
    slab,
    sweep,
    tris,
    volume,
)
from jig import _plane
from jig.cli import main as cli_main
from jig.glb import bounds_of_gltf, read_glb_parts


@pytest.mark.parametrize("laid", [True, False])
def test_large_centered_and_off_origin_blocks_intact_end_caps(laid):
    # 280 m centered block (reproduces issue #999: previously clipped to -50.1..50.1 dropping both end caps)
    p = Model(laid=laid)
    spine = p.put(block(12, 10, 280).move(0, 0, -140), "body")
    pos, nor, _, tri = p.build_mesh()
    assert len(tri) == 12
    assert np.allclose(pos.min(0), (-6.0, -5.0, -140.0), atol=1e-4)
    assert np.allclose(pos.max(0), (6.0, 5.0, 140.0), atol=1e-4)
    # Verify both +Z and -Z end caps exist with outward normals
    cap_pos = (nor[:, 2] > 0.99).any()
    cap_neg = (nor[:, 2] < -0.99).any()
    assert cap_pos and cap_neg
    assert np.allclose(spine.face("front").origin, (0.0, 0.0, 140.0), atol=1e-4)
    assert np.allclose(spine.face("back").origin, (0.0, 0.0, -140.0), atol=1e-4)
    assert abs(volume(spine.solid) - 12.0 * 10.0 * 280.0) < 1e-2
    assert tris(spine.solid) == 12
    assert p.warnings() == []

    # 300 m and 500 m off-origin blocks (z = 100..400, x = 200..700)
    p2 = Model(laid=laid)
    b1 = p2.put(box(-10, 10, -8, 8, 100, 400), "body")
    b2 = p2.put(box(200, 700, -5, 5, -5, 5), "panel")
    pos2, nor2, _, tri2 = p2.build_mesh()
    assert len(tri2) == 24
    assert np.allclose(pos2.min(0), (-10.0, -8.0, -5.0), atol=1e-3)
    assert np.allclose(pos2.max(0), (700.0, 8.0, 400.0), atol=1e-3)
    assert np.allclose(b1.face("front").origin, (0.0, 0.0, 400.0), atol=1e-4)
    assert np.allclose(b1.face("back").origin, (0.0, 0.0, 100.0), atol=1e-4)
    assert np.allclose(b2.face("right").origin, (700.0, 0.0, 0.0), atol=1e-4)
    assert np.allclose(b2.face("left").origin, (200.0, 0.0, 0.0), atol=1e-4)
    assert abs(volume(b1.solid) - 20.0 * 16.0 * 300.0) < 1e-1
    assert abs(volume(b2.solid) - 500.0 * 10.0 * 10.0) < 1e-1
    assert p2.warnings() == []


@pytest.mark.parametrize("laid", [True, False])
def test_large_scale_cuts_insets_slots_paint_marks_and_chamfers(laid):
    p = Model(laid=laid)
    # 300 m rotated, off-origin module with fine 2 mm chamfers and 0.3 mm surface marks
    hull_part = p.put(
        block(24.0, 20.0, 300.0).corner(1.0, "front&top&right").chamfer(0.002).turn("y", 37).move(120.0, 40.0, 250.0),
        "body",
    )
    front = hull_part.face("out")
    side = hull_part.faces("upright")[0]

    # Face repaint, recessed inset with bevelled mouth, 0.3 mm proud mark, vent slots, and scoped cut
    p.paint(side, "slate")
    well = p.inset(front, rect(10.0, 8.0), 1.5, role="screen", mouth=0.15)
    p.mark(well, rect(6.0, 0.4), "glow")
    p.slots(front.at(0.0, -6.5), rect(10.0, 2.5), 3, depth=0.6, role="ink", mouth=0.05)

    collar = p.put(block(6.0, 6.0, 2.0).on(front.at(0.0, 6.5)), "accent")
    p.cut(block(2.0, 2.0, 3.0).into(collar.face("out"), lift=0.05), role="trim", of=collar)

    pos, _, pnt, tri = p.build_mesh()
    assert len(tri) > 0
    used_roles = {p.palette.name_of(int(i)) for i in np.unique(pnt)}
    assert {"body", "slate", "screen", "glow", "ink", "accent", "trim"} <= used_roles
    assert p.warnings() == []
    if laid:
        assert sum(p.cost().values()) == len(tri)


def test_large_scale_warnings_still_detected():
    # Overhang and flush warnings must remain accurate at 300 m off-origin
    p = Model(laid=True)
    base = p.put(box(-10, 10, -10, 10, 100, 400), "body")
    p.put(box(8, 14, -2, 2, 400, 405), "accent")  # stands 4 m past +X face of base
    warns = p.warnings()
    assert len(warns) == 1 and "past the face it sits on" in warns[0][1]

    p2 = Model(laid=True)
    p2.put(box(-10, 10, -10, 10, 100, 400), "body")
    p2.put(box(-2, 2, -2, 2, 395, 400), "glow")  # lies flush on z=400 face
    warns2 = p2.warnings()
    assert len(warns2) == 1 and "flush" in warns2[0][1]
    assert base.face("front").origin[2] == pytest.approx(400.0, abs=1e-4)


def test_large_scale_project_cage_and_primitives():
    # project_cage onto a 300 m off-origin Solid
    target = box(-20, 20, -20, 20, 100, 400)
    patch = QuadCage.uv_patch([[[x, y, 420.0] for x in (-5.0, 0.0, 5.0)] for y in (-5.0, 0.0, 5.0)])
    snapped = project_cage(target, patch, offset=0.5)
    assert np.allclose(snapped.verts[:, 2], 400.5, atol=1e-3)

    # 294 m diameter centrifuge ring (SP3 centrifuge_port scale)
    r294 = ring(147.0, rect(6.0, 8.0), 24)
    p_ring = Model(laid=True)
    p_ring.put(r294, "body")
    pos_r, _, _, tri_r = p_ring.build_mesh()
    assert len(tri_r) > 0
    assert float(pos_r[:, 0].max() - pos_r[:, 0].min()) > 290.0

    # 300 m loft, lathe, sweep, and orthographic body()
    lf = loft((0, rect(20, 20)), (150, rect(14, 14)), (300, rect(10, 10)))
    assert np.allclose(lf.face("front").origin, (0, 0, 300), atol=1e-3)
    lt = lathe([(0, 12), (280, 12), (300, 4)], 8)
    assert np.allclose(lt.face("front").origin, (0, 0, 300), atol=1e-3)
    sw = sweep(rect(4, 4), [(0, 0, 0), (0, 0, 300), (120, 0, 300)])
    assert abs(volume(sw) - 16.0 * (300.0 + 120.0)) < 1.0
    bd = body(rect(20, 20), [(0, -10), (300, -10), (300, 10), (0, 10)])
    assert abs(volume(bd) - 20.0 * 20.0 * 300.0) < 1.0


def test_acute_pyramid_off_origin_small_and_1km_precision():
    # Acute 300 m pyramid: all plane offsets |d| <= 1.0 yet apex reaches z = 300 m
    pyr = hull([(1, 1, 0), (-1, 1, 0), (-1, -1, 0), (1, -1, 0), (0, 0, 300)])
    assert abs(volume(pyr) - (4.0 * 300.0 / 3.0)) < 1e-2
    p = Model(laid=True)
    p.put(pyr, "body")
    pos, _, _, _ = p.build_mesh()
    assert float(pos[:, 2].max()) == pytest.approx(300.0, abs=1e-3)

    # Small 2 m box translated far off-origin to (500, 500, 500)
    small_far = block(2.0, 2.0, 2.0).move(500.0, 500.0, 500.0)
    assert abs(volume(small_far) - 8.0) < 1e-4
    assert np.allclose(small_far.face("front").origin, (500.0, 500.0, 502.0), atol=1e-4)

    # 1000 m solid preserving 2 mm chamfer and 0.3 mm surface mark
    p_km = Model(laid=True)
    km = p_km.put(box(-10, 10, -10, 10, -500, 500).chamfer(0.002), "body")
    p_km.mark(km.face("front"), rect(2.0, 1.0), "glow")
    pos_km, _, pnt_km, _ = p_km.build_mesh()
    assert float(pos_km[:, 2].max()) == pytest.approx(500.0003, abs=1e-3)
    assert {"body", "glow"} <= {p_km.palette.name_of(int(i)) for i in np.unique(pnt_km)}
    assert p_km.warnings() == []


def test_unbounded_and_degenerate_plane_sets():
    # Unbounded slab falls back gracefully to +-50 m
    p_slab = Model(laid=True)
    p_slab.put(Solid(slab("x", -1.0, 1.0).parts), "body")
    pos, _, _, tri = p_slab.build_mesh()
    assert len(tri) == 12
    assert float(pos[:, 0].min()) == pytest.approx(-1.0, abs=1e-3)
    assert float(pos[:, 0].max()) == pytest.approx(1.0, abs=1e-3)
    assert float(pos[:, 2].max()) >= 50.0

    # Unbounded half-space cutter cleanly truncates a 300 m solid at z = 200
    for laid in (True, False):
        p_cut = Model(laid=laid)
        p_cut.put(box(-10, 10, -10, 10, 0, 300), "body")
        p_cut.cut(Solid(half("z", -1, -200).parts))
        pos_c, _, _, tri_c = p_cut.build_mesh()
        assert len(tri_c) == 12
        assert np.allclose(pos_c.min(0), (-10.0, -10.0, 0.0), atol=1e-3)
        assert np.allclose(pos_c.max(0), (10.0, 10.0, 200.0), atol=1e-3)

    # Disjoint large intersection produces empty solid cleanly
    empty = box(-10, 10, -10, 10, 0, 300) & box(-10, 10, -10, 10, 400, 700)
    assert empty.parts == []
    assert tris(empty) == 0 and volume(empty) == 0.0

    # Degenerate plane lists (< 4 planes) return empty without error
    assert _plane._faces([]) == []
    assert _plane._faces([((1.0, 0.0, 0.0), 1.0, True, None)]) == []
    assert _plane.bounds([[]]) is None


def test_cli_build_and_describe_large_orbital_station(tmp_path, capsys):
    script = tmp_path / "orbital_spine.py"
    script.write_text(
        """
from jig import *

LAID = True

def model(p):
    spine = p.put(block(16, 14, 280).chamfer(0.5).move(0, 0, -140), "body")
    dock = spine.face("front")
    well = p.inset(dock, rect(8, 6), 2.0, role="trim", mouth=0.2)
    p.mark(well, rect(4, 0.5), "glow")
    p.slot("dock_fwd", well)
    p.put(ring(45, rect(3, 4), 16).move(0, 0, 80), "panel")
""".lstrip()
    )
    out_glb = tmp_path / "orbital_spine.glb"
    assert cli_main(["build", str(script), "-o", str(out_glb)]) == 0
    assert out_glb.is_file()
    doc, _ = read_glb_parts(out_glb.read_bytes())
    lo, hi = bounds_of_gltf(doc)
    assert hi[2] - lo[2] == pytest.approx(280.0, abs=1e-2)
    assert lo[2] == pytest.approx(-140.0, abs=1e-2)
    assert hi[2] == pytest.approx(140.0, abs=1e-2)

    capsys.readouterr()
    assert cli_main(["describe", str(script)]) == 0
    desc = capsys.readouterr().out
    assert "280.000" in desc
    assert "-140.000..140.000]" in desc
    assert "warning" not in desc
