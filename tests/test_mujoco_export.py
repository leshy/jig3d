"""Tests for `jig.mujoco` analytic-primitive, convex-hull, slot, joint, JSON, and MJCF export."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import jig
from jig import (
    Model,
    MujocoAsset,
    MujocoBox,
    MujocoCylinder,
    MujocoHull,
    MujocoJoint,
    MujocoSlot,
    QuadCage,
    block,
    box,
    cyl,
    export_mujoco,
    extrude,
    ngon,
    rect,
    rod,
    run_script,
    to_mjspec,
    write_mjcf,
    write_mujoco_json,
)
from jig.cli import main as cli_main

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _point_inside_box(pt: np.ndarray, g: MujocoBox, tol: float = 1e-4) -> bool:
    x, y, z, w = g.quat_xyzw
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    local = R.T @ (pt - np.asarray(g.pos, dtype=np.float64))
    he = np.asarray(g.size, dtype=np.float64) * 0.5
    return bool(np.all(np.abs(local) <= he - tol))


def test_public_exports_and_import_hygiene():
    for sym in (
        "MujocoAsset",
        "MujocoBox",
        "MujocoCylinder",
        "MujocoGeom",
        "MujocoHull",
        "MujocoJoint",
        "MujocoSlot",
        "export_mujoco",
        "to_mjspec",
        "write_mjcf",
        "write_mujoco_json",
    ):
        assert sym in jig.__all__
        assert hasattr(jig, sym)

    # Importing `jig` and `jig.mujoco` in a clean interpreter must not import `mujoco` or `PIL`.
    code = (
        "import sys, jig; "
        "assert 'mujoco' not in sys.modules; "
        "assert 'PIL' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_analytic_box_recognition_axis_aligned_and_rotated():
    m = Model()
    # Asymmetric extents so axis permutation is detectable: jig X=1.0, Y=0.4 (height), Z=0.6 (depth)
    m.put(box(-0.5, 0.5, 0.0, 0.4, -0.3, 0.3), "body")
    m.put(block(0.3, 0.2, 0.1).turn("x", 25).turn("y", 37).move(1.0, 0.5, 0.0), "panel")
    # Pure yaw about jig Y (+30 deg) -> pure yaw about world Z in Z-up
    m.put(block(0.6, 0.2, 0.4).turn("y", 30).move(-1.0, 0.1, 0.0), "trim")

    asset = export_mujoco(m, name="boxes", up="z")
    assert asset.counts == {"box": 3, "cylinder": 0, "hull": 0, "total": 3}

    b0, b1, b2 = asset.geoms
    assert isinstance(b0, MujocoBox) and isinstance(b1, MujocoBox) and isinstance(b2, MujocoBox)
    # Axis-aligned box under up="z" is canonicalized to identity quat + world (sx, sy, sz) = (1.0, 0.6, 0.4)
    assert np.allclose(b0.pos, (0.0, 0.0, 0.2), atol=1e-5)
    assert b0.quat_xyzw == (0.0, 0.0, 0.0, 1.0)
    assert b0.size == pytest.approx((1.0, 0.6, 0.4), abs=1e-4)

    # Arbitrary 3D rotated box preserves exact side lengths (0.1, 0.2, 0.3) and strict unit quaternion
    assert sorted(b1.size) == pytest.approx([0.1, 0.2, 0.3], abs=1e-4)
    assert math.sqrt(sum(c * c for c in b1.quat_xyzw)) == pytest.approx(1.0, abs=1e-12)

    # Yaw-only box stays a pure Z-axis yaw (qx == qy == 0) with world height along Z (sz == 0.2)
    assert b2.quat_xyzw[0] == pytest.approx(0.0, abs=1e-9)
    assert b2.quat_xyzw[1] == pytest.approx(0.0, abs=1e-9)
    assert math.sqrt(sum(c * c for c in b2.quat_xyzw)) == pytest.approx(1.0, abs=1e-12)
    assert b2.size[2] == pytest.approx(0.2, abs=1e-4)
    assert sorted(b2.size[:2]) == pytest.approx([0.4, 0.6], abs=1e-4)
    assert np.allclose(asset.bounds_min[2], 0.0, atol=1e-4)

    # up="y" also keeps axis-aligned boxes canonical with world (sx, sy, sz) = (1.0, 0.4, 0.6)
    asset_y = export_mujoco(m, name="boxes_y", up="y")
    b0_y = asset_y.geoms[0]
    assert isinstance(b0_y, MujocoBox)
    assert b0_y.quat_xyzw == (0.0, 0.0, 0.0, 1.0)
    assert b0_y.size == pytest.approx((1.0, 0.4, 0.6), abs=1e-4)


def test_analytic_cylinder_recognition_and_disable_flag():
    m = Model()
    m.put(cyl("y", 0.0, 0.0, 0.05, 0.0, 0.6, n=12), "steel")
    m.put(rod((0.2, 0.1, 0.0), (0.5, 0.4, 0.2), 0.02, n=10), "trim")
    m.put(extrude(ngon(8, 0.08), 0.25).move(-0.4, 0.2, 0.0), "body2")

    asset = export_mujoco(m, name="cyls", up="z")
    assert asset.counts == {"box": 0, "cylinder": 3, "hull": 0, "total": 3}

    c0 = asset.geoms[0]
    assert isinstance(c0, MujocoCylinder)
    assert c0.radius == pytest.approx(0.05, abs=1e-3)
    assert c0.height == pytest.approx(0.6, abs=1e-4)
    assert np.allclose(c0.pos, (0.0, 0.0, 0.3), atol=1e-4)
    assert c0.quat_xyzw == (0.0, 0.0, 0.0, 1.0)
    for g in asset.geoms:
        assert math.sqrt(sum(c * c for c in g.quat_xyzw)) == pytest.approx(1.0, abs=1e-12)

    # Disabling cylinder recognition falls back to exact convex hulls
    asset_no_cyl = export_mujoco(m, name="cyls", recognize_cylinders=False)
    assert asset_no_cyl.counts["cylinder"] == 0
    assert asset_no_cyl.counts["hull"] == 3


def test_csg_cut_preserves_hollow_cavity():
    m = Model()
    # Solid 1.0 x 0.8 x 0.6 m block, hollowed in the center from the front
    m.put(box(-0.5, 0.5, 0.0, 0.8, -0.3, 0.3), "body")
    m.cut(box(-0.35, 0.35, 0.1, 0.7, -0.2, 0.35), role="slate")

    asset = export_mujoco(m, name="hollow", up="z")
    # Hollow box decomposes into 5 clean analytic wall boxes (left, right, bottom, top, back), all axis-aligned
    assert asset.counts["box"] == 5
    assert asset.counts["hull"] == 0
    for g in asset.geoms:
        assert isinstance(g, MujocoBox)
        assert g.quat_xyzw == (0.0, 0.0, 0.0, 1.0)

    # Center of the carved cavity (jig (0, 0.4, 0.1) -> Z-up (0, 0.1, 0.4)) must NOT be inside any geom
    cavity_pt = np.array([0.0, 0.1, 0.4])
    assert not any(_point_inside_box(cavity_pt, g) for g in asset.geoms if isinstance(g, MujocoBox))

    # Back wall center (jig (0, 0.4, -0.25) -> Z-up (0, -0.25, 0.4)) MUST be inside one geom
    back_wall_pt = np.array([0.0, -0.25, 0.4])
    assert any(_point_inside_box(back_wall_pt, g) for g in asset.geoms if isinstance(g, MujocoBox))


def test_chamfered_hull_and_box_fallback_and_sculpt():
    m = Model()
    m.put(extrude(rect(0.4, 0.3, cut=0.05), 0.2).chamfer(0.015), "body")
    cage = QuadCage.box_grid((0.6, 0.2, 0.0), (0.2, 0.2, 0.2)).subdivide(1)
    m.sculpt(cage, "panel")

    asset = export_mujoco(m, name="mixed", up="z")
    assert asset.counts["hull"] == 2
    for g in asset.geoms:
        assert isinstance(g, MujocoHull)
        assert len(g.vertices) >= 8

    # box_fallback=True produces strictly analytic boxes
    asset_boxes = export_mujoco(m, name="mixed", up="z", box_fallback=True)
    assert asset_boxes.counts["hull"] == 0
    assert asset_boxes.counts["box"] == 2


def test_up_axis_coordinate_mapping_and_slots():
    m = Model()
    base = m.put(box(-0.2, 0.2, 0.0, 0.6, -0.1, 0.3), "body")
    m.slot("top", base.face("top"), extras={"kind": "surface"})
    m.slot("front", base.face("front"))

    a_z = export_mujoco(m, name="coord", up="z")
    a_y = export_mujoco(m, name="coord", up="y")

    # jig (+Y up, +Z front) -> Z-up: height along Z (0..0.6), front along +Y (-0.1..0.3)
    assert a_z.bounds_min == pytest.approx((-0.2, -0.1, 0.0), abs=1e-4)
    assert a_z.bounds_max == pytest.approx((0.2, 0.3, 0.6), abs=1e-4)

    # up="y" preserves raw jig coordinates
    assert a_y.bounds_min == pytest.approx((-0.2, 0.0, -0.1), abs=1e-4)
    assert a_y.bounds_max == pytest.approx((0.2, 0.6, 0.3), abs=1e-4)

    slots_z = {s.name: s for s in a_z.slots}
    assert slots_z["top"].normal == pytest.approx((0.0, 0.0, 1.0), abs=1e-5)
    assert slots_z["top"].pos[2] == pytest.approx(0.6, abs=1e-4)
    assert slots_z["top"].extras == {"kind": "surface"}
    assert slots_z["front"].normal == pytest.approx((0.0, 1.0, 0.0), abs=1e-5)
    assert slots_z["front"].pos[1] == pytest.approx(0.3, abs=1e-4)


def test_pose_joints_hinge_slide_ref_place_and_static_bake():
    def sub_box(child):
        child.put(box(-0.2, 0.2, 0.0, 0.5, -0.1, 0.1), "body")
        with child.pose("lid", hinge=((-0.2, 0.5, -0.1), (0.2, 0.5, -0.1)), turn=(0.0, 90.0), at=0.5):
            child.put(box(-0.2, 0.2, 0.5, 0.53, -0.1, 0.1), "accent")
        with child.pose("tray", slide=(0.0, 0.0, 0.25), at=0.4):
            child.put(box(-0.15, 0.15, 0.1, 0.2, -0.08, 0.12), "panel")

    # Place child inside a parent model with translation to verify joint transform propagation
    parent = Model()
    parent.place(sub_box, at=(1.0, 0.2, 0.0))

    asset = export_mujoco(parent, name="box_with_joints", up="z")
    jmap = {j.name: j for j in asset.joints}
    assert set(jmap) == {"lid", "tray"}

    lid = jmap["lid"]
    assert lid.kind == "hinge"
    assert lid.range_min == pytest.approx(0.0) and lid.range_max == pytest.approx(90.0)
    assert lid.ref == pytest.approx(45.0)
    # jig pos (1.0 - 0.2, 0.2 + 0.5, -0.1) = (0.8, 0.7, -0.1) -> Z-up (-0.8, -0.1, 0.7)
    assert lid.pos == pytest.approx((-0.8, -0.1, 0.7), abs=1e-4)
    assert lid.axis == pytest.approx((-1.0, 0.0, 0.0), abs=1e-4)

    tray = jmap["tray"]
    assert tray.kind == "slide"
    assert tray.range_min == pytest.approx(0.0) and tray.range_max == pytest.approx(0.25)
    assert tray.ref == pytest.approx(0.10, abs=1e-4)
    assert tray.axis == pytest.approx((0.0, 1.0, 0.0), abs=1e-4)

    # Articulated MJCF emits child bodies + joints with `ref`
    xml_art = asset.to_mjcf(articulated=True)
    root_art = ET.fromstring(xml_art)
    joints_el = root_art.findall(".//joint")
    assert len(joints_el) == 2
    by_name = {el.attrib["name"]: el for el in joints_el}
    assert float(by_name["box_with_joints_lid"].attrib["ref"]) == pytest.approx(45.0)
    assert float(by_name["box_with_joints_tray"].attrib["ref"]) == pytest.approx(0.1)

    # Static bake (`articulated=False`) emits zero joints while keeping all geoms
    xml_static = asset.to_mjcf(articulated=False)
    root_static = ET.fromstring(xml_static)
    assert root_static.findall(".//joint") == []
    assert len(root_static.findall(".//geom")) == len(asset.geoms)


def test_json_roundtrip_and_digest_determinism(tmp_path: Path):
    m, resolved, _ = run_script(EXAMPLES_DIR / "workshop_cabinet.py")
    a1 = export_mujoco(m, name=resolved)
    a2 = export_mujoco(m, name=resolved)
    assert a1.digest == a2.digest
    for g in a1.geoms:
        assert math.sqrt(sum(c * c for c in g.quat_xyzw)) == pytest.approx(1.0, abs=1e-12)
        if isinstance(g, MujocoBox):
            assert g.quat_xyzw == (0.0, 0.0, 0.0, 1.0)

    jpath = tmp_path / "cabinet.mujoco.json"
    nbytes = write_mujoco_json(jpath, a1)
    assert nbytes > 0
    a_rt = MujocoAsset.from_json(jpath.read_text(encoding="utf-8"))
    assert a_rt == a1

    xml_path = tmp_path / "cabinet.xml"
    xbytes = write_mjcf(xml_path, a1, floor_plane=True)
    assert xbytes > 0
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    assert root.tag == "mujoco"
    assert root.find(".//geom[@name='floor']") is not None
    assert len(root.findall(".//site")) == 2


def test_cli_build_mjcf_and_mujoco_json(tmp_path: Path):
    script = str(EXAMPLES_DIR / "workshop_cabinet.py")

    xml_out = tmp_path / "cab.xml"
    rc = cli_main(["build", script, "--format", "mjcf", "--floor", "-o", str(xml_out)])
    assert rc == 0
    root = ET.fromstring(xml_out.read_text(encoding="utf-8"))
    assert len(root.findall(".//joint")) == 2

    static_out = tmp_path / "cab_static.xml"
    rc = cli_main(["build", script, "--format", "mjcf", "--static", "--box-fallback", "-o", str(static_out)])
    assert rc == 0
    root_s = ET.fromstring(static_out.read_text(encoding="utf-8"))
    assert root_s.findall(".//joint") == []
    assert root_s.findall(".//mesh") == []

    json_out = tmp_path / "cab.mujoco.json"
    rc = cli_main(["build", script, "--format", "mujoco-json", "-o", str(json_out)])
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["format"] == "jig.mujoco.v1"
    assert len(payload["joints"]) == 2
    assert len(payload["slots"]) == 2


def test_to_mjspec_optional_dependency_behavior():
    m, resolved, _ = run_script(EXAMPLES_DIR / "workshop_cabinet.py")
    asset = export_mujoco(m, name=resolved)

    if importlib.util.find_spec("mujoco") is None:
        with pytest.raises(ImportError, match="jig3d\\[mujoco\\]"):
            to_mjspec(asset)
    else:
        import mujoco

        spec = to_mjspec(asset, floor_plane=True)
        mj_model = spec.compile()
        mj_data = mujoco.MjData(mj_model)
        mujoco.mj_step(mj_model, mj_data)
        assert mj_model.njnt == 2
        assert mj_model.ngeom == len(asset.geoms) + 1
