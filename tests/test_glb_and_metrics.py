"""Tests for PBR glTF 2.0 export, slot nodes, themes, custom materials, and form metrics."""

import json
import math

import numpy as np
import pytest

from jig import Material, Model, Palette, bevelled, block, frame, measure, measure_file, pack_glb, write_glb
from jig import glb as glb_mod
from jig.cli import main as cli_main
from jig.render import _slot_markers_glb


def test_pbr_glb_materials_emissive_glass_and_slots(tmp_path):
    custom = Material("anodized_teal", (24, 148, 162), metallic=0.8, roughness=0.25)
    p = Model(laid=True)
    body_part = p.put(block(0.3, 0.2, 0.1).chamfer(0.01), custom)
    f = body_part.face("front")
    well = p.inset(f, 0.03, 0.015, role="glass", mouth=0.004)
    p.mark(well, [((0.0, 0.0), (0.05, 0.0), (0.05, 0.02), (0.0, 0.02))], "glow")
    p.put(block(0.04, 0.04, 0.01).on(f.at(-0.08, 0.04)), "#d4552a")
    p.slot("display", well)

    pos, nor, pnt, tri = p.build_mesh()
    data1 = pack_glb(pos, nor, pnt, tri, p.palette, name="test_unit", slots=p.named, digest=p.digest())
    data2 = pack_glb(pos, nor, pnt, tri, p.palette, name="test_unit", slots=p.named, digest=p.digest())
    assert data1 == data2, "GLB export must be deterministic"

    out_glb = tmp_path / "test_unit.glb"
    write_glb(out_glb, data1)
    doc, _ = glb_mod.read_glb_parts(out_glb.read_bytes())

    mat_names = {m["name"]: m for m in doc["materials"]}
    assert {"anodized_teal", "glass", "glow", "color_d4552a"} <= set(mat_names)
    assert mat_names["glass"]["alphaMode"] == "BLEND"
    assert mat_names["glass"]["doubleSided"] is True
    assert "emissiveTexture" in mat_names["glow"]
    assert len(doc["images"]) == 1 and len(doc["textures"]) == 1

    slots = glb_mod.extract_slots(doc)
    assert len(slots) == 1 and slots[0][0] == "display"
    assert np.allclose(slots[0][2], [0.0, 0.0, 1.0], atol=1e-4)

    # Vertex-color mode
    vc_data = pack_glb(pos, nor, pnt, tri, p.palette, name="vc", vertex_colors=True)
    vc_doc, _ = glb_mod.read_glb_parts(vc_data)
    assert len(vc_doc["meshes"][0]["primitives"]) == 1
    assert "COLOR_0" in vc_doc["meshes"][0]["primitives"][0]["attributes"]


def test_palette_overrides_and_metrics(tmp_path):
    p_default = Palette()
    p_custom = Palette(overrides={"body": "#d0d4d8", "custom_tint": "#336699"})
    assert p_default.material_of(p_default["body"]).rgb != p_custom.material_of(p_custom["body"]).rgb
    assert p_custom.material_of(p_custom["custom_tint"]).rgb == (0x33, 0x66, 0x99)

    # Plain box vs fully bevelled box metrics
    def measure_box(b):
        m = Model(laid=False)
        edges = [s + a + t + c for a, c in ("xy", "xz", "yz") for s in "+-" for t in "+-"]
        m.put(bevelled(0, 1, 0, 1, 0, 0.25, b, edges if b else []), "body")
        pos, nor, pnt, tri = m.build_mesh()
        out = tmp_path / f"box_{b}.glb"
        write_glb(out, pack_glb(pos, nor, pnt, tri, m.palette, name="box"))
        return measure_file(out), measure(pos[tri])

    plain_f, plain_m = measure_box(0.0)
    assert abs(plain_f["deep"] - 0.25) < 1e-6 and plain_f["soft"] == 0.0
    assert abs(plain_f["plain"] - 0.25) < 1e-6
    assert abs(plain_f["soft"] - plain_m["soft"]) < 1e-6

    cut_f, _ = measure_box(0.05)
    assert cut_f["soft"] > 0.95
    assert abs(cut_f["plain"] - 0.9 * 0.15) < 1e-5


def test_slot_orientation_preserves_world_up_and_vertical_fallback():
    """Slot node rotations align +Z to normal while keeping +Y world-up (and clean vertical fallbacks)."""
    m = Model(laid=True)
    m.put(block(0.4, 0.3, 0.2), "body")
    pos, nor, pnt, tri = m.build_mesh()

    non_vertical = [
        ("pos_z", (0.0, 0.0, 1.0)),
        ("neg_z", (0.0, 0.0, -1.0)),
        ("pos_x", (1.0, 0.0, 0.0)),
        ("neg_x", (-1.0, 0.0, 0.0)),
        ("aft_up_20", (0.0, math.sin(math.radians(20.0)), -math.cos(math.radians(20.0)))),
        ("aft_down_yaw", (-0.34, -0.34, -0.88)),
        ("aft_up_yaw_pos", (0.45, 0.28, -0.85)),
        ("fwd_tilted", (0.32, 0.41, 0.85)),
        ("steep_up_aft", (0.05, 0.99, -0.12)),
        ("unnormalized", (0.0, 2.0, -4.0)),
    ]
    vertical = [
        ("pos_y", (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        ("neg_y", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        ("near_pos_y", (1e-8, 1.0, 0.0), (0.0, 0.0, -1.0)),
        ("near_neg_y", (0.0, -1.0, 1e-8), (0.0, 0.0, 1.0)),
    ]

    slot_entries = [(name, (0.0, 0.0, 0.0), n, (0.4, 0.2)) for name, n in non_vertical]
    slot_entries += [(name, (0.0, 0.0, 0.0), n, (0.4, 0.2)) for name, n, _ in vertical]
    slot_entries.append(("zero_fallback", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0)))

    raw = pack_glb(pos, nor, pnt, tri, m.palette, name="orient", slots=slot_entries)
    doc, _ = glb_mod.read_glb_parts(raw)
    nodes_by_name = {n["name"]: n for n in doc["nodes"]}

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for name, n_in in non_vertical:
        node = nodes_by_name[f"slot:{name}"]
        q = np.asarray(node["rotation"], dtype=np.float64)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5, f"{name}: non-unit quat {q}"
        R = glb_mod.node_matrix(node)[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-5), f"{name}: non-orthonormal R"
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-5, f"{name}: non-right-handed R"

        n_unit = np.asarray(n_in, dtype=np.float64)
        n_unit /= float(np.linalg.norm(n_unit))
        expected_y = world_up - float(np.dot(world_up, n_unit)) * n_unit
        expected_y /= float(np.linalg.norm(expected_y))
        expected_x = np.cross(expected_y, n_unit)

        assert np.allclose(R[:, 2], n_unit, atol=1e-5), f"{name}: local +Z mismatch"
        assert np.allclose(R[:, 1], expected_y, atol=1e-5), f"{name}: local +Y not world-up aligned"
        assert np.allclose(R[:, 0], expected_x, atol=1e-5), f"{name}: local +X mismatch"
        assert R[1, 1] > 0.0 and abs(R[1, 0]) < 1e-5, f"{name}: horizon roll detected"

    for name, n_in, expected_y in vertical:
        node = nodes_by_name[f"slot:{name}"]
        q = np.asarray(node["rotation"], dtype=np.float64)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5
        R = glb_mod.node_matrix(node)[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-5)
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-5
        n_unit = np.asarray(n_in, dtype=np.float64)
        n_unit /= float(np.linalg.norm(n_unit))
        assert np.allclose(R[:, 2], n_unit, atol=1e-5)
        assert np.allclose(R[:, 1], expected_y, atol=1e-5)
        assert np.allclose(R[:, 0], [1.0, 0.0, 0.0], atol=1e-5)

    assert nodes_by_name["slot:pos_z"]["rotation"] == [0.0, 0.0, 0.0, 1.0]
    assert nodes_by_name["slot:neg_z"]["rotation"] == [0.0, 1.0, 0.0, 0.0]
    assert nodes_by_name["slot:zero_fallback"]["rotation"] == [0.0, 0.0, 0.0, 1.0]


def test_slot_extras_roundtrip_backward_compat_and_cli(tmp_path, capsys):
    """Per-slot custom extras round-trip through Model.slot -> pack_glb -> extract_slots and CLI."""
    # 1. Backward compatibility: Model.slot without extras keeps 4-tuples, unchanged digest, clean extras
    m_plain = Model(laid=True)
    b_plain = m_plain.put(block(0.4, 0.3, 0.2), "body")
    m_plain.slot("front_plain", b_plain.face("front"))
    assert len(m_plain.named) == 1 and len(m_plain.named[0]) == 4

    m_empty_ex = Model(laid=True)
    b_empty = m_empty_ex.put(block(0.4, 0.3, 0.2), "body")
    m_empty_ex.slot("front_plain", b_empty.face("front"), extras={})
    assert len(m_empty_ex.named[0]) == 4
    assert m_empty_ex.digest() == m_plain.digest()

    pos_p, nor_p, pnt_p, tri_p = m_plain.build_mesh()
    raw_plain = pack_glb(pos_p, nor_p, pnt_p, tri_p, m_plain.palette, name="plain", slots=m_plain.named, digest=m_plain.digest())
    doc_plain, _ = glb_mod.read_glb_parts(raw_plain)
    slot_node_plain = next(n for n in doc_plain["nodes"] if n["name"] == "slot:front_plain")
    assert set(slot_node_plain["extras"]) == {"slot", "normal", "size"}
    extracted_plain = glb_mod.extract_slots(doc_plain)
    assert len(extracted_plain) == 1 and len(extracted_plain[0]) == 4
    assert glb_mod.extract_slots(doc_plain, include_extras=True)[0][4] == {}

    # 2. Custom extras via Model.slot (with mutation isolation, numpy scalars, reserved-key protection, mirror, place)
    caller_extras = {
        "width_m": np.float64(0.72),
        "height_m": 0.4,
        "role": "ops",
        "on_roof": np.bool_(False),
        "slot": "should_not_override",
        "normal": [9.0, 9.0, 9.0],
        "size": [9.0, 9.0],
    }

    def sub_screen(sub):
        sub.put(block(0.2, 0.2, 0.04), "trim")
        sub.slot(
            "screen_aux",
            frame(at=(0.0, 0.0, -0.025), z=(-0.34, -0.34, -0.88)),
            size=(0.40, 0.18),
            extras={"role": "aux", "on_roof": True, "width_m": 0.40, "height_m": 0.18},
        )

    m = Model(laid=True)
    m.put(block(0.8, 0.5, 0.4), "body")
    m.slot("helm_eye", frame(at=(0.0, 0.2, 0.3)), size=(0.0, 0.0))
    m.slot(
        "screen_ops",
        frame(at=(0.2, 0.1, -0.2), z=(0.0, math.sin(math.radians(20.0)), -math.cos(math.radians(20.0)))),
        size=(0.72, 0.40),
        extras=caller_extras,
    )
    caller_extras["role"] = "mutated_after_call"
    with m.mirror("x"):
        m.slot(
            ("wing_r", "wing_l"),
            frame(at=(0.3, 0.0, 0.2)),
            size=(0.1, 0.1),
            extras={"role": "wing", "tags": ["a", "b"]},
        )
    m.place(sub_screen, at=(0.0, 0.4, 0.0))

    assert len(m.named) == 5
    assert len(m.named[0]) == 4  # helm_eye has no extras
    assert len(m.named[1]) == 5  # screen_ops has custom extras
    assert m.named[1][4] == {"height_m": 0.4, "on_roof": False, "role": "ops", "width_m": 0.72}
    assert m.named[2][4] == {"role": "wing", "tags": ["a", "b"]}
    assert m.named[3][4] == {"role": "wing", "tags": ["a", "b"]}
    assert m.named[2][4] is not m.named[3][4]
    assert m.named[4][0] == "screen_aux" and m.named[4][4]["on_roof"] is True

    # Digest changes when custom extras change and is independent of dict key insertion order
    m_a = Model(laid=True)
    m_a.put(block(0.4, 0.3, 0.2), "body")
    m_a.slot("s", frame(at=(0.0, 0.0, 0.1)), size=(0.4, 0.2), extras={"a": 1, "b": "x"})

    m_b = Model(laid=True)
    m_b.put(block(0.4, 0.3, 0.2), "body")
    m_b.slot("s", frame(at=(0.0, 0.0, 0.1)), size=(0.4, 0.2), extras={"b": "x", "a": 1})

    m_c = Model(laid=True)
    m_c.put(block(0.4, 0.3, 0.2), "body")
    m_c.slot("s", frame(at=(0.0, 0.0, 0.1)), size=(0.4, 0.2), extras={"a": 2, "b": "x"})

    assert m_a.digest() == m_b.digest()
    assert m_a.digest() != m_c.digest()

    # 3. Pack -> read_glb_parts -> extract_slots -> repack produces identical GLB bytes
    pos, nor, pnt, tri = m.build_mesh()
    raw1 = pack_glb(pos, nor, pnt, tri, m.palette, name="cockpit", slots=m.named, digest=m.digest())
    doc1, _ = glb_mod.read_glb_parts(raw1)

    ops_node = next(n for n in doc1["nodes"] if n["name"] == "slot:screen_ops")
    assert ops_node["extras"]["slot"] == "screen_ops"
    assert ops_node["extras"]["size"] == [0.72, 0.4]
    assert ops_node["extras"]["width_m"] == 0.72
    assert ops_node["extras"]["height_m"] == 0.4
    assert ops_node["extras"]["role"] == "ops"
    assert ops_node["extras"]["on_roof"] is False

    slots_default = glb_mod.extract_slots(doc1)
    assert len(slots_default) == 5
    assert len(slots_default[0]) == 4  # helm_eye
    assert len(slots_default[1]) == 5  # screen_ops
    assert slots_default[1][4] == {"height_m": 0.4, "on_roof": False, "role": "ops", "width_m": 0.72}

    slots_four = glb_mod.extract_slots(doc1, include_extras=False)
    assert all(len(s) == 4 for s in slots_four)

    slots_five = glb_mod.extract_slots(doc1, include_extras=True)
    assert all(len(s) == 5 for s in slots_five)
    assert slots_five[0][4] == {}
    assert slots_five[1][4]["role"] == "ops"

    raw_repacked = pack_glb(pos, nor, pnt, tri, m.palette, name="cockpit", slots=slots_default, digest=m.digest())
    raw_repacked2 = pack_glb(pos, nor, pnt, tri, m.palette, name="cockpit", slots=slots_default, digest=m.digest())
    assert raw_repacked == raw_repacked2
    doc_repacked, _ = glb_mod.read_glb_parts(raw_repacked)
    assert glb_mod.extract_slots(doc_repacked) == slots_default
    for n1, n2 in zip(doc1["nodes"], doc_repacked["nodes"]):
        assert n1["name"] == n2["name"]
        if "rotation" in n1:
            assert np.allclose(n1["rotation"], n2["rotation"], atol=1e-5)
        assert n1.get("extras") == n2.get("extras")

    # describe_lines and _slot_markers_glb handle 5-tuple slots cleanly
    desc = "\n".join(m.describe_lines())
    assert '"role": "ops"' in desc
    assert _slot_markers_glb(m.named) is not None
    assert _slot_markers_glb(slots_default) is not None

    # 4. Direct pack_glb mixing 4-tuple and 5-tuple entries + validation errors
    mixed_raw = pack_glb(
        pos_p,
        nor_p,
        pnt_p,
        tri_p,
        m_plain.palette,
        name="mixed",
        slots=[
            ("plain_4", (0.0, 0.0, 0.1), (0.0, 0.0, 1.0), (0.2, 0.1)),
            ("extra_5", (0.0, 0.0, -0.1), (0.0, 0.0, -1.0), (0.4, 0.2), {"role": "helm", "on_roof": False}),
            ("none_5", (0.1, 0.0, 0.0), (1.0, 0.0, 0.0), (0.1, 0.1), None),
        ],
    )
    mixed_doc, _ = glb_mod.read_glb_parts(mixed_raw)
    mixed_slots = glb_mod.extract_slots(mixed_doc)
    assert [len(s) for s in mixed_slots] == [4, 5, 4]
    assert mixed_slots[1][4] == {"on_roof": False, "role": "helm"}

    with pytest.raises(TypeError):
        m_plain.slot("bad_type", b_plain.face("front"), extras=["not", "a", "dict"])
    with pytest.raises(TypeError):
        m_plain.slot("bad_key", b_plain.face("front"), extras={1: "int_key"})
    with pytest.raises(ValueError):
        pack_glb(pos_p, nor_p, pnt_p, tri_p, m_plain.palette, slots=[("short", (0, 0, 0), (0, 0, 1))])

    # 5. CLI `jig slots --json` round-trips custom extras identically on .py and .glb
    script = tmp_path / "prow_slot_demo.py"
    script.write_text(
        """
from jig import *

def model(p):
    b = p.put(block(0.6, 0.4, 0.2), "body")
    p.slot("plain_front", b.face("front"))
    p.slot(
        "screen_helm",
        frame(at=(0.0, 0.0, -0.1), z=(0.0, 0.34202, -0.939693)),
        size=(0.48, 0.27),
        extras={"width_m": 0.48, "height_m": 0.27, "role": "helm", "on_roof": False},
    )
""".lstrip(),
        encoding="utf-8",
    )
    glb_path = tmp_path / "prow_slot_demo.glb"
    assert cli_main(["build", str(script), "-o", str(glb_path)]) == 0
    capsys.readouterr()
    assert cli_main(["slots", str(script), "--json"]) == 0
    slots_py = json.loads(capsys.readouterr().out)
    assert cli_main(["slots", str(glb_path), "--json"]) == 0
    slots_glb = json.loads(capsys.readouterr().out)
    assert slots_glb == slots_py
    assert "extras" not in slots_glb[0]
    assert slots_glb[1]["extras"] == {"height_m": 0.27, "on_roof": False, "role": "helm", "width_m": 0.48}
