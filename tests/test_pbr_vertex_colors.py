"""Tests for hybrid PBR + sRGB COLOR_0 glTF 2.0 export (`--pbr-vertex-colors` / `pbr_vertex_colors=True`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from jig import Material, Model, QuadCage, block, measure_file, pack_glb, rect
from jig import glb as glb_mod
from jig.cli import main
from jig.materials import DEFAULT_BY_NAME, srgb_to_linear


def _write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _decode_accessor(doc: dict, bin_bytes: bytes, acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    dtype = glb_mod._DTYPE[acc["componentType"]]
    width = glb_mod._WIDTH[acc["type"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    raw = bin_bytes[off : off + acc["count"] * width * np.dtype(dtype).itemsize]
    arr = np.frombuffer(raw, dtype=dtype)
    return arr.reshape(acc["count"], width) if width > 1 else arr


def _write_modular_gear_script(path: Path) -> Path:
    path.write_text(
        """from jig import *

def model(p):
    # Solid chassis + recessed visor + emissive indicator (built-in + custom JSON roles)
    base = p.put(block(0.36, 0.24, 0.18).chamfer(0.012).move(0, 0.12, 0), "suit_primary")
    front = base.face("front")
    p.inset(front, rect(0.20, 0.10), 0.012, role="visor_tint", mouth=0.004)
    p.put(block(0.06, 0.04, 0.015).on(front.at(-0.11, 0.07)), "emissive")
    p.put(block(0.06, 0.04, 0.015).on(front.at(0.11, 0.07)), "signal_hdr")
    p.put(block(0.05, 0.03, 0.012).on(front.at(0.0, -0.08)), "glow")
    p.put(block(0.05, 0.03, 0.012).on(front.at(-0.11, -0.08)), "trim")
    p.put(block(0.05, 0.03, 0.012).on(front.at(0.11, -0.08)), "visor")
    p.put(block(0.04, 0.04, 0.010).on(base.face("back").at(0.0, 0.0)), "thin_plate")
    cage = QuadCage.box_grid((0.0, 0.28, 0.0), (0.10, 0.06, 0.08), (1, 1, 1)).subdivide(1)
    p.sculpt(cage, "suit_secondary")
    p.slot("mount", front)
""",
        encoding="utf-8",
    )
    return path


def _modular_gear_palette() -> dict:
    return {
        # Custom solid sentinel swatches (matching SP3 modular palette conventions)
        "suit_primary": {"rgb": "#49667e", "metallic": 0.18, "roughness": 0.62},
        "suit_secondary": "#b8bcc2",
        # Custom translucent visor
        "visor_tint": {
            "rgb": [102, 200, 214],
            "metallic": 0.10,
            "roughness": 0.12,
            "alpha": 0.48,
            "double_sided": True,
        },
        # Custom emissive named literally "emissive" (SP3 hull mount split contract)
        "emissive": {
            "rgb": "#00f0d8",
            "metallic": 0.0,
            "roughness": 0.25,
            "emissive": True,
            "emissive_strength": 0.85,
        },
        # Custom HDR emissive (triggers KHR_materials_emissive_strength)
        "signal_hdr": {
            "rgb": "#ff1f38",
            "metallic": 0.0,
            "roughness": 0.22,
            "emissive": True,
            "emissive_strength": 2.75,
        },
        # Custom opaque double-sided role
        "thin_plate": {
            "rgb": "#c99672",
            "metallic": 0.35,
            "roughness": 0.45,
            "double_sided": True,
        },
        # Built-in role overrides
        "trim": "#2e3136",
    }


def test_pbr_vertex_colors_primitives_materials_and_sp3_contracts(tmp_path):
    script = _write_modular_gear_script(tmp_path / "modular_gear.py")
    pal_data = _modular_gear_palette()
    pal_a = _write_json(tmp_path / "pal_a.json", pal_data)
    pal_b = _write_json(tmp_path / "pal_b.json", dict(reversed(list(pal_data.items()))))

    out_hybrid_a = tmp_path / "gear_hybrid_a.glb"
    out_hybrid_b = tmp_path / "gear_hybrid_b.glb"
    out_pbr = tmp_path / "gear_pbr.glb"
    out_vc = tmp_path / "gear_vc.glb"

    assert main(["build", str(script), "--palette", str(pal_a), "--pbr-vertex-colors", "-o", str(out_hybrid_a)]) == 0
    assert main(["build", str(script), "--palette", str(pal_b), "--pbr-vertex-colors", "-o", str(out_hybrid_b)]) == 0
    assert main(["build", str(script), "--palette", str(pal_a), "-o", str(out_pbr)]) == 0
    assert main(["build", str(script), "--palette", str(pal_a), "--vertex-colors", "-o", str(out_vc)]) == 0

    raw_hybrid = out_hybrid_a.read_bytes()
    assert raw_hybrid == out_hybrid_b.read_bytes(), "hybrid GLB must be deterministic and JSON key-order independent"

    doc, bin_bytes = glb_mod.read_glb_parts(raw_hybrid)
    pbr_doc, _ = glb_mod.read_glb_parts(out_pbr.read_bytes())
    vc_doc, _ = glb_mod.read_glb_parts(out_vc.read_bytes())

    # All 3 export modes produce distinct asset.extras.source digests
    d_hybrid = doc["asset"]["extras"]["source"]
    d_pbr = pbr_doc["asset"]["extras"]["source"]
    d_vc = vc_doc["asset"]["extras"]["source"]
    assert len({d_hybrid, d_pbr, d_vc}) == 3

    # Default PBR and --vertex-colors outputs remain backwards-compatible
    assert all("COLOR_0" not in prim["attributes"] for prim in pbr_doc["meshes"][0]["primitives"])
    assert "materials" not in vc_doc and len(vc_doc["meshes"][0]["primitives"]) == 1

    # Same material count, ordering, and per-primitive vertex deduplication as default PBR
    expected_roles = {
        "suit_primary": ((0x49, 0x66, 0x7E), 0.18, 0.62, 1.0, False, False, 1.0),
        "suit_secondary": ((0xB8, 0xBC, 0xC2), Material.metallic, Material.roughness, 1.0, False, False, 1.0),
        "visor_tint": ((102, 200, 214), 0.10, 0.12, 0.48, True, False, 1.0),
        "emissive": ((0x00, 0xF0, 0xD8), 0.0, 0.25, 1.0, False, True, 0.85),
        "signal_hdr": ((0xFF, 0x1F, 0x38), 0.0, 0.22, 1.0, False, True, 2.75),
        "thin_plate": ((0xC9, 0x96, 0x72), 0.35, 0.45, 1.0, True, False, 1.0),
        "trim": ((0x2E, 0x31, 0x36), DEFAULT_BY_NAME["trim"].metallic, DEFAULT_BY_NAME["trim"].roughness, 1.0, False, False, 1.0),
        "visor": (
            DEFAULT_BY_NAME["visor"].rgb,
            DEFAULT_BY_NAME["visor"].metallic,
            DEFAULT_BY_NAME["visor"].roughness,
            DEFAULT_BY_NAME["visor"].alpha,
            True,
            False,
            1.0,
        ),
        "glow": (
            DEFAULT_BY_NAME["glow"].rgb,
            DEFAULT_BY_NAME["glow"].metallic,
            DEFAULT_BY_NAME["glow"].roughness,
            1.0,
            False,
            True,
            DEFAULT_BY_NAME["glow"].emissive_strength,
        ),
    }

    assert doc.get("extensionsUsed") == ["KHR_materials_emissive_strength"]
    assert len(doc["images"]) == 1 and len(doc["textures"]) == 1
    assert len(doc["materials"]) == len(expected_roles)
    assert len(doc["meshes"][0]["primitives"]) == len(pbr_doc["meshes"][0]["primitives"]) == len(expected_roles)

    # Check every primitive has POSITION, NORMAL, COLOR_0 (u8 VEC4 normalized [r, g, b, 255]), indices, and valid material
    pbr_prim_by_name = {
        pbr_doc["materials"][prim["material"]]["name"]: prim for prim in pbr_doc["meshes"][0]["primitives"]
    }
    seen_names = set()
    for prim in doc["meshes"][0]["primitives"]:
        mat_idx = prim["material"]
        assert 0 <= mat_idx < len(doc["materials"])
        mat = doc["materials"][mat_idx]
        mname = mat["name"]
        seen_names.add(mname)
        rgb, metallic, roughness, alpha, double_sided, emissive, emissive_strength = expected_roles[mname]

        attrs = prim["attributes"]
        assert {"POSITION", "NORMAL", "COLOR_0"} <= set(attrs)
        assert "indices" in prim

        pos_acc = doc["accessors"][attrs["POSITION"]]
        nor_acc = doc["accessors"][attrs["NORMAL"]]
        col_acc = doc["accessors"][attrs["COLOR_0"]]
        assert pos_acc["count"] == nor_acc["count"] == col_acc["count"] > 0

        # Deduplicated vertex count matches default PBR primitive exactly
        pbr_pos_acc = pbr_doc["accessors"][pbr_prim_by_name[mname]["attributes"]["POSITION"]]
        assert pos_acc["count"] == pbr_pos_acc["count"]

        # COLOR_0 accessor metadata & exact sRGB bytes
        assert col_acc["componentType"] == 5121
        assert col_acc["type"] == "VEC4"
        assert col_acc.get("normalized") is True
        colors = _decode_accessor(doc, bin_bytes, attrs["COLOR_0"])
        assert colors.shape == (pos_acc["count"], 4)
        assert colors.dtype == np.uint8
        expected_rgba = np.array([rgb[0], rgb[1], rgb[2], 255], dtype=np.uint8)
        assert np.all(colors == expected_rgba)

        # Material PBR properties preserved and baseColorFactor RGB == [1.0, 1.0, 1.0, alpha] (no double-darkening)
        pbr = mat["pbrMetallicRoughness"]
        assert pbr["baseColorFactor"] == [1.0, 1.0, 1.0, pytest.approx(alpha)]
        assert pbr["metallicFactor"] == pytest.approx(metallic)
        assert pbr["roughnessFactor"] == pytest.approx(roughness)
        assert mat["alphaMode"] == ("BLEND" if alpha < 0.999 else "OPAQUE")
        if double_sided or alpha < 0.999:
            assert mat.get("doubleSided") is True
        else:
            assert "doubleSided" not in mat

        if emissive:
            lin = srgb_to_linear(rgb)
            assert mat["emissiveTexture"] == {"index": 0}
            assert "TEXCOORD_0" in attrs
            if emissive_strength > 1.0:
                assert mat["emissiveFactor"] == lin
                assert mat["extensions"] == {"KHR_materials_emissive_strength": {"emissiveStrength": emissive_strength}}
            else:
                assert mat["emissiveFactor"] == [pytest.approx(min(1.0, c * emissive_strength)) for c in lin]
                assert "extensions" not in mat
        else:
            assert "emissiveFactor" not in mat
            assert "emissiveTexture" not in mat
            assert "extensions" not in mat
            assert "TEXCOORD_0" not in attrs

    assert seen_names == set(expected_roles)

    # Default PBR baseColorFactor still carries linear RGB (regression guard)
    pbr_primary = {m["name"]: m for m in pbr_doc["materials"]}["suit_primary"]
    assert pbr_primary["pbrMetallicRoughness"]["baseColorFactor"] == [*srgb_to_linear((0x49, 0x66, 0x7E)), 1.0]

    # Slot nodes preserved
    slots = glb_mod.extract_slots(doc)
    assert len(slots) == 1 and slots[0][0] == "mount"

    # Metrics match default PBR
    assert measure_file(out_hybrid_a) == measure_file(out_pbr)


def test_pack_glb_and_digest_api_symmetry_and_mutual_exclusion():
    m = Model(laid=True)
    m.put(block(0.2, 0.2, 0.2), Material("neg_alpha", (10, 20, 30), alpha=-0.0))
    m.put(block(0.1, 0.1, 0.1).move(0.25, 0, 0), "glow")
    pos, nor, pnt, tri = m.build_mesh()

    # Model.digest supports pbr_vertex_colors=True matching export_mode="pbr+vertex_colors"
    d_pbr = m.digest()
    d_vc = m.digest(vertex_colors=True)
    d_hybrid = m.digest(pbr_vertex_colors=True)
    assert d_hybrid == m.digest(export_mode="pbr+vertex_colors")
    assert d_hybrid == m.digest(pbr_vertex_colors=True, export_mode="pbr+vertex_colors")
    assert len({d_pbr, d_vc, d_hybrid}) == 3

    # Signed zero alpha canonicalized to +0.0 in baseColorFactor
    raw = pack_glb(pos, nor, pnt, tri, m.palette, name="sym", digest=d_hybrid, pbr_vertex_colors=True)
    raw2 = pack_glb(pos, nor, pnt, tri, m.palette, name="sym", digest=d_hybrid, pbr_vertex_colors=True)
    assert raw == raw2
    doc, _ = glb_mod.read_glb_parts(raw)
    neg_mat = {mat["name"]: mat for mat in doc["materials"]}["neg_alpha"]
    alpha_val = neg_mat["pbrMetallicRoughness"]["baseColorFactor"][3]
    assert alpha_val == 0.0 and not math.copysign(1.0, alpha_val) < 0

    # Direct pack_glb mutual exclusion
    with pytest.raises(ValueError, match="cannot combine"):
        pack_glb(pos, nor, pnt, tri, m.palette, vertex_colors=True, pbr_vertex_colors=True)

    # Model.digest mutual exclusion and conflict checks
    with pytest.raises(ValueError, match="cannot combine"):
        m.digest(vertex_colors=True, pbr_vertex_colors=True)
    with pytest.raises(ValueError, match="conflicting export_mode"):
        m.digest(pbr_vertex_colors=True, export_mode="pbr")
    with pytest.raises(ValueError, match="conflicting export_mode"):
        m.digest(pbr_vertex_colors=True, export_mode="vertex_colors")


def test_cli_mutually_exclusive_vertex_color_flags(tmp_path, capsys):
    script = tmp_path / "box.py"
    script.write_text("from jig import *\ndef model(p):\n    p.put(block(0.2, 0.2, 0.2), 'body')\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        main(["build", str(script), "--vertex-colors", "--pbr-vertex-colors", "-o", str(tmp_path / "out.glb")])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "--pbr-vertex-colors" in err and "--vertex-colors" in err


def test_merge_glbs_preserves_hybrid_color0_and_pbr_materials(tmp_path):
    # Hybrid model with solid + translucent + HDR emissive
    m1 = Model(
        laid=True,
        overrides={
            "hull": "#49667e",
            "visor_tint": {"rgb": [102, 200, 214], "alpha": 0.5, "double_sided": True},
            "signal": {"rgb": "#ff2233", "emissive": True, "emissive_strength": 2.5},
        },
    )
    m1.put(block(0.2, 0.2, 0.2), "hull")
    m1.put(block(0.1, 0.1, 0.05).move(0.0, 0.0, 0.2), "visor_tint")
    m1.put(block(0.05, 0.05, 0.05).move(0.0, 0.2, 0.0), "signal")
    pos1, nor1, pnt1, tri1 = m1.build_mesh()
    raw1 = pack_glb(pos1, nor1, pnt1, tri1, m1.palette, name="hybrid", pbr_vertex_colors=True)
    doc1, bin1 = glb_mod.read_glb_parts(raw1)

    # Plain PBR model (like scale marks in `jig look --scale`)
    m2 = Model(laid=True)
    m2.put(block(0.1, 0.3, 0.1), "steel")
    pos2, nor2, pnt2, tri2 = m2.build_mesh()
    raw2 = pack_glb(pos2, nor2, pnt2, tri2, m2.palette, name="plain_pbr")
    doc2, bin2 = glb_mod.read_glb_parts(raw2)

    merged_bytes = glb_mod.merge_glbs(
        [
            (doc1, [bin1], (0.0, 0.0, 0.0), 0.0),
            (doc2, [bin2], (0.5, 0.0, 0.0), 90.0),
        ]
    )
    mdoc, mbin = glb_mod.read_glb_parts(merged_bytes)
    assert mdoc.get("extensionsUsed") == ["KHR_materials_emissive_strength"]

    # Mesh 0 (hybrid) preserves COLOR_0 (normalized u8 VEC4), exact RGB bytes, and baseColorFactor [1,1,1,alpha]
    expected_rgb = {"hull": (0x49, 0x66, 0x7E), "visor_tint": (102, 200, 214), "signal": (0xFF, 0x22, 0x33)}
    expected_alpha = {"hull": 1.0, "visor_tint": 0.5, "signal": 1.0}
    for prim in mdoc["meshes"][0]["primitives"]:
        mat = mdoc["materials"][prim["material"]]
        mname = mat["name"]
        assert "COLOR_0" in prim["attributes"]
        col_acc = mdoc["accessors"][prim["attributes"]["COLOR_0"]]
        assert col_acc["componentType"] == 5121 and col_acc["type"] == "VEC4" and col_acc.get("normalized") is True
        colors = _decode_accessor(mdoc, mbin, prim["attributes"]["COLOR_0"])
        r, g, b = expected_rgb[mname]
        assert np.all(colors == np.array([r, g, b, 255], dtype=np.uint8))
        assert mat["pbrMetallicRoughness"]["baseColorFactor"] == [1.0, 1.0, 1.0, pytest.approx(expected_alpha[mname])]
        if mname == "signal":
            assert mat["extensions"] == {"KHR_materials_emissive_strength": {"emissiveStrength": 2.5}}
            assert "emissiveTexture" in mat

    # Mesh 1 (plain PBR) stays without COLOR_0 and keeps its linear baseColorFactor
    assert all("COLOR_0" not in prim["attributes"] for prim in mdoc["meshes"][1]["primitives"])


@pytest.mark.skipif(not shutil.which("f3d"), reason="f3d not installed")
def test_jig_look_renders_hybrid_pbr_vertex_color_glb(tmp_path):
    script = _write_modular_gear_script(tmp_path / "gear_look.py")
    pal = _write_json(tmp_path / "gear_pal.json", _modular_gear_palette())
    out_glb = tmp_path / "gear_hybrid.glb"
    assert main(["build", str(script), "--palette", str(pal), "--pbr-vertex-colors", "-o", str(out_glb)]) == 0

    out_png = tmp_path / "gear_look.png"
    assert main(["look", str(out_glb), "--views", "3q,front", "--size", "320", "--slots", "--scale", "-o", str(out_png)]) == 0
    im = Image.open(out_png)
    assert im.width >= 640 and im.height >= 320
