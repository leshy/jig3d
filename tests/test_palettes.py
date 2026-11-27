"""Unit and end-to-end tests for rich JSON/dict PBR material palettes."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from jig import Material, Model, Palette, block, pack_glb, run_script
from jig import glb as glb_mod
from jig.cli import main
from jig.materials import DEFAULT_BY_NAME, THEMES, load_palette_overrides, srgb_to_linear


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


def test_mixed_json_palette_builtins_and_custom_roles(tmp_path):
    pal_json = _write_json(
        tmp_path / "mixed.json",
        {
            # Backwards-compatible hex override on built-in (preserves built-in metallic/roughness)
            "trim": "#2e2e2e",
            # Partial object override on built-in WITH rgb (preserves unspecified fields)
            "glass": {"rgb": "#66c8d6", "alpha": 0.55},
            # Partial object override on built-in WITHOUT rgb (preserves built-in rgb)
            "body": {"metallic": 0.65, "roughness": 0.30},
            # Partial object override on built-in emissive
            "glow": {"emissive_strength": 2.5},
            # Backwards-compatible hex string for brand-new custom role (Material defaults)
            "hull": "#646469",
            # Rich custom emissive role with hex rgb
            "signal": {
                "rgb": "#ff0027",
                "metallic": 0.0,
                "roughness": 0.25,
                "emissive": True,
                "emissive_strength": 3.0,
            },
            # Rich custom translucent role with [r, g, b] list
            "visor_tint": {
                "rgb": [102, 200, 214],
                "metallic": 0.12,
                "roughness": 0.10,
                "alpha": 0.45,
                "double_sided": True,
            },
            # Rich custom opaque double-sided role using Material defaults for omitted fields
            "thin_banner": {
                "rgb": "#d4a88b",
                "double_sided": True,
            },
        },
    )

    ov = load_palette_overrides(pal_json)
    assert ov["trim"] == "#2e2e2e"
    assert ov["hull"] == "#646469"
    assert ov["signal"]["emissive"] is True

    pal = Palette(overrides=pal_json)

    # Built-in string override preserves metallic/roughness
    trim = pal.material_of(pal["trim"])
    assert trim.rgb == (0x2E, 0x2E, 0x2E)
    assert trim.metallic == DEFAULT_BY_NAME["trim"].metallic
    assert trim.roughness == DEFAULT_BY_NAME["trim"].roughness
    assert trim.emissive is False

    # Built-in partial override WITH rgb preserves unspecified metallic/roughness/double_sided
    glass = pal.material_of(pal["glass"])
    assert glass.rgb == (0x66, 0xC8, 0xD6)
    assert glass.alpha == pytest.approx(0.55)
    assert glass.metallic == DEFAULT_BY_NAME["glass"].metallic
    assert glass.roughness == DEFAULT_BY_NAME["glass"].roughness
    assert glass.double_sided is True

    # Built-in partial override WITHOUT rgb preserves built-in rgb
    body = pal.material_of(pal["body"])
    assert body.rgb == DEFAULT_BY_NAME["body"].rgb
    assert body.metallic == pytest.approx(0.65)
    assert body.roughness == pytest.approx(0.30)

    # Built-in emissive override keeps emissive=True and updates strength
    glow = pal.material_of(pal["glow"])
    assert glow.rgb == DEFAULT_BY_NAME["glow"].rgb
    assert glow.emissive is True
    assert glow.emissive_strength == pytest.approx(2.5)

    # Custom hex role uses Material defaults
    hull = pal.material_of(pal["hull"])
    assert hull == Material("hull", (0x64, 0x64, 0x69))

    # Custom rich emissive role
    signal = pal.material_of(pal["signal"])
    assert signal == Material(
        "signal",
        (255, 0, 39),
        metallic=0.0,
        roughness=0.25,
        emissive=True,
        emissive_strength=3.0,
        alpha=1.0,
        double_sided=False,
    )

    # Custom rich translucent role
    visor = pal.material_of(pal["visor_tint"])
    assert visor == Material(
        "visor_tint",
        (102, 200, 214),
        metallic=0.12,
        roughness=0.10,
        emissive=False,
        emissive_strength=1.0,
        alpha=0.45,
        double_sided=True,
    )

    # Custom role with omitted optional fields uses Material defaults
    banner = pal.material_of(pal["thin_banner"])
    assert banner == Material("thin_banner", (0xD4, 0xA8, 0x8B), double_sided=True)


def test_dict_override_tuple_rgb_and_builtin_disable_flags():
    pal = Palette(
        overrides={
            "custom_tuple": {"rgb": (10, 200, 30), "emissive": True, "emissive_strength": 0.5},
            "glow": {"emissive": False},
            "glass": {"alpha": 1.0, "double_sided": False},
            "body": {},
        }
    )
    ct = pal.material_of(pal["custom_tuple"])
    assert ct.rgb == (10, 200, 30)
    assert ct.emissive is True and ct.emissive_strength == pytest.approx(0.5)

    glow = pal.material_of(pal["glow"])
    assert glow.emissive is False
    assert "emissiveFactor" not in glow.gltf_dict()
    assert "extensions" not in glow.gltf_dict()

    glass = pal.material_of(pal["glass"])
    gdict = glass.gltf_dict()
    assert gdict["alphaMode"] == "OPAQUE"
    assert "doubleSided" not in gdict

    assert pal.material_of(pal["body"]) == DEFAULT_BY_NAME["body"]


def test_builtin_themes_backwards_compatible():
    for theme_name in THEMES:
        ov = load_palette_overrides(theme_name)
        pal = Palette(overrides=theme_name)
        assert isinstance(ov, dict)
        for name, hex_str in ov.items():
            assert isinstance(hex_str, str)
            assert name in pal


@pytest.mark.parametrize(
    ("entry", "exc_type", "match"),
    [
        # Bad top-level value types
        ({"body": 123}, TypeError, "expected '#rrggbb'"),
        ({"body": True}, TypeError, "expected '#rrggbb'"),
        ({"body": None}, TypeError, "expected '#rrggbb'"),
        ({"body": [10, 20, 30]}, TypeError, "expected '#rrggbb'"),
        # Bad names
        ({"": "#ffffff"}, ValueError, "non-empty"),
        ({"   ": "#ffffff"}, ValueError, "non-empty"),
        ({123: "#ffffff"}, TypeError, "must be a string"),
        # Bad hex strings
        ({"body": "#zzzzzz"}, ValueError, "invalid hex"),
        ({"body": "#12345"}, ValueError, "invalid hex"),
        ({"body": "##ff0000"}, ValueError, "invalid hex"),
        ({"body": "red"}, ValueError, "invalid hex"),
        # Unknown keys / non-string field keys
        ({"body": {"emmisive": True}}, ValueError, "unknown field"),
        ({"signal": {"color": "#ff0000"}}, ValueError, "unknown field"),
        ({"body": {1: 0.5}}, TypeError, "field key must be a string"),
        # Missing rgb on new custom role
        ({"signal": {"emissive": True}}, ValueError, "missing required 'rgb'"),
        ({"signal": {}}, ValueError, "missing required 'rgb'"),
        # Bad rgb values inside object spec
        ({"signal": {"rgb": 0xFF0000}}, TypeError, "'rgb' must be"),
        ({"signal": {"rgb": True}}, TypeError, "'rgb' must be"),
        ({"signal": {"rgb": None}}, TypeError, "'rgb' must be"),
        ({"signal": {"rgb": "#1234"}}, ValueError, "invalid hex"),
        ({"signal": {"rgb": [255, 0]}}, ValueError, "3 elements"),
        ({"signal": {"rgb": [255, 0, 0, 255]}}, ValueError, "3 elements"),
        ({"signal": {"rgb": [256, 0, 0]}}, ValueError, "0..255"),
        ({"signal": {"rgb": [-1, 0, 0]}}, ValueError, "0..255"),
        ({"signal": {"rgb": [0.5, 0.5, 0.5]}}, TypeError, "integer in 0..255"),
        ({"signal": {"rgb": [True, 0, 0]}}, TypeError, "integer in 0..255"),
        # Bad metallic / roughness / alpha types and ranges
        ({"body": {"metallic": True}}, TypeError, "'metallic' must be a number"),
        ({"body": {"metallic": "0.5"}}, TypeError, "'metallic' must be a number"),
        ({"body": {"metallic": -0.01}}, ValueError, "0.0..1.0"),
        ({"body": {"metallic": 1.01}}, ValueError, "0.0..1.0"),
        ({"body": {"metallic": float("nan")}}, ValueError, "finite"),
        ({"body": {"metallic": float("inf")}}, ValueError, "finite"),
        ({"body": {"roughness": False}}, TypeError, "'roughness' must be a number"),
        ({"body": {"roughness": -0.1}}, ValueError, "0.0..1.0"),
        ({"body": {"roughness": 1.5}}, ValueError, "0.0..1.0"),
        ({"body": {"alpha": "0.5"}}, TypeError, "'alpha' must be a number"),
        ({"body": {"alpha": -0.1}}, ValueError, "0.0..1.0"),
        ({"body": {"alpha": 1.2}}, ValueError, "0.0..1.0"),
        # Bad emissive_strength types and ranges
        ({"glow": {"emissive_strength": True}}, TypeError, "'emissive_strength' must be a number"),
        ({"glow": {"emissive_strength": "2.0"}}, TypeError, "'emissive_strength' must be a number"),
        ({"glow": {"emissive_strength": -0.1}}, ValueError, ">= 0.0"),
        ({"glow": {"emissive_strength": float("inf")}}, ValueError, "finite"),
        # Bad boolean fields
        ({"body": {"emissive": 1}}, TypeError, "'emissive' must be a boolean"),
        ({"body": {"emissive": "true"}}, TypeError, "'emissive' must be a boolean"),
        ({"body": {"double_sided": 0}}, TypeError, "'double_sided' must be a boolean"),
        ({"body": {"double_sided": "yes"}}, TypeError, "'double_sided' must be a boolean"),
    ],
)
def test_palette_validation_errors(entry, exc_type, match):
    with pytest.raises(exc_type, match=match):
        load_palette_overrides(entry)
    with pytest.raises(exc_type, match=match):
        Palette(overrides=entry)


def test_json_file_validation_errors_and_cli_failure(tmp_path, capsys):
    # Non-dict JSON root
    list_json = _write_json(tmp_path / "list.json", ["#ffffff"])
    with pytest.raises(ValueError, match="mapping"):
        load_palette_overrides(list_json)

    # Invalid source type
    with pytest.raises(TypeError, match="palette source"):
        load_palette_overrides(12345)  # type: ignore[arg-type]

    # Malformed JSON file through CLI exits non-zero cleanly
    bad_json = _write_json(tmp_path / "bad.json", {"signal": {"rgb": "#ff0027", "unknown_knob": 1}})
    script = tmp_path / "box_model.py"
    script.write_text("from jig import *\ndef model(p):\n    p.put(block(0.2, 0.2, 0.2), 'body')\n", encoding="utf-8")
    rc = main(["build", str(script), "--palette", str(bad_json), "-o", str(tmp_path / "out.glb")])
    assert rc == 1
    assert "unknown field" in capsys.readouterr().err


def test_end_to_end_cli_build_gltf_pbr_emissive_translucent_and_vertex_colors(tmp_path):
    script = tmp_path / "beacon_prop.py"
    script.write_text(
        """from jig import *

def model(p):
    base = p.put(block(0.40, 0.20, 0.20).move(0, 0.10, 0), "hull")
    p.put(block(0.10, 0.10, 0.04).move(-0.12, 0.25, 0), "signal")
    p.put(block(0.10, 0.10, 0.04).move(0.0, 0.25, 0), "signal2")
    p.put(block(0.10, 0.10, 0.04).move(0.12, 0.25, 0), "visor_tint")
    front = base.face("front")
    p.put(block(0.08, 0.08, 0.02).on(front.at(-0.08, 0.0)), "banner")
    p.put(block(0.06, 0.06, 0.02).on(front.at(0.10, 0.0)), "trim")
""",
        encoding="utf-8",
    )

    palette_data = {
        "trim": "#2e2e2e",
        "hull": "#646469",
        "signal": {
            "rgb": "#ff0027",
            "metallic": 0.0,
            "roughness": 0.25,
            "emissive": True,
            "emissive_strength": 2.5,
        },
        "signal2": {
            "rgb": [255, 179, 0],
            "metallic": 0.0,
            "roughness": 0.20,
            "emissive": True,
            "emissive_strength": 0.8,
        },
        "visor_tint": {
            "rgb": [102, 200, 214],
            "metallic": 0.10,
            "roughness": 0.12,
            "alpha": 0.42,
            "double_sided": True,
        },
        "banner": {
            "rgb": "#c99672",
            "metallic": 0.0,
            "roughness": 0.85,
            "double_sided": True,
        },
    }
    pal_a = _write_json(tmp_path / "pal_a.json", palette_data)
    # Same entries in reversed key order to verify key-order-independent determinism
    pal_b = _write_json(tmp_path / "pal_b.json", dict(reversed(list(palette_data.items()))))

    out_a = tmp_path / "beacon_a.glb"
    out_b = tmp_path / "beacon_b.glb"
    assert main(["build", str(script), "--palette", str(pal_a), "-o", str(out_a)]) == 0
    assert main(["build", str(script), "--palette", str(pal_b), "-o", str(out_b)]) == 0
    assert main(["describe", str(script), "--palette", str(pal_a)]) == 0

    raw_a = out_a.read_bytes()
    raw_b = out_b.read_bytes()
    assert raw_a == raw_b, "GLB output must be deterministic and independent of JSON key order"

    doc, _ = glb_mod.read_glb_parts(raw_a)
    assert doc.get("extensionsUsed") == ["KHR_materials_emissive_strength"]
    assert len(doc["images"]) == 1 and len(doc["textures"]) == 1

    mats = {m["name"]: m for m in doc["materials"]}
    assert set(mats) == {"trim", "hull", "signal", "signal2", "visor_tint", "banner"}

    # Check HDR emissive (`emissive_strength > 1.0`)
    sig = mats["signal"]
    sig_lin = srgb_to_linear((255, 0, 39))
    assert sig["pbrMetallicRoughness"]["baseColorFactor"] == [*sig_lin, 1.0]
    assert sig["pbrMetallicRoughness"]["metallicFactor"] == pytest.approx(0.0)
    assert sig["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.25)
    assert sig["emissiveFactor"] == sig_lin
    assert sig["emissiveTexture"] == {"index": 0}
    assert sig["extensions"] == {"KHR_materials_emissive_strength": {"emissiveStrength": 2.5}}
    assert sig["alphaMode"] == "OPAQUE"

    # Check SDR emissive (`emissive_strength <= 1.0`) has no extension
    sig2 = mats["signal2"]
    sig2_lin = srgb_to_linear((255, 179, 0))
    assert sig2["emissiveFactor"] == [pytest.approx(c * 0.8) for c in sig2_lin]
    assert sig2["emissiveTexture"] == {"index": 0}
    assert "extensions" not in sig2

    # Check custom translucent role
    visor = mats["visor_tint"]
    visor_lin = srgb_to_linear((102, 200, 214))
    assert visor["pbrMetallicRoughness"]["baseColorFactor"] == [*visor_lin, pytest.approx(0.42)]
    assert visor["pbrMetallicRoughness"]["metallicFactor"] == pytest.approx(0.10)
    assert visor["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.12)
    assert visor["alphaMode"] == "BLEND"
    assert visor["doubleSided"] is True
    assert "emissiveFactor" not in visor

    # Check custom opaque double-sided role
    banner = mats["banner"]
    assert banner["alphaMode"] == "OPAQUE"
    assert banner["doubleSided"] is True
    assert banner["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.85)

    # Check built-in override preserved metallic/roughness
    trim = mats["trim"]
    assert trim["pbrMetallicRoughness"]["metallicFactor"] == pytest.approx(DEFAULT_BY_NAME["trim"].metallic)
    assert trim["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(DEFAULT_BY_NAME["trim"].roughness)

    # Check emissive primitives carry TEXCOORD_0
    mat_idx_by_name = {m["name"]: i for i, m in enumerate(doc["materials"])}
    prim_by_mat = {p["material"]: p for p in doc["meshes"][0]["primitives"]}
    assert "TEXCOORD_0" in prim_by_mat[mat_idx_by_name["signal"]]["attributes"]
    assert "TEXCOORD_0" in prim_by_mat[mat_idx_by_name["signal2"]]["attributes"]
    assert "TEXCOORD_0" not in prim_by_mat[mat_idx_by_name["hull"]]["attributes"]

    # Check merge_glbs preserves KHR_materials_emissive_strength + extensionsUsed
    merged = glb_mod.merge_glbs([(doc, [glb_mod.read_glb_parts(raw_a)[1]], (0.0, 0.0, 0.0), 0.0)])
    mdoc, _ = glb_mod.read_glb_parts(merged)
    assert mdoc.get("extensionsUsed") == ["KHR_materials_emissive_strength"]
    m_sig = {m["name"]: m for m in mdoc["materials"]}["signal"]
    assert m_sig["extensions"] == {"KHR_materials_emissive_strength": {"emissiveStrength": 2.5}}

    # Check --vertex-colors compatibility with rich custom palette
    out_vc = tmp_path / "beacon_vc.glb"
    assert main(["build", str(script), "--palette", str(pal_a), "--vertex-colors", "-o", str(out_vc)]) == 0
    vc_doc, vc_bin = glb_mod.read_glb_parts(out_vc.read_bytes())
    assert "materials" not in vc_doc
    assert "extensionsUsed" not in vc_doc
    assert len(vc_doc["meshes"][0]["primitives"]) == 1
    c_acc = vc_doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]
    colors = _decode_accessor(vc_doc, vc_bin, c_acc)
    unique_rgb = {tuple(int(x) for x in row[:3]) for row in colors}
    assert unique_rgb == {
        (0x2E, 0x2E, 0x2E),
        (0x64, 0x64, 0x69),
        (0xFF, 0x00, 0x27),
        (0xFF, 0xB3, 0x00),
        (102, 200, 214),
        (0xC9, 0x96, 0x72),
    }
    assert np.all(colors[:, 3] == 255)


def test_no_extensions_used_when_emissive_strength_at_most_one():
    p = Model(
        laid=True,
        overrides={
            "signal_sdr": {"rgb": "#00ffde", "emissive": True, "emissive_strength": 1.0},
        },
    )
    p.put(block(0.2, 0.2, 0.2), "signal_sdr")
    pos, nor, pnt, tri = p.build_mesh()
    raw = pack_glb(pos, nor, pnt, tri, p.palette, name="sdr_only")
    doc, _ = glb_mod.read_glb_parts(raw)
    assert "extensionsUsed" not in doc
    assert "extensions" not in doc["materials"][0]


def test_script_level_rich_palette_constant(tmp_path):
    script = tmp_path / "script_pal.py"
    script.write_text(
        """from jig import *

PALETTE = {
    "body": {"roughness": 0.25},
    "beacon": {"rgb": [255, 40, 20], "emissive": True, "emissive_strength": 2.0},
}

def model(p):
    p.put(block(0.2, 0.2, 0.2), "body")
    p.put(block(0.05, 0.05, 0.05).move(0, 0.15, 0), "beacon")
""",
        encoding="utf-8",
    )
    m, _, _ = run_script(script)
    assert m.palette.material_of(m.palette["body"]).roughness == pytest.approx(0.25)
    assert m.palette.material_of(m.palette["body"]).rgb == DEFAULT_BY_NAME["body"].rgb
    beacon = m.palette.material_of(m.palette["beacon"])
    assert beacon.rgb == (255, 40, 20) and beacon.emissive is True and beacon.emissive_strength == pytest.approx(2.0)


@pytest.mark.skipif(not shutil.which("f3d"), reason="f3d not installed")
def test_view_palettes_comparison_strip_with_rich_custom_roles(tmp_path):
    script = tmp_path / "custom_strip.py"
    script.write_text(
        """from jig import *

def model(p):
    base = p.put(block(0.30, 0.20, 0.16).chamfer(0.01).move(0, 0.10, 0), "hull")
    front = base.face("front")
    p.put(block(0.08, 0.08, 0.02).on(front.at(-0.06, 0.0)), "signal")
    p.put(block(0.08, 0.08, 0.02).on(front.at(0.06, 0.0)), "visor_tint")
""",
        encoding="utf-8",
    )
    pal1 = _write_json(
        tmp_path / "pal1.json",
        {
            "hull": "#646469",
            "signal": {"rgb": "#ff0027", "emissive": True, "emissive_strength": 2.5},
            "visor_tint": {"rgb": [102, 200, 214], "alpha": 0.45, "double_sided": True},
        },
    )
    # Different key order and omitting visor_tint to verify name-based remapping in --palettes strip
    pal2 = _write_json(
        tmp_path / "pal2.json",
        {
            "signal": {"rgb": "#6fff00", "emissive": True, "emissive_strength": 2.0},
            "hull": "#b9ad99",
        },
    )
    out_png = tmp_path / "strip.png"
    assert (
        main(
            [
                "view",
                str(script),
                "--palette",
                str(pal1),
                "--palettes",
                f"{pal1},{pal2}",
                "-o",
                str(out_png),
            ]
        )
        == 0
    )
    im = Image.open(out_png)
    assert im.width == 1800 and im.height > 1400
