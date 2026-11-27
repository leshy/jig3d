"""Tests for Model mesh compilation caching, invalidation, and complete `asset.extras.source` digests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from jig import Material, Model, Palette, QuadCage, block, rect
from jig import _lay, glb as glb_mod, render as render_mod
from jig.cli import main


def _write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _glb_digest(path: Path) -> str:
    doc, _ = glb_mod.read_glb_parts(path.read_bytes())
    return doc["asset"]["extras"]["source"]


def _make_hybrid_model(laid: bool = True, overrides=None) -> Model:
    m = Model(laid=laid, overrides=overrides)
    base = m.put(block(0.30, 0.20, 0.16).chamfer(0.01).move(0, 0.10, 0), "body")
    front = base.face("front")
    m.inset(front, rect(0.12, 0.08), 0.01, role="trim")
    cage = QuadCage.box_grid((0.0, 0.25, 0.0), (0.10, 0.08, 0.10), (1, 1, 1)).subdivide(1)
    m.sculpt(cage, "panel")
    m.slot("front_mount", front)
    return m


def _write_hybrid_script(path: Path, multi_variant: bool = False) -> Path:
    variants_block = (
        'VARIANTS = {"v1": {"w": 0.30}, "v2": {"w": 0.40}}\n' if multi_variant else ""
    )
    path.write_text(
        f"""from jig import *

{variants_block}
def model(p, w=0.30):
    base = p.put(block(w, 0.20, 0.16).chamfer(0.01).move(0, 0.10, 0), "body")
    front = base.face("front")
    p.inset(front, rect(0.10, 0.06), 0.01, role="glass")
    p.mark(front, rect(0.06, 0.01).at(0, 0.06), "glow")
    cage = QuadCage.box_grid((0.0, 0.25, 0.0), (0.08, 0.06, 0.08), (1, 1, 1)).subdivide(1)
    p.sculpt(cage, "panel")
    p.slot("front", front)
""",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("laid", [True, False])
def test_build_mesh_and_digest_single_compile_csg_and_subd(monkeypatch, laid):
    counts = {"compile": 0, "csg_mesh": 0, "subd": 0}

    orig_compile = Model._compile_mesh
    orig_csg_mesh = _lay.Laid.mesh if laid else _lay.Mesh.mesh
    orig_to_mesh = QuadCage.to_mesh

    def counted_compile(self):
        counts["compile"] += 1
        return orig_compile(self)

    def counted_csg_mesh(self, *args, **kwargs):
        counts["csg_mesh"] += 1
        return orig_csg_mesh(self, *args, **kwargs)

    def counted_to_mesh(self, *args, **kwargs):
        counts["subd"] += 1
        return orig_to_mesh(self, *args, **kwargs)

    monkeypatch.setattr(Model, "_compile_mesh", counted_compile)
    monkeypatch.setattr(_lay.Laid if laid else _lay.Mesh, "mesh", counted_csg_mesh)
    monkeypatch.setattr(QuadCage, "to_mesh", counted_to_mesh)

    m = _make_hybrid_model(laid=laid)
    pos, nor, pnt, tri = m.build_mesh()
    d_pbr = m.digest()
    d_vc = m.digest(vertex_colors=True)
    pos2, nor2, pnt2, tri2 = m.build_mesh()
    assert m.digest(mesh=(pos, nor, pnt, tri)) == d_pbr
    assert d_pbr != d_vc

    assert counts == {"compile": 1, "csg_mesh": 1, "subd": 1}

    # Mutating returned arrays must not corrupt cached mesh
    pos[:] = 999.0
    pos3, _, _, _ = m.build_mesh()
    assert np.array_equal(pos2, pos3)
    assert not np.array_equal(pos, pos3)
    assert counts["compile"] == 1


def test_model_cache_invalidation_on_mutations(monkeypatch):
    compiles = 0
    orig_compile = Model._compile_mesh

    def counted_compile(self):
        nonlocal compiles
        compiles += 1
        return orig_compile(self)

    monkeypatch.setattr(Model, "_compile_mesh", counted_compile)

    m = Model(laid=True)
    base = m.put(block(0.30, 0.20, 0.16).move(0, 0.10, 0), "body")
    pos0, _, _, tri0 = m.build_mesh()
    d0 = m.digest()
    assert compiles == 1

    # 1. put() invalidates cache
    top_block = m.put(block(0.08, 0.08, 0.08).move(0, 0.24, 0), "panel")
    pos1, _, _, tri1 = m.build_mesh()
    d1 = m.digest()
    assert compiles == 2
    assert len(tri1) > len(tri0) and pos1[:, 1].max() > pos0[:, 1].max() and d1 != d0

    # 2. cut() invalidates cache
    m.cut(block(0.04, 0.04, 0.20).move(0, 0.10, -0.02))
    _, _, _, tri2 = m.build_mesh()
    d2 = m.digest()
    assert compiles == 3
    assert d2 != d1 and len(tri2) != len(tri1)

    # 3. sculpt() invalidates cache
    m.sculpt(QuadCage.box_grid((0.25, 0.10, 0.0), (0.06, 0.06, 0.06)), "accent")
    _, _, _, tri3 = m.build_mesh()
    d3 = m.digest()
    assert compiles == 4
    assert len(tri3) > len(tri2) and d3 != d2

    # 4. slots() invalidates cache
    m.slots(base.face("front"), rect(0.14, 0.08), 3, 0.01, role="trim")
    _, _, _, tri4 = m.build_mesh()
    d4 = m.digest()
    assert compiles == 5
    assert len(tri4) > len(tri3) and d4 != d3

    # 5. paint() invalidates cache
    m.paint(top_block.face("top"), "glow")
    _, _, pnt5, _ = m.build_mesh()
    d5 = m.digest()
    assert compiles == 6
    assert m.palette["glow"] in set(int(x) for x in np.unique(pnt5))
    assert d5 != d4

    # 6. mark() invalidates cache
    m.mark(base.face("back"), rect(0.08, 0.02), "hazard")
    _, _, _, tri6 = m.build_mesh()
    d6 = m.digest()
    assert compiles == 7
    assert len(tri6) > len(tri4) and d6 != d5

    # 7. place() invalidates cache
    def sub(p):
        p.put(block(0.04, 0.04, 0.04).move(0, 0.02, 0), "steel")

    m.place(sub, at=(-0.25, 0.0, 0.0))
    _, _, _, tri7 = m.build_mesh()
    d7 = m.digest()
    assert compiles == 8
    assert len(tri7) > len(tri6) and d7 != d6

    # 8. box() invalidates cache
    m.box((-0.5, -0.1, -0.5), (0.5, 0.5, 0.5))
    m.build_mesh()
    assert compiles == 9

    # 9. slot() updates digest without requiring a geometry recompile
    m.slot("aux_port", base.face("right"))
    d9 = m.digest()
    assert compiles == 9
    assert d9 != d7

    # 10. Direct attribute/list mutations invalidate cache safely
    m.laid = False
    m.build_mesh()
    assert compiles == 10

    m.palette = Palette(overrides="dark")
    d11 = m.digest()
    assert compiles == 11
    assert d11 != d9

    m.statements.pop()
    d12 = m.digest()
    assert compiles == 12
    assert d12 != d11


def test_cli_build_single_compile_per_variant(monkeypatch, tmp_path):
    script = _write_hybrid_script(tmp_path / "hybrid.py", multi_variant=True)
    counts = {"build_mesh": 0, "compile": 0, "laid_mesh": 0, "laid_shells": 0, "subd": 0}

    orig_build = Model.build_mesh
    orig_compile = Model._compile_mesh
    orig_laid_mesh = _lay.Laid.mesh
    orig_shells = _lay.Laid.shells
    orig_to_mesh = QuadCage.to_mesh

    def w_build(self):
        counts["build_mesh"] += 1
        return orig_build(self)

    def w_compile(self):
        counts["compile"] += 1
        return orig_compile(self)

    def w_laid_mesh(self, *args, **kwargs):
        counts["laid_mesh"] += 1
        return orig_laid_mesh(self, *args, **kwargs)

    def w_shells(self, *args, **kwargs):
        # Count only uncached shell compilations
        use_cache = not kwargs.get("without") and kwargs.get("only") is None and kwargs.get("memo") is None
        if not (use_cache and getattr(self, "_shells_cache_key", None) == self._state_key()):
            counts["laid_shells"] += 1
        return orig_shells(self, *args, **kwargs)

    def w_to_mesh(self, *args, **kwargs):
        counts["subd"] += 1
        return orig_to_mesh(self, *args, **kwargs)

    monkeypatch.setattr(Model, "build_mesh", w_build)
    monkeypatch.setattr(Model, "_compile_mesh", w_compile)
    monkeypatch.setattr(_lay.Laid, "mesh", w_laid_mesh)
    monkeypatch.setattr(_lay.Laid, "shells", w_shells)
    monkeypatch.setattr(QuadCage, "to_mesh", w_to_mesh)

    out_single = tmp_path / "v1.glb"
    assert main(["build", str(script), "--variant", "v1", "-o", str(out_single)]) == 0
    assert counts == {"build_mesh": 1, "compile": 1, "laid_mesh": 1, "laid_shells": 1, "subd": 1}

    # Multi-variant --all compiles once per variant
    for k in counts:
        counts[k] = 0
    out_dir = tmp_path / "all_out"
    assert main(["build", str(script), "--all", "-o", str(out_dir)]) == 0
    assert counts == {"build_mesh": 2, "compile": 2, "laid_mesh": 2, "laid_shells": 2, "subd": 2}


def test_render_view_single_compile(monkeypatch, tmp_path):
    script = _write_hybrid_script(tmp_path / "view_hybrid.py")
    counts = {"build_mesh": 0, "compile": 0, "laid_mesh": 0, "laid_shells": 0, "subd": 0}

    orig_build = Model.build_mesh
    orig_compile = Model._compile_mesh
    orig_laid_mesh = _lay.Laid.mesh
    orig_shells = _lay.Laid.shells
    orig_to_mesh = QuadCage.to_mesh

    def w_build(self):
        counts["build_mesh"] += 1
        return orig_build(self)

    def w_compile(self):
        counts["compile"] += 1
        return orig_compile(self)

    def w_laid_mesh(self, *args, **kwargs):
        counts["laid_mesh"] += 1
        return orig_laid_mesh(self, *args, **kwargs)

    def w_shells(self, *args, **kwargs):
        use_cache = not kwargs.get("without") and kwargs.get("only") is None and kwargs.get("memo") is None
        if not (use_cache and getattr(self, "_shells_cache_key", None) == self._state_key()):
            counts["laid_shells"] += 1
        return orig_shells(self, *args, **kwargs)

    def w_to_mesh(self, *args, **kwargs):
        counts["subd"] += 1
        return orig_to_mesh(self, *args, **kwargs)

    def fake_f3d_render(scene_path, out_png, w, h, extra_args, *, bg=render_mod.DEFAULT_BG, grid=False):
        Image.new("RGB", (w, h), (180, 180, 185)).save(out_png)

    monkeypatch.setattr(Model, "build_mesh", w_build)
    monkeypatch.setattr(Model, "_compile_mesh", w_compile)
    monkeypatch.setattr(_lay.Laid, "mesh", w_laid_mesh)
    monkeypatch.setattr(_lay.Laid, "shells", w_shells)
    monkeypatch.setattr(QuadCage, "to_mesh", w_to_mesh)
    monkeypatch.setattr(render_mod, "_f3d_render", fake_f3d_render)

    out_png = tmp_path / "sheet.png"
    res_path, _summary = render_mod.render_view(script, out_path=out_png, themes=True, jobs=1)
    assert res_path.is_file()
    assert counts == {"build_mesh": 1, "compile": 1, "laid_mesh": 1, "laid_shells": 1, "subd": 1}


def test_digest_changes_with_theme_palette_pbr_fields_and_export_mode(tmp_path):
    script = _write_hybrid_script(tmp_path / "pbr_digest.py")

    # Baseline default PBR build
    out_default = tmp_path / "default.glb"
    assert main(["build", str(script), "-o", str(out_default)]) == 0
    d_default = _glb_digest(out_default)

    # Built-in themes change digest
    for theme in ("light", "dark", "industrial", "warm"):
        out_t = tmp_path / f"theme_{theme}.glb"
        assert main(["build", str(script), "--theme", theme, "-o", str(out_t)]) == 0
        assert _glb_digest(out_t) != d_default

    # Hex override on a used role changes digest
    pal_hex = _write_json(tmp_path / "pal_hex.json", {"body": "#224466"})
    out_hex = tmp_path / "hex.glb"
    assert main(["build", str(script), "--palette", str(pal_hex), "-o", str(out_hex)]) == 0
    assert _glb_digest(out_hex) != d_default

    # Every individual PBR field on a used role changes asset.extras.source
    pbr_variants = [
        ("rgb_list", {"body": {"rgb": [12, 34, 56]}}),
        ("metallic", {"body": {"metallic": 0.91}}),
        ("roughness", {"body": {"roughness": 0.13}}),
        ("emissive_on", {"body": {"emissive": True}}),
        ("emissive_off", {"glow": {"emissive": False}}),
        ("emissive_strength", {"glow": {"emissive_strength": 2.75}}),
        ("alpha", {"glass": {"alpha": 0.72}}),
        ("double_sided", {"body": {"double_sided": True}}),
    ]
    seen_digests = {d_default}
    for label, spec in pbr_variants:
        pal_path = _write_json(tmp_path / f"pal_{label}.json", spec)
        out_p = tmp_path / f"{label}.glb"
        assert main(["build", str(script), "--palette", str(pal_path), "-o", str(out_p)]) == 0
        d = _glb_digest(out_p)
        assert d != d_default, f"expected changing {label} to change asset.extras.source"
        assert d not in seen_digests, f"expected distinct digest for {label}"
        seen_digests.add(d)

    # Unused role (even alphabetically before used roles) does not change digest or GLB bytes
    pal_unused = _write_json(
        tmp_path / "pal_unused.json",
        {
            "aaa_unused": {"rgb": "#ff00ff", "metallic": 0.9, "emissive": True, "emissive_strength": 4.0},
            "copper": "#123456",
        },
    )
    out_unused = tmp_path / "unused.glb"
    assert main(["build", str(script), "--palette", str(pal_unused), "-o", str(out_unused)]) == 0
    assert _glb_digest(out_unused) == d_default
    assert out_unused.read_bytes() == out_default.read_bytes()

    # Export mode (--vertex-colors vs default PBR) changes asset.extras.source
    out_vc = tmp_path / "vc.glb"
    assert main(["build", str(script), "--vertex-colors", "-o", str(out_vc)]) == 0
    d_vc = _glb_digest(out_vc)
    assert d_vc != d_default

    # Repeated runs produce identical asset.extras.source and byte-identical .glb
    out_default_2 = tmp_path / "default_2.glb"
    out_vc_2 = tmp_path / "vc_2.glb"
    assert main(["build", str(script), "-o", str(out_default_2)]) == 0
    assert main(["build", str(script), "--vertex-colors", "-o", str(out_vc_2)]) == 0
    assert _glb_digest(out_default_2) == d_default
    assert out_default_2.read_bytes() == out_default.read_bytes()
    assert _glb_digest(out_vc_2) == d_vc
    assert out_vc_2.read_bytes() == out_vc.read_bytes()


def test_digest_determinism_key_order_signed_zero_and_export_modes(tmp_path):
    script = tmp_path / "custom_roles.py"
    script.write_text(
        """from jig import *

def model(p):
    p.put(block(0.20, 0.20, 0.20).move(0, 0.10, 0), "hull")
    p.put(block(0.06, 0.06, 0.06).move(0.15, 0.10, 0), "signal")
""",
        encoding="utf-8",
    )

    pal_a = _write_json(
        tmp_path / "pal_a.json",
        {
            "hull": {"rgb": "#646469", "metallic": 0.0, "roughness": 0.5, "double_sided": False},
            "signal": {"rgb": "#ff8000", "emissive": True, "emissive_strength": 2.0, "alpha": 1.0},
        },
    )
    pal_b = _write_json(
        tmp_path / "pal_b.json",
        {
            "signal": {"alpha": 1, "emissive_strength": 2, "emissive": True, "rgb": [255, 128, 0]},
            "hull": {"double_sided": False, "roughness": 0.50, "metallic": 0, "rgb": [100, 100, 105]},
        },
    )
    out_a = tmp_path / "a.glb"
    out_b = tmp_path / "b.glb"
    assert main(["build", str(script), "--palette", str(pal_a), "-o", str(out_a)]) == 0
    assert main(["build", str(script), "--palette", str(pal_b), "-o", str(out_b)]) == 0
    assert _glb_digest(out_a) == _glb_digest(out_b)
    assert out_a.read_bytes() == out_b.read_bytes()

    # Signed zero (-0.0 vs +0.0) in material floats and geometry arrays
    m_pos = Model()
    m_pos.put(
        block(0.2, 0.2, 0.2),
        Material("mat_a", (10, 20, 30), metallic=0.0, roughness=0.0, emissive_strength=0.0, alpha=1.0),
    )
    m_neg = Model()
    m_neg.put(
        block(0.2, 0.2, 0.2),
        Material("mat_a", (10, 20, 30), metallic=-0.0, roughness=-0.0, emissive_strength=-0.0, alpha=1),
    )
    assert m_pos.digest() == m_neg.digest()

    # Signed zero in vertex/normal arrays passed directly to digest()
    pos, nor, pnt, tri = m_pos.build_mesh()
    pos_neg = pos.copy()
    nor_neg = nor.copy()
    pos_neg[pos_neg == 0.0] = -1e-9
    nor_neg[nor_neg == 0.0] = -1e-9
    assert m_pos.digest(mesh=(pos, nor, pnt, tri)) == m_pos.digest(mesh=(pos_neg, nor_neg, pnt, tri))

    # Future export modes (e.g. hybrid PBR+COLOR_0) are cleanly distinguishable
    d_pbr = m_pos.digest()
    d_vc = m_pos.digest(vertex_colors=True)
    d_hybrid = m_pos.digest(export_mode="pbr+vertex_colors")
    assert m_pos.digest(export_mode="pbr") == d_pbr
    assert m_pos.digest(export_mode="vertex_colors") == d_vc
    assert len({d_pbr, d_vc, d_hybrid}) == 3

    with pytest.raises(ValueError, match="conflicting export_mode"):
        m_pos.digest(vertex_colors=True, export_mode="pbr")

    # In-place palette material update changes digest immediately
    m_pos.palette.register(Material("mat_a", (10, 20, 30), metallic=0.5, roughness=0.0, emissive_strength=0.0, alpha=1.0))
    assert m_pos.digest() != d_pbr
