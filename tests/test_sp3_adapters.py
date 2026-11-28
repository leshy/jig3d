"""Downstream smoke tests exercising SP3's live jig3d adapters against this worktree.

These tests automatically skip when an SP3 checkout is unavailable (default:
``/data/coding/sp3``, override via ``JIG3D_SP3_ROOT``), keeping ``jig3d`` standalone-
portable while catching breaking API, palette, geometry, and GLB serialization
regressions before changes land on ``jig3d`` master.

All SP3 code executes in isolated subprocesses with ``SP3_JIG3D`` bound to this
candidate ``jig3d`` checkout, ``PYTHONDONTWRITEBYTECODE=1``, and ``cwd`` set to
``tmp_path`` so ``/data/coding/sp3`` is never modified.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SP3_ROOT = Path("/data/coding/sp3")
SP3_ROOT_ENV = "JIG3D_SP3_ROOT"


def _resolve_sp3_root(env: dict[str, str] | None = None) -> Path | None:
    """Return the SP3 checkout root when present, or ``None`` if absent/disabled."""
    environ = os.environ if env is None else env
    raw = environ.get(SP3_ROOT_ENV)
    if raw is not None:
        raw = raw.strip()
        if not raw:
            return None
        candidate = Path(raw)
    else:
        candidate = DEFAULT_SP3_ROOT
    if (candidate / "tools" / "sp3_palette.py").is_file():
        return candidate.resolve()
    return None


def _require_sp3_root(env: dict[str, str] | None = None) -> Path:
    """Return the resolved SP3 root or skip cleanly when SP3 is unavailable."""
    root = _resolve_sp3_root(env)
    if root is None:
        target = (os.environ if env is None else env).get(SP3_ROOT_ENV, str(DEFAULT_SP3_ROOT))
        pytest.skip(f"SP3 checkout not available at {target!r} (set {SP3_ROOT_ENV} or skip standalone)")
    return root


def _isolated_sp3_env(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Build a read-only subprocess environment binding SP3 to ``repo_root``."""
    env = dict(os.environ)
    env["SP3_JIG3D"] = str(repo_root.resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def test_resolve_sp3_root_handles_missing_and_env_override(tmp_path):
    assert _resolve_sp3_root({SP3_ROOT_ENV: ""}) is None
    assert _resolve_sp3_root({SP3_ROOT_ENV: str(tmp_path / "does_not_exist")}) is None

    empty_dir = tmp_path / "empty_sp3"
    empty_dir.mkdir()
    assert _resolve_sp3_root({SP3_ROOT_ENV: str(empty_dir)}) is None

    fake_sp3 = tmp_path / "fake_sp3"
    (fake_sp3 / "tools").mkdir(parents=True)
    (fake_sp3 / "tools" / "sp3_palette.py").write_text("# stub\n", encoding="utf-8")
    assert _resolve_sp3_root({SP3_ROOT_ENV: str(fake_sp3)}) == fake_sp3.resolve()


def test_require_sp3_root_skips_when_absent(tmp_path):
    with pytest.raises(pytest.skip.Exception):
        _require_sp3_root({SP3_ROOT_ENV: str(tmp_path / "missing_sp3")})


_SP3_SMOKE_HARNESS = textwrap.dedent(
    """
    import importlib
    from pathlib import Path
    import sys

    sp3_root = Path(sys.argv[1]).resolve()
    jig_root = Path(sys.argv[2]).resolve()
    work_dir = Path(sys.argv[3]).resolve()
    tools_dir = sp3_root / "tools"
    expected_jig_pkg = (jig_root / "src" / "jig").resolve()

    # Bind SP3's tools directory first and import pin before numpy, mirroring SP3 tools.
    sys.path.insert(0, str(tools_dir))
    import paths
    import pin  # noqa: F401
    import sp3_palette

    assert Path(paths.JIG3D).resolve() == jig_root, (
        f"paths.JIG3D={paths.JIG3D!r} did not resolve to candidate {jig_root}"
    )
    ensured_src = sp3_palette.ensure_jig()
    assert ensured_src is not None and Path(ensured_src).resolve() == (jig_root / "src").resolve(), (
        f"ensure_jig() returned {ensured_src!r}, expected {jig_root / 'src'}"
    )

    import jig
    from jig.glb import read_glb_parts

    jig_file = Path(jig.__file__).resolve()
    assert jig_file.is_relative_to(expected_jig_pkg), (
        f"SP3 imported jig from {jig_file}, outside candidate worktree {expected_jig_pkg}"
    )

    def assert_valid_glb(data: bytes, label: str, *, expect_color0: bool = False, expect_pbr: bool = False) -> int:
        assert isinstance(data, (bytes, bytearray)) and len(data) > 256, f"{label}: invalid GLB size {len(data)}"
        assert data[:4] == b"glTF", f"{label}: missing glTF magic"
        doc, blob = read_glb_parts(bytes(data))
        assert doc["asset"]["version"] == "2.0", f"{label}: bad glTF version"
        assert len(blob) > 0, f"{label}: empty BIN chunk"
        meshes = doc.get("meshes", [])
        assert meshes, f"{label}: no meshes in GLB"
        tris = 0
        for mesh in meshes:
            prims = mesh.get("primitives", [])
            assert prims, f"{label}: mesh has no primitives"
            for prim in prims:
                attrs = prim["attributes"]
                assert "POSITION" in attrs and "NORMAL" in attrs, f"{label}: missing POSITION/NORMAL"
                pos_acc = doc["accessors"][attrs["POSITION"]]
                nor_acc = doc["accessors"][attrs["NORMAL"]]
                assert pos_acc["count"] > 0 and nor_acc["count"] == pos_acc["count"], f"{label}: bad vertex counts"
                if expect_color0:
                    assert "COLOR_0" in attrs, f"{label}: missing COLOR_0"
                    col_acc = doc["accessors"][attrs["COLOR_0"]]
                    assert col_acc["count"] == pos_acc["count"], f"{label}: COLOR_0 count mismatch"
                idx_acc = doc["accessors"][prim["indices"]]
                assert idx_acc["count"] > 0 and idx_acc["count"] % 3 == 0, f"{label}: bad index count"
                tris += idx_acc["count"] // 3
        if expect_pbr:
            assert doc.get("materials"), f"{label}: expected PBR materials"
        assert tris > 0, f"{label}: zero triangles"
        return tris

    # 1. Verify SP3 palette JSON sync + jig.Palette integration.
    sp3_palette.check()

    # 2. Import all live SP3 jig3d adapter modules (excluding dogmesh, which needs scipy via uv script).
    adapter_modules = [
        "piecekit",
        "piecekit._mesh",
        "piecekit._lay",
        "piecekit._features",
        "piecekit._places",
        "piecekit.solid",
        "piecekit.shape",
        "piecekit.words",
        "lowpoly",
        "boxy",
        "shapevox",
        "collar",
        "reactors",
        "turreteye",
        "cockpit_consoles",
        "hull_parts",
        "hull_parts.common",
        "stations",
        "stations.common",
        "stations.dock_bay",
        "stations.designs",
    ]
    for mod_name in adapter_modules:
        importlib.import_module(mod_name)

    # Confirm candidate binding still holds after all adapter imports.
    assert Path(sys.modules["jig"].__file__).resolve().is_relative_to(expected_jig_pkg)

    # 3. Run SP3's fast built-in adapter self-checks (no writes to SP3, no pinned-numpy gate).
    import boxy
    import piecekit._lay as pk_lay
    import piecekit._places as pk_places
    import piecekit.shape as pk_shape
    import piecekit.words as pk_words

    pk_lay.check()
    pk_places.check()
    pk_shape.check()
    pk_words.check()
    boxy.check()

    # 4. piecekit.solid + lowpoly + piecekit._mesh deterministic COLOR_0 GLB roundtrip in work_dir.
    import lowpoly
    import piecekit._mesh as pk_mesh

    pk_solid = importlib.import_module("piecekit.solid")

    def build_piecekit_glb(out_name: str) -> bytes:
        s = pk_solid.Solid(0, 0.5, 0, 0.5, 0, 0.5)
        s.put(pk_solid.box(0.0625, 0.4375, 0.0, 0.375, 0.0625, 0.4375), "hull")
        s.put(pk_solid.cyl("y", 0.25, 0.25, 0.08, 0.375, 0.46875), "trim")
        pos, nor, pnt, tri = s.mesh()
        out_path = work_dir / out_name
        pk_mesh.glb(str(out_path), pos, nor, pnt, tri, made_from="smoke")
        return out_path.read_bytes()

    pk_b1 = build_piecekit_glb("piecekit_1.glb")
    pk_b2 = build_piecekit_glb("piecekit_2.glb")
    assert pk_b1 == pk_b2, "piecekit._mesh GLB export not deterministic"
    assert_valid_glb(pk_b1, "piecekit._mesh", expect_color0=True)

    lp = lowpoly.Mesh((0, 0, 0), (0.5, 0.5, 0.25))
    lp.put(lowpoly.bevelled(0, 0.5, 0, 0.5, 0, 0.25, 0.02, ["+x+y", "-x+y", "+x-y", "-x-y"]), "hull")
    lp_pos, lp_nor, lp_pnt, lp_tri = lp.mesh()
    assert len(lp_tri) > 0 and len(lp_pos) == len(lp_nor) == len(lp_pnt)

    # 5. shapevox: direct jig.Model voxelization (laid and welded) + determinism.
    import numpy as np
    import shapevox

    def build_vox(laid: bool):
        jm = jig.Model(laid=laid, palette=sp3_palette.load_sp3_palette())
        jm.box((0, 0, 0), (0.5, 0.5, 0.5))
        jm.put(jig.box(0, 0.5, 0, 0.5, 0, 0.25), "hull")
        outer = jm.put(jig.box(0, 0.5, 0, 0.5, 0.1875, 0.5), "trim")
        jm.cut(jig.box(0.125, 0.375, 0.125, 0.375, 0.125, 0.6), of=outer)
        return shapevox.voxels(jm).g

    g_laid_1, g_laid_2 = build_vox(True), build_vox(True)
    g_weld = build_vox(False)
    assert g_laid_1.shape == (16, 16, 16) and int((g_laid_1 > 0).sum()) > 0
    assert np.array_equal(g_laid_1, g_laid_2), "shapevox laid=True voxelization not deterministic"
    assert np.array_equal(g_laid_1, g_weld), "shapevox laid=False disagreed with laid=True"

    # 6. turreteye: deterministic vertex-colored GLB build.
    import turreteye

    eye1, t1 = turreteye.build_eye((-0.18, 0.86), 0.06, 0.22, 0.28, (34, 36, 40), (255, 36, 24), name="smoke_eye")
    eye2, t2 = turreteye.build_eye((-0.18, 0.86), 0.06, 0.22, 0.28, (34, 36, 40), (255, 36, 24), name="smoke_eye")
    assert eye1 == eye2 and t1 == t2 and t1 > 0, "turreteye build not deterministic"
    assert_valid_glb(eye1, "turreteye", expect_color0=True)

    # 7. cockpit_consoles: build + deterministic COLOR_0 GLB pack.
    import cockpit_consoles

    cc_model = cockpit_consoles._build_console(w=1.1, helm=False)
    cc_mesh = cc_model.build_mesh()
    cc_dig = cc_model.digest(mesh=cc_mesh, vertex_colors=True)
    cc1 = jig.pack_glb(*cc_mesh, cc_model.palette, name="Console_Desk_0", digest=cc_dig, vertex_colors=True)
    cc2 = jig.pack_glb(*cc_mesh, cc_model.palette, name="Console_Desk_0", digest=cc_dig, vertex_colors=True)
    assert cc1 == cc2, "cockpit_consoles GLB packing not deterministic"
    assert_valid_glb(cc1, "cockpit_consoles", expect_color0=True)

    # 8. hull_parts: discover all specs (imports all modules) + deterministic PBR+COLOR_0 build.
    import hull_parts

    hp_specs = hull_parts.discover_specs()
    assert len(hp_specs) >= 1, "hull_parts.discover_specs() returned no specs"
    hp1 = hp_specs[0]["build"]()
    hp2 = hp_specs[0]["build"]()
    hp_b1 = hp1.build_glb_bytes()
    hp_b2 = hp2.build_glb_bytes()
    assert hp_b1 == hp_b2, f"hull_parts {hp1.name} build not deterministic"
    assert hp1.tri_count() > 0 and hp1.signed_volume() > 0.0
    assert_valid_glb(hp_b1, f"hull_parts/{hp1.name}", expect_color0=True, expect_pbr=True)

    # 9. stations: discover all design modules + deterministic universal dock bay PBR GLB.
    import stations.designs as st_designs
    import stations.dock_bay as dock_bay

    st_specs = st_designs.discover_specs()
    assert len(st_specs) >= 1, "stations.designs.discover_specs() returned no specs"
    db1 = dock_bay.build_dock_bay()
    db2 = dock_bay.build_dock_bay()
    db_b1 = db1.build_glb_bytes()
    db_b2 = db2.build_glb_bytes()
    assert db_b1 == db_b2, "stations.dock_bay build not deterministic"
    assert db1.tri_count() > 0
    assert_valid_glb(db_b1, "stations/universal_dock_bay", expect_pbr=True)

    # 10. collar: palette + gangway jig.Model build + deterministic COLOR_0 GLB.
    import collar

    col_pal = collar.collar_palette()
    assert "hull" in col_pal and "glass" in col_pal
    gm = collar.gangway_mesh()
    gm_mesh = gm.build_mesh()
    gm_dig = gm.digest(mesh=gm_mesh, vertex_colors=True)
    col_b1 = jig.pack_glb(*gm_mesh, gm.palette, name="gangway", digest=gm_dig, vertex_colors=True)
    col_b2 = jig.pack_glb(*gm_mesh, gm.palette, name="gangway", digest=gm_dig, vertex_colors=True)
    assert col_b1 == col_b2, "collar.gangway_mesh GLB packing not deterministic"
    assert_valid_glb(col_b1, "collar/gangway", expect_color0=True)

    # 11. reactors: palette + first registered small design build + deterministic COLOR_0 GLB.
    import reactors

    r_pal = reactors.reactor_palette()
    assert "hull" in r_pal and "glass" in r_pal
    assert reactors.DESIGNS, "reactors.DESIGNS is empty"
    r_name, r_builder = next(iter(reactors.DESIGNS.items()))
    rm = r_builder("small")
    rm_mesh = rm.build_mesh()
    r_dig = rm.digest(mesh=rm_mesh, vertex_colors=True)
    r_b1 = jig.pack_glb(*rm_mesh, rm.palette, name=f"{r_name}_small", digest=r_dig, vertex_colors=True)
    r_b2 = jig.pack_glb(*rm_mesh, rm.palette, name=f"{r_name}_small", digest=r_dig, vertex_colors=True)
    assert r_b1 == r_b2, f"reactors/{r_name}/small GLB packing not deterministic"
    assert_valid_glb(r_b1, f"reactors/{r_name}/small", expect_color0=True)

    print("sp3_adapters_smoke: ok")
    """
)


def test_sp3_adapter_imports_and_smoke_builds(tmp_path):
    """Exercise all live SP3 jig3d adapters against this candidate jig3d worktree."""
    sp3_root = _require_sp3_root()
    proc = subprocess.run(
        [sys.executable, "-c", _SP3_SMOKE_HARNESS, str(sp3_root), str(REPO_ROOT), str(tmp_path)],
        cwd=str(tmp_path),
        env=_isolated_sp3_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"SP3 adapter smoke harness failed (rc={proc.returncode})\n"
        f"--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}"
    )
    assert "sp3_adapters_smoke: ok" in proc.stdout


@pytest.mark.parametrize("script_name", ["dogmesh.py", "shapevox.py"])
def test_sp3_uv_script_self_checks(script_name, tmp_path):
    """Run SP3's fast PEP-723 uv script self-checks (dogmesh + shapevox) bound to this worktree.

    ``dogmesh.py`` imports ``dogvox`` (which requires ``scipy``) and ``shapevox.py check``
    exercises SP3's pinned-numpy ``.npz`` save path, so both run in their own offline uv
    script environment while strictly binding ``SP3_JIG3D`` to this candidate worktree.
    """
    sp3_root = _require_sp3_root()
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        pytest.skip("uv binary not available for SP3 PEP-723 script self-checks")

    script_path = sp3_root / "tools" / script_name
    if not script_path.is_file():
        pytest.skip(f"SP3 script not present: {script_path}")

    proc = subprocess.run(
        [uv_bin, "run", "--offline", "--script", str(script_path), "check"],
        cwd=str(tmp_path),
        env=_isolated_sp3_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        # Only skip when uv cannot materialize the offline script env before Python runs;
        # never swallow Python tracebacks or assertion errors.
        stderr = proc.stderr
        if "Traceback" not in stderr and any(
            marker in stderr.lower() for marker in ("no solution found", "offline", "not cached", "failed to fetch")
        ):
            pytest.skip(f"uv offline cache missing dependencies for {script_name}: {stderr.strip()}")
        pytest.fail(
            f"SP3 {script_name} check failed (rc={proc.returncode})\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
