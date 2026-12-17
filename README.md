# jig3d

Procedural 3D modelling in short Python scripts, built for AI agents. Hard-surface CSG and Catmull-Clark SubD in one backend-neutral API, compiled to deterministic multi-material PBR **glTF 2.0 (`.glb`)** or **MuJoCo MJCF (`.xml`) / analytic primitives (`.mujoco.json`)**, with multi-angle contact sheets rendered in seconds. No Blender, no GUI.

- **CAD + SubD**: `extrude`, `loft`, `lathe`, `sweep`, `.chamfer`, `p.cut`, `p.inset`, `p.slots` alongside creased `QuadCage` sculpting.
- **Semantic placement**: `bezel.on(shell.face("front"))`, `with p.mirror("x")`, no hand-computed offsets.
- **Diagnostics**: per-line triangle cost, floating/overhanging part and flush-overlap warnings.
- **Fast feedback**: `jig view` renders 3/4, orthographic and hero views in 2–5 s.

## Install

`pip install jig3d` (or `uv add jig3d`, optionally `pip install 'jig3d[mujoco]'` for direct `MjSpec` compilation). Rendering needs [`f3d`](https://f3d.app).

From source: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and [`f3d`](https://f3d.app) for rendering.

```bash
uv sync --extra dev
uv run jig words        # vocabulary with live signatures
```

The package is `jig3d`; the import and CLI are `jig`.

## Usage

```bash
uv run jig new my_model.py                              # scaffold
uv run jig view my_model.py -o out/my_model.png         # render contact sheet
uv run jig describe my_model.py                         # faces, slots, warnings
uv run jig cost my_model.py                             # per-line triangle cost
uv run jig build my_model.py -o out/my_model.glb        # final .glb
uv run jig build my_model.py --format mjcf --floor      # MuJoCo MJCF .xml (analytic boxes/cyls + convex hulls)
uv run jig build my_model.py --format mujoco-json       # pure-JSON primitive spec (no mujoco dep)
```

See [`examples/`](examples) for complete models. Each image below is the `jig view` contact sheet for one example.

[`eva_helmet.py`](examples/eva_helmet.py): creased SubD shell and visor, hard-surface comms pod and headlamp

![eva_helmet](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/eva_helmet.png)

[`inline_valve.py`](examples/inline_valve.py): one script, three pipe sizes; lathe, sweep, bolted flanges, handwheel

![inline_valve](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/inline_valve.png)

[`wall_intercom.py`](examples/wall_intercom.py): hard-surface panel, screen, speaker grille, keys

![wall_intercom](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/wall_intercom.png)

[`workshop_cabinet.py`](examples/workshop_cabinet.py): backend-agnostic cabinet with tubular legs, hollow `p.cut()` carcass, chamfered worktop, named `p.slot()` frames, and `with p.pose(...)` hinged door + sliding drawer — shown below compiled directly to MuJoCo MJCF (`workshop_cabinet` closed vs `workshop_cabinet_open` variant)

![workshop_cabinet_mujoco](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/workshop_cabinet_mujoco.png)

## MuJoCo & Analytic-Primitive Export

Every `jig` script is backend-agnostic — the same `def model(p):` exports to **glTF `.glb`** (`--format glb`), **MuJoCo MJCF `.xml`** (`--format mjcf`), or **pure JSON** (`--format mujoco-json`) with zero hard `mujoco` dependency:

- **Pre-triangulation primitive extraction:** reads convex half-space parts directly, subtracts `p.cut()` cavities in half-space form, recognizes exact analytic `MujocoBox` and `MujocoCylinder` primitives, and emits exact per-part `MujocoHull` convex vertex clouds (or tight oriented boxes via `--box-fallback`).
- **Articulation & posed states:** `with p.pose("door", hinge=..., turn=(0, -105), at=...)` and `slide=...` export live `<joint type="hinge|slide">` DOFs with `at` setting the joint's initial `ref` pose (so closed/open `VARIANTS` work identically in `.glb` and MuJoCo). Pass `--static` (or `articulated=False`) to bake any posed state as 0-DOF static geometry for fast large-scale scenes.
- **Python API:** `asset = jig.export_mujoco(m, name="cabinet")` returns a deterministic `MujocoAsset` (`asset.to_mjcf()`, `asset.to_json()`, `jig.to_mjspec(asset)` with optional `pip install 'jig3d[mujoco]'`).

## Docs

- [SURFACE.md](SURFACE.md): vocabulary reference
- [AGENTS.md](AGENTS.md): modelling workflow for agents
- [.claude/skills/jig/SKILL.md](.claude/skills/jig/SKILL.md): drop-in agent skill

## License

[GPL-3.0-or-later](LICENSE). Models you create with jig are yours.
