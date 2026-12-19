# jig3d

Procedural 3D modelling in Python (CSG + Catmull-Clark SubD), built for coding agents. Compiles a single script to deterministic PBR glTF 2.0 (`.glb`) or MuJoCo (`.xml` / `.mujoco.json`), with multi-angle contact sheets rendered via [`f3d`](https://f3d.app).

## Install

Python 3.12+. The package is `jig3d`; the import and CLI are `jig`.

```bash
pip install jig3d              # core (glTF + MJCF / JSON export)
pip install 'jig3d[mujoco]'    # optional: direct MjSpec compilation
```

From source (requires [`uv`](https://docs.astral.sh/uv/)):

```bash
uv sync --extra dev
uv run jig words               # API vocabulary with live signatures
```

`jig view` requires [`f3d`](https://f3d.app) on `PATH`.

## Usage

```bash
jig new my_model.py                              # scaffold
jig view my_model.py -o out/my_model.png         # render contact sheet
jig describe my_model.py                         # faces, slots, warnings
jig cost my_model.py                             # per-line triangle count
jig build my_model.py -o out/my_model.glb        # glTF 2.0 (.glb)
jig build my_model.py --format mjcf --floor      # MuJoCo MJCF (.xml)
jig build my_model.py --format mujoco-json       # analytic primitive spec (.mujoco.json)
```

## Formats

| `--format` | Output | Notes |
| --- | --- | --- |
| `glb` (default) | `.glb` | Multi-material PBR glTF 2.0; `p.pose(..., at=...)` baked into mesh |
| `mjcf` | `.xml` | Analytic boxes/cylinders + convex hulls; `p.pose()` (`hinge`/`slide`) becomes `<joint>`, `--static` bakes |
| `mujoco-json` | `.mujoco.json` | Pure-JSON primitive spec |

`mjcf` and `mujoco-json` need no `mujoco` dependency. From Python: `jig.export_mujoco(m)` returns a `MujocoAsset`, and `jig.to_mjspec(asset)` compiles to an `MjSpec` when `jig3d[mujoco]` is installed.

## Examples

Renders from [`examples/`](examples):

[`eva_helmet.py`](examples/eva_helmet.py): SubD shell and visor, hard-surface comms pod and headlamp

![eva_helmet](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/eva_helmet.png)

[`inline_valve.py`](examples/inline_valve.py): one script, three pipe sizes (lathe, sweep, bolted flanges, handwheel)

![inline_valve](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/inline_valve.png)

[`wall_intercom.py`](examples/wall_intercom.py): recessed panel, screen, speaker grille, keys

![wall_intercom](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/wall_intercom.png)

[`workshop_cabinet.py`](examples/workshop_cabinet.py): tubular legs, carved carcass, chamfered top, hinged door, sliding drawer

glTF (`.glb` via `jig view`):

![workshop_cabinet glb](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/workshop_cabinet.png)

MuJoCo (`.xml` via `jig.export_mujoco()`, closed vs open):

![workshop_cabinet mujoco](https://raw.githubusercontent.com/leshy/jig3d/main/docs/img/workshop_cabinet_mujoco.png)

## Docs

- [SURFACE.md](SURFACE.md): vocabulary reference
- [AGENTS.md](AGENTS.md): modelling workflow for agents
- [.claude/skills/jig/SKILL.md](.claude/skills/jig/SKILL.md): drop-in agent skill

## License

[GPL-3.0-or-later](LICENSE). Models you create with jig are yours.
