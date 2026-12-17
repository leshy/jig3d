# `jig` Surface Reference

A 10-minute reference to every modelling word in `jig`. Run `jig words [FILTER]` at any time to see live signatures and measured triangle counts, and `jig materials` for built-in PBR materials.

**Conventions:** metres, right-handed (`+X` right, `+Y` up, `+Z` front). Outlines are centred on `(0, 0)`; a solid's seat sits on `z = 0` and extrudes toward `+z`.

**One argument order:** what, how big (`across, up, out`), how many `sides`; then finish (`.chamfer`, `.corner`); then placement (`.move`, `.turn`, `.mirror`, `.on`, `.into`); material only at `p.put` / `p.sculpt`.

---

## 1. Hard-Surface Outlines & Solids

```python
from jig import *

# 2D outlines (u across, v up)
rect(w, h, cut=0)                 # cut: scalar, (top, bottom), or (tl, tr, br, bl)
ngon(sides, r, flat="+y")         # r from centre to flat
poly(points)                      # any simple polygon, concave allowed
stripes(region, pitch=0.02, turn=45.0)  # diagonal band outlines for p.mark()
  .inset(d)  .at(u, v)  .band(w)  # inset edges, translate, or make a frame strip

# 3D solid makers (all return Solid)
block(w, h, d)                    # centred w x h box from z=0 to z=d
box(x0, x1, y0, y1, z0, z1)       # axis-aligned box by explicit world bounds
extrude(outline, depth, draft=0, along="z", center=False)
body(front, side=None, top=None, depth=None, draft=0)  # intersect 2-3 orthographic views
loft((z0, out0), (z1, out1), ...) # matching corner counts, rising z
lathe([(along, r), ...], sides, flat="+y")             # revolve around z; r=0 closes cone
sweep(section, path, closed=False, up=None)            # mitred, twist-free sweep
ring(r, section, sides)           # closed torus/collar around z
bolt(across, proud=None, sides=6) # hex/square fastener head
hull(points)                      # deterministic 3D convex hull (scales to 100-500+ points; deduplicates coplanar planes)
hull_parts(points)                # low-level convex hull returning [[(n, d, strict, smooth), ...]]

# Finishing & transforms (return Solid)
.chamfer(b, where="shown")        # b scalar or (a, b) for "face1&face2"; "shown" skips seat
.corner(d, "front&top&right")     # flat 3-face corner cut
.move(x, y, z)  .turn(axis, deg, about=(0,0,0))  .mirror(axis)
.on(place, sink=0, lift=0)        # stand seat on Face, Frame, or list of places
.into(place, lift=0)              # orient cutter into a Face/Frame
a & b   /   a | b                 # convex intersection / union
```

## 2. Semantic Face Picking & Places

Never hardcode coordinates when you can ask a drawn `Part` for its faces:

```python
part.face("front", flat=False)             # one face (or largest if >=2x next); errors with full list otherwise
part.faces("right", by="y", flat=False, islands=False)  # sorted along axis; islands=True splits coplanar islands
# Words: front, back, top, bottom, right, left, out, seat, upright (join with "&", e.g. "top&out")

face.at(u=0, v=0, turn=0)                  # shifted frame on face (u right, v up; on level face v=-z)
face.lift(d)                               # shift along normal
face.grid(nu, nv=1, pitch=..., margin=0)   # list of nu*nv frames
face.corners(inset=0)                      # 4 corner frames (bl, br, tr, tl)
face.around(n, r=0, start=0)               # n frames around a circle, facing outward

frame(at=(0,0,0), z="+z", x=None)          # explicit local frame
floor(x=0, z=0)                            # y=0 frame with +z pointing straight up (+Y)
around(n, start=0)                         # n rotated frames around active frame's z
```

## 3. Model Statements (`p`)

```python
def model(p):
    p.budget(2000)                         # optional triangle budget check
    p.box(lo, hi)                          # pin CSG bounding box to lo..hi (sets p.pinned)
    part = p.put(solid, "body2")           # draw laid solid (or QuadCage!)
    p.cut(cutter, role=None, mouth=0, of=None)  # boolean cut; mouth bevels rim; of=Part scopes cut
    floor = p.inset(face, margin_or_outline, depth, role=None, mouth=0)  # negative depth raises panel
    p.slots(face, region, n, depth, role="trim", mouth=0, along="u", bar_role=None)
    p.mark(face, outlines, "hazard")       # 0.3 mm proud surface patch
    p.paint(faces, "accent")               # repaint faces in-place (0 extra triangles)
    p.slot("screen", face, size=None, extras=None)  # exports `slot:screen` empty node in .glb

    with p.on(place): ...                  # transform all statements inside into `place`
    with p.mirror("x"): ...                # mirror all statements inside across active frame axis
    with p.pose("door", hinge=(a, b), turn=(0, 90), at=0.5): ...  # hinge or slide=(dx,dy,dz)
    p.place(sub_fn, at=(0,0,0), turn=0, **knobs)  # reuse another model function
```

## 4. Organic & Curved SubD (`QuadCage`)

Use `QuadCage` for compound curves, aerospace shells, helmets, cushions, fairings, and organic forms — and mix freely with hard-surface `Solid`s in the same `model(p)`:

```python
cage = (
    QuadCage.ellipsoid(rx, ry, rz, center=(0,0,0), nu=12, nv=8)
    # Also: QuadCage.box_grid(center, size, segs=(2,2,2))
    #       QuadCage.loft_grid(rows_R_C_3, closed_u=True, cap_start=False, cap_end=False)
    #       QuadCage.uv_patch(grid_R_C_3)
    .sculpt(lambda pt: ...)                # per-vertex or vectorized deformer
    .mirror_x()                            # mirror +X across X=0, welding seam
    .tag(lambda c: c[2] > 0.08, "visor")   # tag faces by centroid / (c, tag) / (c, verts, tag)
    .crease("visor")                       # sharp edges: "all", "boundary", "tag_boundary", tag, or fn
    .subdivide(steps=1, pin_corners=False) # deterministic creased Catmull-Clark subdivision
    .drop("visor")                         # or .keep("visor")
    .thicken(0.012, inner_material="trim", rim_material="body2", bevel=0.004)
)
p.sculpt(cage, "panel")                    # or callable material: lambda c, tag: "accent" if ... else "panel"
p.sculpt(cage, "panel", smooth=True)       # smooth vertex normals (default False = crisp flat-shaded facets)

# Conform a curved patch onto any target QuadCage, Solid, or triangle array:
fitted = project_cage(target, patch, offset=0.002, relief_fn=lambda pt: ...)
```

## 5. Materials, Palettes & Script Knobs

Paint with any built-in PBR material (`body`, `body2`, `panel`, `panel2`, `trim`, `ink`, `slate`, `accent`, `hazard`, `steel`, `iron`, `aluminum`, `chrome`, `copper`, `brass`, `plastic`, `rubber`, `ceramic`, `wood`, `leather`, `cloth`, `foliage`, `glass`, `visor`, `screen`, `lamp`, `glow`, `led_red`, `led_amber`, `led_green`, `led_blue`), a hex string `"#d4552a"`, an RGB tuple `(210, 85, 42)`, or `Material("my_mat", (210, 85, 42), metallic=0.6, roughness=0.3, emissive=False, alpha=1.0)`.

Optional module-level constants in a `.py` script:
- `VARIANTS = {"name_a": dict(...), "name_b": dict(...)}` — multi-variant export (`jig build --all`)
- `LAID = True` (default `True`; set `False` for welded CSG)
- `MATERIALS = {"custom": Material(...)}` — register custom named PBR materials
- `PALETTE = "dark"` or `PALETTE = {"body": "#d0d4d8", "signal": {"rgb": "#ff0027", "emissive": True, "emissive_strength": 2.0}}` (or pass `--theme` / `--palette` with a built-in theme `light|dark|industrial|warm` or a JSON palette file on CLI, and `--themes` / `--palettes` in `jig view` to compare) — override built-in roles or define custom PBR roles without editing geometry. JSON palette entries accept either `"#rrggbb"` strings or objects with `{rgb, metallic, roughness, emissive, emissive_strength, alpha, double_sided}` (`rgb` accepts `"#rrggbb"` or `[r, g, b]`; partial objects on built-in roles preserve unspecified fields; new custom roles require `rgb` and use `Material` defaults for omitted fields).
- `EYE = 1.7` / `CLOSE = [(x, y, z), (x, y, z)]` — customize `jig view` cameras

`jig build` export modes (mutually exclusive):
- Default: one primitive per material with full glTF 2.0 PBR materials (`baseColorFactor`, `metallicFactor`, `roughnessFactor`, `alphaMode`, `doubleSided`, `emissiveFactor`, `KHR_materials_emissive_strength`) and no `COLOR_0`.
- `--vertex-colors`: single primitive with normalized `u8` VEC4 sRGB `COLOR_0` (`[r, g, b, 255]`) and no glTF `materials`.
- `--pbr-vertex-colors`: multi-material PBR primitives that also carry normalized `u8` VEC4 sRGB `COLOR_0` (`[r, g, b, 255]`) on every primitive, with `baseColorFactor` set to `[1.0, 1.0, 1.0, alpha]` so `baseColorFactor * COLOR_0` avoids double-darkening while preserving material names, metallic/roughness, glass alpha blend, and emissive metadata.

---

## 6. Python Library API

All library entry points are exported directly from top-level `jig` (`jig.__all__`) — external callers should never import private `jig._*` modules.

```python
import jig
from jig import (
    Model,
    PlacedPut,
    Part,
    Material,
    Palette,
    BUILTIN_MATERIALS,
    THEMES,
    load_palette_overrides,
    run_script,
    load_script,
    script_variants,
    pack_glb,
    write_glb,
    read_glb_parts,
    extract_slots,
    bounds_of_gltf,
    contains,
    bounds,
    clip_shape,
    mesh_solid,
    mesh,
    digest,
    Mesh,
    Laid,
    Features,
    painted,
    repaint,
    axes,
    hull,
    hull_parts,
)
```

### `Model` & Inspection

- `m = Model(laid=True, palette=None, overrides=None)` — construct a builder directly in Python (`overrides` accepts a theme name, dict, or JSON file path).
- `m.palette: Palette` — mutable material table (`id_of`, `resolve`, `material_of`, `name_of`, `rgb_table()`, `items()`; index `0` is reserved for empty/cut, valid IDs start at `1`).
- `m.box(lo, hi)` — pin the CSG bounding box to `(tuple(lo), tuple(hi))` (sets `m.pinned` and invalidates the compiled mesh cache). The CSG mesher pads the pinned box by `Mesh.PROUD` (`0.1` m) so proud detail renders intact, while external voxelizers read `m.pinned` directly as the unpadded lattice bounds.
- `m.pinned: tuple[tuple[float, ...], tuple[float, ...]] | None` — `None` until `m.box(lo, hi)` is called, after which it stores `(tuple(lo), tuple(hi))`. When `None`, `Model` auto-measures CSG bounds from drawn statements via `bounds(...)`.
- `m.statements: list[tuple]` — ordered world-space half-space statements `(kind, parts, paint, options, line)`:
  - `kind: str` — `"put"` for `put` / `detail` / `cut` / `mark`
  - `parts: list[list[tuple]]` — convex half-space polyhedra, each a list of `(unit_normal, offset, strict, smooth)` planes (`n @ p <= d` inside)
  - `paint` — material spec (`str`, `(r, g, b)`, or `Material`) or `None` for a boolean cut
  - `options: dict` — keys include `"poses"` (`tuple[str, ...]`), `"part"` (`Part` handle or internal placed-copy sentinel), optional `"of"` (target `Part` tuple for scoped cuts), and optional `"mark": True`
  - `line: tuple[str, int]` — `(filename, lineno)` provenance
- `m.resolved_puts() -> list[PlacedPut]` — public helper for voxelizers and inspection tools: resolves every entry in `m.statements` into a frozen `PlacedPut(index, parts, material, material_id, material_name, cut_of, mark, poses, line)` with scoped `p.cut(..., of=...)` targets mapped to `frozenset[int]` indices into the returned list. Each `PlacedPut` carries `material_name` (and `material_id`) and exposes `.contains(points, tol=1e-9)`.
- `m.named: list[tuple]` — declared attachment slots `(name, at_xyz, normal_xyz, (w, h))` (or 5-tuple `(..., extras_dict)` when custom `extras` are provided). Also inspectable from CLI via `jig slots <file.py|file.glb> [--json]`.
- `m.build_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]` — compiles CSG solids (including `p.paint(...)` and `p.cut(..., role=...)` repaints) and `QuadCage` sculpts (cached across repeated calls until mutated) and returns fresh copies:
  - `pos`: `(V, 3)` `float32` vertex positions (metres)
  - `nor`: `(V, 3)` `float32` unit vertex normals
  - `mat_ids`: `(V,)` `uint16` palette material IDs (`>= 1`)
  - `tri`: `(T, 3)` `uint32` outward-wound triangle indices
- **Mapping `build_mesh()` `mat_ids` back to role names & `Material`s** (without touching private `_csg_mesh_obj()`):
  ```python
  pos, nor, mat_ids, tri = m.build_mesh()
  tri_mids = mat_ids[tri[:, 0]]  # per-triangle uint16 palette IDs (includes p.paint / p.cut(role=...) repaints)
  id_to_role = {int(mid): m.palette.name_of(int(mid)) for mid in np.unique(tri_mids)}
  id_to_mat = {int(mid): m.palette.material_of(int(mid)) for mid in np.unique(tri_mids)}
  # Matches PlacedPut.material_name / PlacedPut.material_id from m.resolved_puts()
  ```
- `m.digest(mesh=None, *, vertex_colors=False, pbr_vertex_colors=False, export_mode=None) -> str` — deterministic 16-hex-char SHA-1 content hash covering compiled geometry, resolved used materials, slots, and export mode.

### Half-Space Point Inclusion (`contains`)

- `jig.contains(parts, points, *, tol=1e-9) -> np.ndarray` (also `jig.solid.contains(...)`, plus convenience methods `Shape.contains(points, tol=1e-9)`, `Solid.contains(points, tol=1e-9)`, and `PlacedPut.contains(points, tol=1e-9)`):
  - Accepts `parts` as a raw `list[list[Plane]]` (e.g. `hull_parts(...)`, `m.statements[i][1]`) or any object exposing `.parts` (`Shape`, `Solid`, `PlacedPut`).
  - Accepts `points` as array-like of shape `(..., 3)` (single point `(3,)`, point cloud `(N, 3)`, or 3D voxel grid `(X, Y, Z, 3)`); raises `ValueError` otherwise. Returns a `bool` `np.ndarray` of shape `points.shape[:-1]`.
  - Half-space inclusion rule: a point `p` is inside a convex part iff every plane `(n, d, strict, smooth)` satisfies `n @ p < d - tol` when `strict` is truthy and `n @ p <= d + tol` when `strict` is falsy (opposing strict internal seam planes between convex parts of one solid are closed so multi-part decompositions like concave extrusions, bands, lofts, and lathes stay watertight). A point is inside `parts` iff it is inside at least one part (empty `parts` returns all `False`).
  - Vectorized in NumPy with bounded working memory so 3D voxel grids (`32x32x32+`) evaluate fast without large intermediate copies.

### Geometry, Clipping & Low-Level Meshing

- `jig.bounds(parts, fallback_half=50.0, *, clip_box=None) -> tuple[np.ndarray, np.ndarray] | None`:
  - Accepts raw `parts` (`Iterable[list[Plane]]`) or any object exposing `.parts` (`Shape`, `Solid`, `PlacedPut`).
  - Returns `(lo, hi)` `float64` arrays of shape `(3,)`, or `None` if empty.
  - When `clip_box=(lo, hi)` is provided, intersects every convex part with that axis-aligned box before measuring its vertices (returning `None` if nothing lies inside `clip_box`). Otherwise measures bounded parts at full scale without artificial clipping and clips unbounded plane sets (`slab`, `half`) against `±fallback_half` expanded to cover any bounded parts.
- `jig.mesh_solid(parts) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`:
  - Meshes a standalone `Shape`, `Solid`, `PlacedPut`, or raw `parts` list with auto-sized bounds (`float32` for small solids `<= 16 m`, `float64` for large scales), returning `(pos, nor, mat_ids, tri)` with `mat_ids` (`uint16`, all `1`) and outward-wound `tri` (`uint32`).
- `jig.clip_shape(shape, n, d, *, strict=False) -> Shape | None` (also `Shape.clip(n, d, *, strict=False) -> Shape | None` and `Solid.clip(n, d, *, strict=False) -> Solid | None`):
  - Clips each convex part to half-space `n @ p <= d` (or `< d` when `strict=True`), prunes redundant planes, and drops pieces with no remaining volume; returns `None` if empty. `Solid.clip(...)` preserves `R`, `world`, and `finish`.
- `jig.mesh(puts, lo, hi, palette=None, cut_of=None, dtype=np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`:
  - Low-level welded half-space CSG mesher for `puts = [(convex_parts, material_spec_or_int_or_None), ...]` inside `lo..hi`; optional `cut_of: dict[int, frozenset[int]]` scopes cuts to specific put indices. Returns `(pos, nor, mat_ids u16, tri u32)`.
- `jig.digest(puts, lo, hi) -> str`:
  - Short deterministic 16-hex-char SHA-1 hash of raw half-space `puts`, `lo..hi`, and mesher version.

### Low-Level Builders & Adapter Hooks

- `Mesh(lo, hi, palette=None)` & `Laid(lo, hi, palette=None)`:
  - Low-level CSG mesh containers used by `Model` and downstream adapters. Both pad `lo..hi` outward by `Mesh.PROUD` (`0.1` m) so proud detail stays unclipped (`m.lo = lo - Mesh.PROUD`, `m.hi = hi + Mesh.PROUD`), expose `.put(parts, paint)`, `.mesh(dtype=np.float32)`, and `.digest()`, and accept any `palette` implementing `.id_of(role)` and `.rgb_table()` (plus `.name_of(mid)` for `Laid.report()`).
  - `Laid` subclasses `Mesh` for laid-shell meshing with hidden-face culling, `.plan()`, `.shells(...)`, `.cost()`, `.warnings()`, and `.report(top=6)`.
- `Features`:
  - Mixin providing `with p.on(place)`, `with p.mirror(axis)`, `p.paint(...)`, `p.inset(...)`, `p.slots(...)`, `p.mark(...)`, and `p.slot(...)` for custom model/description builders (call `self._features_init()` in `__init__`).
- `painted(mesh_obj, paints)` & `repaint(mesh_data, painted, palette)`:
  - `painted(m, paints)` wraps a `Mesh` or `Laid` instance so deferred face/cut repaints apply after `.mesh()` and enter `.digest()`.
  - `repaint((pos, nor, mat_ids, tri), painted_ops, palette)` applies face and cut material repaints directly to mesh arrays using `palette.id_of(role)`.
- `axes(n) -> tuple[np.ndarray, np.ndarray]`:
  - Returns orthonormal `(x, y)` tangent vectors for a face/frame normal `n` (with `y` pointing up on upright faces and toward `-z` on level faces, matching `Face`/`Frame` conventions).

### Palettes & glTF Export / Readback

- `load_palette_overrides(source)` — validates and loads `{role: "#rrggbb" | {rgb, metallic, roughness, emissive, emissive_strength, alpha, double_sided}}` from a built-in theme name (`THEMES`), dict, or JSON file path.
- `pack_glb(pos, nor, mat_ids, tri, palette, *, name="model", slots=None, digest=None, vertex_colors=False, pbr_vertex_colors=False) -> bytes` — deterministic binary glTF 2.0 serializer supporting all three modes (default PBR, `vertex_colors=True` single-primitive sRGB `COLOR_0`, or `pbr_vertex_colors=True` multi-material PBR + sRGB `COLOR_0`). `slots` entries accept 4-tuples `(name, at, normal, size)` or 5-tuples `(name, at, normal, size, extras)`; slot node rotations align local `+Z` to `normal` while keeping local `+Y` aligned with world `+Y` up.
- `write_glb(path, data) -> int` — atomic `.glb` write returning byte length.
- `read_glb_parts(data) -> tuple[dict, bytes]` — unpack `.glb` bytes into `(gltf_json_dict, bin_bytes)`.
- `extract_slots(doc, *, include_extras=None)` / `bounds_of_gltf(doc)` — read `slot:<name>` metadata (4-tuples without custom extras, 5-tuples when custom `extras` exist, or forced via `include_extras=True/False`) or world-space `(lo, hi)` bounds from a glTF JSON document.

### `hull(points)` & `hull_parts(points)`

- Implemented via deterministic, scale- and translation-invariant 3D Quickhull in pure Python + NumPy (no external dependencies).
- Scales smoothly to 100–500+ point clouds (typically `< 20 ms` for 300-point clouds), handles small (~0.01 m) and station-scale (>100 m) off-origin coordinates, tolerates duplicate points, and deduplicates coplanar facets into canonical, deterministically ordered half-space planes `(n, d, strict, smooth)`.
- Degenerate inputs (`< 4` unique points, wrong shape, non-finite values, coincident, collinear, or coplanar 2D clouds) raise `ValueError`.

### MuJoCo & Analytic-Primitive Export (`jig.mujoco`)

Every `jig.Model` is backend-agnostic and can be exported directly from its exact half-space CSG parts (before triangulation) with zero hard `mujoco` dependency:

- `export_mujoco(model, *, name="model", up="z", recognize_cylinders=True, allow_hulls=True, box_fallback=False) -> MujocoAsset`:
  - Applies exact half-space CSG subtraction (`p.cut`, `p.inset`) so cavities stay hollow.
  - Recognizes exact oriented `MujocoBox` and regular `MujocoCylinder` primitives, emitting exact per-part `MujocoHull` convex vertex clouds for chamfered/sculpted parts (or tight oriented `MujocoBox`es when `box_fallback=True`).
  - Converts Y-up (`+Y` up, `+Z` front) to right-handed MuJoCo Z-up (`+Z` up, `+Y` front) by default (`up="z"`), or keeps raw jig axes with `up="y"`.
  - Exports `p.slot(...)` frames as `MujocoSlot` (`<site>`) and `with p.pose(...)` hinges/slides as `MujocoJoint` (`<joint>`).
- `asset.to_mjcf(*, standalone=True, floor_plane=False, articulated=True) -> str` / `write_mjcf(path, asset, ...) -> int`: serialize to MJCF XML (pass `articulated=False` or CLI `--static` for zero-DOF static baking).
- `asset.to_json()` / `MujocoAsset.from_json(text)` / `write_mujoco_json(path, asset) -> int`: deterministic JSON (`format: "jig.mujoco.v1"`) round-trip with `asset.digest`.
- `to_mjspec(asset, *, standalone=True, floor_plane=False, articulated=True)` — lazily imports optional `mujoco` (`pip install 'jig3d[mujoco]'`) and returns a `mujoco.MjSpec`.
- CLI: `jig build model.py --format glb|mjcf|mujoco-json [--up z|y] [--box-fallback] [--floor] [--static]`.
