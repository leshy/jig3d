"""jig — Agent-native procedural 3D solid & SubD modelling API for deterministic glTF 2.0 (.glb)."""

from __future__ import annotations

import math
from math import pi

import numpy as np

from ._features import Features, Part, painted, repaint
from ._lay import Laid, Mesh
from ._places import Face, Frame, around, axes, floor, frame
from ._plane import bounds, digest, mesh, mesh_solid
from .glb import bounds_of_gltf, extract_slots, pack_glb, read_glb_parts, write_glb
from .materials import BUILTIN_MATERIALS, THEMES, Material, Palette, load_palette_overrides
from .metrics import measure, measure_file
from .mujoco import (
    MujocoAsset,
    MujocoBox,
    MujocoCylinder,
    MujocoGeom,
    MujocoHull,
    MujocoJoint,
    MujocoSlot,
    export_mujoco,
    to_mjspec,
    write_mjcf,
    write_mujoco_json,
)
from .scene import Model, PlacedPut, load_script, run_script, script_variants
from .sculpt import QuadCage, project_cage
from .solid import (
    Shape,
    annulus,
    between,
    bevelled,
    clip_shape,
    contains,
    cyl,
    flat_poly,
    frustum,
    half,
    hull_parts,
    plane,
    prism,
    revolved,
    rod,
    rounded,
    rounded_box,
    slab,
    sym,
)
from .words import (
    Outline,
    Solid,
    block,
    body,
    bolt,
    box,
    extrude,
    hull,
    lathe,
    loft,
    ngon,
    poly,
    rect,
    ring,
    stripes,
    sweep,
    tris,
    volume,
)

__all__ = [
    # Stdlib / numeric convenience
    "math",
    "np",
    "pi",
    # Outlines
    "Outline",
    "rect",
    "ngon",
    "poly",
    "stripes",
    # Hard-surface solids
    "Solid",
    "Shape",
    "extrude",
    "body",
    "loft",
    "block",
    "box",
    "hull",
    "lathe",
    "sweep",
    "ring",
    "bolt",
    # Extra half-space primitives
    "plane",
    "contains",
    "bounds",
    "clip_shape",
    "mesh_solid",
    "mesh",
    "digest",
    "hull_parts",
    "sym",
    "slab",
    "half",
    "prism",
    "between",
    "cyl",
    "annulus",
    "revolved",
    "rounded",
    "rounded_box",
    "rod",
    "frustum",
    "flat_poly",
    "bevelled",
    # Places & frames
    "Part",
    "Frame",
    "Face",
    "axes",
    "frame",
    "floor",
    "around",
    # Low-level builders & adapter hooks
    "Mesh",
    "Laid",
    "Features",
    "painted",
    "repaint",
    # Organic SubD sculpting
    "QuadCage",
    "project_cage",
    # Model & materials & export
    "Model",
    "PlacedPut",
    "Material",
    "Palette",
    "load_palette_overrides",
    "BUILTIN_MATERIALS",
    "THEMES",
    "run_script",
    "load_script",
    "script_variants",
    "pack_glb",
    "write_glb",
    "read_glb_parts",
    "extract_slots",
    "bounds_of_gltf",
    # MuJoCo & analytic-primitive export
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
    # Measurement
    "tris",
    "volume",
    "measure",
    "measure_file",
]
