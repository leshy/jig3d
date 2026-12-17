"""Domain-neutral PBR materials and palette overrides for deterministic glTF 2.0 export.

Paint surfaces by built-in material name (`"body"`, `"panel"`, `"trim"`, `"steel"`, `"copper"`,
`"glass"`, `"glow"`, `"wood"`, `"rubber"`, ...), hex colour (`"#d4552a"`), `(r, g, b)` tuple,
or explicit `Material(...)`. Projects can optionally pass a JSON/dict palette mapping role names
to `"#rrggbb"` strings or full PBR material spec objects.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

PaletteSpec = str | dict[str, Any]

_MATERIAL_SPEC_KEYS = frozenset(
    {
        "rgb",
        "metallic",
        "roughness",
        "emissive",
        "emissive_strength",
        "alpha",
        "double_sided",
    }
)


@dataclass(frozen=True)
class Material:
    """A PBR glTF 2.0 material definition."""

    name: str
    rgb: tuple[int, int, int]
    metallic: float = 0.15
    roughness: float = 0.55
    emissive: bool = False
    emissive_strength: float = 1.0
    alpha: float = 1.0
    double_sided: bool = False

    def gltf_dict(
        self,
        emissive_texture_index: int | None = None,
        *,
        vertex_color_albedo: bool = False,
    ) -> dict:
        """Convert to a glTF 2.0 material object.

        With `vertex_color_albedo=True`, `baseColorFactor` uses `[1.0, 1.0, 1.0, alpha]` so
        glTF 2.0 multiplication with `COLOR_0` preserves albedo without double-darkening.
        """
        lin = srgb_to_linear(self.rgb)
        base_color = (
            [1.0, 1.0, 1.0, float(self.alpha) + 0.0]
            if vertex_color_albedo
            else [lin[0], lin[1], lin[2], float(self.alpha) + 0.0]
        )
        mat: dict = {
            "name": self.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": base_color,
                "metallicFactor": float(self.metallic) + 0.0,
                "roughnessFactor": float(self.roughness) + 0.0,
            },
            "alphaMode": "BLEND" if self.alpha < 0.999 else "OPAQUE",
        }
        if self.double_sided or self.alpha < 0.999:
            mat["doubleSided"] = True
        if self.emissive:
            if self.emissive_strength > 1.0:
                mat["emissiveFactor"] = [lin[0], lin[1], lin[2]]
                mat["extensions"] = {
                    "KHR_materials_emissive_strength": {
                        "emissiveStrength": float(self.emissive_strength) + 0.0,
                    }
                }
            else:
                mat["emissiveFactor"] = [
                    min(1.0, lin[0] * self.emissive_strength),
                    min(1.0, lin[1] * self.emissive_strength),
                    min(1.0, lin[2] * self.emissive_strength),
                ]
            if emissive_texture_index is not None:
                mat["emissiveTexture"] = {"index": emissive_texture_index}
        return mat


def _hex_to_rgb(h: int | str) -> tuple[int, int, int]:
    if isinstance(h, int) and not isinstance(h, bool):
        return ((h >> 16) & 255, (h >> 8) & 255, h & 255)
    if not isinstance(h, str):
        raise TypeError(f"hex colour must be a string, got {type(h).__name__}")
    s = h.strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        raise ValueError(f"invalid hex colour: {h!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _parse_rgb(value: Any, name: str) -> tuple[int, int, int]:
    if isinstance(value, str):
        try:
            return _hex_to_rgb(value)
        except ValueError as exc:
            raise ValueError(f"palette material {name!r}: {exc}") from exc
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise ValueError(f"palette material {name!r}: 'rgb' must have 3 elements, got {len(value)}")
        out: list[int] = []
        for idx, c in enumerate(value):
            if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                raise TypeError(
                    f"palette material {name!r}: 'rgb[{idx}]' must be an integer in 0..255, got {type(c).__name__}"
                )
            iv = int(c)
            if not (0 <= iv <= 255):
                raise ValueError(f"palette material {name!r}: 'rgb[{idx}]' must be in 0..255, got {iv}")
            out.append(iv)
        return (out[0], out[1], out[2])
    raise TypeError(
        f"palette material {name!r}: 'rgb' must be '#rrggbb' or a 3-int [r, g, b] list/tuple, got {type(value).__name__}"
    )


def _validate_float(value: Any, field: str, name: str, *, lo: float, hi: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"palette material {name!r}: '{field}' must be a number, got {type(value).__name__}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"palette material {name!r}: '{field}' must be finite, got {value!r}")
    if hi is not None:
        if not (lo <= fv <= hi):
            raise ValueError(f"palette material {name!r}: '{field}' must be in {lo}..{hi}, got {fv}")
    elif fv < lo:
        raise ValueError(f"palette material {name!r}: '{field}' must be >= {lo}, got {fv}")
    return fv + 0.0


def _validate_bool(value: Any, field: str, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"palette material {name!r}: '{field}' must be a boolean, got {type(value).__name__}")
    return value


def srgb_to_linear(rgb: tuple[int, int, int]) -> list[float]:
    out = []
    for v in rgb:
        c = v / 255.0
        out.append(round(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4, 6))
    return out


# Clean, general-purpose PBR material defaults (canonically ordered for deterministic glTF indices).
BUILTIN_MATERIALS: tuple[Material, ...] = (
    # Structural neutrals & accents
    Material("body", _hex_to_rgb(0x64686E), metallic=0.28, roughness=0.52),
    Material("body2", _hex_to_rgb(0x52575E), metallic=0.30, roughness=0.50),
    Material("panel", _hex_to_rgb(0xA6ABB2), metallic=0.18, roughness=0.50),
    Material("panel2", _hex_to_rgb(0x8C9198), metallic=0.20, roughness=0.55),
    Material("trim", _hex_to_rgb(0x2D3035), metallic=0.22, roughness=0.56),
    Material("ink", _hex_to_rgb(0x111214), metallic=0.08, roughness=0.72),
    Material("slate", _hex_to_rgb(0x49667E), metallic=0.20, roughness=0.48),
    Material("accent", _hex_to_rgb(0xE89B3C), metallic=0.10, roughness=0.44),
    Material("hazard", _hex_to_rgb(0xEA9F16), metallic=0.08, roughness=0.50),
    # Metals
    Material("steel", _hex_to_rgb(0x8D949B), metallic=0.78, roughness=0.32),
    Material("iron", _hex_to_rgb(0x45494E), metallic=0.72, roughness=0.46),
    Material("aluminum", _hex_to_rgb(0xC5CCD2), metallic=0.84, roughness=0.26),
    Material("chrome", _hex_to_rgb(0xD8DEE4), metallic=0.92, roughness=0.14),
    Material("copper", _hex_to_rgb(0xB96423), metallic=0.76, roughness=0.34),
    Material("brass", _hex_to_rgb(0xC9A24B), metallic=0.82, roughness=0.28),
    # Non-metals & organics
    Material("plastic", _hex_to_rgb(0xD0D4D9), metallic=0.0, roughness=0.38),
    Material("rubber", _hex_to_rgb(0x202226), metallic=0.0, roughness=0.90),
    Material("ceramic", _hex_to_rgb(0xE8E6DF), metallic=0.0, roughness=0.22),
    Material("wood", _hex_to_rgb(0x8B5E3C), metallic=0.0, roughness=0.72),
    Material("leather", _hex_to_rgb(0x5A3A28), metallic=0.0, roughness=0.62),
    Material("cloth", _hex_to_rgb(0x565F69), metallic=0.0, roughness=0.90),
    Material("foliage", _hex_to_rgb(0x3B5935), metallic=0.0, roughness=0.78),
    # Optical & emissive
    Material("glass", _hex_to_rgb(0x8194A0), metallic=0.10, roughness=0.12, alpha=0.42, double_sided=True),
    Material("visor", _hex_to_rgb(0x38586E), metallic=0.15, roughness=0.10, alpha=0.50, double_sided=True),
    Material("screen", _hex_to_rgb(0x22453B), metallic=0.05, roughness=0.20, emissive=True, emissive_strength=0.65),
    Material("lamp", _hex_to_rgb(0xFFFFFF), metallic=0.0, roughness=0.25, emissive=True),
    Material("glow", _hex_to_rgb(0x00F0D8), metallic=0.0, roughness=0.25, emissive=True),
    Material("led_red", _hex_to_rgb(0xFF1F38), metallic=0.0, roughness=0.25, emissive=True),
    Material("led_amber", _hex_to_rgb(0xFFB300), metallic=0.0, roughness=0.25, emissive=True),
    Material("led_green", _hex_to_rgb(0x5CE62E), metallic=0.0, roughness=0.25, emissive=True),
    Material("led_blue", _hex_to_rgb(0x38A8FF), metallic=0.0, roughness=0.25, emissive=True),
)

DEFAULT_BY_NAME: dict[str, Material] = {m.name: m for m in BUILTIN_MATERIALS}

# Domain-neutral built-in colour themes (remap semantic material roles without touching geometry).
THEMES: dict[str, dict[str, str]] = {
    "default": {},
    "light": {
        "body": "#dce0e4",
        "body2": "#c3c9d0",
        "panel": "#eff2f5",
        "panel2": "#cdd3da",
        "trim": "#383e46",
        "ink": "#1a1d22",
        "slate": "#4e7ca0",
        "accent": "#2f90d8",
        "hazard": "#f0a418",
        "glow": "#5ee6ff",
        "screen": "#1f4b5e",
    },
    "dark": {
        "body": "#33373d",
        "body2": "#25282e",
        "panel": "#494f58",
        "panel2": "#3b4048",
        "trim": "#191b1f",
        "ink": "#0d0e10",
        "slate": "#2f4456",
        "accent": "#e8742a",
        "hazard": "#e59a18",
        "glow": "#ff9b28",
        "screen": "#2b3830",
    },
    "industrial": {
        "body": "#6b705c",
        "body2": "#555b48",
        "panel": "#9c9d89",
        "panel2": "#7f8370",
        "trim": "#2d2f2b",
        "ink": "#171816",
        "slate": "#4e5d52",
        "accent": "#e39a1c",
        "hazard": "#f2b705",
        "glow": "#ffd24c",
        "screen": "#2c422c",
    },
    "warm": {
        "body": "#b9ad99",
        "body2": "#9c8f7a",
        "panel": "#d8cebc",
        "panel2": "#c2b6a1",
        "trim": "#3d342d",
        "ink": "#1e1915",
        "slate": "#5b6968",
        "accent": "#c9522d",
        "hazard": "#df8c1e",
        "glow": "#6ef0a4",
        "screen": "#204638",
    },
}


def _validate_palette_entry(name: Any, value: Any) -> PaletteSpec:
    if not isinstance(name, str):
        raise TypeError(f"palette material name must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError("palette material name must be non-empty")

    if isinstance(value, str):
        try:
            _hex_to_rgb(value)
        except ValueError as exc:
            raise ValueError(f"palette material {name!r}: {exc}") from exc
        return value

    if isinstance(value, dict):
        for k in value:
            if not isinstance(k, str):
                raise TypeError(f"palette material {name!r}: field key must be a string, got {type(k).__name__}")
        unknown = sorted(set(value) - _MATERIAL_SPEC_KEYS)
        if unknown:
            raise ValueError(
                f"palette material {name!r}: unknown field(s) {', '.join(repr(k) for k in unknown)}; "
                f"allowed: {', '.join(sorted(_MATERIAL_SPEC_KEYS))}"
            )
        cleaned: dict[str, Any] = {}
        if "rgb" in value:
            _parse_rgb(value["rgb"], name)
            cleaned["rgb"] = list(value["rgb"]) if isinstance(value["rgb"], list) else value["rgb"]
        elif name not in DEFAULT_BY_NAME:
            raise ValueError(f"palette material {name!r}: missing required 'rgb' for custom role")
        if "metallic" in value:
            cleaned["metallic"] = _validate_float(value["metallic"], "metallic", name, lo=0.0, hi=1.0)
        if "roughness" in value:
            cleaned["roughness"] = _validate_float(value["roughness"], "roughness", name, lo=0.0, hi=1.0)
        if "alpha" in value:
            cleaned["alpha"] = _validate_float(value["alpha"], "alpha", name, lo=0.0, hi=1.0)
        if "emissive" in value:
            cleaned["emissive"] = _validate_bool(value["emissive"], "emissive", name)
        if "emissive_strength" in value:
            cleaned["emissive_strength"] = _validate_float(
                value["emissive_strength"], "emissive_strength", name, lo=0.0, hi=None
            )
        if "double_sided" in value:
            cleaned["double_sided"] = _validate_bool(value["double_sided"], "double_sided", name)
        return cleaned

    raise TypeError(
        f"palette material {name!r}: expected '#rrggbb' string or material spec object, got {type(value).__name__}"
    )


def _apply_material_override(name: str, spec: PaletteSpec, base: Material | None) -> Material:
    if isinstance(spec, str):
        rgb = _parse_rgb(spec, name)
        if base is None:
            return Material(name=name, rgb=rgb)
        return Material(
            name=name,
            rgb=rgb,
            metallic=base.metallic,
            roughness=base.roughness,
            emissive=base.emissive,
            emissive_strength=base.emissive_strength,
            alpha=base.alpha,
            double_sided=base.double_sided,
        )

    if base is None:
        if "rgb" not in spec:
            raise ValueError(f"palette material {name!r}: missing required 'rgb' for custom role")
        rgb = _parse_rgb(spec["rgb"], name)
        return Material(
            name=name,
            rgb=rgb,
            metallic=spec.get("metallic", Material.metallic),
            roughness=spec.get("roughness", Material.roughness),
            emissive=spec.get("emissive", Material.emissive),
            emissive_strength=spec.get("emissive_strength", Material.emissive_strength),
            alpha=spec.get("alpha", Material.alpha),
            double_sided=spec.get("double_sided", Material.double_sided),
        )

    rgb = _parse_rgb(spec["rgb"], name) if "rgb" in spec else base.rgb
    return Material(
        name=name,
        rgb=rgb,
        metallic=spec.get("metallic", base.metallic),
        roughness=spec.get("roughness", base.roughness),
        emissive=spec.get("emissive", base.emissive),
        emissive_strength=spec.get("emissive_strength", base.emissive_strength),
        alpha=spec.get("alpha", base.alpha),
        double_sided=spec.get("double_sided", base.double_sided),
    )


def load_palette_overrides(
    source: str | os.PathLike[str] | dict[str, PaletteSpec] | None,
) -> dict[str, PaletteSpec]:
    """Load `{material_name: "#rrggbb" | {rgb, metallic, roughness, emissive, emissive_strength, alpha, double_sided}}`
    overrides from a built-in theme name, dict, or JSON file."""
    if source is None:
        return {}
    if isinstance(source, dict):
        return {k: _validate_palette_entry(k, v) for k, v in source.items()}
    if isinstance(source, str) and source in THEMES:
        return dict(THEMES[source])
    if not isinstance(source, (str, os.PathLike)):
        raise TypeError(
            f"palette source must be a theme name, JSON file path, dict, or None; got {type(source).__name__}"
        )
    p = Path(source)
    if not p.is_file():
        raise FileNotFoundError(
            f"unknown theme or missing palette file: {source!r} (built-in themes: {', '.join(THEMES)})"
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"palette JSON must be a mapping of name -> '#rrggbb' or material spec object, got {type(data).__name__}"
        )
    return {k: _validate_palette_entry(k, v) for k, v in data.items()}


class Palette:
    """Mutable palette mapping material specs (name, `#rrggbb`, `(r, g, b)`, or `Material`) to u16 ids.

    Index 0 is reserved for empty/cut; valid material ids start at 1.
    """

    def __init__(
        self,
        overrides: str | os.PathLike[str] | dict[str, PaletteSpec] | None = None,
        extra: dict[str, Material] | None = None,
    ):
        self._materials: list[Material | None] = [None]
        self._by_name: dict[str, int] = {}
        ov = load_palette_overrides(overrides)

        for mat in BUILTIN_MATERIALS:
            if mat.name in ov:
                mat = _apply_material_override(mat.name, ov[mat.name], base=mat)
            self.register(mat)

        # Any extra override names not in built-ins become custom PBR materials (sorted for deterministic indices).
        for name in sorted(ov):
            if name not in self._by_name:
                self.register(_apply_material_override(name, ov[name], base=None))

        if extra:
            for name, mat in extra.items():
                if mat.name != name:
                    mat = Material(
                        name=name,
                        rgb=mat.rgb,
                        metallic=mat.metallic,
                        roughness=mat.roughness,
                        emissive=mat.emissive,
                        emissive_strength=mat.emissive_strength,
                        alpha=mat.alpha,
                        double_sided=mat.double_sided,
                    )
                self.register(mat)

    def register(self, mat: Material) -> int:
        if mat.name in self._by_name:
            idx = self._by_name[mat.name]
            self._materials[idx] = mat
            return idx
        idx = len(self._materials)
        self._materials.append(mat)
        self._by_name[mat.name] = idx
        return idx

    def resolve(self, spec: str | tuple[int, int, int] | Material) -> tuple[int, Material]:
        """Resolve a material name, `#rrggbb`, `(r, g, b)` tuple, or `Material` to `(id, Material)`."""
        if isinstance(spec, Material):
            idx = self.register(spec)
            return idx, spec
        if isinstance(spec, str):
            if spec in self._by_name:
                idx = self._by_name[spec]
                return idx, self._materials[idx]  # type: ignore[return-value]
            if spec.startswith("#"):
                rgb = _hex_to_rgb(spec)
                name = f"color_{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                mat = Material(name=name, rgb=rgb)
                idx = self.register(mat)
                return idx, mat
            raise KeyError(f"unknown material {spec!r}; built-ins: {', '.join(sorted(DEFAULT_BY_NAME))}")
        if (
            isinstance(spec, tuple)
            and len(spec) == 3
            and all(isinstance(c, (int, np.integer)) and 0 <= int(c) <= 255 for c in spec)
        ):
            rgb = (int(spec[0]), int(spec[1]), int(spec[2]))
            name = f"color_{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            mat = Material(name=name, rgb=rgb)
            idx = self.register(mat)
            return idx, mat
        raise TypeError(f"material must be a name, '#rrggbb', (r, g, b), or Material; got {spec!r}")

    def id_of(self, spec: str | tuple[int, int, int] | Material) -> int:
        return self.resolve(spec)[0]

    def material_of(self, idx: int) -> Material:
        m = self._materials[int(idx)]
        if m is None:
            raise KeyError(f"invalid material index {idx}")
        return m

    def name_of(self, idx: int) -> str:
        return self.material_of(idx).name

    def __getitem__(self, spec) -> int:
        return self.id_of(spec)

    def __contains__(self, name: str) -> bool:
        return name in self._by_name

    def rgb_table(self) -> np.ndarray:
        rows = [(0, 0, 0)] + [m.rgb for m in self._materials[1:] if m is not None]
        return np.array(rows, dtype=np.uint8)

    def items(self) -> Any:
        return self._by_name.items()
