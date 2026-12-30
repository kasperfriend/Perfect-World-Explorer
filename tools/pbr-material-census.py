#!/usr/bin/env python3
"""Build a conservative, reviewable PBR sidecar from extracted Perfect World textures.

Requires Pillow (pip install Pillow). Diffuse-derived normal maps are opt-in and
are marked heuristic in the sidecar: painted lighting is not true height data.
The viewer does not yet consume this sidecar automatically.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

try:
    from PIL import Image
except ImportError as exc:
    raise SystemExit("Pillow is required: python -m pip install Pillow") from exc

IMAGE_EXTS = {".dds", ".png", ".tga", ".bmp", ".jpg", ".jpeg"}
TOKENS = {
    "foliage": ("leaf", "leaves", "grass", "tree", "bush", "plant", "flower", "vine"),
    "stone": ("stone", "rock", "cliff", "marble", "granite", "brick", "wall", "mountain"),
    "soil": ("soil", "dirt", "mud", "sand", "earth", "ground", "gravel"),
    "wood": ("wood", "bark", "log", "plank", "timber", "root"),
    "metal": ("metal", "iron", "steel", "bronze", "gold", "brass", "copper", "silver"),
    "leather": ("leather", "hide", "fur"),
    "cloth": ("cloth", "fabric", "silk", "robe", "banner", "carpet"),
    "skin": ("skin", "face", "body", "hair"),
    "glass": ("glass", "crystal", "gem", "jewel"),
    "emissive": ("glow", "light", "fire", "flame", "lamp", "fx", "effect"),
}
DEFAULTS = {
    "foliage": (0.97, 0.0), "stone": (0.88, 0.0), "soil": (0.96, 0.0),
    "wood": (0.76, 0.0), "metal": (0.38, 0.35), "leather": (0.68, 0.0),
    "cloth": (0.88, 0.0), "skin": (0.62, 0.0), "glass": (0.12, 0.0),
    "emissive": (0.85, 0.0), "unknown": (0.88, 0.0),
}

def classify(path: str) -> tuple[str, float]:
    words = re.findall(r"[a-z0-9]+", path.lower())
    for material, tokens in TOKENS.items():
        if any(token in words or any(token in word for word in words) for token in tokens):
            return material, 0.72 if any(token in words for token in tokens) else 0.48
    return "unknown", 0.15

def image_stats(path: Path) -> dict:
    with Image.open(path) as image:
        image.thumbnail((256, 256))
        rgb = image.convert("RGB")
        pixels = list(rgb.getdata())
    if not pixels:
        return {"mean_rgb": [0.0, 0.0, 0.0], "luminance_stddev": 0.0, "saturation_mean": 0.0}
    lum = []
    sat = []
    sums = [0.0, 0.0, 0.0]
    for r, g, b in pixels:
        rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
        for i, value in enumerate((rf, gf, bf)):
            sums[i] += value
        lum.append(0.2126 * rf + 0.7152 * gf + 0.0722 * bf)
        hi, lo = max(rf, gf, bf), min(rf, gf, bf)
        sat.append((hi - lo) / max(hi, 0.05))
    mean = sum(lum) / len(lum)
    variance = sum((value - mean) ** 2 for value in lum) / len(lum)
    return {
        "mean_rgb": [round(value / len(pixels), 5) for value in sums],
        "luminance_stddev": round(math.sqrt(variance), 5),
        "saturation_mean": round(sum(sat) / len(sat), 5),
    }

def generate_normal(source: Path, destination: Path, strength: float) -> None:
    with Image.open(source) as image:
        image = image.convert("L")
        image.thumbnail((2048, 2048))
        width, height = image.size
        values = list(image.getdata())
    def sample(x: int, y: int) -> float:
        return values[max(0, min(height - 1, y)) * width + max(0, min(width - 1, x))] / 255.0
    out = Image.new("RGB", (width, height))
    pix = []
    for y in range(height):
        for x in range(width):
            dx = (sample(x + 1, y) - sample(x - 1, y)) * strength
            dy = (sample(x, y + 1) - sample(x, y - 1)) * strength
            nx, ny, nz = -dx, -dy, 1.0
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            pix.append((round((nx / length * 0.5 + 0.5) * 255),
                        round((ny / length * 0.5 + 0.5) * 255),
                        round((nz / length * 0.5 + 0.5) * 255)))
    out.putdata(pix)
    destination.parent.mkdir(parents=True, exist_ok=True)
    out.save(destination)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texture_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("pbr-materials.json"))
    parser.add_argument("--normal-dir", type=Path, default=Path("pbr-generated-normals"))
    parser.add_argument("--generate-normals", action="store_true",
                        help="generate heuristic tangent-space normals from diffuse luminance")
    parser.add_argument("--normal-strength", type=float, default=1.5)
    args = parser.parse_args()
    root = args.texture_root.resolve()
    if not root.is_dir():
        parser.error(f"not a directory: {root}")
    if not math.isfinite(args.normal_strength) or not 0.0 <= args.normal_strength <= 8.0:
        parser.error("--normal-strength must be between 0 and 8")
    entries = []
    errors = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        relative = path.relative_to(root).as_posix()
        try:
            material, confidence = classify(relative)
            stats = image_stats(path)
            roughness, metalness = DEFAULTS[material]
            if material == "unknown":
                # Image statistics are deliberately weak evidence; they never
                # turn a bright or saturated diffuse map into a metal.
                roughness = min(0.97, max(0.78, 0.9 - stats["luminance_stddev"] * 0.1))
            normal_path = None
            if args.generate_normals:
                normal_path = (args.normal_dir / Path(relative)).with_suffix(".normal.png")
                generate_normal(path, normal_path, args.normal_strength)
            entries.append({
                "source": relative, "material": material, "confidence": confidence,
                "roughness": round(roughness, 4), "metalness": round(metalness, 4),
                "normal": normal_path.as_posix() if normal_path else None,
                "normal_source": "diffuse_luminance_heuristic" if normal_path else None,
                "normal_confidence": 0.1 if normal_path else 0.0,
                "stats": stats,
            })
        except Exception as exc:
            errors.append({"source": relative, "error": str(exc)})
    document = {
        "schema_version": 1,
        "generator": "pbr-material-census.py",
        "warning": "Heuristic classifications require review; diffuse-derived normals may encode painted lighting.",
        "runtime_consumed": False,
        "materials": entries,
        "errors": errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: {len(entries)} materials, {len(errors)} errors")
    return 1 if errors else 0

if __name__ == "__main__":
    raise SystemExit(main())
