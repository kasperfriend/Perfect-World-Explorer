#!/usr/bin/env python3
"""Compare paired PBR-off/PBR-on screenshots and optional frame-time captures.

The capture process is external: place matching PNG files in baseline and PBR
folders (e.g. town_day.png in both). Optional CSV columns: scene,mode,frame_ms.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

try:
    from PIL import Image, ImageChops
except ImportError as exc:
    raise SystemExit("Pillow is required: python -m pip install Pillow") from exc

REQUIRED_SCENES = ("town_day", "forest_day", "mountain_day", "grassland_day",
                   "dungeon", "water", "town_night", "forest_night")

def compare_images(base: Path, candidate: Path) -> dict:
    with Image.open(base) as a, Image.open(candidate) as b:
        a = a.convert("RGB")
        b = b.convert("RGB")
        if a.size != b.size:
            raise ValueError(f"resolution mismatch: {a.size} vs {b.size}")
        diff = ImageChops.difference(a, b)
        pixels = list(diff.getdata())
        if not pixels:
            return {"mean_abs_error": 0.0, "p95_abs_error": 0.0, "changed_fraction": 0.0}
        values = [max(px) for px in pixels]
        ordered = sorted(values)
        return {
            "mean_abs_error": round(sum(values) / len(values), 4),
            "p95_abs_error": round(ordered[min(len(ordered)-1, math.ceil(len(ordered)*0.95)-1)], 4),
            "changed_fraction": round(sum(v > 2 for v in values) / len(values), 6),
        }

def performance(path: Path) -> dict:
    rows = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            scene, mode = row["scene"], row["mode"].lower()
            value = float(row["frame_ms"])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid frame_ms for {scene}/{mode}")
            rows.setdefault(scene, {}).setdefault(mode, []).append(value)
    result = {}
    for scene, modes in rows.items():
        result[scene] = {}
        for mode, samples in modes.items():
            ordered = sorted(samples)
            result[scene][mode] = {
                "samples": len(samples),
                "median_frame_ms": round(ordered[len(ordered)//2], 4),
                "p95_frame_ms": round(ordered[min(len(ordered)-1, math.ceil(len(ordered)*0.95)-1)], 4),
            }
    return result

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("pbr_dir", type=Path)
    parser.add_argument("--performance-csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("pbr-regression-report.json"))
    parser.add_argument("--require-scenes", action="store_true")
    args = parser.parse_args()
    results, missing = {}, []
    for scene in REQUIRED_SCENES:
        a = args.baseline_dir / f"{scene}.png"
        b = args.pbr_dir / f"{scene}.png"
        if not a.is_file() or not b.is_file():
            missing.append(scene)
            continue
        results[scene] = compare_images(a, b)
    report = {
        "schema_version": 1,
        "baseline_dir": str(args.baseline_dir),
        "pbr_dir": str(args.pbr_dir),
        "required_scenes": list(REQUIRED_SCENES),
        "missing_scenes": missing,
        "image_comparisons": results,
        "performance": performance(args.performance_csv) if args.performance_csv else {},
        "note": "Pixel difference is a regression signal, not a perceptual quality score. Review every scene pair.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: {len(results)} scene pairs, {len(missing)} missing")
    return 1 if args.require_scenes and missing else 0

if __name__ == "__main__":
    raise SystemExit(main())
