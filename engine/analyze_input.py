"""Analyze a user-uploaded character 3-view turnaround image via ysm_engine.analyze_ref.

Reads raw image bytes from stdin and prints a compact JSON summary (view count,
estimated Bedrock proportions, and dominant palette hex colors) to stdout.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from ysm_engine.analyze_ref import analyze_reference


def sample_palette(img_path: Path, count: int = 6) -> list[str]:
    with Image.open(img_path) as im:
        rgba = im.convert("RGBA")
        rgba.thumbnail((160, 160))
        arr = np.array(rgba)
    alpha = arr[:, :, 3] > 32
    rgb = arr[:, :, :3].astype(np.float32)
    not_white = np.linalg.norm(255.0 - rgb, axis=2) > 18.0
    fg = arr[alpha & not_white][:, :3]
    if len(fg) < 16:
        return []
    # Quantize into 24-step buckets and pick diverse dominant colors
    quant = (fg // 24) * 24 + 12
    vals, counts = np.unique(quant, axis=0, return_counts=True)
    order = np.argsort(-counts)
    picked: list[tuple[int, int, int]] = []
    for idx in order:
        c = tuple(int(v) for v in vals[idx])
        if all(sum((c[k] - p[k]) ** 2 for k in range(3)) > 1800 for p in picked):
            picked.append(c)
            if len(picked) >= count:
                break
    return [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in picked]


def main():
    raw = sys.stdin.buffer.read()
    if not raw or len(raw) > 8 * 1024 * 1024:
        raise SystemExit("empty or oversized reference image")
    with TemporaryDirectory(prefix="lilyco-ref-") as tmp:
        tmp_dir = Path(tmp)
        ref_path = tmp_dir / "ref.png"
        ref_path.write_bytes(raw)
        report = analyze_reference(ref_path, tmp_dir / "out", target_height_u=34.0)
        views = report.get("views", {})
        front = views.get("ref_front") or next(iter(views.values()), {})
        palette = sample_palette(ref_path, count=6)
        summary = {
            "view_count": len(views),
            "front_width_u": float(front.get("width_u", 12.0)),
            "palette": palette,
            "summary": (
                f"Detected {len(views)} turnaround view(s), "
                f"front silhouette width ~{front.get('width_u', 12.0)} Bedrock units, "
                f"dominant colors: {', '.join(palette) if palette else 'n/a'}."
            ),
        }
        sys.stdout.write(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
