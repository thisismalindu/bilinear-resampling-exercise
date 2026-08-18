"""Run a controlled nearest-neighbour versus bilinear comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from resample import bilinear, nearest_neighbour


def image_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    difference = reference.astype(np.float64) - candidate.astype(np.float64)
    mae = float(np.abs(difference).mean())
    rmse = float(np.sqrt(np.mean(difference**2)))
    psnr = float(20 * np.log10(255 / rmse)) if rmse else float("inf")
    return {"mae": mae, "rmse": rmse, "psnr_db": psnr}


def make_sheet(images: list[tuple[str, np.ndarray]], output_path: Path) -> None:
    """Make a labelled 2x2 contact sheet without using a resize operation."""
    thumbnail_width, thumbnail_height = 400, 300
    label_height, gap = 32, 12
    canvas = Image.new("RGB", (thumbnail_width * 2 + gap * 3, (thumbnail_height + label_height) * 2 + gap * 3), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, pixels) in enumerate(images):
        thumb = bilinear(pixels, thumbnail_height, thumbnail_width)
        column, row = index % 2, index // 2
        left = gap + column * (thumbnail_width + gap)
        top = gap + row * (thumbnail_height + label_height + gap)
        canvas.paste(Image.fromarray(thumb), (left, top))
        draw.text((left, top + thumbnail_height + 7), label, fill="black")
    canvas.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Input image path")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--reduction", type=float, default=0.5, help="Downsample factor before reconstruction")
    args = parser.parse_args()
    if not 0 < args.reduction < 1:
        raise ValueError("--reduction must be greater than 0 and less than 1.")

    original = np.asarray(Image.open(args.input).convert("RGB"))
    height, width = original.shape[:2]
    small_height = max(1, round(height * args.reduction))
    small_width = max(1, round(width * args.reduction))

    # Both reconstructions use exactly the same reduced input image.
    reduced = bilinear(original, small_height, small_width)
    nearest = nearest_neighbour(reduced, height, width)
    linear = bilinear(reduced, height, width)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(reduced).save(args.output_dir / "reduced_input.png")
    Image.fromarray(nearest).save(args.output_dir / "nearest_reconstruction.png")
    Image.fromarray(linear).save(args.output_dir / "bilinear_reconstruction.png")
    make_sheet(
        [
            ("Original reference", original),
            (f"Reduced input ({small_width} x {small_height})", reduced),
            ("Nearest-neighbour reconstruction", nearest),
            ("Bilinear reconstruction", linear),
        ],
        args.output_dir / "comparison.png",
    )

    summary = {
        "input": str(args.input),
        "original_size": {"width": width, "height": height},
        "reduced_size": {"width": small_width, "height": small_height},
        "reduction_factor": args.reduction,
        "nearest_neighbour": image_metrics(original, nearest),
        "bilinear": image_metrics(original, linear),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
