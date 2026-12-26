"""Learn an object from one photo and segment it in others.

python demo.py mug_1.jpg mug_2.jpg mug_3.jpg --point 640,480
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))
from features import DinoFeatures, SamFeatures
from pipeline import ExemplarSegmenter, load_image
from segment import Segmenter


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.astype(np.float32)
    out[mask] = 0.45 * out[mask] + 0.55 * np.array([42, 120, 214])
    return out.astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reference", help="photo that shows the object")
    parser.add_argument("targets", nargs="+", help="photos to search")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--point", help="x,y on the object")
    where.add_argument("--box", help="x0,y0,x1,y1 around the object")
    parser.add_argument("--features", choices=("dino", "sam"), default="dino")
    parser.add_argument("--out", default="result.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = Segmenter(device=device)
    encoder = SamFeatures(sam) if args.features == "sam" else DinoFeatures(device=device)
    model = ExemplarSegmenter(sam, encoder)

    def numbers(text):
        return [float(v) for v in text.split(",")] if text else None

    reference = load_image(args.reference)
    point, box = numbers(args.point), numbers(args.box)
    h, w = reference.shape[:2]
    if point and not (0 <= point[0] < w and 0 <= point[1] < h):
        parser.error(f"--point is outside the image, which is {w}x{h}")
    model.fit(reference, point=point, box=box, tune=True)

    # The exemplar panel shows what was learned. If it is not your object, move the prompt.
    panels = [("exemplar", overlay(reference, model.mask), point)]
    for path in args.targets:
        image = load_image(path)
        mask, found = model.segment(image, refine=False)  # best setting on PerSeg
        panels.append((Path(path).name, overlay(image, mask), found.positive))
    size = (4 * len(panels), 4)
    fig, axes = plt.subplots(1, len(panels), figsize=size, squeeze=False, layout="constrained")
    for ax, (title, image, point) in zip(axes[0], panels, strict=True):
        ax.imshow(image)
        if point:
            ax.plot(*point, "*", color="#eda100", markersize=14, markeredgecolor="white")
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(args.out, dpi=120)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
