"""Compare exemplar and text prompting on PerSeg (40 objects, first image = exemplar)."""

import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from exemplar_match import Match
from features import DinoFeatures, SamFeatures
from ov_detect import TextDetector
from pipeline import ExemplarSegmenter, load_image
from segment import Segmenter, iou, mask_to_box

MAX_SIDE = 1024  # SAM's own input size; larger images only cost time


def load_pair(root: Path, name: str, index: str) -> tuple[np.ndarray, np.ndarray]:
    image = load_image(root / "Images" / name / f"{index}.jpg")
    mask = cv2.imread(str(root / "Annotations" / name / f"{index}.png")).max(axis=2) > 0
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return image, mask


def on_object(found: Match, mask: np.ndarray) -> bool:
    x, y = found.positive
    return bool(mask[y, x])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="PerSeg folder with Images/ and Annotations/")
    parser.add_argument("--per-object", action="store_true")
    parser.add_argument("--limit", type=int, help="only the first N objects, for a quick check")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = Segmenter(device=device)
    encoders = [SamFeatures(sam), DinoFeatures(device=device)]
    detector = TextDetector(device=device)
    results: dict[str, dict[str, list[float]]] = {}
    hits: dict[str, list[bool]] = {e.name: [] for e in encoders}

    def record(method: str, name: str, value: float) -> None:
        results.setdefault(method, {}).setdefault(name, []).append(value)

    start = time.time()
    names = sorted(p.name for p in (args.root / "Annotations").iterdir() if p.is_dir())
    names = names[: args.limit]
    for name in names:
        prompt = re.sub(r"\d+$", "", name).replace("_", " ")
        reference, *targets = sorted(
            p.stem for p in (args.root / "Annotations" / name).glob("*.png")
        )
        pairs = [load_pair(args.root, name, t) for t in targets]
        ref_image, ref_mask = load_pair(args.root, name, reference)

        for encoder in encoders:
            model = ExemplarSegmenter(sam, encoder)
            for tune in (False, True):
                model.fit(ref_image, mask=ref_mask, tune=tune)
                for image, truth in pairs:
                    for refine in (False, True):
                        mask, found = model.segment(image, refine)
                        label = f"{encoder.name}{' + scale weights' if tune else ''}"
                        record(f"{label}{' + refine' if refine else ''}", name, iou(mask, truth))
                    if not tune:
                        hits[encoder.name].append(on_object(found, truth))

        for image, truth in pairs:
            found = detector.detect(image, prompt)
            mask = sam.from_box(image, found[0].box) if found else np.zeros_like(truth)
            record("text (YOLO-World box)", name, iou(mask, truth))
            record(
                "upper bound (true box)", name, iou(sam.from_box(image, mask_to_box(truth)), truth)
            )

    print(f"{len(names)} objects, {len(hits['sam'])} test images, {time.time() - start:.0f} s\n")
    print("| method | mIoU | images with IoU > 0.5 |\n|---|---|---|")
    for method, per_object in results.items():
        values = np.concatenate(list(per_object.values()))
        mean = np.mean([np.mean(v) for v in per_object.values()])
        print(f"| {method} | {100 * mean:.1f} | {100 * (values > 0.5).mean():.0f}% |")
    for name, h in hits.items():
        print(f"\nBest-match point lands on the object, {name}: {100 * np.mean(h):.0f}%", end="")
    print()
    if args.per_object:
        columns = ["sam + refine", "dino + refine", "text (YOLO-World box)"]
        print("\n| object | " + " | ".join(columns) + " |\n|---|---|---|---|")
        for name in names:
            cells = [f"{100 * np.mean(results[c][name]):.0f}" for c in columns]
            print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
