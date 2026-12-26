"""MobileSAM wrapper: prompts in, one binary mask out."""

import urllib.request
from pathlib import Path

import numpy as np
import torch

WEIGHTS_URL = "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "mobile_sam.pt"


def mask_to_box(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


class Segmenter:
    def __init__(self, checkpoint: Path = WEIGHTS, device: str = "cpu"):
        from mobile_sam import SamPredictor, sam_model_registry

        if not checkpoint.exists():
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(WEIGHTS_URL, checkpoint)
        model = sam_model_registry["vit_t"](checkpoint=str(checkpoint)).to(device).eval()
        self.predictor = SamPredictor(model)
        self._image_id = None

    def set_image(self, image: np.ndarray) -> None:
        """Encode an RGB image. Repeated calls with the same array are free."""
        if self._image_id is not image:
            self.predictor.set_image(image)
            self._image_id = image

    def predict(self, points=None, labels=None, box=None, logits=None):
        """Return (3 masks, 3 predicted IoUs, 3 low-resolution logits)."""
        return self.predictor.predict(
            point_coords=None if points is None else np.asarray(points, dtype=np.float32),
            point_labels=None if labels is None else np.asarray(labels),
            box=None if box is None else np.asarray(box, dtype=np.float32),
            mask_input=logits,
            multimask_output=True,
        )

    def from_box(self, image: np.ndarray, box) -> np.ndarray:
        self.set_image(image)
        masks, scores, _ = self.predict(box=box)
        return masks[scores.argmax()]

    def from_points(self, image, points, labels, refine: bool = True) -> np.ndarray:
        """Points -> mask, then PerSAM's two-step refinement (mask prompt, mask + box prompt)."""
        self.set_image(image)
        masks, scores, logits = self.predict(points, labels)
        best = scores.argmax()
        if not refine:
            return masks[best]
        for use_box in (False, True):
            if not masks[best].any():
                break
            box = mask_to_box(masks[best]) if use_box else None
            masks, scores, logits = self.predict(points, labels, box, logits[best][None])
            best = scores.argmax()
        return masks[best]


def fit_scale_weights(
    logits: np.ndarray, target: np.ndarray, steps: int = 300, lr: float = 0.05
) -> np.ndarray:
    """PerSAM-F: learn how to mix SAM's three mask scales on the exemplar.

    `logits` is (3, H, W), `target` the exemplar mask on the same grid. Only two numbers are
    trained; the third weight is 1 - w1 - w2, and all start at 1/3 as in the paper.
    """
    x = torch.from_numpy(logits).float()
    y = torch.from_numpy(target).float()
    w = torch.full((2,), 1 / 3, requires_grad=True)
    optimizer = torch.optim.AdamW([w], lr=lr, weight_decay=0)
    for _ in range(steps):
        mixed = (torch.cat([w, 1 - w.sum(0, keepdim=True)])[:, None, None] * x).sum(0)
        p = mixed.sigmoid()
        dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(mixed, y)
        optimizer.zero_grad()
        (dice + bce).backward()
        optimizer.step()
    return torch.cat([w, 1 - w.sum(0, keepdim=True)]).detach().numpy()
