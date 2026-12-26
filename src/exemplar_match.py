"""Exemplar matching: one object in one image -> its location in another image."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Match:
    similarity: np.ndarray  # (H, W) cosine similarity at image resolution
    positive: tuple[int, int]  # (x, y) most similar pixel
    negative: tuple[int, int]  # (x, y) least similar pixel


def mask_to_grid(mask: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Share of each feature cell covered by the mask."""
    return cv2.resize(mask.astype(np.float32), grid[::-1], interpolation=cv2.INTER_AREA)


def extract_embedding(features: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    """Average the (C, H, W) features under the object mask into one unit vector."""
    weights = torch.from_numpy(mask_to_grid(mask, features.shape[1:])).to(features)
    if weights.sum() == 0:
        raise ValueError("The exemplar mask is empty")
    # Border cells mix object and background. Skip them unless the object is tiny.
    inside = (weights > 0.5).to(features)
    weights = inside if inside.sum() > 0 else weights
    embedding = (features * weights).sum(dim=(1, 2)) / weights.sum()
    return F.normalize(embedding, dim=0)


def match(features: torch.Tensor, embedding: torch.Tensor, image_size: tuple[int, int]) -> Match:
    """Compare every location of a target image with the exemplar embedding."""
    similarity = torch.einsum("chw,c->hw", F.normalize(features, dim=0), embedding)
    full = (
        F.interpolate(
            similarity[None, None].float(), size=image_size, mode="bilinear", align_corners=False
        )[0, 0]
        .cpu()
        .numpy()
    )
    y, x = np.unravel_index(full.argmax(), full.shape)
    y0, x0 = np.unravel_index(full.argmin(), full.shape)
    return Match(full, (int(x), int(y)), (int(x0), int(y0)))
