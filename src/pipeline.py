"""One-shot segmentation: learn an object from one image, segment it in others."""

import cv2
import numpy as np
import torch

from exemplar_match import Match, extract_embedding, match
from segment import Segmenter, fit_scale_weights, mask_to_box


def load_image(path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class ExemplarSegmenter:
    def __init__(self, segmenter: Segmenter, encoder):
        self.segmenter = segmenter
        self.encoder = encoder
        self.embedding: torch.Tensor | None = None
        self.weights: np.ndarray | None = None
        self.mask: np.ndarray | None = None  # exemplar mask, useful to check the prompt

    def fit(self, image: np.ndarray, mask=None, box=None, point=None, tune: bool = False) -> None:
        """Learn the object from a mask, a box or a single (x, y) point.

        With `tune`, also learn the PerSAM-F scale weights.
        """
        if mask is None:
            if box is not None:
                mask = self.segmenter.from_box(image, box)
            elif point is not None:
                mask = self.segmenter.from_points(image, [point], [1])
            else:
                raise ValueError("Give a mask, a box or a point")
        self.mask = mask
        features = self.encoder(image)
        self.embedding = extract_embedding(features, mask)
        self.weights = None
        if tune:
            found = match(features, self.embedding, image.shape[:2])
            logits = self._scales(image, found)
            small = cv2.resize(
                mask.astype(np.float32), logits.shape[:0:-1], interpolation=cv2.INTER_AREA
            )
            self.weights = fit_scale_weights(logits, (small > 0.5).astype(np.float32))

    def _scales(self, image: np.ndarray, found: Match) -> np.ndarray:
        """Logits of SAM's three mask scales, without the padded area."""
        self.segmenter.set_image(image)
        _, _, logits = self.segmenter.predict([found.positive, found.negative], [1, 0])
        size = self.segmenter.predictor.model.image_encoder.img_size
        h, w = self.segmenter.predictor.input_size
        grid = logits.shape[-1]
        return logits[:, : round(h / size * grid), : round(w / size * grid)]

    def segment(self, image: np.ndarray, refine: bool = True) -> tuple[np.ndarray, Match]:
        if self.embedding is None:
            raise RuntimeError("Call fit() first")
        found = match(self.encoder(image), self.embedding, image.shape[:2])
        points, labels = [found.positive, found.negative], [1, 0]
        if self.weights is None:
            return self.segmenter.from_points(image, points, labels, refine), found

        mixed = np.tensordot(self.weights, self._scales(image, found), axes=1)
        mask = cv2.resize(mixed.astype(np.float32), image.shape[1::-1]) > 0
        if refine and mask.any():
            self.segmenter.set_image(image)
            masks, scores, _ = self.segmenter.predict(points, labels, mask_to_box(mask))
            mask = masks[scores.argmax()]
        return mask, found
