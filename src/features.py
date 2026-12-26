"""Dense feature encoders used to find the exemplar object in a new image.

Both return a (C, H, W) map in which location (i, j) covers the same relative area of the
original image, so masks and similarity maps can be resized without extra bookkeeping.
"""

import cv2
import numpy as np
import torch


class SamFeatures:
    """Image embedding of the segmenter itself, as in the PerSAM paper."""

    name = "sam"

    def __init__(self, segmenter):
        self.segmenter = segmenter

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        self.segmenter.set_image(image)
        predictor = self.segmenter.predictor
        # SAM pads the short side to a square. Cut the padding off.
        size = predictor.model.image_encoder.img_size
        h, w = predictor.input_size
        features = predictor.features[0]
        grid = features.shape[-1]
        return features[:, : max(1, round(h / size * grid)), : max(1, round(w / size * grid))]


class DinoFeatures:
    """DINOv2 patch tokens. Self-supervised and much more semantic than SAM features."""

    name = "dino"

    def __init__(self, model_name: str = "facebook/dinov2-small", device: str = "cpu", side=896):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.patch = self.model.config.patch_size
        self.side = side
        self.device = device

    @torch.no_grad()
    def __call__(self, image: np.ndarray) -> torch.Tensor:
        h, w = image.shape[:2]
        scale = self.side / max(h, w)
        rows, cols = (max(1, round(x * scale / self.patch)) for x in (h, w))
        resized = cv2.resize(
            image, (cols * self.patch, rows * self.patch), interpolation=cv2.INTER_AREA
        )
        x = torch.from_numpy(resized).to(self.device).permute(2, 0, 1)[None].float() / 255
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        tokens = self.model(pixel_values=(x - mean) / std).last_hidden_state[0, 1:]
        return tokens.T.reshape(-1, rows, cols)
