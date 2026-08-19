"""
Exemplar-based matching: given one reference image + a point/box marking an
object, extract a feature embedding and use it to locate the same object
(or object class) in new images.

This is a from-scratch, general-purpose re-implementation of the PerSAM
exemplar-conditioning idea for learning purposes — not tied to any specific
project's data or pipeline.
"""

from dataclasses import dataclass


@dataclass
class Exemplar:
    image_path: str
    point: tuple[int, int] | None = None   # (x, y) click point on the object
    box: tuple[int, int, int, int] | None = None  # (x0, y0, x1, y1)


def extract_exemplar_embedding(exemplar: Exemplar, encoder) -> "torch.Tensor":
    """
    Run the image encoder (e.g. SAM's image encoder) on the exemplar image,
    then pool the features at the given point/box to get a single embedding
    representing the target object.

    TODO: implement feature pooling (attention-guided pooling, as in PerSAM,
    or simple masked average pooling as a first pass).
    """
    raise NotImplementedError


def match_in_target(target_image_path: str, exemplar_embedding, encoder) -> dict:
    """
    Run the image encoder on a new (target) image, compute similarity between
    the exemplar embedding and target feature map, and return a coarse
    localization (e.g. a similarity heatmap or a candidate point/box) that
    can be fed into SAM as a prompt.
    """
    raise NotImplementedError
