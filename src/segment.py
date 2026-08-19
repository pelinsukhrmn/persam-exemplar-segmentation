"""
Thin wrapper around SAM / MobileSAM: given an image + a prompt (point, box,
or mask from exemplar matching), produce a segmentation mask.
"""


def load_model(checkpoint_path: str, device: str = "cpu"):
    """
    TODO: load SAM or MobileSAM from `checkpoint_path`.
    """
    raise NotImplementedError


def segment(model, image_path: str, point=None, box=None) -> "np.ndarray":
    """
    Run segmentation given either a point prompt or a box prompt.
    Returns a binary mask (H x W).
    """
    raise NotImplementedError


def refine_mask(model, image_path: str, coarse_mask) -> "np.ndarray":
    """
    Optional cascaded refinement pass: feed the coarse mask back in as a
    prompt to sharpen boundaries. Mirrors the refinement step used in the
    PerSAM approach.
    """
    raise NotImplementedError
