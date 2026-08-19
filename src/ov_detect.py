"""
Open-vocabulary detection wrapper: text-prompted object detection using
YOLO-World or NanoOWL, for comparison against the exemplar-based approach.
"""


def load_model(model_name: str = "yolo-world", device: str = "cpu"):
    """
    TODO: load YOLO-World or NanoOWL weights.
    """
    raise NotImplementedError


def detect(model, image_path: str, text_prompt: str) -> list:
    """
    Run open-vocabulary detection with a free-text prompt, e.g. "red backpack".

    Returns a list of detections: [{"box": (x0,y0,x1,y1), "score": 0.7,
    "label": "red backpack"}, ...]
    """
    raise NotImplementedError
