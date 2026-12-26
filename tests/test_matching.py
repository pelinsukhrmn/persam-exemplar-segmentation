import numpy as np
import pytest
import torch

from exemplar_match import extract_embedding, match
from pipeline import ExemplarSegmenter
from segment import fit_scale_weights, iou, mask_to_box


def scene(top, left, grid=16):
    """Feature map with background vector e0 and a 4x4 object with vector e1."""
    features = torch.zeros(3, grid, grid)
    features[0] = 1
    features[:, top : top + 4, left : left + 4] = torch.tensor([0.0, 1.0, 0.0])[:, None, None]
    mask = np.zeros((grid * 10, grid * 10), dtype=bool)
    mask[top * 10 : (top + 4) * 10, left * 10 : (left + 4) * 10] = True
    return features, mask


def test_match_finds_the_moved_object():
    features, mask = scene(2, 3)
    embedding = extract_embedding(features, mask)
    assert torch.allclose(embedding, torch.tensor([0.0, 1.0, 0.0]))
    target, target_mask = scene(9, 10)
    found = match(target, embedding, target_mask.shape)
    assert target_mask[found.positive[1], found.positive[0]]
    assert not target_mask[found.negative[1], found.negative[0]]
    assert found.similarity.shape == target_mask.shape


def test_tiny_object_still_gives_an_embedding():
    features, _ = scene(2, 3)
    mask = np.zeros((160, 160), dtype=bool)
    mask[22, 33] = True
    assert extract_embedding(features, mask).norm() == pytest.approx(1)


def test_empty_mask_is_rejected():
    features, mask = scene(2, 3)
    with pytest.raises(ValueError):
        extract_embedding(features, np.zeros_like(mask))


def test_iou_and_box():
    a = np.zeros((10, 10), dtype=bool)
    b = a.copy()
    a[2:4, 2:6] = True
    b[2:4, 4:8] = True
    assert iou(a, b) == pytest.approx(4 / 12)
    assert iou(a, a) == 1
    assert mask_to_box(a).tolist() == [2, 2, 5, 3]


def test_scale_weights_prefer_the_correct_scale():
    target = np.zeros((32, 32), dtype=np.float32)
    target[8:24, 8:24] = 1
    logits = np.stack([-5 * np.ones((32, 32)), 10 * target - 5, 5 * np.ones((32, 32))])
    weights = fit_scale_weights(logits, target)
    assert weights.sum() == pytest.approx(1)
    assert iou(np.tensordot(weights, logits, axes=1) > 0, target) == 1


def test_segment_before_fit_fails():
    with pytest.raises(RuntimeError):
        ExemplarSegmenter(None, None).segment(np.zeros((4, 4, 3)))
