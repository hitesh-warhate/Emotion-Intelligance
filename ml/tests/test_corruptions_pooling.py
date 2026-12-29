import numpy as np
import pytest
import torch

from ramei_ml.data.corruptions import add_noise, blur_faces, clip_audio, drop_words, occlude_faces
from ramei_ml.models.pooling import AttentiveStatsPooling, lengths_to_mask


def test_corruptions_handle_empty_and_validate_params() -> None:
    rng = np.random.default_rng(0)
    empty_audio = np.zeros(0, dtype=np.float32)
    assert add_noise(empty_audio, 10.0, rng).size == 0

    with pytest.raises(ValueError, match="threshold"):
        clip_audio(np.zeros(10, dtype=np.float32), threshold=0.0)

    empty_crops = np.zeros((0, 16, 16, 3), dtype=np.uint8)
    assert blur_faces(empty_crops).shape == (0, 16, 16, 3)
    assert occlude_faces(empty_crops, rng).shape == (0, 16, 16, 3)

    with pytest.raises(ValueError, match="rate"):
        drop_words("hello world", 1.5, rng)
    with pytest.raises(ValueError, match="rate"):
        drop_words("hello world", -0.1, rng)


def test_pooling_validates_max_len_and_handles_all_masked_rows() -> None:
    with pytest.raises(ValueError, match="max_len"):
        lengths_to_mask(torch.tensor([1, 2]), -1)

    pool = AttentiveStatsPooling(dim=4, hidden=8)
    x = torch.randn(2, 5, 4)
    mask = lengths_to_mask(torch.tensor([0, 3]), max_len=5)
    out = pool(x, mask)
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()
