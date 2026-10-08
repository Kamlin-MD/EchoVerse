import numpy as np
import pytest
import torch

from echoverse_mae.interpretability.study import (
    model_token_grid, select_study_window, validate_head_config,
)
from echoverse_mae.models import EchoVerseViViTQuantileCurveMIL


@pytest.fixture
def model():
    return EchoVerseViViTQuantileCurveMIL(
        tubelet=(2, 8, 8), input_shape=(1, 4, 16, 16), enc_dim=32,
        enc_depth=2, enc_heads=2, enc_mlp=64, head_hidden=16,
        num_quantiles=5, return_pool_weights=True,
    ).eval()


def test_preprocessing_and_fixed_window(model):
    video = np.full((8, 12, 16), 255, dtype=np.uint8)
    clip, indices, score = select_study_window(
        model, video, torch.device("cpu"), frame_indices=[1, 3, 5, 7]
    )
    assert clip.shape == (1, 1, 4, 16, 16)
    assert clip.max() == 1
    assert clip.min() == 0
    assert indices.tolist() == [1, 3, 5, 7]
    assert np.isfinite(score)


@pytest.mark.parametrize("indices", [[0, 1], [0, 2, 4, 8], [0, 0, 1, 2], [0., 1., 2., 3.]])
def test_invalid_windows(model, indices):
    with pytest.raises(ValueError, match="frame_indices"):
        select_study_window(model, np.zeros((8, 16, 16)), "cpu", frame_indices=indices)


def test_model_geometry_and_selection(model):
    config = {"token_grid": model_token_grid(model),
              "heads": [{"layer": 1, "head": 1, "gate_weight_norm": 1.0}]}
    assert config["token_grid"]["attention_width"] == 9
    assert validate_head_config(model, config) == "all"
    config["readout"] = {"query_tokens": "patch"}
    assert validate_head_config(model, config) == "patch"
    config["heads"][0]["layer"] = 2
    with pytest.raises(ValueError, match="outside model"):
        validate_head_config(model, config)


def test_automatic_window_uses_model_length(model):
    clip, indices, score = select_study_window(model, np.ones((5, 16, 16)), "cpu")
    assert clip.shape[2] == len(indices) == 4
    assert np.isfinite(score)


def test_short_video_is_rejected(model):
    with pytest.raises(ValueError, match="no 4-frame window"):
        select_study_window(model, np.ones((3, 16, 16)), "cpu")
