import numpy as np
import pytest
import torch

from echoverse_mae.inference.curves import pack_window_curves


def test_separate_averages_can_disagree_about_the_curve_maximum():
    curves = torch.tensor([[10., 0., 9.], [0., 10., 9.], [0., 10., 9.]])
    weights = torch.softmax(12 * curves, dim=-1)
    assert int(weights.mean(0).argmax()) != int(curves.mean(0).argmax())
    windows = [{"start": 16 * index, "v_q": curve[None].numpy(),
                "w_ed": torch.softmax(12 * curve, -1)[None].numpy(),
                "w_es": torch.softmax(-12 * curve, -1)[None].numpy()}
               for index, curve in enumerate(curves)]
    packed = pack_window_curves(windows, 4, 3, lambda values: values * 20 + 100)
    np.testing.assert_array_equal(packed["window_starts"], [0, 16, 32])
    assert packed["window_count"] == 3
    np.testing.assert_array_equal(packed["window_w_ed"].argmax(-1),
                                  packed["window_v_latent_q_ml"].argmax(-1))
    np.testing.assert_array_equal(packed["window_w_es"].argmax(-1),
                                  packed["window_v_latent_q_ml"].argmin(-1))


def test_short_clip_padding_does_not_invent_windows():
    window = {"start": 8, "v_q": np.ones((5, 16)),
              "w_ed": np.full((5, 16), 1 / 16), "w_es": np.full((5, 16), 1 / 16)}
    packed = pack_window_curves([window], 2, 3, lambda values: values)
    assert packed["window_v_latent_q_ml"].shape == (3, 5, 16)
    assert np.isnan(packed["window_v_latent_q_ml"][1:]).all()
    assert np.isnan(packed["window_w_ed"][1:]).all()
    np.testing.assert_array_equal(packed["window_starts"], [8, -1, -1])
    with pytest.raises(ValueError):
        pack_window_curves([], 2, 3, lambda values: values)