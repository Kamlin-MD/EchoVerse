import numpy as np
import pytest
import torch
from torch import nn

from echoverse_mae.interpretability.integrated_gradients import (
    DecodedVolume, aggregate_tubelets, attribute_volume, make_baseline,
)

pytest.importorskip("captum")


class LinearVolumes(nn.Module):
    def forward(self, video):
        total = video.flatten(1).sum(1)
        return {"edv_q": total[:, None].expand(-1, 5),
                "esv_q": (-2 * total)[:, None].expand(-1, 5)}


def test_decoded_output_specific_ig_and_completeness():
    model = LinearVolumes().eval()
    clip = torch.ones(1, 1, 4, 4, 4)
    for target, multiplier in (("edv", 3), ("esv", -6)):
        attribution, result = attribute_volume(model, clip, torch.zeros_like(clip), 100, 3, target, steps=4)
        np.testing.assert_allclose(attribution, multiplier, atol=1e-5)
        assert result["completeness_pass"] and result["step_stability_pass"]
        signed, mass = aggregate_tubelets(attribution, (2, 2, 2))
        assert signed.shape == (2, 2, 2)
        assert signed.sum() == pytest.approx(result["output_difference_ml"])
        np.testing.assert_allclose(mass, np.abs(signed))


def test_baseline_and_zero_difference():
    clip = torch.arange(64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    baseline = make_baseline(clip, "temporal_mean")
    torch.testing.assert_close(baseline[:, :, 0], clip.mean(2))
    torch.testing.assert_close(baseline[:, :, 0], baseline[:, :, -1])
    result, diagnostics = attribute_volume(LinearVolumes().eval(), clip, clip.clone(), 0, 1, "edv", steps=4)
    assert np.count_nonzero(result) == 0
    assert diagnostics["completeness_pass"]
    with pytest.raises(ValueError, match="target"):
        DecodedVolume(LinearVolumes(), 0, 1, "ef")


def test_actual_mil_gradient_and_selector_pairing():
    from echoverse_mae.models import EchoVerseViViTQuantileCurveMIL

    torch.manual_seed(42)
    model = EchoVerseViViTQuantileCurveMIL(
        input_shape=(1, 4, 16, 16), tubelet=(2, 8, 8), enc_dim=16, enc_depth=1,
        enc_heads=2, enc_mlp=32, head_hidden=16, return_pool_weights=True,
    ).eval()
    model.requires_grad_(False)
    clip = torch.rand(1, 1, 4, 16, 16)
    attribution, diagnostics = attribute_volume(model, clip, make_baseline(clip, "temporal_mean"),
                                                100, 20, "edv", steps=8)
    assert np.isfinite(attribution).all() and np.abs(attribution).sum() > 0
    assert diagnostics["completeness_pass"]
    with torch.no_grad():
        output = model(clip)
    assert output["w_ed"].argmax(-1).tolist() == output["v_q"].argmax(-1).tolist()
    assert output["w_es"].argmax(-1).tolist() == output["v_q"].argmin(-1).tolist()
