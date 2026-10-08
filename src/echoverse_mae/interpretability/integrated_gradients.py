"""Output-specific volume IG, retaining sign and numerical diagnostics."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class DecodedVolume(nn.Module):
    def __init__(self, model, mean, std, target, median_index=2):
        super().__init__()
        if target not in {"edv", "esv"}:
            raise ValueError("target must be edv or esv")
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError("finite normalization with positive std required")
        self.model = model
        self.mean, self.std = float(mean), float(std)
        self.target, self.median_index = target, median_index

    def forward(self, video):
        return self.model(video)[f"{self.target}_q"][:, self.median_index] * self.std + self.mean


def make_baseline(clip, name):
    if name == "black":
        return torch.zeros_like(clip)
    if name == "temporal_mean":
        return clip.mean(dim=2, keepdim=True).expand_as(clip).clone()
    raise ValueError("baseline must be black or temporal_mean")


def aggregate_tubelets(attribution, tubelet):
    """Signed sums and absolute mass, in mL, over each input tubelet."""
    channels, length, height, width = attribution.shape
    time_patch, height_patch, width_patch = tubelet
    if length % time_patch or height % height_patch or width % width_patch:
        raise ValueError("input attribution does not divide into tubelets")
    shaped = attribution.reshape(channels, length // time_patch, time_patch,
                                 height // height_patch, height_patch, width // width_patch, width_patch)
    return shaped.sum(axis=(0, 2, 4, 6)), np.abs(shaped).sum(axis=(0, 2, 4, 6))


def attribute_volume(model, clip, baseline, mean, std, target, median_index=2,
                     steps=32, internal_batch_size=1, atol_ml=0.05, rtol=0.01):
    from captum.attr import IntegratedGradients

    if model.training:
        raise ValueError("IG requires model.eval()")
    if clip.ndim != 5 or clip.shape[0] != 1 or baseline.shape != clip.shape:
        raise ValueError("one clip and matching baseline required")
    if clip.dtype != torch.float32 or baseline.dtype != torch.float32:
        raise ValueError("IG requires float32 inputs")
    if steps < 2 or internal_batch_size < 1:
        raise ValueError("steps >= 2 and internal_batch_size >= 1 required")
    if not torch.isfinite(clip).all() or not torch.isfinite(baseline).all():
        raise ValueError("nonfinite input or baseline")
    output = DecodedVolume(model, mean, std, target, median_index)
    integrator = IntegratedGradients(output)
    with torch.enable_grad(), torch.autocast(device_type=clip.device.type, enabled=False):
        coarse, coarse_delta = integrator.attribute(
            clip, baselines=baseline, n_steps=steps, method="gausslegendre",
            internal_batch_size=internal_batch_size, return_convergence_delta=True)
        fine, fine_delta = integrator.attribute(
            clip, baselines=baseline, n_steps=2 * steps, method="gausslegendre",
            internal_batch_size=internal_batch_size, return_convergence_delta=True)
    with torch.no_grad():
        input_value, baseline_value = float(output(clip).item()), float(output(baseline).item())
    coarse_array = coarse.detach().cpu().numpy()[0]
    fine_array = fine.detach().cpu().numpy()[0]
    difference = input_value - baseline_value
    residual = float(fine_array.sum(dtype=np.float64) - difference)
    stability = float(np.abs(fine_array - coarse_array).sum(dtype=np.float64)
                      / max(np.abs(fine_array).sum(dtype=np.float64), 1e-12))
    diagnostics = {
        "target": target, "units": "mL", "input_output_ml": input_value,
        "baseline_output_ml": baseline_value, "output_difference_ml": difference,
        "attribution_sum_ml": float(fine_array.sum(dtype=np.float64)),
        "completeness_residual_ml": residual,
        "captum_delta_ml": float(fine_delta.item()), "coarse_delta_ml": float(coarse_delta.item()),
        "coarse_steps": steps, "fine_steps": 2 * steps, "relative_l1_change": stability,
        "completeness_pass": bool(abs(residual) <= atol_ml + rtol * abs(difference)),
        "step_stability_pass": bool(stability <= 0.05),
        "completeness_atol_ml": atol_ml, "completeness_rtol": rtol,
        "method": "gausslegendre", "precision": "float32; autocast disabled",
    }
    return fine_array, diagnostics