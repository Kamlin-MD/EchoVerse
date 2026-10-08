from __future__ import annotations
import torch


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
    """
    pred: (B, Q)
    target: (B,) or (B,1)
    taus: (Q,) in (0,1)
    Returns mean pinball loss over batch & quantiles.
    """
    if target.ndim == 1:
        target = target[:, None]
    # error: target - pred
    e = target - pred
    # pinball: max(tau*e, (tau-1)*e)
    loss = torch.maximum(taus[None, :] * e, (taus[None, :] - 1.0) * e)
    return loss.mean()


def multi_target_pinball(edv_pred, esv_pred, edv_t, esv_t, taus: torch.Tensor) -> torch.Tensor:
    return pinball_loss(edv_pred, edv_t, taus) + pinball_loss(esv_pred, esv_t, taus)
