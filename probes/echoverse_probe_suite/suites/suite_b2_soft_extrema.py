"""Suite B2: Soft Extrema Probe.

Tests whether pretrained embeddings form a latent temporal geometry
where soft-weighted extrema align with ED/ES positions.
"""
from __future__ import annotations
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScalarHead(nn.Module):
    """
    Shared scalar head: s_t = MLP(z_t).
    
    Produces a single scalar per chunk representing a "phase score":
    - High (+) at ED (maximum volume)
    - Low (-) at ES (minimum volume)
    """
    
    def __init__(self, d: int = 768, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # Initialize final layer with small weights for stable training
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)
        nn.init.zeros_(self.net[-1].bias)
    
    def forward(self, z_btD: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_btD: Per-chunk embeddings (B, T, D)
            
        Returns:
            Scalar scores (B, T)
        """
        return self.net(z_btD).squeeze(-1)


def soft_weights(
    s_bt: torch.Tensor,
    alpha: float = 5.0,
) -> Dict[str, torch.Tensor]:
    """
    Compute soft extrema weights from scalar scores.
    
    Args:
        s_bt: Scalar scores (B, T)
        alpha: Temperature parameter (higher = sharper peaks)
        
    Returns:
        Dict with:
        - w_ed: ED weights (B, T) - peaks at max(s)
        - w_es: ES weights (B, T) - peaks at min(s)
    """
    return {
        "w_ed": F.softmax(alpha * s_bt, dim=-1),
        "w_es": F.softmax(-alpha * s_bt, dim=-1),
    }


def expected_index(w: torch.Tensor) -> torch.Tensor:
    """
    Compute expected index from soft weights.
    
    Args:
        w: Soft weights (B, T)
        
    Returns:
        Expected index (B,) as continuous value
    """
    T = w.shape[-1]
    idx = torch.arange(T, device=w.device, dtype=w.dtype).view(1, T)
    return (w * idx).sum(dim=-1)


def entropy_bits(w: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute entropy of soft weights in bits.
    
    Args:
        w: Soft weights (B, T)
        eps: Small constant for numerical stability
        
    Returns:
        Entropy (B,) in bits
    """
    return -(w * w.clamp_min(eps).log2()).sum(dim=-1)


@torch.no_grad()
def eval_soft_extrema_per_sample(
    w_ed: torch.Tensor,
    w_es: torch.Tensor,
    ed_target: torch.Tensor,
    es_target: torch.Tensor,
    k: int = 3,
) -> Dict[str, np.ndarray]:
    """
    Per-study soft-extrema outcomes, for sample-weighted aggregation.

    One value per study rather than a batch mean, so every study carries equal
    weight and the caller can bootstrap over studies. See
    ``echoverse_probe_suite.stats``.

    Args:
        w_ed: (B, T) ED soft weights
        w_es: (B, T) ES soft weights
        ed_target: (B,) ground truth ED chunk indices
        es_target: (B,) ground truth ES chunk indices
        k: Top-k tolerance for the accuracy indicators

    Returns:
        Dict of (B,) float arrays covering, for each of ED and ES, the absolute
        error of the soft expected index, the weight entropy in bits, and the
        argmax and top-k hit indicators.
    """
    def np_(t: torch.Tensor) -> np.ndarray:
        return t.detach().float().cpu().numpy()

    out: Dict[str, np.ndarray] = {}
    for name, w, target in (("ed", w_ed, ed_target), ("es", w_es, es_target)):
        expected = expected_index(w)
        topk = w.topk(k, dim=-1).indices
        out[f"{name}_mae"] = np_((expected - target.float()).abs())
        out[f"{name}_entropy_bits"] = np_(entropy_bits(w))
        out[f"{name}_argmax_acc"] = np_(w.argmax(dim=-1) == target)
        out[f"{name}_top{k}_acc"] = np_((topk == target.unsqueeze(-1)).any(dim=-1))

    out["combined_mae"] = 0.5 * (out["ed_mae"] + out["es_mae"])
    return out


def argmax_acc(w: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute argmax accuracy.
    
    Args:
        w: Soft weights (B, T)
        target: Ground truth indices (B,)
        
    Returns:
        Accuracy as float
    """
    return (w.argmax(dim=-1) == target).float().mean().item()


def top_k_acc(w: torch.Tensor, target: torch.Tensor, k: int = 3) -> float:
    """
    Compute top-k accuracy.
    
    Args:
        w: Soft weights (B, T)
        target: Ground truth indices (B,)
        k: Number of top predictions to consider
        
    Returns:
        Top-k accuracy as float
    """
    top_k_indices = w.topk(k, dim=-1).indices
    return (top_k_indices == target.unsqueeze(-1)).any(dim=-1).float().mean().item()

# ── Registry adapter ──────────────────────────────────────────────────────

def _probe(caches, ctx) -> "list":
    """One shared scalar read-out, scored by where its soft extrema land."""
    from collections import defaultdict

    from ..heads import _fit_head
    from .registry import SuiteOutput

    b2 = ctx.block("suite_b2")
    alpha_soft = float(b2.get("alpha", 5.0))
    epochs = b2.get("epochs", 30)

    def b2_loss(head, z, ed, es, _a=alpha_soft):
        w = soft_weights(head(z), alpha=_a)
        return ((expected_index(w["w_ed"]) - ed.float()).abs().mean()
                + (expected_index(w["w_es"]) - es.float()).abs().mean())

    head = ScalarHead(d=ctx.embed_dim, hidden=b2.get("hidden_dim", 256),
                      dropout=b2.get("dropout", 0.1)).to(ctx.device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=b2.get("lr", 1e-3),
        weight_decay=b2.get("weight_decay", 1e-4))
    head = _fit_head(
        head, caches["fit"], caches["inner_val"],
        epochs=epochs, patience=b2.get("patience", 10),
        batch_size=ctx.head_batch, optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs),
        loss_fn=b2_loss,
        generator=torch.Generator().manual_seed(ctx.seed),
        desc=f"{ctx.enc_id} s{ctx.seed} B2",
    )

    collected = defaultdict(list)
    with torch.no_grad():
        for z, ed_t, es_t in caches["val"].batches(ctx.head_batch):
            w = soft_weights(head(z), alpha=alpha_soft)
            out = eval_soft_extrema_per_sample(w["w_ed"], w["w_es"], ed_t, es_t)
            for k, v in out.items():
                collected[k].extend(v.tolist())
    return [SuiteOutput(head="", per_sample=dict(collected),
                        stems=caches["val"].stems, extra={"alpha": alpha_soft})]
