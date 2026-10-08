"""Suite B1: ED/ES Chunk Discriminator.

Trains linear/MLP classifiers to predict which chunk contains ED/ES.
"""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn


class ChunkClassifier(nn.Module):
    """
    Per-chunk scoring head for ED/ES localization.
    
    Input: (B, T, D) chunk embeddings
    Output: (B, T) logits (one score per chunk)
    """
    
    def __init__(
        self,
        d: int = 768,
        hidden: int = 256,
        n_classes: int = 16,
        mlp: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_classes = n_classes
        
        if mlp:
            self.net = nn.Sequential(
                nn.Linear(d, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),  # Score per chunk
            )
        else:
            self.net = nn.Linear(d, 1)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, T, D) chunk embeddings
            
        Returns:
            (B, T) logits for chunk selection
        """
        return self.net(z).squeeze(-1)  # (B, T)


class EDESClassifier(nn.Module):
    """Combined ED + ES classifier with shared or separate heads."""
    
    def __init__(
        self,
        d: int = 768,
        hidden: int = 256,
        n_classes: int = 16,
        mlp: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ed_head = ChunkClassifier(d, hidden, n_classes, mlp, dropout)
        self.es_head = ChunkClassifier(d, hidden, n_classes, mlp, dropout)
    
    def forward(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z: (B, T, D) chunk embeddings
            
        Returns:
            ed_logits: (B, T)
            es_logits: (B, T)
        """
        return self.ed_head(z), self.es_head(z)


@torch.no_grad()
def eval_logits_per_sample(
    logits: torch.Tensor,
    target: torch.Tensor,
) -> Dict[str, np.ndarray]:
    """
    Per-study classification outcomes, for sample-weighted aggregation.

    Returning one value per study rather than a batch mean lets the caller
    weight every study equally regardless of where batch boundaries fall, and
    lets it bootstrap over studies. See ``echoverse_probe_suite.stats``.

    Args:
        logits: (B, T) prediction logits
        target: (B,) ground truth chunk indices

    Returns:
        Dict of (B,) float arrays: ``top1`` and ``top3`` are 0/1 indicators,
        ``soft_pm1``/``soft_pm2`` are within-tolerance indicators, and ``mae``
        is the absolute chunk error.
    """
    pred = logits.argmax(dim=-1)
    diff = (pred - target).abs()

    if logits.shape[-1] >= 3:
        top3_indices = logits.topk(3, dim=-1).indices
        top3 = (top3_indices == target.unsqueeze(-1)).any(dim=-1)
    else:
        top3 = pred == target

    def np_(t: torch.Tensor) -> np.ndarray:
        return t.detach().float().cpu().numpy()

    return {
        "top1": np_(pred == target),
        "top3": np_(top3),
        "soft_pm1": np_(diff <= 1),
        "soft_pm2": np_(diff <= 2),
        "mae": np_(diff),
    }


@torch.no_grad()
def eval_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    n_classes: int = 16,
) -> Dict[str, float]:
    """
    Batch-mean chunk classification metrics.

    Retained for callers that want a single batch summary. The probe runner uses
    :func:`eval_logits_per_sample` instead, because averaging batch means
    over-weights a short final batch.

    Args:
        logits: (B, T) or (B, n_classes) prediction logits
        target: (B,) ground truth chunk indices

    Returns:
        Dict with top1, top3, soft_pm1, soft_pm2, mae metrics
    """
    per_sample = eval_logits_per_sample(logits, target)
    return {k: float(v.mean()) for k, v in per_sample.items()}

# ── Registry adapter ──────────────────────────────────────────────────────

def _probe(caches, ctx) -> "list":
    """One classifier per configured head, fitted on cached chunk embeddings."""
    from collections import defaultdict

    from ..heads import _fit_head
    from .registry import SuiteOutput

    b1 = ctx.block("suite_b1")
    ce = torch.nn.CrossEntropyLoss()

    def b1_loss(head, z, ed, es, _ce=ce):
        ed_logits, es_logits = head(z)
        return _ce(ed_logits, ed) + _ce(es_logits, es)

    outputs = []
    for head_type in b1.get("heads", ["mlp"]):
        classifier = EDESClassifier(
            d=ctx.embed_dim, hidden=b1.get("hidden_dim", 256),
            n_classes=ctx.t_chunks, mlp=(head_type == "mlp"),
            dropout=b1.get("dropout", 0.1),
        ).to(ctx.device)
        optimizer = torch.optim.AdamW(
            classifier.parameters(), lr=b1.get("lr", 1e-3),
            weight_decay=b1.get("weight_decay", 1e-4),
        )
        # A generator per head, seeded identically, so the linear and MLP arms
        # see the same minibatch order and differ only in capacity. Sharing one
        # generator across heads would let data order confound the comparison.
        classifier = _fit_head(
            classifier, caches["fit"], caches["inner_val"],
            epochs=b1.get("epochs", 50), patience=b1.get("patience", 10),
            batch_size=ctx.head_batch, optimizer=optimizer, scheduler=None,
            loss_fn=b1_loss,
            generator=torch.Generator().manual_seed(ctx.seed),
            desc=f"{ctx.enc_id} s{ctx.seed} B1-{head_type}",
        )

        collected = defaultdict(list)
        with torch.no_grad():
            for z, ed_t, es_t in caches["val"].batches(ctx.head_batch):
                ed_logits, es_logits = classifier(z)
                ed = eval_logits_per_sample(ed_logits, ed_t)
                es = eval_logits_per_sample(es_logits, es_t)
                for k, v in ed.items():
                    collected[f"ed_{k}"].extend(v.tolist())
                for k, v in es.items():
                    collected[f"es_{k}"].extend(v.tolist())
                collected["combined_top1"].extend(
                    (0.5 * (ed["top1"] + es["top1"])).tolist())
        outputs.append(SuiteOutput(head=head_type, per_sample=dict(collected),
                                   stems=caches["val"].stems))
    return outputs
