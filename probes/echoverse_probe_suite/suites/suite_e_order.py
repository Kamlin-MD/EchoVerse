"""Suite E: can a read-out recover which of two chunks came first?

The answer is very nearly guaranteed to be yes, and that is not the point. The
encoder is handed a fixed sinusoidal positional code, so chunk index is injected
into every token; the original repo's ablation showed the consequence plainly —
switch the code off and ED/ES localisation collapses from 32% to chance.

What the suite is for is the **shape of the gap curve**, because a positional
ramp and a cardiac cycle make opposite predictions about it:

* A **ramp** is monotone. Accuracy rises with the separation ``|i - j|`` and
  never falls, because a wider gap means a larger difference along the ramp.
* A **cycle** wraps. Accuracy should peak near a half period and then *degrade*,
  because chunks a full cycle apart look alike — a representation that has
  genuinely folded time into a loop has thrown away absolute order at long
  range, and that loss is the evidence.

At this cohort's median period of 7.8 chunks the prediction is a peak near gap 4
and a dip near gap 8.

The head is deliberately **antisymmetric**: a single scalar ``f(z) = w·z`` per
chunk, with the pair scored by ``f(z_j) - f(z_i)``. A head over the concatenated
pair could recover absolute position and answer without using order at all;
this one cannot — swapping the pair necessarily flips the sign of its output.

Why the raw condition is not enough
-----------------------------------
The first run of this suite scored **1.000 at every gap for every arm, including
the untrained one**. Completely saturated: no dynamic range, so the gap curve
could not distinguish anything, which was its entire purpose. An untrained
encoder scoring 1.000 is the proof — position alone suffices, and the flat
sinusoid over 3,136 positions is effectively monotone at chunk scale, so nothing
wraps.

So the suite now runs two conditions and reports both:

``raw``
    The embeddings as they are. Expected to saturate; kept because reporting
    only the corrected number would hide that it does.

``residual`` (the one to read)
    The mean embedding at each chunk index, computed **on the fit split only**,
    subtracted from every study. The positional code is added identically to
    every study, so this removes it exactly, along with whatever content is on
    average present at that index. What remains is each study's own deviation,
    and order is recoverable from it only if the encoder represents *this*
    clip's temporal progression.

Outcome, and why this suite no longer discriminates
---------------------------------------------------
Both conditions were run on all eleven arms. **Neither separates anything.**

``raw`` saturates at 1.000 for every arm at every gap. ``residual`` sits at
chance for every arm (0.44-0.54). Removing the per-index mean strips 40% of the
embedding variance for ``echoverse_uniform_90``, 72% for ``echoverse_flow_90``
and **99.9%** for ``echoverse_random`` — an untrained encoder's chunk embeddings
are very nearly the positional code and nothing else.

The residual is not merely misaligned, it is thin: the per-study correlation
between chunk index and the study's own leading component is a median 0.13-0.21
for the EchoVerse arms against 0.70 for ``echoverse_random``, and that inversion
points at edge effects — chunks 0 and 15 have one-sided context — rather than at
content.

So the suite is kept and reported, but **not as a discriminator**. What it
establishes is worth stating on its own: *no globally shared linear temporal
axis survives removal of the positional component, in any encoder tested.* Note
the scope — this is about one direction shared across studies. It does not show
that no temporal structure exists, and Suite C, which analyses each study's
trajectory on its own terms, shows that it plainly does.

Suite C subsumes this suite's intended job. Run E to reproduce the finding, not
to rank encoders.
"""
from __future__ import annotations

import itertools
from typing import Dict, List

import torch
import torch.nn as nn


class OrderHead(nn.Module):
    """A scalar per chunk. Antisymmetry is structural, not learned."""

    def __init__(self, d: int = 768, hidden: int = 256, mlp: bool = False,
                 dropout: float = 0.1):
        super().__init__()
        self.net = (
            nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(hidden, 1))
            if mlp else nn.Linear(d, 1)
        )

    def forward(self, z_btd: torch.Tensor) -> torch.Tensor:
        """(B, T, D) -> (B, T) chunk scores."""
        return self.net(z_btd).squeeze(-1)


def pair_indices(t_chunks: int, device) -> tuple:
    """Every ordered pair i < j, and their separations."""
    i, j = torch.triu_indices(t_chunks, t_chunks, offset=1, device=device)
    return i, j, (j - i)


def pair_logits(scores: torch.Tensor, i: torch.Tensor,
                j: torch.Tensor) -> torch.Tensor:
    """(B, P) score for "j comes after i", antisymmetric by construction."""
    return scores[:, j] - scores[:, i]


def per_sample_scores(scores: torch.Tensor, i: torch.Tensor, j: torch.Tensor,
                      gaps: torch.Tensor,
                      report_gaps: List[int]) -> Dict[str, torch.Tensor]:
    """Per-study order accuracy overall and at each reported separation."""
    correct = (pair_logits(scores, i, j) > 0).float()
    out = {"order_acc": correct.mean(dim=1)}
    for g in report_gaps:
        sel = gaps == g
        if sel.any():
            out[f"order_acc_gap{g}"] = correct[:, sel].mean(dim=1)
    return out


def position_means(cache) -> torch.Tensor:
    """(T, D) mean embedding at each chunk index across studies.

    Taken from the fit split alone. Computing it on the scored split would let
    the correction be fitted to the data it is later evaluated on.
    """
    return cache.z.mean(dim=0)


def residualise(cache, means: torch.Tensor):
    """A copy of *cache* with the per-index mean removed from every study."""
    from ..heads import EmbeddingCache

    return EmbeddingCache(cache.z - means.unsqueeze(0), cache.ed, cache.es,
                          cache.stems)


def _probe(caches, ctx) -> "list":
    from collections import defaultdict

    from ..heads import _fit_head
    from .registry import SuiteOutput

    e_cfg = ctx.block("suite_e")
    t = ctx.t_chunks
    i, j, gaps = pair_indices(t, ctx.device)
    # Reported separations. The default spans a half period to beyond a full one
    # at this cohort's median, which is where a ramp and a cycle disagree.
    report_gaps = [int(g) for g in e_cfg.get("report_gaps", [1, 2, 4, 6, 8, 12])]
    bce = nn.BCEWithLogitsLoss()

    def loss_fn(head, z, ed, es):
        # Target is 1 everywhere: j is after i by construction, so the head has
        # to learn the direction rather than a class balance.
        logits = pair_logits(head(z), i, j)
        return bce(logits, torch.ones_like(logits))

    means = position_means(caches["fit"])
    conditions = {
        "residual": {k: residualise(v, means) for k, v in caches.items()},
        "raw": caches,
    }
    wanted = e_cfg.get("conditions", ["residual", "raw"])

    outputs = []
    for condition, head_type in itertools.product(wanted,
                                                  e_cfg.get("heads", ["linear"])):
        cond_caches = conditions[condition]
        label = head_type if condition == "residual" else f"{head_type}_{condition}"
        head = OrderHead(d=ctx.embed_dim, hidden=e_cfg.get("hidden_dim", 256),
                         mlp=(head_type == "mlp"),
                         dropout=e_cfg.get("dropout", 0.1)).to(ctx.device)
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=e_cfg.get("lr", 1e-3),
            weight_decay=e_cfg.get("weight_decay", 1e-4))
        head = _fit_head(
            head, cond_caches["fit"], cond_caches["inner_val"],
            epochs=e_cfg.get("epochs", 50), patience=e_cfg.get("patience", 10),
            batch_size=ctx.head_batch, optimizer=optimizer, scheduler=None,
            loss_fn=loss_fn,
            generator=torch.Generator().manual_seed(ctx.seed),
            desc=f"{ctx.enc_id} s{ctx.seed} E-{label}",
        )

        collected = defaultdict(list)
        with torch.no_grad():
            for z, _ed, _es in cond_caches["val"].batches(ctx.head_batch):
                for k, v in per_sample_scores(head(z), i, j, gaps, report_gaps).items():
                    collected[k].extend(v.tolist())
        outputs.append(SuiteOutput(
            head=label, per_sample=dict(collected),
            stems=cond_caches["val"].stems,
            extra={"chance": 0.5, "n_pairs": int(len(i)), "condition": condition},
        ))
    return outputs
