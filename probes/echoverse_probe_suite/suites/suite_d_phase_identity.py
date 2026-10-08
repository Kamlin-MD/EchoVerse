"""Suite D: classification of a chunk embedding as ED, ES or neither.

Suite B1 is a 16-way softmax over the clip: it identifies the chunk that is
most ED-like relative to the others, so it can succeed on relative comparison
alone. Suite D classifies each chunk independently, testing whether an
individual embedding carries phase identity in absolute terms. A
representation can pass one test and fail the other.

Three design choices, all fixed before the run:

**Class imbalance.** Each clip has one ED, one ES and fourteen other chunks, so
a majority classifier reaches 87.5% accuracy without learning anything. All
scores use balanced accuracy, whose chance level is 1/3, and the loss is
inverse-frequency weighted.

**Boundary chunks.** Chunks adjacent to ED or ES are physiologically close to
ED or ES. By default they are excluded from the "other" class, using the same
``PHASE_EXCLUSION_RADIUS`` as Suite A's control chunks, so the negative class
is unambiguous. ``exclusion_radius: 0`` keeps them as hard negatives. Both
settings are valid; the choice is made in the config before the run.

**Confusion matrix.** Separating an extremum from a non-extremum requires only
that the representation registers a change. Distinguishing ED from ES requires
the direction of the cycle, which is the temporal property of interest.
``ed_es_confusion`` isolates this: it is the share of true phase chunks
assigned to the other phase, and it identifies a representation with phase
salience but no phase identity.

Hypothesis tested
-----------------
Suite B2's soft-extrema weight entropy (reported but not used by any gate)
shows a dissociation that accuracy alone does not. VideoMAE localises ED at
1.0-1.3 bits and ES at 2.6-2.9 bits, close to the 4.0-bit uniform ceiling;
every EchoVerse arm is symmetric to within 0.07 bits. Hard accuracy agrees:
for the VideoMAE arms, ED accuracy is roughly twice ES accuracy.

The proposed explanation is that end-diastole, the maximum-volume frame, is
largely an appearance cue, whereas end-systole requires the contraction to be
tracked to its minimum, a dynamic cue. Generic video pretraining would then
capture the first but not the second, and echo pretraining both.

``ed_minus_es_recall`` measures the same asymmetry with a different head on a
different task. Under this explanation the VideoMAE arms should be strongly
positive on it and the EchoVerse arms near zero. If the arms are instead
symmetric here, the B2 asymmetry is a property of the soft-attention read-out
rather than of the representation, and the explanation does not hold.
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

# Matches suite_a_context.PHASE_EXCLUSION_RADIUS: a chunk this close to ED or ES
# is treated as carrying phase, so it cannot serve as a clean negative.
DEFAULT_EXCLUSION_RADIUS = 1

OTHER, ED, ES = 0, 1, 2
N_CLASSES = 3


class PhaseIdentityHead(nn.Module):
    """Per-chunk 3-way classifier. Linear by default, to test whether phase
    identity is linearly decodable rather than merely extractable."""

    def __init__(self, d: int = 768, hidden: int = 256, mlp: bool = False,
                 dropout: float = 0.1):
        super().__init__()
        self.net = (
            nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(hidden, N_CLASSES))
            if mlp else nn.Linear(d, N_CLASSES)
        )

    def forward(self, z_btd: torch.Tensor) -> torch.Tensor:
        """(B, T, D) -> (B, T, 3) logits."""
        return self.net(z_btd)


def chunk_labels(ed: torch.Tensor, es: torch.Tensor, t_chunks: int,
                 exclusion_radius: int) -> torch.Tensor:
    """(B, T) labels in {OTHER, ED, ES}, with -100 where the label is ambiguous.

    -100 is torch's ignore index: near-phase chunks are neither a clean positive
    nor a clean negative, so they are removed from the loss and the scoring
    rather than counted as "other".
    """
    b = ed.shape[0]
    idx = torch.arange(t_chunks, device=ed.device).unsqueeze(0).expand(b, -1)
    labels = torch.full_like(idx, OTHER)

    near_ed = (idx - ed.unsqueeze(1)).abs() <= exclusion_radius
    near_es = (idx - es.unsqueeze(1)).abs() <= exclusion_radius
    labels[near_ed | near_es] = -100
    # Assigned after the exclusion so the exact chunks survive their own halo.
    labels.scatter_(1, ed.unsqueeze(1), ED)
    labels.scatter_(1, es.unsqueeze(1), ES)
    return labels


def per_sample_scores(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-study balanced accuracy and its parts, from (B, T, 3) logits."""
    pred = logits.argmax(dim=-1)
    valid = labels != -100
    out: Dict[str, torch.Tensor] = {}

    recalls = []
    for name, cls in (("other", OTHER), ("ed", ED), ("es", ES)):
        is_cls = valid & (labels == cls)
        n = is_cls.sum(dim=1)
        hit = (is_cls & (pred == labels)).sum(dim=1)
        # A study with no chunk of this class contributes nothing to its own
        # balanced accuracy; guarded so the division cannot produce NaN.
        recall = torch.where(n > 0, hit.float() / n.clamp(min=1), torch.zeros_like(n, dtype=torch.float))
        out[f"recall_{name}"] = recall
        recalls.append(torch.stack([recall, (n > 0).float()]))

    stacked = torch.stack(recalls)                     # (3, 2, B)
    present = stacked[:, 1].sum(dim=0).clamp(min=1)
    out["balanced_accuracy"] = stacked[:, 0].sum(dim=0) / present

    # Share of true phase chunks assigned to the other phase.
    phase = valid & ((labels == ED) | (labels == ES))
    swapped = phase & (((labels == ED) & (pred == ES)) | ((labels == ES) & (pred == ED)))
    n_phase = phase.sum(dim=1).clamp(min=1)
    out["ed_es_confusion"] = swapped.sum(dim=1).float() / n_phase

    # Detected as either extremum: phase salience without phase identity.
    as_phase = phase & ((pred == ED) | (pred == ES))
    out["extremum_detected"] = as_phase.sum(dim=1).float() / n_phase

    # ED recall minus ES recall. A positive value reproduces the ED/ES
    # asymmetry seen in Suite B2's weight entropy (see the module docstring),
    # measured independently of B2.
    out["ed_minus_es_recall"] = out["recall_ed"] - out["recall_es"]
    return out


def _probe(caches, ctx) -> "list":
    from collections import defaultdict

    from ..heads import _fit_head
    from .registry import SuiteOutput

    d_cfg = ctx.block("suite_d")
    radius = int(d_cfg.get("exclusion_radius", DEFAULT_EXCLUSION_RADIUS))
    t = ctx.t_chunks

    # Inverse-frequency weights, computed from the label geometry rather than
    # counted from the data: with one ED, one ES and t - 2(2r+1) + 2 others per
    # clip, the majority class would otherwise dominate the gradient.
    n_other = max(t - 2 * (2 * radius + 1), 1)
    weights = torch.tensor([1.0 / n_other, 1.0, 1.0], device=ctx.device)
    weights = weights / weights.sum() * N_CLASSES
    ce = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)

    def loss_fn(head, z, ed, es):
        logits = head(z)
        labels = chunk_labels(ed, es, t, radius)
        return ce(logits.reshape(-1, N_CLASSES), labels.reshape(-1))

    outputs = []
    for head_type in d_cfg.get("heads", ["linear"]):
        head = PhaseIdentityHead(
            d=ctx.embed_dim, hidden=d_cfg.get("hidden_dim", 256),
            mlp=(head_type == "mlp"), dropout=d_cfg.get("dropout", 0.1),
        ).to(ctx.device)
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=d_cfg.get("lr", 1e-3),
            weight_decay=d_cfg.get("weight_decay", 1e-4))
        head = _fit_head(
            head, caches["fit"], caches["inner_val"],
            epochs=d_cfg.get("epochs", 50), patience=d_cfg.get("patience", 10),
            batch_size=ctx.head_batch, optimizer=optimizer, scheduler=None,
            loss_fn=loss_fn,
            generator=torch.Generator().manual_seed(ctx.seed),
            desc=f"{ctx.enc_id} s{ctx.seed} D-{head_type}",
        )

        collected = defaultdict(list)
        with torch.no_grad():
            for z, ed_t, es_t in caches["val"].batches(ctx.head_batch):
                scores = per_sample_scores(head(z), chunk_labels(ed_t, es_t, t, radius))
                for k, v in scores.items():
                    collected[k].extend(v.tolist())
        outputs.append(SuiteOutput(
            head=head_type, per_sample=dict(collected), stems=caches["val"].stems,
            extra={"exclusion_radius": radius, "chance_balanced_accuracy": 1 / N_CLASSES},
        ))
    return outputs
