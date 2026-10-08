"""Suite D: can a chunk embedding be classified as ED, ES, or neither?

Not what Suite B1 measures, and the difference is the point. B1 is a 16-way
softmax *over the clip*: it asks which chunk is most ED-like relative to the
others, so it can succeed on relative comparison alone. Suite D classifies each
chunk on its own — does an individual embedding carry phase identity in
absolute terms? A representation can pass either and fail the other.

Three things this suite has to get right, all of them pre-specified:

**Imbalance.** One ED, one ES and fourteen others per clip, so a majority
classifier scores 87.5% accuracy while learning nothing. Everything here is
scored by *balanced* accuracy, whose chance level is 1/3, and the loss is
inverse-frequency weighted so the head is not simply pushed to the majority.

**The boundary.** Chunks adjacent to ED or ES are physiologically almost ED or
ES. They are excluded from the "other" class by default — the same
``PHASE_EXCLUSION_RADIUS`` Suite A uses for its control chunks — so the negative
class is unambiguous. Set ``exclusion_radius: 0`` to keep them as hard
negatives; both readings are legitimate, but the choice is made in the config
before the run rather than after seeing which looks better.

**The confusion matrix is the result.** Separating "an extremum" from "not an
extremum" only needs the representation to notice that something is happening.
Telling ED *from* ES requires knowing which way the cycle runs, which is the
temporal claim. ``ed_es_confusion`` isolates that: it is the share of true
phase chunks assigned to the *other* phase, and it is where a representation
with phase salience but no phase identity gives itself away.

A prediction this suite is set up to test
-----------------------------------------
Suite B2's soft-extrema weight entropy — reported but never gated, and unread
until now — shows a dissociation the accuracy alone hides. VideoMAE localises ED
at 1.0-1.3 bits and ES at 2.6-2.9, close to the 4.0 uniform ceiling; every
EchoVerse arm is symmetric to within 0.07 bits. Hard accuracy agrees, ED roughly
twice ES for the VideoMAE arms.

The reading is that end-diastole is the maximum-volume frame and largely an
*appearance* cue, while end-systole requires the contraction tracked to its
minimum — a *dynamic* one. Generic video pretraining takes the first and misses
the second; echo pretraining takes both.

``ed_minus_es_recall`` measures the same split here, from a different head on a
different task. **If the reading is right, the VideoMAE arms should be strongly
positive on it while the EchoVerse arms sit near zero.** If instead this suite
finds them symmetric, the B2 asymmetry is a property of the soft-attention
read-out rather than of the representation, and the appearance-versus-dynamics
story does not hold.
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
    """Per-chunk 3-way classifier. Linear by default: the claim is that phase
    identity is *linearly* present, not merely extractable."""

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
    rather than silently counted as "other".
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

    # The informative cell: a true phase chunk given the *other* phase.
    phase = valid & ((labels == ED) | (labels == ES))
    swapped = phase & (((labels == ED) & (pred == ES)) | ((labels == ES) & (pred == ED)))
    n_phase = phase.sum(dim=1).clamp(min=1)
    out["ed_es_confusion"] = swapped.sum(dim=1).float() / n_phase

    # Detected as *an* extremum, whichever one. Phase salience without identity.
    as_phase = phase & ((pred == ED) | (pred == ES))
    out["extremum_detected"] = as_phase.sum(dim=1).float() / n_phase

    # ED found but ES missed. Suite B2's weight entropy showed this dissociation
    # first: VideoMAE localises ED at 1.0-1.3 bits and ES at 2.6-2.9, near the
    # 4.0 uniform ceiling, while every EchoVerse arm is symmetric to within 0.07
    # bits. End-diastole is the maximum-volume frame and largely an appearance
    # cue; end-systole needs the contraction tracked to its minimum. Positive
    # here means the same split, measured independently of B2.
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
