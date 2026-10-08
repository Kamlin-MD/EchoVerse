"""Read-out heads for the architectural ablation.

The project's encoder work varies what the encoder *is* and holds the read-out
fixed. This module supplies the other axis: one encoder, six read-outs, so the
contribution of the shared-volume quantile MIL can be measured rather than
argued. See ``docs/ablations.md`` for the design and
``scripts/run_readout_ablation.sh`` for the queue.

The arms form a ladder, each step adding exactly one structural commitment:

    ef_cls              predicts EF only. No component volumes exist.
    ef_attn             EF only, with temporal attention pooling.
    independent_cls     EDV and ESV from separate heads on the CLS token,
                        separately normalised, unconstrained.
    independent_attn    EDV and ESV from separate attention-MIL heads over the
                        same chunk sequence the proposed model uses.
    decoupled_selector  one shared per-chunk value sequence, but selector
                        scores come from their own learned head.
    shared_mil          the proposed model: the selector weights are a function
                        of the values they pool.

Why attention pooling and not a mean pool
-----------------------------------------
An earlier draft of this ablation read the baseline heads off a global mean over
tokens. That is not an expressiveness-matched control: EDV and ESV are extrema
over time, and a mean over the temporal axis cannot represent an extremum at
all, so such a baseline would lose for a reason that has nothing to do with
independence. ``attn`` gives each baseline head its own learned temporal
aggregation (single-layer attention MIL, Ilse et al.), which can implement a
soft extremum. ``cls`` is kept alongside it because a CLS read-out is the
standard ViT practice a reader will expect, and because attention over the full
token grid can also represent an extremum.

One asymmetry to keep in view when reading the table: the CLS token's *output*
was never supervised during MAE pretraining — ``EchoVerseMAE.forward`` drops it
before the decoder — so a ``cls`` arm reads a representation that pretraining
shaped only indirectly. The ``attn`` arms read the same patch tokens the
proposed model reads. A gap between ``*_cls`` and ``*_attn`` is that asymmetry,
not an effect of independence, which is why both are run.

The ordering property
---------------------
For the proposed head, with ``w_ED = softmax(alpha * v)`` and
``w_ES = softmax(-alpha * v)`` over the same sequence ``v``,

    sum_t w_ED[t] v[t]  >=  sum_t w_ES[t] v[t]

for every input, every quantile index and every alpha > 0, with equality only
when ``v`` is constant over ``t``. The two weightings are monotone
transformations of ``v`` in opposite directions, so the first stochastically
dominates the second with respect to the ordering of ``v``. No term in the loss
asks for this and no clamp enforces it: EDV >= ESV is a property of the shared
coordinate. ``echoverse_mae.metrics.ordering`` measures it, and
``tests/test_readout_heads.py`` pins it as a property.

Every other arm in the ladder loses it, including ``decoupled_selector``, whose
selector scores are free of the values being pooled. That is the cleanest
available statement of what the coupling buys, and unlike an accuracy
difference it does not depend on a seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from echoverse_mae.models.encoder import EchoVerseEncoder
from echoverse_mae.models.vivit_curve_mil import EchoVerseViViTQuantileCurveMIL

# The proposed model is the reference arm, and it is this class unchanged rather
# than a reimplementation: an ablation whose reference is a second copy of the
# model measures the copy.
SHARED_MIL = "shared_mil"


@dataclass(frozen=True)
class ReadoutSpec:
    """What an arm predicts, and what its structure does and does not give it."""

    name: str
    targets: str  # "volumes" | "ef"
    normalisation: str  # "shared" | "independent" | "ef"
    token_readout: str  # "chunk_mil" | "cls" | "attn"
    ordering_guaranteed: bool
    has_selectors: bool
    uses_alpha: bool
    reports_components: bool
    description: str

    @property
    def is_ef_only(self) -> bool:
        return self.targets == "ef"


HEAD_SPECS: Dict[str, ReadoutSpec] = {
    SHARED_MIL: ReadoutSpec(
        name=SHARED_MIL,
        targets="volumes",
        normalisation="shared",
        token_readout="chunk_mil",
        ordering_guaranteed=True,
        has_selectors=True,
        uses_alpha=True,
        reports_components=True,
        description="proposed: opposing soft extrema of one shared value sequence",
    ),
    "decoupled_selector": ReadoutSpec(
        name="decoupled_selector",
        targets="volumes",
        normalisation="shared",
        token_readout="chunk_mil",
        ordering_guaranteed=False,
        has_selectors=True,
        uses_alpha=True,
        reports_components=True,
        description="shared value sequence, selector scores from their own head",
    ),
    "independent_attn": ReadoutSpec(
        name="independent_attn",
        targets="volumes",
        normalisation="independent",
        token_readout="attn",
        ordering_guaranteed=False,
        has_selectors=False,
        uses_alpha=False,
        reports_components=True,
        description="independent attention-MIL heads, independently normalised",
    ),
    "independent_cls": ReadoutSpec(
        name="independent_cls",
        targets="volumes",
        normalisation="independent",
        token_readout="cls",
        ordering_guaranteed=False,
        has_selectors=False,
        uses_alpha=False,
        reports_components=True,
        description="independent heads on the CLS token, independently normalised",
    ),
    "ef_attn": ReadoutSpec(
        name="ef_attn",
        targets="ef",
        normalisation="ef",
        token_readout="attn",
        ordering_guaranteed=False,
        has_selectors=False,
        uses_alpha=False,
        reports_components=False,
        description="single attention-MIL head regressing EF quantiles",
    ),
    "ef_cls": ReadoutSpec(
        name="ef_cls",
        targets="ef",
        normalisation="ef",
        token_readout="cls",
        ordering_guaranteed=False,
        has_selectors=False,
        uses_alpha=False,
        reports_components=False,
        description="single head on the CLS token regressing EF quantiles",
    ),
}

ARM_ORDER: List[str] = [
    "ef_cls",
    "ef_attn",
    "independent_cls",
    "independent_attn",
    "decoupled_selector",
    SHARED_MIL,
]


def head_spec(name: str) -> ReadoutSpec:
    try:
        return HEAD_SPECS[name]
    except KeyError:
        raise ValueError(
            f"unknown read-out head {name!r}. Known: {sorted(HEAD_SPECS)}"
        ) from None


# ── building blocks ──────────────────────────────────────────────────────────
# Both share the proposed head's shape (LayerNorm, two GELU layers at
# head_hidden, linear output) so that no arm differs from the reference in
# depth or width. The independent arms therefore carry two such trunks and so
# roughly twice the head capacity of the reference; if anything that favours
# them, which is the safe direction for a comparison whose purpose is to check
# that the reference is not worse.


def _quantile_trunk(in_dim: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
    )


class _AttentionPoolHead(nn.Module):
    """Attention MIL over temporal chunks, then quantiles of one target.

    Scores are learned from the chunk features and are not tied to the value
    being pooled, which is what makes this an *independent* head: nothing
    relates the EDV head's selection to the ESV head's.
    """

    def __init__(self, in_dim: int, hidden: int, dropout: float, num_quantiles: int):
        super().__init__()
        self.trunk = _quantile_trunk(in_dim, hidden, dropout)
        self.score = nn.Linear(hidden, 1)
        self.out = nn.Linear(hidden, num_quantiles)

    def forward(self, chunk_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """chunk_emb: (B, T, D) -> quantiles (B, Q), attention (B, T)."""
        h = self.trunk(chunk_emb)  # (B, T, hidden)
        s = self.score(torch.tanh(h)).squeeze(-1)  # (B, T)
        w = F.softmax(s, dim=-1)
        pooled = torch.sum(w.unsqueeze(-1) * h, dim=1)  # (B, hidden)
        return self.out(pooled), w


class _VectorHead(nn.Module):
    """Quantiles of one target from a single pooled vector (the CLS token)."""

    def __init__(self, in_dim: int, hidden: int, dropout: float, num_quantiles: int):
        super().__init__()
        self.trunk = _quantile_trunk(in_dim, hidden, dropout)
        self.out = nn.Linear(hidden, num_quantiles)

    def forward(self, vec: torch.Tensor) -> torch.Tensor:
        return self.out(self.trunk(vec))


# ── base ─────────────────────────────────────────────────────────────────────


class _ReadoutModel(nn.Module):
    """Encoder plus a pluggable read-out, with the reference model's contract.

    The encoder lives under ``encoder_module`` and the head parameters
    everywhere else, which is the split the trainer's Phase-1 freeze and
    layer-wise LR decay key on. Every arm carries the ``alpha`` buffer whether
    or not it uses it, so checkpoints and the training loop need no special
    case; ``spec.uses_alpha`` says whether it means anything.
    """

    spec: ReadoutSpec

    def __init__(
        self,
        spec: ReadoutSpec,
        tubelet: Tuple[int, int, int] = (2, 8, 8),
        input_shape: Tuple[int, int, int, int] = (1, 32, 112, 112),
        enc_dim: int = 768,
        enc_depth: int = 12,
        enc_heads: int = 12,
        enc_mlp: int = 3072,
        enc_dropout: float = 0.1,
        enc_attn_dropout: float = 0.1,
        enc_mlp_dropout: float = 0.1,
        enc_resid_dropout: float = 0.1,
        enc_droplayer: float = 0.0,
        head_hidden: int = 512,
        head_dropout: float = 0.1,
        num_quantiles: int = 5,
        alpha_init: float = 2.0,
        return_pool_weights: bool = True,
    ):
        super().__init__()
        C, T, H, W = input_shape
        PT, PH, PW = tubelet
        assert T % PT == 0 and H % PH == 0 and W % PW == 0, "Input not divisible by tubelet"

        self.spec = spec
        self.input_shape = input_shape
        self.tubelet_cfg = tubelet
        self.enc_dim = enc_dim
        self.num_quantiles = int(num_quantiles)
        self.return_pool_weights = bool(return_pool_weights)

        self.t_tokens = T // PT
        self.h_tokens = H // PH
        self.w_tokens = W // PW
        self.s_tokens = self.h_tokens * self.w_tokens
        self.N = self.t_tokens * self.s_tokens

        self.encoder_module = EchoVerseEncoder(
            tubelet=tubelet,
            input_shape=input_shape,
            enc_dim=enc_dim,
            enc_depth=enc_depth,
            enc_heads=enc_heads,
            enc_mlp=enc_mlp,
            enc_dropout=enc_dropout,
            enc_attn_dropout=enc_attn_dropout,
            enc_mlp_dropout=enc_mlp_dropout,
            enc_resid_dropout=enc_resid_dropout,
            enc_droplayer=enc_droplayer,
            include_cls=True,
            use_cls_in_sequence=True,
        )

        self.register_buffer("alpha", torch.tensor(float(alpha_init)), persistent=True)

    @torch.no_grad()
    def set_alpha(self, alpha_value: float) -> None:
        """Present on every arm so the trainer's alpha schedule needs no branch."""
        self.alpha.fill_(float(alpha_value))

    def _encode(
        self, video: torch.Tensor, return_attn: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
        """-> CLS vector (B, D), chunk embeddings (B, T, D), attention list."""
        B = video.size(0)
        if return_attn:
            x, attn_list = self.encoder_module(video, layer=-1, return_attn=True)
        else:
            x = self.encoder_module(video, layer=-1, return_attn=False)
            attn_list = None

        cls_vec = x[:, 0, :]
        patches = x[:, 1:, :].view(B, self.t_tokens, self.s_tokens, x.size(-1))
        chunk_emb = patches.mean(dim=2)  # spatial pool, exactly as the reference
        return cls_vec, chunk_emb, attn_list


# ── arms ─────────────────────────────────────────────────────────────────────


class DecoupledSelectorMIL(_ReadoutModel):
    """Shared value sequence, but the selectors are their own learned head.

    Keeps everything the proposed model has except the coupling: the same
    shared normalisation, the same per-chunk quantile-indexed value sequence
    ``v_q``, the same softmax-weighted pooling over time. What changes is where
    the weights come from — a separate ``score_head`` producing one ED and one
    ES logit per chunk, rather than the values themselves. This is the arm that
    isolates the coupling from the MIL structure, and it no longer guarantees
    EDV >= ESV.
    """

    def __init__(self, spec: ReadoutSpec, **kwargs):
        super().__init__(spec, **kwargs)
        hidden = kwargs.get("head_hidden", 512)
        dropout = kwargs.get("head_dropout", 0.1)
        self.chunk_head = _quantile_trunk(self.enc_dim, hidden, dropout)
        self.v_head = nn.Linear(hidden, self.num_quantiles)
        # Two logits per quantile index: one for the ED selector, one for ES.
        self.score_head = nn.Linear(hidden, 2 * self.num_quantiles)

    def forward(self, video: torch.Tensor, return_attn: bool = False) -> Dict[str, torch.Tensor]:
        B = video.size(0)
        _, chunk_emb, attn_list = self._encode(video, return_attn=return_attn)

        h = self.chunk_head(chunk_emb.reshape(B * self.t_tokens, -1))
        v_q = self.v_head(h).view(B, self.t_tokens, self.num_quantiles)
        v_q = v_q.permute(0, 2, 1).contiguous()  # (B, Q, T)

        scores = self.score_head(h).view(B, self.t_tokens, 2, self.num_quantiles)
        scores = scores.permute(0, 2, 3, 1).contiguous()  # (B, 2, Q, T)

        a = torch.clamp(self.alpha, min=1e-6)
        w_ed = F.softmax(a * scores[:, 0], dim=-1)
        w_es = F.softmax(a * scores[:, 1], dim=-1)
        edv_q = torch.sum(w_ed * v_q, dim=-1)
        esv_q = torch.sum(w_es * v_q, dim=-1)

        out: Dict[str, torch.Tensor] = {"v_q": v_q, "edv_q": edv_q, "esv_q": esv_q}
        if self.return_pool_weights:
            out["w_ed"] = w_ed
            out["w_es"] = w_es
        if return_attn and attn_list is not None:
            out["attn"] = attn_list
        return out


class IndependentQuantileHeads(_ReadoutModel):
    """Two unconnected quantile regressors, one per volume.

    Nothing links them: separate parameters, separate normalisation fitted on
    each label alone, separate pinball terms, and no constraint relating the
    outputs. This is the conventional design the shared-volume head is
    compared against.
    """

    def __init__(self, spec: ReadoutSpec, **kwargs):
        super().__init__(spec, **kwargs)
        hidden = kwargs.get("head_hidden", 512)
        dropout = kwargs.get("head_dropout", 0.1)
        if spec.token_readout == "attn":
            self.edv_head = _AttentionPoolHead(self.enc_dim, hidden, dropout, self.num_quantiles)
            self.esv_head = _AttentionPoolHead(self.enc_dim, hidden, dropout, self.num_quantiles)
        elif spec.token_readout == "cls":
            self.edv_head = _VectorHead(self.enc_dim, hidden, dropout, self.num_quantiles)
            self.esv_head = _VectorHead(self.enc_dim, hidden, dropout, self.num_quantiles)
        else:
            raise ValueError(f"independent heads support 'attn' or 'cls', got {spec.token_readout!r}")

    def forward(self, video: torch.Tensor, return_attn: bool = False) -> Dict[str, torch.Tensor]:
        cls_vec, chunk_emb, attn_list = self._encode(video, return_attn=return_attn)
        out: Dict[str, torch.Tensor] = {}
        if self.spec.token_readout == "attn":
            edv_q, w_edv = self.edv_head(chunk_emb)
            esv_q, w_esv = self.esv_head(chunk_emb)
            if self.return_pool_weights:
                # Named apart from w_ed/w_es on purpose: these are two
                # independent attentions, not the coupled selector pair, and a
                # downstream reader must not treat them as interchangeable.
                out["w_edv_attn"] = w_edv
                out["w_esv_attn"] = w_esv
        else:
            edv_q = self.edv_head(cls_vec)
            esv_q = self.esv_head(cls_vec)
        out["edv_q"] = edv_q
        out["esv_q"] = esv_q
        if return_attn and attn_list is not None:
            out["attn"] = attn_list
        return out


class EFQuantileHead(_ReadoutModel):
    """A single quantile regressor on EF. No component volumes exist.

    The arm the review calls "direct EF regression". It keeps the pinball loss
    and the same five quantile levels, so its EF predictive distribution is
    *fitted* rather than propagated from volume marginals — which is an
    advantage for it on EF interval scores, and is expected to show as one.
    What it cannot do is report EDV or ESV, so no component bias, no scale
    audit under reference shift, and no decomposition of an EF interval into
    the two measurements EF is defined from.
    """

    def __init__(self, spec: ReadoutSpec, **kwargs):
        super().__init__(spec, **kwargs)
        hidden = kwargs.get("head_hidden", 512)
        dropout = kwargs.get("head_dropout", 0.1)
        if spec.token_readout == "attn":
            self.ef_head = _AttentionPoolHead(self.enc_dim, hidden, dropout, self.num_quantiles)
        elif spec.token_readout == "cls":
            self.ef_head = _VectorHead(self.enc_dim, hidden, dropout, self.num_quantiles)
        else:
            raise ValueError(f"EF head supports 'attn' or 'cls', got {spec.token_readout!r}")

    def forward(self, video: torch.Tensor, return_attn: bool = False) -> Dict[str, torch.Tensor]:
        cls_vec, chunk_emb, attn_list = self._encode(video, return_attn=return_attn)
        out: Dict[str, torch.Tensor] = {}
        if self.spec.token_readout == "attn":
            ef_q, w_ef = self.ef_head(chunk_emb)
            if self.return_pool_weights:
                out["w_ef_attn"] = w_ef
        else:
            ef_q = self.ef_head(cls_vec)
        out["ef_q"] = ef_q
        if return_attn and attn_list is not None:
            out["attn"] = attn_list
        return out


# ── factory ──────────────────────────────────────────────────────────────────


def build_readout_model(head: str = SHARED_MIL, **kwargs) -> nn.Module:
    """Construct the arm named *head*.

    ``shared_mil`` returns ``EchoVerseViViTQuantileCurveMIL`` itself, so the
    reference arm of the ablation is the reported model and not a second
    implementation of it. The remaining arms accept the same constructor
    arguments, so the trainer passes one dictionary regardless of arm.
    """
    spec = head_spec(head)
    if head == SHARED_MIL:
        return EchoVerseViViTQuantileCurveMIL(**kwargs)
    if head == "decoupled_selector":
        return DecoupledSelectorMIL(spec, **kwargs)
    if head.startswith("independent"):
        return IndependentQuantileHeads(spec, **kwargs)
    if head.startswith("ef_"):
        return EFQuantileHead(spec, **kwargs)
    raise ValueError(f"no constructor for head {head!r}")  # pragma: no cover


def spec_for_model(model: nn.Module) -> ReadoutSpec:
    """The spec of a built model, including the reference class."""
    if isinstance(model, EchoVerseViViTQuantileCurveMIL):
        return HEAD_SPECS[SHARED_MIL]
    spec = getattr(model, "spec", None)
    if spec is None:
        raise TypeError(f"{type(model).__name__} carries no read-out spec")
    return spec


def head_parameter_names(model: nn.Module) -> List[str]:
    """Parameters outside the encoder — the read-out, for freezing and LLRD."""
    return [n for n, _ in model.named_parameters() if not n.startswith("encoder_module.")]
