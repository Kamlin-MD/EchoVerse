from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_pos_embed(length: int, dim: int, device=None) -> torch.Tensor:
    """
    Fixed sinusoidal positional embeddings.
    Returns: (1, length, dim)
    """
    device = device or torch.device("cpu")
    pe = torch.zeros(length, dim, device=device)
    position = torch.arange(0, length, device=device).float().unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)


def sinusoidal_pos_embed_grid(
    t_tokens: int, h_tokens: int, w_tokens: int, dim: int, device=None,
    include_time: bool = True,
) -> torch.Tensor:
    """Axis-factorised sinusoidal positional embedding over a (t, h, w) grid.

    ``sinusoidal_pos_embed`` treats the token sequence as one flat line of
    ``t*h*w`` positions, so the code distance between two tokens depends only on
    their difference in the *flattened* index, ``196*dt + 14*dh + dw`` for a
    16x14x14 grid. Three consequences, none of them intended:

    * the axes are entangled — a displacement of 196 spatial tokens and a
      displacement of one temporal chunk produce the same code change, so
      "where" and "when" are not separable in the positional signal;
    * the two spatial axes are asymmetric — an ``h`` neighbour is 14 index steps
      away and a ``w`` neighbour is 1, so equivalent spatial displacements are
      encoded as very different distances;
    * the scales are wildly unequal. Measured at dim 768: adjacent spatial
      tokens sit at cosine distance 0.027, adjacent chunks at 0.638.

    This version embeds each axis separately and concatenates, so the three
    contributions are independent and commensurate (0.0093 for a one-step move
    along any axis). The channel budget is split three ways with the temporal
    axis taking any remainder, and the temporal slice comes **first** so it can
    be addressed by index — which is what makes it possible to suppress temporal
    position while leaving spatial position intact, an ablation the flat code
    cannot express.

    Note that an encoder pretrained with the flat code has adapted to it, so
    swapping this in is a test-time intervention. Its value is as a *second*
    positional condition: comparing grid-with-time against grid-without-time is
    a within-parameterisation contrast, where comparing either against the flat
    code is not.

    Args:
        t_tokens: Temporal chunks.
        h_tokens: Spatial rows.
        w_tokens: Spatial columns.
        dim: Channel width; must be even.
        device: Where to build the embedding.
        include_time: When False, the temporal slice is zeroed and the spatial
            slices are left untouched. Suppresses "when" while preserving
            "where", which is the ablation the flat code cannot express.

    Returns:
        (1, t_tokens*h_tokens*w_tokens, dim), ordered to match
        :class:`TubeletEmbedding`'s ``flatten(2)`` — t slowest, w fastest.
    """
    if dim % 2 != 0:
        raise ValueError(f"Grid positional embedding needs an even dim; got {dim}.")

    # Each axis slice must itself be even, for the sin/cos pairing.
    base = (dim // 3) - ((dim // 3) % 2)
    d_t = dim - 2 * base
    d_h = d_w = base

    pe_t = sinusoidal_pos_embed(t_tokens, d_t, device=device)[0]  # (t, d_t)
    if not include_time:
        pe_t = torch.zeros_like(pe_t)
    pe_h = sinusoidal_pos_embed(h_tokens, d_h, device=device)[0]
    pe_w = sinusoidal_pos_embed(w_tokens, d_w, device=device)[0]

    grid = torch.cat(
        [
            pe_t[:, None, None, :].expand(t_tokens, h_tokens, w_tokens, d_t),
            pe_h[None, :, None, :].expand(t_tokens, h_tokens, w_tokens, d_h),
            pe_w[None, None, :, :].expand(t_tokens, h_tokens, w_tokens, d_w),
        ],
        dim=-1,
    )
    return grid.reshape(1, t_tokens * h_tokens * w_tokens, dim)


class TubeletEmbedding(nn.Module):
    """
    3D conv tokeniser:
      input  (B,1,T,H,W)
      output (B,N,D)
    """
    def __init__(self, in_ch=1, embed_dim=768, patch_size=(2, 8, 8)):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # (B,D,t,h,w)
        B, D, t, h, w = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous()  # (B,N,D)
        return x


class StochasticDepth(nn.Module):
    """Per-example stochastic depth (drop path)."""
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        if (not training) or self.p == 0.0:
            return x
        keep_prob = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep_prob, device=x.device, dtype=x.dtype))
        return x * mask / keep_prob


def droplayer_p_for_layer(layer_idx: int, num_layers: int, stochastic_droplayer_rate: float) -> float:
    if num_layers <= 1:
        return 0.0
    return (layer_idx / (num_layers - 1)) * stochastic_droplayer_rate

class ScenicViViTBlock(nn.Module):
    """
    Scenic-like ViViT/ViT encoder block ordering (Pre-LN):

      LN -> MHA(attn_drop) -> resid_drop -> droppath + residual
      LN -> MLP(GELU, mlp_drop) -> resid_drop -> droppath + residual

    IMPORTANT (Chefer-safe):
      - We keep nn.MultiheadAttention exactly as the parameter container.
      - When return_attn=True, we DO NOT call self.attn.forward().
        We compute attention explicitly using self.attn.* weights so that:
          (1) attn_probs is differentiable and used in the output path
          (2) autograd.grad(y_scalar, attn_probs) works reliably
      - This does NOT change state_dict key names (pretrained loading stays stable).
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout_rate: float = 0.1,
        attention_dropout_rate: float = 0.1,
        droplayer_p: float = 0.0,
        mlp_dropout_rate: float | None = None,
        resid_dropout_rate: float | None = None,
    ):
        super().__init__()

        # Backwards compatibility
        if mlp_dropout_rate is None:
            mlp_dropout_rate = dropout_rate
        if resid_dropout_rate is None:
            resid_dropout_rate = dropout_rate

        self.dim = dim
        self.num_heads = num_heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)

        # Keep this EXACT for checkpoint compatibility:
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=attention_dropout_rate, batch_first=True
        )
        self.attn_out_drop = nn.Dropout(resid_dropout_rate)
        self.drop_path1 = StochasticDepth(droplayer_p)

        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.act = nn.GELU()
        self.mlp_drop = nn.Dropout(mlp_dropout_rate)
        self.fc2 = nn.Linear(mlp_dim, dim)
        self.mlp_out_drop = nn.Dropout(resid_dropout_rate)
        self.drop_path2 = StochasticDepth(droplayer_p)

        # Scenic-style init for MLP
        nn.init.xavier_uniform_(self.fc1.weight); nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.xavier_uniform_(self.fc2.weight); nn.init.normal_(self.fc2.bias, std=1e-6)

    def _mha_forward_return_probs(self, x: torch.Tensor):
        """
        Manual MHA using self.attn's *existing* parameters.
        Returns:
          out: (B, L, D)
          attn_probs: (B, H, L, L)  (after softmax, before value mix)
        """
        B, L, D = x.shape
        H = self.num_heads
        Dh = self.head_dim

        # ---- QKV projection using the SAME packed weights as nn.MultiheadAttention ----
        # nn.MultiheadAttention stores:
        #   in_proj_weight: (3D, D)
        #   in_proj_bias:   (3D,)
        W = self.attn.in_proj_weight
        b = self.attn.in_proj_bias

        # (B, L, 3D)
        qkv = F.linear(x, W, b)
        q, k, v = qkv.chunk(3, dim=-1)  # each (B, L, D)

        # reshape to (B, H, L, Dh)
        q = q.view(B, L, H, Dh).transpose(1, 2)
        k = k.view(B, L, H, Dh).transpose(1, 2)
        v = v.view(B, L, H, Dh).transpose(1, 2)

        # ---- scaled dot-product attention ----
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)  # (B,H,L,L)
        attn_probs = torch.softmax(attn_logits, dim=-1)                    # (B,H,L,L)

        # Apply attention dropout exactly like MHA would (uses self.attn.dropout)
        p_attn = float(self.attn.dropout)
        if p_attn > 0.0:
            attn_probs = F.dropout(attn_probs, p=p_attn, training=self.training)

        # ---- value mix ----
        attn_out = torch.matmul(attn_probs, v)                             # (B,H,L,Dh)

        # concat heads back: (B,L,D)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)

        # output projection (same out_proj)
        out = self.attn.out_proj(attn_out)                                 # (B,L,D)

        return out, attn_probs

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        training = self.training

        # --- Attention block ---
        h = self.norm1(x)

        if return_attn:
            h_out, attn_probs = self._mha_forward_return_probs(h)  # Chefer-safe
            # no need for retain_grad unless you want attn_probs.grad later
        else:
            h_out = self.attn(h, h, h, need_weights=False)[0]
            attn_probs = None

        h_out = self.attn_out_drop(h_out)
        x = x + self.drop_path1(h_out, training=training)

        # --- MLP block ---
        h = self.norm2(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.mlp_drop(h)
        h = self.fc2(h)
        h = self.mlp_out_drop(h)
        x = x + self.drop_path2(h, training=training)

        if return_attn:
            return x, attn_probs
        return x


