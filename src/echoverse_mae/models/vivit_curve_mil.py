from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from echoverse_mae.models.encoder import EchoVerseEncoder

# -----------------------------
# Core model: latent volume–time representation/vector + MIL extrema
# -----------------------------
class EchoVerseViViTQuantileCurveMIL(nn.Module):
    """
    Quantile regressor with a latent volume–time representation and differentiable
    soft-extremum pooling for EDV/ESV.

    Key idea:
      - The model does NOT attempt to reconstruct a physiological volume–time curve.
      - It learns a latent, time-indexed scalar representation (a "latent volume–time vector")
        whose soft extrema align with EDV/ESV supervision.

    Pipeline:
      1) Tubelet embed -> tokens (CLS kept only for checkpoint compatibility; not used downstream)
      2) Transformer encoder blocks
      3) Reshape tokens -> (B, T_chunks, S_tokens, D)
      4) Spatial pool -> chunk embeddings (B, T_chunks, D)
      5) Shared per-chunk head -> per-chunk quantiles of a latent volume-like scalar:
            v_q: (B, Q, T)

      6) Soft extremum pooling (LSE-style selection):
         We infer EDV/ESV as soft extrema over time using a temperature/sharpness parameter alpha.
         Practically, we implement this as a softmax-weighted expectation:
            w_ED = softmax(alpha * v_q, dim=time)
            EDV_q = sum_t w_ED(t) * v_q(t)

            w_ES = softmax(-alpha * v_q, dim=time)
            ESV_q = sum_t w_ES(t) * v_q(t)

         This is in the same family as log-sum-exp (LSE) smooth extrema: alpha controls how
         close the selection approaches a hard max/min. The training loop can anneal alpha
         from soft (explore) to sharp (localise ED/ES).

    Outputs:
      out["v_q"]   : (B, Q, T) latent volume–time representation in *normalized volume space*
      out["edv_q"] : (B, Q) soft-max-pooled extrema (EDV quantiles)
      out["esv_q"] : (B, Q) soft-min-pooled extrema (ESV quantiles)
      out["w_ed"]  : (B, Q, T) (optional) ED selector weights
      out["w_es"]  : (B, Q, T) (optional) ES selector weights

    Notes:
      - No assumption about clip starting phase (ED/ES ordering is not enforced).
      - The ED/ES selector entropies can be logged as a measure of temporal (phase) ambiguity.
    """

    def __init__(
        self,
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

        self.input_shape = input_shape
        self.tubelet_cfg = tubelet
        self.enc_dim = enc_dim
        self.num_quantiles = int(num_quantiles)
        self.return_pool_weights = bool(return_pool_weights)

        # Token grid
        self.t_tokens = T // PT
        self.h_tokens = H // PH
        self.w_tokens = W // PW
        self.s_tokens = self.h_tokens * self.w_tokens
        self.N = self.t_tokens * self.s_tokens

        # Use shared encoder WITH CLS to match pretraining positional encoding.
        # CLS token is stripped after encoding (MIL uses patch tokens only).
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

        # Shared per-chunk MLP
        self.chunk_head = nn.Sequential(
            nn.LayerNorm(enc_dim),
            nn.Linear(enc_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, head_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )

        # Predict Q quantiles per chunk
        self.v_head = nn.Linear(head_hidden, self.num_quantiles)

        # Alpha stored as persistent buffer so it's saved in checkpoints
        self.register_buffer("alpha", torch.tensor(float(alpha_init)), persistent=True)

    @torch.no_grad()
    def set_alpha(self, alpha_value: float) -> None:
        """Update soft-extremum selection temperature."""
        self.alpha.fill_(float(alpha_value))

    def _mil_extrema(self, v_q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        v_q: (B, Q, T)
        returns:
          edv_q: (B, Q)
          esv_q: (B, Q)
          w_ed, w_es: (B, Q, T) if return_pool_weights else None
        """
        a = torch.clamp(self.alpha, min=1e-6)

        # Soft max (ED selection)
        w_ed = F.softmax(a * v_q, dim=-1)      # (B, Q, T)
        edv_q = torch.sum(w_ed * v_q, dim=-1)  # (B, Q)

        # Soft min (ES selection)
        w_es = F.softmax(-a * v_q, dim=-1)     # (B, Q, T)
        esv_q = torch.sum(w_es * v_q, dim=-1)  # (B, Q)

        if self.return_pool_weights:
            return edv_q, esv_q, w_ed, w_es
        return edv_q, esv_q, None, None

    def forward(self, video: torch.Tensor, return_attn: bool = False) -> Dict[str, torch.Tensor]:
        """
        video: (B, 1, T, H, W)
        
        Returns:
            v_q: (B, Q, T) latent volume–time representation
            edv_q: (B, Q) ED quantiles (soft max)
            esv_q: (B, Q) ES quantiles (soft min)
            w_ed, w_es: (B, Q, T) selector weights (optional)
        """
        B = video.size(0)

        # Use shared encoder
        if return_attn:
            x, attn_list = self.encoder_module(video, layer=-1, return_attn=True)
        else:
            x = self.encoder_module(video, layer=-1, return_attn=False)
            attn_list = None

        # x is (B, N+1, D) with CLS at position 0; strip CLS
        x = x[:, 1:, :]  # (B, N, D)

        # Reshape to (B, T, S, D)
        x = x.view(B, self.t_tokens, self.s_tokens, x.size(-1))

        # Spatial pool per chunk -> (B, T, D)
        chunk_emb = x.mean(dim=2)

        # Shared head: flatten time into batch
        h = self.chunk_head(chunk_emb.reshape(B * self.t_tokens, -1))  # (B*T, hidden)

        # Predict per-chunk Q -> (B, T, Q)
        v_btq = self.v_head(h).view(B, self.t_tokens, self.num_quantiles)

        # Reorder to (B, Q, T)
        v_q = v_btq.permute(0, 2, 1).contiguous()

        # MIL extrema
        edv_q, esv_q, w_ed, w_es = self._mil_extrema(v_q)

        out: Dict[str, torch.Tensor] = {
            "v_q": v_q,
            "edv_q": edv_q,
            "esv_q": esv_q,
        }
        if self.return_pool_weights and (w_ed is not None) and (w_es is not None):
            out["w_ed"] = w_ed
            out["w_es"] = w_es
        if return_attn and attn_list is not None:
            out["attn"] = attn_list
        return out