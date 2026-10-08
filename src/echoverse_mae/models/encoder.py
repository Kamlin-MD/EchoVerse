from __future__ import annotations
import torch
import torch.nn as nn
from .blocks import (
    TubeletEmbedding,
    ScenicViViTBlock,
    sinusoidal_pos_embed,
    sinusoidal_pos_embed_grid,
    droplayer_p_for_layer,
)


class EchoVerseEncoder(nn.Module):
    """
    Shared ViViT encoder for all downstream tasks (MAE, finetuning, probing).
    
    Single source of truth for:
    - Tubelet tokenization
    - CLS token management
    - Attention depth/heads
    - Positional encoding
    
    This module is intentionally **task-agnostic**:
    - Does NOT know about masking / decoder / reconstruction
    - Does NOT know about heads (heads come later)
    - Can be reused safely across MAE, finetuning, probing
    """
    
    def __init__(
        self,
        tubelet: tuple[int, int, int] = (2, 8, 8),
        input_shape: tuple[int, int, int, int] = (1, 32, 112, 112),
        enc_dim: int = 768,
        enc_depth: int = 12,
        enc_heads: int = 12,
        enc_mlp: int = 3072,
        enc_dropout: float = 0.1,
        enc_attn_dropout: float = 0.1,
        enc_mlp_dropout: float = 0.1,
        enc_resid_dropout: float = 0.1,
        enc_droplayer: float = 0.0,
        include_cls: bool = True,
        use_cls_in_sequence: bool = True,
    ):
        super().__init__()
        C, T, H, W = input_shape
        PT, PH, PW = tubelet
        assert T % PT == 0 and H % PH == 0 and W % PW == 0
        
        self.tubelet_cfg = tubelet
        self.input_shape = input_shape
        self.enc_dim = enc_dim
        self.enc_depth = enc_depth
        self.include_cls = include_cls
        self.use_cls_in_sequence = use_cls_in_sequence
        
        # Token geometry
        self.t_tokens = T // PT
        self.h_tokens = H // PH
        self.w_tokens = W // PW
        self.s_tokens = self.h_tokens * self.w_tokens
        self.N = self.t_tokens * self.s_tokens
        
        # Tubelet embedding
        self.tubelet = TubeletEmbedding(in_ch=C, embed_dim=enc_dim, patch_size=tubelet)

        # Whether forward() adds the fixed sinusoidal positional embedding, and
        # in which parameterisation. Only the probe suite's positional ablation
        # changes either; see forward().
        #
        #   "flat"          one sinusoid over the flattened t*h*w sequence. What
        #                   every checkpoint was pretrained with, and the default.
        #   "grid"          axis-factorised: independent sinusoids over t, h, w.
        #   "grid_no_time"  as "grid" with the temporal slice zeroed, so spatial
        #                   position survives and temporal position does not.
        self.use_pos_embed = True
        self.pos_embed_mode = "flat"
        
        # CLS token (optional, kept for checkpoint compat)
        if include_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, enc_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            self.cls_token = None
        
        # Encoder blocks
        self.encoder = nn.ModuleList([
            ScenicViViTBlock(
                dim=enc_dim,
                num_heads=enc_heads,
                mlp_dim=enc_mlp,
                dropout_rate=enc_dropout,
                attention_dropout_rate=enc_attn_dropout,
                mlp_dropout_rate=enc_mlp_dropout,
                resid_dropout_rate=enc_resid_dropout,
                droplayer_p=droplayer_p_for_layer(i, enc_depth, enc_droplayer),
            ) for i in range(enc_depth)
        ])
    
    def _positional_embedding(self, device, dtype) -> torch.Tensor:
        """The (1, N, D) positional code for the current mode, CLS excluded."""
        if self.pos_embed_mode == "flat":
            return sinusoidal_pos_embed(self.N, self.enc_dim, device=device)
        if self.pos_embed_mode in ("grid", "grid_no_time"):
            return sinusoidal_pos_embed_grid(
                self.t_tokens, self.h_tokens, self.w_tokens, self.enc_dim,
                device=device, include_time=(self.pos_embed_mode == "grid"),
            )
        raise ValueError(
            f"Unknown pos_embed_mode {self.pos_embed_mode!r}. Expected 'flat', "
            "'grid' or 'grid_no_time'."
        )

    def forward(
        self,
        x: torch.Tensor,
        layer: int = -1,
        return_attn: bool = False,
    ):
        """
        Encode tokenized or video input.
        
        Args:
            x: either (B, 1, T, H, W) video or (B, N, D) pre-tokenized
            layer: which layer to extract from (-1 = all)
            return_attn: collect attention weights
        
        Returns:
            tokens: (B, N+1, D) if use_cls_in_sequence else (B, N, D)
            attn_list: (optional) list of attention tensors per layer
            
        Note: This is the **raw encoder output**. Task-specific heads
              (regression, probing, etc.) apply post-processing.
        """
        B = x.size(0)
        
        # If video input, tokenize first
        if x.dim() == 5:
            assert x.shape[1] == 1, "Expected single-channel video"
            x = self.tubelet(x)  # (B, N, D)
        
        # Add positional encoding.
        #
        # `use_pos_embed` and `pos_embed_mode` exist for the probe suite's
        # positional ablations, which ask whether cardiac phase is recoverable
        # from token content alone or whether the read-out leans on position to
        # place it. Changing either is a test-time intervention: every
        # checkpoint is pretrained with the flat embedding, so a drop here does
        # not mean the weights failed to learn position, only that the read-out
        # depends on the code they were trained with. Leave them at their
        # defaults for any ordinary forward pass.
        prepend_cls = self.include_cls and self.use_cls_in_sequence
        if prepend_cls:
            x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)

        if self.use_pos_embed:
            pe = self._positional_embedding(x.device, x.dtype)
            if prepend_cls:
                # The CLS token has no position in the grid, so under a
                # factorised code it gets a zero row rather than a borrowed one.
                # Under the flat code it keeps index 0, which is what pretraining
                # used and must not change.
                if self.pos_embed_mode == "flat":
                    pe = sinusoidal_pos_embed(self.N + 1, self.enc_dim, device=x.device)
                else:
                    pe = torch.cat([torch.zeros_like(pe[:, :1]), pe], dim=1)
            x = x + pe.to(x.dtype)
        
        # Run encoder blocks
        attn_list = []
        if layer == -1:
            # All layers
            for blk in self.encoder:
                if return_attn:
                    x, attn = blk(x, return_attn=True)
                    attn_list.append(attn)
                else:
                    x = blk(x)
        else:
            # Up to layer i
            for i, blk in enumerate(self.encoder):
                if return_attn:
                    x, attn = blk(x, return_attn=True)
                    attn_list.append(attn)
                else:
                    x = blk(x)
                if i == layer:
                    break
        
        if return_attn:
            return x, attn_list
        return x