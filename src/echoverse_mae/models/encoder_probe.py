from __future__ import annotations

import torch.nn as nn

from echoverse_mae.models.encoder import EchoVerseEncoder


class EncoderProbeWrapper(nn.Module):
    """
    Lightweight wrapper for representation probing tasks.
    
    Extracts and reshapes encoder outputs for linear probe / downstream tasks.
    """
    def __init__(
        self,
        tubelet=(2, 8, 8),
        input_shape=(1, 32, 112, 112),
        enc_dim=768,
        enc_depth=12,
        enc_heads=12,
        enc_mlp=3072,
        enc_dropout=0.0,
        enc_attn_dropout=0.0,
        enc_mlp_dropout=0.0,
        enc_resid_dropout=0.0,
        enc_droplayer=0.0,
        include_cls=True,
        use_cls_in_sequence=True,
    ):
        super().__init__()
        
        # Use shared encoder
        self.encoder = EchoVerseEncoder(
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
            include_cls=include_cls,
            use_cls_in_sequence=use_cls_in_sequence,
        )
        
        self.t_tokens = self.encoder.t_tokens
        self.s_tokens = self.encoder.s_tokens
        self.enc_dim = enc_dim
    
    def forward(self, video, layer=-1):
        """
        Extract patch & chunk embeddings with proper reshaping.

        Args:
            video: (B, 1, T, H, W)
            layer: which encoder layer to extract (-1 = final)

        Returns (ALWAYS TUPLE):
            patch_emb: (B, T_chunks, S_tokens, D) - per-patch embeddings
            chunk_emb: (B, T_chunks, D) - spatially pooled
            cls_emb: (B, D) or None
            pooled_emb: (B, D) - temporally & spatially pooled

        This wrapper returns embeddings only. For attention maps use
        ViViTCurveMIL.forward(return_attn=True), which returns them.
        """
        x = self.encoder(video, layer=layer, return_attn=False)

        # Separate CLS and tokens
        if self.encoder.include_cls and self.encoder.use_cls_in_sequence:
            cls_emb = x[:, 0, :]  # (B, D)
            x_tok = x[:, 1:, :]   # (B, N, D)
        else:
            cls_emb = None
            x_tok = x
        
        # Reshape to chunks
        B = x_tok.shape[0]
        patch_emb = x_tok.view(B, self.t_tokens, self.s_tokens, self.enc_dim)  # (B, T, P, D)
        chunk_emb = patch_emb.mean(dim=2)  # (B, T, D) - spatial pooling
        pooled_emb = chunk_emb.mean(dim=1)  # (B, D) - temporal pooling
        
        # ✅ ALWAYS return 4-tuple (never dict)
        return patch_emb, chunk_emb, cls_emb, pooled_emb