from __future__ import annotations
import torch
import torch.nn as nn

from .blocks import (
    ScenicViViTBlock,
    sinusoidal_pos_embed,
    droplayer_p_for_layer,
)
from echoverse_mae.models.encoder import EchoVerseEncoder
from echoverse_mae.masking.flow_masking import (
    flow_guided_masking_indices,
    random_center_biased_masking_indices,
    uniform_random_masking_indices,
)

# Masking strategies the MAE accepts. An unrecognised name raises an error
# rather than falling back to flow-guided masking, so a misspelt strategy in a
# config cannot silently run a different masking scheme.
MASKING_STRATEGIES = ("flow_guided", "uniform_random", "random_center_biased")


def token_mask_to_pixel_mask(ids_mask: torch.Tensor,
                             B: int,
                             N: int,
                             t_tokens: int,
                             h_tokens: int,
                             w_tokens: int,
                             PT: int, PH: int, PW: int,
                             device,
                             dtype=torch.float32) -> torch.Tensor:
    """
    Convert token-level mask indices to pixel-space binary mask aligned to tubelets.
    
    Purpose:
        Enable masked-only loss computation in pixel space. Only pixels corresponding
        to masked tokens contribute to reconstruction loss, matching MAE training.
    
    Args:
        ids_mask: (B, N_mask) token indices in [0..N-1] in original spatial order
        B: Batch size
        N: Total number of tokens (e.g., 3136)
        t_tokens, h_tokens, w_tokens: Token grid dimensions (e.g., 16, 14, 14)
        PT, PH, PW: Tubelet dimensions (e.g., 2, 8, 8)
        device: torch device
        dtype: Output dtype (float32 for loss computation)
    
    Returns:
        mask_up: (B, 1, T, H, W) binary mask
                 1.0 for masked pixels, 0.0 for visible pixels
                 Aligned to tubelet boundaries (no partial tubelets)
    """
    token_mask = torch.zeros((B, N), device=device, dtype=dtype)
    token_mask.scatter_(1, ids_mask, 1.0)
    
    # Reshape to token grid (B, Ttok, Htok, Wtok)
    mask_grid = token_mask.view(B, t_tokens, h_tokens, w_tokens)
    
    # Upsample to pixel resolution
    mask_up = (
        mask_grid
        .repeat_interleave(PT, dim=1)   # Ttok → T
        .repeat_interleave(PH, dim=2)   # Htok → H
        .repeat_interleave(PW, dim=3)   # Wtok → W
    )  # (B, T, H, W)
    
    return mask_up.unsqueeze(1)  # (B, 1, T, H, W)


class EchoVerseMAE(nn.Module):
    """
    Masked Autoencoder, using shared EchoVerseEncoder.
    
    Architecture:
        - Encoder: ViViT-style (12 layers, 768-dim, 12 heads) with CLS spectator token
        - Decoder: MAE-style (4 layers, 384-dim, 6 heads) with learned mask tokens
        - Reconstruction: ConvTranspose3D head for pixel-space targets
    
    Training objective:
        Minimize pixel-space MSE on masked regions only (mask_ratio, default 0.75;
        the reported model uses 0.90). Under flow-guided masking, high-motion
        tokens (identified via optical flow) are preferentially masked.
    
    Key design choices:
        1. CLS token as spectator: Participates in encoding but not in masking
        2. Asymmetric encoder-decoder: Lightweight decoder (4 vs 12 layers)
        3. Learned mask tokens: Decoder input for masked positions (not zeros)
        4. ConvTranspose3D decoder head: Preserves spatial locality for ultrasound texture
        5. Fixed sinusoidal positional encoding: Stable across heart rates
        6. On-the-fly flow scoring: Scoring aligns exactly with tubelet tokenization
    
    Clinical motivation:
        Flow-guided masking forces the model to reconstruct dynamic events (wall motion,
        valve opening) from static context, learning temporal dependencies that generalize
        to downstream diagnostic tasks (EF regression, view classification).
    
    Args:
        tubelet: Spatiotemporal patch size (PT, PH, PW) = (2, 8, 8)
        mask_ratio: Fraction of tokens to mask (default 0.75)
        enc_dim: Encoder embedding dimension (default 768)
        enc_depth: Encoder depth (default 12)
        enc_heads: Encoder attention heads (default 12)
        enc_mlp: Encoder MLP hidden dimension (default 3072 = 4×enc_dim)
        enc_dropout: Encoder dropout rate (default 0.1)
        enc_attn_dropout: Encoder attention dropout (default 0.1)
        enc_droplayer: Encoder max stochastic depth rate (default 0.0)
        dec_dim: Decoder embedding dimension (default 384)
        dec_depth: Decoder depth (default 4)
        dec_heads: Decoder attention heads (default 6)
        dec_mlp: Decoder MLP hidden dimension (default 1536 = 4×dec_dim)
        dec_dropout: Decoder dropout rate (default 0.1)
        dec_attn_dropout: Decoder attention dropout (default 0.1)
        dec_droplayer: Decoder max stochastic depth rate (default 0.0)
        recon_latent: ConvTranspose3D input channels (default 128 = PT×PH×PW)
        input_shape: Expected input shape (C, T, H, W) = (1, 32, 112, 112)
    """
    def __init__(self,
                 tubelet=(2, 8, 8),
                 mask_ratio=0.75,
                 enc_dim=768, enc_depth=12, enc_heads=12, enc_mlp=3072,
                 enc_dropout=0.1, enc_attn_dropout=0.1, enc_droplayer=0.0,
                 dec_dim=384, dec_depth=4, dec_heads=6, dec_mlp=1536,
                 dec_dropout=0.1, dec_attn_dropout=0.1, dec_droplayer=0.0,
                 recon_latent=128,
                 input_shape=(1, 32, 112, 112),
                 masking_strategy="flow_guided"):
        super().__init__()

        self.PT, self.PH, self.PW = tubelet
        C, T, H, W = input_shape
        assert C == 1, "Expected grayscale input C=1"

        self.T, self.H, self.W = T, H, W
        self.t_tokens = T // self.PT     # 16 temporal tokens
        self.h_tokens = H // self.PH     # 14 height tokens
        self.w_tokens = W // self.PW     # 14 width tokens
        self.N = self.t_tokens * self.h_tokens * self.w_tokens  # 3136 total tokens

        self.mask_ratio = float(mask_ratio)
        if masking_strategy not in MASKING_STRATEGIES:
            raise ValueError(
                f"Unknown masking_strategy {masking_strategy!r}. "
                f"Expected one of {MASKING_STRATEGIES}."
            )
        self.masking_strategy = masking_strategy

        self.enc_dim = enc_dim
        self.dec_dim = dec_dim

        # Mask token (encoder space)
        # Masked positions are represented by a learned mask token (initialized near zero),
        # rather than a zero vector, to provide an explicit sentinel distinct from naturally
        # black background regions in echocardiography.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, enc_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Use shared encoder (Scenic implementation of ViViT blocks)
        self.encoder_module = EchoVerseEncoder(
            tubelet=tubelet,
            input_shape=input_shape,
            enc_dim=enc_dim,
            enc_depth=enc_depth,
            enc_heads=enc_heads,
            enc_mlp=enc_mlp,
            enc_dropout=enc_dropout,
            enc_attn_dropout=enc_attn_dropout,
            enc_droplayer=enc_droplayer,
            include_cls=True,
            use_cls_in_sequence=True,
        )

        # The tubelet embedding and CLS token live only on encoder_module, which
        # forward() uses. Checkpoints written before this consolidation carry
        # top-level copies; see remap_legacy_mae_state_dict.

        # Project encoder → decoder dimension
        self.enc_to_dec = nn.Linear(enc_dim, dec_dim)

        # Decoder: MAE-style lightweight blocks
        self.decoder = nn.ModuleList([
            ScenicViViTBlock(
                dim=dec_dim,
                num_heads=dec_heads,
                mlp_dim=dec_mlp,
                dropout_rate=dec_dropout,
                attention_dropout_rate=dec_attn_dropout,
                droplayer_p=droplayer_p_for_layer(i, dec_depth, dec_droplayer),
            ) for i in range(dec_depth)
        ])

        # Reconstruction head: tokens → latent grid → pixel space
        self.dec_to_latent = nn.Linear(dec_dim, recon_latent)
        self.deconv = nn.ConvTranspose3d(
            in_channels=recon_latent,
            out_channels=1,
            kernel_size=tubelet,
            stride=tubelet,
            bias=True,
        )

    def forward(self, 
                video: torch.Tensor, 
                flow_clip: torch.Tensor,
                *,
                score_noise_std: float = 0.02,
                mask_ratio: float | None = None):
        """
        Forward pass with on-the-fly flow-guided masking and pixel-space reconstruction.
        
        Pipeline:
            1. Compute flow-guided masking indices (on-the-fly scoring)
            2. Tokenize video via tubelet embedding
            3. Add fixed positional encoding
            4. Encode visible tokens only (e.g. 90% masked = 314/3136 visible)
            5. Unshuffle encoded tokens + append mask tokens to restore full sequence
            6. Decode full sequence (visible + masked)
            7. Reconstruct video in pixel space via ConvTranspose3D
            8. Compute MSE loss on masked pixels only
        
        Args:
            video: (B, 1, T, H, W) normalized echo clip ∈ [0,1]
                   Expected: (B, 1, 32, 112, 112)
            flow_clip: (B, T, H, W) optical flow magnitude for masking
                       Expected: (B, 32, 112, 112)
            score_noise_std: Gaussian noise std for stochastic masking (default 0.02)
                             σ=0.0: deterministic (debugging)
                             σ=0.02: conservative stochasticity (recommended)
                             σ>0.05: high diversity (may dilute motion guidance)
            mask_ratio: Optional override for masking ratio (default: use self.mask_ratio)
        
        Returns:
            loss: Scalar MSE on masked pixels
            debug: Dict containing:
                - ids_keep: (B, N_keep) indices of visible tokens
                - ids_mask: (B, N_mask) indices of masked tokens
                - ids_restore: (B, N) unshuffle indices
                - pred_video: (B, 1, T, H, W) reconstructed video
                - mask_up: (B, 1, T, H, W) binary pixel mask
                - scores_grid: (B, Ttok, Htok, Wtok) motion score heatmap
        
        Loss computation:
            MSE = Σ[(pred - target)² × mask] / Σ[mask]
            Only masked pixels contribute to loss (MAE training paradigm).
        
        Example:
            >>> mae = EchoVerseMAE()
            >>> video = torch.rand(2, 1, 32, 112, 112)
            >>> flow = torch.rand(2, 32, 112, 112)
            >>> loss, debug = mae(video, flow, score_noise_std=0.02)
            >>> print(f"Loss: {loss.item():.4f}")
        """
        B = video.size(0)
        
        # Use provided mask_ratio or fall back to default
        mr = mask_ratio if mask_ratio is not None else self.mask_ratio

        # 1. Compute masking indices
        with torch.no_grad():
            if self.masking_strategy == "uniform_random":
                ids_keep, ids_mask, ids_restore, scores_grid = uniform_random_masking_indices(
                    B=B, N=self.N, mask_ratio=mr,
                    grid_shape=(self.t_tokens, self.h_tokens, self.w_tokens),
                    device=video.device,
                )
            elif self.masking_strategy == "random_center_biased":
                ids_keep, ids_mask, ids_restore, scores_grid = random_center_biased_masking_indices(
                    B=B, N=self.N, mask_ratio=mr,
                    grid_shape=(self.t_tokens, self.h_tokens, self.w_tokens),
                    device=video.device,
                )
            else:
                ids_keep, ids_mask, ids_restore, scores_grid = flow_guided_masking_indices(
                    flow_clip,
                    mask_ratio=mr,
                    PT=self.PT, PH=self.PH, PW=self.PW,
                    score_noise_std=score_noise_std,
                    normalize=True,
                )

        # 2. Tokenize video via tubelet embedding
        patch_tokens = self.encoder_module.tubelet(video)  # (B, N, enc_dim)

        # 3. Add positional encoding (encoder: CLS + N tokens)
        # NOTE: We apply positional encoding manually here instead of using
        # encoder_module.forward() to avoid double encoding and to have explicit
        # control over visible token positions.
        pos_enc_enc = sinusoidal_pos_embed(self.N + 1, self.enc_dim, device=video.device)
        cls = self.encoder_module.cls_token.expand(B, -1, -1)
        tokens_full = torch.cat([cls, patch_tokens], dim=1) + pos_enc_enc  # (B, N+1, enc_dim)

        cls_tok = tokens_full[:, :1, :]    # (B, 1, enc_dim) - spectator
        patches = tokens_full[:, 1:, :]    # (B, N, enc_dim) - video tokens

        # 4. Keep only visible tokens ((1 - mask_ratio) of the 3136 patch tokens)
        N_mask = ids_mask.shape[1]

        idx_keep = ids_keep.unsqueeze(-1).expand(-1, -1, self.enc_dim)  # (B, N_keep, enc_dim)
        visible = patches.gather(dim=1, index=idx_keep)                 # (B, N_keep, enc_dim)

        # 5. Encode visible tokens (CLS + visible)
        # NOTE: tokens already carry correct positional encoding from step 3
        # (each token retains the PE of its *original* grid position).
        # Do NOT add PE again here.
        x = torch.cat([cls_tok, visible], dim=1)  # (B, N_keep+1, enc_dim)

        # Run encoder blocks directly (not through encoder_module.forward() to avoid double pos)
        for blk in self.encoder_module.encoder:
            x = blk(x)

        enc_vis = x[:, 1:, :]  # (B, N_keep, enc_dim) - drop CLS

        # 6. Build full sequence with mask tokens
        mask_tokens = self.mask_token.expand(B, N_mask, self.enc_dim)  # (B, N_mask, enc_dim)
        dec_tokens_shuffled = torch.cat([enc_vis, mask_tokens], dim=1)  # (B, N, enc_dim)

        # 7. Unshuffle to original token order
        idx_restore = ids_restore.unsqueeze(-1).expand(-1, -1, self.enc_dim)
        dec_tokens = dec_tokens_shuffled.gather(dim=1, index=idx_restore)  # (B, N, enc_dim)

        # 8. Project to decoder dim + add positional encoding
        dec_tokens = self.enc_to_dec(dec_tokens)  # (B, N, dec_dim)
        # Add decoder-space positional encoding (full N tokens, in original grid order)
        pos_enc_dec = sinusoidal_pos_embed(self.N, self.dec_dim, device=video.device)
        dec_tokens = dec_tokens + pos_enc_dec  # (B, N, dec_dim)

        # 9. Run decoder blocks
        y = dec_tokens
        for blk in self.decoder:
            y = blk(y)

        # 10. Render to pixel space
        z = self.dec_to_latent(y)  # (B, N, recon_latent)
        # Reshape to grid: (B, Ttok, Htok, Wtok, recon_latent) → (B, recon_latent, Ttok, Htok, Wtok)
        z = z.view(B, self.t_tokens, self.h_tokens, self.w_tokens, -1).permute(0, 4, 1, 2, 3).contiguous()
        pred_video = self.deconv(z)  # (B, 1, T, H, W)

        # 11. Compute masked-only MSE
        mask_up = token_mask_to_pixel_mask(
            ids_mask, 
            B=B, 
            N=self.N,
            t_tokens=self.t_tokens, 
            h_tokens=self.h_tokens, 
            w_tokens=self.w_tokens,
            PT=self.PT, PH=self.PH, PW=self.PW,
            device=video.device, 
            dtype=pred_video.dtype
        )

        diff2 = (pred_video - video) ** 2  # Pixel-wise squared error
        loss = (diff2 * mask_up).sum() / (mask_up.sum() + 1e-8)  # Masked-only mean

        # 12. Return loss + debug tensors
        debug = {
            "ids_keep": ids_keep,
            "ids_mask": ids_mask,
            "ids_restore": ids_restore,
            "pred_video": pred_video,
            "mask_up": mask_up,
            "scores_grid": scores_grid,
        }
        return loss, debug

# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------

# Parameters the earlier layout stored twice: at the top level (used by forward,
# therefore trained) and under ``encoder_module.`` (unused, untrained).
_LEGACY_DUPLICATED_KEYS = ("tubelet.", "cls_token")


def remap_legacy_mae_state_dict(state_dict: dict) -> dict:
    """Rewrite a pre-consolidation MAE ``state_dict`` for the current layout.

    Older checkpoints carry both ``tubelet.*``/``cls_token`` (trained) and
    ``encoder_module.tubelet.*``/``encoder_module.cls_token`` (untrained). The
    top-level values are moved onto ``encoder_module.`` and the duplicates
    dropped.

    Returns a new dict. A state dict already in the current layout is unchanged.
    """
    def _is_legacy_toplevel(key: str) -> bool:
        return any(
            key == k or key.startswith(k)
            for k in _LEGACY_DUPLICATED_KEYS
        ) and not key.startswith("encoder_module.")

    legacy_keys = [k for k in state_dict if _is_legacy_toplevel(k)]
    if not legacy_keys:
        return dict(state_dict)

    remapped = {}
    for key, value in state_dict.items():
        if _is_legacy_toplevel(key):
            remapped[f"encoder_module.{key}"] = value
        elif key.startswith("encoder_module.") and any(
            key == f"encoder_module.{k}" or key.startswith(f"encoder_module.{k}")
            for k in _LEGACY_DUPLICATED_KEYS
        ):
            # Superseded by the top-level value handled above.
            continue
        else:
            remapped[key] = value
    return remapped
