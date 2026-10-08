"""Token reshaping utilities for probe suites."""
import torch


def reshape_tokens(tokens, t_chunks: int, tokens_per_chunk: int) -> torch.Tensor:
    """
    Reshape flat token sequence to (B, T, S, D) format.
    
    Args:
        tokens: Either a tensor (B, N, D) or tuple (tokens, ...) from encoder
        t_chunks: Number of temporal chunks
        tokens_per_chunk: Number of spatial tokens per chunk
        
    Returns:
        Tensor of shape (B, T, S, D)
    """
    # Handle tuple output from encoder
    if isinstance(tokens, tuple):
        tokens = tokens[0]
    
    # Handle dict output
    if isinstance(tokens, dict):
        tokens = tokens.get("tokens", tokens.get("last_hidden_state"))
    
    if tokens.ndim == 4:
        # Already in (B, T, S, D) format
        return tokens
    
    # Assume (B, N, D) format - may include CLS token
    B, N, D = tokens.shape
    expected_N = t_chunks * tokens_per_chunk
    
    if N == expected_N + 1:
        # Remove CLS token (assumed to be first)
        tokens = tokens[:, 1:, :]
    elif N != expected_N:
        raise ValueError(
            f"Token count mismatch: got {N}, expected {expected_N} "
            f"(t_chunks={t_chunks} × tokens_per_chunk={tokens_per_chunk}) "
            f"or {expected_N + 1} with CLS"
        )
    
    return tokens.view(B, t_chunks, tokens_per_chunk, D)


def chunk_embed_mean(tokens: torch.Tensor) -> torch.Tensor:
    """
    Compute mean embedding per temporal chunk.
    
    Args:
        tokens: Tensor of shape (B, T, S, D) - temporal chunks × spatial tokens
        
    Returns:
        Tensor of shape (B, T, D) - mean over spatial dimension
    """
    # Handle tuple output from encoder
    if isinstance(tokens, tuple):
        tokens = tokens[0]
    
    # Handle dict output
    if isinstance(tokens, dict):
        tokens = tokens.get("tokens", tokens.get("last_hidden_state"))
    
    if tokens.ndim == 3:
        # Assume already (B, T, D) - return as-is
        return tokens
    
    if tokens.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, T, S, D), got {tokens.ndim}D")
    
    # (B, T, S, D) -> (B, T, D) via mean over spatial dim
    return tokens.mean(dim=2)