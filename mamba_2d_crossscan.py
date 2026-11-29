# Project-specific two-dimensional Mamba wrapper for MEFlow.
# The four-direction scanning strategy is inspired by VMamba:
# https://github.com/MzeroMiko/VMamba
# This implementation uses the local pure-PyTorch Mamba module rather than
# VMamba's CUDA/Triton CrossScan implementation.

"""Four-direction 2D scanning built on the local pure-PyTorch Mamba."""

import torch
import torch.nn as nn
from mamba import Mamba, MambaConfig


class Mamba2D_CrossScan(nn.Module):
    """Four-direction 2D Mamba block with NCHW input and output."""
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, share_weights=True):
        """
        Args:
            dim: Number of channels, C.
            d_state: SSM state dimension.
            d_conv: Temporal convolution kernel size.
            expand: Expansion factor.
            share_weights: Whether all directions share Mamba weights.
        """
        super().__init__()
        self.dim = dim
        self.share_weights = share_weights

        # Construct the local pure-PyTorch Mamba configuration.
        config = MambaConfig(
            d_model=dim,
            n_layers=1,
            d_state=d_state,
            expand_factor=expand,
            d_conv=d_conv,
            use_cuda=False,
            pscan=True,
        )

        if share_weights:
            # Share one Mamba module across all directions.
            self.mamba = Mamba(config)
        else:
            # Use an independent Mamba module for each direction.
            self.mamba_fwd = Mamba(config)
            self.mamba_bwd = Mamba(config)
            self.mamba_trans = Mamba(config)
            self.mamba_trans_bwd = Mamba(config)

        # Normalize each sequence before scanning.
        self.norm = nn.LayerNorm(dim)

    def _flatten(self, x):
        """(B, C, H, W) → (B, H*W, C)"""
        B, C, H, W = x.shape
        return x.flatten(2).transpose(1, 2)

    def _unflatten(self, x, H, W):
        """(B, H*W, C) → (B, C, H, W)"""
        return x.transpose(1, 2).reshape(x.shape[0], -1, H, W)

    def _scan_one_direction(self, x, direction="fwd"):
        """
        Apply Mamba to one directional sequence.
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        seq = self._flatten(x)           # (B, H*W, C)
        seq = self.norm(seq)

        if self.share_weights:
            seq = self.mamba(seq)
        elif direction == "fwd":
            seq = self.mamba_fwd(seq)
        elif direction == "bwd":
            seq = self.mamba_bwd(seq)
        elif direction == "trans":
            seq = self.mamba_trans(seq)
        else:  # trans_bwd
            seq = self.mamba_trans_bwd(seq)

        out = self._unflatten(seq, H, W)  # (B, C, H, W)
        return out

    def forward(self, x):
        """
        x: (B, C, H, W)
        Returns: (B, C, H, W)
        """
        B, C, H, W = x.shape
        identity = x

        # Direction 1: original raster order.
        out1 = self._scan_one_direction(x, "fwd")

        # Direction 2: horizontally flipped raster order.
        x_hflip = x.flip(-1)
        out2 = self._scan_one_direction(x_hflip, "bwd")
        out2 = out2.flip(-1)

        # Direction 3: transposed raster order.
        x_trans = x.transpose(2, 3)
        out3 = self._scan_one_direction(x_trans, "trans")
        out3 = out3.transpose(2, 3)

        # Direction 4: transposed and horizontally flipped order.
        x_trans_hflip = x.transpose(2, 3).flip(-1)
        out4 = self._scan_one_direction(x_trans_hflip, "trans_bwd")
        out4 = out4.flip(-1).transpose(2, 3)

        # Fuse directional outputs and add the residual connection.
        out = out1 + out2 + out3 + out4

        return out + identity
