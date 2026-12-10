"""
Shared Vision-Action Transformer Policy for Matched-Budget Tokenization Benchmarks.

Features:
  - MatchedBudgetTokenizer extracting EXACTLY B patches of shape (3, 8, 8) + 4D coords.
  - Shared Conv patch stem + Multi-Frequency Fourier Positional Encoding of (cx, cy, log_scale, cam_id).
  - Pre-LN Transformer Encoder fusing multi-scale visual tokens with proprioception.
  - Multi-Head Spatial Coordinate Attention readout (extracts attended visual features +
    soft-argmax expected 2D patch coordinates, giving strong sample-efficient 3D manipulation
    localization for ALL tokenization policies identically).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tokenizers import MatchedBudgetTokenizer


class FourierCoordEncoder(nn.Module):
    """Multi-frequency sinusoidal encoding for continuous (cx, cy, log_scale, cam_id)."""

    def __init__(self, in_dim: int = 4, num_freqs: int = 4, d_model: int = 160):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32) * math.pi
        self.register_buffer("freqs", freqs)
        feat_dim = in_dim * (1 + 2 * num_freqs)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords: (B, N, 4)
        ang = coords.unsqueeze(-1) * self.freqs  # (B, N, 4, F)
        enc = torch.cat(
            [coords, torch.sin(ang).flatten(-2), torch.cos(ang).flatten(-2)], dim=-1
        )
        return self.mlp(enc)


class FoveatedVisuomotorPolicy(nn.Module):
    """Shared visuomotor Transformer policy used identically across all 4 tokenization policies."""

    def __init__(
        self,
        policy: str,
        budget: int,
        proprio_dim: int = 11,
        d_model: int = 160,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.policy_name = policy
        self.budget = budget
        self.patch_size = 8
        self.num_coord_heads = 4

        self.tokenizer = MatchedBudgetTokenizer(
            policy=policy, budget=budget, proprio_dim=proprio_dim, patch_size=self.patch_size
        )

        # Shared patch encoder: (3, 8, 8) -> d_model
        self.patch_stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 4x4
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 2x2
            nn.GELU(),
            nn.Flatten(),  # 256
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
        )

        self.coord_enc = FourierCoordEncoder(in_dim=4, num_freqs=4, d_model=d_model)

        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.act_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # Multi-head spatial coordinate attention (soft-argmax over token coords)
        self.coord_attn_q = nn.Linear(d_model, self.num_coord_heads * 32)
        self.coord_attn_k = nn.Linear(d_model, self.num_coord_heads * 32)

        head_in = d_model * 2 + self.num_coord_heads * 4
        self.action_head = nn.Sequential(
            nn.Linear(head_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )

    def forward(
        self,
        scene_imgs: torch.Tensor,
        wrist_imgs: torch.Tensor,
        proprio: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = scene_imgs.shape[0]
        patches, coords, aux = self.tokenizer(scene_imgs, wrist_imgs, proprio)
        N = patches.shape[1]

        p_flat = patches.view(B * N, 3, self.patch_size, self.patch_size)
        tok = self.patch_stem(p_flat).view(B, N, -1)
        tok = tok + self.coord_enc(coords)

        prop_feat = self.proprio_proj(proprio)
        prop_tok = prop_feat.unsqueeze(1)
        act_tok = self.act_token.expand(B, 1, -1)

        seq = torch.cat([act_tok, prop_tok, tok], dim=1)
        h = self.encoder(seq)
        out = self.norm(h[:, 0])
        vis_h = self.norm(h[:, 2:])  # (B, N, d_model)

        # Spatial coordinate readout: expected (cx, cy, log_scale, cam_id) per attention head
        q = self.coord_attn_q(out).view(B, self.num_coord_heads, 1, 32)
        k = self.coord_attn_k(vis_h).view(B, N, self.num_coord_heads, 32).permute(0, 2, 1, 3)
        logits = torch.matmul(q, k.transpose(-1, -2)).squeeze(2) / math.sqrt(32.0)  # (B, H, N)
        weights = F.softmax(logits, dim=-1)
        exp_coords = torch.matmul(weights, coords)  # (B, H, 4)

        fused = torch.cat([out, prop_feat, exp_coords.reshape(B, -1)], dim=-1)
        raw_action = self.action_head(fused)

        dxyz = 0.05 * torch.tanh(raw_action[:, :3])
        grip = torch.sigmoid(raw_action[:, 3:4])
        action = torch.cat([dxyz, grip], dim=-1)
        return action, aux
