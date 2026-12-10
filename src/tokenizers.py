"""
Matched-Budget Visual Tokenizers for Fovea-Before-Force.

All four policies emit EXACTLY B visual tokens (B in {64, 128, 256}),
each represented as a (3, 16, 16) RGB patch plus a 4D coordinate descriptor
(cx, cy, log_scale, cam_id) so the downstream Transformer knows the exact
spatial position, resolution scale, and camera source of every token.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


POLICY_NAMES = ("uniform_grid", "static_center", "adaptive_fovea", "wrist_oracle")
TOKEN_BUDGETS = (64, 128, 256)

# Exact (rows, cols) grid factorizations for each budget
GRID_SHAPES: Dict[int, Tuple[int, int]] = {
    16: (4, 4),
    32: (4, 8),
    64: (8, 8),
    128: (8, 16),
    256: (16, 16),
}


def _extract_grid_patches(
    imgs: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    box_w: torch.Tensor,
    box_h: torch.Tensor,
    n_rows: int,
    n_cols: int,
    patch_size: int = 16,
    cam_id: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiably extract an (n_rows x n_cols) grid of patches inside the
    normalized bounding box centered at (cx, cy) with width box_w and height box_h.

    Args:
        imgs: (B, 3, H, W) float tensor in [0, 1]
        cx, cy, box_w, box_h: (B,) normalized in [0, 1]
    Returns:
        patches: (B, n_rows * n_cols, 3, patch_size, patch_size)
        coords:  (B, n_rows * n_cols, 4) -> (patch_cx, patch_cy, log_scale, cam_id)
    """
    B = imgs.shape[0]
    device = imgs.device
    dtype = imgs.dtype

    # Normalized offsets inside the box in [-0.5, 0.5]
    out_h = n_rows * patch_size
    out_w = n_cols * patch_size
    ys = torch.linspace(-0.5, 0.5, out_h, device=device, dtype=dtype)
    xs = torch.linspace(-0.5, 0.5, out_w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # (out_h, out_w)

    # Map to image coords in [0, 1], then to grid_sample [-1, 1]
    u = cx[:, None, None] + gx[None, :, :] * box_w[:, None, None]
    v = cy[:, None, None] + gy[None, :, :] * box_h[:, None, None]
    grid = torch.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], dim=-1)  # (B, out_h, out_w, 2)

    sampled = F.grid_sample(
        imgs, grid, mode="bilinear", padding_mode="border", align_corners=False
    )  # (B, 3, out_h, out_w)

    # Reshape into (B, n_rows * n_cols, 3, patch_size, patch_size)
    patches = sampled.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
    patches = patches.view(B, n_rows * n_cols, 3, patch_size, patch_size)

    # Compute center coordinates & scale for each patch
    py = torch.linspace(-0.5 + 0.5 / n_rows, 0.5 - 0.5 / n_rows, n_rows, device=device, dtype=dtype)
    px = torch.linspace(-0.5 + 0.5 / n_cols, 0.5 - 0.5 / n_cols, n_cols, device=device, dtype=dtype)
    pgy, pgx = torch.meshgrid(py, px, indexing="ij")
    pgx = pgx.reshape(1, -1)  # (1, N)
    pgy = pgy.reshape(1, -1)

    pcx = cx[:, None] + pgx * box_w[:, None]
    pcy = cy[:, None] + pgy * box_h[:, None]
    pscale = torch.log(torch.clamp(box_w[:, None] / n_cols, min=1e-3)).expand_as(pcx)
    pcam = torch.full_like(pcx, cam_id)
    coords = torch.stack([pcx, pcy, pscale, pcam], dim=-1)
    return patches, coords


class GazePredictor(nn.Module):
    """
    Lightweight Stage-1 active gaze network (~95K params).
    Reads a 64x64 coarse thumbnail + 11D proprioception and predicts
    fovea center (gx, gy) in [0.16, 0.84]^2 and zoom scale s in [0.22, 0.38].
    """

    def __init__(self, proprio_dim: int = 11):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(64 * 16 + proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, scene_imgs: torch.Tensor, proprio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        thumb = F.interpolate(scene_imgs, size=(64, 64), mode="bilinear", align_corners=False)
        feat = self.conv(thumb)
        raw = self.mlp(torch.cat([feat, proprio], dim=-1))
        gx = 0.16 + 0.68 * torch.sigmoid(raw[:, 0])
        gy = 0.16 + 0.68 * torch.sigmoid(raw[:, 1])
        scale = 0.22 + 0.16 * torch.sigmoid(raw[:, 2])
        return gx, gy, scale


class MatchedBudgetTokenizer(nn.Module):
    """Unified interface for all 4 matched-budget visual tokenization policies + ablations."""

    def __init__(
        self,
        policy: str,
        budget: int,
        proprio_dim: int = 10,
        patch_size: int = 16,
    ):
        super().__init__()
        assert budget in TOKEN_BUDGETS, f"Budget must be in {TOKEN_BUDGETS}"
        self.policy = policy
        self.budget = budget
        self.patch_size = patch_size

        if policy in ("adaptive_fovea", "adaptive_fovea_no_periphery", "adaptive_fovea_no_gaze_aux"):
            self.gaze_net = GazePredictor(proprio_dim=proprio_dim)
        else:
            self.gaze_net = None

    def forward(
        self,
        scene_imgs: torch.Tensor,
        wrist_imgs: torch.Tensor,
        proprio: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns:
            patches: (B, budget, 3, 16, 16)
            coords:  (B, budget, 4)
            aux: dict with optional 'gaze_xy' (B, 2) and 'gaze_scale' (B,)
        """
        B = scene_imgs.shape[0]
        device = scene_imgs.device
        dtype = scene_imgs.dtype
        half = torch.full((B,), 0.5, device=device, dtype=dtype)
        one = torch.full((B,), 1.0, device=device, dtype=dtype)
        aux: Dict[str, torch.Tensor] = {}

        if self.policy == "uniform_grid":
            nr, nc = GRID_SHAPES[self.budget]
            patches, coords = _extract_grid_patches(
                scene_imgs, half, half, one, one, nr, nc, self.patch_size, cam_id=0.0
            )
            return patches, coords, aux

        elif self.policy == "static_center":
            n_hi = self.budget // 2
            n_lo = self.budget - n_hi
            r_hi, c_hi = GRID_SHAPES[n_hi]
            r_lo, c_lo = GRID_SHAPES[n_lo]
            s_center = torch.full((B,), 0.36, device=device, dtype=dtype)
            p_hi, c_hi_t = _extract_grid_patches(
                scene_imgs, half, half, s_center, s_center, r_hi, c_hi, self.patch_size, cam_id=0.0
            )
            p_lo, c_lo_t = _extract_grid_patches(
                scene_imgs, half, half, one, one, r_lo, c_lo, self.patch_size, cam_id=0.0
            )
            return torch.cat([p_hi, p_lo], dim=1), torch.cat([c_hi_t, c_lo_t], dim=1), aux

        elif self.policy == "wrist_oracle":
            n_w = self.budget // 2
            n_s = self.budget - n_w
            r_w, c_w = GRID_SHAPES[n_w]
            r_s, c_s = GRID_SHAPES[n_s]
            p_w, c_w_t = _extract_grid_patches(
                wrist_imgs, half, half, one, one, r_w, c_w, self.patch_size, cam_id=1.0
            )
            p_s, c_s_t = _extract_grid_patches(
                scene_imgs, half, half, one, one, r_s, c_s, self.patch_size, cam_id=0.0
            )
            return torch.cat([p_w, p_s], dim=1), torch.cat([c_w_t, c_s_t], dim=1), aux

        elif self.policy == "adaptive_fovea_no_periphery":
            # Ablation: 100% of tokens spent inside the fovea crop (loses global obstacle/scene context)
            gx, gy, scale = self.gaze_net(scene_imgs, proprio)
            aux["gaze_xy"] = torch.stack([gx, gy], dim=-1)
            aux["gaze_scale"] = scale
            nr, nc = GRID_SHAPES[self.budget]
            patches, coords = _extract_grid_patches(
                scene_imgs, gx, gy, scale, scale, nr, nc, self.patch_size, cam_id=0.0
            )
            return patches, coords, aux

        elif self.policy in ("adaptive_fovea", "adaptive_fovea_no_gaze_aux"):
            # 3-Tier Quadtree Allocation: 50% Fovea Core + 25% Parafovea + 25% Coarse Periphery
            gx, gy, scale = self.gaze_net(scene_imgs, proprio)
            aux["gaze_xy"] = torch.stack([gx, gy], dim=-1)
            aux["gaze_scale"] = scale

            n_core = self.budget // 2
            n_para = self.budget // 4
            n_peri = self.budget - n_core - n_para

            r_c, c_c = GRID_SHAPES[n_core]
            r_m, c_m = GRID_SHAPES[n_para]
            r_p, c_p = GRID_SHAPES[n_peri]

            para_scale = torch.clamp(scale * 1.85, max=0.88)

            p_core, c_core = _extract_grid_patches(
                scene_imgs, gx, gy, scale, scale, r_c, c_c, self.patch_size, cam_id=0.0
            )
            p_para, c_para = _extract_grid_patches(
                scene_imgs, gx, gy, para_scale, para_scale, r_m, c_m, self.patch_size, cam_id=0.0
            )
            p_peri, c_peri = _extract_grid_patches(
                scene_imgs, half, half, one, one, r_p, c_p, self.patch_size, cam_id=0.0
            )
            patches = torch.cat([p_core, p_para, p_peri], dim=1)
            coords = torch.cat([c_core, c_para, c_peri], dim=1)
            return patches, coords, aux

        else:
            raise ValueError(f"Unknown policy: {self.policy}")


def compute_quadtree_boxes(
    gx: float, gy: float, scale: float, budget: int = 64
) -> List[Dict[str, float]]:
    """Return normalized patch boxes [{x0, y0, x1, y1, tier}] for visualization."""
    boxes = []
    n_core = budget // 2
    n_para = budget // 4
    n_peri = budget - n_core - n_para
    tiers = [
        ("periphery", 0.5, 0.5, 1.0, GRID_SHAPES[n_peri]),
        ("parafovea", gx, gy, min(0.88, scale * 1.85), GRID_SHAPES[n_para]),
        ("fovea", gx, gy, scale, GRID_SHAPES[n_core]),
    ]
    for tier_name, cx, cy, s, (nr, nc) in tiers:
        x_start = cx - 0.5 * s
        y_start = cy - 0.5 * s
        dw = s / nc
        dh = s / nr
        for r in range(nr):
            for c in range(nc):
                x0 = max(0.0, min(1.0, x_start + c * dw))
                y0 = max(0.0, min(1.0, y_start + r * dh))
                x1 = max(0.0, min(1.0, x0 + dw))
                y1 = max(0.0, min(1.0, y0 + dh))
                boxes.append(
                    {
                        "x0": round(x0, 4),
                        "y0": round(y0, 4),
                        "x1": round(x1, 4),
                        "y1": round(y1, 4),
                        "tier": tier_name,
                    }
                )
    return boxes
