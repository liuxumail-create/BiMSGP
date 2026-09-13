"""Bidirectional Mamba architecture used in the Genes manuscript."""

from __future__ import annotations

import torch
import torch.nn as nn

def _mamba_cls():
    try:
        from mamba_ssm import Mamba
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "mamba-ssm is required. Install with: "
            "pip install mamba-ssm causal-conv1d --no-build-isolation"
        ) from exc
    return Mamba


class BiMSGP(nn.Module):
    """Bidirectional Mamba stack + MLP decoder.

    Parameters
    ----------
    n_markers
        Sequence length (number of markers).
    d_model, d_state, n_layers
        Mamba width, state size, and depth per direction.
    residual
        If True, add a residual connection around each Mamba block.
    direction
        ``bidirectional``, ``forward``, ``backward``, or ``sum``.
    decoder
        ``wide`` is the Wheat599/Wheat2000 head (hidden = 4 * d_model);
        ``compact`` is the SoyBase head (hidden = 2 * d_model).
    n_outputs
        1 for regression or binary logits; number of classes for multiclass.
    """

    def __init__(
        self,
        n_markers: int,
        d_model: int = 64,
        d_state: int = 64,
        n_layers: int = 1,
        residual: bool = True,
        direction: str = "bidirectional",
        decoder: str = "wide",
        dropout: float = 0.1,
        n_outputs: int = 1,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        if direction not in {"bidirectional", "forward", "backward", "sum"}:
            raise ValueError(f"Unknown direction: {direction}")
        if decoder not in {"wide", "compact"}:
            raise ValueError(f"Unknown decoder: {decoder}")

        self.n_markers = n_markers
        self.d_model = d_model
        self.residual = residual
        self.direction = direction

        self.embedding = nn.Linear(1, d_model)
        Mamba = _mamba_cls()
        make_mamba = lambda: Mamba(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
        )

        use_fwd = direction in {"bidirectional", "forward", "sum"}
        use_bwd = direction in {"bidirectional", "backward", "sum"}
        self.mamba_fwd = nn.ModuleList([make_mamba() for _ in range(n_layers)]) if use_fwd else None
        self.mamba_bwd = nn.ModuleList([make_mamba() for _ in range(n_layers)]) if use_bwd else None
        self.norm_fwd = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)]) if use_fwd else None
        self.norm_bwd = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)]) if use_bwd else None

        fused_dim = d_model if direction in {"forward", "backward", "sum"} else 2 * d_model
        self.norm_final = nn.LayerNorm(fused_dim)

        if decoder == "wide":
            self.decoder = nn.Sequential(
                nn.Linear(fused_dim * n_markers, d_model * 4),
                nn.GELU(),
                nn.LayerNorm(d_model * 4),
                nn.Dropout(max(dropout, 0.15)),
                nn.Linear(d_model * 4, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, n_outputs),
            )
        else:
            self.decoder = nn.Sequential(
                nn.Linear(fused_dim * n_markers, d_model * 2),
                nn.GELU(),
                nn.LayerNorm(d_model * 2),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, n_outputs),
            )

    def _stack(self, x, mambas, norms):
        for mamba, norm in zip(mambas, norms):
            if self.residual:
                x = x + mamba(x)
            else:
                x = mamba(x)
            x = norm(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [B, L, 1] or [B, 1, L]
        if x.dim() == 3 and x.shape[1] == 1 and x.shape[-1] != 1:
            x = x.transpose(1, 2)
        x = self.embedding(x)

        feats = []
        if self.mamba_fwd is not None:
            feats.append(self._stack(x, self.mamba_fwd, self.norm_fwd))
        if self.mamba_bwd is not None:
            x_bwd = torch.flip(x, dims=[1])
            x_bwd = self._stack(x_bwd, self.mamba_bwd, self.norm_bwd)
            feats.append(torch.flip(x_bwd, dims=[1]))

        if self.direction == "sum":
            fused = feats[0] + feats[1]
        elif self.direction == "bidirectional":
            fused = torch.cat(feats, dim=-1)
        else:
            fused = feats[0]

        fused = self.norm_final(fused)
        out = self.decoder(fused.reshape(fused.size(0), -1))
        return out.squeeze(-1) if out.shape[-1] == 1 else out
