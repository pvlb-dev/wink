"""Rotary position embedding with explicit per-token positions.

This is tardits' :class:`GyRoPE` rotor, with one difference: the position is
supplied per token instead of being inferred from the sequence index. RAT uses
the row index; Hyper uses row and column rotors sequentially.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from tardits.modules.core import cd_mul


class PositionGyRoPE(nn.Module):
    """GyRoPE with an explicit per-token position vector.

    The rotor math is the tardits GyRoPE math. The difference is that positions
    are supplied instead of inferred from a contiguous sequence, so the same
    module can rotate by row indices, column indices, or any other position map.
    """

    def __init__(self, head_size: int, n_head: int, level: int = 1):
        super().__init__()
        if head_size < 1 or n_head < 1:
            raise ValueError("head_size and n_head must be positive")
        if level < 1:
            raise ValueError(f"level must be >= 1, got {level}")
        self.head_size = int(head_size)
        self.n_head = int(n_head)
        self.level = int(level)
        self.hyper_dim = 2 ** (level - 1)
        self.real_imag_dim = (2**level) - 1

        self.theta = nn.Parameter(torch.empty(n_head, head_size))
        self.axis_params = nn.Parameter(
            torch.empty(n_head, head_size, self.real_imag_dim)
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            self.theta.uniform_(-2.0 * math.pi, 2.0 * math.pi)
            axis = torch.randn(self.n_head, self.head_size, self.real_imag_dim)
            axis_norm = torch.linalg.vector_norm(
                axis, ord=2, dim=-1, keepdim=True
            ).clamp(min=1e-8)
            self.axis_params.copy_(axis / axis_norm)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Rotate ``[B, n_head, T, head_size, hyper_dim]`` by row positions.

        ``positions`` is ``[T]`` and contains the row index for each patch token.
        """
        if x.ndim != 5:
            raise ValueError(
                f"expected [B, n_head, T, head_size, hyper_dim], got {tuple(x.shape)}"
            )
        if positions.ndim != 1 or positions.shape[0] != x.shape[2]:
            raise ValueError(
                "positions must be [T] matching the token dimension; got "
                f"{tuple(positions.shape)} for T={x.shape[2]}"
            )

        axis = self.axis_params
        axis_norm = torch.linalg.vector_norm(
            axis, ord=2, dim=-1, keepdim=True
        ).clamp(min=1e-8)
        u = axis / axis_norm

        # [n_head, T, head_size]
        phi = torch.einsum("nh,t->nth", self.theta, positions.float())
        r_phi = phi.unsqueeze(0).unsqueeze(-1)
        cos_p = torch.cos(r_phi)
        sin_p = torch.sin(r_phi)

        u_expanded = u.unsqueeze(0).unsqueeze(2)
        imag_part = sin_p * u_expanded
        real_components = torch.cat([cos_p, imag_part], dim=-1)

        # Keep the GyRoPE component ordering: [real0, imag0, real1, imag1, ...].
        r_real = real_components[..., 0::2]
        r_imag = real_components[..., 1::2]
        rotor = torch.complex(r_real, r_imag)
        return cd_mul(x, rotor, level=self.level)


class RowGyRoPE(PositionGyRoPE):
    """Backward-compatible name for row-index rotation."""
