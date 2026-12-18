import torch
import torch.nn as nn

from .moe import moe_forward


class GroupedGemmSwiGLUMoEExperts(nn.Module):
    """Drop-in Hub layer for transformers>=5 3D-parameter SwiGLU MoE experts (e.g. Qwen3MoeExperts).

    Expects the adopting module to hold:
      - gate_up_proj: [E, 2F, H] (gate rows first)
      - down_proj:    [E, H, F]
    """

    has_backward: bool = True
    can_torch_compile: bool = False

    gate_up_proj: torch.Tensor
    down_proj: torch.Tensor

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        w1 = self.gate_up_proj
        w2 = self.down_proj
        if hidden_states.dtype != w1.dtype:
            hidden_states = hidden_states.to(w1.dtype)
        return moe_forward(hidden_states, top_k_index, top_k_weights, w1, w2)


__all__ = ["GroupedGemmSwiGLUMoEExperts"]
