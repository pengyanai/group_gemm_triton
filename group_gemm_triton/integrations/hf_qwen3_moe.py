"""Drop-in replacement for HF ``Qwen3MoeExperts.forward`` (transformers >= 5, fused expert params).

HF stores ``gate_up_proj`` as [E, 2F, H] (gate rows first) and ``down_proj`` as [E, H, F] --
exactly the layouts this package consumes, so no weight copy or re-layout is needed.

    from group_gemm_triton.integrations import patch_qwen3_moe
    n = patch_qwen3_moe(model)   # returns number of expert modules patched
"""

import types

import torch

from ..moe import moe_forward


def _fused_experts_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
    w1 = self.gate_up_proj
    w2 = self.down_proj
    if hidden_states.dtype != w1.dtype:
        hidden_states = hidden_states.to(w1.dtype)
    return moe_forward(hidden_states, top_k_index, top_k_weights, w1, w2)


def patch_qwen3_moe(model: torch.nn.Module) -> int:
    """Replace every Qwen3MoeExperts-like module's forward with the fused Triton path."""
    patched = 0
    for module in model.modules():
        gate_up = getattr(module, "gate_up_proj", None)
        down = getattr(module, "down_proj", None)
        if not (isinstance(gate_up, torch.Tensor) and isinstance(down, torch.Tensor)):
            continue
        if gate_up.dim() != 3 or down.dim() != 3 or gate_up.shape[1] != 2 * down.shape[2]:
            continue
        act = getattr(module, "act_fn", None)
        act_name = getattr(act, "__name__", type(act).__name__ if act is not None else "silu")
        if "silu" not in act_name.lower() and "swish" not in act_name.lower():
            raise ValueError(f"fused path implements SwiGLU only, module uses {act_name}")
        module.forward = types.MethodType(_fused_experts_forward, module)
        patched += 1
    if patched == 0:
        raise RuntimeError(
            "no fused-parameter expert module found; transformers < 5 keeps experts as a "
            "ModuleList of Linear layers, which this patch does not cover"
        )
    return patched
