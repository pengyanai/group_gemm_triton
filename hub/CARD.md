---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}---

This is the repository card of {{ repo_id }} that has been pushed on the Hub. It was built to be used with the [`kernels` library](https://github.com/huggingface/kernels).

Single-kernel grouped GEMM + fused SwiGLU (fc1 forward & fc2 dgrad epilogues) for MoE training on NVIDIA `sm89` (Ada Lovelace: L40S/L40, RTX 4090/4080/4070), pure Triton, zero host sync (CUDA-graph capturable).

Scope: `bf16`/`fp16` only, gated SwiGLU only, single rank (no EP comm), validated on `sm89`.

## How to use
{% if functions %}

```python
# make sure `kernels` is installed: `pip install -U kernels`
from kernels import get_kernel

kernel_module = get_kernel("{{ repo_id }}", version={{ version }}, trust_remote_code=True)
y = kernel_module.moe_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj)
```
{% endif %}

## Available functions
{% if functions %}
{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% endif %}
{% if layers %}

## Available layers
{% for layer in layers %}
- `{{ layer }}`
{% endfor %}
{% endif %}
{% if upstream %}

## Source code

Upstream repository: {{ upstream }}
{% endif %}
