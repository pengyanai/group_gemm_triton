import pytest
import torch

from .conftest import requires_cuda

pytestmark = requires_cuda

transformers = pytest.importorskip("transformers")


def test_patch_qwen3_moe_small_model():
    try:
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    except Exception as exc:  # noqa: BLE001  (transformers/torch version mismatch in some containers)
        pytest.skip(f"transformers cannot import Qwen3Moe here: {exc}")

    from group_gemm_triton.integrations import patch_qwen3_moe

    cfg = Qwen3MoeConfig(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=512,
        max_position_embeddings=128,
        decoder_sparse_step=1,
    )
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(cfg).cuda().to(torch.bfloat16)
    ids = torch.randint(0, 512, (2, 16), device="cuda")
    with torch.no_grad():
        ref = model(ids).logits.float()
    n = patch_qwen3_moe(model)
    assert n == 2
    with torch.no_grad():
        got = model(ids).logits.float()
    err = (got - ref).abs().max().item()
    assert err < 0.15 * ref.abs().max().item(), f"logit drift {err}"
    # backward runs end to end
    loss = model(ids, labels=ids).loss
    loss.backward()
