"""OLMoE loading and layer access helpers."""

from __future__ import annotations

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "allenai/OLMoE-1B-7B-0924"


def load_tokenizer(model_id: str = MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _move_to_device(model, device: str):
    """Move a model (including bnb-quantized modules) to a device module-wise.

    PreTrainedModel.to() rejects 8-bit/4-bit bitsandbytes models; calling .to()
    on each submodule bypasses that guard while bnb's quantized params (and
    their quant_state) are moved to the target device.
    """
    for name, module in model.named_modules():
        if name:
            module.to(device)
    return model


def load_model(
    model_id: str = MODEL_ID,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    quantize: str | None = None,
    **kwargs,
):
    """Load a causal LM in the given dtype (OLMoE by default).

    With device != "cpu", accelerate streams shards directly to the device,
    keeping peak host memory low (important for MPS with 7B-parameter models).
    With quantize="int8"/"int4", expert MLPs are loaded as bitsandbytes 8-bit /
    nf4 4-bit weights and the router ("gate") is kept in the original dtype, so
    the h_vis/h_blind decomposition remains exact w.r.t. the true router weight.
    """
    # transformers 4.x uses torch_dtype, 5.x renamed it to dtype
    dtype_kwarg = "dtype" if transformers.__version__.startswith("5") else "torch_dtype"
    load_kwargs = {dtype_kwarg: dtype, "low_cpu_mem_usage": True, **kwargs}
    if device != "cpu" and quantize in (None, "none"):
        load_kwargs["device_map"] = device
    if quantize == "int8":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=["gate"],
        )
        # Load on CPU first (bnb quantizes during load), then move module-wise:
        # device_map dispatch + .to() on 8-bit models is not supported.
        load_kwargs.pop("device_map", None)
    elif quantize == "int4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["gate"],
        )
        # Same CPU-first loading strategy as int8: device_map dispatch + .to()
        # on 4-bit models is not supported either.
        load_kwargs.pop("device_map", None)
    elif quantize not in (None, "none"):
        raise ValueError(f"unknown quantize option: {quantize!r} (supported: 'int4', 'int8', 'none')")
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if quantize in ("int8", "int4") and device != "cpu":
        model = _move_to_device(model, device)
    model.eval()
    return model


def get_moe_blocks(model) -> list[torch.nn.Module]:
    """Return the MoE block (gate + experts) of every decoder layer."""
    return [layer.mlp for layer in model.model.layers]


def get_router_weights(model) -> list[torch.Tensor]:
    """Router weight R_l of every layer, shape (num_experts, hidden_dim)."""
    return [block.gate.weight.detach() for block in get_moe_blocks(model)]
