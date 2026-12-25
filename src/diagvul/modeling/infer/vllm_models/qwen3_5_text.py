from __future__ import annotations

from collections.abc import Iterable

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.models.interfaces import IsHybrid, SupportsMRoPE
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM

from diagvul.modeling.infer.qwen35_text_weights import AuditedQwen35TextWeights


logger = init_logger(__name__)


class DiagVulQwen3_5TextForCausalLM(
    Qwen3_5ForCausalLM,
    SupportsMRoPE,
    IsHybrid,
):
    """Qwen3.5 causal LM loaded from the frozen multimodal shard inventory."""

    EXPECTED_LOADED_RUNTIME_PARAMETERS = 331

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        hf_text_config = model_config.hf_text_config
        if hf_config is not hf_text_config:
            raise ValueError(
                "DiagVul Qwen3.5 text loader requires one top-level text config"
            )
        if getattr(hf_config, "model_type", None) != "qwen3_5_text":
            raise ValueError(
                "DiagVul Qwen3.5 text loader requires model_type=qwen3_5_text"
            )
        # vLLM 0.26 attaches Qwen3.5's hybrid-cache verifier only to the
        # ConditionalGeneration architecture name.  The run contract applies
        # that in-memory alias, then model_class_overrides resolves this exact
        # non-multimodal class.  The frozen on-disk config remains CausalLM.
        if getattr(hf_config, "architectures", None) != [
            "Qwen3_5ForConditionalGeneration"
        ]:
            raise ValueError(
                "DiagVul Qwen3.5 text loader requires the audited vLLM "
                "hybrid-config architecture alias"
            )
        if model_config.multimodal_config is not None:
            raise ValueError(
                "DiagVul Qwen3.5 text loader forbids a multimodal runtime config"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[object],
    ) -> tuple[torch.Tensor, int]:
        if mm_features:
            raise ValueError(
                "DiagVul Qwen3.5 text loader forbids multimodal input features"
            )
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config,
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            parallel_config.tensor_parallel_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        audited_weights = AuditedQwen35TextWeights(weights)
        loaded = super().load_weights(audited_weights)
        audited_weights.assert_complete()
        if len(loaded) != self.EXPECTED_LOADED_RUNTIME_PARAMETERS:
            raise ValueError(
                "Qwen3.5 loaded runtime parameter count mismatch: "
                f"expected={self.EXPECTED_LOADED_RUNTIME_PARAMETERS}, "
                f"actual={len(loaded)}"
            )
        logger.info(
            "Validated DiagVul Qwen3.5 text checkpoint tensor inventory: %s; "
            "loaded_runtime_parameters=%d",
            audited_weights.counts,
            len(loaded),
        )
        return loaded


__all__ = ["DiagVulQwen3_5TextForCausalLM"]
