#!/usr/bin/env python
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Molmo2 packed + normal forward integration for VERL.

This module adds packed (remove padding) support by:
- Aligning token_type_ids to packed input_ids.
- Using a flash-attn varlen path when position_ids are non-monotonic.
"""

import logging
import os
import sys
from dataclasses import dataclass
from typing import Any, Optional, Union, List, cast

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.modeling_flash_attention_utils import flash_attn_supports_top_left_mask

from verl.models.transformers.qwen2_vl import _custom_flash_attention_forward

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass
class Molmo2CausalLMOutputForPPO(CausalLMOutputWithPast):
    """Output class for Molmo2 with PPO-specific fields."""

    log_probs: Optional[torch.FloatTensor] = None
    entropy: Optional[torch.FloatTensor] = None


def _align_token_type_ids(
    token_type_ids: Optional[Union[torch.Tensor, List[torch.Tensor]]],
    input_ids: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """
    Align token_type_ids to input_ids length and batch size.
    """
    if token_type_ids is None:
        return None

    if isinstance(token_type_ids, list):
        token_type_ids = torch.cat([t if t.dim() == 2 else t.unsqueeze(0) for t in token_type_ids], dim=0)

    if input_ids is None:
        return token_type_ids

    if token_type_ids.dim() == 1:
        token_type_ids = token_type_ids.unsqueeze(0)

    target_len = input_ids.shape[1]
    current_len = token_type_ids.shape[1]

    if current_len < target_len:
        pad_value = False if token_type_ids.dtype == torch.bool else 0
        token_type_ids = torch.nn.functional.pad(
            token_type_ids, (0, target_len - current_len), value=pad_value
        )
    elif current_len > target_len:
        token_type_ids = token_type_ids[:, :target_len]

    if token_type_ids.shape[0] != input_ids.shape[0]:
        logger.warning(
            "token_type_ids batch mismatch with input_ids; token_type_ids will be ignored. "
            f"{token_type_ids.shape=} {input_ids.shape=}"
        )
        return None

    return token_type_ids


def molmo2_bulk_forward(
    self,
    input_ids: Optional[torch.LongTensor],
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    image_token_pooling: Optional[torch.Tensor] = None,
    image_grids: Optional[torch.Tensor] = None,
    image_num_crops: Optional[torch.Tensor] = None,
    token_type_ids: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
    **kwargs,
):
    """
    Forward pass for Molmo2 model with packed + normal support.
    """
    token_type_ids = _align_token_type_ids(token_type_ids, input_ids)

    return self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        pixel_values=pixel_values,
        image_token_pooling=image_token_pooling,
        image_grids=image_grids,
        image_num_crops=image_num_crops,
        token_type_ids=token_type_ids,
        **kwargs,
    )


def molmo2_attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values: Optional[Any] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Attention forward that supports packed inputs via position_ids.
    """
    position_ids = kwargs.pop("position_ids", None)

    module = sys.modules[self.__module__]
    apply_rotary_pos_emb = getattr(module, "apply_rotary_pos_emb")
    eager_attention_forward = getattr(module, "eager_attention_forward")

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    qkv = self.att_proj(hidden_states)
    query_states, key_states, value_states = qkv.split(self.fused_dims, dim=-1)
    value_states = value_states.view(hidden_shape)

    if self.q_norm is not None and self.k_norm is not None and self.qk_norm_type != "qwen3":
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

    query_states = query_states.view(hidden_shape)
    key_states = key_states.view(hidden_shape)
    if self.q_norm is not None and self.k_norm is not None and self.qk_norm_type == "qwen3":
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

    dropout_rate = 0.0 if not self.training else self.attention_dropout

    if self.config._attn_implementation == "flash_attention_2":
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        q_len = query_states.shape[1]

        attn_output = _custom_flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            query_length=q_len,
            is_causal=self.is_causal,
            dropout=dropout_rate,
            softmax_scale=self.scaling,
            use_top_left_mask=flash_attn_supports_top_left_mask(),
            position_ids=position_ids,
        )
        assert attn_output is not None
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.attn_out(attn_output)
        return attn_output, None

    attention_interface = eager_attention_forward
    if self.config._attn_implementation != "eager":
        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=dropout_rate,
        scaling=self.scaling,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.attn_out(attn_output)
    return attn_output, attn_weights


def forward_with_normal_backend(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> CausalLMOutputWithPast:
    outputs = molmo2_bulk_forward(self, input_ids, **kwargs)
    hidden_states = outputs[0]
    logits = self.lm_head(hidden_states)

    return CausalLMOutputWithPast(
        logits=logits,
        hidden_states=outputs.hidden_states,
    )


def forward_with_torch_backend(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> Molmo2CausalLMOutputForPPO:
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    outputs = molmo2_bulk_forward(self, input_ids, **kwargs)
    hidden_states = outputs[0]

    if labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError(
            "To use forward_with_torch_backend, either labels or input_ids must be provided."
        )

    rolled_labels = cast(torch.LongTensor, rolled_labels.long())
    fused_linear_for_ppo = FusedLinearForPPO()
    log_probs, entropy = fused_linear_for_ppo.forward(
        hidden_states=hidden_states,
        vocab_weights=self.lm_head.weight,
        input_ids=rolled_labels,
        temperature=temperature,
    )

    return Molmo2CausalLMOutputForPPO(
        log_probs=log_probs,
        entropy=entropy,
        hidden_states=outputs.hidden_states,
    )


def forward_with_triton_backend(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> Molmo2CausalLMOutputForPPO:
    from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

    outputs = molmo2_bulk_forward(self, input_ids, **kwargs)
    hidden_states = outputs[0]

    if labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError(
            "To use forward_with_triton_backend, either labels or input_ids must be provided."
        )

    rolled_labels = rolled_labels.long()
    result = linear_cross_entropy(
        hidden_states,
        self.lm_head.weight,
        rolled_labels,
        temperature,
        "none",
    )
    assert result is not None
    log_probs, entropy = result

    return Molmo2CausalLMOutputForPPO(
        log_probs=log_probs,
        entropy=entropy,
        hidden_states=outputs.hidden_states,
    )
