# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights

import vllm_omni.lora.manager as manager_mod
from vllm_omni.lora.manager import LoRAManager

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(("key", "warns"), [("foo", True), ("transformer_2.foo", False)])
def test_warns_when_one_adapter_binds_into_both_experts(monkeypatch, key, warns):
    monkeypatch.setattr(manager_mod, "get_supported_lora_modules", lambda _: ["foo"])
    manager = LoRAManager(torch.nn.Module(), torch.device("cpu"), torch.float32)
    layers = {name: Mock(n_slices=1) for name in ("transformer.foo", "transformer_2.foo")}
    manager._lora_modules = layers
    monkeypatch.setattr(manager, "_bind_moe_adapter_weights", lambda **_: False)
    warning = Mock()
    monkeypatch.setattr(manager_mod.logger, "warning", warning)
    weights = LoRALayerWeights(key, rank=1, lora_alpha=1, lora_a=torch.ones(1, 2), lora_b=torch.ones(2, 1))

    manager._bind_adapter_weights(LoRAModel(1, 1, {key: weights}), 1.0)

    assert warning.called is warns
    assert layers["transformer_2.foo"].set_lora.called
    assert layers["transformer.foo"].set_lora.called is warns
