# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import os
from unittest.mock import Mock

import pytest
import torch

import vllm_omni.lora.manager as manager_mod
from vllm_omni.entrypoints.openai.utils import parse_lora_request, parse_lora_requests
from vllm_omni.lora.manager import LoRAManager
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _adapter(path):
    path.mkdir(parents=True)
    (path / "adapter_model.safetensors").write_bytes(b"v1")
    os.utime(path / "adapter_model.safetensors", (1, 1))
    return str(path)


def _id(path):
    return parse_lora_request({"name": "a", "path": path})[0].lora_int_id


def test_id_is_independent_of_path_spelling(tmp_path):
    (tmp_path / "x").mkdir()
    foo = _adapter(tmp_path / "lora" / "foo")
    (tmp_path / "current").symlink_to(foo)
    spellings = [foo, f"{foo}/", f"{tmp_path}/lora/./foo", f"{tmp_path}/x/../lora/foo", f"{tmp_path}/current"]
    assert len({_id(p) for p in spellings}) == 1
    with pytest.raises(ValueError, match="Duplicate"):
        parse_lora_requests([{"name": "a", "path": foo}, {"name": "b", "path": f"{foo}/"}])


def test_id_changes_when_adapter_is_rewritten_in_place(tmp_path):
    foo = _adapter(tmp_path / "foo")
    before = _id(foo)
    (tmp_path / "foo" / "adapter_model.safetensors").write_bytes(b"v2")  # same size
    os.utime(tmp_path / "foo" / "adapter_model.safetensors", (2, 2))
    assert _id(foo) != before


def test_remote_repo_id_is_not_resolved_against_cwd(tmp_path, monkeypatch):
    before = _id("org/adapter")
    monkeypatch.chdir(tmp_path)
    assert _id("org/adapter") == before


def test_reused_id_with_another_path_raises(tmp_path, monkeypatch):
    pipeline = torch.nn.Module()
    monkeypatch.setattr(manager_mod, "get_supported_lora_modules", lambda _: ["foo"])
    manager = LoRAManager(pipeline, torch.device("cpu"), torch.float32, max_cached_adapters=2)
    monkeypatch.setattr(manager, "_load_adapter", lambda _: (Mock(), Mock()))
    monkeypatch.setattr(manager, "_validate_adapter_targets", lambda _: None)
    monkeypatch.setattr(manager, "_replace_layers_with_lora", lambda _: None)
    monkeypatch.setattr(manager, "_activate_adapter", lambda *_: None)
    foo, bar = _adapter(tmp_path / "foo"), _adapter(tmp_path / "bar")

    assert manager.add_adapter(LoRARequest("foo", 5, foo))
    assert not manager.add_adapter(LoRARequest("foo", 5, f"{foo}/"))
    for call in (manager.add_adapter, manager.set_active_adapter):
        with pytest.raises(ValueError, match="already used"):
            call(LoRARequest("bar", 5, bar))
    assert manager.remove_adapter(5)
    assert manager.add_adapter(LoRARequest("bar", 5, bar))
