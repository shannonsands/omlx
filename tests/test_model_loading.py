# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.utils.model_loading.maybe_load_custom_quantization."""

import json
import sys
import types

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.model_settings import ModelSettings
from omlx.utils.model_loading import (
    apply_static_adapter,
    maybe_load_custom_quantization,
    model_cache_name,
    resolve_static_adapter_base_model,
    validate_static_adapter,
)


def _write_config(tmp_path, body: str) -> str:
    (tmp_path / "config.json").write_text(body)
    return str(tmp_path)


def _write_adapter(
    tmp_path,
    fine_tune_type: str = "lora",
    base_model: str | None = "base-model",
):
    adapter = tmp_path / f"{fine_tune_type}-adapter"
    adapter.mkdir()
    config = {
        "fine_tune_type": fine_tune_type,
        "num_layers": 2,
        "lora_parameters": {
            "rank": 8,
            "scale": 16,
            "dropout": 0.0,
        },
    }
    if base_model is not None:
        config["base_model_name_or_path"] = base_model
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    (adapter / "adapters.safetensors").write_bytes(b"weights")
    return adapter


def _write_peft_adapter(tmp_path):
    adapter = tmp_path / "peft-adapter"
    adapter.mkdir()
    config = {
        "base_model_name_or_path": "unsloth/Qwen3.5-9B",
        "peft_type": "LORA",
        "r": 2,
        "lora_alpha": 4,
        "lora_dropout": 0.0,
        "task_type": "CAUSAL_LM",
    }
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    mx.save_safetensors(
        str(adapter / "adapter_model.safetensors"),
        {
            "base_model.model.model.layers.0.proj.lora_A.weight": mx.ones((2, 3)),
            "base_model.model.model.layers.0.proj.lora_B.weight": mx.ones((4, 2)),
        },
    )
    return adapter


class _FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4)


class _FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_FakeBlock()]


class TestNoDispatch:
    """Cases where the dispatcher should return None and let the caller
    fall back to the standard mlx-lm/mlx-vlm load path."""

    def test_missing_config_returns_none(self, tmp_path):
        # tmp_path has no config.json
        assert maybe_load_custom_quantization(str(tmp_path), is_vlm=False) is None

    def test_malformed_config_returns_none(self, tmp_path):
        path = _write_config(tmp_path, "{not valid json")
        assert maybe_load_custom_quantization(path, is_vlm=False) is None

    def test_no_quantization_config_returns_none(self, tmp_path):
        path = _write_config(tmp_path, '{"model_type": "llama"}')
        assert maybe_load_custom_quantization(path, is_vlm=False) is None

    def test_empty_quant_method_returns_none(self, tmp_path):
        path = _write_config(tmp_path, '{"quantization_config": {}}')
        assert maybe_load_custom_quantization(path, is_vlm=False) is None

    def test_unknown_quant_method_returns_none(self, tmp_path):
        # Methods we don't dispatch on (mlx-lm may or may not handle them
        # natively; either way the dispatcher stays out of the way).
        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "awq"}}',
        )
        assert maybe_load_custom_quantization(path, is_vlm=False) is None


def _install_paroquant_stub(monkeypatch, load_impl):
    """Register a minimal paroquant.inference.backends.mlx.load stub."""
    names = [
        "paroquant",
        "paroquant.inference",
        "paroquant.inference.backends",
        "paroquant.inference.backends.mlx",
    ]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    load_mod = types.ModuleType("paroquant.inference.backends.mlx.load")
    load_mod.load = load_impl
    monkeypatch.setitem(
        sys.modules, "paroquant.inference.backends.mlx.load", load_mod
    )


class TestParoquantDispatch:
    """Cases where quant_method == 'paroquant'."""

    def test_paroquant_missing_raises_install_hint(self, tmp_path, monkeypatch):
        # Force the import to fail: shadow the package with a sentinel that
        # blocks submodule resolution. setitem(..., None) makes `import X`
        # raise ImportError in the standard machinery.
        for name in [
            "paroquant",
            "paroquant.inference",
            "paroquant.inference.backends",
            "paroquant.inference.backends.mlx",
            "paroquant.inference.backends.mlx.load",
        ]:
            monkeypatch.setitem(sys.modules, name, None)

        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "paroquant"}}',
        )
        with pytest.raises(ImportError, match="paroquant"):
            maybe_load_custom_quantization(path, is_vlm=False)

    def test_paroquant_text_load_returns_tuple(self, tmp_path, monkeypatch):
        def fake_load(model_path, force_text):
            assert force_text is True
            return "MODEL", "PROC", False

        _install_paroquant_stub(monkeypatch, fake_load)

        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "paroquant"}}',
        )
        result = maybe_load_custom_quantization(path, is_vlm=False)
        assert result == ("MODEL", "PROC")

    def test_paroquant_vlm_load_returns_tuple(self, tmp_path, monkeypatch):
        def fake_load(model_path, force_text):
            assert force_text is False
            return "VLM_MODEL", "VLM_PROC", True

        _install_paroquant_stub(monkeypatch, fake_load)

        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "paroquant"}}',
        )
        result = maybe_load_custom_quantization(path, is_vlm=True)
        assert result == ("VLM_MODEL", "VLM_PROC")

    def test_paroquant_text_only_for_vlm_load_raises(
        self, tmp_path, monkeypatch
    ):
        # is_vlm=True but the loader returned (..., loaded_is_vlm=False).
        def fake_load(model_path, force_text):
            return "MODEL", "PROC", False

        _install_paroquant_stub(monkeypatch, fake_load)

        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "paroquant"}}',
        )
        with pytest.raises(ValueError, match="text-only"):
            maybe_load_custom_quantization(path, is_vlm=True)

    def test_quant_method_case_insensitive(self, tmp_path, monkeypatch):
        # The dispatcher lowercases quant_method, so mixed-case configs
        # (e.g. produced by other tooling) still hit the paroquant path.
        captured = {}

        def fake_load(model_path, force_text):
            captured["called"] = True
            return "M", "P", False

        _install_paroquant_stub(monkeypatch, fake_load)
        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "ParoQuant"}}',
        )
        assert maybe_load_custom_quantization(path, is_vlm=False) == ("M", "P")
        assert captured["called"] is True


class TestStaticAdapters:
    def test_validate_accepts_lora_and_dora(self, tmp_path):
        lora = _write_adapter(tmp_path, "lora")
        dora = _write_adapter(tmp_path, "dora")

        assert validate_static_adapter(lora)["fine_tune_type"] == "lora"
        assert validate_static_adapter(dora)["fine_tune_type"] == "dora"
        assert validate_static_adapter(lora)["adapter_format"] == "mlx_lm"
        assert (
            validate_static_adapter(lora)["base_model_name_or_path"]
            == "base-model"
        )

    def test_validate_accepts_peft_lora(self, tmp_path):
        adapter = _write_peft_adapter(tmp_path)

        info = validate_static_adapter(adapter)

        assert info["adapter_format"] == "peft"
        assert info["fine_tune_type"] == "lora"
        assert info["base_model_name_or_path"] == "unsloth/Qwen3.5-9B"
        assert info["task_type"] == "CAUSAL_LM"
        assert info["weights_filename"] == "adapter_model.safetensors"

    def test_validate_rejects_unsupported_adapter_type(self, tmp_path):
        adapter = _write_adapter(tmp_path, "full")

        with pytest.raises(ValueError, match="Unsupported adapter"):
            validate_static_adapter(adapter)

    def test_validate_requires_weights(self, tmp_path):
        adapter = _write_adapter(tmp_path, "lora")
        (adapter / "adapters.safetensors").unlink()

        with pytest.raises(FileNotFoundError, match="Adapter weights"):
            validate_static_adapter(adapter)

    def test_apply_static_adapter_calls_mlx_lm_loader(self, tmp_path, monkeypatch):
        adapter = _write_adapter(tmp_path, "dora")
        calls = {}

        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.__path__ = []
        tuner = types.ModuleType("mlx_lm.tuner")
        tuner.__path__ = []
        utils = types.ModuleType("mlx_lm.tuner.utils")

        def fake_load_adapters(model, adapter_path):
            calls["model"] = model
            calls["adapter_path"] = adapter_path
            return "ADAPTED"

        utils.load_adapters = fake_load_adapters
        monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
        monkeypatch.setitem(sys.modules, "mlx_lm.tuner", tuner)
        monkeypatch.setitem(sys.modules, "mlx_lm.tuner.utils", utils)

        assert apply_static_adapter("MODEL", adapter) == "ADAPTED"
        assert calls == {
            "model": "MODEL",
            "adapter_path": str(adapter.resolve()),
        }

    def test_apply_static_adapter_translates_peft_lora_weights(self, tmp_path):
        adapter = _write_peft_adapter(tmp_path)
        model = _FakeModel()

        adapted = apply_static_adapter(model, adapter)

        assert adapted is model
        assert adapted.layers[0].proj.lora_a.shape == (3, 2)
        assert adapted.layers[0].proj.lora_b.shape == (2, 4)
        assert bool(mx.all(adapted.layers[0].proj.lora_a == 1.0))
        assert bool(mx.all(adapted.layers[0].proj.lora_b == 1.0))

    def test_model_cache_name_includes_adapter_fingerprint(self, tmp_path):
        adapter = _write_adapter(tmp_path, "lora")
        settings = ModelSettings(adapter_path=str(adapter))

        base_name = model_cache_name("/models/base", ModelSettings())
        adapted_name = model_cache_name("/models/base", settings)

        assert base_name == "/models/base"
        assert adapted_name.startswith("/models/base::static_adapter::adapter:")

        (adapter / "adapters.safetensors").write_bytes(b"changed weights")
        changed_name = model_cache_name("/models/base", settings)
        assert changed_name != adapted_name

    def test_resolve_static_adapter_base_model(self, tmp_path):
        local_base = tmp_path / "base-model"
        local_base.mkdir()
        candidates = [
            {"id": "other", "model_path": str(tmp_path / "other")},
            {"id": "base-model", "model_path": str(local_base)},
        ]

        assert (
            resolve_static_adapter_base_model("org/base-model", candidates)
            == "base-model"
        )
        assert (
            resolve_static_adapter_base_model(str(local_base), candidates)
            == "base-model"
        )
        assert resolve_static_adapter_base_model("missing", candidates) is None
