# SPDX-License-Identifier: Apache-2.0
"""Model loading helpers with post-load transforms."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import mlx.nn as nn
from mlx.utils import tree_unflatten

logger = logging.getLogger(__name__)

_VLM_TEXT_PREFIX = "language_model."

_MLX_LM_LOAD_CONFIG_PATCHED = False

SUPPORTED_STATIC_ADAPTER_TYPES = frozenset({"lora", "dora"})
SUPPORTED_STATIC_ADAPTER_FORMATS = frozenset({"mlx_lm", "mlx_vlm", "peft"})


def normalize_adapter_path(adapter_path: Any | None) -> str | None:
    """Normalize an optional adapter path to an absolute local path string."""
    if adapter_path is None:
        return None
    if isinstance(adapter_path, Path):
        raw = str(adapter_path)
    elif isinstance(adapter_path, str):
        raw = adapter_path
    else:
        raise TypeError(
            f"adapter_path must be a string or Path, got {type(adapter_path).__name__}"
        )
    raw = raw.strip()
    if not raw:
        return None
    return str(Path(raw).expanduser().resolve(strict=False))


def _adapter_path_obj(adapter_path: Any) -> Path:
    normalized = normalize_adapter_path(adapter_path)
    if not normalized:
        raise ValueError("adapter_path is empty")
    return Path(normalized)


def read_static_adapter_config(adapter_path: Any) -> dict[str, Any]:
    """Read an adapter_config.json file."""
    path = _adapter_path_obj(adapter_path)
    config_path = path / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"adapter_config.json not found for adapter path: {path}"
        )
    try:
        with config_path.open(encoding="utf-8") as f:
            config = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid adapter_config.json at {config_path}: {e}") from e
    if not isinstance(config, dict):
        raise ValueError(f"adapter_config.json at {config_path} must contain an object")
    return config


def _adapter_base_model(config: dict[str, Any]) -> str | None:
    base_model = config.get("base_model_name_or_path")
    if base_model is not None:
        return str(base_model).strip() or None
    return None


def _adapter_task_type(config: dict[str, Any]) -> str | None:
    task_type = config.get("task_type")
    if task_type is not None:
        return str(task_type).strip() or None
    return None


def _weights_path(path: Path, filename: str) -> Path:
    weights = path / filename
    if not weights.exists():
        raise FileNotFoundError(f"Adapter weights not found: {weights}")
    return weights


def validate_static_adapter(adapter_path: Any) -> dict[str, Any]:
    """Validate a static LoRA/DoRA adapter directory.

    Supported formats:
    - MLX-LM LoRA/DoRA: ``adapter_config.json`` + ``adapters.safetensors``
      with ``lora_parameters`` and optional ``fine_tune_type``.
    - MLX-VLM LoRA: ``adapter_config.json`` + ``adapters.safetensors`` with
      ``rank``/``alpha``/``dropout``.
    - PEFT LoRA: ``adapter_config.json`` + ``adapter_model.safetensors`` with
      ``peft_type=LORA``.
    """
    path = _adapter_path_obj(adapter_path)
    if not path.exists():
        raise FileNotFoundError(f"Adapter path does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"Adapter path must be a directory: {path}")

    config = read_static_adapter_config(path)
    base_model = _adapter_base_model(config)
    task_type = _adapter_task_type(config)

    info: dict[str, Any] = {
        "path": str(path),
        "base_model_name_or_path": base_model,
        "task_type": task_type,
        "config": config,
    }

    if (
        config.get("peft_type") is not None
        or (path / "adapter_model.safetensors").exists()
    ):
        peft_type = str(config.get("peft_type", "")).lower()
        if peft_type != "lora":
            raise ValueError(
                f"Unsupported PEFT adapter peft_type={peft_type!r}; "
                "supported value is: LORA"
            )
        if not isinstance(config.get("r"), int):
            raise ValueError("PEFT adapter_config.json must include integer r")
        if not isinstance(config.get("lora_alpha"), (int, float)):
            raise ValueError("PEFT adapter_config.json must include numeric lora_alpha")
        if bool(config.get("use_dora", False)):
            raise ValueError(
                "PEFT DoRA adapters are not supported yet; MLX-LM DoRA adapters "
                "with adapters.safetensors are supported."
            )
        weights_path = _weights_path(path, "adapter_model.safetensors")
        info.update({
            "adapter_format": "peft",
            "fine_tune_type": "lora",
            "weights_filename": "adapter_model.safetensors",
            "weights_path": str(weights_path),
        })
        return info

    # MLX-VLM's LoRA trainer writes a compact config with rank/alpha/dropout.
    if "rank" in config and "lora_parameters" not in config:
        if not isinstance(config.get("rank"), int):
            raise ValueError("MLX-VLM adapter_config.json must include integer rank")
        if not isinstance(config.get("alpha"), (int, float)):
            raise ValueError("MLX-VLM adapter_config.json must include numeric alpha")
        if not isinstance(config.get("dropout", 0.0), (int, float)):
            raise ValueError("MLX-VLM adapter_config.json must include numeric dropout")
        weights_path = _weights_path(path, "adapters.safetensors")
        info.update({
            "adapter_format": "mlx_vlm",
            "fine_tune_type": "lora",
            "weights_filename": "adapters.safetensors",
            "weights_path": str(weights_path),
        })
        return info

    adapter_type = str(config.get("fine_tune_type", "lora")).lower()
    if adapter_type not in SUPPORTED_STATIC_ADAPTER_TYPES:
        supported = ", ".join(sorted(SUPPORTED_STATIC_ADAPTER_TYPES))
        raise ValueError(
            f"Unsupported adapter fine_tune_type={adapter_type!r}; "
            f"supported values are: {supported}"
        )
    if not isinstance(config.get("num_layers"), int):
        raise ValueError("adapter_config.json must include integer num_layers")
    if not isinstance(config.get("lora_parameters"), dict):
        raise ValueError("adapter_config.json must include lora_parameters object")

    weights_path = _weights_path(path, "adapters.safetensors")
    info.update({
        "adapter_format": "mlx_lm",
        "fine_tune_type": adapter_type,
        "weights_filename": "adapters.safetensors",
        "weights_path": str(weights_path),
    })
    return info


def resolve_static_adapter_base_model(
    base_model_name_or_path: str | None,
    candidates: list[dict[str, Any]],
) -> str | None:
    """Resolve an adapter base-model hint to a discovered local model id."""
    if not base_model_name_or_path:
        return None

    raw = base_model_name_or_path.strip()
    if not raw:
        return None

    ref = raw.rstrip("/").lower()
    ref_tail = ref.rsplit("/", 1)[-1] if "/" in ref else ref
    ref_path = None
    candidate_ref_path = Path(raw).expanduser()
    if candidate_ref_path.is_absolute() or candidate_ref_path.exists():
        ref_path = str(candidate_ref_path.resolve(strict=False)).lower()

    for candidate in candidates:
        model_id = str(candidate.get("id") or candidate.get("model_id") or "").strip()
        model_path = str(candidate.get("model_path") or "").strip()
        names = {model_id.lower()}
        if model_path:
            names.add(Path(model_path).name.lower())
        if ref in names or ref_tail in names:
            return model_id or None
        if ref_path and model_path:
            candidate_path = str(Path(model_path).expanduser().resolve(strict=False))
            if ref_path == candidate_path.lower():
                return model_id or None

    return None


def _resolve_peft_module_name(
    peft_module_name: str,
    module_names: set[str],
) -> str | None:
    candidates: list[str] = []

    def add(candidate: str) -> None:
        candidate = candidate.strip(".")
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    add(peft_module_name)
    candidate = peft_module_name
    changed = True
    while changed:
        changed = False
        for prefix in ("base_model.model.", "model."):
            if candidate.startswith(prefix):
                candidate = candidate[len(prefix):]
                add(candidate)
                changed = True

    for anchor in ("language_model.", "model.layers.", "layers."):
        if anchor in peft_module_name:
            add(peft_module_name[peft_module_name.index(anchor):])
    if "language_model." in peft_module_name:
        tail = peft_module_name.split("language_model.", 1)[1]
        add(tail)

    for candidate in candidates:
        if candidate in module_names:
            return candidate

    suffix_matches = {
        name
        for name in module_names
        for candidate in candidates
        if name.endswith(f".{candidate}") or candidate.endswith(f".{name}")
    }
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return None


def _peft_lora_pairs(weights: dict[str, Any]) -> dict[str, tuple[str, str]]:
    pairs: dict[str, tuple[str, str]] = {}
    for key in weights:
        if not key.endswith(".lora_A.weight"):
            continue
        module_name = key[: -len(".lora_A.weight")]
        b_key = f"{module_name}.lora_B.weight"
        if b_key in weights:
            pairs[module_name] = (key, b_key)
    return pairs


def _apply_peft_static_adapter(model: Any, info: dict[str, Any]) -> Any:
    """Apply a PEFT LoRA adapter by translating A/B tensor names to MLX LoRA."""
    if info["fine_tune_type"] == "dora":
        raise ValueError(
            "PEFT DoRA adapters are not supported yet; MLX-LM DoRA adapters "
            "with adapters.safetensors are supported."
        )

    import mlx.core as mx
    from mlx_lm.tuner.lora import LoRALinear

    config = info["config"]
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    dropout = float(config.get("lora_dropout", 0.0) or 0.0)
    scale = alpha / rank
    weights = mx.load(info["weights_path"])
    peft_pairs = _peft_lora_pairs(weights)
    if not peft_pairs:
        raise ValueError(
            f"No PEFT LoRA tensors found in adapter weights: {info['weights_path']}"
        )

    module_map = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (nn.Linear, nn.QuantizedLinear))
    }
    module_names = set(module_map)
    replacements = []
    translated_weights = []

    for peft_name, (a_key, b_key) in peft_pairs.items():
        module_name = _resolve_peft_module_name(peft_name, module_names)
        if module_name is None:
            continue
        module = module_map[module_name]
        replacements.append((
            module_name,
            LoRALinear.from_base(
                module,
                r=rank,
                dropout=dropout,
                scale=scale,
            ),
        ))
        translated_weights.extend([
            (f"{module_name}.lora_a", weights[a_key].T),
            (f"{module_name}.lora_b", weights[b_key].T),
        ])

    if not replacements:
        raise ValueError(
            "PEFT adapter did not match any linear layers in the loaded model."
        )

    model.update_modules(tree_unflatten(replacements))
    model.load_weights(translated_weights, strict=False)
    return model


def apply_static_adapter(
    model: Any,
    adapter_path: Any,
    *,
    is_vlm: bool = False,
) -> Any:
    """Apply a validated static LoRA/DoRA adapter to an already-loaded model."""
    info = validate_static_adapter(adapter_path)

    logger.info(
        "Loading static %s %s adapter from %s",
        info["adapter_format"],
        info["fine_tune_type"].upper(),
        info["path"],
    )

    if info["adapter_format"] == "peft":
        return _apply_peft_static_adapter(model, info)

    if info["adapter_format"] == "mlx_vlm":
        if not is_vlm:
            raise ValueError("MLX-VLM adapters require a VLM model load path")
        from mlx_vlm.trainer.utils import apply_lora_layers

        return apply_lora_layers(model, info["path"])

    from mlx_lm.tuner.utils import load_adapters

    if is_vlm and hasattr(model, "language_model"):
        model.language_model = load_adapters(model.language_model, info["path"])
        return model
    return load_adapters(model, info["path"])


def maybe_apply_static_adapter(
    model: Any,
    model_settings: Any | None = None,
    *,
    is_vlm: bool = False,
) -> Any:
    """Apply ``model_settings.adapter_path`` if configured."""
    if model_settings is None:
        return model
    adapter_path = normalize_adapter_path(getattr(model_settings, "adapter_path", None))
    if not adapter_path:
        return model
    return apply_static_adapter(model, adapter_path, is_vlm=is_vlm)


def static_adapter_cache_key(adapter_path: Any) -> str:
    """Return a stable cache key component for an adapter path and weights."""
    path = _adapter_path_obj(adapter_path)
    parts = [str(path)]
    for name in (
        "adapter_config.json",
        "adapters.safetensors",
        "adapter_model.safetensors",
    ):
        candidate = path / name
        try:
            stat = candidate.stat()
        except OSError:
            continue
        parts.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
    digest = hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"adapter:{digest}"


def model_cache_name(model_name: str, model_settings: Any | None = None) -> str:
    """Return the cache-isolation name for a model/settings pair."""
    if model_settings is None:
        return model_name
    adapter_path = normalize_adapter_path(getattr(model_settings, "adapter_path", None))
    if not adapter_path:
        return model_name
    return f"{model_name}::static_adapter::{static_adapter_cache_key(adapter_path)}"


def expand_per_layer_quant_keys(cfg: dict) -> dict:
    """Add ``language_model.``-prefixed variants of per-layer quantization keys.

    oQ writes per-layer overrides keyed by safetensors tensor base name
    (e.g. ``"lm_head"``), but ``nn.quantize``'s class_predicate receives
    model-tree paths (``"language_model.lm_head"``).  Without the prefixed
    variant the lookup misses and the global bits are used, causing a
    shape mismatch at ``load_weights``.

    Mutates *cfg* in place and returns it for convenience.
    """
    for config_key in ("quantization", "quantization_config"):
        quant = cfg.get(config_key)
        if not isinstance(quant, dict):
            continue
        extras: dict[str, dict] = {}
        for key, val in quant.items():
            if not isinstance(val, dict):
                continue
            prefixed = _VLM_TEXT_PREFIX + key
            if not key.startswith(_VLM_TEXT_PREFIX) and prefixed not in quant:
                extras[prefixed] = val
            elif key.startswith(_VLM_TEXT_PREFIX):
                short = key[len(_VLM_TEXT_PREFIX):]
                if short not in quant:
                    extras[short] = val
        if extras:
            quant.update(extras)
    return cfg


def _patch_mlx_lm_load_config() -> None:
    """Wrap ``mlx_lm.utils.load_config`` to expand per-layer quant keys."""
    global _MLX_LM_LOAD_CONFIG_PATCHED
    if _MLX_LM_LOAD_CONFIG_PATCHED:
        return

    try:
        import mlx_lm.utils as _lu
    except ImportError:
        return

    _original = _lu.load_config

    def _patched(model_path, *args, **kwargs):
        cfg = _original(model_path, *args, **kwargs)
        expand_per_layer_quant_keys(cfg)
        return cfg

    _lu.load_config = _patched
    _MLX_LM_LOAD_CONFIG_PATCHED = True


def maybe_apply_pre_load_patches(
    model_name: str,
    model_settings: Any | None = None,
) -> None:
    """Apply patches that need to run *before* mlx_lm.load() runs.

    Dispatches:

    - DeepSeek V4 patch (PR 1192) when ``config.json`` declares
      ``model_type == "deepseek_v4"``.
    - Native MTP patch (PR 990 + PR 15) when ``model_settings.mtp_enabled``
      is True AND the config declares MTP heads on a supported model_type.

    Both patches inject modules into ``sys.modules`` and replace mlx-lm
    internals; gating keeps non-affected models at zero cost.

    Safe to call repeatedly; the patches are idempotent.
    """
    # Reset the process-wide MTP flag so non-MTP-compatible models (or
    # models with mtp_enabled=False) are not polluted by a prior model
    # load that left the flag True.
    from ..patches.mlx_lm_mtp import set_mtp_active

    set_mtp_active(False)

    _patch_mlx_lm_load_config()

    config_path = Path(model_name) / "config.json"
    if not config_path.exists():
        return
    try:
        config = json.loads(config_path.read_text())
    except Exception as e:
        logger.debug(
            "Could not read %s for pre-load patch dispatch: %s", config_path, e
        )
        return

    model_type = config.get("model_type")
    if model_type == "deepseek_v4":
        from ..patches.deepseek_v4 import apply_deepseek_v4_patch

        if apply_deepseek_v4_patch():
            logger.info("DeepSeek V4 pre-load patch applied for %s", model_name)

    # Apply the MTP patch whenever the model has MTP heads on a compatible
    # model_type — even when mtp_enabled is False. The patch is required
    # for *sanitize correctness*: stock mlx-lm Model.sanitize triggers a
    # +1 norm shift whenever it sees mtp.* keys (assuming a raw HF
    # checkpoint), which double-shifts an already-converted MLX model and
    # corrupts the output (garbage tokens). PR 990's sanitize gates the
    # shift on "unsanitized conv1d" instead.
    #
    # Whether the model actually attaches an MTP head — and therefore
    # whether BatchGenerator runs the MTP draft+verify cycle — is gated
    # by a process-wide flag set just before mlx_lm.load() runs. With
    # mtp_enabled=False the patch is still active so sanitize behaves
    # correctly, but Model.__init__ skips ``self.mtp = MTPModule(args)``;
    # the resulting model is indistinguishable from a stock model that
    # never had MTP heads.
    if _is_mtp_compatible(config, model_type):
        mtp_enabled = bool(
            model_settings is not None
            and getattr(model_settings, "mtp_enabled", False)
        )
        from ..patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch, set_mtp_active

        if apply_mlx_lm_mtp_patch():
            set_mtp_active(mtp_enabled)
            if mtp_enabled:
                logger.info(
                    "Native MTP patch applied for %s (model_type=%s, active)",
                    model_name,
                    model_type,
                )
            else:
                logger.debug(
                    "Native MTP patch applied for %s for sanitize correctness "
                    "(model has MTP heads but mtp_enabled=False; head not attached)",
                    model_name,
                )

        # mlx-vlm side: when the model loads via VLMBatchedEngine
        # (e.g. ``qwen3_5_moe`` with vision_config), the mlx-lm patch
        # alone can't attach an MTP head to the mlx-vlm classes.
        # Apply the parallel runtime patch on mlx-vlm so the MTPModule is
        # instantiated on ``LanguageModel.__init__``.
        if mtp_enabled:
            try:
                from ..patches.mlx_vlm_mtp import (
                    apply_mlx_vlm_mtp_runtime_patch,
                )
            except Exception:
                pass
            else:
                if apply_mlx_vlm_mtp_runtime_patch():
                    logger.info(
                        "mlx-vlm runtime MTP patch applied for %s",
                        model_name,
                    )
    elif (
        model_settings is not None
        and getattr(model_settings, "mtp_enabled", False)
    ):
        logger.warning(
            "mtp_enabled=True for %s but model is incompatible "
            "(model_type=%r, mtp_heads=%s); MTP path will be inactive",
            model_name,
            model_type,
            _has_mtp_heads(config),
        )

    # qwen3_5_moe covers Qwen3.6 too (HF config sets model_type=qwen3_5_moe).
    # The nested-visual sanitize wrap remaps language_model.model.visual.*
    # to vision_tower.* for Qwen3.6's nested ViT layout. Wraps whichever
    # Model.sanitize is current (stock mlx-vlm or mlx_vlm_mtp runtime), so
    # the call has to land after apply_mlx_vlm_mtp_runtime_patch above.
    # No-op when the wrap's already installed or mlx-vlm isn't importable.
    if model_type and model_type.startswith("qwen3_5_moe"):
        try:
            from ..patches.qwen3_6_nested_visual import (
                apply_qwen3_6_nested_visual_patch,
            )
        except Exception as e:
            logger.debug("qwen3_6 nested-visual patch import failed: %s", e)
        else:
            if apply_qwen3_6_nested_visual_patch():
                logger.info(
                    "qwen3_6 nested-visual sanitize wrap applied for %s",
                    model_name,
                )


def _has_mtp_heads(config: dict) -> bool:
    """True iff the model config declares any MTP head layers."""
    if int(config.get("mtp_num_hidden_layers", 0) or 0) > 0:
        return True
    if int(config.get("num_nextn_predict_layers", 0) or 0) > 0:
        return True
    text_cfg = config.get("text_config") or {}
    if int(text_cfg.get("mtp_num_hidden_layers", 0) or 0) > 0:
        return True
    if int(text_cfg.get("num_nextn_predict_layers", 0) or 0) > 0:
        return True
    return False


def _is_mtp_compatible(config: dict, model_type: str | None) -> bool:
    """Decide whether the native MTP patch can be applied to this model.

    Phase 1 supports Qwen3.5/3.6 (mlx-lm PR 990) and DeepSeek-V4-Flash
    (Blaizzy/mlx-lm fork PR 15). The model also has to declare MTP heads
    in the config; otherwise the patch is a no-op.
    """
    if not _has_mtp_heads(config):
        return False
    if not model_type:
        return False
    return (
        model_type.startswith("qwen3_5")
        or model_type.startswith("qwen3_6")
        or model_type.startswith("deepseek_v4")
    )


def load_text_model(
    model_name: str,
    tokenizer_config: dict[str, Any] | None = None,
    model_settings: Any | None = None,
):
    """Load an LLM model/tokenizer pair via mlx-lm."""
    maybe_apply_pre_load_patches(model_name, model_settings=model_settings)
    from mlx_lm import load

    model, tokenizer = load(model_name, tokenizer_config=tokenizer_config)
    model = maybe_apply_static_adapter(model, model_settings)
    return model, tokenizer


def apply_post_load_transforms(model: Any, model_settings: Any = None) -> Any:
    """Apply optional post-load model transforms based on settings.

    Currently supports:
    - IndexCache: skip redundant indexer computation in DSA layers
    - GatedDeltaNet advance: fix missing cache.advance() in qwen3_5

    Args:
        model: A loaded mlx-lm model instance.
        model_settings: A ModelSettings instance (or None).

    Returns:
        The (possibly patched) model.
    """
    # GatedDeltaNet advance patch: always applied for qwen3_5 models
    # (no settings needed — auto-detected by model type)
    from ..patches.gated_delta_advance import apply_gated_delta_advance_patch
    from ..patches.qwen3_5_attention import apply_qwen3_5_attention_patch

    if apply_gated_delta_advance_patch(model):
        logger.info("GatedDeltaNet advance() patch applied")
    if apply_qwen3_5_attention_patch(model):
        logger.info("Qwen3_5Attention plain-rope patch applied")

    if model_settings is None:
        return model

    index_cache_freq = getattr(model_settings, "index_cache_freq", None)
    if index_cache_freq is not None and index_cache_freq >= 2:
        from ..patches.index_cache import apply_index_cache

        applied = apply_index_cache(model, index_cache_freq)
        if applied:
            logger.info(f"IndexCache applied: freq={index_cache_freq}")

    return model


def maybe_load_custom_quantization(
    model_name: str,
    *,
    is_vlm: bool,
) -> tuple[Any, Any] | None:
    """Load models that require a custom upstream quantization loader.

    Returns ``None`` when the model does not declare a known custom
    quantization method. The custom loaders (e.g. paroquant) handle
    their own tokenizer/processor wiring, so omlx's tokenizer_config
    and trust_remote_code are not forwarded.
    """
    config_path = Path(model_name) / "config.json"
    if not config_path.exists():
        return None

    try:
        config = json.loads(config_path.read_text())
    except Exception as e:
        logger.debug(
            "Could not read %s for custom quantization dispatch: %s",
            config_path,
            e,
        )
        return None

    quant_config = config.get("quantization_config")
    quant_method = quant_config.get("quant_method") if quant_config else None

    if not quant_method:
        return None

    if quant_method.lower() == "paroquant":
        try:
            from paroquant.inference.backends.mlx.load import load as paro_load
        except ImportError as e:
            raise ImportError(
                "This model uses ParoQuant. Install it separately with: "
                'pip install "paroquant[mlx]"'
            ) from e

        model, processor, loaded_is_vlm = paro_load(model_name, force_text=not is_vlm)
        if is_vlm and not loaded_is_vlm:
            raise ValueError(
                "ParoQuant loader returned a text-only model for VLM load: "
                f"{model_name}"
            )
    else:
        # The quant method may be already supported by mlx-lm; simply return None.
        return None

    return model, processor
