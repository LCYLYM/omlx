# SPDX-License-Identifier: Apache-2.0
"""Regression test for admin UI locale initialization on startup."""

from __future__ import annotations

import importlib
import sys
import tempfile
import types
from pathlib import Path


def _install_mlx_stubs() -> None:
    """Install lightweight MLX/mlx-lm stubs so omlx.server can import."""
    mx_mod = types.ModuleType("mlx")
    mx_core = types.ModuleType("mlx.core")
    mx_nn = types.ModuleType("mlx.nn")
    mx_utils = types.ModuleType("mlx.utils")

    class _Array:
        pass

    class _Module:
        pass

    class _DummyStream:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    mx_core.array = _Array
    mx_core.float16 = object()
    mx_core.float32 = object()
    mx_core.bfloat16 = object()
    mx_core.int8 = object()
    mx_core.int16 = object()
    mx_core.int32 = object()
    mx_core.int64 = object()
    mx_core.uint8 = object()
    mx_core.uint16 = object()
    mx_core.uint32 = object()
    mx_core.uint64 = object()
    mx_core.bool_ = object()
    mx_core.metal = types.SimpleNamespace(is_available=lambda: False)
    mx_core.clear_cache = lambda: None
    mx_core.get_active_memory = lambda: 0
    mx_core.synchronize = lambda *_args, **_kwargs: None
    mx_core.stream = lambda *_args, **_kwargs: _DummyStream()
    mx_nn.Module = _Module
    mx_utils.tree_flatten = lambda value: ([], None)
    mx_utils.tree_unflatten = lambda items, structure=None: items

    mx_mod.core = mx_core
    mx_mod.nn = mx_nn
    mx_mod.utils = mx_utils

    sys.modules["mlx"] = mx_mod
    sys.modules["mlx.core"] = mx_core
    sys.modules["mlx.nn"] = mx_nn
    sys.modules["mlx.utils"] = mx_utils

    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm_generate = types.ModuleType("mlx_lm.generate")
    mlx_lm_sample = types.ModuleType("mlx_lm.sample_utils")
    mlx_lm_models = types.ModuleType("mlx_lm.models")
    mlx_lm_models_cache = types.ModuleType("mlx_lm.models.cache")
    mlx_lm_tokenizer = types.ModuleType("mlx_lm.tokenizer_utils")

    class _Batch:
        pass

    class _BatchGenerator:
        pass

    class _KVCache:
        pass

    class _NaiveStreamingDetokenizer:
        pass

    mlx_lm_generate.Batch = _Batch
    mlx_lm_generate.BatchGenerator = _BatchGenerator
    mlx_lm_generate._left_pad_prompts = lambda prompts, *_args, **_kwargs: prompts
    mlx_lm_generate._make_cache = lambda *_args, **_kwargs: []
    mlx_lm_generate._merge_caches = lambda caches, *_args, **_kwargs: caches
    mlx_lm_generate._right_pad_prompts = lambda prompts, *_args, **_kwargs: prompts
    mlx_lm_generate.generation_stream = object()

    mlx_lm_sample.make_sampler = lambda *_args, **_kwargs: None
    mlx_lm_sample.make_logits_processors = lambda *_args, **_kwargs: []

    mlx_lm_models_cache.KVCache = _KVCache
    mlx_lm_tokenizer.NaiveStreamingDetokenizer = _NaiveStreamingDetokenizer

    mlx_lm.models = mlx_lm_models
    sys.modules["mlx_lm"] = mlx_lm
    sys.modules["mlx_lm.generate"] = mlx_lm_generate
    sys.modules["mlx_lm.sample_utils"] = mlx_lm_sample
    sys.modules["mlx_lm.models"] = mlx_lm_models
    sys.modules["mlx_lm.models.cache"] = mlx_lm_models_cache
    sys.modules["mlx_lm.tokenizer_utils"] = mlx_lm_tokenizer


def _reset_server_modules() -> None:
    """Remove cached omlx server/admin modules so stubs are used on import."""
    for name in list(sys.modules):
        if name == "omlx.server" or name.startswith("omlx.admin"):
            sys.modules.pop(name, None)


def test_init_server_applies_persisted_admin_locale_on_startup():
    _install_mlx_stubs()
    _reset_server_modules()

    GlobalSettings = importlib.import_module("omlx.settings").GlobalSettings
    server = importlib.import_module("omlx.server")
    admin_routes = importlib.import_module("omlx.admin.routes")

    with tempfile.TemporaryDirectory() as tmpdir:
        settings = GlobalSettings(base_path=Path(tmpdir))
        settings.ui.language = "zh"

        admin_routes.templates.env.globals["current_lang"] = "en"
        admin_routes.templates.env.globals["locale_json"] = "{}"
        server.app.middleware_stack = None

        server.init_server(
            model_dirs=[tmpdir],
            max_model_memory=0,
            global_settings=settings,
        )

        assert admin_routes.templates.env.globals["current_lang"] == "zh"
        assert "设置" in admin_routes.templates.env.globals["locale_json"]
