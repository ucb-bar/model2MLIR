"""The random-init Gemma loader uses the pinned Transformers constructor API."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from torch import nn


def test_random_init_uses_torch_dtype(monkeypatch):
    class FakeModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.embed_tokens = nn.Embedding(3, 2)
            self.lm_head = nn.Linear(2, 3, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

    config = SimpleNamespace(
        vocab_size=3, num_hidden_layers=26, use_cache=True, tie_word_embeddings=True,
        _attn_implementation="sdpa",
    )
    calls = []
    fake = ModuleType("transformers")
    fake.AutoConfig = SimpleNamespace(from_pretrained=lambda name: config)

    def from_config(value, **kwargs):
        calls.append(kwargs)
        return FakeModel(value)

    fake.AutoModelForCausalLM = SimpleNamespace(from_config=from_config)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setenv("M2M_GEMMA_LAYERS", "2")
    monkeypatch.delenv("M2M_GEMMA_SLICE_LAYERS", raising=False)
    monkeypatch.delenv("M2M_GEMMA_SESSION", raising=False)

    source = Path(__file__).resolve().parents[1] / "workloads/gemma2_2b/loader.py"
    spec = importlib.util.spec_from_file_location("gemma_loader_under_test", source)
    assert spec is not None and spec.loader is not None
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    model, inputs = loader.get_model_and_inputs()

    assert calls == [{"torch_dtype": torch.float32}]
    assert config.num_hidden_layers == 2
    assert config._attn_implementation == "eager"
    assert isinstance(model.lm.lm_head.weight, nn.Parameter)
    assert inputs[0].shape == (1, 8)


def test_pretrained_requests_eager_attention(monkeypatch):
    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=3, tie_word_embeddings=True)
            self.embed_tokens = nn.Embedding(3, 2)
            self.lm_head = nn.Linear(2, 3, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

    calls = []
    fake = ModuleType("transformers")

    def from_pretrained(name, **kwargs):
        calls.append((name, kwargs))
        return FakeModel()

    fake.AutoModelForCausalLM = SimpleNamespace(from_pretrained=from_pretrained)
    fake.AutoConfig = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.delenv("M2M_GEMMA_LAYERS", raising=False)
    monkeypatch.delenv("M2M_GEMMA_SLICE_LAYERS", raising=False)
    monkeypatch.delenv("M2M_GEMMA_SESSION", raising=False)
    source = Path(__file__).resolve().parents[1] / "workloads/gemma2_2b/loader.py"
    spec = importlib.util.spec_from_file_location("gemma_loader_under_test", source)
    assert spec is not None and spec.loader is not None
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    loader.get_model_and_inputs()

    assert calls == [
        (
            "google/gemma-2-2b-it",
            {"dtype": torch.float32, "use_cache": False, "attn_implementation": "eager"},
        )
    ]
