"""TinyLlama-1.1B architecture with seeded random weights.

Programs (``params.programs``):

``forward``  token ids ``[1, seq_len]`` -> logits ``[1, seq_len, vocab]``, no cache.
``prefill``  token ids ``[1, prefill_tokens]`` -> last logits ``[1, vocab]``, KV cache
             ``[2, layers, 1, kv_heads, capacity, head_dim]`` and per-layer positions ``[layers]``.
``decode``   one token ``[1, 1]``, KV cache, positions -> next logits, KV cache, positions.

``capacity = prefill_tokens + decode_tokens``. ``mlp_widths`` optionally pads each layer's
gated MLP to a wider intermediate width with zero channels (zero gate and up rows, zero
down columns), which leaves every output unchanged and only changes contraction shapes. The caches are explicit tensors: each
program returns its updated state instead of mutating a module buffer, and the
updates are a padded prefill and a masked select, so the captured programs keep
static shapes.
"""

from __future__ import annotations

import inspect

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import Cache, StaticLayer

from m2m.workload import Program


class LogitsOnly(nn.Module):
    """A causal LM as a tensor -> tensor function: token ids to next-token logits."""

    def __init__(self, lm: nn.Module) -> None:
        super().__init__()
        self.lm = lm

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm(input_ids=input_ids, use_cache=False).logits


def _geometry(lm: nn.Module) -> tuple[int, int, int]:
    config = lm.config
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return int(config.num_hidden_layers), int(config.num_key_value_heads), int(head_dim)


_INITIALIZE = StaticLayer.lazy_initialization
_INITIALIZE_TAKES_VALUES = "value_states" in inspect.signature(_INITIALIZE).parameters


class _ExplicitLayer(StaticLayer):
    """A fixed-capacity cache layer whose state is replaced, never written in place."""

    def lazy_initialization(self, key_states, value_states=None):
        if _INITIALIZE_TAKES_VALUES:
            _INITIALIZE(self, key_states, key_states if value_states is None else value_states)
        else:
            _INITIALIZE(self, key_states)
        if not hasattr(self, "cumulative_length"):
            self.cumulative_length = torch.zeros((1,), dtype=torch.long, device=key_states.device)


class _PrefillLayer(_ExplicitLayer):
    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        padding = (0, 0, 0, self.max_cache_len - key_states.shape[-2])
        self.keys = nn.functional.pad(key_states, padding)
        self.values = nn.functional.pad(value_states, padding)
        self.cumulative_length = torch.full_like(self.cumulative_length, key_states.shape[-2])
        return self.keys, self.values


class _DecodeLayer(_ExplicitLayer):
    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        slots = torch.arange(self.max_cache_len, device=key_states.device)
        selected = (slots == self.cumulative_length.reshape(1)).reshape(1, 1, -1, 1)
        self.keys = torch.where(selected, key_states, self.keys)
        self.values = torch.where(selected, value_states, self.values)
        self.cumulative_length = self.cumulative_length + 1
        return self.keys, self.values


class _CacheStage(nn.Module):
    """Run the LM over ``tokens`` at ``positions`` with an explicit fixed-capacity cache."""

    layer_type: type

    def __init__(self, lm: nn.Module, capacity: int) -> None:
        super().__init__()
        self.lm, self.capacity = lm.eval().requires_grad_(False), int(capacity)
        layers, kv_heads, head_dim = _geometry(lm)
        self._cache = Cache(layers=[self.layer_type(max_cache_len=self.capacity) for _ in range(layers)])
        self._cache.early_initialization(batch_size=1, num_heads=kv_heads, head_dim=head_dim,
                                         dtype=torch.float32, device=torch.device("cpu"))

    def _run(self, input_ids: torch.Tensor, positions: torch.Tensor):
        saved = [(layer.keys, layer.values, layer.cumulative_length) for layer in self._cache.layers]
        visible = torch.arange(self.capacity).unsqueeze(0) <= positions.unsqueeze(1)
        mask = torch.where(visible, torch.zeros(()), torch.full((), torch.finfo(torch.float32).min))
        output = self.lm(input_ids=input_ids, attention_mask=mask[None, None], cache_position=positions,
                         position_ids=positions.unsqueeze(0), past_key_values=self._cache, use_cache=True)
        cache = torch.stack((torch.stack([layer.keys for layer in self._cache.layers]),
                             torch.stack([layer.values for layer in self._cache.layers])))
        lengths = torch.cat([layer.cumulative_length.reshape(1) for layer in self._cache.layers])
        # Keep traced tensors out of the persistent cache object used by the next call.
        for layer, (keys, values, length) in zip(self._cache.layers, saved):
            layer.keys, layer.values, layer.cumulative_length = keys, values, length
        return output.logits[:, -1, :], cache, lengths


class Prefill(_CacheStage):
    layer_type = _PrefillLayer

    def forward(self, input_ids: torch.Tensor):
        for layer in self._cache.layers:
            layer.cumulative_length = torch.zeros((1,), dtype=torch.long)
        return self._run(input_ids, torch.arange(input_ids.shape[1]))


class Decode(_CacheStage):
    layer_type = _DecodeLayer

    def forward(self, input_ids: torch.Tensor, kv_cache: torch.Tensor, position: torch.Tensor):
        for index, layer in enumerate(self._cache.layers):
            layer.keys, layer.values = kv_cache[0, index], kv_cache[1, index]
            layer.cumulative_length = position[index:index + 1]
        return self._run(input_ids, torch.arange(input_ids.shape[1]) + position[0:1])


def _pad_linear(linear: nn.Linear, *, out_features: int | None = None, in_features: int | None = None) -> nn.Linear:
    """``linear`` with zero rows/columns appended; the original outputs are unchanged."""
    out_features = out_features or linear.out_features
    in_features = in_features or linear.in_features
    padded = nn.Linear(in_features, out_features, bias=linear.bias is not None)
    with torch.no_grad():
        padded.weight.zero_()
        padded.weight[:linear.out_features, :linear.in_features] = linear.weight
        if linear.bias is not None:
            padded.bias.zero_()
            padded.bias[:linear.out_features] = linear.bias
    return padded


def _pad_mlp_widths(lm: nn.Module, widths: list[int]) -> None:
    """Pad each layer's gated MLP intermediate width with zero channels."""
    layers = lm.model.layers
    if len(widths) != len(layers):
        raise ValueError(f"mlp_widths has {len(widths)} entries for {len(layers)} layers")
    for layer, width in zip(layers, widths):
        mlp = layer.mlp
        if width < mlp.gate_proj.out_features:
            raise ValueError(f"mlp width {width} is narrower than {mlp.gate_proj.out_features}")
        mlp.gate_proj = _pad_linear(mlp.gate_proj, out_features=width)
        mlp.up_proj = _pad_linear(mlp.up_proj, out_features=width)
        mlp.down_proj = _pad_linear(mlp.down_proj, in_features=width)


def _tokens(vocab: int, length: int, seed: int) -> torch.Tensor:
    return torch.randint(0, vocab, (1, length), generator=torch.Generator().manual_seed(seed))


def build(params: dict, *, seed: int) -> list[Program]:
    config = LlamaConfig(**params["config"], num_hidden_layers=int(params["num_hidden_layers"]),
                         use_cache=False)
    torch.manual_seed(seed)
    lm = LlamaForCausalLM(config).to(torch.float32).eval()
    if params["mlp_widths"]:
        _pad_mlp_widths(lm, [int(w) for w in params["mlp_widths"]])
    vocab, prefill_tokens = config.vocab_size, int(params["prefill_tokens"])
    capacity = prefill_tokens + int(params["decode_tokens"])
    unknown = set(params["programs"]) - {"forward", "prefill", "decode"}
    if unknown or not params["programs"]:
        raise ValueError(f"programs must be chosen from forward, prefill, decode; got {params['programs']}")
    programs = []
    if "forward" in params["programs"]:
        length = int(params["seq_len"])
        programs.append(Program("forward", LogitsOnly(lm).eval(), (_tokens(vocab, length, seed + 1),),
                                calibration=lambda i: (_tokens(vocab, length, seed + 2 + i),)))
    prefill, decode = Prefill(lm, capacity).eval(), Decode(lm, capacity).eval()

    def prefill_inputs(sample_seed: int) -> tuple[torch.Tensor]:
        return (_tokens(vocab, prefill_tokens, sample_seed),)

    def decode_inputs(sample_seed: int) -> tuple[torch.Tensor, ...]:
        with torch.no_grad():
            logits, cache, position = prefill(*prefill_inputs(sample_seed))
        return logits.argmax(-1, keepdim=True), cache, position

    if "prefill" in params["programs"]:
        programs.append(Program("prefill", prefill, prefill_inputs(seed + 1),
                                calibration=lambda i: prefill_inputs(seed + 2 + i)))
    if "decode" in params["programs"]:
        if "prefill" not in params["programs"]:
            raise ValueError("decode needs prefill: its cache comes from the prefill program")
        programs.append(Program("decode", decode, decode_inputs(seed + 1),
                                calibration=lambda i: decode_inputs(seed + 2 + i),
                                bindings={1: ("prefill", 1), 2: ("prefill", 2)}))
    return programs
