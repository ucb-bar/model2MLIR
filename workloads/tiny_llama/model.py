"""TinyLlama-1.1B-Chat as a fixed-capacity KV-cache session: ``prefill`` then ``decode``.

``prefill``  token ids ``[1, prefill_tokens]`` -> last logits ``[1, vocab]``, KV cache
             ``[2, layers, 1, kv_heads, capacity, head_dim]`` and per-layer positions ``[layers]``.
``decode``   one token ``[1, 1]``, KV cache, positions -> next logits, KV cache, positions.

``capacity = prefill_tokens + decode_tokens``. The caches are explicit tensors: each
program returns its updated state instead of mutating a module buffer, and the updates
are a padded prefill and a masked select, so both programs keep static shapes.

Weights are the pinned checkpoint (``weights = "pretrained"``, read offline from
``HF_HOME``) or seeded random values of the same architecture (``"random"``). The session's
tokens are a seeded random stream: the first ``prefill_tokens`` are the prefill input and
the next one the decode input (teacher forced). Calibration reads ``calibration_tokens``
(``[segments, tokens]`` ``input_ids``), or a seeded random corpus: prefill sees each
segment's prefix, decode the float recurrence over each segment's continuation.
``conditioning`` applies the float-equivalent range transforms of
:mod:`m2m.quantize.outlier_split` and :mod:`m2m.quantize.smoothing` before capture.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import Cache, StaticLayer
from transformers.models.llama.modeling_llama import repeat_kv

from m2m.workload import Program

_INITIALIZE = StaticLayer.lazy_initialization
_INITIALIZE_TAKES_VALUES = "value_states" in inspect.signature(_INITIALIZE).parameters


def _geometry(lm: nn.Module) -> tuple[int, int, int]:
    config = lm.config
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return int(config.num_hidden_layers), int(config.num_key_value_heads), int(head_dim)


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
        mask = torch.where(visible, torch.zeros((), dtype=torch.float32),
                           torch.full((), torch.finfo(torch.float32).min, dtype=torch.float32))
        output = self.lm(input_ids=input_ids, attention_mask=mask.unsqueeze(0).unsqueeze(0),
                         cache_position=positions, position_ids=positions.unsqueeze(0),
                         past_key_values=self._cache, use_cache=True)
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


class _StaticRotaryEmbedding(nn.Module):
    """Freeze the framework's rotary coefficients for every valid cache position."""

    def __init__(self, rotary: nn.Module, capacity: int) -> None:
        super().__init__()
        if rotary.rope_type != "default":
            raise ValueError("static rotary coefficients require input-independent frequencies")
        # The rotary function uses its activation only to determine dtype and device.
        positions = torch.arange(capacity).reshape(1, capacity)
        sample = rotary.inv_freq.new_empty(())
        cosine, sine = rotary(sample, positions)
        self.register_buffer("cosine", cosine.squeeze(0).contiguous())
        self.register_buffer("sine", sine.squeeze(0).contiguous())

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        cosine = nn.functional.embedding(position_ids, self.cosine)
        sine = nn.functional.embedding(position_ids, self.sine)
        return cosine.to(dtype=x.dtype), sine.to(dtype=x.dtype)


def _ordered_llama_attention(module, query, key, value, attention_mask, *, dropout, scaling, **kwargs):
    from m2m.ordered_math import ordered_attention

    if module.training or dropout != 0.0:
        raise ValueError("ordered_fp32 attention requires inference without dropout")
    if attention_mask is None or attention_mask.ndim != 4:
        raise ValueError("ordered_fp32 attention requires its full additive mask")
    if kwargs.get("position_bias") is not None:
        raise ValueError("ordered_fp32 attention requires position bias in the additive mask")
    keys = repeat_kv(key, module.num_key_value_groups)
    values = repeat_kv(value, module.num_key_value_groups)
    output, probabilities = ordered_attention(query, keys, values, attention_mask, scale=scaling)
    return output.transpose(1, 2).contiguous(), probabilities


def _set_attention_arithmetic(lm: nn.Module, arithmetic: str) -> None:
    if arithmetic == "framework":
        return
    if arithmetic != "ordered_fp32":
        raise ValueError("attention_arithmetic must be 'framework' or 'ordered_fp32'")

    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import eager_mask

    name = "m2m_ordered_fp32"
    AttentionInterface.register(name, _ordered_llama_attention)
    # The cache stages already pass a 4D mask. Register the same causal mask
    # semantics for the cache-free forward passes used by conditioning.
    AttentionMaskInterface.register(name, eager_mask)
    lm.set_attn_implementation(name)


def _language_model(params: dict, seed: int) -> nn.Module:
    layers = int(params["num_hidden_layers"])
    if params["weights"] == "pretrained":
        checkpoint = params["checkpoint"]
        lm = AutoModelForCausalLM.from_pretrained(
            checkpoint["id"], revision=checkpoint["revision"], local_files_only=True, dtype=torch.float32,
            use_cache=False, tie_word_embeddings=False, num_hidden_layers=layers)
    elif params["weights"] == "random":
        torch.manual_seed(seed)
        lm = LlamaForCausalLM(LlamaConfig(**params["config"], num_hidden_layers=layers, use_cache=False))
    else:
        raise ValueError(f"weights must be 'pretrained' or 'random', got {params['weights']!r}")
    lm = lm.to(torch.float32).eval()
    _set_attention_arithmetic(lm, params.get("attention_arithmetic", "framework"))
    # An untied output projection owns its own weight (no tied-parameter swap during export).
    lm.lm_head.weight = nn.Parameter(lm.lm_head.weight.detach().clone())
    return lm


def _corpus(params: dict, vocab: int, seed: int) -> torch.Tensor:
    """The ``[segments, prefill_tokens + decode_tokens]`` calibration token corpus."""
    span = int(params["prefill_tokens"]) + int(params["decode_tokens"])
    if params["calibration_tokens"]:
        with np.load(params["calibration_tokens"]) as data:
            tokens = np.asarray(data["input_ids"])
        if tokens.ndim != 2 or tokens.shape[1] < span or tokens.min() < 0 or tokens.max() >= vocab:
            raise ValueError(f"calibration tokens must be [segments, >= {span}] ids below {vocab}")
        return torch.from_numpy(np.ascontiguousarray(tokens[:, :span], dtype=np.int64))
    generator = torch.Generator().manual_seed(seed + 1)
    return torch.randint(0, vocab, (int(params["calibration_segments"]), span), generator=generator)


def _condition(lm: nn.Module, statistics: torch.Tensor, conditioning: dict) -> dict[str, Any]:
    """Float-equivalent range transforms, in order: outlier split, smoothing, width padding."""
    from m2m.quantize.outlier_split import pad_gated_widths, split_outlier_channels
    from m2m.quantize.smoothing import smooth_decoder

    record: dict[str, Any] = {}
    if conditioning["split_ratio"]:
        def observe() -> None:
            for row in statistics:
                lm(input_ids=row.reshape(1, -1), use_cache=False)

        record["split"] = split_outlier_channels(lm, observe, ratio=float(conditioning["split_ratio"]))
    if conditioning["smooth_groups"]:
        record["smooth"] = smooth_decoder(lm, statistics, alpha=float(conditioning["smooth_alpha"]),
                                          groups=tuple(conditioning["smooth_groups"]))
    if conditioning["width_buckets"]:
        record["pad"] = pad_gated_widths(lm, buckets=int(conditioning["width_buckets"]),
                                         align=int(conditioning["width_align"]))
    return record


def build(params: dict, *, seed: int) -> list[Program]:
    unknown = set(params["programs"]) - {"prefill", "decode"}
    if unknown or not params["programs"] or params["programs"][0] != "prefill":
        raise ValueError(f"programs are ['prefill'] or ['prefill', 'decode'], got {params['programs']}")
    lm = _language_model(params, seed)
    prefill_tokens, decode_tokens = int(params["prefill_tokens"]), int(params["decode_tokens"])
    capacity = prefill_tokens + decode_tokens
    rotary = params.get("rotary_arithmetic", "framework")
    if rotary == "static_table":
        lm.model.rotary_emb = _StaticRotaryEmbedding(lm.model.rotary_emb, capacity)
    elif rotary != "framework":
        raise ValueError("rotary_arithmetic must be 'framework' or 'static_table'")
    corpus = _corpus(params, int(lm.config.vocab_size), seed)
    with torch.no_grad():
        statistics = corpus[:int(params["conditioning"]["statistics_segments"]), :prefill_tokens]
        _condition(lm, statistics, params["conditioning"])
    stream = torch.randint(0, int(lm.config.vocab_size), (capacity,),
                           generator=torch.Generator().manual_seed(seed)).reshape(1, capacity)
    prefill, decode = Prefill(lm, capacity).eval(), Decode(lm, capacity).eval()

    def prefill_calibration() -> Iterator[tuple[torch.Tensor]]:
        for row in corpus:
            yield (row[:prefill_tokens].reshape(1, -1).clone(),)

    def decode_calibration() -> Iterator[tuple[torch.Tensor, ...]]:
        # The float recurrence over each segment's own continuation (teacher forced).
        stride = int(params["calibration_decode_stride"])
        last = ((decode_tokens - 1) // stride) * stride
        for row in corpus:
            with torch.no_grad():
                _logits, cache, position = prefill(row[:prefill_tokens].reshape(1, -1))
            for step in range(last + 1):
                token = row[prefill_tokens + step].reshape(1, 1).clone()
                if step % stride == 0:
                    yield (token, cache, position)
                if step < last:
                    with torch.no_grad():
                        _logits, cache, position = decode(token, cache, position)

    prefill_input = stream[:, :prefill_tokens]
    programs = [Program("prefill", prefill, (prefill_input,), calibration=prefill_calibration)]
    if "decode" in params["programs"]:
        with torch.no_grad():
            _logits, cache, position = prefill(prefill_input)
        token = stream[:, prefill_tokens:prefill_tokens + 1].clone()
        programs.append(Program("decode", decode, (token, cache, position), calibration=decode_calibration,
                                bindings={1: ("prefill", 1), 2: ("prefill", 2)},
                                feedback_bindings={1: ("decode", 1), 2: ("decode", 2)}))
    return programs
