"""TinyLlama-1.1B architecture with seeded random weights."""

from __future__ import annotations

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from m2m.workload import Program


class LogitsOnly(nn.Module):
    """A causal LM as a tensor -> tensor function: token ids to next-token logits."""

    def __init__(self, lm: nn.Module) -> None:
        super().__init__()
        self.lm = lm

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm(input_ids=input_ids, use_cache=False).logits


def _tokens(params: dict, vocab: int, seed: int) -> tuple[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randint(0, vocab, (1, int(params["seq_len"])), generator=generator),)


def build(params: dict, *, seed: int) -> list[Program]:
    config = LlamaConfig(**params["config"], num_hidden_layers=int(params["num_hidden_layers"]),
                         use_cache=False)
    torch.manual_seed(seed)
    model = LogitsOnly(LlamaForCausalLM(config).to(torch.float32).eval()).eval()
    vocab = config.vocab_size
    return [Program("forward", model, _tokens(params, vocab, seed + 1),
                    calibration=lambda i: _tokens(params, vocab, seed + 2 + i))]
