"""LeRobot SmolVLA as a three-program session.

``prefix_encode``  image, image mask, language tokens and mask, state -> prefix pad mask and
                   the prefix KV cache ``[2, vlm_layers, 1, tokens, kv_heads, head_dim]``.
``flow_denoise``   one Euler step: prefix mask, prefix cache, flow state, timestep -> next flow
                   state, prefix cache, next timestep; the session runs it ``num_steps`` times.
``action_decode``  the final flow state -> the action chunk.

Weights are the pinned ``lerobot/smolvla_base`` checkpoint (``weights = "pretrained"``, read
offline from ``HF_HOME``), held in float32, or seeded random values of the same structure
(``"random"``, with ``vlm_layers``/``expert_layers``/``vision_layers`` to reduce depth). The
observation is ``observation`` (an ``.npz`` with ``image``, ``image_mask``,
``language_tokens``, ``language_mask``, ``state`` and the flow's start ``noise``) or a
seeded random one. Every stage calibrates on its own example inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching, make_att_2d_masks
from torch import nn

from m2m.workload import Program

_OBSERVATION = (("image", torch.float32), ("image_mask", torch.bool), ("language_tokens", torch.long),
                ("language_mask", torch.bool), ("state", torch.float32), ("noise", torch.float32))


class PrefixEncode(nn.Module):
    def __init__(self, model: VLAFlowMatching) -> None:
        super().__init__()
        self.model = model.eval().requires_grad_(False)

    def forward(self, image, image_mask, lang_tokens, lang_masks, state):
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(
            [image], [image_mask], lang_tokens, lang_masks, state=state)
        attention = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        positions = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, cache = self.model.vlm_with_expert.forward(
            attention_mask=attention, position_ids=positions, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True, fill_kv_cache=True)
        layers = range(int(self.model.config.num_vlm_layers))
        keys = torch.stack([cache[layer]["key_states"] for layer in layers])
        values = torch.stack([cache[layer]["value_states"] for layer in layers])
        return prefix_pad_masks, torch.stack((keys, values))


class FlowDenoise(nn.Module):
    """One Euler step of the flow over explicit prefix-cache, flow-state and timestep tensors."""

    def __init__(self, model: VLAFlowMatching) -> None:
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.dt = -1.0 / int(model.config.num_steps)

    def forward(self, prefix_pad_masks, prefix_kv_cache, flow_state, timestep):
        cache = {layer: {"key_states": prefix_kv_cache[0, layer], "value_states": prefix_kv_cache[1, layer]}
                 for layer in range(int(self.model.config.num_vlm_layers))}
        velocity = self.model.denoise_step(prefix_pad_masks, cache, flow_state, timestep)
        return flow_state + self.dt * velocity, prefix_kv_cache, timestep + self.dt


class ActionDecode(nn.Module):
    """The configured action chunk and feature extent of the final flow state."""

    def __init__(self, horizon: int, action_dim: int) -> None:
        super().__init__()
        self.horizon, self.action_dim = horizon, action_dim

    def forward(self, flow_state):
        return flow_state[:, :self.horizon, :self.action_dim]


def _model(params: dict, seed: int) -> VLAFlowMatching:
    if params["weights"] == "pretrained":
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        checkpoint = params["checkpoint"]
        config = PreTrainedConfig.from_pretrained(checkpoint["id"], revision=checkpoint["revision"],
                                                  local_files_only=True)
        if not isinstance(config, SmolVLAConfig):
            raise TypeError(f"{checkpoint['id']} is a {type(config).__name__}, not a SmolVLAConfig")
        config.device = "cpu"
        policy = SmolVLAPolicy.from_pretrained(checkpoint["id"], config=config, revision=checkpoint["revision"],
                                               local_files_only=True, strict=True)
        model = policy.model.cpu().eval()
    elif params["weights"] == "random":
        size = int(params["image_size"])
        config = SmolVLAConfig(num_vlm_layers=int(params["vlm_layers"]),
                               num_expert_layers=int(params["expert_layers"]),
                               resize_imgs_with_padding=(size, size), device="cpu")
        torch.manual_seed(seed)
        model = VLAFlowMatching(config).eval()
        vision = model.vlm_with_expert.vlm.model.vision_model.encoder
        vision.layers = vision.layers[: int(params["vision_layers"])]
    else:
        raise ValueError(f"weights must be 'pretrained' or 'random', got {params['weights']!r}")
    # The backbone loads in bfloat16 and casts activations to each layer's weight dtype: hold
    # every floating parameter and buffer in float32 so the whole program computes in f32.
    model = model.to(torch.float32)
    narrow = [n for n, t in (*model.named_parameters(), *model.named_buffers())
              if t.is_floating_point() and t.dtype != torch.float32]
    if narrow:
        raise ValueError(f"SmolVLA keeps non-float32 state: {narrow[:5]}")
    return model


def _observation(params: dict, config: SmolVLAConfig, seed: int) -> tuple[torch.Tensor, ...]:
    if params["observation"]:
        with np.load(params["observation"]) as data:
            return tuple(torch.as_tensor(np.ascontiguousarray(data[key]), dtype=dtype) for key, dtype in _OBSERVATION)
    size = int(params["image_size"])
    generator = torch.Generator().manual_seed(seed + 1)
    tokens = int(config.tokenizer_max_length)
    return (torch.rand(1, 3, size, size, generator=generator) * 2 - 1,
            torch.ones(1, dtype=torch.bool),
            torch.randint(0, 256, (1, tokens), generator=generator),
            torch.ones(1, tokens, dtype=torch.bool),
            torch.randn(1, int(config.max_state_dim), generator=generator),
            torch.randn(1, int(config.chunk_size), int(config.max_action_dim), generator=generator))


def build(params: dict, *, seed: int) -> list[Program]:
    selected = list(params["programs"])
    if selected != ["prefix_encode", "flow_denoise", "action_decode"][:len(selected)] or not selected:
        raise ValueError(f"programs are a prefix of prefix_encode, flow_denoise, action_decode; got {selected}")
    model = _model(params, seed)
    config = model.config
    observation = _observation(params, config, seed)
    prefix = PrefixEncode(model).eval()
    programs = [Program("prefix_encode", prefix, observation[:5])]
    if "flow_denoise" in selected:
        with torch.no_grad():
            masks, cache = prefix(*observation[:5])
        timestep = torch.ones(observation[4].shape[0], dtype=torch.float32)
        programs.append(Program("flow_denoise", FlowDenoise(model).eval(), (masks, cache, observation[5], timestep),
                                bindings={0: ("prefix_encode", 0), 1: ("prefix_encode", 1),
                                          2: ("flow_denoise", 0), 3: ("flow_denoise", 2)}))
    if "action_decode" in selected:
        programs.append(Program("action_decode", ActionDecode(int(config.chunk_size), int(config.max_action_dim)).eval(),
                                (observation[5],), bindings={0: ("flow_denoise", 0)}))
    return programs
