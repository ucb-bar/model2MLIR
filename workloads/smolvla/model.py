"""LeRobot SmolVLA with seeded random weights.

Programs (``params.programs``):

``denoise_step``   prefix encoding and one flow-matching velocity (one program).
``prefix_encode``  image, image mask, language tokens and mask, state -> prefix pad mask and
                   the prefix KV cache ``[2, vlm_layers, 1, tokens, kv_heads, head_dim]``.
``flow_denoise``   one Euler step: prefix mask, prefix cache, flow state, timestep -> next flow
                   state, prefix cache, next timestep; it runs ``num_steps`` times.
``action_decode``  the final flow state -> the action chunk.

Building the model reads the SmolVLM2-500M-Video-Instruct configuration and processor
through Hugging Face (``HF_HOME``); no weights are loaded.
"""

from __future__ import annotations

import torch
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching, make_att_2d_masks
from torch import nn

from m2m.workload import Program


class DenoiseStep(nn.Module):
    """Prefix encoding (image, language, state) followed by one flow-matching velocity step."""

    def __init__(self, model: VLAFlowMatching) -> None:
        super().__init__()
        self.model = model

    def forward(self, image, image_mask, lang_tokens, lang_masks, state, noise):
        m = self.model
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
            [image], [image_mask], lang_tokens, lang_masks, state=state)
        attention = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        positions = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = m.vlm_with_expert.forward(
            attention_mask=attention, position_ids=positions, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True, fill_kv_cache=True)
        timestep = torch.ones(state.shape[0], dtype=torch.float32)
        return m.denoise_step(prefix_pad_masks, past_key_values, noise, timestep)


class PrefixEncode(nn.Module):
    def __init__(self, model: VLAFlowMatching) -> None:
        super().__init__()
        self.model = model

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
        self.model = model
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


def _inputs(config: SmolVLAConfig, size: int, seed: int) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    tokens = int(config.tokenizer_max_length)
    return (
        torch.rand(1, 3, size, size, generator=generator) * 2 - 1,
        torch.ones(1, dtype=torch.bool),
        torch.randint(0, 256, (1, tokens), generator=generator),
        torch.ones(1, tokens, dtype=torch.bool),
        torch.randn(1, int(config.max_state_dim), generator=generator),
        torch.randn(1, int(config.chunk_size), int(config.max_action_dim), generator=generator),
    )


def build(params: dict, *, seed: int) -> list[Program]:
    size = int(params["image_size"])
    config = SmolVLAConfig(num_vlm_layers=int(params["vlm_layers"]),
                           num_expert_layers=int(params["expert_layers"]),
                           resize_imgs_with_padding=(size, size), device="cpu")
    torch.manual_seed(seed)
    model = VLAFlowMatching(config).eval()
    vision = model.vlm_with_expert.vlm.model.vision_model.encoder
    vision.layers = vision.layers[: int(params["vision_layers"])]
    model = model.to(torch.float32)
    selected = list(params["programs"])
    if set(selected) - {"denoise_step", "prefix_encode", "flow_denoise", "action_decode"} or not selected:
        raise ValueError(f"unknown programs {selected}")
    programs = []
    if "denoise_step" in selected:
        programs.append(Program("denoise_step", DenoiseStep(model).eval(), _inputs(config, size, seed + 1),
                                calibration=lambda i: _inputs(config, size, seed + 2 + i)))
    prefix, flow = PrefixEncode(model).eval(), FlowDenoise(model).eval()

    def flow_inputs(sample_seed: int) -> tuple[torch.Tensor, ...]:
        observation = _inputs(config, size, sample_seed)
        with torch.no_grad():
            masks, cache = prefix(*observation[:5])
        return masks, cache, observation[5], torch.ones(1)

    if "prefix_encode" in selected:
        programs.append(Program("prefix_encode", prefix, _inputs(config, size, seed + 1)[:5],
                                calibration=lambda i: _inputs(config, size, seed + 2 + i)[:5]))
    if "flow_denoise" in selected:
        bindings = {2: ("flow_denoise", 0), 3: ("flow_denoise", 2)}  # recurrent flow state and timestep
        if "prefix_encode" in selected:
            bindings.update({0: ("prefix_encode", 0), 1: ("prefix_encode", 1)})
        programs.append(Program("flow_denoise", flow, flow_inputs(seed + 1),
                                calibration=lambda i: flow_inputs(seed + 2 + i), bindings=bindings))
    if "action_decode" in selected:
        bindings = {0: ("flow_denoise", 0)} if "flow_denoise" in selected else {}
        noise = _inputs(config, size, seed + 1)[5]
        programs.append(Program("action_decode", ActionDecode(int(config.chunk_size),
                                                              int(config.max_action_dim)).eval(),
                                (noise,), bindings=bindings))
    return programs
