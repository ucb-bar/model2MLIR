"""LeRobot SmolVLA with seeded random weights: one denoising step of the action expert.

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
    return [Program("denoise_step", DenoiseStep(model).eval(), _inputs(config, size, seed + 1),
                    calibration=lambda i: _inputs(config, size, seed + 2 + i))]
