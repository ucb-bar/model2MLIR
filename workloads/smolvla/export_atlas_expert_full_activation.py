#!/usr/bin/env python3
"""Capture all 50 source rows at pretrained expert layer-0 module boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
import lerobot
import transformers

from loader import get_model_and_inputs

ROOT = "vlm_with_expert.lm_expert.layers.0.mlp"
CHECKPOINT = "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205"
CHECKPOINT_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"


def digest(path: Path) -> str:
    value=hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda:source.read(8*1024*1024),b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--reference-gate",type=Path,required=True)
    parser.add_argument("--reference-down",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=8)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("output directory must be fresh")
    if digest(args.checkpoint)!=CHECKPOINT_SHA:
        raise ValueError("pinned full checkpoint SHA256 differs")
    os.environ["M2M_SMOLVLA_PRETRAINED"]="1"
    os.environ["M2M_SMOLVLA_SESSION"]="e2e"
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    source,_=get_model_and_inputs()
    modules=dict(source.model.named_modules())
    observed={name:[] for name in ("gate_proj","up_proj","down_proj")}
    handles=[]
    for name in observed:
        module=modules[f"{ROOT}.{name}"]
        if not isinstance(module,nn.Linear):
            raise TypeError(name)
        handles.append(module.register_forward_hook(
            lambda _module,inputs,output,key=name: observed[key].append(
                (inputs[0].detach().cpu().clone(),output.detach().cpu().clone()))))
    try:
        with torch.inference_mode():
            session=source.external_runtime_session()
            flow=session.programs[1]
            flow.module(*flow.inputs)
    finally:
        for handle in handles:
            handle.remove()
    if any(len(values)!=1 for values in observed.values()):
        raise ValueError({name:len(values) for name,values in observed.items()})
    gate_a,gate_y=observed["gate_proj"][0]
    up_a,up_y=observed["up_proj"][0]
    down_a,down_y=observed["down_proj"][0]
    gate_a=gate_a.reshape(50,720).float()
    up_a=up_a.reshape(50,720).float()
    gate_y=gate_y.reshape(50,2048).float()
    up_y=up_y.reshape(50,2048).float()
    down_a=down_a.reshape(50,2048).float()
    down_y=down_y.reshape(50,720).float()
    if not torch.equal(gate_a,up_a) or not torch.equal(torch.nn.functional.silu(gate_y)*up_y,down_a):
        raise ValueError("source expert input sharing or SiLU relation differs")
    activation=gate_a.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
    arrays={"source_activation_bf16_words":activation,
            "source_gate_output_float32":gate_y.numpy().copy(),
            "source_up_output_float32":up_y.numpy().copy(),
            "source_down_input_float32":down_a.numpy().copy(),
            "source_down_output_float32":down_y.numpy().copy()}
    with np.load(args.reference_gate,allow_pickle=False) as first_gate:
        first=np.pad(activation[:32],((0,0),(0,16))).reshape(32,23,32).transpose(1,0,2)
        first_activation_equal=bool(np.array_equal(first,first_gate["source_activation_bf16_words"]))
        first_activation_mismatches=int(np.count_nonzero(first!=first_gate["source_activation_bf16_words"]))
    with np.load(args.reference_down,allow_pickle=False) as first_down:
        old_outputs_equal={"gate":bool(np.array_equal(arrays["source_gate_output_float32"][:32],first_down["source_gate_output_float32"])),
                           "up":bool(np.array_equal(arrays["source_up_output_float32"][:32],first_down["source_up_output_float32"])),
                           "down_n32":bool(np.array_equal(arrays["source_down_output_float32"][:32,:32],first_down["source_output_float32"]))}
    args.out.mkdir(parents=True)
    fixture=args.out/"tile.npz"
    np.savez_compressed(fixture,**arrays)
    sha=lambda data:hashlib.sha256(data).hexdigest()
    receipt={"schema":"smolvla.atlas_expert_full_activation.v1","checkpoint":CHECKPOINT,
             "checkpoint_safetensors_sha256":CHECKPOINT_SHA,"seed":0,"source_session":"e2e flow program 1",
             "source_input_origin":"new seeded synthetic model-ready input; source tensors are a separate capture from earlier fixtures",
             "capture_environment":{"torch":torch.__version__,"lerobot":lerobot.__version__,"transformers":transformers.__version__},
             "source_relation":"gate and up inputs byte-identical; down input equals source SiLU(gate output)*up output exactly",
             "m_rows":50,"gate_up_k":720,"gate_up_n":2048,"down_n":720,
             "previous_capture_comparison":{"first_m32_activation_equal":first_activation_equal,
                 "first_m32_activation_word_mismatches":first_activation_mismatches,
                 "first_m32_source_outputs_equal":old_outputs_equal},
             "arrays":{name:{"shape":list(value.shape),"dtype":str(value.dtype),"sha256":sha(value.tobytes())}
                       for name,value in arrays.items()},"fixture_sha256":sha(fixture.read_bytes())}
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({"fixture_sha256":receipt["fixture_sha256"],"m_rows":50}))


if __name__=="__main__":
    main()
