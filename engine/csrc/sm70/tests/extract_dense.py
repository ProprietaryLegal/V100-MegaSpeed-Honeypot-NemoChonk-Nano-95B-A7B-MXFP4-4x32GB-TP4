#!/usr/bin/env python3
"""Real matrices of Mistral 5 for test_mxfp8_rows, as rank 0 of 4 holds them: extract_dense.py MODEL_DIR OUT_DIR

NAME.fp16 is the stored BF16 matrix in FP16 (as 1Cat's packer converts it), NAME.scale the maker's FP32 scales.
"""
import json
import pathlib
import struct
import sys

import numpy as np

model, out = map(pathlib.Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
where = json.loads((model / "consolidated.safetensors.index.json").read_text())["weight_map"]


def read(name):
    path = model / where[name]
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(size))[name]
    kind = {"BF16": "<u2", "F32": "<f4"}[meta["dtype"]]
    data = np.fromfile(path, kind, int(np.prod(meta["shape"])), offset=8 + size + meta["data_offsets"][0])
    data = data.reshape(meta["shape"])
    return (data.astype(np.uint32) << 16).view(np.float32) if meta["dtype"] == "BF16" else data


def rank0(x, axis):
    return x if axis is None else np.split(x, 4, axis)[0]


def write(file, w, s=None):
    w.astype(np.float16).tofile(out / f"{file}.fp16")
    if s is not None:
        s.astype(np.float32).tofile(out / f"{file}.scale")
    print(file, w.shape, "largest weight", float(np.abs(w).max()), "" if s is None else f"scales {s.shape}")


# With the maker's scales: file, name in the checkpoint, axis that is split over the cards.
for file, name, axis in [
    ("layers.1.ffn.w1", "layers.1.ffn.ffn.w1", 0),
    ("layers.1.ffn.w2", "layers.1.ffn.ffn.w2", 1),
    ("layers.12.shared_experts.w1", "layers.12.shared_experts.w1", 0),
    ("layers.12.shared_experts.w2", "layers.12.shared_experts.w2", 1),
    ("layers.12.attention.wo", "layers.12.attention.wo", 1),
]:
    write(file, rank0(read(name + ".weight"), axis), rank0(read(name + ".qscale_weight"), axis))
# Without: the state-space layer's projections below each other (and rows of zeros up to a multiple of 32), its way out,
# the router, the latent projections (down whole on every card), the first rows of the head.
parts = [rank0(read(f"layers.0.attention.{p}.weight"), 0) for p in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")]
rows = sum(len(p) for p in parts)
write("layers.0.wqkv_gate", np.concatenate([*parts, np.zeros((-rows % 32, parts[0].shape[1]), np.float32)]))
write("layers.0.attention.wo", rank0(read("layers.0.attention.wo.weight"), 1))
write("layers.12.gate", read("layers.12.gate.weight"))
write("layers.12.down", read("layers.12.routed_expert_down_proj.weight"))
write("layers.12.up", rank0(read("layers.12.routed_expert_up_proj.weight"), 1))
write("head8192", read("output.weight")[:8192])
