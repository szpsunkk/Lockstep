"""Deterministic tiny random models for CPU examples and contracts."""

import copy

import torch

from lockstep.engine.runtime import tiny_engine


def small_engine(kind="llama", seed=37, layers=4, dtype=torch.float32):
    engine = tiny_engine(kind, seed=seed, chunk=17)
    blocks = engine.model.model.layers
    for index in range(len(blocks), layers):
        block = copy.deepcopy(blocks[index % 2])
        block.self_attn.layer_idx = index
        blocks.append(block)
    engine.model.config.num_hidden_layers = layers
    engine.model.to(dtype)
    engine.dtype = dtype
    return engine
