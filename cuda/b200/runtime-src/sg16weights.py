"""Replace Gemma 3 storage inside a single-GPU SGLang worker after loading."""

import gc
import json
import os
from pathlib import Path
from types import MethodType

import torch as t


VOCAB = (262208, 3840)
PROJECTIONS = {
    "self_attn.qkv_proj": (8192, 3840),
    "self_attn.o_proj": (3840, 4096),
    "mlp.gate_up_proj": (30720, 3840),
    "mlp.down_proj": (3840, 15360),
}
FULL = 23_532_068_352
PACKED = 17_015_930_268


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def matrices(model):
    yield "model.embed_tokens", model.model.embed_tokens, VOCAB
    for i, layer in enumerate(model.model.layers):
        for subpath, shape in PROJECTIONS.items():
            yield f"model.layers.{i}.{subpath}", layer.get_submodule(subpath), shape


def memory():
    t.cuda.synchronize()
    gc.collect()
    t.cuda.empty_cache()
    free, total = t.cuda.mem_get_info()
    return dict(allocated=t.cuda.memory_allocated(), reserved=t.cuda.memory_reserved(),
                device_used=total - free, device_total=total)


class Method:
    """SGLang linear and embedding method for immutable BF16 weights."""

    def __init__(self, matrix):
        self.mat = matrix

    def apply(self, layer, x, bias=None):
        require(bias is None, "Expected bias-free Gemma projections")
        return self.mat.linear(x)

    def embedding(self, layer, input_):
        return self.mat.embedding(input_)

    def apply_into(self, layer, x, output, bias=None):
        return output.copy_(self.apply(layer, x, bias))


def scaled_embedding(layer, input_ids):
    # Gemma3TextScaledWordEmbedding is an nn.Embedding in SGLang 1.0.1.
    # Keep its BF16 scale operation separate from the tied output projection.
    return layer.quant_method.embedding(layer, input_ids) * layer.embed_scale


def bind(layer, mat, method):
    del layer.weight
    layer.quant_method = method
    for j, buf in enumerate(mat.bufs):
        layer.register_buffer(f"d64_{j}", buf)


