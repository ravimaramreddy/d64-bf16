import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from types import MethodType

import torch as t
from sg16weights import require


def reference(z, post, skip, nxt):
    # SGLang's add-RMSNorm mutates both inputs.
    return nxt(post(z.clone()), skip.clone())


class Residuals:
    def edge(self, slot, z, post, skip, nxt):
        h, r = self.run(z, post, skip, nxt)
        if self.counts is not None:
            a, b = reference(z, post, skip, nxt)
            line = self.counts[slot]
            line[0].add_(1)
            line[1].add_(h.numel())
            line[2].add_((a.view(t.int16) != h.view(t.int16)).sum(dtype=t.int64))
            line[3].add_((b.view(t.int16) != r.view(t.int16)).sum(dtype=t.int64))
        return h, r

    def probes(self, layers):
        rng = t.Generator(device="cuda").manual_seed(1771)
        checks = []
        for layer, scale in zip((0, 12, 23, 47), (0.001, 0.25, 1., 32.), strict=True):
            post = layers[layer].post_attention_layernorm
            nxt = layers[layer].pre_feedforward_layernorm
            z, skip = t.randn(2, 64, 3840, device="cuda", dtype=t.bfloat16, generator=rng)
            z.mul_(scale)
            skip.mul_(scale)
            h, r = self.run(z, post, skip, nxt)
            a, b = reference(z, post, skip, nxt)
            for output in (h, r, a, b):
                require(bool(t.isfinite(output).all()), "Nonfinite transition")
            checks.append(dict(layer=layer, words_per_output=h.numel(),
                hidden_differences=int((a.view(t.int16) != h.view(t.int16)).sum()),
                residual_differences=int((b.view(t.int16) != r.view(t.int16)).sum())))
        return checks

    def install(self, model, paired):
        layers = model.model.layers
        require(len(layers) == 48 and not model.model.layers_to_capture,
                "Only the 48-layer Gemma text generation path is supported")
        for block in layers:
            require(all(op.eps == 1e-6 for op in (block.input_layernorm,
                block.post_attention_layernorm, block.pre_feedforward_layernorm,
                block.post_feedforward_layernorm)), "RMSNorm epsilon differs")
        checks = self.probes(layers)
        meta = dict(variant=os.environ["SG16_RMS"], transitions=95, samples=checks)
        Path(os.environ["SG16_PREFIX"] + "-rms.json").write_text(json.dumps(meta, indent=1))
        print("SG16 RMS", meta, flush=True)
        if paired:
            # The engine captures some graphs outside inference mode. Keep the diagnostic counters mutable.
            with t.inference_mode(False):
                self.counts = t.zeros((95, 4), dtype=t.int64, device="cuda")

        def forward(block, positions, hidden_states, position_embeddings_global,
                    position_embeddings_local, forward_batch, residual=None, **kwargs):
            if not 1 <= hidden_states.shape[0] <= 8:
                return block.rms_original(positions, hidden_states, position_embeddings_global,
                    position_embeddings_local, forward_batch, residual, **kwargs)
            i = block.rms_index
            if i == 0:
                require(residual is None, "First block received a residual")
                residual = hidden_states
                hidden_states = block.input_layernorm(hidden_states)
            else:
                require(residual is not None, "Missing residual from the prior block")
            # The preceding fused transition already computed this input RMSNorm.
            angles = position_embeddings_local if block.self_attn.is_sliding else position_embeddings_global
            z = block.self_attn(positions=positions, hidden_states=hidden_states,
                                position_embeddings=angles, forward_batch=forward_batch, **kwargs)
            h, residual = self.edge(2*i, z, block.post_attention_layernorm, residual,
                                    block.pre_feedforward_layernorm)
            z = block.mlp(h)
            if i == 47:
                return block.post_feedforward_layernorm(z), residual
            return self.edge(2*i + 1, z, block.post_feedforward_layernorm, residual,
                             layers[i+1].input_layernorm)

        for i, block in enumerate(layers):
            block.rms_original = block.forward
            block.rms_index = i
            block.forward = MethodType(forward, block)


