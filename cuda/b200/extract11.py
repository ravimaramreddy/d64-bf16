"""Make a Gemma3ForCausalLM checkpoint without converting any BF16 value."""

import hashlib
import json
import math
import struct
from pathlib import Path


def verify_tie(root):
    found = {}
    for path in sorted(root.glob("model-*.safetensors")):
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(n))
            for name in ("model.embed_tokens.weight", "lm_head.weight"):
                h = meta.get("language_model." + name)
                if h is None:
                    continue
                assert h["dtype"] == "BF16" and name not in found
                a, b = h["data_offsets"]
                assert b - a == math.prod(h["shape"]) * 2
                f.seek(n + 8 + a)
                digest = hashlib.sha256()
                remaining = b - a
                while remaining:
                    chunk = f.read(min(remaining, 8 << 20))
                    assert chunk
                    digest.update(chunk)
                    remaining -= len(chunk)
                found[name] = (h["shape"], digest.hexdigest())
    assert found["model.embed_tokens.weight"] == found["lm_head.weight"]
    return found["lm_head.weight"][1]


def export_shard(src, dst, tied=False):
    with src.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))
        entries = sorted(
            [
                (d["data_offsets"][0], k, d)
                for k, d in meta.items()
                if k.startswith("language_model.")
                and not (tied and k == "language_model.lm_head.weight")
            ]
        )
        if not entries:
            return {}, 0
        out = {"__metadata__": {"format": "pt"}}
        offsets = {}
        total = 0
        for start, k, d in entries:
            name = k.removeprefix("language_model.")
            assert name not in out and d["dtype"] == "BF16"
            size = d["data_offsets"][1] - start
            assert size == math.prod(d["shape"]) * 2
            out[name] = dict(d, data_offsets=[total, total + size])
            offsets[name] = dst.name
            total += size
        body = json.dumps(out, separators=(",", ":")).encode()
        body += b" " * (-len(body) % 8)
        h = hashlib.sha256()
        with dst.open("wb") as w:
            w.write(struct.pack("<Q", len(body)))
            w.write(body)
            for start, k, d in entries:
                f.seek(8 + n + start)
                left = d["data_offsets"][1] - start
                while left:
                    chunk = f.read(min(left, 8 << 20))
                    assert chunk
                    h.update(chunk)
                    w.write(chunk)
                    left -= len(chunk)
    with dst.open("rb") as f:
        assert struct.unpack("<Q", f.read(8))[0] == len(body)
        assert json.loads(f.read(len(body))) == out
        fresh = hashlib.sha256()
        for data in iter(lambda: f.read(8 << 20), b""):
            fresh.update(data)
        assert h.digest() == fresh.digest()
    return offsets, total


def run():
    src = Path("source")
    cfg = json.loads((src / "config.json").read_text())["text_config"]
    assert cfg["model_type"] == "gemma3_text" and cfg["rope_scaling"] == {
        "rope_type": "linear",
        "factor": 8.0,
    }
    spec = json.loads(Path("spec.json").read_text())
    new = Path("text")
    new.mkdir(exist_ok=True)
    cfg.update(
        architectures=["Gemma3ForCausalLM"],
        torch_dtype="bfloat16",
        dtype="bfloat16",
        vocab_size=262208,
        head_dim=256,
        tie_word_embeddings=True,
        sliding_window_pattern=6,
        query_pre_attn_scalar=256,
        rms_norm_eps=1e-6,
        hidden_activation="gelu_pytorch_tanh",
        rope_theta=1000000.0,
        rope_local_base_freq=10000.0,
        max_position_embeddings=131072,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    (new / "config.json").write_text(json.dumps(cfg, indent=2))
    index = {}
    total = 0
    tied_digest = verify_tie(src)
    print("Confirmed tied output and input embedding", tied_digest, flush=True)
    for file in sorted(src.glob("model-*.safetensors")):
        mapping, size = export_shard(file, new / file.name, tied=True)
        assert not index.keys() & mapping.keys()
        index.update(mapping)
        total += size
        print(file.name, len(mapping), size, flush=True)
    assert (
        total == spec["n"] * 2
        and len(index) == 48 * 13 + 2
        and "model.embed_tokens.weight" in index
    )
    assert "lm_head.weight" not in index
    (new / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": index}, indent=2)
    )
    Path("export11.json").write_text(
        json.dumps(
            {
                "weights": total,
                "tensors": len(index),
                "config": cfg,
                "revision": spec["checkpoint"]["revision"],
                "checked": True,
                "tied_embedding_sha256": tied_digest,
            },
            indent=2,
        )
    )
    print("Verified", total, "bytes", flush=True)


if __name__ == "__main__":
    run()
