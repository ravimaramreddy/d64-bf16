"""Read and verify one packed projection at a time. Shared with streaming13.py."""
from pathlib import Path
import json
import torch
from safetensors import safe_open

_INDEX = "model.safetensors.index.json"
_PACKED_BYTES = 17015930268
_BF16_BYTES = 23532068352


def _sources(name, m):
    prefix, field = name.rsplit(".", 1)
    if field == "qkv_proj":
        rows = (("q_proj", 4096), ("k_proj", 2048), ("v_proj", 2048))
    elif field == "gate_up_proj":
        rows = (("gate_proj", 15360), ("up_proj", 15360))
    else:
        rows = ((field, m),)
    return [(f"{prefix}.{part}.weight", size) for part, size in rows]


class _Shards:
    """Read each source tensor exactly once. Require a complete tied export."""

    def __init__(self, root, stack):
        index = json.loads((root / _INDEX).read_text())
        if index["metadata"]["total_size"] != _BF16_BYTES:
            raise ValueError("Unexpected indexed text weight count")
        self.files = {}
        self.pending = dict(index["weight_map"])
        for file in sorted(set(self.pending.values())):
            if Path(file).name != file or not file.endswith(".safetensors"):
                raise ValueError(f"Expected a local safetensors shard: {file}")
            self.files[file] = stack.enter_context(
                safe_open(str(root / file), framework="pt", device="cpu")
            )
        self.checked = 0

    def copy(self, name, dest):
        source = self.files[self.pending.pop(name)].get_tensor(name)
        if (
            source.dtype != torch.bfloat16
            or dest.dtype != torch.bfloat16
            or source.shape != dest.shape
        ):
            raise ValueError((name, source.dtype, dest.dtype, source.shape, dest.shape))
        dest.copy_(source)
        # Compare every staged word with the original CPU view. Bound the
        # transient readback, even for the 262208-row vocabulary.
        for x, y in zip(dest.split(2048), source.split(2048), strict=True):
            if not torch.equal(x.view(torch.int16).cpu(), y.view(torch.int16)):
                raise ValueError(f"Source transfer mismatch in {name}")
        self.checked += source.numel()

    def matrix(self, name, shape, device):
        m, n = shape
        weight = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        offset = 0
        for key, size in _sources(name, m):
            self.copy(key, weight[offset : offset + size])
            offset += size
        if offset != m:
            raise ValueError(f"Invalid fused row count at {name}")
        return weight


