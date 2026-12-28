"""Time equivalent offline requests and check every returned token sequence."""

import hashlib
import json
import subprocess
import time
from pathlib import Path


def read(path):
    return json.loads(Path(path + ".json").read_text())


def write(path, value):
    Path(path + ".json").write_text(json.dumps(value, indent=1))


def gpu():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()


def cases(b):
    if b == 1:
        return [[i] for i in [*range(8), *range(7, -1, -1)]]
    assert b == 8
    return [[(i + j) % 8 for i in range(8)] for j in [0, 4, 2, 6, 6, 2, 4, 0]]


def run_test(label, bs, generate, details):
    prompts = read("prompts8")
    assert len(prompts) == 8 and all(len(p) == 64 for p in prompts)
    doc = {
        "engine": label,
        "revision": read("spec")["checkpoint"]["revision"],
        "details": details,
        "rows": [],
        "prompt_hash": hashlib.sha256(Path("prompts8.json").read_bytes()).hexdigest(),
    }
    for b in bs:
        print(label, "Warm up", b, flush=True)

        def call(ids, n, b=b):
            batch = [prompts[i].copy() for i in ids]
            start = time.perf_counter()
            out = generate(batch, n)
            elapsed = time.perf_counter() - start
            assert len(out) == b and all(
                len(seq) == n
                and all(isinstance(t, int) and 0 <= t < 262208 for t in seq)
                for seq in out
            )
            return out, elapsed

        for n in [1, 129, 1]:
            call(list(range(b)), n)
        doc["gpu_b" + str(b)] = gpu()
        for r, ids in enumerate(cases(b)):
            x, before = call(ids, 1)
            out, full = call(ids, 129)
            y, after = call(ids, 1)
            diff = full - (before + after) / 2
            assert diff > 0
            row = {
                "batch": b,
                "trial": r,
                "ids": ids,
                "first_pre": before,
                "full": full,
                "first_post": after,
                "first_pre_ids": x,
                "first_post_ids": y,
                "tokens": out,
            }
            doc["rows"].append(row)
            print(
                label,
                b,
                r,
                round(full, 4),
                round(129 * b / full, 2),
                round(128 * b / diff, 2),
                flush=True,
            )
            write(label + "11", doc)
    return doc
