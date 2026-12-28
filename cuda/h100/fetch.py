import concurrent.futures as ft
import hashlib
import json
import pathlib
import time

from huggingface_hub import hf_hub_download as get


def fetch(meta):
    root = pathlib.Path("source")

    def one(item):
        f, sha = item
        if not f.endswith((".safetensors", "config.json", "index.json")):
            return
        if f.startswith("tokenizer"):
            return
        for i in range(4):
            try:
                p = pathlib.Path(
                    get(
                        meta["id"],
                        f,
                        revision=meta["revision"],
                        local_dir=root,
                        token=False,
                    )
                )
                with p.open("rb") as fh:
                    assert hashlib.file_digest(fh, "sha256").hexdigest() == sha
                print("Verified", f, flush=True)
                return
            except Exception as e:
                print(f, type(e).__name__, str(e)[:145], flush=True)
                if i == 3:
                    raise
                time.sleep(5)

    with ft.ThreadPoolExecutor(5) as ex:
        list(ex.map(one, meta["hashes"].items()))
    print("Ready", flush=True)


if __name__ == "__main__":
    fetch(json.loads(pathlib.Path("spec.json").read_text())["checkpoint"])
