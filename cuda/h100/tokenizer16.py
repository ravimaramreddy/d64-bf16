"""Acquire only the pinned public tokenizer to construct fresh local test prompts."""
from pathlib import Path
import json,hashlib
from huggingface_hub import hf_hub_download
s=json.loads(Path("spec.json").read_text())["checkpoint"]
p=hf_hub_download(repo_id=s["id"],filename="tokenizer.json",token=False,revision=s["revision"],local_dir="source")
with open(p,"rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()==s["hashes"]["tokenizer.json"]
print("TOKENIZER_VERIFIED")
