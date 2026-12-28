"""Write a private, device-layout-specific archive. Only aggregate measurements leave the GPU.

Run after pack30 plus the exact K23 kernels. The binary contains the original
D64 bytes and the unchanged normalization vectors, without duplicate weights.
"""
import contextlib,hashlib,json,os,shutil,time
from pathlib import Path
import torch as t
import cases11
from sg16weights import FULL,PROJECTIONS,VOCAB,require
from shards40 import _Shards

ROOT=Path("d64-archive")
TOTAL=16982842392
ORDER=(0,2,3,1,4,5)


def roles():
    yield "model.embed_tokens",VOCAB
    for i in range(48):
        for key,shape in PROJECTIONS.items():
            yield f"model.layers.{i}.{key}",shape


def plan_name():
    return "sg33-plan" if Path("tier").read_text().strip()=="b200" else "k23-joint"


def sizes(m,n,rare):
    w=m*n
    return [w,w//64,w//4,w//8,w//256,4*rare]


def store(out,parts):
    pos=out.tell()
    sha=hashlib.sha256()
    count=0
    for part in parts:
        require(part.is_contiguous(),"Non-contiguous archived tensor")
        # Bound transient host storage even for the vocabulary matrix.
        for page in part.view(t.uint8).view(-1).split(32<<20):
            data=page.cpu().numpy()
            sha.update(data)
            count+=out.write(memoryview(data))
    require(count==out.tell()-pos,"Partial archive write")
    return dict(offset=pos,bytes=count,sha256=sha.hexdigest())


