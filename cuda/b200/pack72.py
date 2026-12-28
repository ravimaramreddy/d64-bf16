"""Produce final D64 records directly. Validate against the independent multi-stage encoder.

Run in a qualified directory with the trusted source manifest.
Use --write DIRECTORY only for a new destination.
"""
from pathlib import Path
import argparse,contextlib,ctypes as ct,hashlib,json,os,shutil,time
import torch as t
from sg16weights import require
from shards40 import _Shards
from pack48 import roles,plan_name,TOTAL,store,ORDER,sizes

I=ct.c_int
P=ct.c_void_p
SOURCE=Path("text")
PACK=ct.CDLL(str(Path("_pack72.so").resolve())).pack72
PACK.argtypes=[I]*5+[P]*4
PACK.restype=I
READ=ct.CDLL(str(Path("_k23.so").resolve())).read23
READ.argtypes=[I]*5+[P]*8+[I,I,P]
READ.restype=None


def read(name):
    return json.loads(Path(name+".json").read_text())


def encode(w,plan,verify=True):
    m,n=w.shape
    require(w.dtype==t.bfloat16 and w.is_contiguous() and not w.data_ptr()%8 and
            w.is_cuda and m%16==n%64==0 and w.numel()<2**32,"Unsupported weight matrix")
    v,s,_=plan[f"{m}x{n}"]
    major=v>=272
    require(s>0 and not (n//64)%s and 264<=v<280,"Unexpected physical schedule")
    count=w.numel()//1024
    counts=t.empty(count,dtype=t.int32,device=w.device)
    stream=t.cuda.current_stream(w.device).cuda_stream
    args=(m,n,s,int(major),w.data_ptr(),counts.data_ptr())
    require(PACK(0,*args,None,stream)==0,"Count failed")
    tail=t.cumsum(counts,0,dtype=t.int32)
    rare=int(tail[-1].item())
    require(0<=rare<=w.numel()//4,"Invalid exception extent")
    t.sub(tail,counts,out=counts)
    sections=sizes(m,n,rare)
    raw=t.empty(sum(sections),device=w.device,dtype=t.uint8)
    require(PACK(1,*args,raw.data_ptr(),stream)==0,"Packing failed")
    if verify:
        ptrs=[None]*6
        for idx,b in zip(ORDER,raw.split([sections[j] for j in ORDER]),strict=True):
            ptrs[idx]=b.data_ptr()
        out=t.empty_like(w)
        READ(3 if m==30720 else 1,m,n,s,int(major),*ptrs,None,out.data_ptr(),0,0,stream)
        if not t.equal(out.view(t.int16),w.view(t.int16)):
            bad=(out.view(t.int16)!=w.view(t.int16)).sum().item()
            raise ValueError(("D64 reconstruction mismatch",m,n,bad))
    return raw,rare,major


class HashOnly:
    def __init__(self):self.n=0
    def tell(self):return self.n
    def write(self,x):self.n+=x.nbytes;return x.nbytes


@t.inference_mode()
def process(destination):
    start=time.perf_counter()
    source=read("export11")
    require(source["checked"] and source["weights"]==23532068352 and
            source["revision"]=="b8b9b412cb795bd6115fdce8c9a0ef0d1664db3a","Verify the input checkpoint")
    plan=read(plan_name())
    reference=None
    if destination is None:
        proof=read("pack48")
        index=Path("d64-archive/index.json").read_bytes()
        require(hashlib.sha256(index).hexdigest()==proof["index_sha256"] and proof["errors"]==0,
                "Reference encoder does not match its proof")
        reference=json.loads(index)
        require(reference["plan"]==plan,"Check against the same physical schedule")
    else:
        require(not destination.exists(),"Choose a new output path")
        require(shutil.disk_usage(destination.parent).free>TOTAL+(2<<30),"Insufficient capacity")
        scratch=destination.with_name(destination.name+"."+str(os.getpid())+".partial")
        scratch.mkdir(mode=0o700)
        for name in ("config.json","generation_config.json"):
            if (SOURCE/name).is_file():shutil.copyfile(SOURCE/name,scratch/name)
    meta=dict(format="D64-K23-adaptive-1",storage_bytes=TOTAL,word_count=11766034176,
              plan=plan,revision=source["revision"],matrices={},vectors={})
    t.cuda.reset_peak_memory_stats()
    matrix_words=0
    kernel_seconds=0
    with contextlib.ExitStack() as stack:
        out=HashOnly() if destination is None else stack.enter_context((scratch/"weights.d64").open("xb"))
        reader=_Shards(SOURCE,stack)
        for i,(key,shape) in enumerate(roles()):
            w=reader.matrix(key,shape,"cuda")
            t.cuda.synchronize()
            t0=time.perf_counter()
            raw,rare,major=encode(w,plan)
            t.cuda.synchronize()
            kernel_seconds+=time.perf_counter()-t0
            row=dict(**store(out,[raw]),shape=list(shape),rare=rare,major=major)
            if reference is not None:
                require(reference["matrices"][key]==row,("Encoder bytes differ",key))
            meta["matrices"][key]=row
            matrix_words+=w.numel()
            del w,raw
            if not i%48:print("PACK72",i+1,out.tell(),flush=True)
        for key in sorted(reader.pending):
            ref=reader.files[reader.pending[key]].get_tensor(key)
            require(ref.ndim==1 and ref.dtype==t.bfloat16,"Non-BF16 norm")
            v=t.empty_like(ref)
            reader.copy(key,v)
            meta["vectors"][key]=dict(**store(out,[v]),elements=v.numel())
        require(matrix_words==11765268480 and reader.checked==11766034176 and not reader.pending
                 and len(meta["matrices"])==193 and len(meta["vectors"])==289 and out.tell()==TOTAL,
                 "Incomplete archive")
        if destination is not None:out.flush();os.fsync(out.fileno())
    index=json.dumps(meta,separators=(",",":"),sort_keys=True).encode()
    sha=hashlib.sha256(index).hexdigest()
    if reference is not None:
        require(meta==reference and sha==proof["index_sha256"],"Conversion differs")
    else:
        (scratch/"index.json").write_bytes(index)
        scratch.rename(destination)
    result=dict(format=meta["format"],revision=source["revision"],matrix_words=matrix_words,
             all_words=reader.checked,bytes=TOTAL,index_sha256=sha,plan=plan,device=t.cuda.get_device_name(),
             matrices=193,vectors=289,roundtrip_errors=0,identical_reference=reference is not None,
             peak=t.cuda.max_memory_allocated(),seconds=time.perf_counter()-start,
             encode_and_verify_seconds=kernel_seconds,output_written=destination is not None)
    Path("pack72"+("-write" if destination is not None else "")+".json").write_text(json.dumps(result,indent=1))
    print("PACK72_OK",result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",type=Path)
    process(p.parse_args().write)
