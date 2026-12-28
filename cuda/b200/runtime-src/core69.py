"""Standalone offline D64 adapter for the pinned single-GPU Gemma 3 text checkpoint.

The deployment directory contains a private weights.d64 file and compiled code
for one exact GPU profile. Treat it like executable software. Use a trusted
local build. Never run an arbitrary directory supplied by someone else.
"""
import ctypes as ct
import hashlib,json,os
import importlib.metadata as md
from pathlib import Path
from types import MethodType
import torch as t
from torch.nn import functional as F
from sg16weights import require,bind,matrices,Method,scaled_embedding,memory

P,I=ct.c_void_p,ct.c_int
HERE=Path(__file__).resolve().parent
MODEL=HERE/"d64-archive"
BYTES=16_982_842_392
WORDS=11_765_268_480
GATE=(30720,3840)
VOCAB=(262208,3840)
REVISION="b8b9b412cb795bd6115fdce8c9a0ef0d1664db3a"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def manifest():
    cfg=json.loads((HERE/"release.json").read_text())
    require(cfg["revision"]==REVISION and cfg["weights"]==BYTES and
            all(md.version(pkg)==v for pkg,v in cfg["versions"].items()),"Runtime mismatch")
    for name,sha in cfg["files"].items():
        f=HERE/name
        require(f.is_file() and f.resolve().is_relative_to(HERE) and digest(f)==sha,
                ("Release file changed",name))
    return cfg


def describe():
    cfg=manifest()
    index=json.loads((MODEL/"index.json").read_text())
    require(index["format"]=="D64-K23-adaptive-1" and
            index["storage_bytes"]==BYTES==(MODEL/"weights.d64").stat().st_size and
            index["word_count"]==11766034176 and index["revision"]==cfg["revision"] and
            index["plan"]==cfg["plan"],"Wrong weight archive")
    require(not list(MODEL.glob("*.safetensors")) and len(index["matrices"])==193
            and len(index["vectors"])==289,"Expected just the D64 archive")
    return cfg,index


def stream():
    return t.cuda.current_stream().cuda_stream


class Ops:
    def __init__(self,cfg):
        require(t.cuda.get_device_name()==cfg["device"],"Requalify for this GPU type")
        self.libs={}
        self.calls={}
        def resolve(lib,name,types,output=None):
            so="_"+lib+".so"
            require(so in cfg["files"],("Unverified kernel",lib))
            if lib not in self.libs:self.libs[lib]=ct.CDLL(str(HERE/so))
            fn=getattr(self.libs[lib],name)
            if name in self.calls:require(self.calls[name]==types,"Conflicting signatures")
            self.calls[name]=types
            fn.argtypes=types
            fn.restype=output
            return fn
        self.read=resolve("k23","read23",[I]*5+[P]*8+[I,I,P])
        self.lut=t.empty(65536,dtype=t.float32,device="cuda")
        resolve("gate23","table23",[P,P])(self.lut.data_ptr(),stream())
        sha=hashlib.sha256(self.lut.view(t.uint8).cpu().numpy()).hexdigest()
        require(sha==cfg["lookup_sha256"],"Activation table mismatch")
        self.activate=resolve("gate23","gelu23",[I,P,P,P,P])
        self.launch={}
        self.scratch={}
        self.checked_wide_words=0
        self.wide=set(cfg["wide_shapes"])
        if self.wide:
            self.zip65=resolve("k65","zip65",[P,I,I,P],I)
            self.full65=resolve("k65","full65",[I]*3+[P]*8,I)
        base=[I]*4+[P]*10
        for key,(kind,mode,tile) in cfg["kernels"].items():
            require(kind in ("sg27","sg33","sg42","sg66","k56","k65","k70","k77","k80","k90","k93","k106","k106deep","k106q","k106gate","k139","k139q","k106out"),"Unsupported decoder")
            m,n=map(int,key.split("x"))
            require((kind in ("k65","k80","k93","k106","k106deep","k106q","k106gate","k139","k139q"))==(key in self.wide) and
                    (not key in self.wide or (m,n)!=VOCAB),"Incompatible payload order")
            size=cfg["scratch_per_shape"][key]
            self.scratch[key]=size
            if kind in ("k56","k70","k80","k93","k106","k106deep","k106q","k106gate","k139","k139q","k106out"):
                require(mode>0 and tile in (128,256) and size in (0,128*m)
                        and (kind!="k56" or size==128*m),"Invalid split schedule")
                args=[I]+base+[P]
            else:
                require(size==0,"Unexpected scratch")
                args=([] if kind=="sg27" else [I,ct.c_uint] if kind in ("sg42","sg66","k65") else [I])+base
            self.launch[key]=resolve(kind,kind+"_order",args,I),kind,mode,tile


class Matrix:
    def __init__(self,ops,meta,raw,shape,plan):
        self.ops=ops
        m,n=self.m,self.n=shape
        self.shape=shape
        self.key=f"{m}x{n}"
        self.variant,self.split,_=plan[self.key]
        self.major=int(meta["major"])
        self.rare=meta["rare"]
        w=m*n
        sizes=(w,w//64,w//4,w//8,w//256,4*self.rare)
        require(meta["shape"]==[m,n] and 0<=self.rare<=w//4 and
                sum(sizes)==raw.nbytes and raw.data_ptr()%128==0 and self.major==int(self.variant>=272),
                "Archive descriptor is incompatible")
        order=(0,2,3,1,4,5)
        self.bufs=[None]*6
        for j,part in zip(order,raw.split([sizes[j] for j in order]),strict=True):
            self.bufs[j]=part if j<4 else part.view(t.int32)
        self.ptrs=tuple(b.data_ptr() for b in self.bufs)
        self.fn,self.kind,self.mode,self.tile=ops.launch[self.key]
        self.wide=False
        if self.key in ops.wide:
            # Read and check the original archive first. Transpose only the
            # 1,024 low bytes in each record. The allocation remains the same.
            require(not self.major and self.ptrs[0]%32==0 and w%1024==0,"Invalid wide record")
            gold=self.full()
            require(ops.zip65(self.ptrs[0],w//1024,0,stream())==0,"Payload transposition failed")
            self.wide=True
            require(t.equal(gold.view(t.int16),self.full().view(t.int16)),"Wide restore changed BF16")
            ops.checked_wide_words+=w
            if self.kind in ("k106q","k139q"):
                require(self.shape==(8192,3840) and self.tile==128,"Unexpected QKV storage")
                frozen=raw.clone()
                self.q106=True
                args=(self.m,self.n,self.variant,self.tile,*self.ptrs,None,None,None,None,stream())
                require(self.fn(-2,*args)==0 and t.equal(gold.view(t.int16),self.full().view(t.int16)),
                        "QKV transpose changed BF16")
                require(self.fn(-3,*args)==0 and t.equal(frozen,raw),"QKV inverse changed an archive byte")
                require(self.fn(-2,*args)==0 and t.equal(gold.view(t.int16),self.full().view(t.int16)),
                        "Final QKV restore changed BF16")

    def full(self):
        # The prefill path restores one projection. No dense weight persists.
        y=t.empty(self.shape,dtype=t.bfloat16,device=self.bufs[0].device)
        if getattr(self,"q106",False):
            code=self.fn(-1,self.m,self.n,self.variant,self.tile,*self.ptrs,None,None,y.data_ptr(),None,stream())
            require(code==0,"QKV restore failed")
            return y
        if self.wide:
            op=3 if self.shape==GATE else 1
            status=self.ops.full65(op,self.m,self.n,*self.ptrs,y.data_ptr(),stream())
            require(status==0,"Wide restore failed")
            return y
        self.ops.read(3 if self.shape==GATE else 1,self.m,self.n,self.split,self.major,
                      *self.ptrs,None,y.data_ptr(),0,0,stream())
        return y

    def embedding(self,ids):
        require(self.shape==VOCAB and ids.device==self.bufs[0].device
                and ids.dtype in (t.int32,t.int64),"Invalid embedding ID tensor")
        ids=ids.contiguous()
        out=t.empty((*ids.shape,self.n),dtype=t.bfloat16,device=ids.device)
        require(out.numel()<2**32,"Embedding batch too large")
        if ids.numel():
            self.ops.read(2,self.m,self.n,self.split,self.major,*self.ptrs,ids.data_ptr(),
                          out.data_ptr(),ids.numel(),ids.element_size(),stream())
        return out

    def linear(self,x):
        require(x.device==self.bufs[0].device and x.shape[-1]==self.n and x.dtype==t.bfloat16,
                "Invalid BF16 activation")
        rows=x.numel()//self.n
        gate=self.shape==GATE
        outdim=15360 if gate else self.m
        src=x.reshape(rows,self.n)
        if 1<=rows<=8:
            src=src.contiguous()
            if rows!=8:
                padded=x.new_zeros((8,self.n))
                padded[:rows].copy_(src)
                src=padded
            elif src.data_ptr()%(32 if self.kind=="k93" else 8):
                src=src.clone()
            y=x.new_empty((8,outdim))
            args=(self.m,self.n,self.variant,self.tile,*self.ptrs,src.data_ptr(),
                  self.ops.lut.data_ptr() if gate else None,y.data_ptr(),stream())
            if self.kind in ("k56","k70","k80","k93","k106","k106deep","k106q","k106gate","k139","k139q","k106out"):
                # Exactly four FP32 partials per element, freed on this stream.
                size=self.ops.scratch[self.key]
                tmp=t.empty((4,8,self.m),device=x.device,dtype=t.float32) if size else None
                require(tmp is None or (tmp.nbytes==size and tmp.data_ptr()%128==0),"Bad scratch")
                status=self.fn(self.mode,*args[:-1],None if tmp is None else tmp.data_ptr(),args[-1])
            elif self.kind in ("sg42","sg66","k65"):status=self.fn(self.mode,self.rare,*args)
            elif self.kind in ("sg33","k77","k90"):status=self.fn(self.mode,*args)
            else:status=self.fn(*args)
            require(status==0,("Projection failure",self.key,self.kind,status))
            y=y[:rows]
        elif rows:
            w=self.full()
            v=t.matmul(src,w.T) if self.shape==VOCAB else F.linear(src,w)
            if gate:
                y=x.new_empty((rows,15360))
                self.ops.activate(rows,v.data_ptr(),self.ops.lut.data_ptr(),y.data_ptr(),stream())
            else:y=v
        else:y=x.new_empty((0,outdim))
        return y.view(*x.shape[:-1],outdim)


def mlp_forward(mlp,x,output_tensor=None):
    hidden=mlp.gate_up_proj.quant_method.mat.linear(x)
    kw={} if output_tensor is None else dict(output_tensor=output_tensor)
    return mlp.down_proj(hidden,**kw)[0]


def install():
    from sglang.srt.model_loader.loader import DefaultModelLoader
    from sglang.srt.model_executor.model_runner import ModelRunner
    from surfaces69 import defer_matrices,install_attention
    from sg57rn_fold import NativeResiduals
    cfg,meta=describe()
    defer_matrices()
    mapped=t.from_file(str(MODEL/"weights.d64"),shared=False,size=BYTES,dtype=t.uint8)
    proof={"readback":0,"verified":0}
    loaded=set()
    def transfer(name,row,device):
        start=row["offset"]
        size=row["bytes"]
        require(0<=start<=BYTES-size and size>0 and name not in loaded,"Invalid range")
        loaded.add(name)
        segment=mapped.narrow(0,start,size)
        require(hashlib.sha256(segment.numpy()).hexdigest()==row["sha256"],"Corrupted segment")
        buf=segment.to(device)
        proof["verified"]+=size
        for chunk,ref in zip(buf.split(32<<20),segment.split(32<<20),strict=True):
            require(t.equal(chunk.cpu(),ref),"GPU transfer error")
            proof["readback"]+=chunk.numel()
        return buf

    @t.no_grad()
    def load(loader,*,model,model_config,device_config):
        require(Path(model_config.model_path).resolve()==MODEL,"Unexpected weights")
        for name,p in model.named_parameters():
            if p.ndim==2:
                require(p.is_meta,"Unexpected dense matrix")
                continue
            row=meta["vectors"][name]
            require(p.is_cuda and p.dtype==t.bfloat16 and p.numel()==row["elements"],"Wrong norm vector")
            p.copy_(transfer(name,row,p.device).view(t.bfloat16))
        return model.eval()

    prepare=ModelRunner._prepare_loaded_model
    def bind_archive(runner):
        original=prepare(runner)
        require(type(runner.model).__name__=="Gemma3ForCausalLM" and runner.startup_weight_load is None,
                "Unexpected model type or loader")
        model=runner.model
        require(model.lm_head is model.model.embed_tokens,"Expected tied vocabulary")
        with t.cuda.device(runner.gpu_id),t.inference_mode():
            ops=Ops(cfg)
            device=next(p.device for p in model.parameters() if p.ndim==1)
            total=0
            for name,layer,shape in matrices(model):
                require(layer.weight.is_meta and tuple(layer.weight.shape)==shape and
                        getattr(layer,"bias",None) is None,"Wrong linear shape")
                row=meta["matrices"][name]
                mat=Matrix(ops,row,transfer(name,row,device),shape,meta["plan"])
                bind(layer,mat,Method(mat))
                total+=mat.m*mat.n
                if layer is model.model.embed_tokens:
                    layer.forward=MethodType(scaled_embedding,layer)
            matrix_bytes=sum(b.nbytes for n,b in model.named_buffers() if n.rsplit(".",1)[-1].startswith("d64_"))
            other=sum(p.nbytes for p in model.parameters())
            require(total==WORDS and len(loaded)==482 and matrix_bytes+other==BYTES and other==1531392
                    and proof["verified"]==proof["readback"]==BYTES,"Storage mismatch")
            require(ops.checked_wide_words==cfg["wide_words"],"Wide conversion count differs")
            proof.update(wide_words=ops.checked_wide_words,duplicate_record_bytes=0)
            for block in model.model.layers:
                block.mlp.forward=MethodType(mlp_forward,block.mlp)
            NativeResiduals().install(model,False)
            install_attention(model)
            proof.update(weights=BYTES,words=total,lookup=ops.lut.nbytes,device=cfg["device"],**memory(),
                         load_peak_allocated=t.cuda.max_memory_allocated(),load_peak_reserved=t.cuda.max_memory_reserved())
            require(proof["load_peak_allocated"]<23532068352,"Excessive memory use during load")
            Path(os.environ["SG16_PREFIX"]+"-load.json").write_text(json.dumps(proof,indent=1))
        return original
    DefaultModelLoader.load_weights=load
    ModelRunner._prepare_loaded_model=bind_archive


def scheduler(*args,**kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process
    install()
    return run_scheduler_process(*args,**kwargs)

