"""Optional direct BF16 prompt projections for verified B200 Gemma runtimes.

Run sg146.py install --runtime PATH with the same Python interpreter as
SGLang. The installer adds new files only. It validates all ten selected
direct projections against SGLang on the loaded model. The installed
scheduler never runs the comparison kernels. Low-occupancy decode uses
the CuTe choices verified on a dense SGLang worker.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
DEVICE="NVIDIA B200"
FILES=("sg146.py","_sg146.so","sg146-install.json","sg146-check.json")
PROOF=HERE/FILES[3]
PLAN={"8192x3840":[268,6,192],"3840x4096":[268,16,512],"30720x3840":[268,2,64],
      "3840x15360":[269,16,512],"262208x3840":[268,1,64]}
WIDE={"8192x3840","30720x3840","3840x15360"}
ROWS=(20,24,28,32,48)
SCHEDULE={
    "30720x3840":dict(zip(ROWS,(10,10,26,26,28),strict=True)),
    "3840x15360":dict(zip(ROWS,(8,8,16,16,10),strict=True)),
}

# The K166 release follows the observed stock arithmetic for one-row
# QKV. The two-row and feedforward choices retain their original order.
# Other decode widths keep the eight-row packed kernels.
TAIL={
    "8192x3840/2":["warp",32,8,256,5,2],
    "30720x3840/1":["direct",96,2,1],
    "30720x3840/2":["direct",96,2,2],
    "3840x15360/1":["direct",384,2,1],
}

def tail_check(proof):
    return proof["tactics"]==TAIL and all(proof["captured"].get(k,0)>=48 and
             proof["replay_calls"].get(k,0)==3*48 for k in TAIL)

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def profile166(cfg):
    # K166 permits the 24 combinations below and four additional QKV-only
    # tests. The latter must keep both original feedforward kernels.
    kernels=cfg["kernels"]
    query=tuple(kernels["8192x3840"])
    gate=tuple(kernels["30720x3840"])
    down=tuple(kernels["3840x15360"])
    standard=(query in (("k106q",35,128),("k139q",24,128))
              and gate in (("k106deep",31,256),("k106gate",20,256))
              and down in (("k106",2,256),("k106",12,256),("k106",13,256),
                           ("k139",9,256),("k139",16,256),("k139",23,256)))
    extra=(query in (("k106q",38,128),("k139q",19,128),("k139q",23,128),("k139q",44,128))
           and gate==("k106deep",31,256) and down==("k106",2,256))
    require((standard or extra) and set(kernels)==set(PLAN) and kernels["3840x4096"]==["k70",18,256]
            and kernels["262208x3840"]==["k77",46,64] and cfg["wide_words"]==10003415040
            and cfg["transition"]=="fold-1" and cfg["scratch_per_shape"]==
            {k:(491520 if v[0]=="k106" else 0) for k,v in kernels.items()},"Unexpected K166 kernels")

def profile(cfg):
    p=cfg["profile"]
    require(cfg["device"]==DEVICE and p in ("k84","k106q","k106trio","k139down","k139base","k139deep","k156base","k156deep","k157trio","k166") and cfg["trial"]==f"sg44-{p}-packed"
            and cfg["weights"]==16982842392 and cfg["plan"]==PLAN and set(cfg["wide_shapes"])==WIDE
            and not set(FILES).intersection(cfg["files"]),"Unexpected B200 archive profile")
    if p=="k166":profile166(cfg)
    if p in ("k106q","k106trio","k139base","k139deep"):
        require(cfg["kernels"]["8192x3840"]==["k106q",35,128],"Unexpected QKV order")
    if p.startswith(("k156","k157")):
        require(cfg["kernels"]["8192x3840"]==["k139q",24,128],"Unexpected K139Q order")
    if p=="k157trio":
        require(cfg["kernels"]["30720x3840"]==["k106deep",31,256] and
                cfg["kernels"]["3840x15360"]==["k106",2,256],"Unexpected K157trio MLP order")
    if p.startswith(("k139","k156")):
        require(cfg["kernels"]["3840x15360"]==["k139",23,256],"Unexpected down schedule")

def installation():
    import core69
    import torch as t
    from importlib.metadata import version
    require(Path.cwd().resolve()==HERE==core69.HERE,"Use the verified runtime directory")
    cfg=core69.manifest()
    profile(cfg)
    meta=json.loads((HERE/FILES[2]).read_bytes())
    require(meta["torch"]==str(t.__version__)=="2.15.0+cu132" and version("sglang")=="1.0.1" and
            meta["trial"]==cfg["trial"] and meta["hashes"]=={f:sha(HERE/f) for f in (*FILES[:2],"release.json")}
            and all((HERE/f).resolve().parent==HERE for f in FILES[:3]),"The extension or its release changed")
    return meta

def expected():
    return {f"{key}/{n}":[48,n*int(key.split("x")[0])*48,0] for key in SCHEDULE for n in ROWS}

def check_install():
    meta=installation()
    proof=json.loads(PROOF.read_bytes())
    require(proof["install"]==meta and proof["device"]==DEVICE and proof["checks"]==expected()
            and proof["weights"]==16982842392 and tail_check(proof["tail"]) and all(proof["captured"].get(k,0)>=48 for k in expected()),
            "Rebuild and verify the short-prompt extension")
    return proof

def _start(verify,*a,**kw):
    import core69
    import torch as t
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.layers.quantization import unquant as u
    if verify:installation()
    else:check_install()
    require(u._BF16_LOW_M_AUTOTUNE_MAX_M==16,"Unsupported compact GEMM boundary")
    lib=ct.CDLL(str(HERE/"_sg146.so"))
    launch=lib.launch146
    launch.argtypes=[ct.c_int]*6+[ct.c_void_p]*11
    launch.restype=ct.c_int
    from flashinfer.gemm.kernels.dense_bf16_gemm_direct import DirectTactic,run_direct_dense
    from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import WarpSplitKTactic,run_warp_splitk_dense
    tail_slots={key:i for i,key in enumerate(TAIL)}
    tail_capture=dict.fromkeys(TAIL,0)
    tail_counts=None
    def small(mat,src,label):
        nonlocal tail_counts
        choice,*args=TAIL[label]
        weight=mat.full()
        values=src.new_empty((src.shape[0],mat.m))
        if choice=="warp":
            run_warp_splitk_dense(src,weight.T,values,True,WarpSplitKTactic(*args))
        else:
            run_direct_dense(src,weight.T,values,True,DirectTactic(*args))
        if verify:
            if tail_counts is None:
                require(not t.cuda.is_current_stream_capturing(),"Missing short decode warmup")
                with t.inference_mode(False):tail_counts=t.zeros(len(TAIL),device=src.device,dtype=t.int64)
            if t.cuda.is_current_stream_capturing():tail_capture[label]+=1
            tail_counts[tail_slots[label]].add_(1)
        return values

    original=core69.Matrix.linear
    captured=dict.fromkeys(expected(),0)
    indices={key:i for i,key in enumerate(captured)}
    counts=None

    def direct(mat,src,n,mode):
        nonlocal counts
        require(mat.wide and not mat.major and not getattr(mat,"q106",False)
                and src.device==mat.bufs[0].device and src.dtype==t.bfloat16,"Unexpected D64 layout")
        parts=1 if mat.shape==core69.GATE else 7
        values=src.new_empty((n,mat.m))
        temp=t.empty((parts,n,mat.m),device=src.device,dtype=t.float32) if parts>1 else None
        packed=src.new_empty((((n+7)//8)*8,mat.n))
        status=launch(mat.m,mat.n,n,1,parts,mode,*mat.ptrs,src.data_ptr(),values.data_ptr(),
                      temp.data_ptr() if temp is not None else None,packed.data_ptr(),core69.stream())
        require(status==0,("Short prefill failed",mat.key,n,status))
        if verify:
            label=f"{mat.key}/{n}"
            if counts is None:
                require(not t.cuda.is_current_stream_capturing(),"Missing prefill warmup")
                with t.inference_mode(False):counts=t.zeros((len(indices),3),device=src.device,dtype=t.int64)
            if t.cuda.is_current_stream_capturing():captured[label]+=1
            target=u._bf16_gemm_dispatch_impl(src,mat.full(),None)
            row=counts[indices[label]]
            row[0].add_(1)
            row[1].add_(values.numel())
            row[2].add_((target.view(t.int16)!=values.view(t.int16)).sum(dtype=t.int64))
        return values

    def linear(mat,x):
        n=x.numel()//mat.n
        if mat.shape==core69.VOCAB or not n:return original(mat,x)
        tail=None
        if n<=8 and (u.get_is_capture_mode() or u.is_in_prefill_graph_scope()
                     or t.cuda.is_current_stream_capturing() or t.compiler.is_compiling()):
            tail=f"{mat.key}/{n}"
            if tail not in TAIL:return original(mat,x)
        # Ordinary eager calls can have a different reduction order. Use the
        # native SGLang dispatcher for them and for all 9-16 row activations.
        mode=SCHEDULE.get(mat.key,{}).get(n)
        if n>16 and mode is None:return original(mat,x)
        require(x.shape[-1]==mat.n and x.dtype==t.bfloat16 and x.device==mat.bufs[0].device,
                "Invalid BF16 activation")
        src=x.reshape(n,mat.n)
        if tail is not None:
            if not src.is_contiguous() or src.data_ptr()%32:src=src.contiguous().clone()
            values=small(mat,src,tail)
        elif mode is not None and src.is_contiguous() and not src.data_ptr()%8:
            values=direct(mat,src,n,mode)
        else:values=u._bf16_gemm_dispatch_impl(src,mat.full(),None)
        if mat.shape==core69.GATE:
            y=x.new_empty((n,15360))
            mat.ops.activate(n,values.data_ptr(),mat.ops.lut.data_ptr(),y.data_ptr(),core69.stream())
        else:y=values
        return y.view(*x.shape[:-1],y.shape[-1])

    if verify:
        previous=Scheduler.get_internal_state
        prefix=os.environ["SG16_PREFIX"]+"-sg146"
        @t.inference_mode()
        def state(worker,req):
            cmd=Path(prefix+".cmd")
            if cmd.exists():
                action=cmd.read_text()
                cmd.unlink()
                require(action in ("reset","report") and counts is not None,"Missing prefill capture")
                t.cuda.synchronize()
                require(tail_counts is not None,"Missing one- or two-row graph")
                if action=="reset":
                    counts.zero_()
                    tail_counts.zero_()
                tail=dict(tactics=TAIL,captured=tail_capture,
                          replay_calls=dict(zip(tail_slots,tail_counts.cpu().tolist(),strict=True)))
                result=dict(device=t.cuda.get_device_name(),captured=captured,tail=tail,
                            checks=dict(zip(indices,counts.cpu().tolist(),strict=True)))
                Path(prefix+".json").write_text(json.dumps(result))
            return previous(worker,req)
        Scheduler.get_internal_state=state
    core69.Matrix.linear=linear
    return core69.scheduler(*a,**kw)

def scheduler(*a,**kw):return _start(False,*a,**kw)

def _verify_scheduler(*a,**kw):return _start(True,*a,**kw)

def verify():
    import run69
    meta=installation()
    run69.scheduler=_verify_scheduler
    with run69.Engine() as engine:
        def ask(action):
            prefix=engine.name+"-sg146"
            Path(prefix+".cmd").write_text(action)
            engine.engine.get_server_info()
            return json.loads(Path(prefix+".json").read_bytes())
        require(engine.proof["readback"]==engine.proof["weights"]==engine.proof["verified"]==16982842392,
                "Archive readback failed")
        ask("reset")
        for n in ROWS:
            prompt=[2]+[512+((i*7919+n*31)%230000) for i in range(1,n)]
            engine.generate([prompt],n=1,fixed=True)
        # Each 64-token prompt avoids direct prefill. With four output tokens
        # each test runs exactly three decode steps in the requested graph.
        batch=[[2]+[512+((i*353+j*73)%230000) for i in range(1,64)] for j in (1,2)]
        engine.generate(batch[:1],n=4,fixed=True)
        engine.generate(batch,n=4,fixed=True)
        result=ask("report")
        require(result["device"]==DEVICE and tail_check(result["tail"]) and result["checks"]==expected() and
                all(result["captured"].get(k,0)>=48 for k in expected()),("Short prefill mismatch",result))
        result.update(install=meta,weights=engine.proof["weights"])
    PROOF.write_text(json.dumps(result,indent=1))
    check_install()
    print("SG146 verified",sum(v[1] for v in expected().values()),"BF16 words",flush=True)

def install(runtime,replace=False):
    import torch as t
    dst=runtime.resolve(strict=True)
    cfg=json.loads((dst/"release.json").read_bytes())
    profile(cfg)
    require(dst!=HERE and (HERE/"sg146.cu").is_file(),"Keep the extension sources outside the runtime")
    require(t.cuda.device_count()==1 and t.cuda.get_device_name()==DEVICE and
            str(t.__version__)=="2.15.0+cu132","Use one B200 and the pinned SGLang environment")
    require(all(not (dst/f).is_symlink() and (replace or not (dst/f).exists()) for f in FILES),
            "The extension exists. Stop all workers and use --replace to rebuild it")
    with tempfile.TemporaryDirectory(dir=dst) as work:
        tmp=Path(work)
        opts=["nvcc","-O3","-std=c++17","-arch=native","--split-compile=5","-Xcompiler","-fPIC","-shared"]
        subprocess.run([*opts,str(HERE/"sg146.cu"),"-o",str(tmp/FILES[1])],check=True)
        shutil.copyfile(HERE/"sg146.py",tmp/FILES[0])
        meta=dict(torch=str(t.__version__),source=sha(HERE/"sg146.cu"),compiler=opts,
                  trial=cfg["trial"],hashes={f:sha(tmp/f) for f in FILES[:2]})
        meta["hashes"]["release.json"]=sha(dst/"release.json")
        (tmp/FILES[2]).write_text(json.dumps(meta,indent=1))
        (dst/FILES[3]).unlink(missing_ok=True)
        for name in FILES[:3]:(tmp/name).replace(dst/name)
    subprocess.run([sys.executable,"-B","-c","import sg146; sg146.verify()"],cwd=dst,check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["install"])
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--replace",action="store_true")
    a=p.parse_args()
    install(a.runtime,a.replace)
