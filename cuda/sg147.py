"""Optional direct BF16 prompt projections for verified H100 Gemma runtimes.

Run sg147.py install --runtime PATH with the same Python interpreter as
SGLang. The installer adds new files only. It validates all 40 selected
direct projections against SGLang on the loaded model. The installed
scheduler never runs the comparison kernels.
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
DEVICE="NVIDIA H100 80GB HBM3"
FILES=("sg147.py","_sg147.so","sg147-install.json","sg147-check.json")
PROOF=HERE/FILES[3]
PLAN={'8192x3840': [276, 6, 192], '3840x4096': [268, 16, 512], '30720x3840': [277, 2, 64], '3840x15360': [268, 16, 512], '262208x3840': [267, 1, 64]}
KERNELS={'8192x3840': ['k43', None, 0], '3840x4096': ['k43', None, 6], '30720x3840': ['k43', None, 0], '3840x15360': ['k43', None, 7], '262208x3840': ['k43', None, 0]}
ROWS=(12, 16, 20, 24, 28, 32, 48, 64, 80, 96)
# Each row count selects a kernel, a split count and an activation packing flag.
SCHEDULE={
    "30720x3840":dict(zip(ROWS,((4, 1, 0), (4, 1, 0), (9, 1, 1), (9, 1, 1), (11, 1, 1), (11, 1, 1), (15, 1, 1), (16, 1, 1), (15, 1, 1), (15, 1, 1)),strict=True)),
    "3840x15360":dict(zip(ROWS,((9, 2, 1), (9, 2, 1), (9, 2, 1), (12, 2, 1), (12, 2, 1), (12, 2, 1), (9, 2, 1), (12, 3, 1), (12, 2, 1), (11, 2, 1)),strict=True)),
    "8192x3840":dict(zip(ROWS,((2, 1, 1), (2, 1, 1), (9, 1, 1), (9, 1, 1), (2, 1, 1), (2, 1, 1), (9, 1, 1), (12, 1, 1), (13, 1, 1), (13, 1, 1)),strict=True)),
    "3840x4096":dict(zip(ROWS,((2, 3, 1), (2, 3, 1), (1, 1, 1), (2, 1, 1), (2, 1, 1), (2, 1, 1), (9, 1, 1), (11, 1, 1), (9, 1, 1), (9, 1, 1)),strict=True)),
}

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def profile(cfg):
    require(cfg["device"]==DEVICE and cfg["trial"]=="k43sg-native-order-packed"
            and cfg["weights"]==16982842392 and cfg["plan"]==PLAN and cfg["kernels"]==KERNELS
            and not cfg.get("wide_shapes") and not set(FILES).intersection(cfg["files"]),
            "Unexpected H100 archive profile")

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
            and proof["weights"]==16982842392 and all(proof["captured"].get(k,0)>=48 for k in expected()),
            "Rebuild and verify the short-prompt extension")
    return proof

def _start(verify,*a,**kw):
    import core69
    import torch as t
    from sglang.srt.managers.scheduler import Scheduler
    if verify:installation()
    else:check_install()
    lib=ct.CDLL(str(HERE/"_sg147.so"))
    launch=lib.launch147
    launch.argtypes=[ct.c_int]*6+[ct.c_void_p]*11
    launch.restype=ct.c_int
    original=core69.Matrix.linear
    captured=dict.fromkeys(expected(),0)
    indices={key:i for i,key in enumerate(captured)}
    counts=None

    def direct(mat,src,n,mode):
        nonlocal counts
        mode,parts,pack=mode
        require(mat.major==int(mat.m in (8192,30720)) and mat.split==PLAN[mat.key][1]
                and not getattr(mat,"q106",False) and not getattr(mat,"wide",False)
                and src.device==mat.bufs[0].device and src.dtype==t.bfloat16,"Unexpected D64 layout")
        values=src.new_empty((n,mat.m))
        temp=t.empty((parts,n,mat.m),device=src.device,dtype=t.float32) if parts>1 else None
        packed=src.new_empty((((n+7)//8)*8,mat.n)) if pack else None
        status=launch(mat.m,mat.n,n,0,parts,mode,*mat.ptrs,src.data_ptr(),values.data_ptr(),
                      temp.data_ptr() if temp is not None else None,
                      packed.data_ptr() if packed is not None else None,core69.stream())
        require(status==0,("Short prefill failed",mat.key,n,status))
        if verify:
            label=f"{mat.key}/{n}"
            if counts is None:
                require(not t.cuda.is_current_stream_capturing(),"Missing prefill warmup")
                with t.inference_mode(False):counts=t.zeros((len(indices),3),device=src.device,dtype=t.int64)
            if t.cuda.is_current_stream_capturing():captured[label]+=1
            target=t.nn.functional.linear(src,mat.full())
            row=counts[indices[label]]
            row[0].add_(1)
            row[1].add_(values.numel())
            row[2].add_((target.view(t.int16)!=values.view(t.int16)).sum(dtype=t.int64))
        return values

    def linear(mat,x):
        n=x.numel()//mat.n
        mode=SCHEDULE.get(mat.key,{}).get(n)
        if mode is None:return original(mat,x)
        require(x.shape[-1]==mat.n and x.dtype==t.bfloat16 and x.device==mat.bufs[0].device,
                "Invalid BF16 activation")
        src=x.reshape(n,mat.n)
        if not src.is_contiguous() or src.data_ptr()%8:return original(mat,x)
        values=direct(mat,src,n,mode)
        if mat.shape==core69.GATE:
            y=x.new_empty((n,15360))
            mat.ops.activate(n,values.data_ptr(),mat.ops.lut.data_ptr(),y.data_ptr(),core69.stream())
        else:y=values
        return y.view(*x.shape[:-1],y.shape[-1])

    if verify:
        previous=Scheduler.get_internal_state
        prefix=os.environ["SG16_PREFIX"]+"-sg147"
        @t.inference_mode()
        def state(worker,req):
            cmd=Path(prefix+".cmd")
            if cmd.exists():
                action=cmd.read_text()
                cmd.unlink()
                require(action in ("reset","report") and counts is not None,"Missing prefill capture")
                t.cuda.synchronize()
                if action=="reset":counts.zero_()
                result=dict(device=t.cuda.get_device_name(),captured=captured,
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
            prefix=engine.name+"-sg147"
            Path(prefix+".cmd").write_text(action)
            engine.engine.get_server_info()
            return json.loads(Path(prefix+".json").read_bytes())
        require(engine.proof["readback"]==engine.proof["weights"]==engine.proof["verified"]==16982842392,
                "Archive readback failed")
        ask("reset")
        for n in ROWS:
            prompt=[2]+[512+((i*7919+n*31)%230000) for i in range(1,n)]
            engine.generate([prompt],n=1,fixed=True)
        result=ask("report")
        require(result["device"]==DEVICE and result["checks"]==expected() and
                all(result["captured"].get(k,0)>=48 for k in expected()),("Short prefill mismatch",result))
        result.update(install=meta,weights=engine.proof["weights"])
    PROOF.write_text(json.dumps(result,indent=1))
    check_install()
    print("SG147 verified",sum(v[1] for v in expected().values()),"BF16 words",flush=True)

def install(runtime,replace=False):
    import torch as t
    dst=runtime.resolve(strict=True)
    cfg=json.loads((dst/"release.json").read_bytes())
    profile(cfg)
    require(dst!=HERE and (HERE/"sg147.cu").is_file(),"Keep the extension sources outside the runtime")
    require(t.cuda.device_count()==1 and t.cuda.get_device_name()==DEVICE and
            str(t.__version__)=="2.15.0+cu132","Use one H100 and the pinned SGLang environment")
    require(all(not (dst/f).is_symlink() and (replace or not (dst/f).exists()) for f in FILES),
            "The extension exists. Stop all workers and use --replace to rebuild it")
    with tempfile.TemporaryDirectory(dir=dst) as work:
        tmp=Path(work)
        opts=["nvcc","-O3","-std=c++17","-arch=native","--split-compile=5","-Xcompiler","-fPIC","-shared"]
        subprocess.run([*opts,str(HERE/"sg147.cu"),"-o",str(tmp/FILES[1])],check=True)
        shutil.copyfile(HERE/"sg147.py",tmp/FILES[0])
        meta=dict(torch=str(t.__version__),source=sha(HERE/"sg147.cu"),compiler=opts,
                  trial=cfg["trial"],hashes={f:sha(tmp/f) for f in FILES[:2]})
        meta["hashes"]["release.json"]=sha(dst/"release.json")
        (tmp/FILES[2]).write_text(json.dumps(meta,indent=1))
        (dst/FILES[3]).unlink(missing_ok=True)
        for name in FILES[:3]:(tmp/name).replace(dst/name)
    subprocess.run([sys.executable,"-B","-c","import sg147; sg147.verify()"],cwd=dst,check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["install"])
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--replace",action="store_true")
    a=p.parse_args()
    install(a.runtime,a.replace)
