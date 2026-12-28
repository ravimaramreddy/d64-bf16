"""Build the deployment manifest and compare a clean worker against the dense reference."""
from pathlib import Path
import hashlib,json,sys,os,shutil

def check(ok,why):
    if not ok:raise ValueError(why)
def digest(f):
    with Path(f).open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()
def signature(z):return hashlib.sha256(json.dumps(z,separators=(",",":")).encode()).hexdigest()
def read(n):return json.loads(Path(n+".json").read_bytes())

def source():
    index=read("sources86")
    for path,sha in index.items():
        check(Path(path).resolve().is_relative_to(Path.cwd()) and digest(path)==sha,path)
    print("Verified",len(index),"source files",flush=True)

def link():
    import torch
    import importlib.metadata as md
    cfg=read("profile86")
    oracle=read("oracle86")
    archive=Path("runtime/d64-archive")
    device=torch.cuda.get_device_name()
    check(device==cfg["device"] and torch.cuda.device_count()==1,("Expected one",cfg["device"],"found",device))
    check(all(md.version(k)==v for k,v in cfg["versions"].items()),"Package versions changed")
    pack=read("pack72-write")
    check(pack["output_written"] and pack["device"]==device and not pack["roundtrip_errors"]
          and pack["all_words"]==11766034176 and pack["bytes"]==cfg["weights"]==16982842392
          and pack["index_sha256"]==oracle["index"]==digest(archive/"index.json")
          and digest(archive/"config.json")==oracle["config"]
          and digest("source/tokenizer.json")==oracle["tokenizer"],"Source model or archive differs")
    dst=archive.parent
    cfg["files"]={}
    for p in sorted(Path("runtime-src").glob("*.py")):shutil.copyfile(p,dst/p.name)
    for line in Path("compile.tsv").read_text().splitlines():
        lib=line.split()[0]
        if lib!="pack72":
            lib="_"+lib+".so"
            shutil.copyfile(lib,dst/lib)
    shutil.copyfile("source/tokenizer.json",dst/"tokenizer.json")
    for name in [*dst.glob("*.py"),*dst.glob("*.so"),*archive.glob("*.json"),dst/"tokenizer.json"]:
        cfg["files"][str(name.relative_to(dst))]=digest(name)
    (dst/"release.json").write_text(json.dumps(cfg,indent=2)+"\n")
    print("RUNTIME86",cfg["trial"],pack["bytes"],flush=True)

def prepare():
    dst=Path("test86")
    (dst/"d64-archive").mkdir(exist_ok=True,parents=True)
    for p in ("cases11.py","verify69.py","prompts8.json","spec.json","examples69.json"):
        shutil.copyfile(p,dst/p)
    for n in ("release.json",*read("runtime/release")["files"]):
        shutil.copyfile(Path("runtime")/n,dst/n)
    src=Path("runtime/d64-archive/weights.d64")
    dest=dst/"d64-archive/weights.d64"
    if not dest.exists():os.link(src,dest)
    check(src.samefile(dest),"Archive changed")

def verify(suffix):
    oracle=read("oracle86")
    d=read("test86/bench69"+suffix)
    pack=read("pack72-write")
    s=d["details"]["load"]
    check(s["weights"]==s["readback"]==s["verified"]==pack["bytes"] and s["lookup"]==262144,
          "Not all bytes reached the GPU")
    check(len(d["rows"])==8 and all(signature([r["tokens"][r["ids"].index(i)] for i in range(8)])==oracle["answers"]
            for r in d["rows"]) and d["hashes"]==oracle["scores"] and signature(d["captured"])==oracle["answers"]
            and signature(d["examples"])==oracle["examples"],"The SGLang reference differs")
    d.update(stock_score_matches=8,example_matches=[[True]*n for n in (8,4,1)],
             conversion=pack,kit_sha256=digest("sources86.json"))
    Path("bench86"+suffix+".json").write_text(json.dumps(d))
    print("VERIFIED86",d["details"]["release"]["trial"],8256/sum(r["full"] for r in d["rows"]),flush=True)

if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="sources":source()
    elif mode=="link":link()
    elif mode=="prepare":prepare()
    elif mode in ("verify","confirm"):verify("-confirm" if mode=="confirm" else "")
    else:raise ValueError(mode)
