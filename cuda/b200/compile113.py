"""Compile K139 and check selected kernels, including the two reductions."""
from collections import Counter
from pathlib import Path
import hashlib,json,re,subprocess,tempfile,shutil
KERNELS={'qkv': ('k139q', '8192x3840', 24, [7, 1, 1, 1, 4, 1, 0]), 'out': ('k70', '3840x4096', 18, [3840, 4096, 256, 4, 5, 0, 1, 4]), 'gate': ('k106deep', '30720x3840', 31, [5, 1, 1, 1, 7, 1]), 'down': ('k139', '3840x15360', 9, [3840, 15360, 256, 4, 8, 1, 1, 2, 0, 0, 0, 0]), 'head': ('k77', '262208x3840', 46, [64, 2, 3, 1, 0, 8])}

def check(ok,msg):
    if not ok:raise ValueError(msg)

def read(p):return json.loads(Path(p).read_text())

def write(p,obj):Path(p).write_text(json.dumps(obj,indent=1)+"\n")

def sha(b):return hashlib.sha256(b).hexdigest()

def filehash(p):return sha(Path(p).read_bytes())

def key(lib,name):
    if not name.startswith("_ZN"+str(len(lib))+lib):return None
    args=list(map(int,re.findall(r"L[ib](\d+)E",name)))
    if "6reduceI" in name:
        
        if KERNELS["qkv"][0]==lib=="k80" and args==[8192]:return "qkv.reduce"
        return None
    if "7projectI" in name:
        return next((k for k,(l,_,_,a) in KERNELS.items() if lib==l and a==args),None)

def resources(lib,data):
    out={};k=None
    for line in data.splitlines():
        m=re.match(r"\s*Function\s*:?\s*(_ZN\w+)",line)
        if m:k=key(lib,m[1])
        if k:
            for name,num in re.findall(r"\b(REG|STACK|LOCAL|SHARED):\s*(\d+)",line):
                out.setdefault(k,{})[name.lower()]=int(num)
    return out

def parse(lib,data,attrs):
    module=hashlib.sha256()
    parts={}
    obj=None
    for line in data.splitlines(keepends=True):
        if re.search(r"(^\s+Function : |/\*.*\*/.*;)",line):module.update(line.encode())
        m=re.match(r"\s*Function\s*:\s*(\S+)",line)
        if m:
            k=key(lib,m[1])
            obj=None
            if k:
                check(k not in parts,("Multiple architectures or duplicate symbol",k))
                obj=parts[k]=dict(sass=[],binary=[],ops=[])
        elif obj is not None:
            m=re.match(r"\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*;",line)
            if m:
                instr=" ".join(m[1].split())
                obj["sass"].append(instr)
                obj["ops"].append(instr.split()[int(instr.startswith("@"))])
            for w in re.findall(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/",line):
                obj["binary"].append(w)
    expected={k for k,(l,_,_,_) in KERNELS.items() if l==lib}
    
    if KERNELS["qkv"][0]==lib=="k80":expected.add("qkv.reduce")
    check(parts.keys()==expected,("Missing active kernels",lib,parts.keys(),expected))
    out={}
    for k,p in parts.items():
        n=len(p["sass"])
        check(n>0 and len(p["binary"]) in (n,2*n),("Cannot extract machine words",k,n,len(p["binary"])))
        ops=Counter(q.split(".")[0] for q in p["ops"])
        counts={x:ops[x] for x in ("HMMA","LDG","LDL","STL","PRMT","IDP","SHF","NOP","BRA")}
        out[k]=dict(sass=sha("\n".join(p["sass"]).encode()),machine=sha("".join(p["binary"]).encode()),
                    opcode_order=sha("\n".join(p["ops"]).encode()),words_per_instruction=len(p["binary"])//n,
                    resources=attrs.get(k,{}),static_instructions=n,counts=counts)
    return module.hexdigest(),out

def probe(lib,file):
    def run(flag):
        p=subprocess.run(["cuobjdump",flag,str(file)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        check(p.returncode==0,("cuobjdump failed",flag,file,p.stderr[-350:]))
        return p.stdout
    attrs=resources(lib,run("--dump-resource-usage"))
    signature,active=parse(lib,run("-sass"),attrs)
    return dict(sha=filehash(file),bytes=file.stat().st_size,module110=signature,active=active)

def flags(lib,method):
    opts=["nvcc","-O3","-std=c++17","-arch=native"]
    if method=="split":opts+=["--split-compile="+str(5 if lib=="k80" else 4)]
    else:opts+=["--threads=1","--split-compile=1"]
    if method in ("active","fixed"):opts+=["--frandom-seed=113"+lib[1:]]
    return opts+["-Xcompiler","-fPIC","-Xptxas=-v","-shared"]

def main():
    import torch
    check(torch.cuda.device_count()==1 and torch.cuda.get_device_name()=="NVIDIA B200","Use one B200")
    cfg=read("compiler113.json")
    info=dict(nvcc=subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-2:],libraries={})
    for row in Path("compile.tsv").read_text().splitlines():
        name,file=row.split()
        spec=cfg["libraries"].get(name)
        method=spec["method"] if spec is not None else "split"
        target=Path("_"+name+".so")
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            cwd=Path(tmp)
            for p in Path("cuda").iterdir():
                if p.is_file():shutil.copyfile(p,cwd/p.name)
            if spec is not None:check(filehash(cwd/file)==spec["source"],"Changed CUDA source")
            attempts=[]
            for i in range(9 if method=="matched" else 1):
                if method=="matched":
                    opts=spec["flags"] if i<8 else flags(name,"active")
                    if i<8 and name.startswith(("k106","k139")):
                        depth=(5,3,4,5,2,3,5,8)[i]
                        opts=[f"--split-compile={depth}" if s.startswith("--split-compile=") else s for s in opts]
                else:opts=flags(name,method)
                cmd=opts+[file,"-o",target.name+".tmp"]
                rc=subprocess.run(cmd,cwd=cwd,capture_output=True,text=True)
                check(rc.returncode==0,("Compilation failed",name,rc.stderr[-2200:]))
                built=cwd/cmd[-1]
                report={"method":method,"sha":filehash(built)}
                if spec is None:break
                active=probe(name,built)["active"]
                got={k:v["machine"] for k,v in active.items()}
                match=got==spec["reference"]
                attempts.append(dict(index=i,active=got,flags=opts))
                report.update(active=got,matched=match,attempts=attempts,
                              original_matches=[k for k,v in got.items() if spec["original"][k]==v])
                print("Active kernels",name,"match the reference",match,"method",method,"attempt",i+1,flush=True)
                if match:break
            built.replace(target)
            info["libraries"][name]=report
        write("compilation113.json",info)
    ok=all(info["libraries"][k]["matched"] for k in cfg["libraries"])
    print("K113_REFERENCE_MATCH",ok,flush=True)
    if not ok:print("Machine code differs. Verify scores and measure performance again.",flush=True)


if __name__=="__main__":main()
