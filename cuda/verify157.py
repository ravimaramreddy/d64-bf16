"""Re-run the eight-request acceptance test with the installed prompt kernels."""
from pathlib import Path
import hashlib,importlib,json,os,sys
import core69,run69,verify69

original=verify69.scheduler

def scheduler(*args,**kwargs):
    native=core69.scheduler
    additional=importlib.import_module("sg"+os.environ["CHECK157"])
    def selected(*a,**kw):
        core69.scheduler=native
        return additional.scheduler(*a,**kw)
    core69.scheduler=selected
    return original(*args,**kwargs)

def main():
    import verify157
    number=os.environ["CHECK157"]
    addon=importlib.import_module("sg"+number)
    proof=addon.check_install()
    tag=os.environ["TAG157"]
    assert core69.manifest()["trial"]==("k43sg-native-order-packed" if tag=="k43sg" else "sg44-"+tag+"-packed")
    repeat="-confirm" if "--confirm" in sys.argv else ""
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    signature=lambda x:hashlib.sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()
    verify69.scheduler=verify157.scheduler
    try:verify69.main()
    finally:verify69.scheduler=original
    doc=verify69.read("bench69"+repeat)
    oracle=verify69.read("../oracle86")
    assert doc["hashes"]==oracle["scores"] and signature(doc["captured"])==oracle["answers"]
    assert all(signature([r["tokens"][r["ids"].index(j)] for j in range(8)])==oracle["answers"]
               for r in doc["rows"]) and len(doc["rows"])==8
    doc.update(extension=proof,stock_score_matches=8,kit_sha256=digest("../sources86.json"),
               example_match=signature(doc["examples"])==oracle["examples"])
    verify69.write("bench157-"+tag+repeat,doc)
    print("VERIFIED157",tag,repeat,8256/sum(r["full"] for r in doc["rows"]),doc["example_match"])
if __name__=="__main__":main()
