"""Isolated public-engine timing. The test adds only the instrumented score call."""
import os,json,sys,time,hashlib
from pathlib import Path
import torch as t
import core69,run69
from core69 import require

def write(name,obj):
    Path(name+".json").write_text(json.dumps(obj,indent=1))

def read(name):
    return json.loads(Path(name+".json").read_text())


def scheduler(*args,**kwargs):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers import tp_worker
    base=Scheduler.get_internal_state
    original=tp_worker.capture_pre_sample_logits
    prompts=read("prompts8")
    mapping={tuple(x):i for i,x in enumerate(prompts)}
    traces=[[] for _ in range(8)]
    def record(batch,forward_batch,logits_output):
        original(batch,forward_batch,logits_output)
        if batch is None or not batch.reqs or forward_batch.is_prefill_only:return
        scores=logits_output.next_token_logits.detach().clone()
        require(scores.shape==(8,262208) and scores.dtype==t.float32,"Score tensor changed")
        for req,row in zip(batch.reqs,scores,strict=True):
            traces[mapping[tuple(req.origin_input_ids)]].append(row)
    @t.inference_mode()
    def request(worker,req):
        path=Path("action69")
        if path.exists():
            command=path.read_text()
            path.unlink()
            t.cuda.synchronize()
            if command=="begin":
                tp_worker.capture_pre_sample_logits=record
            elif command=="end":
                tp_worker.capture_pre_sample_logits=original
                hashes=[]
                for series in traces:
                    require(len(series)==129,"Incomplete score capture")
                    data=t.stack(series)
                    require(bool(t.isfinite(data).all()),"Nonfinite scores")
                    hashes.append(hashlib.sha256(data.view(t.uint8).cpu().numpy()).hexdigest())
                write("record69",hashes)
            elif command=="reset":
                t.cuda.reset_peak_memory_stats()
            elif command=="memory":
                write("memory69",dict(core69.memory(),peak_allocated=t.cuda.max_memory_allocated(),
                                      peak_reserved=t.cuda.max_memory_reserved()))
            else:raise ValueError(command)
        return base(worker,req)
    Scheduler.get_internal_state=request
    return core69.scheduler(*args,**kwargs)


def main():
    import cases11,verify69
    from tokenizers import Tokenizer
    name="bench69"+("-confirm" if "--confirm" in sys.argv else "")
    if "--confirm" in sys.argv:
        prev=cases11.cases
        cases11.cases=lambda b:[[(i+1)%8 for i in row] for row in prev(b)]
    run69.scheduler=verify69.scheduler
    start=time.perf_counter()
    with run69.Engine() as e:
        def command(action):
            path=Path("action69")
            path.write_text(action)
            e.engine.get_server_info()
            require(not path.exists(),"Probe not acknowledged")
        details=dict(startup_seconds=time.perf_counter()-start,weights=e.proof["weights"],load=e.proof,
                     release=e.profile,mode="packed")
        def call(ids,n):return e.generate(ids,n,fixed=True)
        command("reset")
        doc=cases11.run_test(name,[8],call,details)
        command("memory")
        doc["worker"]=read("memory69")
        command("begin")
        doc["captured"]=call(read("prompts8"),129)
        command("end")
        doc["hashes"]=read("record69")
        tok=Tokenizer.from_file("tokenizer.json")
        samples=read("examples69")
        doc["examples"]=[e.generate([run69.encode(tok,x) for x in samples[:n]],48) for n in (8,4,1)]
        write(name,doc)
        print("RUNTIME69_DONE",name,flush=True)

if __name__=="__main__":main()

