"""Run a local verified Gemma D64 release. Use one worker per process."""
import argparse
import json,os,time
from pathlib import Path
from core69 import HERE,MODEL,manifest,require,scheduler


def encode(tok,text):
    require(isinstance(text,str) and text.strip(),"Need a text prompt")
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    turn=tok.token_to_id("<start_of_turn>")
    return [tok.token_to_id("<bos>"),turn]+ids("user\n"+text.strip())+[
           tok.token_to_id("<end_of_turn>")]+ids("\n")+[turn]+ids("model\n")


class Engine:
    def __init__(self,context=256):
        from sglang.srt.entrypoints.engine import Engine as SGLang
        require(Path.cwd().resolve()==HERE and 128<=context<=4352,"Start in the verified directory")
        self.ctx=context
        self.name="worker69-"+str(os.getpid())
        self.profile=manifest()
        os.environ.update(SG16_RMS="native-order",SG16_PREFIX=str(HERE/self.name))
        SGLang.run_scheduler_process_func=staticmethod(scheduler)
        self.engine=SGLang(model_path=str(MODEL),dtype="bfloat16",skip_tokenizer_init=True,
                context_length=context,max_running_requests=8,disable_radix_cache=True,
                max_total_tokens=4096 if context<=256 else 40960,cuda_graph_max_bs_decode=8,random_seed=129)
        self.proof=json.loads((HERE/(self.name+"-load.json")).read_text())

    def __enter__(self):return self
    def __exit__(self,*args):self.engine.shutdown()
    def generate(self,batch,n=64,fixed=False):
        require(0<n<self.ctx and 1<=len(batch)<=8 and all(0<len(row)<=self.ctx-n
             and all(type(v) is int and 0<=v<262208 for v in row) for row in batch),"Invalid token or context overflow")
        got=self.engine.generate(input_ids=[row.copy() for row in batch],
                       sampling_params=dict(temperature=0.0,max_new_tokens=n,ignore_eos=fixed))
        if isinstance(got,dict):got=[got]
        output=[list(row["output_ids"]) for row in got]
        require(len(output)==len(batch) and (not fixed or all(len(row)==n for row in output)),"Missing tokens")
        return output


def main():
    from tokenizers import Tokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--context",type=int,default=256)
    p.add_argument("--prompt",action="append",required=True)
    a=p.parse_args()
    tok=Tokenizer.from_file(str(HERE/"tokenizer.json"))
    with Engine(a.context) as engine:
        queries=[encode(tok,s) for s in a.prompt]
        for row in engine.generate(queries,a.tokens):
            print(tok.decode(row,skip_special_tokens=True),flush=True)

if __name__=="__main__":main()
