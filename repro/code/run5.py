import json,os,random,time,numpy as np
import run as R
from llama_cpp import Llama
from llama_cpp.llama_speculative import LlamaPromptLookupDecoding, LlamaDraftModel
used=set(random.Random(20261205).sample(range(1319),100)[:60])
ids=[i for i in random.Random(20261207).sample(range(1319),60) if i not in used][:15]
class Draft(LlamaDraftModel):
    def __init__(s,k=4):
        s.d=Llama(model_path="/tmp/models/q05.gguf",n_ctx=1024,n_threads=1,verbose=False);s.k=k
    def __call__(s,input_ids,**kw):
        out=[]
        for t in s.d.generate(list(map(int,input_ids)),top_k=1,temp=0.0):
            out.append(t)
            if len(out)>=s.k: break
        return np.array(out,dtype=np.intc)
arms={"A":None,"B":lambda:LlamaPromptLookupDecoding(num_pred_tokens=10),"C":lambda:Draft(4)}
llms={a:Llama(model_path="/tmp/models/q15.gguf",n_ctx=1024,n_threads=1,verbose=False,draft_model=(f() if f else None)) for a,f in arms.items()}
out="/downloads/aptlx3/data/exp5.jsonl"
done=set()
if os.path.exists(out): done={(json.loads(l)["a"],json.loads(l)["i"]) for l in open(out)}
for i in ids:
    r=R.row("test",i);g=r["answer"].split("####")[-1].strip().replace(",","")
    for a in "ABC":
        if (a,i) in done: continue
        llm=llms[a];llm.reset()
        t=time.time()
        o=llm.create_chat_completion(messages=[{"role":"user","content":r["question"]+R.PROMPT}],max_tokens=300,temperature=0)
        sec=time.time()-t;txt=o["choices"][0]["message"]["content"]
        open(out,"a").write(json.dumps(dict(a=a,i=i,sec=sec,toks=o["usage"]["completion_tokens"],ok=R.eq(R.extract(txt),g),txt=txt))+"\n")
open("/downloads/aptlx3/data/EXP5DONE","w").write("ok")
