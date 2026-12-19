import json,os,random,sys
sys.argv=["x"]
import run as R
from llama_cpp import Llama
ids=random.Random(20261205).sample(range(1319),100)[30:60]
P={"std":R.PROMPT,"brief":"\nSolve briefly: write only the key calculations, no explanation. End with 'Answer: <number>'."}
out="/downloads/aptlx3/data/exp3.jsonl"
done=set()
if os.path.exists(out): done={(json.loads(l)["p"],json.loads(l)["i"]) for l in open(out)}
llm=Llama(model_path="/tmp/models/q15.gguf",n_ctx=768,n_threads=1,verbose=False)
import time
for i in ids:
    r=R.row("test",i);g=r["answer"].split("####")[-1].strip().replace(",","")
    for p in ("std","brief"):
        if (p,i) in done: continue
        t=time.time()
        o=llm.create_chat_completion(messages=[{"role":"user","content":r["question"]+P[p]}],max_tokens=300,temperature=0)
        a=R.extract(o["choices"][0]["message"]["content"])
        open(out,"a").write(json.dumps(dict(p=p,i=i,ok=R.eq(a,g),toks=o["usage"]["completion_tokens"],sec=round(time.time()-t,1)))+"\n")
open("/downloads/aptlx3/data/EXP3DONE","w").write("ok")
