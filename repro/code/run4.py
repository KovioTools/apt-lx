import json,os,random,time
import run as R
from llama_cpp import Llama
used=set(random.Random(20261205).sample(range(1319),100)[:60])
pool=[i for i in range(1319) if i not in used]
ids=random.Random(20261206).sample(pool,100)
P={"std":R.PROMPT,"brief":"\nSolve briefly: write only the key calculations, no explanation. End with 'Answer: <number>'."}
out="/downloads/aptlx3/data/exp4.jsonl"
done=set()
if os.path.exists(out): done={(json.loads(l)["p"],json.loads(l)["i"]) for l in open(out)}
llm=Llama(model_path="/tmp/models/q15.gguf",n_ctx=1024,n_threads=1,verbose=False)
for i in ids:
    r=R.row("test",i);g=r["answer"].split("####")[-1].strip().replace(",","")
    for p in ("brief","std"):
        if (p,i) in done: continue
        o=llm.create_chat_completion(messages=[{"role":"user","content":r["question"]+P[p]}],max_tokens=500,temperature=0)
        a=R.extract(o["choices"][0]["message"]["content"])
        open(out,"a").write(json.dumps(dict(p=p,i=i,ok=R.eq(a,g),toks=o["usage"]["completion_tokens"]))+"\n")
open("/downloads/aptlx3/data/EXP4DONE","w").write("ok")
