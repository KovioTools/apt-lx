import json,os,random
import run as R
from llama_cpp import Llama
used=set(random.Random(20261205).sample(range(1319),100)[:60])
used2=set(random.Random(20261206).sample([i for i in range(1319) if i not in used],100))
pool=[i for i in range(1319) if i not in used and i not in used2]
ids=random.Random(20261209).sample(pool,100)
out="/downloads/aptlx3/data/exp10_cot.jsonl"
done=set()
if os.path.exists(out): done={json.loads(l)["i"] for l in open(out)}
llm=Llama(model_path="/tmp/models/q15.gguf",n_ctx=1024,n_threads=1,verbose=False)
for i in ids:
    if i in done: continue
    r=R.row("test",i);g=r["answer"].split("####")[-1].strip().replace(",","")
    o=llm.create_chat_completion(messages=[{"role":"user","content":r["question"]+R.PROMPT}],max_tokens=500,temperature=0)
    a=R.extract(o["choices"][0]["message"]["content"])
    open(out,"a").write(json.dumps(dict(i=i,ok=R.eq(a,g),toks=o["usage"]["completion_tokens"]))+"\n")
open("/downloads/aptlx3/data/EXP10COTDONE","w").write("ok")
