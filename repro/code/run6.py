import json,os,random,time,collections
import run as R
from llama_cpp import Llama
used=set(random.Random(20261205).sample(range(1319),100)[:60])
ids=[i for i in random.Random(20261208).sample(range(1319),120) if i not in used][:50]
out="/downloads/aptlx3/data/exp6.jsonl"
done=set()
if os.path.exists(out): done={json.loads(l)["i"] for l in open(out)}
def ask(llm,q,temp,seed=None):
    t=time.time()
    kw=dict(seed=seed) if seed is not None else {}
    o=llm.create_chat_completion(messages=[{"role":"user","content":q+R.PROMPT}],max_tokens=300,temperature=temp,**kw)
    return R.extract(o["choices"][0]["message"]["content"]),o["usage"]["completion_tokens"],time.time()-t
small=Llama(model_path="/tmp/models/q05.gguf",n_ctx=1024,n_threads=1,verbose=False)
for i in ids:
    if i in done: continue
    r=R.row("test",i);g=r["answer"].split("####")[-1].strip().replace(",","")
    d=dict(i=i)
    a,n,s=ask(small,r["question"],0.0);d["g05"]=R.eq(a,g);d["g05_s"]=s
    votes=[];st=0;nt=0
    for k in range(3):
        a,n,s=ask(small,r["question"],0.7,seed=100+k);votes.append(a);st+=s;nt+=n
    c=collections.Counter(v for v in votes if v is not None)
    maj=c.most_common(1)[0][0] if c else None
    d["vote"]=R.eq(maj,g);d["vote_s"]=st;d["vote_toks"]=nt
    open(out,"a").write(json.dumps(d)+"\n")
del small
big=Llama(model_path="/tmp/models/q15.gguf",n_ctx=1024,n_threads=1,verbose=False)
res={json.loads(l)["i"]:json.loads(l) for l in open(out)}
out2="/downloads/aptlx3/data/exp6_big.jsonl"
done2=set()
if os.path.exists(out2): done2={json.loads(l)["i"] for l in open(out2)}
for i in ids:
    if i in done2: continue
    r=R.row("test",i);g=r["answer"].split("####")[-1].strip().replace(",","")
    a,n,s=ask(big,r["question"],0.0)
    open(out2,"a").write(json.dumps(dict(i=i,big=R.eq(a,g),big_s=s,big_toks=n))+"\n")
open("/downloads/aptlx3/data/EXP6DONE","w").write("ok")
