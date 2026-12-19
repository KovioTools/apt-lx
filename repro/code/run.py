import json, os, random, re, sys, time, urllib.request
from llama_cpp import Llama
OUT="/downloads/aptlx3/data"; os.makedirs(OUT,exist_ok=True)
API="https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=%s&offset=%d&length=1"
PROMPT="\nSolve step by step. End with 'Answer: <number>'."
def row(split,i):
    p=f"{OUT}/{split}_{i}.json"
    if os.path.exists(p): return json.load(open(p))
    for a in range(8):
        try:
            r=json.load(urllib.request.urlopen(API%(split,i),timeout=30))["rows"][0]["row"]; json.dump(r,open(p,"w")); return r
        except Exception: time.sleep(2+2*a)
    raise RuntimeError("fetch")
def num(s):
    s=s.replace(",","").replace("$","")
    m=re.findall(r"-?\d+(?:\.\d+)?",s)
    return m
def extract(t):
    m=list(re.finditer(r"Answer:\s*([^\n]*)",t))
    if m:
        n=num(m[-1].group(1))
        if n: return n[0]
    n=num(t); return n[-1] if n else None
def eq(a,g):
    try: return a is not None and abs(float(a)-float(g))<1e-6
    except: return False
train=random.Random(555).sample(range(7473),60)
test=random.Random(20261205).sample(range(1319),100)
def feats(content):
    lps=[c["logprob"] for c in content]; toks=[c["token"] for c in content]
    text="".join(toks); k=text.rfind("Answer:")
    fl=None
    if k>=0:
        pos=0; sel=[]
        for t,l in zip(toks,lps):
            if pos>=k+7 and re.search(r"\d",t): sel.append(l)
            pos+=len(t)
        if sel: fl=min(sel)
    mean=sum(lps)/max(1,len(lps))
    return mean, (fl if fl is not None else mean), len(lps)
def go(name,path,jobs,logp,outf):
    done=set()
    if os.path.exists(outf): done={(json.loads(l)["split"],json.loads(l)["i"]) for l in open(outf)}
    llm=Llama(model_path=path,n_ctx=768,n_threads=1,logits_all=logp,verbose=False)
    for split,i in jobs:
        if (split,i) in done: continue
        r=row(split,i); g=r["answer"].split("####")[-1].strip().replace(",","")
        kw=dict(logprobs=True,top_logprobs=1) if logp else {}
        t=time.time()
        o=llm.create_chat_completion(messages=[{"role":"user","content":r["question"]+PROMPT}],max_tokens=300,temperature=0,**kw)
        txt=o["choices"][0]["message"]["content"]; a=extract(txt)
        d=dict(split=split,i=i,gold=g,ans=a,ok=eq(a,g),toks=o["usage"]["completion_tokens"],sec=round(time.time()-t,1))
        if logp:
            d["meanlp"],d["numlp"],d["n"]=feats(o["choices"][0]["logprobs"]["content"])
        open(outf,"a").write(json.dumps(d)+"\n")
if __name__=="__main__":
    go("f","/tmp/models/q05.gguf",[("train",i) for i in train]+[("test",i) for i in test],True,OUT+"/fast.jsonl")
    go("d","/tmp/models/q15.gguf",[("test",i) for i in test],False,OUT+"/deep.jsonl")
    open(OUT+"/ALLDONE","w").write("ok")
