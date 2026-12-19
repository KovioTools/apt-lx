import json,os,random,time,urllib.request,urllib.error
import run as R
used=set(random.Random(20261205).sample(range(1319),100)[:60])
pool=[i for i in range(1319) if i not in used]
ids=random.Random(20261206).sample(pool,100)
URL="https://api.kilo.ai/api/gateway/chat/completions"
out="/downloads/aptlx3/data/exp9.jsonl"
done=set()
if os.path.exists(out): done={json.loads(l)["i"] for l in open(out)}
def call(q):
    body=json.dumps({"model":"nvidia/nemotron-3-ultra-550b-a55b:free","messages":[{"role":"user","content":q+R.PROMPT}],"max_tokens":1200,"temperature":0}).encode()
    for a in range(8):
        try:
            req=urllib.request.Request(URL,body,{"Content-Type":"application/json"})
            d=json.load(urllib.request.urlopen(req,timeout=120))
            return d["choices"][0]["message"]["content"] or "",d["usage"]["completion_tokens"]
        except urllib.error.HTTPError as e:
            time.sleep(20+20*a)
        except Exception: time.sleep(10+10*a)
    return None,0
for i in ids:
    if i in done: continue
    r=R.row("test",i);g=r["answer"].split("####")[-1].strip().replace(",","")
    txt,t=call(r["question"])
    a=R.extract(txt) if txt is not None else None
    open(out,"a").write(json.dumps(dict(i=i,ok=R.eq(a,g),ans=a,toks=t,err=txt is None))+"\n")
open("/downloads/aptlx3/data/EXP9DONE","w").write("ok")
