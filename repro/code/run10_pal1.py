import json,os,random,re,subprocess,sys,tempfile
import run as R
from llama_cpp import Llama
used=set(random.Random(20261205).sample(range(1319),100)[:60])
used2=set(random.Random(20261206).sample([i for i in range(1319) if i not in used],100))
pool=[i for i in range(1319) if i not in used and i not in used2]
ids=random.Random(20261209).sample(pool,100)
EX='''Question: A shop sells pens at $3 each. Ana buys 4 pens and pays with a $20 bill. How much change does she get?
```python
def solve():
    cost = 3 * 4
    return 20 - cost
```'''
INSTR="\nWrite a short Python function solve() that computes the final numeric answer. Output only the code in one ```python block, no explanation."
def prompt(q): return "Here is an example of the format.\n"+EX+"\n\nNow do this one.\nQuestion: "+q+INSTR
def run_code(txt):
    m=re.search(r"```python\n(.*?)```",txt,re.S)
    code=m.group(1) if m else txt
    src=code+"\nprint(solve())\n"
    try:
        p=subprocess.run([sys.executable,"-c",src],capture_output=True,text=True,timeout=5)
        if p.returncode!=0: return None
        v=p.stdout.strip().splitlines()[-1]
        float(v); return v
    except Exception: return None
llm=Llama(model_path="/tmp/models/q15.gguf",n_ctx=1024,n_threads=1,verbose=False)
out="/downloads/aptlx3/data/exp10_pal1.jsonl"
done=set()
if os.path.exists(out): done={json.loads(l)["i"] for l in open(out)}
for i in ids:
    if i in done: continue
    r=R.row("test",i);g=r["answer"].split("####")[-1].strip().replace(",","")
    o=llm.create_chat_completion(messages=[{"role":"user","content":prompt(r["question"])}],max_tokens=300,temperature=0)
    txt=o["choices"][0]["message"]["content"];a=run_code(txt)
    open(out,"a").write(json.dumps(dict(i=i,ok=R.eq(a,g),ans=a,toks=o["usage"]["completion_tokens"],failed=a is None))+"\n")
open("/downloads/aptlx3/data/EXP10P1DONE","w").write("ok")
