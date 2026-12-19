import json,math,random
D="/downloads/aptlx3/data/"
L=lambda f:[json.loads(l) for l in open(D+f)]
fast=L("fast.jsonl"); deep={d["i"]:d for d in L("deep.jsonl")}
tr=[d for d in fast if d["split"]=="train"]; te=[d for d in fast if d["split"]=="test" and d["i"] in deep]
print("fast train acc",sum(d["ok"] for d in tr),len(tr))
def X(d): return [1,d["meanlp"],d["numlp"],math.log(max(1,d["n"]))]
w=[0,0,0,0]
sig=lambda z:1/(1+math.exp(-max(-30,min(30,z))))
for it in range(4000):
    g=[0]*4
    for d in tr:
        p=sig(sum(a*b for a,b in zip(w,X(d))));e=p-d["ok"]
        for k,x in enumerate(X(d)): g[k]+=e*x/len(tr)
    w=[a-0.1*(b+0.01*a*(k>0)) for k,(a,b) in enumerate(zip(w,g))]
print("w",[round(x,3) for x in w])
def q40(vals): v=sorted(vals); return v[int(0.4*len(v))]
s1=lambda d:d["meanlp"]; s2=lambda d:sum(a*b for a,b in zip(w,X(d)))
s3=lambda d:-d["n"]; t3=q40([s3(d) for d in tr]); t1=q40([s1(d) for d in tr]); t2=q40([s2(d) for d in tr])
rng=random.Random(1)
def arm(name,esc):
    ok=0;tok=0
    for d in te:
        dd=deep[d["i"]]; tok+=d["toks"]
        if esc(d): ok+=dd["ok"]; tok+=dd["toks"]
        else: ok+=d["ok"]
    n=len(te); return name,ok,n,tok,sum(esc(d) for d in te)
res=[("fast only",sum(d["ok"] for d in te),len(te),sum(d["toks"] for d in te),0),
 ("deep only",sum(deep[d["i"]]["ok"] for d in te),len(te),sum(deep[d["i"]]["toks"] for d in te),len(te)),
 arm("G1 meanlp gate",lambda d:s1(d)<t1),arm("G2 v2 logistic gate",lambda d:s2(d)<t2),arm("G* length gate (final)",lambda d:s3(d)<t3)]
R=[d["i"] for d in te]
rs=[]
for s in range(200):
    r=random.Random(s); E={i for i in R if r.random()<0.4}
    rs.append(arm("",lambda d:d["i"] in E)[1:])
res.append(("G3 random 40% (mean of 200)",sum(x[0] for x in rs)/200,len(te),sum(x[2] for x in rs)/200,sum(x[3] for x in rs)/200))
for r in res: print(r)
# oracle-free check: AUROC of scores for fast correctness on test
def auc(f):
    pos=[f(d) for d in te if d["ok"]];neg=[f(d) for d in te if not d["ok"]]
    if not pos or not neg: return None
    return sum((p>n)+0.5*(p==n) for p in pos for n in neg)/len(pos)/len(neg)
print("AUROC meanlp",auc(s1),"v2",auc(s2),"len",auc(s3))
