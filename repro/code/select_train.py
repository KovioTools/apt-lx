import json,math,itertools
D="/downloads/aptlx3/data/"
tr=[d for d in map(json.loads,open(D+"fast.jsonl")) if d["split"]=="train"]
print("train n",len(tr),"fast correct",sum(d["ok"] for d in tr))
F={"meanlp":lambda d:d["meanlp"],"numlp":lambda d:d["numlp"],"neglen":lambda d:-math.log(max(1,d["n"])),"hitcap":lambda d:-(d["n"]>=299)}
sig=lambda z:1/(1+math.exp(-max(-30,min(30,z))))
def fit(rows,fs):
    X=lambda d:[1]+[F[f](d) for f in fs]; w=[0]*(len(fs)+1)
    for _ in range(3000):
        g=[0]*len(w)
        for d in rows:
            e=sig(sum(a*b for a,b in zip(w,X(d))))-d["ok"]
            for k,x in enumerate(X(d)): g[k]+=e*x/len(rows)
        w=[a-0.2*(b+0.02*a*(k>0)) for k,(a,b) in enumerate(zip(w,g))]
    return lambda d:sum(a*b for a,b in zip(w,X(d)))
def auc(pairs):
    pos=[s for s,o in pairs if o];neg=[s for s,o in pairs if not o]
    return sum((p>n)+0.5*(p==n) for p in pos for n in neg)/max(1,len(pos)*len(neg))
res=[]
for r in range(1,4):
    for fs in itertools.combinations(F,r):
        if len(fs)==1: a=auc([(F[fs[0]](d),d["ok"]) for d in tr])
        else:
            pairs=[]
            for k,d in enumerate(tr):
                m=fit(tr[:k]+tr[k+1:],fs); pairs.append((m(d),d["ok"]))
            a=auc(pairs)
        res.append((round(a,3),"+".join(fs)))
for a,n in sorted(res,reverse=True): print(a,n)
