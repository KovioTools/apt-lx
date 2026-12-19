import json,math,sys
tag=sys.argv[1]
L=lambda f:{json.loads(l)["i"]:json.loads(l) for l in open("data/"+f)}
if tag=="9": B=L("exp9.jsonl");P1=L("exp7.jsonl");P2=L("exp8.jsonl");S={d["i"]:d for d in map(json.loads,open("data/exp4.jsonl")) if d["p"]=="std"}
else: B=L("exp10_big.jsonl");P1=L("exp10_pal1.jsonl");P2=L("exp10_pal2.jsonl");S=L("exp10_cot.jsonl")
eq=lambda a,b:a is not None and b is not None and abs(float(a)-float(b))<1e-6
ids=[i for i in B if i in S]
def sign(b,c):
    m=b+c;return round(min(1,2*sum(math.comb(m,k) for k in range(min(b,c)+1))/2**m),3) if m else 1
R={};calls=0;bt=0;st=0
for i in ids:
    st+=P1[i]["toks"]+P2[i]["toks"]
    if eq(P1[i]["ans"],P2[i]["ans"]): R[i]=P1[i]["ok"]
    else: R[i]=B[i]["ok"];calls+=1;bt+=B[i]["toks"]
n=len(ids)
print("n",n,"errs",sum(B[i]["err"] for i in ids))
print("big alone",sum(B[i]["ok"] for i in ids),"tokens",sum(B[i]["toks"] for i in ids))
print("1.5B CoT",sum(S[i]["ok"] for i in ids),"tokens",sum(S[i]["toks"] for i in ids))
print("PAL1 alone",sum(P1[i]["ok"] for i in ids),"PAL2 alone",sum(P2[i]["ok"] for i in ids))
print("router",sum(R.values()),"big calls",calls,"big tokens",bt,"small(PAL) tokens",st)
agree=[i for i in ids if eq(P1[i]["ans"],P2[i]["ans"])]
print("agree",len(agree),"agree correct",sum(P1[i]["ok"] for i in agree))
b=sum(R[i] and not B[i]["ok"] for i in ids);c=sum(B[i]["ok"] and not R[i] for i in ids);print("router vs big better",b,"worse",c,"p",sign(b,c))
b=sum(R[i] and not S[i]["ok"] for i in ids);c=sum(S[i]["ok"] and not R[i] for i in ids);print("router vs 1.5B CoT better",b,"worse",c,"p",sign(b,c))
