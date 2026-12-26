"""Facts audit 2026-12-24: two checks behind reworded lines (not part of numbers.json, no model needed).
1. v4_brute_3 "That is fine once": time of one exact scan, 640 million multiplications (ten passes over 100,000 vectors of 640).
2. v6_catch_4 "Keyword search matches exact words, so it tells them apart": a keyword score (BM25, tokens keep digits) for the query XJ-4417 on the two product code texts.
Run: python facts_check_1224.py"""
import os, time, json
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"
import numpy as np, re, math
rng=np.random.default_rng(0)
E=rng.standard_normal((100000,640),dtype=np.float32); q=rng.standard_normal(640,dtype=np.float32)
ts=[]
for _ in range(7):
    t=time.perf_counter(); s=E@q; i=int(np.argmax(s)); ts.append(time.perf_counter()-t)
ms=sorted(ts)[len(ts)//2]*1000
print("exact scan, 100,000 vectors of 640 numbers, one thread: median %.1f ms per search; times ten for a million: %.2f s"%(ms, ms/100))
# keyword check on the two product codes, tokens keep digits
texts=["XJ-4417 replacement filter","XJ-4471 replacement filter"]; tok=lambda s: re.findall(r"[a-z0-9]+", s.lower())
D=[tok(t) for t in texts]; N=len(D); avg=sum(map(len,D))/N
def bm25(q,d,k1=1.5,b=0.75):
    s=0
    for w in set(tok(q)):
        n=sum(1 for x in D if w in x); idf=math.log((N-n+0.5)/(n+0.5)+1); f=d.count(w)
        s+=idf*f*(k1+1)/(f+k1*(1-b+b*len(d)/avg))
    return round(s,3)
print("keyword score for the query 'XJ-4417':", [bm25("XJ-4417",d) for d in D], "tokens", D)
