"""Every number in the vector search video comes from here (writes numbers.json).
Embeddings: microsoft/harrier-oss-v1-270m (released 2026-03-30, MIT licence, 640 dims; the question gets the model's
"web_search_query" prompt, pages get none; cosine similarity on normalized vectors).
Keyword ranking: BM25 (k1=1.2, b=0.75) over the same pages, English stopwords removed.
HNSW demo: a small hand-built layered graph on 70 random 2D points, searched greedily as in Malkov and Yashunin (2016)."""
import json, math, re, numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

Q = "cheap flights to Rome"
DOCS = ["Affordable airfare for visiting Italy's capital", "Rome wasn't built in a day", "Cheap hotels in Paris",
        "Best pasta recipes from Italy", "How to bake sourdough bread", "Train times from Milan to Florence",
        "Easy weeknight dinner ideas", "Budget tickets to the Eternal City"]
TRAVEL = [0, 2, 5, 7]; FOOD = [3, 4, 6]
import torch
m = SentenceTransformer("microsoft/harrier-oss-v1-270m", device="cpu", model_kwargs={"dtype": torch.float32})
E = np.vstack([m.encode([Q], normalize_embeddings=True, prompt_name="web_search_query"), m.encode(DOCS, normalize_embeddings=True)])
cos = (E[1:] @ E[0]).tolist()
STOP = {"to", "in", "a", "for", "from", "the", "how", "s", "t"}
tok = lambda s: [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP]
N = len(DOCS); avgdl = np.mean([len(tok(d)) for d in DOCS])
def bm25(q, d):
    sc = 0.0
    for t in set(tok(q)):
        df = sum(t in tok(x) for x in DOCS); tf = tok(d).count(t)
        if tf:
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
            sc += idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * len(tok(d)) / avgdl))
    return sc
kw = [bm25(Q, d) for d in DOCS]
P = PCA(2, random_state=0).fit(E[1:]).transform(E); P = P / np.abs(P).max() * 2.6      # the two main directions of the pages; the query is placed by the same projection
out = {"query": Q, "docs": DOCS, "cos": cos, "bm25": kw, "dims": int(E.shape[1]), "travel": TRAVEL, "food": FOOD,
       "query_first6": [round(float(v), 3) for v in E[0][:6]], "pca": P.round(3).tolist(), "pca_note": "2D picture: the two main directions of the eight pages; the query is placed by the same projection",
       "brute": {"docs": 1_000_000, "dims": int(E.shape[1]), "mults": 1_000_000 * int(E.shape[1])}}
# toy 2D vectors for the cosine picture
toy = {"q": [2.0, 1.0], "same": [2.4, 1.3], "right": [-1.0, 2.0], "opp": [-2.0, -1.0]}
c = lambda a, b: float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))
out["toy"] = {k: v for k, v in toy.items()}; out["toy_cos"] = {k: round(c(toy["q"], v), 3) for k, v in toy.items()}
# HNSW demo
def build(seed):
    r = np.random.default_rng(seed)
    pts = np.c_[r.uniform(-6.2, 6.2, 70), r.uniform(-3.1, 2.5, 70)]
    lvl = np.zeros(70, int); idx = r.permutation(70); lvl[idx[:16]] = 1; lvl[idx[:4]] = 2
    def knn_edges(ids, M):
        ed = set()
        for i in ids:
            d = sorted(ids, key=lambda j: np.linalg.norm(pts[i] - pts[j]))[1:M + 1]
            ed |= {tuple(sorted((i, j))) for j in d}
        return sorted(ed)
    layers = {L: [int(i) for i in range(70) if lvl[i] >= L] for L in (0, 1, 2)}
    edges = {L: knn_edges(layers[L], {0: 4, 1: 3, 2: 3}[L]) for L in (0, 1, 2)}
    return pts, layers, edges
def nbrs(edges, i): return [b if a == i else a for a, b in edges if i in (a, b)]
def greedy(pts, edges, start, q, layer_seq):
    path, cur, checked = [], start, {start}
    for L in layer_seq:
        while True:
            ns = nbrs(edges[L], cur); checked |= set(ns)
            best = min(ns + [cur], key=lambda j: np.linalg.norm(pts[j] - q))
            if best == cur: break
            path.append([int(cur), int(best), L]); cur = best
        path.append([int(cur), int(cur), -1])  # drop down marker
    return cur, path, len(checked)
best = None
for seed in range(400):
    pts, layers, edges = build(seed)
    q = np.array([4.6, -2.2]); true = int(np.argmin(np.linalg.norm(pts - q, axis=1)))
    entry = min(layers[2], key=lambda j: pts[j][0])  # leftmost top-layer point
    res, path, nchk = greedy(pts, edges, entry, q, [2, 1, 0])
    flat_res, flat_path, flat_chk = greedy(pts, edges, min(range(70), key=lambda j: pts[j][0]), q, [0])
    # a second query where the greedy search stops at a local minimum (the catch)
    miss = None
    for qq in np.c_[np.linspace(-5, 5, 41), np.full(41, 0.6)].tolist() + np.c_[np.linspace(-5, 5, 41), np.full(41, -1.6)].tolist():
        qq = np.array(qq); t2 = int(np.argmin(np.linalg.norm(pts - qq, axis=1)))
        r2, p2, _ = greedy(pts, edges, entry, qq, [2, 1, 0])
        if r2 != t2 and np.linalg.norm(pts[r2] - pts[t2]) > 1.2 and len(p2) >= 5:
            miss = (qq.tolist(), r2, t2, p2); break
    if res == true and miss and len([p for p in path if p[2] >= 0]) >= 5 and len([p for p in flat_path if p[2] >= 0]) >= len([p for p in path if p[2] >= 0]) + 3:
        best = seed; break
out["hnsw"] = {"seed": best, "pts": pts.round(3).tolist(), "layers": layers, "edges": {str(k): v for k, v in edges.items()},
               "query": q.tolist(), "entry": int(entry), "result": int(res), "true": true, "path": path, "checked": nchk,
               "flat_path": flat_path, "flat_checked": flat_chk, "flat_start": int(min(range(70), key=lambda j: pts[j][0])),
               "miss": {"query": miss[0], "stopped": int(miss[1]), "true": int(miss[2]), "path": miss[3]}}
json.dump(out, open("numbers.json", "w"), indent=1)
print("cos", [round(x, 3) for x in cos]); print("bm25", [round(x, 2) for x in kw])
print("hnsw seed", best, "hops", len([p for p in path if p[2] >= 0]), "checked", nchk, "| flat hops", len([p for p in flat_path if p[2] >= 0]), "checked", flat_chk, "| miss", miss[1], miss[2])
print("toy cos", out["toy_cos"], "brute", out["brute"])

# extras: the airfare page's first numbers, beam search (ef candidates) on the miss query, product-code blur
out["airfare_first6"] = [round(float(v), 3) for v in E[1][:6]]
def ef_search(pts, edges, entry, q, ef):
    import heapq
    cur = entry
    for L in (2, 1):  # upper layers: greedy, as in the paper (ef = 1)
        while True:
            best = min(nbrs(edges[L], cur) + [cur], key=lambda j: np.linalg.norm(pts[j] - q))
            if best == cur: break
            cur = best
    d = lambda j: float(np.linalg.norm(pts[j] - q))
    visited = {cur}; cand = [(d(cur), cur)]; res = [(-d(cur), cur)]
    while cand:
        dc, c = heapq.heappop(cand)
        if dc > -res[0][0] and len(res) >= ef: break
        for n in nbrs(edges[0], c):
            if n in visited: continue
            visited.add(n)
            if len(res) < ef or d(n) < -res[0][0]:
                heapq.heappush(cand, (d(n), n)); heapq.heappush(res, (-d(n), n))
                if len(res) > ef: heapq.heappop(res)
    return min(res, key=lambda t: -t[0])[1], len(visited)
pts = np.array(out["hnsw"]["pts"]); edges = {int(k): [tuple(e) for e in v] for k, v in out["hnsw"]["edges"].items()}
mq = np.array(out["hnsw"]["miss"]["query"])
out["hnsw"]["ef"] = {}
for ef in (1, 3, 5, 10):
    r, nv = ef_search(pts, edges, out["hnsw"]["entry"], mq, ef)
    out["hnsw"]["ef"][str(ef)] = {"result": int(r), "visited": nv, "found_true": int(r) == out["hnsw"]["miss"]["true"]}
codes = ["XJ-4417 replacement filter", "XJ-4471 replacement filter"]
ce = m.encode(codes, normalize_embeddings=True); out["codes"] = {"texts": codes, "cos": round(float(ce[0] @ ce[1]), 3)}
json.dump(out, open("numbers.json", "w"), indent=1)
print("ef", out["hnsw"]["ef"], "codes", out["codes"], "airfare6", out["airfare_first6"])
