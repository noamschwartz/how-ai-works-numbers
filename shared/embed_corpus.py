"""Embed the shared paragraph collection and
the 1,000 questions once with the new model; every search video's test then reads these files.
Run from the repository root:  EMB=<hf name> TAG=<short tag> [THREADS=3] [LIMIT=n] python shared/embed_corpus.py
Writes data/corpus_emb_<TAG>.npy (float16 on disk, unit length), data/questions_emb_<TAG>.npy, data/emb_<TAG>.json.
Paragraphs are embedded longest first in batches; a part file every 2,000 lets a stopped run resume."""
import json, os, random, time
import numpy as np, torch
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer
torch.set_num_threads(int(os.environ.get("THREADS", 3)))
EMB, TAG, LIMIT = os.environ["EMB"], os.environ["TAG"], int(os.environ.get("LIMIT", 0))
QP = os.environ.get("QUERY_PROMPT", "web_search_query")
rows = {f: pq.read_table(f"data/squad/plain_text/{f}-00000-of-00001.parquet").to_pylist() for f in ("validation", "train")}
corpus, idx = [], {}
for f in ("validation", "train"):
    for r in rows[f]:
        if r["context"] not in idx:
            idx[r["context"]] = len(corpus); corpus.append(r["context"])
qs = random.Random(0).sample(rows["validation"], 1000)
bi = SentenceTransformer(EMB, device="cpu", model_kwargs={"dtype": torch.float32})
print("model", EMB, "dims", bi.get_sentence_embedding_dimension(), "max tokens", bi.max_seq_length, "prompts", list(getattr(bi, "prompts", {}))[:8], flush=True)
order = sorted(range(len(corpus)), key=lambda i: -len(corpus[i]))
if LIMIT: order = order[:: len(order) // LIMIT][:LIMIT]
part = f"data/corpus_emb_{TAG}.part.npz"; done = {}
if os.path.exists(part) and not LIMIT:
    z = np.load(part); done = dict(zip(z["i"].tolist(), z["e"]))
t0 = time.time(); todo = [i for i in order if i not in done]; B = 16
for k in range(0, len(todo), B):
    ii = todo[k:k + B]
    e = bi.encode([corpus[i] for i in ii], batch_size=B, normalize_embeddings=True, show_progress_bar=False)
    done.update(zip(ii, e.astype(np.float16)))
    if (k // B) % 125 == 124 or k + B >= len(todo):
        el = time.time() - t0; n = k + len(ii)
        print(f"{len(done)}/{len(order)}  {n / el:.1f} paragraphs/s  left about {(len(todo) - n) / (n / el) / 60:.0f} min", flush=True)
        if not LIMIT:
            np.savez(part + ".tmp.npz", i=np.array(list(done)), e=np.stack(list(done.values()))); os.replace(part + ".tmp.npz", part)
if LIMIT:
    raise SystemExit("speed test only")
E = np.stack([done[i] for i in range(len(corpus))]); np.save(f"data/corpus_emb_{TAG}.npy", E)
Q = bi.encode([q["question"] for q in qs], batch_size=32, normalize_embeddings=True, show_progress_bar=False, prompt_name=QP if QP in getattr(bi, "prompts", {}) else None)
np.save(f"data/questions_emb_{TAG}.npy", Q.astype(np.float32))
gold = np.array([idx[q["context"]] for q in qs]); top = np.argmax(Q @ E.astype(np.float32).T, axis=1)
json.dump(dict(model=EMB, tag=TAG, dims=int(E.shape[1]), max_tokens=int(bi.max_seq_length), query_prompt=QP, paragraphs=len(corpus), seconds=round(time.time() - t0),
               right_on_top_of_1000=int((top == gold).sum())), open(f"data/emb_{TAG}.json", "w"), indent=1)
print("done", E.shape, "right paragraph on top:", int((top == gold).sum()), "of 1000", flush=True)
