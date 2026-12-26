"""The 2026 embedding models used across the videos, each used the way its model card says (question prompt, document prompt).
  from readers import reader;  embq, embd, m = reader("microsoft/harrier-oss-v1-270m")
harrier-oss-v1-270m  2026-03-30  MIT         questions: prompt "web_search_query", documents: none
embeddinggemma-2     2026-09-14  Apache 2.0  questions: "Retrieval-query", documents: "Retrieval-document"
granite-embedding-97m-multilingual-r2  2026-04-20  Apache 2.0  no prompts"""
import torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(2)
FAST, SMALL, GEMMA = "microsoft/harrier-oss-v1-270m", "ibm-granite/granite-embedding-97m-multilingual-r2", "google/embeddinggemma-2"
FAST2 = SMALL      # the second reader, from another maker. embeddinggemma-2 also reads pictures and needs torchvision, which is not installed here
RERANKER = "cross-encoder/ettin-reranker-68m-v1"            # 2026-05-15, Apache 2.0
SPEC = {FAST: ("web_search_query", None), GEMMA: ("Retrieval-query", "Retrieval-document"), SMALL: (None, None)}


def reader(name, batch=32):
    m = SentenceTransformer(name, device="cpu", model_kwargs={"dtype": torch.float32})
    qp, dp = SPEC[name]
    enc = lambda xs, p: m.encode(list(xs), normalize_embeddings=True, batch_size=batch, show_progress_bar=False, **({"prompt_name": p} if p else {})).astype("float32")
    return (lambda xs: enc(xs, qp)), (lambda xs: enc(xs, dp)), m
