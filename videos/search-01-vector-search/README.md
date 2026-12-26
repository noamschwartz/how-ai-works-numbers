# How AI Understands What You Mean (Vector Search Explained)

This folder holds what is needed to check the numbers and facts of one video.

## What the video shows

"Cheap flights to Rome" and "Affordable airfare for visiting Italy's capital" share zero words, yet an AI search ranks that page first. This video builds the idea up from scratch: how a model turns a sentence into a list of numbers (an embedding, also called a vector), why similar meaning ends up pointing the same way, how that closeness is measured, and how a layered map with highways finds the nearest pages without checking every one. Plus the twist: the fast version doesn't always find the closest match. It gives up a little accuracy to get its speed.

Every number in the video is computed, not invented: sentence vectors from a small open model released in 2026 (640 numbers per sentence), a keyword ranking for comparison, and a small layered graph searched step by step. The 2D map is a projection of the real 640-dimensional vectors, for illustration. The layered graph is a demonstration on 70 generated points, built the simple way to show the idea behind HNSW; it is not the paper's full construction. The two product codes near the end are an example pair (they differ in two digits), scored with the same model: 0.95.

## Sources

- Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" (2016): https://arxiv.org/abs/1603.09320
- Reimers and Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks" (2019): https://arxiv.org/abs/1908.10084
- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering" (2020), for how such a model is trained on question and passage pairs; the paper also reports a combination of keyword and vector scores (BM25+DPR): https://arxiv.org/abs/2004.04906
- harrier-oss-v1-270m model card (640 dimensions, trained with contrastive learning on a large mixture of multilingual datasets; published on Hugging Face on 30 March 2026): https://huggingface.co/microsoft/harrier-oss-v1-270m

## Files

- `compute.py`: a test script; the comment at its top says what it measures and how to run it
- `facts_check_1224.py`: a test script; the comment at its top says what it measures and how to run it
- `facts_check_1224.txt`: output of a test script
- `numbers.json`: the measured numbers the video shows

## Running the tests

The models and the shared test collection are described in the README at the top of this repository.
