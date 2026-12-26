# How AI actually works: the numbers behind the videos

The tests and numbers behind the videos of this YouTube channel: https://www.youtube.com/channel/UCHJtUfUz95sW4rVnwNjEYLg
The series: "How AI works", "How AI finds things" (search and retrieval) and "Where AI is going" (papers and news).

Every number said or shown in a video is either measured by a script in this repository or taken from a source that the
video's folder lists. Anyone can run a test again and compare.

## Layout

- `videos/<series>-<number>-<name>/` one folder per video:
  - `README.md`: what the video shows, its sources, and what each file is.
  - `compute.py` (and `extras.py`, `data.py` where present): the test. It writes `numbers.json`.
    In some folders the test files carry a suffix (`compute_h270.py`): the top of each file says what it runs.
  - `numbers.json`: the measured numbers the video shows. For a video about a paper, the numbers taken from the paper.
- `shared/`: helpers used by several tests.
  - `readers.py`: the open models the tests use, each called the way its model card says.
  - `embed_corpus.py`: embeds the shared test collection once.

## The shared test collection

Several search videos use the same collection: the 20,958 distinct Wikipedia paragraphs of SQuAD 1.1 (train and validation)
and 1,000 of its validation questions (random seed 0). The answer key is the paragraph each question was written for.

## Models

Every model is open, runs on a laptop CPU, and was released within a year of the video. Each video's folder names the
ones it uses. So far:
- embedding model: `microsoft/harrier-oss-v1-270m` (March 2026, MIT licence)
- language model: `Qwen/Qwen3.5-0.8B` in "How AI writes" (2026, Apache 2.0)

## Running a test

```bash
pip install sentence-transformers numpy scikit-learn pyarrow
cd videos/search-01-vector-search
python compute.py
```

Videos that use the shared collection need its vectors first: see the top of `shared/embed_corpus.py`.

## Status

The repository is filled video by video. A folder appears here when its video is published.
