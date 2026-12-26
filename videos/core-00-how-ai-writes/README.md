# How AI Writes: One Guess at a Time

This folder holds what is needed to check the numbers and facts of one video.

## What the video shows

Finish this sentence: "She poured herself a cup of..." You said tea, or coffee. So did the AI model in this video, and that small guess is the whole way a model like this one writes an essay, a poem or a line of code. This video builds it up from scratch: how text becomes tokens, how the model gives odds to every token it knows, how one pick at a time becomes a paragraph, where the odds come from, and the twist: what happens when the model always takes its most likely word. In this test it got stuck repeating one line.

This is also how chat assistants such as ChatGPT, Claude and Gemini write.

Every probability, token and generated sentence shown as the model's output is real output from a small open model released in 2026 (Qwen3.5-0.8B, about 750 million weights), run for this video as a plain next-token predictor. The map of words is drawn from the model's own token lists, squashed from 1,024 dimensions to two. Some pictures are drawings, not model output: the three sample texts at the start (essay, code, poem), the grids of weight values, the short column of numbers that stands for a token, the bar that grows in the training part, and "the city of Paris", which is my example of how that sentence can go on. Large chat models work the same way, with far more weights.

One check behind the part about what happens inside: change the word cup to bowl, and the model's top guess changes from coffee (33 percent) to soup (12 percent). Change poured to bought instead, and coffee and tea still lead (52 and 24 percent).

## Sources

- Qwen3.5-0.8B model card (the open model used for every number in this video): https://huggingface.co/Qwen/Qwen3.5-0.8B
- Holtzman et al., "The Curious Case of Neural Text Degeneration" (2019), on why always taking the top guess loops and repeats: https://arxiv.org/abs/1904.09751
- Vaswani et al., "Attention Is All You Need" (2017): https://arxiv.org/abs/1706.03762
- On answers appearing a bit at a time: the Transformers library's text streamer "prints the token(s) ... as soon as they are decoded": https://huggingface.co/docs/transformers/en/internal/generation_utils . Chat services send partial output the same way, in small chunks that can hold more than one token.
- Anthropic, "Tracing the thoughts of a large language model" (2025), the rhyme-planning example: https://www.anthropic.com/research/tracing-thoughts-language-model
- Kalai et al., "Why Language Models Hallucinate" (2025): https://arxiv.org/abs/2509.04664

## Files

- `compute.py`: a test script; the comment at its top says what it measures and how to run it
- `compute_swap.py`: a test script; the comment at its top says what it measures and how to run it
- `numbers.json`: the measured numbers the video shows

## Running the tests

The models and the shared test collection are described in the README at the top of this repository.
