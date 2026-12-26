# An AI Agent Asked "Is It Done Yet?" 334 Times

This folder holds what is needed to check the numbers and facts of one video.

## What the video shows

An AI agent starts a long program and checks whether it has finished 334 times. The task costs $71.45. The same model, given the same task in a different harness, lets the program run and finishes for $2.47. The authors trace the difference to one fixed rule in the first harness: no command may run longer than thirty seconds.

That case comes from Freehand, a paper published in December 2026. Its claim: the software we wrap around AI models to make them into agents (the "harness") was built for weaker models, and for the strongest models it now gets in the way. This video explains what a harness is, the three kinds of decisions it makes for the model, the 2019 essay the paper builds on, what the authors built instead, and what happened in eleven matchups against the official harnesses.

Then the part the headline leaves out: on the one test where the authors tried three smaller, cheaper models, the result flips and the official harnesses score higher. Freehand still costs less there, with the two smaller models that have a public price. The second half of the video is my own reading of the paper: which result I believe, which one is softer than it sounds, what it means for the rules you write for an AI, and an open question about memory that the paper does not answer.

The facts in this video come from the sources listed below. Where I give my own reading of them, I say so, and those opinions are mine alone.

Things to keep in mind. The tests were run by the team that built Freehand, and the paper is only weeks old. Its lower cost shows up in all eleven comparisons and passes the authors' own statistical tests in nearly every one (eleven of eleven under one test, ten of eleven under the other); by their strictest test, four of the eleven score wins hold up on their own. The opening case and the 78 page filing are single recorded runs, and both come from other harnesses the paper also tested (mini-swe-agent and OpenCode), not from the eleven official matchups. Over five rounds the opening task averaged $42.60 against $4.27, and the paper reports the same kind of repeated checking in an official harness on that task (five round average $59.49). The result that flips was run on one of the five tests (63 command line tasks, five rounds): by the authors' own tests one of the three leads is clearly beyond chance (p = 0.024), one sits at the edge (p = 0.057) and the third has no test, while their direct test of the reversal is significant for one model family, at the edge for the other (p = 0.053), and significant for the two together. The memory comparison is one model on 105 tasks. I use one of the official harnesses compared in the paper to help make this channel, so I am not a neutral reader.

The comparisons, as the paper names them: GPT-6-astra in Codex, Claude Opus 5.5 in Claude Code, and Gemini 4 Carbon in Gemini CLI, each against Freehand. The smaller models in the result that flips are GPT-6 Sol, Claude Sonnet 5.5 and DeepSeek V4.1 Flash, each in the harness from its own maker.

## Sources

- Zeng et al., "Freehand: The Bitter Lesson Comes to Agent Harnesses", arXiv 2612.02442, version 2, 9 December 2026: https://arxiv.org/abs/2612.02442
- Project page with the full results table: https://microsoft.github.io/FreeHand/
- Code: https://github.com/microsoft/FreeHand
- Rich Sutton, "The Bitter Lesson", 13 March 2019: http://www.incompleteideas.net/IncIdeas/BitterLesson.html
- Where things are in the paper: the eleven comparisons in Table 2; the smaller models in section 5.2 and Appendix E, Table 8; the case studies in section 5.4 and Figure 7; the statistics in Appendix G; the closing quote is the last line of the abstract.
- The paper's front page is shown on screen as a citation. Model and harness names on screen are the ones the paper's tables use.

## Files

- `numbers.json`: the numbers the video shows, copied from the source's tables and text
