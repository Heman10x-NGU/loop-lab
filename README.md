# loop-lab

**Does looping a frozen language model's layers make it smarter, or does it only move one benchmark?**

A small, controlled study of *training-free looped transformers* on Qwen3-0.6B. Everything runs on a 6 GB GPU (GTX 1660 Ti). No weights are changed anywhere.

- The idea: [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872) (Chen, Li, Liang, Lao, Liu, 2026)
- The starting point: Ben Burtenshaw's [Qwen3-0.6B ARC experiment](https://huggingface.co/buckets/burtenshaw/qwen-arc-loop/tree/eval), which this repo reproduces and then stress-tests

## The trick, in one paragraph

A transformer layer adds a correction to its input: `L(x) = x + F(x)`. The loop replaces that one step, at four middle layers (12–15), with two half-steps through the same layer:

```python
mid = x + 0.5 * (layer(x) - x)
out = mid + 0.5 * (layer(mid) - mid)
```

That is 4 extra layer calls on top of 28. The claim is that accuracy goes up with no training.

## What I found

| # | Question | Answer |
|---|---|---|
| 1 | Does the result reproduce? | **Yes.** +1.85 points on ARC-Easy here, +1.77 in the original run. |
| 2 | Is the loop needed to get a gain this size? | **Mostly not.** Shrinking the same four layers' step to 0.7×, with one call and zero extra compute, gives +1.32 points pooled against the loop's +1.86, and nearly all of the length-normalised gain (+2.09 against +2.17). At these four layers the loop stays ahead of every step size tried, by half a point or more, and it gets there by a different route: only about a fifth of its gain comes from rescaling the step. |
| 3 | Is it noise, or just a change in output confidence? | **No.** A random change of the same size does nothing, the opposite of the loop hurts, and no rescaling of the output logits (temperature) reproduces the gain. |
| 4 | Does it survive a better-posed question? | **No.** With the options listed and a one-letter answer, the baseline jumps from 65% to 81%, and the loop adds +0.20 [−0.76, +1.13]. The step-size shrink now *hurts*. |
| 5 | Is the model a better language model? | **No.** On plain prose the loop makes it slightly worse (perplexity 21.11 → 21.21). |
| 6 | Where can you loop at all? | Anywhere except the two ends. Looping a window that touches layer 0 or layer 27 loses 23–27 points. The best window is 7–10 (+3.16), not the 12–15 everyone uses, and it fails checks 4 and 5 the same way. |

**In plain words:** on this model the loop is real but narrow. It moves the score when answers are graded as free text, where a free step-size change gets most of the same gain. It does not show up when the question is asked properly, and it does not make the model better at language in general. Listing the options in the prompt is worth about eleven times more than the loop (pooled, +20.7 points against +1.86).

All numbers are changes against the unmodified model on the same questions, with 95% paired bootstrap intervals. "Pooled" means ARC-Easy and ARC-Challenge together, 3,548 questions.

## 1. Reproduction

Same model revision, same dataset revision, same prompt as `lm-eval`'s ARC tasks. Float32 here, bfloat16 in the original, which accounts for the small baseline differences.

| | ARC-Easy acc | ARC-Easy acc_norm | ARC-Challenge acc | ARC-Challenge acc_norm |
|---|---:|---:|---:|---:|
| Baseline, this repo | 65.32 | 57.95 | 33.11 | 38.14 |
| Baseline, original | 65.49 | 58.00 | 33.28 | 38.40 |
| Damped loop, this repo | **+1.85** [+0.93, +2.78] | **+3.07** [+2.19, +3.96] | **+1.88** [+0.60, +3.16] | +0.34 [−0.94, +1.62] |
| Damped loop, original | +1.77 | +3.16 | +1.62 | +0.77 |
| Heavy-ball loop, this repo | +0.25 [−0.59, +1.09] | +0.46 [−0.34, +1.26] | +0.94 [−0.26, +2.13] | −0.26 [−1.37, +0.85] |

The damped loop's gain is statistically solid on raw accuracy: on ARC-Easy it fixes 87 questions and breaks 43 (p = 0.0001).

## 2. The control nobody ran: change the step size, skip the loop

`x + a·F(x)` at layers 12–15. One call per layer. Zero extra compute.

![Step size, one call versus two](figures/step_size.png)

| Intervention at layers 12–15 | Extra layer calls | Pooled acc | Pooled acc_norm |
|---|---:|---:|---:|
| Damped loop (the tweet) | 4 | **+1.86** [+1.10, +2.62] | +2.17 [+1.44, +2.90] |
| Step × 0.5, no loop | 0 | +0.03 [−1.04, +1.07] | +0.90 [−0.17, +1.95] |
| Step × 0.6, no loop | 0 | +0.82 [−0.17, +1.78] | +1.86 [+0.87, +2.85] |
| Step × 0.7, no loop | **0** | **+1.32** [+0.48, +2.20] | +2.09 [+1.21, +2.96] |
| Step × 0.8, no loop | 0 | +0.85 [+0.11, +1.58] | +2.06 [+1.30, +2.85] |
| Step × 0.9, no loop | 0 | +0.59 [+0.08, +1.10] | +1.13 [+0.56, +1.69] |
| Step × 1.1, no loop | 0 | −0.34 [−0.79, +0.11] | −0.54 [−1.01, −0.06] |
| Step × 1.2, no loop | 0 | −0.54 [−1.24, +0.17] | −1.27 [−1.97, −0.59] |
| Step × 1.5, no loop | 0 | −1.92 [−2.93, −0.93] | −2.90 [−3.92, −1.92] |
| Output temperature only, best of 10 | 0 | +0.28 [−0.23, +0.79] | +0.31 [−0.25, +0.87] |

The response to step size is smooth. Steps above 1.0 hurt this benchmark. Steps below 1.0 help, most at about 0.7, and below that the gain fades again.

Head to head on the same questions, the loop beats step × 0.7 by +0.55 points on ARC-Easy (p = 0.29) and +0.51 on ARC-Challenge (p = 0.53). That difference is not distinguishable from zero with 3,548 questions. Against the neighbouring step sizes the loop's lead is clearer: +0.93 on ARC-Easy over × 0.75 (p = 0.04), and +0.93 and +1.19 over × 0.8 (p < 0.05 on both sets). So at these layers the loop is never behind a plain step-size change, and the best step size, which was picked after seeing the results, comes close to it.

This also explains why the heavy-ball variant does nothing: its two calls add up to a total step of 1.25, and steps above 1.0 hurt.

### Two calls, other step sizes

Someone in the original thread asked whether half-steps of 0.55 or 0.6 would do better than 0.5. They do worse. Two steps of size `a` each, at layers 12–15:

| a | 0.3 | 0.4 | 0.45 | **0.5** | 0.55 | 0.6 | 0.7 | 0.85 | 1.0 (naive loop) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ARC-Easy acc | +1.18 | +1.68 | +1.68 | **+1.85** | +1.26 | +0.93 | −0.17 | −1.01 | −2.61 |
| ARC-Challenge acc | +0.77 | +1.79 | +1.62 | **+1.88** | +0.94 | +0.94 | +0.26 | −0.68 | −1.54 |

Anything from 0.4 to 0.5 is the same within noise. Past 0.5 the total step exceeds what the model was trained with and the score falls.

### The loop's direction is meaningful, and noise of the same size does nothing

Take what the loop changes at each layer and apply `g` times it. `g = 0` is the unmodified model, `g = 1` is the loop, negative `g` is the opposite of the loop.

![Dose-response along the loop direction](figures/dose_response.png)

| g | −2 | −1 | −0.5 | 0.5 | **1** | 1.5 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled acc | −4.99 | −1.94 | −0.73 | +1.07 | **+1.86** | +1.94 | +1.27 | −0.25 | −5.05 |

The response is smooth and has the right shape: the opposite of the loop hurts by about as much as the loop helps, and going too far falls off. Six runs with a random change of exactly the same size per token all land between −0.37 and 0.00, and the loop's change taken from a different input lands at −0.03. So on this benchmark the loop is doing something specific, not just shaking the layers.

More sub-steps help slightly: three steps of ⅓ give +2.11 [+1.27, +2.96] for 8 extra calls, four steps of ¼ give +2.20 [+1.30, +3.10] for 12.

### The loop is not just a smaller step

The loop's change to a layer's output can be split into the part that only rescales the layer's own step and the part that points in a new direction. Applying each part alone:

| Applied at layers 12–15 | ARC-Easy acc | ARC-Challenge acc |
|---|---:|---:|
| Whole loop | +1.85 | +1.88 |
| Only the rescaling part (equivalent to a step of about 0.94) | +0.42 | +0.34 |
| Only the new-direction part | +1.43 | +0.94 |
| Step × 0.95, no loop | +0.46 | +0.85 |

So two different cheap changes to the same four layers each raise this score: a large shrink of the step, and the loop's small sideways correction. The loop is the gentler of the two. It disturbs plain-prose prediction a third as much as step × 0.7 (section 4) and does no damage on single-token answers, where the shrink does (section 3).

## 3. Ask the question properly and the gain is gone

`lm-eval`'s ARC format never shows the model the options. It scores how likely each answer's text is after `Question: … Answer:`. That mixes "is this the right answer" with "is this a likely string".

Second format: list the options, answer with one letter. Every answer is a single token read from the same position.

![Step size with single-token answers](figures/step_size_letters.png)

| | ARC-Easy | ARC-Challenge | Pooled change |
|---|---:|---:|---:|
| Baseline | **81.27** | **63.40** | |
| Damped loop | +0.46 | −0.34 | +0.20 [−0.76, +1.13] |
| Heavy-ball loop | +0.17 | 0.00 | +0.11 [−0.73, +0.93] |
| Step × 0.9 | +0.46 | −1.37 | −0.14 [−0.70, +0.39] |
| Step × 0.8 | −0.04 | −1.96 | −0.68 [−1.49, +0.14] |
| Step × 0.7 | −1.52 | −3.84 | **−2.28** [−3.30, −1.30] |
| Step × 1.2 | −2.40 | −0.34 | −1.72 [−2.54, −0.90] |
| Random change, same size as the loop's (2 seeds) | | | −1.24, −0.90 |

Here the model is best at exactly the step size it was trained with. The loop is harmless, which a random change of the same size is not, but it does not help.

## 4. Plain prose

WikiText-2 test, 400 windows of 256 tokens. Lower is better.

| | Perplexity | Change in loss, nats/token | Windows improved |
|---|---:|---:|---:|
| Baseline | 21.11 | | |
| Damped loop | 21.21 | +0.0049 [+0.0038, +0.0059] | 133 / 400 |
| Heavy-ball loop | 21.39 | +0.0132 [+0.0120, +0.0145] | 46 / 400 |
| Random change, same size as the loop's (2 seeds) | 21.23 | +0.0055, +0.0055 | 96, 100 / 400 |
| Step × 0.9 | 21.11 | −0.0001 [−0.0006, +0.0004] | 208 / 400 |
| Step × 0.8 | 21.20 | +0.0043 [+0.0033, +0.0053] | 131 / 400 |
| Step × 0.7 | 21.40 | +0.0137 [+0.0122, +0.0152] | 60 / 400 |
| Step × 1.1 | 21.20 | +0.0043 [+0.0038, +0.0049] | 78 / 400 |
| Naive loop (run twice, full steps) | 24.65 | +0.1552 [+0.1507, +0.1596] | 0 / 400 |

![Perplexity](figures/perplexity.png)

The paper reports slightly improved perplexity on 4B models, measured on LAMBADA. On 0.6B, measured on WikiText-2, it gets slightly worse, by about as much as a random change of the same size. Plain prose is predicted best at the step size the model was trained with.

## 5. What each layer does when you ask it twice

For every layer: how big is the loop's change compared with the layer's own step, and which way does it point?

![Self-consistency per layer](figures/self_consistency.png)

- Layers 1–26: the second look changes the answer by 8–29%, and almost always says "you went a bit too far" (negative cosine). These layers are smooth refiners.
- Layer 0 and layer 27: the second look disagrees by 89% and 624%. These are one-shot layers. Looping them breaks the model.
- At layers 12–15 the loop behaves like a step of about 0.93–0.96 plus a small sideways move.

This costs one forward pass and needs no labels. It is a cheap map of where a model can be looped.

## 6. Every window of four layers

The loop and the free step-size change, at each of the 25 positions in the stack, on text-scored ARC.

![Layer atlas](figures/layer_atlas.png)

| Window | Damped loop | Step × 0.7, no loop |
|---|---:|---:|
| 0–3 | **−27.40** | −2.85 |
| 4–7 | +1.32 | +1.44 |
| **7–10** | **+3.16** [+2.23, +4.09] | +1.78 |
| 8–11 | +2.76 | +2.20 |
| 10–13 | +1.78 | **+2.73** [+1.78, +3.69] |
| 12–15 (the tweet) | +1.86 | +1.32 |
| 16–19 | +0.87 | +0.25 |
| 20–23 | +0.87 | −1.04 |
| 24–27 | **−23.08** | −0.96 |

- **The ends are off limits.** This matches the probe in section 5: the two layers that disagree with themselves most are the two whose windows collapse.
- **The middle is broad.** The loop is positive at 22 of the 23 windows that avoid the ends. The usual 12–15 is not the best one.
- **The two interventions part ways in the upper half.** For windows starting at layers 16 to 20, the step-size change gives nothing (−1.04 to +0.25) while the loop keeps about one point (+0.87 to +1.30).

The best window was picked from 25, so it needs its own check. Layers 7–10, which give +3.16 on text-scored ARC (+2.95 and +3.36 on the two halves of the questions):

| Check on the best window (7–10) | Result |
|---|---:|
| Single-token answers, pooled | −0.76 [−1.75, +0.20] |
| Plain prose, perplexity | 21.11 → 21.56 |

Same pattern as 12–15, and stronger: the larger gain on text-scored answers comes with a larger cost on plain prose (+0.021 nats per token against +0.005).

## What is and is not established

- One model (Qwen3-0.6B-Base) and one benchmark family (ARC). Most of the controls were run at one window, 12–15. The paper itself says models below about 1.7B are a weak regime for looping, and it reports its larger gains on 4B models. None of this has been checked on larger models here.
- Step × 0.7 was the best of several step sizes, chosen after seeing results. The claim rests on the smooth trend, not on that one point.
- The loop's gain on text-scored ARC is statistically real. The finding is about what it means, not whether it exists.
- Float32 instead of bfloat16, because the GTX 1660 Ti has no native bfloat16.
- The fast scorer is checked against a plain one-sequence-per-choice scorer: largest difference 0.0001 nats, identical top choice on every question tested (`experiments/check_equivalence.py`).
- Each config is also reported on a fixed half of the questions held out by question id (`dev` / `test` in `results/*/summary.json`).

## Run it

```sh
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

The model is `Qwen/Qwen3-0.6B-Base`. It is downloaded from Hugging Face on first run, about 1.2 GB. The repo ships no weights, because none are changed.

**Try it on one question.**

```sh
python demo.py
python demo.py "Which gas do plants take in to make sugar?" "oxygen" "carbon dioxide" "nitrogen"
```

It prints each option's log-likelihood, scored the way `lm-eval` scores ARC, under four settings: the unmodified model, the damped loop at layers 12–15, step × 0.7 at layers 12–15, and the damped loop at layers 7–10. Then the unmodified model and the loop at 12–15 each write about 40 tokens. It takes under a minute on a 6 GB GPU.

**The experiments.**

```sh
python experiments/run.py smoke                  # 1 minute, 60 questions
python experiments/run.py reproduce controls decomp finer  # the tweet, then loop versus step size versus noise
python experiments/run.py temp letters ppl probe # the four checks above
python experiments/run.py layers letters_best ppl_best  # every window of four layers, then the best one re-checked
python experiments/report.py                     # tables, results/*/summary.json, figures/
```

Python 3.10 or newer.

Every configuration's per-choice log-likelihoods are saved under `results/`, so any number here can be recomputed without a GPU. The experiment commands reuse those saved results. To recompute everything from scratch, move `results/qwen3-0.6b-base/` aside first.

To add an intervention, add a branch to `_wrap` in [`looplab/core.py`](looplab/core.py). It receives the layer's input `h` and a function `field(h)` that returns the layer's update.

## Next

- The same five checks on Qwen3-1.7B and 4B, where the paper reports its larger gains.
- A generation task with exact-match grading.
- Non-language transformers (ViT, Whisper), which nobody has published.

## Credit

Lizhang Chen, Jonathan Li, Chen Liang, Ni Lao and Qiang Liu for the method. Ben Burtenshaw for a clean, pinned, per-question public result that made a controlled replication possible in an evening.
