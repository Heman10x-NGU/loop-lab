# Design: bolt-on sleep for a frozen language model

Status: design only. Nothing here has been run yet.

## The question

Two recent papers train language models that "sleep": they spend extra passes on text they have already read, so that later text is predicted better. Both train the whole model with sleep built in. Neither tries it on an existing pretrained model, with a frozen backbone, or below 100M trained parameters.

**Can sleep be added to a frozen pretrained model (Qwen3-0.6B) by training well under 1% of its parameters, on one small GPU, without changing how the model behaves when it is awake?**

Sources, read in full:

- A: Lee et al., *Sample-Efficient In-Context Adaptation via Sleep*, [arXiv 2611.32802](https://arxiv.org/abs/2611.32802)
- B: Lee, McLeish, Goldstein, Fanti, *Language Models Need Sleep*, [arXiv 2605.26099](https://arxiv.org/abs/2605.26099)
- C: *Decoding Looped Transformers Better for (Almost) Free* (LoopCD), [arXiv 2610.02185](https://arxiv.org/abs/2610.02185)
- This repo's results on looping the same model ([README](../README.md))

## From the ground up

**1. What a model remembers.** When a transformer reads a token, every layer stores two vectors for it: a key and a value. This store is the KV cache. Later tokens never look at the earlier words again. They only look at these stored keys and values. So the KV cache *is* the model's memory of the context.

**2. The memory is written in a hurry.** The entry for token 50 is computed the moment token 50 arrives, in one pass, knowing nothing about tokens 51 onward. It is never revised.

**3. Looping versus sleeping.** Both re-run layers. They differ in *when* and *for what*.

| | Looping | Sleeping |
|---|---|---|
| Extra passes happen | on every token, while predicting it | once per finished chunk of 256 tokens |
| Extra passes are for | a better next-token guess now | a better memory entry for later |
| Cost while generating | every token is slower | about 3–8% slower in total (paper A) |
| Memory | grows with loop count in trained loopers | unchanged |

**4. What sleep does in paper A.** After each window of 256 tokens, run N−1 more passes over that window. Use the results to overwrite the window's keys and values in every layer, through a small learned gate that mixes old and new. The prediction for the window itself is not changed. Only later tokens benefit.

**5. What sleep does in paper B.** A different memory: a matrix of "fast weights" inside state-space layers. Sleep passes write the context into that matrix, then the KV cache is thrown away. This needs a hybrid architecture that Qwen3 does not have, so this design follows paper A.

**6. What paper A measured.** A model with 4 passes per window needed 2.39× fewer context tokens to reach the same loss as the plain model at 16k tokens of context. On inputs shorter than one window the sleep models were slightly worse (58.55 against 58.95 average accuracy).

## What tonight's loop experiments change about the design

| Finding in this repo | Consequence for sleep on a frozen model |
|---|---|
| Looping layers 12–15 for *prediction* does not help in general (no gain on single-token answers, slightly worse perplexity) | Do not spend the extra passes on prediction. Spend them on memory, which is paper A's own hypothesis. |
| Layers 0 and 27 change their answer by 89% and 624% when asked twice; layers 1–26 by 8–29% | Paper A recurs the whole stack, feeding the top output back to the bottom. A frozen model cannot take that. Recur inside the stack, where layers are self-consistent. |
| A naive second pass costs 0.155 nats/token; two damped half-steps cost 0.005 | Sleep passes must be damped, or the refined memory lands far from what later layers expect. |
| A step-size change with no loop moved one benchmark as much as the loop did | Every sleep result needs a control that has the same trained parameters and no extra passes. |

## The design

Name for now: **nap**. A wrapper around a frozen model.

### Awake path: unchanged

Tokens are read and predicted by the original model with its original weights. Output for any text shorter than one window is bit-identical to the base model. This is a hard requirement and a test, not a hope. It removes paper A's short-context regression by construction.

### Nap pass: once per finished window

```
when positions s..e (W = 256 tokens) are complete:
    h = hidden states of the window entering layer a          # a = 12, from the awake pass
    repeat N-1 times:
        for layer l in a..b:                                  # b = 15
            m = h + 0.5 * (L_l(h) - h)                        # damped half-steps, causal attention,
            h = m + 0.5 * (L_l(m) - m)                        # reading the existing cache for 1..s-1
    run layers b+1..27 once on h                              # carries the refinement upward
    for each layer l in a..27:
        K_new, V_new = key/value projections of the refined states
        g = sigmoid(w1 * K_new + w2 * K_old + c)              # per-dimension gate, learned
        K_cache[s..e] = g * K_old + (1 - g) * K_new           # same for V, separate gate
```

Choices and why:

- **Causal, not bidirectional.** Paper A's ablation found the two within 0.001 nats. Causal is what the frozen model was trained on.
- **Middle layers, layer by layer.** From the probe above. Paper A found full-stack recurrence best when training from scratch. That option is not open to a frozen backbone.
- **Per-dimension gates.** Paper A's gate is a full matrix. On Qwen3-0.6B (key/value width 1,024, 28 layers) that would be about 117M parameters. Per-dimension gates are 3 × 1,024 numbers per key or value per layer: about **100,000 parameters for layers 12–27**, 0.02% of the model.
- **Gate initialised to "keep old".** At step zero the wrapper is exactly the base model.

### Three rungs, each a publishable result by itself

**Rung 0: no training (about 2 hours on the GTX 1660 Ti).** Replace the learned gate with one fixed number γ and sweep it. Four conditions on long documents, measuring loss on the *second and later* windows:

| Memory written by | Prediction made by | What it tests |
|---|---|---|
| plain pass | plain pass | baseline |
| plain pass | looped pass | looping for prediction (tonight's result) |
| **looped pass** | **plain pass** | **looping for memory: the sleep hypothesis** |
| looped pass | looped pass | both |

Expected: small or null. Later layers were trained to read memory written by the plain pass. Neither paper shows any effect without training. A clean null is still new, and it is the reason for rung 1.

**Rung 1: train only the gates.** Backbone frozen. Loss is next-token loss on window 2 onward. Gradients flow through the refined keys and values into the gates. About 100k trainable parameters.

**Rung 2: add a low-rank adapter that is active only during nap passes.** Rank 8–16 on the attention projections of layers 12–15. The awake path still uses the original weights, so the bit-identical guarantee holds. About 1–2M trainable parameters.

**Optional rung 3: contrast awake and napped predictions.** LoopCD sharpens a looped model's output by contrasting the last loop with the first: `z = z_strong + λ (z_strong − z_weak)`. Sleep produces the same kind of pair for free: predictions reading the refined memory against predictions reading the original memory. Only worth trying if rung 1 or 2 shows the refined memory is the stronger one. It doubles KV memory.

## How it will be judged

**Primary metric**, copied from paper A so the numbers are comparable: loss on the final 256 tokens of a document as the amount of preceding context grows (512 to 4,096 tokens), and the ratio of context needed to match the plain model.

**Task metrics:**

- Many-shot in-context classification with meaningless labels (SST-2 with `foo`/`bar`, TREC), where each block of examples is napped on. Both papers use this family.
- A synthetic multi-hop recall task (chains of `a → b`, `b → c` facts, then "what does a lead to after 4 hops?"). Paper B shows this kind of task separates 1, 2 and 4 passes cleanly.

**Controls. Without these the result is not believable:**

| Control | Rules out |
|---|---|
| Same gates trained with N = 1 (no extra passes) | "the trained parameters did it, not the sleep" |
| Plain model given more context at equal compute; plain Qwen3-1.7B | "a bigger or longer plain model is the better buy" |
| Awake output diffed against the base model | hidden regressions on short inputs |
| Random-direction memory edits of the same size | "any perturbation helps" |
| Two answer formats and plain-prose loss | a scoring artifact, as found for the loop |
| Documents written after the model's training cutoff | memorised evaluation text |
| Config chosen on one half of the documents, reported on the other, paired bootstrap | picking the best of many runs |

## Compute

| Rung | Trainable parameters | Where | Rough time |
|---|---:|---|---|
| 0 | 0 | this GTX 1660 Ti | about 2 hours |
| 1 | about 100k | this GPU for a pilot (two windows, batch 2, float32) | hours; slow but possible |
| 2 | 1–2M | a 16 GB GPU with half precision | not estimated yet |

Paper B's fine-tuning runs used 1–2 H100-days each with the full model unfrozen. This design trains at least 1,000× fewer parameters, on shorter contexts, and has not been costed beyond the pilot.

## What could kill it

1. **The frozen model cannot read refined memory.** Likely at rung 0. Rung 1 exists to fix exactly this, and paper A needed gates for the same reason (without them loss spikes at window boundaries).
2. **The budget is too small.** Paper A's smallest positive result used about 2 billion training tokens from scratch. Paper B saw gaps open within 300–1,000 fine-tuning steps, but on a different memory mechanism with the whole model unfrozen.
3. **Only the middle layers' memory is refined.** Paper A refines every layer's. Half the stack may be too little.
4. **The gain appears only on one metric.** Tonight's loop result did. The control table is there to catch this early.

Rung 0 is more likely null than not. Rung 1 is a genuine open question. Each rung is reported whatever it shows.

## What would make it worth posting

- Positive: "A frozen 0.6B model learns to sleep with 100k trained parameters, and its awake behaviour is bit-identical."
- Null with controls: "Sleep does not transfer to a frozen model through gates alone; here is how much of the model has to be unfrozen before it does." Rung 2 then becomes a dose-response over adapter rank.
