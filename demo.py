"""Try the loop on one question. No weights change; the model is the same before and after.

    python demo.py
    python demo.py "Which gas do plants take in to make sugar?" "oxygen" "carbon dioxide" "nitrogen"

Each option is scored the way lm-eval scores ARC: the log-likelihood of ' {option}' after
'Question: {q}\\nAnswer:'. Higher is more likely. Then both models write a short answer.
"""

import sys

import torch

from looplab.core import build_task, intervene, load_model, score_reference

DAMPED = {"kind": "euler", "k": 2, "a": 0.5}
ARMS = [
    ("unmodified model", [], None),
    ("damped loop at layers 12-15", [12, 13, 14, 15], DAMPED),
    ("step x 0.7 at layers 12-15, no loop", [12, 13, 14, 15], {"kind": "scale", "a": 0.7}),
    ("damped loop at layers 7-10", [7, 8, 9, 10], DAMPED),
]
EXAMPLE = [  # from the ARC-Challenge train split, so not one of the scored test questions
    "Which property of a mineral can be determined just by looking at it?",
    "luster", "mass", "weight", "hardness",
]


def main():
    question, *options = sys.argv[1:] or EXAMPLE
    if len(options) < 2:
        sys.exit('usage: python demo.py "question" "option A" "option B" [...]')
    model, tok = load_model()
    prompt = f"Question: {question}\nAnswer:"
    task = build_task(tok, "demo", ["demo"], [prompt], [options], [0])
    print(f"model on {model.device} as {model.dtype}\n\n{prompt}")
    print("\nlog-likelihood of each option (higher wins)")
    print(f"{'':<38}" + "".join(f"{o[:12]:>14}" for o in options) + "   winner")
    for label, layers, spec in ARMS:
        with intervene(model, layers, spec):
            lls = score_reference(model, task)[0]
        print(f"{label:<38}" + "".join(f"{x:>14.2f}" for x in lls) + f"   {options[lls.argmax()]}")

    # Greedy generation. use_cache=False: the wrapped layers recompute the whole prefix every token.
    enc = tok(prompt, return_tensors="pt").to(model.device)
    for label, layers, spec in ARMS[:2]:
        with intervene(model, layers, spec), torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=40, do_sample=False, use_cache=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n{label} writes:\n  {text.strip()!r}")


if __name__ == "__main__":
    main()
