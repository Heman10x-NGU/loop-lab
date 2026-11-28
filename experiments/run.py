"""Run named experiment stages. Every arm is cached on disk, so stages can be re-run and resumed.

    python experiments/run.py smoke                 # 60 questions, checks the plumbing
    python experiments/run.py reproduce controls    # the tweet's arms, then: loop, step size, or noise?
    python experiments/run.py temp letters          # is it calibration? temperature + single-token answers
    python experiments/run.py probe                 # geometry of the loop's change, per layer
    python experiments/run.py layers                # which layers respond, to the loop and to step size
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from looplab.core import Runner, correct, load_arc, load_model  # noqa: E402

TAG = "qwen3-0.6b-base"
WINDOW = [12, 13, 14, 15]  # the window used in the tweet and in the paper for Qwen3-0.6B/1.7B
N_LAYERS = 28
DAMPED = {"kind": "euler", "k": 2, "a": 0.5}


def reproduce(r):
    r.arm(WINDOW, DAMPED, "reproduce")                               # damped Euler
    r.arm(WINDOW, {"kind": "heavy", "beta": 0.5}, "reproduce")       # heavy-ball


def controls(r):
    # 1. Step size only. One call per layer, zero extra compute. If this matches the loop,
    #    the gain is not coming from looping.
    for a in (0.5, 0.7, 0.8, 0.9, 1.1, 1.2, 1.35, 1.5):
        r.arm(WINDOW, {"kind": "scale", "a": a}, "scale")
    # 2. Two calls, different step sizes. a=0.5 is damped Euler, a=1.0 is the naive loop.
    for a in (0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.85, 1.0):
        r.arm(WINDOW, {"kind": "euler", "k": 2, "a": a}, "euler2")
    # 3. More sub-steps of the same total length.
    for k in (3, 4):
        r.arm(WINDOW, {"kind": "euler", "k": k, "a": round(1 / k, 4)}, "eulerK")
    # 4. Dose-response along the loop's own direction. A real effect should be monotone in g
    #    near 0 and the anti-loop (g<0) should hurt.
    for g in (-2.0, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        r.arm(WINDOW, {"kind": "dose", "g": g}, "dose")
    # 5. Nulls: a change of exactly the same size, pointing somewhere meaningless.
    for seed in range(6):
        r.arm(WINDOW, {"kind": "noise", "seed": seed}, "null")
    r.arm(WINDOW, {"kind": "shuffle"}, "null")


def decomp(r):
    # Which part of the loop's change carries the gain: the rescaling of the step, or the new direction?
    r.arm(WINDOW, {"kind": "par"}, "decomp")
    r.arm(WINDOW, {"kind": "orth"}, "decomp")
    r.arm(WINDOW, {"kind": "scale", "a": 0.95}, "scale")


def temp(r):
    # Touch no layer at all: only divide the output logits by T. If this reproduces the gain,
    # the "improvement" is the scoring rule reacting to a change in confidence.
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0, 3.0):
        r.arm([], {"kind": "temp", "t": t}, "temp")


def finer(r):
    # A finer step-size grid around the optimum, and the head-to-head that matters.
    for a in (0.6, 0.65, 0.75, 0.85):
        r.arm(WINDOW, {"kind": "scale", "a": a}, "scale")
    duel = {f"loop_vs_scale{a}": r.versus((WINDOW, {"kind": "scale", "a": a}), (WINDOW, DAMPED))
            for a in (0.6, 0.65, 0.7, 0.75, 0.8)}
    (r.dir / f"versus_{'_'.join(t.name for t in r.tasks)}.json").write_text(json.dumps(duel, indent=1))
    for name, res in duel.items():
        print(name, {t: f"{v['acc']['delta_pp']:+.2f} p={v['acc']['p_mcnemar']:.2f}" for t, v in res.items()}, flush=True)


def letters(r):
    # Same questions, single-token answers. Temperature cannot change the winner here.
    reproduce(r)
    for a in (0.7, 0.8, 0.6, 0.9, 1.1, 1.2):
        r.arm(WINDOW, {"kind": "scale", "a": a}, "scale")
    for seed in range(2):
        r.arm(WINDOW, {"kind": "noise", "seed": seed}, "null")


BEST = [7, 8, 9, 10]  # the best loop window in the sweep on text-scored ARC


def letters_best(r):
    # Does the best window from the sweep survive single-token answers?
    r.arm(BEST, DAMPED, "window4")
    r.arm([10, 11, 12, 13], {"kind": "scale", "a": 0.7}, "window4_scale")


def ppl_best(model, tok):
    import numpy as np

    from looplab.core import RESULTS, arm_name, intervene, token_nll, wikitext_windows

    windows = wikitext_windows(tok)
    path = RESULTS / TAG / "ppl.json"
    out = json.loads(path.read_text())
    base = token_nll(model, windows).mean(1)
    rng = np.random.default_rng(0)
    for layers_, spec in [(BEST, DAMPED), ([10, 11, 12, 13], {"kind": "scale", "a": 0.7})]:
        with intervene(model, layers_, spec):
            nll = token_nll(model, windows).mean(1)
        boot = (nll - base)[rng.integers(0, len(nll), size=(5000, len(nll)))].mean(1)
        name = arm_name(layers_, spec)
        out[name] = {"ppl": float(np.exp(nll.mean())), "delta_nats": float((nll - base).mean()),
                     "ci95_nats": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
                     "windows_better": int((nll < base).sum()), "windows": len(nll)}
        print(f"[ppl] {name:<28} ppl {out[name]['ppl']:.3f}   d(nats/token) {out[name]['delta_nats']:+.4f}", flush=True)
        path.write_text(json.dumps(out, indent=1))


def layers(r):
    for start in range(0, N_LAYERS - 3):            # sliding window of 4: loop vs free step-size change
        w = list(range(start, start + 4))
        r.arm(w, {"kind": "scale", "a": 0.7}, "window4_scale")
        r.arm(w, DAMPED, "window4")


def layers1(r):
    for i in range(N_LAYERS):                       # one layer at a time
        r.arm([i], {"kind": "scale", "a": 0.7}, "single_layer_scale")
        r.arm([i], DAMPED, "single_layer")


def probe(r):
    stats = {}
    r.arm(list(range(N_LAYERS)), {"kind": "dose", "g": 0.0}, "probe", probe=stats)
    out = {str(k): {"cos": v["cos"] / v["n"], "ratio": v["ratio"] / v["n"]} for k, v in sorted(stats.items())}
    (r.dir / "probe.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"layer {k:>2}  cos(D,F) {v['cos']:+.3f}   |D|/|F| {v['ratio']:.3f}   "
              f"=> loop acts like step size {1 + v['cos'] * v['ratio']:.3f}", flush=True)


def ppl(model, tok):
    """Perplexity on plain prose. Paired per-window bootstrap against the unmodified model."""
    import numpy as np

    from looplab.core import RESULTS, arm_name, intervene, token_nll, wikitext_windows

    windows = wikitext_windows(tok)
    arms = [([], None), (WINDOW, DAMPED), (WINDOW, {"kind": "heavy", "beta": 0.5}),
            (WINDOW, {"kind": "euler", "k": 2, "a": 1.0})]
    arms += [(WINDOW, {"kind": "scale", "a": a}) for a in (0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.35)]
    arms += [(WINDOW, {"kind": "noise", "seed": s}) for s in range(2)]
    path = RESULTS / TAG / "ppl.json"
    base, out = None, (json.loads(path.read_text()) if path.exists() else {})  # keep ppl_best's entries
    rng = np.random.default_rng(0)
    for layers_, spec in arms:
        with intervene(model, layers_, spec):
            nll = token_nll(model, windows).mean(1)          # mean nats/token, per window
        base = nll if base is None else base
        boot = (nll - base)[rng.integers(0, len(nll), size=(5000, len(nll)))].mean(1)
        name = arm_name(layers_, spec)
        out[name] = {"ppl": float(np.exp(nll.mean())), "delta_nats": float((nll - base).mean()),
                     "ci95_nats": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
                     "windows_better": int((nll < base).sum()), "windows": len(nll)}
        print(f"[ppl] {name:<28} ppl {out[name]['ppl']:.3f}   d(nats/token) {out[name]['delta_nats']:+.4f} "
              f"[{out[name]['ci95_nats'][0]:+.4f},{out[name]['ci95_nats'][1]:+.4f}]   "
              f"better on {out[name]['windows_better']}/{len(nll)} windows", flush=True)
        path.write_text(json.dumps(out, indent=1))


STAGES = {"reproduce": reproduce, "controls": controls, "temp": temp, "finer": finer, "decomp": decomp,
          "letters": letters, "letters_best": letters_best, "layers": layers, "layers1": layers1, "probe": probe}


def main():
    stages = sys.argv[1:] or ["smoke"]
    model, tok = load_model()
    print(f"model on {model.device} as {model.dtype}", flush=True)
    if stages == ["smoke"]:
        r = Runner(model, tok, [load_arc(tok, "ARC-Easy", limit=60)], "smoke")
        reproduce(r)
        r.arm(WINDOW, {"kind": "dose", "g": 1.0}, "smoke")   # must equal damped Euler
        r.arm(WINDOW, {"kind": "scale", "a": 1.0}, "smoke")  # must equal baseline
        r.arm([], {"kind": "temp", "t": 1.0}, "smoke")       # must equal baseline
        r = Runner(model, tok, [load_arc(tok, "ARC-Easy", limit=60, style="letters")], "smoke")
        reproduce(r)
        return
    runners = {}
    for name in stages:
        if name == "ppl":
            print("=== stage ppl", flush=True)
            ppl(model, tok)
            continue
        if name == "ppl_best":
            print("=== stage ppl_best", flush=True)
            ppl_best(model, tok)
            continue
        style = "letters" if name.startswith("letters") else "text"
        if style not in runners:
            tasks = [load_arc(tok, "ARC-Easy", style=style), load_arc(tok, "ARC-Challenge", style=style)]
            runners[style] = Runner(model, tok, tasks, TAG)
            for t in tasks:
                ok = correct(t, runners[style].base[t.name])
                print(f"baseline {t.name}: n={t.n} acc {100*ok['acc'].mean():.2f} "
                      f"acc_norm {100*ok['acc_norm'].mean():.2f}", flush=True)
        print(f"=== stage {name}", flush=True)
        STAGES[name](runners[style])


if __name__ == "__main__":
    main()
