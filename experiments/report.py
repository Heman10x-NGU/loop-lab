"""Turn results/<tag>/arms.jsonl into tables, results/<tag>/summary.json and figures/*.png.

    python experiments/report.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "qwen3-0.6b-base"
DIR = ROOT / "results" / TAG


def load():
    """{'text': {arm: rec}, 'letters': {arm: rec}} — last write wins."""
    sets = {"text": {}, "letters": {}}
    for line in (DIR / "arms.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        style = "letters" if any(t.endswith("_letters") for t in rec["tasks"]) else "text"
        if len(rec["tasks"]) == 2:
            sets[style][rec["arm"]] = rec
    return sets


def ci(g, l, n, draws=20000):
    d = np.random.default_rng(0).multinomial(n, np.array([l, n - l - g, g]) / n, size=draws)
    return [float(x) for x in np.quantile((d[:, 2] - d[:, 0]) * 100 / n, [0.025, 0.975])]


def pooled(rec, metric, split="all"):
    """Both ARC sets pooled (3,548 questions)."""
    g = sum(t[metric][split]["wrong_to_right"] for t in rec["tasks"].values())
    l = sum(t[metric][split]["right_to_wrong"] for t in rec["tasks"].values())
    n = sum(t[metric][split]["n"] for t in rec["tasks"].values())
    return {"delta_pp": round(100 * (g - l) / n, 3), "ci95": [round(x, 3) for x in ci(g, l, n)],
            "wrong_to_right": g, "right_to_wrong": l, "n": n}


def summarise(sets):
    summary = {}
    for style, arms in sets.items():
        summary[style] = {}
        for name, rec in arms.items():
            e = {"group": rec["group"], "layers": rec["layers"], "spec": rec["spec"],
                 "extra_layer_calls": rec["extra_layer_calls"]}
            for m in ("acc", "acc_norm"):
                for split in ("all", "dev", "test"):
                    e[f"{m}_{split}"] = pooled(rec, m, split)
                for t, v in rec["tasks"].items():
                    e[f"{m}_{t}"] = v[m]["all"]
            summary[style][name] = e
    return summary


def fmt(x):
    return f"{x['delta_pp']:+.2f} [{x['ci95'][0]:+.2f},{x['ci95'][1]:+.2f}]"


def tables(summary):
    for style, arms in summary.items():
        if not arms:
            continue
        print(f"\n################ {style} answers — change in accuracy vs unmodified model, percentage points [95% CI]")
        print(f"{'arm':<30} calls  {'pooled acc':<22} {'pooled acc_norm':<22} {'dev acc':<22} {'test acc':<22}")
        last = None
        for name, e in arms.items():
            if e["group"] != last:
                print(f"--- {e['group']}")
                last = e["group"]
            print(f"{name:<30} +{e['extra_layer_calls']:<4} {fmt(e['acc_all']):<22} {fmt(e['acc_norm_all']):<22} "
                  f"{fmt(e['acc_dev']):<22} {fmt(e['acc_test']):<22}")


def figures(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
    blue, orange, grey, green = "#2f6fde", "#e8710a", "#8a8f98", "#1a9a5c"
    zero = {"delta_pp": 0.0, "ci95": [0.0, 0.0]}

    def curve(ax, pts, color, label, marker="o"):
        pts = sorted(pts, key=lambda p: p[0])
        x = np.array([p[0] for p in pts], float)
        y = np.array([p[1]["delta_pp"] for p in pts])
        lo = np.array([p[1]["ci95"][0] for p in pts])
        hi = np.array([p[1]["ci95"][1] for p in pts])
        ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0)
        ax.plot(x, y, "-" + marker, color=color, label=label, ms=5, lw=1.8)

    def pick(arms, kind, layers=(12, 13, 14, 15), **fixed):
        return [e for e in arms.values() if (e["spec"] or {}).get("kind") == kind and tuple(e["layers"]) == tuple(layers)
                and all((e["spec"] or {}).get(k) == v for k, v in fixed.items())]

    # ---- 1. step size: one call vs two calls vs temperature, for each answer format
    for style, metric, fname, title in [
        ("text", "acc_all", "step_size.png", "ARC, answers scored as text (lm-eval format)"),
        ("text", "acc_norm_all", "step_size_norm.png", "ARC, answers scored as text, length-normalised"),
        ("letters", "acc_all", "step_size_letters.png", "ARC, single-token answers (A/B/C/D)"),
    ]:
        arms = summary.get(style) or {}
        scale = [(e["spec"]["a"], e[metric]) for e in pick(arms, "scale")]
        if len(scale) < 3:
            continue
        fig, ax = plt.subplots(figsize=(7.8, 4.5))
        curve(ax, scale + [(1.0, zero)], grey, "one step of that length: no loop, zero extra compute", "s")
        loop = [(2 * e["spec"]["a"], e[metric]) for e in pick(arms, "euler", k=2)]
        if loop:
            curve(ax, loop, blue, "two half-length steps: the loop, +4 layer calls (1.0 is the tweet)")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(1, color=grey, lw=0.8, ls=":")
        ax.set_xlabel("total step length at layers 12–15   (1.0 = what the model was trained with)")
        ax.set_ylabel("accuracy change vs. unmodified model (pp)")
        ax.set_title(f"Qwen3-0.6B · {title} · 3,548 questions", fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / fname)
        plt.close(fig)

    arms = summary.get("text") or {}

    # ---- 2. dose-response along the loop's own direction, with nulls
    dose = [(e["spec"]["g"], e["acc_all"]) for e in pick(arms, "dose")]
    if len(dose) >= 3:
        fig, ax = plt.subplots(figsize=(7.8, 4.5))
        curve(ax, dose + [(0.0, zero)], blue, "L(x) + g · (what the loop changes)")
        nulls = [e["acc_all"]["delta_pp"] for e in arms.values() if e["group"] == "null"]
        if nulls:
            ax.axhspan(min(nulls), max(nulls), color=orange, alpha=0.22, lw=0,
                       label=f"a change of the same size in a meaningless direction ({len(nulls)} runs)")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(1, color=grey, lw=0.8, ls=":")
        ax.set_xlabel("g     0 = unmodified model · 1 = the tweet's loop · negative = anti-loop")
        ax.set_ylabel("accuracy change (pp)")
        ax.set_title("Dose-response along the loop's own direction · layers 12–15", fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out / "dose_response.png")
        plt.close(fig)

    # ---- 3. temperature: no layer touched
    temp = [(e["spec"]["t"], e) for e in arms.values() if (e["spec"] or {}).get("kind") == "temp"]
    if len(temp) >= 3:
        fig, ax = plt.subplots(figsize=(7.8, 4.2))
        zz = {"acc_all": zero, "acc_norm_all": zero}
        curve(ax, [(t, e["acc_all"]) for t, e in temp + [(1.0, zz)]], blue, "accuracy")
        curve(ax, [(t, e["acc_norm_all"]) for t, e in temp + [(1.0, zz)]], orange, "length-normalised accuracy", "s")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_ylim(-4, 3)
        ax.set_xlabel("output temperature T (logits / T), no layer modified")
        ax.set_ylabel("accuracy change (pp)")
        ax.set_title("Changing only the model's confidence does not reproduce the gain", fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out / "temperature.png")
        plt.close(fig)

    # ---- 4. layer atlas: sliding window of four
    win = {g: sorted([e for e in arms.values() if e["group"] == g], key=lambda e: e["layers"][0])
           for g in ("window4", "window4_scale")}
    if len(win["window4"]) >= 5:
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        for g, color, label, off in [("window4_scale", grey, "step size ×0.7, no loop (free)", -0.2),
                                     ("window4", blue, "damped loop (+4 layer calls)", 0.2)]:
            recs = win[g]
            if not recs:
                continue
            x = np.array([e["layers"][0] for e in recs]) + off
            y = np.array([e["acc_all"]["delta_pp"] for e in recs])
            lo = np.array([e["acc_all"]["ci95"][0] for e in recs])
            hi = np.array([e["acc_all"]["ci95"][1] for e in recs])
            ax.bar(x, y, width=0.38, color=color, label=label)
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor="k", elinewidth=0.6, capsize=1.2)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(-10, 4)
        ax.set_xlabel("first layer of the 4-layer window (the model has layers 0–27)")
        ax.set_ylabel("accuracy change (pp)")
        ax.set_title("Where in the stack does it work?  Qwen3-0.6B · ARC · 3,548 questions", fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5, loc="lower center")
        fig.tight_layout()
        fig.savefig(out / "layer_atlas.png")
        plt.close(fig)

    # ---- 4b. self-consistency profile: how much does a layer's update change if you ask it again half a step later?
    pr = DIR / "probe.json"
    if pr.exists():
        probe = json.loads(pr.read_text())
        x = np.array(sorted(int(k) for k in probe))
        ratio = np.array([probe[str(i)]["ratio"] for i in x])
        cos = np.array([probe[str(i)]["cos"] for i in x])
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True)
        a1.bar(x, ratio, color=[orange if r > 0.5 else blue for r in ratio], width=0.75)
        a1.set_yscale("log")
        a1.set_ylabel("|loop's change| / |layer's step|")
        a1.set_title("How much does each layer's answer change when you ask it again half a step later?", fontsize=10.5)
        a2.bar(x, cos, color=grey, width=0.75)
        a2.axhline(0, color="k", lw=0.8)
        a2.set_ylabel("cosine(loop's change, step)")
        a2.set_xlabel("layer index   (negative cosine = the second look says 'you went too far')")
        fig.tight_layout()
        fig.savefig(out / "self_consistency.png")
        plt.close(fig)

    # ---- 5. perplexity on plain prose
    p = DIR / "ppl.json"
    if p.exists():
        ppl = json.loads(p.read_text())
        pts = sorted(((float(k.split("__a")[1].split("__")[0]), v) for k, v in ppl.items()
                      if k.startswith("scale") and k.endswith("L12-15")), key=lambda p: p[0])
        fig, ax = plt.subplots(figsize=(7.8, 4.2))
        x = [a for a, _ in pts] + [1.0]
        y = [100 * v["delta_nats"] for _, v in pts] + [0.0]
        order = np.argsort(x)
        ax.plot(np.array(x)[order], np.array(y)[order], "-s", color=grey, label="step size only (1 call per layer)", ms=5)
        for key, color, label in [("euler__a0.5_k2__L12-15", blue, "damped loop (the tweet)"),
                                  ("heavy__beta0.5__L12-15", orange, "heavy-ball loop"),
                                  ("euler__a1.0_k2__L12-15", green, "naive loop (run twice)")]:
            if key in ppl:
                ax.axhline(100 * ppl[key]["delta_nats"], color=color, lw=1.6, ls="--", label=label)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(-3, 12)
        ax.set_xlabel("step size a at layers 12–15")
        ax.set_ylabel("change in loss on plain prose (×0.01 nats/token, lower is better)")
        ax.set_title("WikiText-2: does the intervention make the model a better language model?", fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out / "perplexity.png")
        plt.close(fig)
    print("figures ->", out)


if __name__ == "__main__":
    s = summarise(load())
    (DIR / "summary.json").write_text(json.dumps(s, indent=1))
    tables(s)
    figures(s)
