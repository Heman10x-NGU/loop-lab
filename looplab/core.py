"""loop-lab core: inference-time layer interventions on a frozen causal LM,
scored with the same multiple-choice log-likelihood protocol lm-eval uses.

Everything here is training-free. No weights change. An "intervention" replaces
one decoder layer's forward  L(x) = x + F(x)  with some other function of x and F.

Interventions (all per layer, "layer-mode" in the paper's words):

  scale   a          x + a*F(x)                       1 call   step-size only, NO loop
  euler   k, a       k steps of  x <- x + a*F(x)      k calls  a=1/k is "damped Euler"
  heavy   beta       damped Euler k=2 + beta*(m - x)  2 calls  heavy-ball momentum
  dose    g          L(x) + g*D(x)                    2 calls  D = damped2(x) - L(x)
                                                               g=0 baseline, g=1 damped Euler,
                                                               g=-1 "anti-loop", g=2 extrapolated
  par / orth         L(x) + part of D                 2 calls  D split into "rescales the step" / "new direction"
  noise   seed       L(x) + eps, |eps| = |D(x)|       (2)      random direction, same size as the loop's change
  shuffle            L(x) + D(other sequence)         (2)      the loop's change from a different input
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

MODEL = "Qwen/Qwen3-0.6B-Base"
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


# ----------------------------------------------------------------------------- model

def load_model(model_id: str = MODEL, revision: str | None = MODEL_REVISION, dtype: str = "auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dtype == "auto":
        # bf16 where the GPU really has it (what the paper and Ben used); fp32 otherwise.
        native_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        torch_dtype = torch.bfloat16 if native_bf16 else torch.float32
    else:
        torch_dtype = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch_dtype)
    model = model.to(device).eval().requires_grad_(False)
    model.config.use_cache = False
    return model, tok


def decoder_layers(model):
    return model.model.layers


# ----------------------------------------------------------------------------- interventions

def _wrap(forward, spec: dict, state: dict):
    kind = spec["kind"]

    def call(h, **kw):
        if kw.get("past_key_values") is not None:
            raise ValueError("loop-lab interventions need a cache-free forward")
        out = forward(h, **kw)
        return out[0] if isinstance(out, tuple) else out

    def field(h, **kw):  # F(x) = L(x) - x : the update this layer wants to make
        return call(h, **kw) - h

    def loop_delta(h, **kw):
        """f0 = F(x);  D = damped-Euler-2(x) - L(x) = 0.5*(F(x + 0.5 F(x)) - F(x))."""
        f0 = field(h, **kw)
        d = 0.5 * (field(h + 0.5 * f0, **kw) - f0)
        return f0, d

    def new_forward(h, **kw):
        if kind == "scale":
            return h + spec["a"] * field(h, **kw)
        if kind == "euler":
            k = spec.get("k", 2)
            a = spec.get("a", 1.0 / k)
            x = h
            for _ in range(k):
                x = x + a * field(x, **kw)
            return x
        if kind == "heavy":
            f0 = field(h, **kw)
            m = h + 0.5 * f0
            return m + 0.5 * field(m, **kw) + spec.get("beta", 0.5) * (m - h)
        f0, d = loop_delta(h, **kw)
        if "probe" in state:  # geometry diagnostics: how does the loop's change relate to the step?
            p = state["probe"].setdefault(spec["_layer"], {"cos": 0.0, "ratio": 0.0, "n": 0})
            cos = torch.nn.functional.cosine_similarity(d.float(), f0.float(), dim=-1)
            ratio = d.float().norm(dim=-1) / f0.float().norm(dim=-1).clamp_min(1e-9)
            p["cos"] += cos.sum().item()
            p["ratio"] += ratio.sum().item()
            p["n"] += cos.numel()
        if kind == "dose":
            return h + f0 + spec["g"] * d
        if kind in ("par", "orth"):
            # Split the loop's change into the part that only rescales the layer's own step (parallel
            # to F) and the part that points somewhere new (orthogonal to F). Apply one of them.
            coef = (d.float() * f0.float()).sum(-1, keepdim=True) / f0.float().pow(2).sum(-1, keepdim=True).clamp_min(1e-12)
            par = (coef * f0.float()).to(d.dtype)
            return h + f0 + (par if kind == "par" else d - par)
        if kind == "noise":
            eps = torch.randn(d.shape, generator=state["gen"], device=d.device, dtype=torch.float32)
            eps = eps * (d.float().norm(dim=-1, keepdim=True) / eps.norm(dim=-1, keepdim=True))
            return h + f0 + eps.to(d.dtype)
        if kind == "shuffle":
            return h + f0 + torch.roll(d, shifts=1, dims=0)
        raise ValueError(f"unknown intervention kind {kind!r}")

    return new_forward


@contextmanager
def intervene(model, layers, spec: dict | None, probe: dict | None = None):
    """Apply `spec` independently at each layer index in `layers` for the duration of the block."""
    if not spec or not layers:
        yield
        return
    mods = [decoder_layers(model)[i] for i in layers]
    originals = [m.forward for m in mods]
    state = {}
    if spec["kind"] == "noise":
        state["gen"] = torch.Generator(device=model.device).manual_seed(spec.get("seed", 0))
    if probe is not None:
        state["probe"] = probe
    try:
        for i, m, f in zip(layers, mods, originals, strict=True):
            m.forward = _wrap(f, {**spec, "_layer": i}, state)
        yield
    finally:
        for m, f in zip(mods, originals, strict=True):
            m.forward = f


def extra_calls(layers, spec) -> int:
    """Extra decoder-layer calls per forward pass, relative to the unmodified model."""
    if not spec:
        return 0
    per = {"scale": 0, "temp": 0, "euler": spec.get("k", 2) - 1}.get(spec["kind"], 1)
    return per * len(layers)


def arm_name(layers, spec) -> str:
    if not spec:
        return "baseline"
    params = "_".join(f"{k}{v}" for k, v in sorted(spec.items()) if k != "kind")
    lay = "" if not layers else f"L{layers[0]}" if len(layers) == 1 else f"L{layers[0]}-{layers[-1]}"
    return "__".join(x for x in (spec["kind"], params, lay) if x)


# ----------------------------------------------------------------------------- data

@dataclass
class MCTask:
    name: str
    ids: list[str]
    gold: np.ndarray            # [n] index of the right choice
    seqs: list[list[int]]       # flat list of token-id sequences (context + choice)
    cont_len: list[int]         # tokens belonging to the choice, per sequence
    owner: np.ndarray           # [n_seqs, 2] -> (question index, choice index)
    char_len: np.ndarray        # [n, max_choices] choice length in characters (nan padded)

    @property
    def n(self):
        return len(self.ids)

    def dev_mask(self) -> np.ndarray:
        """Deterministic 50/50 split by question id. Choose configs on dev, report on test."""
        return np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 2 == 0 for i in self.ids])


def arc_fields(subset: str, style: str = "text", limit: int | None = None) -> dict:
    """ARC test questions as prompt strings. No tokenizer or model needed.

    style="text":    lm-eval's exact prompt, 'Question: {q}\\nAnswer:' + ' {choice text}'.
                     Choices have different lengths, so the score depends on calibration.
    style="letters": the choices are listed in the prompt and the model answers ' A' / ' B' / ...
                     Every answer is one token read from the SAME position, so no rescaling of the
                     output distribution (temperature) can change which one wins.
    """
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", subset, split="test", revision=ARC_REVISION)
    if limit:
        ds = ds.select(range(limit))
    name = {"ARC-Easy": "arc_easy", "ARC-Challenge": "arc_challenge"}[subset]
    gold = [c["label"].index(k) for c, k in zip(ds["choices"], ds["answerKey"])]
    if style == "text":
        contexts = [f"Question: {q}\nAnswer:" for q in ds["question"]]
        choices = [c["text"] for c in ds["choices"]]
    else:
        name += "_letters"
        letters = "ABCDEFGH"
        contexts = [
            f"Question: {q}\n" + "".join(f"{letters[i]}. {t}\n" for i, t in enumerate(c["text"])) + "Answer:"
            for q, c in zip(ds["question"], ds["choices"])
        ]
        choices = [[letters[i] for i in range(len(c["text"]))] for c in ds["choices"]]
    return {"name": name, "ids": list(ds["id"]), "contexts": contexts, "choices": choices, "gold": gold}


def load_arc(tok, subset: str, limit: int | None = None, style: str = "text") -> MCTask:
    return build_task(tok, **arc_fields(subset, style, limit))


def build_task(tok, name, ids, contexts, choices, gold) -> MCTask:
    width = max(len(c) for c in choices)
    char_len = np.full((len(ids), width), np.nan)
    seqs, cont_len, owner = [], [], []
    for qi, (ctx, opts) in enumerate(zip(contexts, choices)):
        ctx_ids = tok.encode(ctx, add_special_tokens=False)
        for ci, opt in enumerate(opts):
            whole = tok.encode(ctx + " " + opt, add_special_tokens=False)
            seqs.append(whole)
            cont_len.append(len(whole) - len(ctx_ids))
            owner.append((qi, ci))
            char_len[qi, ci] = len(opt)
    return MCTask(name, ids, np.asarray(gold), seqs, cont_len, np.asarray(owner), char_len)


# ----------------------------------------------------------------------------- scoring

@torch.inference_mode()
def score_reference(model, task: MCTask, token_budget: int = 6000) -> np.ndarray:
    """Plain scorer: one sequence per (question, choice), exactly as lm-eval does it.
    Slow (the question is re-read once per choice); kept to prove `score` is equivalent."""
    lls = np.full(task.char_len.shape, -np.inf)
    order = sorted(range(len(task.seqs)), key=lambda i: -len(task.seqs[i]))
    pad = 0
    i = 0
    while i < len(order):
        longest = len(task.seqs[order[i]]) - 1
        batch = order[i : i + max(1, token_budget // max(longest, 1))]
        i += len(batch)
        inp = torch.full((len(batch), longest), pad, dtype=torch.long)
        for row, s in enumerate(batch):
            ids = task.seqs[s][:-1]
            inp[row, : len(ids)] = torch.tensor(ids)
        # right padding + causal attention: pads cannot influence the positions we read.
        hidden = model.model(input_ids=inp.to(model.device), use_cache=False).last_hidden_state
        # Only the answer positions go through the 151k-way output head (the full logits don't fit in 6 GB).
        rows, cols, tgts = [], [], []
        for row, s in enumerate(batch):
            ids, n = task.seqs[s], task.cont_len[s]
            rows += [row] * n
            cols += range(len(ids) - 1 - n, len(ids) - 1)
            tgts += ids[-n:]
        logp = torch.log_softmax(model.lm_head(hidden[rows, cols]).float(), dim=-1)
        token_ll = logp[torch.arange(len(tgts)), torch.tensor(tgts, device=logp.device)].cpu().numpy()
        at = 0
        for s in batch:
            n = task.cont_len[s]
            qi, ci = task.owner[s]
            lls[qi, ci] = token_ll[at : at + n].sum()
            at += n
    return lls


# ----------------------------------------------------------------------------- fast scoring
#
# Two exact speedups, together several-fold on a small GPU:
#   1. Packing. A question's choices share the question text, so we run ONE sequence
#      [question, choice A, choice B, ...] with an attention mask that lets every choice
#      see the question and itself but never another choice, and with position ids that
#      restart after the question. Each choice sees exactly what it would see alone.
#   2. Prefix reuse. An intervention at layer s cannot change layers 0..s-1, so their
#      output is computed once, kept in RAM, and every arm starts from layer s.

def pack(task: MCTask, token_budget: int = 9000) -> list[dict]:
    per_q: list[list[int]] = [[] for _ in range(task.n)]
    for s, (qi, _) in enumerate(task.owner):
        per_q[qi].append(s)
    items = []
    for qi, ss in enumerate(per_q):
        c = len(task.seqs[ss[0]]) - task.cont_len[ss[0]]
        ctx = task.seqs[ss[0]][:c]
        ids, pos, group = list(ctx), list(range(c)), [0] * c
        reads = []  # (column to read, target token, choice index)
        for s in ss:
            if task.seqs[s][:c] != ctx:
                raise ValueError("question tokens are not a prefix of question+choice tokens")
            cont = task.seqs[s][c:]
            ci = int(task.owner[s][1])
            reads.append((c - 1, cont[0], ci))
            for j, t in enumerate(cont[:-1]):
                reads.append((len(ids), cont[j + 1], ci))
                ids.append(t)
                pos.append(c + j)
                group.append(ci + 1)
        items.append((qi, ids, pos, group, reads))
    items.sort(key=lambda it: -len(it[1]))
    batches, i = [], 0
    while i < len(items):
        T = len(items[i][1])
        chunk = items[i : i + max(1, token_budget // T)]
        i += len(chunk)
        B = len(chunk)
        inp = torch.zeros(B, T, dtype=torch.long)
        pos_ids = torch.zeros(B, T, dtype=torch.long)
        grp = torch.full((B, T), -1, dtype=torch.long)  # -1 = padding
        rows, cols, tgts, own = [], [], [], []
        for b, (qi, ids, pos, group, reads) in enumerate(chunk):
            inp[b, : len(ids)] = torch.tensor(ids)
            pos_ids[b, : len(ids)] = torch.tensor(pos)
            grp[b, : len(ids)] = torch.tensor(group)
            for col, tgt, ci in reads:
                rows.append(b)
                cols.append(col)
                tgts.append(tgt)
                own.append((qi, ci))
        idx = torch.arange(T)
        earlier = idx[None, :, None] >= idx[None, None, :]
        same_or_question = (grp[:, :, None] == grp[:, None, :]) | (grp[:, None, :] == 0)
        allowed = earlier & same_or_question & (grp[:, :, None] >= 0) & (grp[:, None, :] >= 0)
        allowed |= torch.eye(T, dtype=torch.bool)[None]  # padding attends to itself, so no empty rows
        batches.append({"inp": inp, "pos": pos_ids, "allowed": allowed, "rows": rows, "cols": cols,
                        "tgts": torch.tensor(tgts), "own": np.asarray(own)})
    return batches


def _layer_kwargs(model, batch, h):
    dev = model.device
    mask = torch.zeros(batch["allowed"].shape, dtype=h.dtype, device=dev)
    mask.masked_fill_(~batch["allowed"].to(dev), torch.finfo(h.dtype).min)
    pos = batch["pos"].to(dev)
    return {"attention_mask": mask[:, None], "position_ids": pos, "past_key_values": None,
            "use_cache": False, "cache_position": None,
            "position_embeddings": model.model.rotary_emb(h, pos)}


def _run_layers(model, h, lo, hi, kw):
    for layer in decoder_layers(model)[lo:hi]:
        out = layer(h, **kw)
        h = out[0] if isinstance(out, tuple) else out
    return h


class PrefixCache:
    """Hidden states entering layer `start` for every batch of a task, held in RAM."""

    def __init__(self, model, batches):
        self.model, self.batches, self.start, self.h = model, batches, None, None

    @torch.inference_mode()
    def at(self, start: int):
        m = self.model
        if self.start is None or start < self.start:
            self.h = [m.model.embed_tokens(b["inp"].to(m.device)).cpu() for b in self.batches]
            self.start = 0
        if start > self.start:
            for i, b in enumerate(self.batches):
                h = self.h[i].to(m.device)
                self.h[i] = _run_layers(m, h, self.start, start, _layer_kwargs(m, b, h)).cpu()
            self.start = start
        return self.h


@torch.inference_mode()
def score(model, task: MCTask, cache: PrefixCache, start: int = 0, temp: float = 1.0) -> np.ndarray:
    """Sum log-prob of each choice given its question. Returns [n, max_choices], -inf padded.
    Interventions must only touch layers >= start. `temp` divides the output logits: a control
    that changes how confident the model is without touching any layer."""
    lls = np.where(np.isnan(task.char_len), -np.inf, 0.0)
    n_layers = len(decoder_layers(model))
    for b, h0 in zip(cache.batches, cache.at(start)):
        h = h0.to(model.device)
        h = model.model.norm(_run_layers(model, h, start, n_layers, _layer_kwargs(model, b, h)))
        # Only the answer positions go through the 151k-way output head, a few hundred at a time:
        # 512 positions x 151k vocabulary is already 300 MB of logits.
        picked, tgts = h[b["rows"], b["cols"]], b["tgts"].to(model.device)
        token_ll = torch.cat([
            torch.log_softmax(model.lm_head(picked[i : i + 512]).float() / temp, dim=-1)
            .gather(1, tgts[i : i + 512, None])[:, 0]
            for i in range(0, len(tgts), 512)
        ]).double().cpu().numpy()
        np.add.at(lls, (b["own"][:, 0], b["own"][:, 1]), token_ll)
    return lls


def correct(task: MCTask, lls: np.ndarray) -> dict[str, np.ndarray]:
    """acc: highest total log-likelihood. acc_norm: highest log-likelihood per character (lm-eval)."""
    norm = np.where(np.isnan(task.char_len), -np.inf, lls / np.where(np.isnan(task.char_len), 1, task.char_len))
    return {
        "acc": (lls.argmax(1) == task.gold),
        "acc_norm": (norm.argmax(1) == task.gold),
    }


# ----------------------------------------------------------------------------- plain language modelling

def wikitext_windows(tok, n_windows: int = 400, length: int = 256) -> torch.Tensor:
    """Fixed windows of ordinary prose (WikiText-2 test). A task-neutral check: an intervention that
    makes the model *better* should not make it worse at predicting plain text."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok.encode("\n\n".join(t for t in ds["text"] if t.strip()), add_special_tokens=False)
    ids = ids[: n_windows * length]
    return torch.tensor(ids).view(-1, length)


@torch.inference_mode()
def token_nll(model, windows: torch.Tensor, batch: int = 24) -> np.ndarray:
    """Negative log-likelihood (nats) of every predicted token, shape [n_windows, length-1]."""
    out = []
    for i in range(0, len(windows), batch):
        ids = windows[i : i + batch].to(model.device)
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1].reshape(-1, model.config.hidden_size)
        tgt = ids[:, 1:].reshape(-1)
        nll = torch.cat([
            -torch.log_softmax(model.lm_head(h[j : j + 512]).float(), dim=-1).gather(1, tgt[j : j + 512, None])[:, 0]
            for j in range(0, len(tgt), 512)
        ])
        out.append(nll.view(len(ids), -1).double().cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- statistics

def paired(before: np.ndarray, after: np.ndarray, n_boot: int = 20000) -> dict:
    """Paired comparison on identical questions: who flipped, and is it more than chance?"""
    before, after = np.asarray(before, int), np.asarray(after, int)
    d = after - before
    n, gains, losses = len(d), int((d == 1).sum()), int((d == -1).sum())
    p = np.array([losses, n - losses - gains, gains]) / n
    draws = np.random.default_rng(0).multinomial(n, p, size=n_boot)
    boot = (draws[:, 2] - draws[:, 0]) * (100 / n)
    k, m = min(gains, losses), gains + losses  # exact two-sided sign (McNemar) test
    pval = min(1.0, 2 * sum(math.comb(m, j) for j in range(k + 1)) / 2**m) if m else 1.0
    return {
        "n": n,
        "delta_pp": float(100 * d.mean()),
        "ci95_pp": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "wrong_to_right": gains,
        "right_to_wrong": losses,
        "p_mcnemar": float(pval),
    }


# ----------------------------------------------------------------------------- runner

class Runner:
    """Runs arms on tasks, caches every arm's per-choice log-likelihoods on disk, never reruns."""

    def __init__(self, model, tok, tasks: list[MCTask], tag: str):
        self.model, self.tok, self.tasks = model, tok, tasks
        self.dir = RESULTS / tag
        (self.dir / "lls").mkdir(parents=True, exist_ok=True)
        self.cache = {t.name: PrefixCache(model, pack(t)) for t in tasks}
        self.base = {t.name: self._run(t, [], None)[0] for t in tasks}

    def _run(self, task, layers, spec, probe=None):
        name = arm_name(layers, spec)
        path = self.dir / "lls" / f"{task.name}__{name}.npz"
        if path.exists() and probe is None:
            z = np.load(path)
            return z["lls"], float(z["seconds"])
        start = time.perf_counter()
        if spec and spec["kind"] == "temp":  # no layer is touched: reuse the whole stack's output
            lls = score(self.model, task, self.cache[task.name],
                        start=len(decoder_layers(self.model)), temp=spec["t"])
        else:
            with intervene(self.model, layers, spec, probe):
                lls = score(self.model, task, self.cache[task.name], start=min(layers) if layers else 0)
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if not np.isfinite(lls[~np.isnan(task.char_len)]).all():
            raise RuntimeError(f"non-finite log-likelihoods in {name} on {task.name}")
        np.savez_compressed(path, lls=lls.astype(np.float32), seconds=seconds)
        return lls, seconds

    def versus(self, a, b) -> dict:
        """Head-to-head of two arms, each given as (layers, spec): does b beat a on the same questions?"""
        out = {}
        for t in self.tasks:
            ok_a = correct(t, self._run(t, list(a[0]), a[1])[0])
            ok_b = correct(t, self._run(t, list(b[0]), b[1])[0])
            out[t.name] = {m: paired(ok_a[m], ok_b[m]) for m in ("acc", "acc_norm")}
        return out

    def arm(self, layers, spec, group: str, probe=None) -> dict:
        layers = list(layers)
        name = arm_name(layers, spec)
        rec = {"arm": name, "group": group, "layers": layers, "spec": spec,
               "extra_layer_calls": extra_calls(layers, spec), "tasks": {}}
        for t in self.tasks:
            lls, seconds = self._run(t, layers, spec, probe)
            ok, ok0 = correct(t, lls), correct(t, self.base[t.name])
            dev = t.dev_mask()
            rec["tasks"][t.name] = {"seconds": round(seconds, 2)}
            for metric in ("acc", "acc_norm"):
                rec["tasks"][t.name][metric] = {
                    "acc_pct": float(100 * ok[metric].mean()),
                    "all": paired(ok0[metric], ok[metric]),
                    "dev": paired(ok0[metric][dev], ok[metric][dev]),
                    "test": paired(ok0[metric][~dev], ok[metric][~dev]),
                }
        with open(self.dir / "arms.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        line = "  ".join(
            f"{t.name}: acc {rec['tasks'][t.name]['acc']['all']['delta_pp']:+.2f} "
            f"norm {rec['tasks'][t.name]['acc_norm']['all']['delta_pp']:+.2f}"
            for t in self.tasks
        )
        secs = sum(rec["tasks"][t.name]["seconds"] for t in self.tasks)
        print(f"[{group}] {name:<40} +{rec['extra_layer_calls']} calls  {line}  ({secs:.0f}s)", flush=True)
        return rec
