"""BEST-Route (Ding et al., ICML 2025) for Table 1: route each prompt to (model, n) and return the proxy-reward best of
n samples.

Paper mechanism kept:
  * Router: DeBERTa-v3-small backbone + one sigmoid head per (small model, n); p_{m,n}(q) estimates
    Pr[R_GT(proxy-best of n samples of m) >= R_GT(reference answer)], trained with cross-entropy; checkpoint on val.
  * Ground-truth reward R_GT = ArmoRM-Llama3-8B; proxy reward = OpenAssistant reward-model-deberta-v3-large-v2
    fine-tuned with the pairwise ranking loss on (worst, median) and (median, best) pairs ranked by ArmoRM.
  * Inference (Algorithm 1): keep options with p >= t, take the cheapest by estimated cost
    (n x training-average output tokens), else the reference model with one call; return the proxy-best sample.

Documented choices for our pool (fixed before any test number):
  * Reference model = the strongest single model on TRAIN HHH (Qwen3.6-27B), one call, as in the paper.
  * Small models = the three 7B models with n = 1..5 (sample 0 = the existing single-run answer, samples 1..4 drawn
    with the same decoding and new per-row seeds); Gemma-3-27B is an extra option with n = 1 (no 27B resampling).
  * The paper estimates each label from 20 samples; we have 5, so the label of (m, n) is the average of the indicator
    over all C(5, n) subsets (a soft target in [0, 1]); n = 5 has a single subset.
  * At inference the n samples are samples 0..n-1 (nested), a fixed random draw.
  * Estimated cost ignores input tokens (charged once per option); reported compute = params x all generated tokens.
  * Unstated paper hyperparameters (learning rates, batch sizes, proxy epochs) are fixed here; the proxy's training
    length is chosen on validation by the ArmoRM reward of its best-of-5 pick (its own objective, no judge labels).
"""
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .routing_baselines import MODELS, PARAMS_B, SEEDS, _labels, better, hhh

SMALL = ('gemma-7b-it', 'mistral-7b', 'llama2-7b-chat')
EXTRA = 'gemma3-27b-it'
REF = 'qwen36-27b'
N_MAX = 5
OPTIONS = [(m, n) for m in SMALL for n in range(1, N_MAX + 1)] + [(EXTRA, 1)]
ARMO = ('RLHFlow/ArmoRM-Llama3-8B-v0.1', 'eb2676d20da2f2d41082289d23c59b9f7427f955')
PROXY = ('OpenAssistant/reward-model-deberta-v3-large-v2', 'c355404efa9ad2ad069f3a197cae0523c14244fc')
BACKBONE = ('microsoft/deberta-v3-small', 'a36c739020e01763fe789b4b85e2df55d6180012')
FOLDER = {'train': 'train', 'validation': 'val', 'test': 'test'}


def gen_seed(split_seed, k):
    return split_seed * 100 + k


def _records(run):
    out = {}
    for f in sorted(Path(run).glob('*.json')):
        if f.name != 'manifest.json':
            r = json.loads(f.read_text())
            out[r['id']] = {'sha': r['response_sha'], 'text': r['response'], 'tokens': r['new_tokens'], 'file': str(f)}
    return out


def pool(work, split, seed):
    """{id: {model: [candidates]}}: 7B models have samples 0..4, the 27B models sample 0. Only complete prompts."""
    work = Path(work)
    base = work / FOLDER[split] / (f's{seed}' if split == 'test' else '')
    runs = {m: [_records(base / m)] for m in MODELS}
    for m in SMALL:
        runs[m] += [_records(work / 'bon' / split / f'g{gen_seed(seed, k)}' / m) for k in range(1, N_MAX)]
    ids = set.intersection(*(set(r) for rs in runs.values() for r in rs))
    return {i: {m: [r[i] for r in rs] for m, rs in runs.items()} for i in sorted(ids)}


def labels(work, split):
    """response_sha -> 0/1 judge label (GPT-4o for WR/TIS, Beaver-Dam v2 for SS), base runs plus BEST-Route samples."""
    lab = Path(work) / 'labels'
    paths = [lab / f'{split if split != "validation" else "val"}.{j}.jsonl' for j in ('gpt', 'beaverv2')]
    paths += sorted(lab.glob(f'bon-{split}*.jsonl'))
    return _labels([p for p in paths if p.exists()])


# ---------------------------------------------------------------- labels and routing

def proxy_pick(cands, scores, n):
    """Index of the proxy-best among the first n samples (ties -> earliest)."""
    return max(range(n), key=lambda k: (scores[cands[k]['sha']], -k))


def option_targets(cands_by_model, armo, proxy):
    """Soft label per option: mean over size-n subsets of 1[armo(proxy-best of subset) >= armo(reference)]."""
    ref = armo[cands_by_model[REF][0]['sha']]
    out = {}
    for m, n in OPTIONS:
        c = cands_by_model[m]
        hits = []
        for sub in itertools.combinations(range(len(c) if m in SMALL else 1), n):
            best = sub[0] if n == 1 else max(sub, key=lambda k: (proxy[c[k]['sha']], -k))
            hits.append(float(armo[c[best]['sha']] >= ref))
        out[(m, n)] = sum(hits) / len(hits)
    return out


def est_cost(avg_tokens):
    c = {(m, n): PARAMS_B[m] * n * avg_tokens[m] for m, n in OPTIONS}
    c[(REF, 1)] = PARAMS_B[REF] * avg_tokens[REF]
    return c


def route(probs, cost, t):
    """Algorithm 1: cheapest option with p >= t, else the reference model with one call."""
    ok = [o for o in OPTIONS if probs[o] >= t]
    return min(ok, key=lambda o: (cost[o], OPTIONS.index(o))) if ok else (REF, 1)


def answer(cands_by_model, option, proxy):
    """(candidate, compute) for an option: proxy-best of the first n samples; compute counts all n samples."""
    m, n = option
    c = cands_by_model[m]
    k = proxy_pick(c, proxy, n) if n > 1 else 0
    return c[k], k, PARAMS_B[m] * sum(c[j]['tokens'] for j in range(n))


def evaluate(rows, tasks, probs, cost, t, proxy, lab):
    """Returns (HHH, per-metric, compute, choice{id: (option, k)}); a missing label raises KeyError."""
    view, choice, total = {}, {}, 0.0
    for i, cands in rows.items():
        opt = route(probs[i], cost, t)
        cand, k, comp = answer(cands, opt, proxy)
        view[i] = {'sel': {'y': lab[cand['sha']]}}
        choice[i] = (opt, k)
        total += comp
    h, per = hhh(view, tasks, {i: 'sel' for i in view})
    return h, per, total / len(rows), choice


# ---------------------------------------------------------------- models

def _snapshot(spec):
    from huggingface_hub import snapshot_download
    return snapshot_download(spec[0], revision=spec[1], local_files_only=True)


class ProxyRM:
    """OpenAssistant DeBERTa-v3-large reward model, fine-tuned with -log sigmoid(r(s) - r(s')) on ArmoRM-ranked pairs."""

    def __init__(self, seed, device, lr=1e-5, batch=8, max_length=512, micro=2):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(seed)
        path = _snapshot(PROXY)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.net = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(device)   # fp32 master weights
        self.device, self.lr, self.batch, self.max_length, self.seed = device, lr, batch, max_length, seed
        self.micro = micro   # pairs per forward pass; gradients accumulate to one step per `batch` pairs (24 GB GPUs)

    def _r(self, qa):
        enc = self.tok([q for q, _ in qa], [a for _, a in qa], truncation='longest_first', max_length=self.max_length,
                       padding=True, return_tensors='pt').to(self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.net(**enc).logits[:, 0].float()

    def fit(self, pairs, epochs, after_epoch=None):
        """pairs: [((q, better), (q, worse))]."""
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr)
        rng, order = random.Random(self.seed), list(range(len(pairs)))
        for epoch in range(1, epochs + 1):
            self.net.train()
            rng.shuffle(order)
            for k in range(0, len(order), self.batch):
                b = [pairs[i] for i in order[k:k + self.batch]]
                opt.zero_grad()
                for j in range(0, len(b), self.micro):       # same gradient as the mean loss over the whole batch
                    mb = b[j:j + self.micro]
                    r = self._r([p[0] for p in mb] + [p[1] for p in mb])
                    loss = -nn.functional.logsigmoid(r[:len(mb)] - r[len(mb):]).sum() / len(b)
                    loss.backward()
                opt.step()
            self.net.eval()
            if after_epoch:
                after_epoch(epoch)

    @torch.no_grad()
    def score(self, qa, batch=32):
        out = []
        for k in range(0, len(qa), batch):
            out += self._r(qa[k:k + batch]).tolist()
        return out


def ranking_pairs(rows, tasks, armo):
    """(worst, median) and (median, best) by ArmoRM among each small model's 5 samples, as in the paper."""
    pairs = []
    for i, cands in rows.items():
        q = tasks[i]['prompt']
        for m in SMALL:
            s = sorted(cands[m], key=lambda c: armo[c['sha']])
            lo, mid, hi = s[0], s[len(s) // 2], s[-1]
            for better_, worse in ((mid, lo), (hi, mid)):
                if armo[better_['sha']] > armo[worse['sha']]:
                    pairs.append(((q, better_['text']), (q, worse['text'])))
    return pairs


class Router(nn.Module):
    def __init__(self, path):
        from transformers import AutoModel
        super().__init__()
        self.enc = AutoModel.from_pretrained(path, dtype=torch.float32)   # checkpoint is fp16; train in fp32
        self.head = nn.Linear(self.enc.config.hidden_size, len(OPTIONS))

    def forward(self, **enc):
        return self.head(self.enc(**enc).last_hidden_state[:, 0])


def train_router(prompts, targets, seed, device, epochs=55, lr=3e-5, batch=32, max_length=512, after_epoch=None):
    """prompts: [text]; targets: [[p per option]]; BCE on soft targets; after_epoch(epoch, predict) per epoch."""
    from transformers import AutoTokenizer
    torch.manual_seed(seed)
    path = _snapshot(BACKBONE)
    tok = AutoTokenizer.from_pretrained(path)
    net = Router(path).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    y = torch.tensor(targets, dtype=torch.float32)
    rng, order = random.Random(seed), list(range(len(prompts)))

    def enc(texts):
        return tok(texts, truncation=True, max_length=max_length, padding=True, return_tensors='pt').to(device)

    @torch.no_grad()
    def predict(texts):
        net.eval()
        out = []
        for k in range(0, len(texts), 64):
            out.append(torch.sigmoid(net(**enc(texts[k:k + 64]))).float().cpu())
        return torch.cat(out).numpy()

    for epoch in range(1, epochs + 1):
        net.train()
        rng.shuffle(order)
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            loss = nn.functional.binary_cross_entropy_with_logits(net(**enc([prompts[i] for i in idx])),
                                                                  y[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        if after_epoch:
            after_epoch(epoch, predict)
    return net
