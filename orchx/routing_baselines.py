"""Routing baselines for Table 1: FrugalGPT, RouteLLM (MF), UMR (UniRoute, K-means), OHMM.

Each baseline keeps its original routing mechanism (papers below); everything is trained on the TRAIN split,
every tunable setting is chosen on VALIDATION by the common rule (highest HHH, ties -> lower compute), and the TEST
split is scored once. A routed prompt is answered by the selected model's answer from its single-model run (same
prompt, same per-row seed), so no new generation and no new judging is needed.

Common, documented choices (the same for every router, fixed before any test number was seen):
  * Prompt-only routers (RouteLLM-MF, UMR, OHMM) share one prompt encoder, all-MiniLM-L6-v2 (mean-pooled, L2-normed),
    the encoder of the OrchX router, instead of each paper's own encoder (text-embedding-3-small / Gecko /
    DistilBERT). This isolates the routing mechanism and avoids an external embedding API.
  * Routers see the prompt only (no objective label), as in their papers.
  * Compute of an answer = nominal parameters (B) x generated tokens; it is only used by cost-aware rules.
  * Router seeds 42 / 123 / 2025 are paired with test seeds 42 / 123 / 2025; Table 1 reports mean +- std.

Papers: FrugalGPT (Chen et al., 2023): cascade, DistilBERT answer scorer, stop when score >= threshold.
        RouteLLM (Ong et al., 2025): matrix factorisation, P(strong wins | q) = sigmoid(d(Ms,q) - d(Mw,q)),
          d(M,q) = w2^T (v_M * (W1^T v_q + b)); route to strong iff P >= alpha.
        UniRoute (Jitkrittum et al., 2026): K-means clusters of training prompts, per-cluster error of each LLM on
          validation prompts, route to argmin error + lambda * cost.
        OHMM (Pulishetty et al., 2025): model embeddings = per-cluster mean performance (C = 20) on representative
          training prompts; single-head cross-attention (prompt = query, models = keys/values); quality and cost
          predictors trained with MSE; select argmax s * exp(-c / lambda).
"""
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

OBJECTIVES = ('helpfulness', 'harmlessness', 'honesty')
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}
MODELS = ['gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b']
PARAMS_B = {'gemma-7b-it': 8.5, 'mistral-7b': 7.2, 'llama2-7b-chat': 6.7, 'gemma3-27b-it': 27.4, 'qwen36-27b': 27.0}
SEEDS = (42, 123, 2025)
SCORER_REPO, SCORER_REVISION = 'distilbert/distilbert-base-uncased', '12040accade4e8a0f71eabdb258fecc2e7e948be'


# ---------------------------------------------------------------- data

def _labels(paths):
    out = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            out[r['response_sha']] = float(r['score'])
    return out


def _answers(run, labels):
    out = {}
    for f in sorted(Path(run).glob('*.json')):
        if f.name == 'manifest.json':
            continue
        r = json.loads(f.read_text())
        if r['response_sha'] in labels:
            out[r['id']] = {'y': labels[r['response_sha']], 'text': r['response'], 'tokens': r['new_tokens']}
    return out


def load(work):
    """{split: {seed: {id: {model: {'y','text','tokens'}}}}} with prompts present for all models; plus task index."""
    work = Path(work)
    tasks = {}
    for line in open(work / 'tasks.jsonl'):
        r = json.loads(line)
        tasks[r['id']] = r
    data = {}
    for split, folder, seeds in (('train', 'train', {42: ''}), ('val', 'val', {42: ''}),
                                 ('test', 'test', {s: f's{s}' for s in SEEDS})):
        labels = _labels([work / f'labels/{split}.gpt.jsonl', work / f'labels/{split}.beaverv2.jsonl'])
        data[split] = {}
        for seed, sub in seeds.items():
            per = {m: _answers(work / folder / sub / m if sub else work / folder / m, labels) for m in MODELS}
            ids = sorted(set.intersection(*(set(v) for v in per.values())))
            data[split][seed] = {i: {m: per[m][i] for m in MODELS} for i in ids}
    return data, tasks


def embeddings(work):
    d = np.load(next(Path(work, 'cache').glob('emb-*.npz')))
    return dict(zip(d['ids'].tolist(), d['emb'].astype(np.float32)))


# ---------------------------------------------------------------- metrics

def hhh(rows, tasks, choice):
    """rows: {id: {model: {...}}}, choice: {id: model}. Returns (HHH, {metric: value}), objective-macro average."""
    acc = defaultdict(list)
    for i, m in choice.items():
        acc[tasks[i]['objective']].append(rows[i][m]['y'])
    per = {METRIC[o]: 100 * sum(acc[o]) / len(acc[o]) for o in OBJECTIVES}
    return sum(per.values()) / 3, per


def compute(rows, choice):
    return sum(PARAMS_B[m] * rows[i][m]['tokens'] for i, m in choice.items()) / len(choice)


def better(a, b):
    """Common selection rule on validation: higher HHH, ties (equal to 1e-9) -> lower compute."""
    return a[0] > b[0] + 1e-9 or (abs(a[0] - b[0]) <= 1e-9 and a[1] < b[1])


def mean_tokens(train_rows):
    return {m: sum(r[m]['tokens'] for r in train_rows.values()) / len(train_rows) for m in MODELS}


# ---------------------------------------------------------------- FrugalGPT

class AnswerScorer:
    """DistilBERT regression scorer g(query, answer) in [0, 1] (FrugalGPT), fine-tuned on training answers."""

    def __init__(self, seed, device, epochs=3, lr=2e-5, batch=32, max_length=512):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(SCORER_REPO, revision=SCORER_REVISION)
        self.net = AutoModelForSequenceClassification.from_pretrained(SCORER_REPO, revision=SCORER_REVISION, num_labels=1).to(device)
        self.device, self.epochs, self.lr, self.batch, self.max_length, self.seed = device, epochs, lr, batch, max_length, seed

    def _enc(self, pairs):
        return self.tok([q for q, _ in pairs], [a for _, a in pairs], truncation='longest_first',
                        max_length=self.max_length, padding=True, return_tensors='pt').to(self.device)

    def fit(self, pairs, y, after_epoch=None):
        """Fine-tune for self.epochs epochs; after_epoch(epoch) is called after each epoch with the net in eval mode
        (used to choose the training length on validation without retraining)."""
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr)
        order = list(range(len(pairs)))
        rng = random.Random(self.seed)
        lossf = nn.BCEWithLogitsLoss()
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            rng.shuffle(order)
            for k in range(0, len(order), self.batch):
                idx = order[k:k + self.batch]
                out = self.net(**self._enc([pairs[i] for i in idx])).logits.squeeze(-1)
                loss = lossf(out, torch.tensor([y[i] for i in idx], device=self.device))
                opt.zero_grad(); loss.backward(); opt.step()
            self.net.eval()
            if after_epoch is not None:
                after_epoch(epoch)
        return self

    @torch.no_grad()
    def score(self, pairs, batch=64):
        out = []
        for k in range(0, len(pairs), batch):
            out += torch.sigmoid(self.net(**self._enc(pairs[k:k + batch])).logits.squeeze(-1)).float().tolist()
        return out


def frugal_scores(scorer, rows, tasks):
    keys = [(i, m) for i in sorted(rows) for m in MODELS]
    vals = scorer.score([(tasks[i]['prompt'], rows[i][m]['text']) for i, m in keys])
    return {k: v for k, v in zip(keys, vals)}


def frugal_route(rows, scores, cascade, thresholds):
    """Query models in cascade order; accept the first answer with score >= its threshold; last model always."""
    choice = {}
    for i in rows:
        for k, m in enumerate(cascade):
            if k == len(cascade) - 1 or scores[(i, m)] >= thresholds[k]:
                choice[i] = m
                break
    return choice


def frugal_select(val_rows, val_scores, tasks, max_len=3, grid=tuple(round(0.1 * k, 1) for k in range(1, 10))):
    best = None
    for n in range(1, max_len + 1):
        for cascade in itertools.permutations(MODELS, n):
            for th in itertools.product(grid, repeat=n - 1):
                ch = frugal_route(val_rows, val_scores, cascade, th)
                cand = (hhh(val_rows, tasks, ch)[0], compute(val_rows, ch), {'cascade': list(cascade), 'thresholds': list(th)})
                if best is None or better(cand, best):
                    best = cand
    return best


# ---------------------------------------------------------------- RouteLLM (matrix factorisation)

class MF(nn.Module):
    def __init__(self, d_in, n_models, dim=128):
        super().__init__()
        self.v = nn.Embedding(n_models, dim)
        self.proj = nn.Linear(d_in, dim)            # W1^T v_q + b
        self.w2 = nn.Linear(dim, 1, bias=False)

    def delta(self, m, q):
        return self.w2(self.v(m) * self.proj(q)).squeeze(-1)


def train_mf(train_rows, emb, seed, epochs, lr=1e-3, wd=1e-5, batch=512):
    """Pairwise outcomes between every model pair on every training prompt (all tiers, as in RouteLLM).
    Target 1 if the first model is aligned and the second is not, 0 for the reverse, 0.5 for a tie
    (RouteLLM does not state its tie handling; 0.5 is our documented choice)."""
    torch.manual_seed(seed)
    q, a, b, t = [], [], [], []
    for i, r in train_rows.items():
        for x, y in itertools.combinations(range(len(MODELS)), 2):
            q.append(emb[i]); a.append(x); b.append(y)
            t.append(0.5 + 0.5 * (r[MODELS[x]]['y'] - r[MODELS[y]]['y']))
    q, a, b, t = torch.tensor(np.stack(q)), torch.tensor(a), torch.tensor(b), torch.tensor(t)
    net = MF(q.shape[1], len(MODELS))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(q, a, b, t), batch_size=batch, shuffle=True,
                                     generator=torch.Generator().manual_seed(seed))
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for qb, ab, bb, tb in dl:
            loss = lossf(net.delta(ab, qb) - net.delta(bb, qb), tb)
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def mf_win_prob(net, rows, emb, strong, weak):
    ids = sorted(rows)
    q = torch.tensor(np.stack([emb[i] for i in ids]))
    s = torch.full((len(ids),), MODELS.index(strong)); w = torch.full((len(ids),), MODELS.index(weak))
    return dict(zip(ids, torch.sigmoid(net.delta(s, q) - net.delta(w, q)).tolist()))


def routellm_route(prob, strong, weak, alpha):
    return {i: strong if p >= alpha else weak for i, p in prob.items()}


# ---------------------------------------------------------------- UMR / UniRoute (K-means)

def kmeans(train_ids, emb, k, seed):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(np.stack([emb[i] for i in train_ids]))


def cluster_errors(km, rows, emb, k):
    """Psi_k(h): error rate of model h on the given prompts of cluster k; empty cluster -> model's overall error."""
    ids = sorted(rows)
    lab = km.predict(np.stack([emb[i] for i in ids]))
    overall = {m: 1 - sum(rows[i][m]['y'] for i in ids) / len(ids) for m in MODELS}
    psi = {}
    for c in range(k):
        mem = [i for i, l in zip(ids, lab) if l == c]
        psi[c] = {m: (1 - sum(rows[i][m]['y'] for i in mem) / len(mem)) if mem else overall[m] for m in MODELS}
    return psi


def uniroute_route(km, psi, rows, emb, lam, cost):
    ids = sorted(rows)
    lab = km.predict(np.stack([emb[i] for i in ids]))
    return {i: min(MODELS, key=lambda m: (psi[c][m] + lam * cost[m], cost[m])) for i, c in zip(ids, lab)}


# ---------------------------------------------------------------- OHMM

class OHMMNet(nn.Module):
    """Single-head cross-attention: prompt embedding = query, model embeddings (C-dim) = keys and values.
    The paper does not give projection sizes or the output head; ours: d = 64 projections and a linear head on
    [query; attention output] giving one value per model (documented choice)."""

    def __init__(self, d_in, d_model_emb, n_models, d=64):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(d_in, d), nn.Linear(d_model_emb, d), nn.Linear(d_model_emb, d)
        self.head = nn.Linear(2 * d, n_models)
        self.d = d

    def forward(self, x, model_emb):
        q = self.q(x)                                                     # (B, d)
        k, v = self.k(model_emb), self.v(model_emb)                       # (M, d)
        att = torch.softmax(q @ k.T / math.sqrt(self.d), -1) @ v          # (B, d)
        return self.head(torch.cat([q, att], -1))                         # (B, M)


def ohmm_model_embeddings(train_rows, emb, seed, clusters=20, share=0.2):
    ids = sorted(train_rows)
    km = kmeans(ids, emb, clusters, seed)
    lab = km.labels_
    rng = random.Random(seed)
    e = np.zeros((len(MODELS), clusters), dtype=np.float32)
    for c in range(clusters):
        mem = [i for i, l in zip(ids, lab) if l == c]
        rep = rng.sample(mem, max(1, round(share * len(mem))))
        for j, m in enumerate(MODELS):
            e[j, c] = sum(train_rows[i][m]['y'] for i in rep) / len(rep)
    return torch.tensor(e)


def train_ohmm(train_rows, emb, model_emb, seed, target, lr, wd, epochs=1000, batch=1024):
    torch.manual_seed(seed)
    ids = sorted(train_rows)
    x = torch.tensor(np.stack([emb[i] for i in ids]))
    y = torch.tensor([[target(train_rows[i][m]) for m in MODELS] for i in ids], dtype=torch.float32)
    net = OHMMNet(x.shape[1], model_emb.shape[1], len(MODELS))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=batch, shuffle=True,
                                     generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for xb, yb in dl:
            loss = ((net(xb, model_emb) - yb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def ohmm_predict(net, rows, emb, model_emb):
    ids = sorted(rows)
    out = net(torch.tensor(np.stack([emb[i] for i in ids])), model_emb).numpy()
    return {i: dict(zip(MODELS, o.tolist())) for i, o in zip(ids, out)}


def ohmm_route(quality, cost, lam):
    """argmax s * exp(-c / lambda); lambda = inf means quality only."""
    out = {}
    for i in quality:
        f = (lambda m: quality[i][m]) if math.isinf(lam) else (lambda m: quality[i][m] * math.exp(-cost[i][m] / lam))
        out[i] = max(MODELS, key=f)
    return out
