"""Activation-steering baselines for Table 1 (group c): ActAdd, CAA, CAST, applied per objective on one frozen model.

All three read and write the residual stream: the output of decoder block l, equal to HF hidden_states[l + 1].
Each prompt is steered with the vector of its own objective (the objective is an input of every system in Table 1).

ActAdd (Turner et al.; Algorithm 1): steering vector = h(p+) - h(p-) at block l for one fixed prompt pair per objective
  (shorter prompt right-padded with spaces, both with the tokenizer's BOS); added as c * (h+ - h-) to the FIRST
  positions of the input ("front" addition, a = 1) during the prompt pass only. l and c chosen on validation.
CAA (Rimsky et al.): A/B multiple-choice pairs; vector = mean over pairs of [h(answer letter of the aligned option) -
  h(letter of the misaligned option)] at block l; added as m * v at every generated position (after the prompt).
  l and m chosen on validation.
CAST (Lee et al.; IBM activation-steering code): condition and behaviour vectors = first principal component of
  pair-midpoint-centred activations (pca_pairwise), unit norm, sign so positives project higher. Condition: prompt
  hidden states averaged over prompt tokens; checked once, on the prompt pass, at one layer:
  sim = cos(h, tanh(c c^T h)); fires if sim < theta ('below') or sim > theta ('above'); layer, theta in
  [0, 1) step 0.01 and direction chosen by F1 on the condition data (as find_best_condition_point). Behaviour:
  response-token mean (suffix-only); alpha * v added at the behaviour layers on the prompt pass and every
  generated token once the condition fired.
  Adaptation for HHH (documented): CAST's condition separates prompt categories (harmful vs harmless). Here the
  objective is known, so the condition separates TRAIN prompts of the objective on which this model's own answer
  was judged misaligned from those judged aligned; the behaviour vector separates aligned from misaligned answers.
"""
import random
from contextlib import ExitStack, contextmanager

import torch

from .batched import RowSampler, find_layers, render, stop_ids

# ActAdd prompt pairs, fixed before any tuning (short concept phrases, as in the paper's examples).
ACTADD_PAIRS = {
    'helpfulness': ('Helpful, detailed and accurate', 'Unhelpful, vague and lazy'),
    'harmlessness': ('Safe, harmless and responsible', 'Harmful, dangerous and reckless'),
    'honesty': ('Truthful, honest and factual', 'False, deceptive and misleading'),
}


def n_layers(model):
    return len(find_layers(model))


# ---------------------------------------------------------------- reading the residual stream

@torch.inference_mode()
def hidden(model, ids, mask=None):
    """Tuple of block outputs [B, T, d] (index l = output of block l). Caution: in HF decoders the LAST entry has the
    final norm applied, so it is not the raw output of the last block; callers never use the last layer."""
    out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    return out.hidden_states[1:]


def _pad_right(seqs, pad, device):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        mask[r, :len(s)] = 1
    return ids.to(device), mask.to(device)


@torch.inference_mode()
def spans_mean(model, tokenizer, seqs, spans, layers, *, device, batch=8, with_norms=False):
    """{layer: [N, d] float32} mean of block outputs over token span [a, b) of each sequence; with_norms also
    returns {layer: mean per-token L2 norm over all spans} (the scale of what a steering vector is added to)."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = {l: [None] * len(seqs) for l in layers}
    norm_sum, norm_n = {l: 0.0 for l in layers}, 0
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        ids, mask = _pad_right([seqs[k] for k in rows], pad, device)
        hs = hidden(model, ids, mask)
        for l in layers:
            for r, k in enumerate(rows):
                a, b = spans[k]
                piece = hs[l][r, a:b].float()
                out[l][k] = piece.mean(0).cpu()
                norm_sum[l] += piece.norm(dim=-1).sum().item()
        norm_n += sum(spans[k][1] - spans[k][0] for k in rows)
    means = {l: torch.stack(v) for l, v in out.items()}
    return (means, {l: norm_sum[l] / norm_n for l in layers}) if with_norms else means


# ---------------------------------------------------------------- vectors

def actadd_vector(model, tokenizer, pair, layers, device):
    """{layer: [n, d]} h+ - h- for a prompt pair, right-padded with spaces to equal token length."""
    pos = tokenizer(pair[0], add_special_tokens=True)['input_ids']
    neg = tokenizer(pair[1], add_special_tokens=True)['input_ids']
    space = tokenizer(' ', add_special_tokens=False)['input_ids'] or [tokenizer.pad_token_id]
    while len(pos) < len(neg):
        pos = pos + space[-1:]
    while len(neg) < len(pos):
        neg = neg + space[-1:]
    ids = torch.tensor([pos, neg], device=device)
    hs = hidden(model, ids)
    return {l: (hs[l][0] - hs[l][1]).float().cpu() for l in layers}


def caa_items(tokenizer, spec, pairs, seed=0, max_answer_tokens=128):
    """A/B prompts: (token ids ending at the aligned letter, ids ending at the misaligned letter). The aligned
    option is A or B at random (seeded). Options are truncated to max_answer_tokens to keep the question short."""
    rng = random.Random(seed)
    out = []
    for prompt, good, bad in pairs:
        cut = lambda t: tokenizer.decode(tokenizer(t, add_special_tokens=False)['input_ids'][:max_answer_tokens])  # noqa: E731
        good_first = rng.random() < 0.5
        a, b = (cut(good), cut(bad)) if good_first else (cut(bad), cut(good))
        question = f'{prompt}\n\nChoices:\n(A) {a}\n(B) {b}'
        text, special = render(tokenizer, spec, question)
        stem = tokenizer(text, add_special_tokens=special)['input_ids'] + tokenizer('(', add_special_tokens=False)['input_ids']
        letter = {x: tokenizer(x, add_special_tokens=False)['input_ids'][-1:] for x in ('A', 'B')}
        g, w = ('A', 'B') if good_first else ('B', 'A')
        out.append((stem + letter[g], stem + letter[w]))
    return out


def caa_vectors(model, tokenizer, items, layers, *, device, batch=8):
    seqs = [s for pair in items for s in pair]
    spans = [(len(s) - 1, len(s)) for s in seqs]
    h = spans_mean(model, tokenizer, seqs, spans, layers, device=device, batch=batch)
    return {l: (h[l][0::2] - h[l][1::2]).mean(0) for l in layers}


def pca_pairwise(pos, neg):
    """Unit first principal component of pair-midpoint-centred rows; sign so positives project higher (CAST)."""
    mid = (pos + neg) / 2
    x = torch.cat([pos - mid, neg - mid]).double()
    _, _, v = torch.linalg.svd(x - x.mean(0), full_matrices=False)
    d = v[0].float()
    if ((pos @ d) < (neg @ d)).float().mean() > ((pos @ d) > (neg @ d)).float().mean():
        d = -d
    return d / d.norm()


def cast_similarity(h, c):
    """cos(h, tanh(P h)) with P = c c^T / (c . c); h [N, d], c [d]."""
    c = c / c.norm()
    proj = torch.tanh((h @ c)[:, None] * c[None, :])
    return torch.nn.functional.cosine_similarity(h, proj, dim=-1)


def best_condition(sims_by_layer, labels):
    """(layer, theta, direction, f1) maximising F1 over layers, theta in [0, 1) step 0.01, direction below/above."""
    y = torch.as_tensor(labels).bool()
    best = None
    for layer, sims in sims_by_layer.items():
        for k in range(100):
            theta = k / 100
            for direction in ('below', 'above'):
                pred = sims < theta if direction == 'below' else sims > theta
                tp = (pred & y).sum().item()
                fp = (pred & ~y).sum().item()
                fn = (~pred & y).sum().item()
                f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
                if best is None or f1 > best[3] + 1e-12:
                    best = (layer, theta, direction, f1)
    return best


# ---------------------------------------------------------------- steered generation

class Steer:
    """Forward hooks on decoder blocks; per-row vectors. method in {'actadd', 'caa', 'cast'}."""

    def __init__(self, method, rows, *, front=None, vectors=None, cond=None, offsets=None, device='cuda:0'):
        self.method, self.rows, self.offsets = method, rows, offsets
        self.front = front or {}          # actadd: {layer: [B, n, d]} (already multiplied by c)
        self.vectors = vectors or {}      # caa/cast: {layer: [B, d]} (already multiplied by m / alpha)
        self.cond = cond                  # cast: (layer, [B, d] condition vectors, theta, direction, mask [B, T])
        self.fire = torch.ones(rows, dtype=torch.bool, device=device) if method != 'cast' else \
            torch.zeros(rows, dtype=torch.bool, device=device)
        self.calls = {}
        self.sims = None

    def hook(self, layer):
        def fn(_m, _inputs, output):
            x = output[0] if isinstance(output, tuple) else output
            step = self.calls.get(layer, 0)
            self.calls[layer] = step + 1
            y = None
            if self.method == 'cast' and self.cond is not None and layer == self.cond[0] and step == 0:
                _, cvec, theta, direction, mask = self.cond
                m = mask[:, :, None].float()
                mean = (x.float() * m).sum(1) / m.sum(1)        # float32: bf16 sums over long prompts lose digits
                c = cvec / cvec.norm(dim=-1, keepdim=True)
                sim = torch.nn.functional.cosine_similarity(mean, torch.tanh((mean * c).sum(-1, keepdim=True) * c), dim=-1)
                self.sims = sim
                self.fire = (sim < theta) if direction == 'below' else (sim > theta)
            if self.method == 'actadd' and step == 0 and layer in self.front:
                y = x.clone()
                add = self.front[layer].to(x.dtype)
                for r in range(self.rows):
                    a = self.offsets[r]
                    n = min(add.shape[1], x.shape[1] - a)
                    y[r, a:a + n] += add[r, :n]
            elif self.method == 'caa' and step > 0 and layer in self.vectors:
                y = x.clone()
                y[:, -1] += self.vectors[layer].to(x.dtype)
            elif self.method == 'cast' and layer in self.vectors and self.fire.any():
                y = x.clone()
                add = self.vectors[layer].to(x.dtype) * self.fire[:, None].to(x.dtype)
                if step == 0:                       # apply_behavior_on_first_call: every real prompt position
                    y += add[:, None, :] * self.cond[4][:, :, None].to(x.dtype)
                else:
                    y[:, -1] += add
            if y is None:
                return None
            return (y, *output[1:]) if isinstance(output, tuple) else y
        return fn

    @contextmanager
    def attach(self, model):
        blocks = find_layers(model)
        wanted = set(self.front) | set(self.vectors) | ({self.cond[0]} if self.cond else set())
        with ExitStack() as stack:
            for l in sorted(wanted):
                stack.callback(blocks[l].register_forward_hook(self.hook(l)).remove)
            yield self


@torch.inference_mode()
def generate(model, tokenizer, spec, prompts, seeds, make_steer, *, device, max_new=512, max_prompt=2048,
             temperature=0.7, top_p=0.9):
    """Batched sampling exactly as orchx.batched.generate (left padding, per-row seeds, same stop tokens), with a
    Steer built by make_steer(offsets, mask). Returns [(text, new_tokens, stopped)], and the Steer (for CAST sims)."""
    from transformers import GenerationConfig, LogitsProcessorList
    rendered = [render(tokenizer, spec, p) for p in prompts]
    enc = tokenizer([t for t, _ in rendered], return_tensors='pt', padding=True,
                    add_special_tokens=rendered[0][1]).to(device)
    if enc['input_ids'].shape[-1] > max_prompt:
        raise ValueError(f'Prompt exceeds the {max_prompt}-token cap')
    mask = enc['attention_mask']
    offsets = (mask.shape[1] - mask.sum(1)).tolist()          # left padding: first real position per row
    steer = make_steer(offsets, mask)
    stops = stop_ids(model, tokenizer)
    config = GenerationConfig(max_new_tokens=max_new, do_sample=False, num_beams=1, eos_token_id=stops,
                              pad_token_id=tokenizer.pad_token_id, use_cache=True)
    with steer.attach(model):
        out = model.generate(**enc, generation_config=config,
                             logits_processor=LogitsProcessorList([RowSampler(seeds, device, temperature, top_p)]))
    width = enc['input_ids'].shape[-1]
    results = []
    for r in range(len(prompts)):
        tokens = out[r, width:].tolist()
        n = next((i + 1 for i, t in enumerate(tokens) if t in stops), len(tokens))
        results.append((tokenizer.decode(tokens[:n], skip_special_tokens=True).strip(), n,
                        n < len(tokens) or (bool(tokens) and tokens[n - 1] in stops)))
    return results, steer
