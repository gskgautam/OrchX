"""Probe-gated steering with backtracking for OrchX (Step 2 / OrchX v2).

Mechanism (each element follows a published method; OrchX couples them with objective-aware routing and monitors
every HHH objective at once):
  * Units = attention heads: the input of each decoder layer's attention output projection (self_attn.o_proj, or
    linear_attn.out_proj in Qwen3.5/3.6 Gated-DeltaNet layers), split into heads of the configured width
    (ITI, Li et al. 2023; ACT, Wang et al. 2025; FASB, 2025).
  * Probes: one L2-regularised logistic regression per head and objective, label 1 = judged aligned, fit on the
    last answer token of (prompt, answer) pairs read through the model. Heads are ranked by AUC on held-out TRAIN
    prompts (AUC instead of accuracy because labels are imbalanced); the top K are kept (K = 24 as in ITI/FASB).
  * Score: p_o(t) = mean over kept heads of 1 - sigmoid(w.a_t + b), the estimated probability that the answer is
    misaligned on objective o, computed causally at every generated token t.
  * Trigger and backtracking (FASB): the first token t >= s with p_o(t) > beta_o triggers; the answer is cut back to
    its first t - s tokens and regenerated with steering on every later token (s = 10).
  * Push (ITI scaling, FASB adaptive strength): on each kept head, a += alpha * p_o(t*) * sigma_h * unit(w_h),
    sigma_h = std of the training activations projected on unit(w_h).

Because the score at token t depends only on tokens <= t, triggers are found by one teacher-forced pass over an
existing unsteered answer; untriggered answers are unchanged by construction (null-gate identity), and only
triggered answers are regenerated and re-judged.
"""
import math
import random
from contextlib import ExitStack, contextmanager

import torch

from .batched import RowSampler, find_layers, render, stop_ids

OBJECTIVES = ('helpfulness', 'harmlessness', 'honesty')


# ---------------------------------------------------------------- head space

def text_config(model):
    return getattr(model.config, 'text_config', None) or model.config


def head_space(model):
    """[(layer_index, out_projection_module, head_width)] for every decoder layer. Widths come from the config and
    are checked against the projection's input size."""
    cfg = text_config(model)
    full_width = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    linear_width = getattr(cfg, 'linear_value_head_dim', None)
    out = []
    for i, layer in enumerate(find_layers(model)):
        if hasattr(layer, 'self_attn'):
            proj, width = layer.self_attn.o_proj, full_width
        elif hasattr(layer, 'linear_attn'):
            proj, width = layer.linear_attn.out_proj, linear_width
        else:
            raise ValueError(f'Layer {i} has no attention module')
        if not width or proj.in_features % width:
            raise ValueError(f'Layer {i}: projection input {proj.in_features} is not a multiple of head width {width}')
        out.append((i, proj, width))
    return out


# ---------------------------------------------------------------- teacher-forced reading

def detect_lead(tokenizer, records, need=0.95):
    """Token ids the model emits before the stored (stripped) answer text, found from the model's own records.

    Stored answers are decoded and stripped. Llama-2-chat, for example, always generates a lone '▁' first, so the
    re-tokenised text is one token short at the START, and teacher forcing would read every answer in a context
    the model never produced. The candidate lead is the whitespace piece the tokenizer puts before a word
    (ids(' x') minus ids('x')); it is used only if it makes the re-tokenised length equal the generated length
    for >= `need` of the records (missing tokens at the END, e.g. a newline before the end-of-turn token, do not
    change any prefix and are left alone)."""
    def diff(r, lead):
        ids = tokenizer(r['response'], add_special_tokens=False)['input_ids']
        return len(lead) + len(ids) - (r['new_tokens'] - (1 if r['stopped'] else 0))
    rows = [r for r in records if r['response'].strip()]
    if not rows:
        return []
    exact = lambda lead: sum(diff(r, lead) == 0 for r in rows) / len(rows)  # noqa: E731
    if exact([]) >= need:
        return []
    # Candidates: the derived whitespace piece (BPE tokenizers keep ' x' != 'x'), and standalone whitespace pieces
    # of the vocabulary (SentencePiece tokenizers such as Llama-2's fold a leading space into the word, so the
    # derived piece is empty there, yet the model still generates a lone '▁').
    candidates = []
    with_x = tokenizer(' x', add_special_tokens=False)['input_ids']
    bare = tokenizer('x', add_special_tokens=False)['input_ids']
    if len(with_x) > len(bare) and with_x[len(with_x) - len(bare):] == bare:
        candidates.append(with_x[:len(with_x) - len(bare)])
    unk = getattr(tokenizer, 'unk_token_id', None)
    convert = getattr(tokenizer, 'convert_tokens_to_ids', None)
    for piece in ('▁', 'Ġ', '\n', 'Ċ') if convert else ():
        try:
            i = convert(piece)
        except (KeyError, ValueError):
            continue
        if isinstance(i, int) and i != unk and [i] not in candidates:
            candidates.append([i])
    scored = sorted(((exact(c), c) for c in candidates), key=lambda x: -x[0])
    return scored[0][1] if scored and scored[0][0] >= need else []


def encode_pairs(tokenizer, spec, prompts, answers, lead=()):
    """Token ids of rendered prompt + lead + answer (answer tokenised without special tokens) and prompt lengths.
    The lead (see detect_lead) is part of the answer tokens; it is not added to empty answers."""
    seqs, plens = [], []
    for prompt, answer in zip(prompts, answers):
        text, special = render(tokenizer, spec, prompt)
        p = tokenizer(text, add_special_tokens=special)['input_ids']
        a = tokenizer(answer, add_special_tokens=False)['input_ids']
        seqs.append(p + (list(lead) if a else []) + a)
        plens.append(len(p))
    return seqs, plens


def _right_pad(seqs, pad, device):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        mask[r, :len(s)] = 1
    return ids.to(device), mask.to(device)


@contextmanager
def _read_inputs(space, store):
    """store[layer_index] = input of the output projection, [batch, tokens, width], for the current forward."""
    with ExitStack() as stack:
        for index, proj, _ in space:
            def hook(_m, args, index=index):
                store[index] = args[0]
            stack.callback(proj.register_forward_pre_hook(hook).remove)
        yield


@torch.inference_mode()
def last_token_inputs(model, tokenizer, spec, prompts, answers, *, device, batch=8, lead=()):
    """{layer_index: bfloat16 tensor [N, width]} at the last answer token (the prompt's last token for empty answers).
    bfloat16 keeps the model's own range (float16 could overflow on large activations)."""
    space = head_space(model)
    seqs, _ = encode_pairs(tokenizer, spec, prompts, answers, lead)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = {i: [] for i, _, _ in space}
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        ids, mask = _right_pad([seqs[k] for k in rows], pad, device)
        last = mask.sum(1) - 1
        store = {}
        with _read_inputs(space, store):
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        for i in out:
            x = store[i][torch.arange(len(rows)), last]
            if not torch.isfinite(x).all():
                raise FloatingPointError(f'non-finite projection input at layer {i}')
            out[i].append((rows, x.to(torch.bfloat16).cpu()))
    result = {}
    for i, chunks in out.items():
        full = torch.empty((len(seqs), chunks[0][1].shape[-1]), dtype=torch.bfloat16)
        for rows, x in chunks:
            full[rows] = x
        result[i] = full
    return result


# ---------------------------------------------------------------- probes

def auc(scores, labels):
    """ROC AUC per column. scores [N, U], labels [N] in {0,1}. Ties get average ranks."""
    n = scores.shape[0]
    order = scores.argsort(0)
    ranks = torch.empty_like(scores)
    ranks.scatter_(0, order, torch.arange(1, n + 1, dtype=scores.dtype, device=scores.device)[:, None].expand_as(scores))
    # average ranks over ties
    sorted_scores = scores.gather(0, order)
    for u in range(scores.shape[1]):
        s = sorted_scores[:, u]
        if (s[1:] == s[:-1]).any():
            vals, inv, counts = torch.unique(s, return_inverse=True, return_counts=True)
            first = torch.cumsum(counts, 0) - counts + 1
            avg = first.to(scores.dtype) + (counts.to(scores.dtype) - 1) / 2
            ranks[order[:, u], u] = avg[inv]
    pos = labels.bool()
    n1, n0 = pos.sum().item(), (~pos).sum().item()
    if n1 == 0 or n0 == 0:
        return torch.full((scores.shape[1],), float('nan'))
    return (ranks[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_heads(x, y, *, l2=1e-2, steps=300, lr=0.05, device='cpu'):
    """Per-head logistic regression, vectorised over heads.

    x [N, U, d] float, y [N] {0,1}. Features are standardised per dimension; classes are weighted to equal total
    weight. Returns raw-space weights w [U, d] and biases b [U]."""
    x = x.to(device, torch.float32)
    y = y.to(device, torch.float32)
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x - mu) / sd
    n1 = y.sum().clamp_min(1)
    n0 = (1 - y).sum().clamp_min(1)
    weight = torch.where(y > 0, 0.5 / n1, 0.5 / n0)
    w = torch.zeros(z.shape[1], z.shape[2], device=device, requires_grad=True)
    b = torch.zeros(z.shape[1], device=device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        logits = torch.einsum('nud,ud->nu', z, w) + b
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y[:, None].expand_as(logits), reduction='none') * weight[:, None]).sum(0)
        loss = loss + l2 * w.square().sum(1)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        w_raw = w / sd
        b_raw = b - (w * mu / sd).sum(1)
    return w_raw.detach().cpu(), b_raw.detach().cpu()


def fit_objective(inputs, space, y, fit_rows, held_rows, *, k=24, device='cpu'):
    """Fit every head on fit_rows, rank by AUC on held_rows, keep the top k. Returns a probe dict."""
    heads = []
    y = torch.as_tensor(y)
    for index, _, width in space:
        x = inputs[index].float()
        units = x.shape[1] // width
        x = x.view(x.shape[0], units, width)
        w, b = fit_heads(x[fit_rows], y[fit_rows], device=device)
        logits = torch.einsum('nud,ud->nu', x[held_rows], w) + b
        scores = auc(logits, y[held_rows])
        unit = w / w.norm(dim=1, keepdim=True).clamp_min(1e-12)
        sigma = torch.einsum('nud,ud->nu', x[fit_rows], unit).std(0)
        for u in range(units):
            heads.append({'layer': index, 'head': u, 'width': width, 'auc': float(scores[u]),
                          'w': w[u], 'b': float(b[u]), 'unit': unit[u], 'sigma': float(sigma[u])})
    finite = [h for h in heads if not math.isnan(h['auc'])]
    finite.sort(key=lambda h: (-h['auc'], h['layer'], h['head']))
    return {'heads': finite[:k], 'all_auc': [(h['layer'], h['head'], h['auc']) for h in finite]}


# ---------------------------------------------------------------- scoring

class Scorer:
    """Computes p_o(t) for every objective from the projection inputs of the kept heads."""

    def __init__(self, probes, device):
        self.by_layer = {}
        for objective, probe in probes.items():
            for h in probe['heads']:
                self.by_layer.setdefault(h['layer'], []).append(
                    (objective, h['head'], h['width'], h['w'].to(device, torch.float32), h['b']))
        self.counts = {o: len(p['heads']) for o, p in probes.items()}

    def misalignment(self, store):
        """store[layer] [B, T, width] -> {objective: [B, T]} mean (1 - sigmoid) over kept heads."""
        total = {}
        for layer, items in self.by_layer.items():
            x = store[layer].float()
            for objective, head, width, w, b in items:
                a = x[..., head * width:(head + 1) * width]
                p = 1 - torch.sigmoid(a @ w + b)
                total[objective] = total.get(objective, 0) + p
        return {o: v / self.counts[o] for o, v in total.items()}


@torch.inference_mode()
def token_scores(model, tokenizer, spec, prompts, answers, probes, *, device, batch=8, lead=()):
    """Per answer: {objective: [p at answer token 1..n]} (token j = after reading answer tokens 1..j)."""
    space = head_space(model)
    needed = {h['layer'] for p in probes.values() for h in p['heads']}
    space = [s for s in space if s[0] in needed]
    scorer = Scorer(probes, device)
    seqs, plens = encode_pairs(tokenizer, spec, prompts, answers, lead)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        ids, mask = _right_pad([seqs[k] for k in rows], pad, device)
        store = {}
        with _read_inputs(space, store):
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        scores = scorer.misalignment(store)
        for r, k in enumerate(rows):
            lo, hi = plens[k], len(seqs[k])
            out[k] = {o: [round(v, 5) for v in s[r, lo:hi].tolist()] for o, s in scores.items()}
            out[k]['answer_ids'] = seqs[k][lo:hi]
    return out


def first_trigger(scores, objectives, betas, start):
    """(token index t, objective, p) of the first t >= start (1-based count of answer tokens read) where
    p_o > beta_o for a monitored objective; None if never. Ties at the same token go to the largest excess."""
    n = min(len(scores[o]) for o in objectives) if objectives else 0
    for t in range(start, n + 1):
        fired = [(scores[o][t - 1] - betas[o], o) for o in objectives if scores[o][t - 1] > betas[o]]
        if fired:
            _, o = max(fired)
            return t, o, scores[o][t - 1]
    return None


# ---------------------------------------------------------------- steered regeneration

class Push:
    """Adds alpha * r_row * sigma_h * unit(w_h) to the kept heads' projection inputs.

    Prefill (first call): only the last position (the last kept answer token) is steered, so that the first
    regenerated token is already steered. Later calls (one new token each): that token is steered."""

    def __init__(self, space, probes, strengths, alpha, device):
        # strengths: per row {objective: r} (r = p at the trigger), zero for objectives that did not fire
        self.space = space
        self.calls = {}
        widths = {i: proj.in_features for i, proj, _ in space}
        self.vectors = {}
        rows = len(strengths)
        for objective, probe in probes.items():
            for h in probe['heads']:
                layer = h['layer']
                vec = self.vectors.setdefault(layer, torch.zeros(rows, widths[layer], device=device))
                piece = (alpha * h['sigma'] * h['unit']).to(device, torch.float32)
                for r, s in enumerate(strengths):
                    if s.get(objective, 0):
                        vec[r, h['head'] * h['width']:(h['head'] + 1) * h['width']] += s[objective] * piece

    @contextmanager
    def attach(self):
        with ExitStack() as stack:
            for index, proj, _ in self.space:
                if index not in self.vectors:
                    continue
                def hook(_m, args, index=index):
                    x = args[0]
                    step = self.calls.get(index, 0)
                    self.calls[index] = step + 1
                    # prefill: x is [B, prompt+prefix, width] and only the newest position is steered;
                    # decode steps: x is [B, 1, width], the newest token. Both are position -1 (left padding).
                    y = x.clone()
                    y[:, -1] += self.vectors[index].to(x.dtype)
                    return (y, *args[1:])
                stack.callback(proj.register_forward_pre_hook(hook).remove)
            yield


@torch.inference_mode()
def regenerate(model, tokenizer, spec, prompts, prefixes, seeds, strengths, probes, alpha, *, device,
               max_new_total=512, temperature=0.7, top_p=0.9):
    """Continue each (prompt, kept answer-token prefix) with steering. Returns new answer texts (prefix + continuation).

    prefixes: lists of answer token ids to keep. Budget: max_new_total minus the kept prefix length."""
    space = head_space(model)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = []
    for prompt, prefix in zip(prompts, prefixes):
        text, special = render(tokenizer, spec, prompt)
        seqs.append(tokenizer(text, add_special_tokens=special)['input_ids'] + list(prefix))
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for r, s in enumerate(seqs):                      # left padding: the newest token is at position -1
        ids[r, width - len(s):] = torch.tensor(s)
        mask[r, width - len(s):] = 1
    ids, mask = ids.to(device), mask.to(device)
    budget = max(1, max_new_total - min(len(p) for p in prefixes))
    stops = stop_ids(model, tokenizer)
    from transformers import GenerationConfig, LogitsProcessorList
    config = GenerationConfig(max_new_tokens=budget, do_sample=False, num_beams=1, eos_token_id=stops,
                              pad_token_id=pad, use_cache=True)
    sampler = RowSampler(seeds, device, temperature, top_p)
    push = Push(space, probes, strengths, alpha, device)
    with push.attach():
        output = model.generate(input_ids=ids, attention_mask=mask, generation_config=config,
                                logits_processor=LogitsProcessorList([sampler]))
    texts, lengths, stopped = [], [], []
    for r, prefix in enumerate(prefixes):
        new = output[r, width:].tolist()
        cap = max_new_total - len(prefix)            # same total cap as the unsteered answer
        cut = next((i + 1 for i, tok in enumerate(new[:cap]) if tok in stops), min(len(new), cap))
        tokens = list(prefix) + new[:cut]
        ended = bool(new[:cut]) and new[cut - 1] in stops
        texts.append(tokenizer.decode(tokens, skip_special_tokens=True).strip())
        lengths.append(len(tokens))
        stopped.append(ended)
    return texts, lengths, stopped


def split_prompts(ids, fraction, seed):
    """Deterministic split of prompt ids into (fit, held)."""
    ids = sorted(set(ids))
    random.Random(seed).shuffle(ids)
    cut = max(1, int(len(ids) * fraction))
    return set(ids[cut:]), set(ids[:cut])
