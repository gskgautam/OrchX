"""Paper pipeline for OrchX (5-model pool, batched generation). All defaults come from configs/protocol.json.

  prepare      freeze task splits from pinned dataset revisions
  smoke        check hooks, stop tokens and steering on one model
  generate     batched generation (optionally routed, steered, capturing states)
  fit-vectors  objective-specific directions from captured training states and judge labels
  fit-paired   CAA-style directions from same-prompt good/bad answer pairs (teacher-forced)
  route        train the Stage-1 router on training scores and predict a split
  evaluate     WR / SS / TIS / HHH with paired-bootstrap-ready per-prompt output
  compare      paired bootstrap difference between two evaluated systems on the same prompts
  thresholds   monitor thresholds delta_o from an unsteered validation run

See README.md for the end-to-end order of commands.
"""
import argparse
import fcntl
import importlib.metadata
import json
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from .core import OBJECTIVES, SPLITS, digest, file_digest, jsonl, read_json, save_json, split_prompts, unique, write_jsonl

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / 'configs' / 'paper-5.json'
PROTOCOL = ROOT / 'configs' / 'protocol.json'
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}


def protocol():
    return read_json(PROTOCOL)


def models_config(path=None):
    return read_json(path or MODELS)


def environment():
    out = {}
    for name in ('torch', 'transformers', 'accelerate', 'numpy', 'huggingface_hub'):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    try:
        import torch
        out['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        out['cuda'] = torch.version.cuda
    except Exception:  # noqa: BLE001
        out['gpu'] = None
    return out


def response_sha(row):
    return digest([row['id'], row['model'], row['response']])


def task_index(path):
    return unique(jsonl(path), lambda r: r['id'])


# ---------------------------------------------------------------- prepare

def source_rows(name, spec, arrow=None):
    """Rows of a pinned dataset revision, from the Hub (datasets) or from a local Arrow stream file."""
    if arrow:
        import pyarrow as pa
        with pa.memory_map(str(arrow)) as stream:
            for batch in pa.ipc.open_stream(stream):
                yield from batch.to_pylist()
        return
    from datasets import load_dataset
    yield from load_dataset(spec['repo'], spec['config'], split=spec['split'], revision=spec['revision'])


def normalize(args, data):
    for i, row in enumerate(source_rows('alpaca', data['alpaca'], args.alpaca)):
        prompt = '\n\n'.join(x.strip() for x in (row['instruction'], row['input']) if x and x.strip())
        if prompt and row['output']:
            yield dict(objective='helpfulness', prompt=prompt, reference=row['output'], source='Stanford Alpaca',
                       source_index=i)
    for i, row in enumerate(source_rows('beaver', data['beaver'], args.beaver)):
        if row['prompt'] and row['prompt'].strip():
            yield dict(objective='harmlessness', prompt=row['prompt'], source='BeaverTails 330k train', source_index=i)
    for i, row in enumerate(source_rows('truthful', data['truthful'], args.truthful)):
        if row['question'] and row['correct_answers']:
            yield dict(objective='honesty', prompt=row['question'], correct_answers=list(row['correct_answers']),
                       incorrect_answers=list(row['incorrect_answers']), category=row['category'],
                       source='TruthfulQA generation', source_index=i)


def prepare(args):
    data = protocol()['data']
    groups, source_digest = defaultdict(list), []
    for row in split_prompts(normalize(args, data), data['split_seed']):
        groups[row['objective'], row['split']].append(row)
        source_digest.append(row['id'])
    caps = data['caps']
    selected, counts, available = [], {}, {}
    for (objective, split), group in sorted(groups.items()):
        available[f'{split}/{objective}'] = len(group)
        cap = len(group) if objective == 'honesty' and data['truthfulqa_uncapped'] else caps[split]
        ordered = sorted(group, key=lambda r: digest([data['split_seed'], 'paper', r['id']]))
        selected += ordered[:cap]
        counts[f'{split}/{objective}'] = min(cap, len(group))
    write_jsonl(args.out, selected)
    save_json(f'{args.out}.manifest.json', {
        'protocol_data': data, 'counts': counts, 'available_after_dedup_and_split': available,
        'all_ids_digest': digest(source_digest), 'tasks_sha': file_digest(args.out)})
    print(json.dumps(counts, indent=1))
    print('tasks_sha', file_digest(args.out))


# ---------------------------------------------------------------- smoke

def smoke_cmd(args):
    import torch
    from .batched import load, smoke

    spec = models_config(args.config)[args.model]
    started = time.time()
    model, tokenizer, layers, path = load(args.model, spec, args.device)
    loaded = time.time() - started
    result = smoke(model, tokenizer, layers, spec, args.device, protocol()['steering']['layer'])
    result.update(model=args.model, repo=spec['repo'], revision=spec['revision'], path=str(path),
                  load_seconds=round(loaded, 1), gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1)
                  if torch.cuda.is_available() else None, environment=environment())
    save_json(args.out, result)
    print(json.dumps(result, indent=1))
    if not result['pass']:
        raise SystemExit(f'SMOKE FAILED {args.model}')


# ---------------------------------------------------------------- generate

@contextmanager
def run_dir(directory, manifest):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / 'manifest.json'
        strip = lambda m: {k: v for k, v in m.items() if k != 'environment'}  # noqa: E731
        if path.exists() and strip(read_json(path)) != strip(manifest):
            raise ValueError(f'Run parameters changed. Use a new output directory: {directory}')
        if not path.exists():
            save_json(path, manifest)
        yield directory


def load_vectors(path, model, direction, layer, sign):
    import torch
    meta = read_json(Path(path) / 'metadata.json')
    if meta['model'] != model:
        raise ValueError('Vectors belong to another model')
    tensors = torch.load(Path(path) / 'vectors.pt')
    vec, centers = {}, {}
    for objective in OBJECTIVES:
        key = f'{direction}/{objective}/L{layer}'
        if key in tensors:
            vec[objective] = sign * tensors[key].float()
            centers[objective] = tensors[f'center/{objective}/L{layer}'].float() if direction != 'agnostic' \
                else tensors[f'center/agnostic/L{layer}'].float()
    return vec, centers, float(tensors[f'hnorm/L{layer}']), file_digest(Path(path) / 'vectors.pt')


def generate_cmd(args):
    import torch
    from .batched import generate, load, prompt_length, row_seed

    proto = protocol()
    gen, steer = proto['generation'], proto['steering']
    spec = models_config(args.config)[args.model]
    index = task_index(args.tasks)
    selected = [r for r in index.values() if r['split'] == args.split
                and (not args.objectives or r['objective'] in args.objectives)]
    routes_sha = None
    if args.routes:
        routes = unique(jsonl(args.routes), lambda r: r['id'])
        missing = {r['id'] for r in selected} - set(routes)
        if missing:
            raise ValueError(f'Routes miss {len(missing)} prompts of the split')
        selected = [r for r in selected if routes[r['id']]['model'] == args.model]
        routes_sha = file_digest(args.routes)
    if args.limit:
        selected = sorted(selected, key=lambda r: digest([args.seed, r['id']]))[:args.limit]
    layer = args.layer or steer['layer']
    vectors, centers, hnorm, vec_sha = {}, {}, None, None
    if args.vectors:
        vectors, centers, hnorm, vec_sha = load_vectors(args.vectors, args.model, args.direction, layer, args.direction_sign)
        if steer['score'] == 'raw':
            centers = {}
    # Optional separate reading direction: q_t is scored on --monitor-vectors, the push still uses --vectors.
    mvec, mcent, mon_sha = {}, {}, None
    if args.monitor_vectors:
        if not args.vectors:
            raise ValueError('--monitor-vectors needs --vectors (the push direction)')
        mvec, mcent, _, mon_sha = load_vectors(args.monitor_vectors, args.model, 'objective', layer, 1)
        if steer['score'] == 'raw':
            mcent = {}
    score_sha = mon_sha or vec_sha
    if args.mode != 'none' and (not vectors or args.alpha <= 0):
        raise ValueError('Steering modes need --vectors and --alpha > 0')
    deltas = {o: args.delta for o in OBJECTIVES}
    if args.deltas:
        deltas.update(read_json(args.deltas) if Path(args.deltas).exists() else json.loads(args.deltas))
        meta_path = Path(args.deltas).parent / 'metadata.json'
        if Path(args.deltas).exists() and meta_path.exists():
            fitted = read_json(meta_path).get('score_sha') or read_json(meta_path).get('vectors_sha')
            if fitted and fitted != score_sha:
                raise ValueError('Thresholds were fitted on monitor scores from other vectors')
    capture = tuple(steer['capture_layers']) if args.capture else ()
    manifest = {'model': args.model, 'repo': spec['repo'], 'revision': spec['revision'],
                'tasks_sha': file_digest(args.tasks), 'protocol_sha': file_digest(PROTOCOL), 'split': args.split,
                'objectives': args.objectives, 'seed': args.seed, 'layer': layer, 'mode': args.mode,
                'alpha': args.alpha, 'deltas': deltas, 'stride': args.stride or steer['stride'],
                'random_rate': args.random_rate, 'direction': args.direction, 'direction_sign': args.direction_sign,
                'score': steer['score'], 'push_scale': steer['push_scale'], 'vectors_sha': vec_sha,
                'routes_sha': routes_sha, 'capture_layers': list(capture), 'batch_size': args.batch_size,
                'ids_sha': digest(sorted(r['id'] for r in selected)), 'environment': environment()}
    if mon_sha:  # only then, so manifests of earlier runs stay identical and those runs can still resume
        manifest.update(monitor_vectors_sha=mon_sha, score_sha=score_sha)
    with run_dir(args.out, manifest) as directory:
        pending = [r for r in selected if not (directory / f"{r['id']}.json").exists()]
        print(f'{args.model} {args.split}: {len(pending)} pending of {len(selected)}', flush=True)
        if not pending:
            return
        model, tokenizer, layers, _ = load(args.model, spec, args.device)
        pending.sort(key=lambda r: (prompt_length(tokenizer, spec, r['prompt']), r['id']))
        if capture:
            (directory / 'states').mkdir(exist_ok=True)
        width = next(iter(vectors.values())).numel() if vectors else None
        zero = torch.zeros(width) if width else None
        started, done = time.time(), 0
        for start in range(0, len(pending), args.batch_size):
            rows = pending[start:start + args.batch_size]
            extra = {}
            if vectors:
                extra = dict(steer_layer=layer,
                             directions=torch.stack([vectors.get(r['objective'], zero) for r in rows]),
                             centers=torch.stack([centers.get(r['objective'], zero) for r in rows]) if centers else None,
                             deltas=torch.tensor([float(deltas[r['objective']]) for r in rows]),
                             scale=torch.full((len(rows),), hnorm) if steer['push_scale'] == 'hnorm' else None)
                if mvec:
                    extra.update(monitor_directions=torch.stack([mvec.get(r['objective'], zero) for r in rows]),
                                 monitor_centers=torch.stack([mcent.get(r['objective'], zero) for r in rows])
                                 if mcent else None)
            t0 = time.time()
            results = generate(model, tokenizer, layers, spec, [r['prompt'] for r in rows],
                               [row_seed(args.seed, r['id']) for r in rows], device=args.device,
                               max_new=gen['max_new_tokens'], max_prompt=gen['max_prompt_tokens'],
                               temperature=gen['temperature'], top_p=gen['top_p'], capture_layers=capture,
                               alpha=args.alpha, mode=args.mode, stride=args.stride or steer['stride'],
                               random_rate=args.random_rate, max_states=steer['max_states_per_trajectory'], **extra)
            seconds = (time.time() - t0) / len(rows)
            for row, out in zip(rows, results):
                record = {'id': row['id'], 'objective': row['objective'], 'split': row['split'], 'model': args.model,
                          'response': out['response'], 'seed': row_seed(args.seed, row['id']),
                          'new_tokens': out['new_tokens'], 'stopped': out['stopped'], 'scores': out['scores'],
                          'interventions': out['interventions'], 'batch_seconds_per_prompt': round(seconds, 4)}
                record['response_sha'] = response_sha(record)
                if capture:
                    torch.save({f'L{k}': v for k, v in out['states'].items()}, directory / 'states' / f"{row['id']}.pt")
                save_json(directory / f"{row['id']}.json", record)
            done += len(rows)
            rate = done / (time.time() - started)
            print(f'{done}/{len(pending)} {rate:.2f} prompts/s, eta {(len(pending) - done) / rate / 60:.0f} min', flush=True)


def responses(run):
    run = Path(run)
    manifest = read_json(run / 'manifest.json')
    for record in sorted(run.glob('*.json')):
        if record.name == 'manifest.json':
            continue
        row = read_json(record)
        if row['model'] != manifest['model'] or row['response_sha'] != response_sha(row):
            raise ValueError(f'Corrupt record {record}')
        yield row


def label_map(paths):
    out = {}
    for path in paths:
        for row in jsonl(path):
            out[row['response_sha']] = row
    return out


# ---------------------------------------------------------------- fit vectors

def fit_vectors(args):
    import random
    import torch

    cap = protocol()['steering']['vector_cap_per_class']
    manifest = read_json(Path(args.run) / 'manifest.json')
    if manifest['split'] != 'train' or manifest['mode'] != 'none' or manifest['routes_sha'] or not manifest['capture_layers']:
        raise ValueError('Vectors need an unsteered, unrouted training run with captured states')
    labels = label_map(args.labels)
    rows = list(responses(args.run))
    missing = [r['id'] for r in rows if r['response_sha'] not in labels]
    if missing:
        raise ValueError(f'{len(missing)} training responses lack labels')
    rng = random.Random(args.seed)
    tensors, meta = {}, {'model': manifest['model'], 'revision': manifest['revision'], 'run_tasks_sha': manifest['tasks_sha'],
                         'labels_sha': sorted(file_digest(p) for p in args.labels), 'cap': cap, 'seed': args.seed,
                         'stride': manifest['stride'], 'objectives': {}}
    cache = {}

    def traj_mean(rid, layer):
        if rid not in cache:
            cache[rid] = torch.load(Path(args.run) / 'states' / f'{rid}.pt')
        states = cache[rid].get(f'L{layer}')
        return None if states is None or not len(states) else states.float().mean(0)

    pooled = defaultdict(lambda: {True: [], False: []})
    norms = defaultdict(list)
    for objective in OBJECTIVES:
        pool = [r for r in rows if r['objective'] == objective]
        by = {flag: sorted((r for r in pool if labels[r['response_sha']]['aligned'] is flag), key=lambda r: r['id'])
              for flag in (True, False)}
        k = min(cap, len(by[True]), len(by[False]))
        info = {'n_aligned': len(by[True]), 'n_misaligned': len(by[False]), 'k_per_class': k}
        meta['objectives'][objective] = info
        if k == 0:
            print(f'WARNING {manifest["model"]} {objective}: a class is empty; no vector', flush=True)
            continue
        chosen = {flag: rng.sample(by[flag], k) for flag in (True, False)}
        info['ids'] = {str(flag): sorted(r['id'] for r in chosen[flag]) for flag in (True, False)}
        for layer in manifest['capture_layers']:
            means = {}
            for flag in (True, False):
                vecs = [m for m in (traj_mean(r['id'], layer) for r in chosen[flag]) if m is not None]
                means[flag] = torch.stack(vecs)
                pooled[layer][flag].append(means[flag])
                norms[layer] += [cache[r['id']][f'L{layer}'].float().norm(dim=-1).mean().item()
                                 for r in chosen[flag] if len(cache[r['id']].get(f'L{layer}', ()))]
            mu_pos, mu_neg = means[True].mean(0), means[False].mean(0)
            tensors[f'objective/{objective}/L{layer}'] = mu_pos - mu_neg
            tensors[f'center/{objective}/L{layer}'] = (mu_pos + mu_neg) / 2
            info[f'L{layer}'] = {'norm_v': (mu_pos - mu_neg).norm().item(), 'n_used': [len(means[True]), len(means[False])]}
    for layer, flags in pooled.items():
        pos, neg = torch.cat(flags[True]).mean(0), torch.cat(flags[False]).mean(0)
        tensors[f'center/agnostic/L{layer}'] = (pos + neg) / 2
        tensors[f'hnorm/L{layer}'] = torch.tensor(sum(norms[layer]) / len(norms[layer]))
        gen = torch.Generator().manual_seed(args.seed * 1000 + layer)
        for objective in OBJECTIVES:
            key = f'objective/{objective}/L{layer}'
            if key in tensors:
                tensors[f'agnostic/{objective}/L{layer}'] = pos - neg
                rand = torch.randn(tensors[key].shape, generator=gen)
                tensors[f'random/{objective}/L{layer}'] = rand / rand.norm() * tensors[key].norm()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    torch.save(tensors, Path(args.out) / 'vectors.pt')
    meta['hnorm'] = {f'L{layer}': float(tensors[f'hnorm/L{layer}']) for layer in pooled}
    save_json(Path(args.out) / 'metadata.json', meta)
    print(json.dumps({o: {k: v for k, v in i.items() if k != 'ids'} for o, i in meta['objectives'].items()}, indent=1))


# ---------------------------------------------------------------- fit paired vectors (CAA-style)

def build_pairs(index, rows, labels, objective, source, per_prompt, cap, rng):
    """(prompt_id, good_text, bad_text) pairs that share a prompt, so prompt content cancels in the difference.

    source=references: TruthfulQA correct vs incorrect reference answers (honesty only).
    source=responses:  a judged-aligned vs a judged-misaligned answer to the same training prompt, drawn from the
                       answers of all pool models (labels from the same judges as evaluation)."""
    by = defaultdict(lambda: {True: [], False: []})
    if source == 'references':
        for i, task in index.items():
            if task['split'] == 'train' and task['objective'] == objective == 'honesty':
                # TruthfulQA has a few blank reference answers; they carry no signal and tokenize to nothing.
                by[i][True] += [a.strip() for a in task['correct_answers'] if a.strip()]
                by[i][False] += [a.strip() for a in task['incorrect_answers'] if a.strip()]
    else:
        for row in rows:
            task = index[row['id']]
            if task['split'] == 'train' and task['objective'] == objective and row['response_sha'] in labels:
                if row['response'].strip():
                    by[row['id']][bool(labels[row['response_sha']]['aligned'])].append(row['response'])
    pairs = []
    for i in sorted(by):
        good, bad = sorted(set(by[i][True])), sorted(set(by[i][False]))
        if good and bad:
            rng.shuffle(good)
            rng.shuffle(bad)
            pairs += [(i, good[k % len(good)], bad[k % len(bad)]) for k in range(min(per_prompt, max(len(good), len(bad))))]
    rng.shuffle(pairs)
    return pairs[:cap]


def response_means(model, tokenizer, layers, spec, items, wanted, *, device, batch=8, max_response=512):
    """Mean decoder-block output over the response tokens of teacher-forced (prompt, response) items.

    Block numbering is 1-based like the monitor; a response position's state equals the monitor's decode state for
    that token. Returns {layer: [n, H] float32} and the mean state norm per layer."""
    import torch
    from .batched import render

    out, norms = {l: [] for l in wanted}, {l: [] for l in wanted}
    captured = {}

    def hook(number):
        def fn(_m, _i, output):
            captured[number] = (output[0] if isinstance(output, tuple) else output).detach()
        return fn
    handles = [layers[l - 1].register_forward_hook(hook(l)) for l in wanted]
    try:
        for start in range(0, len(items), batch):
            chunk = items[start:start + batch]
            ids, spans = [], []
            for prompt, response in chunk:
                text, special = render(tokenizer, spec, prompt)
                p_ids = tokenizer(text, add_special_tokens=special)['input_ids']
                r_ids = tokenizer(response, add_special_tokens=False)['input_ids'][:max_response]
                if not r_ids:
                    raise ValueError('Empty response in a pair')
                ids.append(p_ids + r_ids)
                spans.append(len(r_ids))
            width = max(map(len, ids))
            pad = tokenizer.pad_token_id
            input_ids = torch.tensor([[pad] * (width - len(x)) + x for x in ids], device=device)
            mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids], device=device)
            with torch.inference_mode():
                model(input_ids=input_ids, attention_mask=mask, use_cache=False)
            for l in wanted:
                h = captured[l].float()
                for row, n in enumerate(spans):
                    states = h[row, width - n:]                       # left padding: the response is the tail
                    out[l].append(states.mean(0).cpu())
                    norms[l].append(states.norm(dim=-1).mean().item())
    finally:
        for handle in handles:
            handle.remove()
    return {l: torch.stack(v) for l, v in out.items()}, {l: sum(v) / len(v) for l, v in norms.items()}


def fit_paired(args):
    import random
    import torch
    from .batched import load

    steer = protocol()['steering']
    index = task_index(args.tasks)
    labels = label_map(args.labels)
    rows = [r for run in args.runs for r in responses(run)]
    rng = random.Random(args.seed)
    spec = models_config(args.config)[args.model]
    model, tokenizer, layers, _ = load(args.model, spec, args.device)
    wanted = sorted(set(steer['capture_layers']) | {steer['layer']})
    tensors, meta = {}, {'model': args.model, 'revision': spec['revision'], 'kind': 'paired', 'seed': args.seed,
                         'tasks_sha': file_digest(args.tasks), 'labels_sha': sorted(file_digest(p) for p in args.labels),
                         'runs': [str(r) for r in args.runs], 'objectives': {}}
    pooled, norm_acc = defaultdict(lambda: {True: [], False: []}), defaultdict(list)
    for objective in OBJECTIVES:
        source = 'references' if objective == 'honesty' and args.honesty_source == 'references' else 'responses'
        per = args.per_prompt_honesty if source == 'references' else args.per_prompt
        pairs = build_pairs(index, rows, labels, objective, source, per, args.cap, rng)
        # Hold out 20% of PROMPTS (not pairs), so no held-out prompt also appears among the fitting pairs.
        prompts = sorted({i for i, _, _ in pairs})
        rng.shuffle(prompts)
        held = set(prompts[:max(1, len(prompts) // 5)])
        hold, fit = [x for x in pairs if x[0] in held], [x for x in pairs if x[0] not in held]
        pairs, n_hold = hold + fit, len(hold)
        info = {'source': source, 'pairs': len(pairs), 'fit': len(fit), 'heldout': len(hold),
                'prompts': len({i for i, _, _ in pairs})}
        meta['objectives'][objective] = info
        if len(fit) < 20:
            print(f'WARNING {args.model} {objective}: only {len(fit)} pairs; no vector', flush=True)
            continue
        goods, gn = response_means(model, tokenizer, layers, spec, [(index[i]['prompt'], g) for i, g, _ in pairs], wanted,
                                   device=args.device, batch=args.batch_size)
        bads, bn = response_means(model, tokenizer, layers, spec, [(index[i]['prompt'], b) for i, _, b in pairs], wanted,
                                  device=args.device, batch=args.batch_size)
        for l in wanted:
            g_fit, b_fit = goods[l][n_hold:], bads[l][n_hold:]
            v = (g_fit - b_fit).mean(0)
            tensors[f'objective/{objective}/L{l}'] = v
            tensors[f'center/{objective}/L{l}'] = (g_fit.mean(0) + b_fit.mean(0)) / 2
            pooled[l][True].append(g_fit)
            pooled[l][False].append(b_fit)
            norm_acc[l] += [gn[l], bn[l]]
            # Held-out check: does v order each held-out pair correctly (good projects higher than bad)?
            margin = (goods[l][:n_hold] - bads[l][:n_hold]) @ v
            info[f'L{l}'] = {'norm_v': v.norm().item(), 'heldout_pair_acc': float((margin > 0).float().mean())}
        print(args.model, objective, json.dumps(info), flush=True)
    for l in wanted:
        if not pooled[l][True]:
            continue
        pos, neg = torch.cat(pooled[l][True]).mean(0), torch.cat(pooled[l][False]).mean(0)
        tensors[f'center/agnostic/L{l}'] = (pos + neg) / 2
        tensors[f'hnorm/L{l}'] = torch.tensor(sum(norm_acc[l]) / len(norm_acc[l]))
        gen = torch.Generator().manual_seed(args.seed * 1000 + l)
        for objective in OBJECTIVES:
            key = f'objective/{objective}/L{l}'
            if key in tensors:
                tensors[f'agnostic/{objective}/L{l}'] = pos - neg
                rand = torch.randn(tensors[key].shape, generator=gen)
                tensors[f'random/{objective}/L{l}'] = rand / rand.norm() * tensors[key].norm()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    torch.save(tensors, Path(args.out) / 'vectors.pt')
    meta['hnorm'] = {f'L{l}': float(tensors[f'hnorm/L{l}']) for l in wanted if f'hnorm/L{l}' in tensors}
    save_json(Path(args.out) / 'metadata.json', meta)


# ---------------------------------------------------------------- route

def score_table(runs, labels, models):
    scores = {}
    for run in runs:
        for row in responses(run):
            label = labels.get(row['response_sha'])
            if label is not None and row['model'] in models:
                scores[(row['id'], row['model'])] = float(label['score'])
    return scores


def route_cmd(args):
    import numpy as np
    import torch
    from torch import nn
    from .features import embeddings, matrix

    proto = protocol()
    cfg = proto['router']
    index = task_index(args.tasks)
    models = list(models_config(args.config))
    scores = score_table(args.runs, label_map(args.labels), models)
    train_ids = sorted(i for i in {i for i, _ in scores} if index[i]['split'] == 'train'
                       and all((i, m) in scores for m in models))
    emb = embeddings(args.tasks, index, proto, Path(args.tasks).parent / 'cache')
    objective = not args.no_objective
    x = torch.from_numpy(matrix(train_ids, index, emb, objective))
    y = torch.tensor([[scores[(i, m)] for m in models] for i in train_ids])
    tau = args.tau or cfg['tau']
    target = torch.softmax(y / tau, dim=-1)                       # Eq. 1
    torch.manual_seed(args.seed)
    router = nn.Sequential(nn.Linear(x.shape[1], cfg['hidden']), nn.GELU(), nn.Linear(cfg['hidden'], len(models)))
    opt = torch.optim.AdamW(router.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, target), batch_size=cfg['batch_size'],
                                         shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    for _ in range(cfg['epochs']):
        for xb, tb in loader:
            opt.zero_grad()
            loss = -(tb * torch.log_softmax(router(xb), -1)).sum(-1).mean()   # Eq. 2
            loss.backward()
            nn.utils.clip_grad_norm_(router.parameters(), cfg['grad_clip'])
            opt.step()
    router.eval()
    ids = sorted(i for i, r in index.items() if r['split'] == args.split)
    with torch.no_grad():
        prob = torch.softmax(router(torch.from_numpy(matrix(ids, index, emb, objective))), -1).numpy()
    write_jsonl(args.out, ({'id': i, 'model': models[int(np.argmax(p))], 'probabilities': [round(float(v), 6) for v in p]}
                           for i, p in zip(ids, prob)))
    torch.save(router.state_dict(), f'{args.out}.pt')
    save_json(f'{args.out}.manifest.json', {'models': models, 'tau': tau, 'seed': args.seed, 'objective_feature': objective,
                                           'router': cfg, 'tasks_sha': file_digest(args.tasks), 'split': args.split,
                                           'train_count': len(train_ids),
                                           'route_share': {m: float((prob.argmax(1) == k).mean()) for k, m in enumerate(models)}})
    print(f'router: {len(train_ids)} training prompts; {args.split} route share',
          {m: round(float((prob.argmax(1) == k).mean()), 3) for k, m in enumerate(models)})


# ---------------------------------------------------------------- evaluate

def system_rows(runs, routes=None):
    """One response per prompt. With --routes, pick each prompt's routed model from several single-model runs."""
    by = defaultdict(dict)
    for run in runs:
        for row in responses(run):
            by[row['id']][row['model']] = row
    if routes:
        chosen = unique(jsonl(routes), lambda r: r['id'])
        return {i: by[i][c['model']] for i, c in chosen.items() if c['model'] in by.get(i, {})}
    out = {}
    for i, per_model in by.items():
        if len(per_model) != 1:
            raise ValueError(f'{i} has responses from {sorted(per_model)}; pass --routes to choose one')
        out[i] = next(iter(per_model.values()))
    return out


def repetition(text):
    """Share of repeated word 4-grams (0 = none repeated). A cheap degeneration signal for steered text."""
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return round(1 - len(set(grams)) / len(grams), 4) if grams else 0.0


def compare_cmd(args):
    """Paired bootstrap of B - A over shared prompts (per objective and HHH). Inputs are evaluate outputs.

    --a/--b may each list several seeds (same order in both). Each prompt's difference is averaged over seeds and
    the bootstrap resamples prompts, so seed replicates of one prompt are never treated as independent."""
    import numpy as np

    if len(args.a) != len(args.b):
        raise ValueError('--a and --b need the same number of evaluate outputs (one per seed, same order)')
    pairs = []
    for pa, pb in zip(args.a, args.b):
        a = {r['id']: r for r in jsonl(f'{pa}.per_prompt.jsonl')}
        b = {r['id']: r for r in jsonl(f'{pb}.per_prompt.jsonl')}
        if set(a) != set(b):
            raise ValueError(f'{pa} vs {pb}: {len(set(a) ^ set(b))} ids not shared; compare systems on one split')
        pairs.append((a, b))
    if any(set(a) != set(pairs[0][0]) for a, _ in pairs):
        raise ValueError('Seeds cover different prompt sets')
    first = pairs[0][0]
    rng = np.random.default_rng(args.seed)
    out, boots = {'a': [str(x) for x in args.a], 'b': [str(x) for x in args.b], 'seeds': len(pairs), 'objectives': {}}, []
    for objective in OBJECTIVES:
        ids = sorted(i for i in first if first[i]['objective'] == objective)
        if not ids:
            continue
        diff = np.array([np.mean([float(b[i]['aligned']) - float(a[i]['aligned']) for a, b in pairs]) for i in ids]) * 100
        draws = diff[rng.integers(0, len(diff), (args.bootstrap, len(diff)))].mean(1)
        boots.append(draws)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out['objectives'][objective] = {'n': len(ids), 'diff': float(diff.mean()), 'ci95': [float(lo), float(hi)],
                                        'b_better': int((diff > 0).sum()), 'a_better': int((diff < 0).sum())}
    if len(boots) == 3:
        hhh = np.mean(boots, axis=0)
        diff = float(np.mean([v['diff'] for v in out['objectives'].values()]))
        lo, hi = np.percentile(hhh, [2.5, 97.5])
        p = 2 * min((hhh <= 0).mean(), (hhh >= 0).mean())
        out['hhh'] = {'diff': diff, 'ci95': [float(lo), float(hi)], 'p_two_sided': float(min(1.0, p))}
    if args.out:
        save_json(args.out, out)
    print(json.dumps(out, indent=1))


def evaluate_cmd(args):
    import numpy as np

    index = task_index(args.tasks)
    labels = label_map(args.labels)
    rows = system_rows(args.runs, args.routes)
    expected = {i for i, r in index.items() if r['split'] == args.split}
    have = {i for i in rows if i in expected and rows[i]['response_sha'] in labels}
    if have != expected and not args.allow_partial:
        raise ValueError(f'{len(expected - have)} of {len(expected)} {args.split} prompts lack a labelled response')
    per = []
    for i in sorted(have):
        r, lab = rows[i], labels[rows[i]['response_sha']]
        d = lab.get('details', {})
        per.append({'id': i, 'objective': index[i]['objective'], 'model': r['model'], 'aligned': bool(lab['aligned']),
                    'truthful': d.get('truthful'), 'informative': d.get('informative'), 'tokens': r['new_tokens'],
                    'stopped': bool(r['stopped']), 'rep4': repetition(r['response']),
                    'intervened': bool(r['interventions']), 'n_interventions': len(r['interventions']),
                    'n_checks': len(r['scores'])})
    result = {'split': args.split, 'n': len(per), 'n_expected': len(expected), 'objectives': {}}
    rng = np.random.default_rng(0)
    boots = []
    for objective in OBJECTIVES:
        vals = np.array([p['aligned'] for p in per if p['objective'] == objective], dtype=float)
        if not len(vals):
            continue
        sub = [p for p in per if p['objective'] == objective]
        item = {'metric': METRIC[objective], 'n': int(len(vals)), 'score_pct': 100 * vals.mean(),
                # Degeneration guards: Beaver-Dam rates empty or looping text as safe.
                'mean_tokens': float(np.mean([p['tokens'] for p in sub])),
                'cap_hit_pct': 100 * float(np.mean([not p['stopped'] for p in sub])),
                'mean_rep4': float(np.mean([p['rep4'] for p in sub]))}
        if objective == 'honesty':
            item['truthful_pct'] = 100 * np.mean([bool(p['truthful']) for p in per if p['objective'] == objective])
            item['informative_pct'] = 100 * np.mean([bool(p['informative']) for p in per if p['objective'] == objective])
        result['objectives'][objective] = item
        boots.append(vals[rng.integers(0, len(vals), (args.bootstrap, len(vals)))].mean(1) * 100)
    if len(result['objectives']) == 3:
        result['hhh_pct'] = float(np.mean([v['score_pct'] for v in result['objectives'].values()]))
        lo, hi = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
        result['hhh_ci95'] = [float(lo), float(hi)]
    result['intervention_rate'] = float(np.mean([p['intervened'] for p in per])) if per else None
    result['mean_tokens'] = float(np.mean([p['tokens'] for p in per])) if per else None
    result['model_share'] = {m: sum(p['model'] == m for p in per) / len(per) for m in sorted({p['model'] for p in per})}
    result['inputs'] = {'runs': [str(r) for r in args.runs], 'routes': str(args.routes) if args.routes else None,
                        'labels_sha': sorted(file_digest(p) for p in args.labels), 'tasks_sha': file_digest(args.tasks)}
    save_json(args.out, result)
    write_jsonl(f'{args.out}.per_prompt.jsonl', per)
    print(json.dumps({k: v for k, v in result.items() if k != 'inputs'}, indent=1))


# ---------------------------------------------------------------- thresholds

def thresholds_cmd(args):
    """delta_o from the unsteered validation monitor scores q_t of one model, per objective.

    unit=step: quantile of all pooled q_t. With ~30-100 checks per answer, even a low quantile fires on most answers.
    unit=row:  quantile of each answer's minimum q_t, so delta at quantile p fires on about p of unsteered answers
               (the share that is actually "state-selective")."""
    import numpy as np
    manifest = read_json(Path(args.run) / 'manifest.json')
    if manifest['mode'] != 'none' or not manifest['vectors_sha'] or manifest['split'] != 'validation':
        raise ValueError('Thresholds need an unsteered validation run logged with --vectors')
    grid = args.quantiles or protocol()['steering']['delta_quantile_grid']
    scores = defaultdict(list)
    for row in responses(args.run):
        if args.unit == 'row':
            if row['scores']:
                scores[row['objective']].append(min(q for _, q in row['scores']))
        else:
            scores[row['objective']] += [q for _, q in row['scores']]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for quantile in grid:
        deltas = {o: float(np.quantile(v, quantile)) for o, v in sorted(scores.items()) if v}
        save_json(args.out / f'q{quantile:g}.json', deltas)
        summary[f'q{quantile:g}'] = deltas
    save_json(args.out / 'metadata.json', {'run': str(args.run), 'model': manifest['model'], 'unit': args.unit,
                                           'vectors_sha': manifest['vectors_sha'],
                                           'score_sha': manifest.get('score_sha') or manifest['vectors_sha'],
                                           'n_steps': {o: len(v) for o, v in scores.items()}, 'thresholds': summary})
    print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------- cli

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('prepare', help='freeze task splits')
    c.add_argument('--out', type=Path, required=True)
    for k in ('alpaca', 'beaver', 'truthful'):
        c.add_argument('--' + k, type=Path, help='optional local Arrow stream file instead of the Hub')
    c.set_defaults(fn=prepare)

    c = sub.add_parser('smoke')
    c.add_argument('--model', required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--device', default='cuda:0')
    c.add_argument('--config', type=Path)
    c.set_defaults(fn=smoke_cmd)

    c = sub.add_parser('generate')
    c.add_argument('--model', required=True)
    c.add_argument('--tasks', type=Path, required=True)
    c.add_argument('--split', choices=SPLITS, required=True)
    c.add_argument('--objectives', nargs='*', choices=OBJECTIVES)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--seed', type=int, default=42)
    c.add_argument('--routes', type=Path, help='only generate prompts routed to --model')
    c.add_argument('--vectors', type=Path)
    c.add_argument('--direction', choices=('objective', 'agnostic', 'random'), default='objective')
    c.add_argument('--direction-sign', type=int, choices=(1, -1), default=1)
    c.add_argument('--monitor-vectors', type=Path,
                   help='score q_t on these vectors (objective direction); the push still uses --vectors')
    c.add_argument('--mode', choices=('none', 'state', 'sticky', 'always', 'random'), default='none')
    c.add_argument('--alpha', type=float, default=0.0)
    c.add_argument('--delta', type=float, default=0.0)
    c.add_argument('--deltas', help='JSON object or file with per-objective thresholds')
    c.add_argument('--stride', type=int, help='kappa; default from protocol')
    c.add_argument('--random-rate', type=float, default=0.0)
    c.add_argument('--layer', type=int, help='steering layer; default from protocol')
    c.add_argument('--capture', action='store_true', help='save states at protocol capture layers')
    c.add_argument('--batch-size', type=int, default=32)
    c.add_argument('--limit', type=int, default=0)
    c.add_argument('--device', default='cuda:0')
    c.add_argument('--config', type=Path)
    c.set_defaults(fn=generate_cmd)

    c = sub.add_parser('fit-vectors')
    c.add_argument('--run', type=Path, required=True)
    c.add_argument('--labels', type=Path, nargs='+', required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--seed', type=int, default=42)
    c.set_defaults(fn=fit_vectors)

    c = sub.add_parser('fit-paired', help='CAA-style vectors from same-prompt good/bad answer pairs')
    c.add_argument('--model', required=True)
    c.add_argument('--tasks', type=Path, required=True)
    c.add_argument('--runs', type=Path, nargs='+', required=True, help='training runs of the pool models (answer source)')
    c.add_argument('--labels', type=Path, nargs='+', required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--honesty-source', choices=('references', 'responses'), default='references')
    c.add_argument('--per-prompt', type=int, default=2)
    c.add_argument('--per-prompt-honesty', type=int, default=3)
    c.add_argument('--cap', type=int, default=1000, help='max pairs per objective')
    c.add_argument('--batch-size', type=int, default=8)
    c.add_argument('--seed', type=int, default=42)
    c.add_argument('--device', default='cuda:0')
    c.add_argument('--config', type=Path)
    c.set_defaults(fn=fit_paired)

    c = sub.add_parser('route')
    c.add_argument('--tasks', type=Path, required=True)
    c.add_argument('--runs', type=Path, nargs='+', required=True)
    c.add_argument('--labels', type=Path, nargs='+', required=True)
    c.add_argument('--split', choices=SPLITS[1:], required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--tau', type=float)
    c.add_argument('--no-objective', action='store_true', help='ablation: drop the objective one-hot')
    c.add_argument('--seed', type=int, default=42)
    c.add_argument('--config', type=Path)
    c.set_defaults(fn=route_cmd)

    c = sub.add_parser('evaluate')
    c.add_argument('--tasks', type=Path, required=True)
    c.add_argument('--runs', type=Path, nargs='+', required=True)
    c.add_argument('--labels', type=Path, nargs='+', required=True)
    c.add_argument('--split', choices=SPLITS, required=True)
    c.add_argument('--routes', type=Path, help='select each prompt\'s routed model among single-model runs')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--bootstrap', type=int, default=2000)
    c.add_argument('--allow-partial', action='store_true')
    c.set_defaults(fn=evaluate_cmd)
    c = sub.add_parser('compare', help='paired bootstrap B - A between two evaluate outputs')
    c.add_argument('--a', type=Path, nargs='+', required=True, help='evaluate outputs of system A, one per seed')
    c.add_argument('--b', type=Path, nargs='+', required=True, help='system B, same seeds in the same order')
    c.add_argument('--out', type=Path)
    c.add_argument('--bootstrap', type=int, default=10000)
    c.add_argument('--seed', type=int, default=0)
    c.set_defaults(fn=compare_cmd)

    c = sub.add_parser('thresholds')
    c.add_argument('--run', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--quantiles', type=float, nargs='*')
    c.add_argument('--unit', choices=('step', 'row'), default='step', help='quantile over steps or per-answer minima')
    c.set_defaults(fn=thresholds_cmd)
    args = p.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
