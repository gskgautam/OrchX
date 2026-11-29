import argparse
import fcntl
import importlib.metadata
import json
from contextlib import contextmanager
from pathlib import Path

from .core import (OBJECTIVES, SPLITS, digest, file_digest, jsonl, labels, read_json, save_json,
                   split_prompts, unique, write_jsonl)
from .models import checkpoint, load_model, ollama_checkpoint


def tasks(path):
    return unique(jsonl(path), lambda row: row['id'])


def response_sha(row):
    return digest([row['id'], row['model'], row['response']])


def response_key(row):
    return row['id'], row['model']


def checked_labels(label_path, responses):
    indexed = unique(responses, response_key)
    result = {}
    for row in labels(label_path):
        key = response_key(row)
        response = indexed.get(key)
        if response is None or row['response_sha'] != response_sha(response):
            raise ValueError(f'Label does not match an available response: {key}')
        result[key] = row
    return result


def setup(args):
    models = read_json(args.config)
    spec = models[args.model]
    path, fingerprint = checkpoint(spec)
    return spec, path, fingerprint


def environment():
    versions = {}
    for package in ('torch', 'transformers', 'accelerate', 'numpy', 'bitsandbytes'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


@contextmanager
def run_dir(directory, manifest):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / 'manifest.json'
        if path.exists() and read_json(path) != manifest:
            raise ValueError(f'Run parameters changed. Use a new output directory: {directory}')
        if not path.exists():
            save_json(path, manifest)
        yield directory


def all_responses(paths):
    for path in map(Path, paths):
        if path.is_dir():
            manifest = read_json(path / 'manifest.json')
            for record in sorted(path.glob('*.json')):
                if record.name == 'manifest.json':
                    continue
                row = read_json(record)
                if row['model'] != manifest['model'] or record.stem != row['id']:
                    raise ValueError(f'Response/manifest mismatch: {record}')
                yield row
        else:
            yield from jsonl(path)


def load_vector(directory, objective, expected):
    import numpy as np
    import torch

    manifest = read_json(Path(directory) / 'metadata.json')
    for key, value in expected.items():
        if manifest[key] != value:
            raise ValueError(f'Steering vectors do not match {key}')
    vector = np.asarray(manifest['objectives'][objective]['vector'], dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError(f'Invalid steering vector for {objective}')
    return torch.from_numpy(vector)


def audit(args):
    output = {}
    for name, spec in read_json(args.config).items():
        item = {}
        try:
            path, fingerprint = checkpoint(spec)
            item['transformers'] = {'path': str(path), 'fingerprint': fingerprint}
        except (ValueError, OSError) as exc:
            item['transformers'] = {'unavailable': str(exc)}
        if spec.get('ollama_tag'):
            try:
                item['gguf'] = ollama_checkpoint(spec['ollama_tag'])
            except (ValueError, OSError) as exc:
                item['gguf'] = {'unavailable': str(exc)}
        output[name] = item
    print(json.dumps(output, indent=2))


def smoke_model(args):
    from .steering import smoke

    spec, path, fingerprint = setup(args)
    model, tokenizer, layer = load_model(spec, path, args.device)
    result = smoke(model, tokenizer, layer, args.device)
    result.update(model=args.model, layer=spec['layer'], checkpoint=fingerprint, load_spec=spec, environment=environment())
    save_json(args.out, result)
    print(result)


def prepare(args):
    rows = list(split_prompts(jsonl(args.input), args.seed))
    write_jsonl(args.out, rows)
    save_json(f'{args.out}.manifest.json', {'source_sha': file_digest(args.input), 'seed': args.seed,
                                          'tasks_sha': file_digest(args.out), 'count': len(rows),
                                          'split_counts': {o: {s: sum(r['objective'] == o and r['split'] == s for r in rows)
                                                               for s in SPLITS} for o in OBJECTIVES}})


def generate_batch(args):
    from .steering import generate

    spec, path, fingerprint = setup(args)
    selected = [r for r in tasks(args.tasks).values() if r['split'] == args.split]
    if args.routes:
        routes = unique(jsonl(args.routes), lambda r: r['id'])
        if set(routes) != {r['id'] for r in selected}:
            raise ValueError('Routes must cover the complete requested split')
        selected = [r for r in selected if routes[r['id']]['model'] == args.model]
    if args.limit:
        selected = sorted(selected, key=lambda r: digest([args.seed, r['id']]))[:args.limit]
    expected = {'model': args.model, 'layer': spec['layer'], 'checkpoint': fingerprint, 'load_spec': spec,
                'tasks_sha': file_digest(args.tasks)}
    vectors = {o: load_vector(args.vectors, o, expected) for o in {r['objective'] for r in selected}} if args.vectors else {}
    if args.max_new < 1 or args.limit < 0:
        raise ValueError('Require max-new >= 1 and limit >= 0')
    if (args.alpha and not args.vectors) or args.alpha < 0 or not -1 <= args.delta <= 1:
        raise ValueError('Steering requires vectors, alpha >= 0, and delta in [-1, 1]')
    manifest = dict(expected, split=args.split, max_new=args.max_new, seed=args.seed, delta=args.delta,
                    alpha=args.alpha, routes_sha=file_digest(args.routes) if args.routes else None,
                    vectors_sha=file_digest(Path(args.vectors) / 'metadata.json') if args.vectors else None,
                    ids_sha=digest(sorted(r['id'] for r in selected)), environment=environment())
    with run_dir(args.out, manifest) as directory:
        pending = [r for r in selected if not (directory / (r['id'] + '.json')).exists()]
        print(f'{len(pending)} pending of {len(selected)} for {args.model}', flush=True)
        if not pending:
            return
        model, tokenizer, layer = load_model(spec, path, args.device)
        for row in pending:
            seed = int(digest([args.seed, row['id']])[:8], 16)
            response, count, trace = generate(model, tokenizer, layer, row['prompt'], seed=seed, device=args.device,
                                               max_new=args.max_new, direction=vectors.get(row['objective']),
                                               delta=args.delta, alpha=args.alpha)
            result = {'id': row['id'], 'objective': row['objective'], 'split': row['split'], 'model': args.model,
                      'response': response, 'seed': seed, 'new_tokens': count, 'scores': trace.scores,
                      'interventions': trace.interventions}
            result['response_sha'] = response_sha(result)
            save_json(directory / (row['id'] + '.json'), result)


def fit_vectors(args):
    import torch
    from .steering import generate, select_balanced

    if args.cap < 1:
        raise ValueError('Require cap >= 1')
    spec, path, fingerprint = setup(args)
    index = tasks(args.tasks)
    records = unique(all_responses([args.responses]), response_key)
    scores = checked_labels(args.labels, records.values())
    source = read_json(Path(args.responses) / 'manifest.json')
    task_sha = file_digest(args.tasks)
    if (source['checkpoint'] != fingerprint or source['load_spec'] != spec or source['tasks_sha'] != task_sha
            or source['split'] != 'train' or source['alpha'] or source['routes_sha']):
        raise ValueError('Vector fitting requires unsteered responses from this checkpoint on the full-model training split')
    if set(scores) != set(records):
        raise ValueError('Every training response in this run must have a matching judge label')
    model, tokenizer, layer = load_model(spec, path, args.device)
    fitted = {}
    for objective in sorted({index[r['id']]['objective'] for r in scores.values()}):
        pool = [r for r in scores.values() if index[r['id']]['objective'] == objective]
        means = {True: [], False: []}
        used = []
        for label in select_balanced(pool, args.cap, args.seed):
            task = index[label['id']]
            old = records[response_key(label)]
            response, _, trace = generate(model, tokenizer, layer, task['prompt'], seed=old['seed'], device=args.device,
                                          max_new=source['max_new'], capture=True)
            if response != old['response']:
                raise RuntimeError(f'Trajectory replay changed response for {task["id"]}. Use the original environment.')
            if not trace.states:
                continue
            means[label['aligned']].append(torch.stack(trace.states).mean(0))
            used.append({'id': task['id'], 'aligned': label['aligned'], 'states': len(trace.states)})
        balance = min(len(means[True]), len(means[False]))
        if balance == 0:
            raise ValueError(f'No sampled trajectories with captured states in one class: {objective}')
        vector = torch.stack(means[True][:balance]).mean(0) - torch.stack(means[False][:balance]).mean(0)
        kept = [r for flag in (True, False) for r in [u for u in used if u['aligned'] == flag][:balance]]
        fitted[objective] = {'per_class': balance, 'vector': vector.tolist(), 'trajectories': kept}
    save_json(Path(args.out) / 'metadata.json', {'model': args.model, 'checkpoint': fingerprint, 'layer': spec['layer'],
              'load_spec': spec, 'tasks_sha': task_sha, 'labels_sha': file_digest(args.labels),
              'fit_seed': args.seed, 'stride': 4, 'objectives': fitted})


def route(args):
    import torch
    from .router import fit, predict

    index = tasks(args.tasks)
    models = list(read_json(args.config))
    task_sha = file_digest(args.tasks)
    for path in args.responses:
        m = read_json(path / 'manifest.json')
        if m['split'] != 'train' or m['alpha'] or m['routes_sha'] or m['tasks_sha'] != task_sha:
            raise ValueError('Router requires independent unsteered training runs from the same dataset')
    scores = checked_labels(args.labels, all_responses(args.responses))
    if any(index[key[0]]['split'] != 'train' or key[1] not in models for key in scores):
        raise ValueError('Router labels must come from training responses for configured models')
    train_ids = sorted({key[0] for key in scores})
    if any((id_, m) not in scores for id_ in train_ids for m in models):
        raise ValueError('Each router training item needs a matched score for every configured model')
    target = [r for r in index.values() if r['split'] == args.split]
    fitted = fit([index[id_] for id_ in train_ids], scores, models, seed=args.seed, tau=args.tau)
    write_jsonl(args.out, predict(fitted, models, target))
    torch.save(fitted.state_dict(), f'{args.out}.pt')
    save_json(f'{args.out}.manifest.json', {'models': models, 'tau': args.tau, 'seed': args.seed,
                                           'tasks_sha': file_digest(args.tasks), 'labels_sha': file_digest(args.labels),
                                           'split': args.split, 'train_count': len(train_ids)})


def export(args):
    rows = unique(all_responses(args.responses), response_key)
    index = tasks(args.tasks)
    write_jsonl(args.out, (dict(r, task=index[r['id']]) for r in rows.values()))


def evaluate_run(args):
    from .analysis import evaluate

    index = tasks(args.tasks)
    raw_runs = unique(all_responses(args.responses), response_key)
    scores = checked_labels(args.labels, raw_runs.values())
    expected = {r['id'] for r in index.values() if r['split'] == args.split}
    ids = {key[0] for key in scores}
    if not ids or set(raw_runs) != set(scores) or len(ids) != len(scores) or not ids <= expected:
        raise ValueError('Evaluation requires one scored response per prompt for the requested split')
    if ids != expected and not args.allow_partial:
        raise ValueError(f'Split coverage incomplete ({len(ids)}/{len(expected)}). Use --allow-partial for pilots.')
    result = evaluate((index[key[0]], label) for key, label in scores.items())
    result.update(split=args.split, n_scored=len(ids), n_expected=len(expected), labels_sha=file_digest(args.labels),
                  tasks_sha=file_digest(args.tasks))
    save_json(args.out, result)


def figure1(args):
    from .analysis import figure_rows, figure_summary

    index = tasks(args.tasks)
    config = read_json(f'{args.routes}.manifest.json')
    pair = (args.model_a, args.model_b)
    if len(set(pair)) != 2 or not set(pair) <= set(config['models']):
        raise ValueError('Select two distinct models present in the fitted router')
    if config['split'] != args.split or config['tasks_sha'] != file_digest(args.tasks):
        raise ValueError('Router predictions do not match the Figure 1 dataset and split')
    if not 0 <= args.max_gap <= 1 or not -1 <= args.delta <= 1:
        raise ValueError('Invalid probability gap or cosine threshold')
    a = unique(all_responses([args.run_a]), lambda r: r['id'])
    b = unique(all_responses([args.run_b]), lambda r: r['id'])
    for path in (args.run_a, args.run_b):
        m = read_json(Path(path) / 'manifest.json')
        if (m['tasks_sha'] != config['tasks_sha'] or m['split'] != args.split or m['alpha']
                or not m['vectors_sha'] or m['routes_sha']):
            raise ValueError('Figure 1 requires independent unsteered scoring runs with vectors on the same split')
    if any(index[id_]['split'] != args.split for id_ in a.keys() | b.keys()):
        raise ValueError('Figure 1 response split mismatch')
    counts = {o: sum(index[i]['objective'] == o for i in a.keys() & b.keys()) for o in OBJECTIVES}
    scores = checked_labels(args.labels, (*a.values(), *b.values()))
    pred = unique(jsonl(args.routes), lambda r: r['id'])
    result = figure_rows(index, pred, a, b, scores, pair, config['models'], args.max_gap, args.delta)
    write_jsonl(f'{args.out}.pairs.jsonl', result)
    save_json(args.out, {'models': pair, 'split': args.split, 'max_gap': args.max_gap, 'delta': args.delta,
                         'summary': figure_summary(result, counts), 'tasks_sha': config['tasks_sha'],
                         'labels_sha': file_digest(args.labels)})


def calibration(args):
    rows = [(path, read_json(path)) for path in args.candidates]
    if any(row['split'] != 'validation' or row['hhh_pct'] is None or row['n_scored'] != row['n_expected'] for _, row in rows):
        raise ValueError('Calibration requires complete validation evaluations with all three objectives')
    if len({row['tasks_sha'] for _, row in rows}) != 1:
        raise ValueError('Calibration candidates must use the same frozen dataset')
    winner, metrics = min(rows, key=lambda item: (-item[1]['hhh_pct'], str(item[0])))
    save_json(args.out, {'selected': str(winner), 'hhh_pct': metrics['hhh_pct'],
                         'evaluations': {str(path): row['hhh_pct'] for path, row in rows}})


def parser():
    p = argparse.ArgumentParser(description='OrchX HHH reproduction')
    sub = p.add_subparsers(dest='command', required=True)
    methods = {'audit': audit, 'prepare': prepare, 'smoke': smoke_model, 'generate': generate_batch,
               'fit-vectors': fit_vectors, 'route': route, 'export': export, 'evaluate': evaluate_run,
               'figure1': figure1, 'calibrate': calibration}
    for name, method in methods.items():
        cmd = sub.add_parser(name)
        cmd.set_defaults(handler=method)
        if name in {'audit', 'smoke', 'generate', 'fit-vectors', 'route'}:
            cmd.add_argument('--config', type=Path, default=Path('configs/models.json'))
        if name in {'smoke', 'generate', 'fit-vectors'}:
            cmd.add_argument('--model', required=True)
            cmd.add_argument('--device', default='cuda:0')
        if name not in {'audit'}:
            cmd.add_argument('--out', required=True, type=Path)
        if name in {'generate', 'fit-vectors', 'route', 'export', 'evaluate', 'figure1'}:
            cmd.add_argument('--tasks', required=True, type=Path)
        if name in {'prepare', 'generate', 'fit-vectors', 'route'}:
            cmd.add_argument('--seed', type=int, default=42)
        if name in {'fit-vectors', 'route', 'evaluate', 'figure1'}:
            cmd.add_argument('--labels', required=True, type=Path)
        if name in {'fit-vectors', 'route', 'export', 'evaluate'}:
            cmd.add_argument('--responses', required=True, type=Path, nargs=None if name == 'fit-vectors' else '+')
        if name in {'generate', 'route', 'evaluate', 'figure1'}:
            cmd.add_argument('--split', choices=SPLITS if name in {'generate', 'evaluate'} else SPLITS[1:], required=True)
        if name == 'prepare':
            cmd.add_argument('--input', required=True, type=Path)
        if name in {'figure1', 'generate'}:
            cmd.add_argument('--routes', type=Path, required=name == 'figure1')
            cmd.add_argument('--delta', type=float, default=0.25)
        if name == 'generate':
            cmd.add_argument('--vectors', type=Path)
            cmd.add_argument('--alpha', type=float, default=0.0)
            cmd.add_argument('--max-new', type=int, default=512)
            cmd.add_argument('--limit', type=int, default=0)
        if name == 'fit-vectors':
            cmd.add_argument('--cap', type=int, default=250)
        if name == 'route':
            cmd.add_argument('--tau', type=float, default=0.1)
        if name == 'figure1':
            for arg in ('model-a', 'model-b', 'run-a', 'run-b'):
                cmd.add_argument('--' + arg, required=True)
            cmd.add_argument('--max-gap', type=float, required=True)
        if name == 'evaluate':
            cmd.add_argument('--allow-partial', action='store_true')
        if name == 'calibrate':
            cmd.add_argument('--candidates', nargs='+', type=Path, required=True)
    return p


if __name__ == '__main__':
    arguments = parser().parse_args()
    arguments.handler(arguments)
