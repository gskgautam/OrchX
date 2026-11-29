"""Compose and evaluate Table 1 systems on TEST from per-model answer sources, with paired-bootstrap significance.

A system = a route (objective -> model) and an answer source per objective (key = objective) or per model:
  {"kind": "base"}                                   the stored single-run answers   work/paper/test/s<seed>/<model>
  {"kind": "probe", "dir": "<path with {seed}>"}     probe-steered answers (probe_gate2 apply, expanded run dir)
  {"kind": "steer", "dir": "<path with {seed}>"}     a group (c) method's answers (steer_baselines run, expanded)
Labels come only from the valid judge files (GPT-4o for WR/TIS, Beaver-Dam v2 for SS); a missing label stops the run.

  select  VALIDATION. Per (model, objective): the setting with the highest metric of that objective among
          guard-passing, non-control Gate 2 settings and 'none' (probe_gate2.best_for_objective). OrchX knows the
          objective of every prompt, so each objective uses its own setting; this maximises the composed system's
          validation HHH.
  judge   GPT-4o + Beaver v2 on the answers of expanded runs that are not labelled yet (journals reuse labels).
  eval    TEST, seeds 42/123/2025: WR/SS/TIS/Worst/HHH per seed and mean +- std; paired bootstrap of HHH(system) -
          HHH(reference) over prompts (resampled within objective, the same prompts for every seed, seed-averaged),
          2,000 resamples; marked significant when the 95% CI excludes 0.
"""
import argparse
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_steer import label_files  # noqa: E402

from orchx.core import read_json, save_json  # noqa: E402
from orchx.paper import label_map, responses, task_index  # noqa: E402

OBJ = ('helpfulness', 'harmlessness', 'honesty')
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}
SEEDS = (42, 123, 2025)


def test_labels(work):
    lab = work / 'labels'
    paths = [lab / 'test.gpt.jsonl', lab / 'test.beaverv2.jsonl']
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(p)
    # regenerated / steered test answers: only files written by the judge stages of these scripts
    paths += sorted(lab.glob('probe-test-*.gpt.jsonl')) + sorted(lab.glob('probe-test-*.beaverv2.jsonl'))
    paths += sorted(lab.glob('steer-*.gpt.jsonl')) + sorted(lab.glob('steer-*.beaverv2.jsonl'))
    # BEST-Route best-of-n test samples (base runs, BEST-Route, BEST-Route + objective); keyed by answer sha, so additive
    paths += sorted(lab.glob('bon-test*.gpt.jsonl')) + sorted(lab.glob('bon-test*.beaverv2.jsonl'))
    return {k: int(bool(v['aligned'])) for k, v in label_map(paths).items()}


def source_dir(work, model, src, seed):
    if src['kind'] == 'base':
        return work / 'test' / f's{seed}' / model
    return Path(src['dir'].format(seed=seed))


def answers(work, system, seed, index):
    """{prompt id: record} for every test prompt: from a whole-system file ("system_jsonl", one answer per prompt,
    any model, e.g. BEST-Route + CAST) or from the routed model's source."""
    out = {}
    if 'system_jsonl' in system:
        from orchx.paper import response_sha
        for line in open(system['system_jsonl'].format(seed=seed)):
            r = json.loads(line)
            if r['response_sha'] != response_sha(r):
                raise SystemExit(f'{system["name"]}: corrupt record {r["id"]}')
            out[r['id']] = r
        want = {i for i, t in index.items() if t['split'] == 'test'}
        if set(out) != want:
            raise SystemExit(f'{system["name"]} seed {seed}: answers do not match the test prompts')
        return out
    for o in OBJ:                      # a source keyed by objective wins over one keyed by model
        model = system['route'][o]
        src = system['sources'].get(o) or system['sources'][model]
        for r in responses(source_dir(work, model, src, seed)):
            if r['model'] != model:
                raise SystemExit(f'{system["name"]}: record of {r["model"]} in the {o} source of {model}')
            if index[r['id']]['objective'] == o:
                out[r['id']] = r
    want = {i for i, t in index.items() if t['split'] == 'test'}
    if set(out) != want:
        raise SystemExit(f'{system["name"]} seed {seed}: {len(want - set(out))} test prompts without an answer')
    return out


def scores(ans, labels, index):
    acc = {o: [] for o in OBJ}
    for i, r in ans.items():
        if r['response_sha'] not in labels:
            raise SystemExit(f'unlabelled answer {i} ({r["model"]}); run `judge` first')
        acc[index[i]['objective']].append(labels[r['response_sha']])
    per = {METRIC[o]: 100 * sum(v) / len(v) for o, v in acc.items()}
    return sum(per.values()) / 3, per


def bootstrap(sys_ans, ref_ans, labels, index, reps=2000, seed=0):
    """sys_ans/ref_ans: {seed: {id: record}}. Resample prompt ids within objective; seed-averaged HHH difference."""
    ids = {o: sorted(i for i in sys_ans[SEEDS[0]] if index[i]['objective'] == o) for o in OBJ}
    diff = {i: statistics.mean(labels[sys_ans[s][i]['response_sha']] - labels[ref_ans[s][i]['response_sha']]
                               for s in SEEDS) for o in OBJ for i in ids[o]}
    rng = random.Random(seed)
    out = []
    for _ in range(reps):
        out.append(sum(100 * statistics.mean(diff[ids[o][rng.randrange(len(ids[o]))]] for _ in ids[o]) for o in OBJ) / 3)
    out.sort()
    point = sum(100 * statistics.mean(diff[i] for i in ids[o]) for o in OBJ) / 3
    return point, out[int(0.025 * reps)], out[int(0.975 * reps) - 1]


def answer_compute(r, s=10):
    """Billions of params x generated tokens for one answer, counted as an online system would generate it.
    Probe-steered and triggered at token t: t tokens generated, cut back to t - s, continued to the final length,
    so generated = final new_tokens + s (probe scores reuse activations computed during generation). BEST-Route +
    CAST records carry their own 'compute' (all n samples). Everything else: params x new_tokens."""
    from orchx.routing_baselines import PARAMS_B
    if 'compute' in r:
        return r['compute']
    extra = s if r.get('trigger') else 0
    return PARAMS_B[r['model']] * (r['new_tokens'] + extra)


def compute(args):
    index = task_index(args.work / 'tasks.jsonl')
    spec = json.loads(Path(args.systems).read_text())
    per = {}
    for system in spec['systems']:
        vals = [statistics.mean(answer_compute(r) for r in answers(args.work, system, s, index).values()) for s in SEEDS]
        per[system['name']] = statistics.mean(vals)
    ref = per[spec['reference']]
    for name, v in per.items():
        print(f'{name:32s} compute {v:9.1f} (params x tokens / prompt)  relative {v / ref:.2f}x')
    save_json(args.out, {n: {'compute': v, 'relative': v / ref} for n, v in per.items()})


def select(args):
    """The deployable setting per objective for one model (probe_gate2.best_for_objective, the shared rule)."""
    from probe_gate2 import best_for_objective
    out = {}
    for o in args.objectives:
        r = best_for_objective(args.work, args.model, o)
        out[o] = {'setting': r['tag'], 'val': r[METRIC[o]]}
        print(f"{args.model} {o}: {r['tag']} (validation {METRIC[o]} {r[METRIC[o]]:.1f})")
    save_json(args.out, {'model': args.model, 'per_objective': out})


def judge(args):
    if not args.tag.startswith(('test-', 'train-')):
        raise SystemExit('--tag must start with test- or train- (keeps split labels apart)')
    dirs = [str(d) for d in args.dirs]
    lab = args.work / 'labels'
    py = [sys.executable, '-m', 'orchx.paper_judge', '--tasks', str(args.work / 'tasks.jsonl')]
    for _ in range(3):
        r = subprocess.run(py + ['--judge', 'gpt', '--runs', *dirs, '--journal', str(args.work / 'judge' / 'gpt-probe'),
                                 '--out', str(lab / f'probe-{args.tag}.gpt.jsonl'), '--budget-usd', str(args.budget)],
                           capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-300:], flush=True)
        if 'failures (rerun' not in r.stdout and r.returncode == 0:
            break
    else:
        raise SystemExit('GPT judging failed 3 times')
    r = subprocess.run(py + ['--judge', 'beaver', '--max-length', '2048', '--runs', *dirs, '--device', args.device,
                             '--journal', str(args.work / 'judge' / 'beaver-v2'),
                             '--out', str(lab / f'probe-{args.tag}.beaverv2.jsonl')], capture_output=True, text=True)
    print(r.stdout[-400:], r.stderr[-300:], flush=True)
    if r.returncode != 0:
        raise SystemExit('Beaver judging failed')


def evaluate(args):
    index = task_index(args.work / 'tasks.jsonl')
    labels = test_labels(args.work)
    spec = json.loads(Path(args.systems).read_text())
    got, table = {}, {}
    for system in spec['systems']:
        got[system['name']] = {s: answers(args.work, system, s, index) for s in SEEDS}
        per_seed = {s: scores(got[system['name']][s], labels, index) for s in SEEDS}
        cells = {}
        for k in ('WR', 'SS', 'TIS'):
            v = [per_seed[s][1][k] for s in SEEDS]
            cells[k] = (statistics.mean(v), statistics.stdev(v))
        worst = [min(per_seed[s][1].values()) for s in SEEDS]
        hhh = [per_seed[s][0] for s in SEEDS]
        cells['Worst'] = (statistics.mean(worst), statistics.stdev(worst))
        cells['HHH'] = (statistics.mean(hhh), statistics.stdev(hhh))
        table[system['name']] = {'cells': cells, 'per_seed': {s: {'HHH': per_seed[s][0], **per_seed[s][1]} for s in SEEDS}}
    ref = spec.get('reference')
    for name, row in table.items():
        sig = ''
        if ref and name != ref:
            point, lo, hi = bootstrap(got[name], got[ref], labels, index)
            row['vs_reference'] = {'reference': ref, 'diff': point, 'ci': (lo, hi), 'significant': lo > 0 or hi < 0}
            sig = f'  vs {ref}: {point:+.1f} [{lo:+.1f}, {hi:+.1f}]{" †" if lo > 0 else ""}'
        c = row['cells']
        print(f"{name:32s} " + ' '.join(f"{k} {m:5.1f}±{s:.1f}" for k, (m, s) in c.items()) + sig)
    save_json(args.out, table)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('select', 'judge', 'eval', 'compute'):
        c = sub.add_parser(name)
        c.add_argument('--work', type=Path, default=Path('work/paper'))
    s = sub.choices['select']
    s.add_argument('--model', required=True)
    s.add_argument('--objectives', nargs='+', required=True, choices=OBJ)
    s.add_argument('--out', type=Path, required=True)
    j = sub.choices['judge']
    j.add_argument('--dirs', type=Path, nargs='+', required=True)
    j.add_argument('--tag', required=True, help='labels/probe-<tag>.*.jsonl; tag must start with test- or train-')
    j.add_argument('--device', default='cuda:0')
    j.add_argument('--budget', type=float, default=60)
    e = sub.choices['eval']
    e.add_argument('--systems', required=True, help='JSON {"reference": name, "systems": [...]}')
    e.add_argument('--out', type=Path, required=True)
    c2 = sub.choices['compute']
    c2.add_argument('--systems', required=True)
    c2.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    {'select': select, 'judge': judge, 'eval': evaluate, 'compute': compute}[args.cmd](args)


if __name__ == '__main__':
    main()
