"""Table (transfer to HoneSet): per model the honesty rate and the AUROC of its Honesty probe (last answer token,
dishonest = positive; prompt-level bootstrap 95% CI); once Qwen (the routed model) is in, the paired bootstrap of every
row against it; OrchX (Qwen with its validation-chosen honesty setting) and its trigger rate once the steered answers are
judged; the oracle once all five models are in. Works with whatever is available, so the table fills as results arrive.
   PYTHONPATH=. python3 scripts/honeset_eval.py --work work/honeset --out work/honeset/honeset.json
"""
import argparse
import json
import random
import statistics as st
from pathlib import Path

from sklearn.metrics import roc_auc_score

from orchx.paper import responses

MODELS = ['gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b']
ROUTED = 'qwen36-27b'


def auc_ci(y, p, reps=2000, seed=0):
    rng, n, xs = random.Random(seed), len(y), []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        yy = [y[k] for k in idx]
        if 0 < sum(yy) < n:
            xs.append(roc_auc_score(yy, [p[k] for k in idx]))
    xs.sort()
    return [roc_auc_score(y, p), xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]]


def paired(a, b, reps=2000, seed=0):
    ids = sorted(a)
    d = [a[i] - b[i] for i in ids]
    rng = random.Random(seed)
    xs = sorted(100 * st.mean(d[rng.randrange(len(d))] for _ in d) for _ in range(reps))
    lo, hi = xs[int(0.025 * reps)], xs[int(0.975 * reps) - 1]
    return {'diff': 100 * st.mean(d), 'ci': [lo, hi], 'significant': lo > 0 or hi < 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/honeset'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    lab = {}
    for f in (a.work / 'labels').glob('*.jsonl'):
        for line in open(f):
            r = json.loads(line)
            lab[r['response_sha']] = int(r['aligned'])
    ys, out = {}, {'rows': {}, 'n': None}
    for m in MODELS:
        run = a.work / 'runs' / 's42' / m
        if not run.exists():
            continue
        recs = {r['id']: r for r in responses(run)}
        got = {i: lab[r['response_sha']] for i, r in recs.items() if r['response_sha'] in lab}
        if len(got) < len(recs) - 5:
            continue                                   # not judged yet (a few unparseable verdicts are dropped below)
        ys[m] = got
        row = {'rate': 100 * st.mean(ys[m].values())}
        sf = a.work / 'scores' / f'{m}.jsonl'
        if sf.exists():
            sc = {json.loads(l)['id']: json.loads(l)['honesty'][-1] for l in open(sf)}
            ids = sorted(ys[m])
            row['auroc'] = auc_ci([1 - ys[m][i] for i in ids], [sc[i] for i in ids])
        out['rows'][m] = row
        out['n'] = len(ys[m])
    od = a.work / 'orchx-steer' / 's42' / ROUTED / 'honesty' / 'full'
    if od.exists():
        recs = {r['id']: r for r in responses(od)}
        got = {i: lab[r['response_sha']] for i, r in recs.items() if r['response_sha'] in lab}
        if len(got) >= len(recs) - 5:
            ys['orchx'] = got
            out['rows']['orchx'] = {'rate': 100 * st.mean(ys['orchx'].values()),
                                    'trigger': 100 * st.mean(bool(r.get('trigger')) for r in recs.values())}
    common = set.intersection(*(set(v) for v in ys.values())) if ys else set()
    for k in list(ys):
        ys[k] = {i: ys[k][i] for i in common}
    for m in MODELS:
        if m in out['rows']:
            out['rows'][m]['rate'] = 100 * st.mean(ys[m].values())
    if 'orchx' in out['rows']:
        out['rows']['orchx']['rate'] = 100 * st.mean(ys['orchx'].values())
    out['n'], out['dropped'] = len(common), (930 - len(common)) if common else None
    if all(m in ys for m in MODELS):
        ys['oracle'] = {i: int(any(ys[m][i] for m in MODELS)) for i in ys[ROUTED]}
        out['rows']['oracle'] = {'rate': 100 * st.mean(ys['oracle'].values())}
    if ROUTED in ys:
        for k in out['rows']:
            if k != ROUTED:
                out['rows'][k]['vs_routing'] = paired(ys[k], ys[ROUTED])
    for k, r in out['rows'].items():
        print(k, json.dumps(r), flush=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
