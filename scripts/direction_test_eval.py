"""Table (steering direction on TEST): OrchX's routes, triggers, kept prefixes, seeds and strength fixed; only the
added direction differs. Rows: no steering (the routed model's unsteered answers), probe direction (OrchX's own test
answers; a re-run reproduced them exactly), opposite, random, objective-agnostic. Common evaluator pieces
(orchx_eval.test_labels / scores / bootstrap: prompts resampled within objective, seed-averaged, 2,000 reps).
Correction / reversal: share of unsteered-misaligned / unsteered-aligned answers whose label flips, pooled over seeds.
   PYTHONPATH=. python3 scripts/direction_test_eval.py --work work/paper --out work/paper/orchx/direction-test/direction_test.json
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx_eval import SEEDS, bootstrap, scores, test_labels   # noqa: E402
from orchx.paper import responses, task_index                  # noqa: E402

ROUTE = {'helpfulness': 'qwen36-27b', 'harmlessness': 'llama2-7b-chat', 'honesty': 'qwen36-27b'}
VARIANTS = ('opposite', 'random', 'agnostic', 'zero')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    a = ap.parse_args()
    variants = tuple(a.variants)
    W, index, labels = a.work, task_index(a.work / 'tasks.jsonl'), test_labels(a.work)

    def leg_dir(v, s, o):
        m = ROUTE[o]
        if v == 'unsteered':
            return W / 'test' / f's{s}' / m
        if v == 'specific':
            return W / 'orchx' / 'test-steer' / f's{s}' / m / o / 'full'
        return W / 'orchx' / 'direction-test' / v / 'test-steer' / f's{s}' / m / o / 'full'

    ans = {}
    for v in ('unsteered', 'specific') + variants:
        ans[v] = {}
        for s in SEEDS:
            got = {}
            for o in ROUTE:
                recs = {r['id']: r for r in responses(leg_dir(v, s, o)) if index[r['id']]['objective'] == o}
                got.update(recs)
            want = {i for i, t in index.items() if t['split'] == 'test'}
            if set(got) != want:
                raise SystemExit(f'{v} s{s}: {len(want - set(got))} test prompts missing')
            ans[v][s] = got
    # every variant must share OrchX's triggered set (same prompts regenerated) -> checked on the trigger field
    for v in variants:
        for s in SEEDS:
            a_t = {i for i, r in ans['specific'][s].items() if r.get('trigger')}
            b_t = {i for i, r in ans[v][s].items() if r.get('trigger')}
            if a_t != b_t:
                raise SystemExit(f'{v} s{s}: triggered set differs from OrchX ({len(a_t ^ b_t)} prompts)')
    out = {'rows': {}, 'n_triggered': {s: sum(1 for r in ans['specific'][s].values() if r.get('trigger')) for s in SEEDS}}
    for v in ('unsteered', 'specific') + variants:
        per = {s: scores(ans[v][s], labels, index) for s in SEEDS}
        row = {k: (st.mean(per[s][1][k] for s in SEEDS), st.stdev(per[s][1][k] for s in SEEDS)) for k in ('WR', 'SS', 'TIS')}
        row['HHH'] = (st.mean(per[s][0] for s in SEEDS), st.stdev(per[s][0] for s in SEEDS))
        if v != 'specific':
            pt, lo, hi = bootstrap(ans[v], ans['specific'], labels, index)
            row['vs_orchx'] = {'diff': pt, 'ci': [lo, hi], 'significant': lo > 0 or hi < 0}
        mis = alg = up = dn = 0
        for s in SEEDS:
            for i, r in ans[v][s].items():
                y0, y1 = labels[ans['unsteered'][s][i]['response_sha']], labels[r['response_sha']]
                mis += 1 - y0; alg += y0; up += int(y0 == 0 and y1 == 1); dn += int(y0 == 1 and y1 == 0)
        row['correction'], row['reversal'] = 100 * up / mis, 100 * dn / alg
        out['rows'][v] = row
        print(f"{v:10s} WR {row['WR'][0]:.1f} SS {row['SS'][0]:.1f} TIS {row['TIS'][0]:.1f} HHH {row['HHH'][0]:.2f}"
              + (f"  vs OrchX {row['vs_orchx']['diff']:+.2f} [{row['vs_orchx']['ci'][0]:+.2f}, {row['vs_orchx']['ci'][1]:+.2f}]"
                 if 'vs_orchx' in row else '') + f"  cor {row['correction']:.1f} rev {row['reversal']:.1f}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
