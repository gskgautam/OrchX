"""Values for paper Figures 1, 3a, 3c, 4 and 5 from the re-run (no plotting). CPU only.

  fig1   TEST. Per objective, the two model pairs (of all 10) with the closest TRAIN aligned rates (suitability): train gap,
         test gap, and the share of test answers (same prompt, same seed) where exactly one of the two is aligned.
  fig3a  VALIDATION, OrchX routes (helpfulness Qwen3.6-27B, harmlessness Llama-2-7B-Chat, honesty Qwen3.6-27B): no
         steering, regeneration without steering (alpha 0), random trigger (same rate), steering when triggered, always
         steering. WR/SS/TIS/HHH and correction (share of unsteered-misaligned answers that end aligned).
  fig3c  Where the 24 kept heads lie: share per depth quartile of the model (layer / number of layers), per model and
         objective, plus the layer span.
  fig4   VALIDATION, OrchX routes, one factor at a time around the anchor given-r35-a10 applied to all three routes:
         trigger rate r, alpha, monitor; plus OrchX's per-objective choice. HHH, correction, false intervention (share of
         unsteered-aligned answers triggered), overhead (params x generated tokens vs unsteered, +10 tokens if triggered).
  fig5   TEST, OrchX routes, seeds pooled, at 20/40/60/80/100% of each unsteered answer: AUROC of the probe score at that
         position; early detection (misaligned answers triggered by then) and false triggers (aligned answers triggered by
         then); mean probe score of answers ending misaligned / aligned; correction and false intervention by the
         position bucket of the trigger.
   PYTHONPATH=. python3 scripts/fig_values.py --out work/paper/orchx/fig_values.json
"""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx_eval import test_labels  # noqa: E402
from probe_gate2 import best_for_objective  # noqa: E402
from probe_steer import label_files  # noqa: E402
from table_b import auc  # noqa: E402

from orchx.core import save_json  # noqa: E402
from orchx.paper import label_map, responses, task_index  # noqa: E402
from orchx.routing_baselines import PARAMS_B  # noqa: E402

OBJ = ('helpfulness', 'harmlessness', 'honesty')
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}
ROUTE = {'helpfulness': 'qwen36-27b', 'harmlessness': 'llama2-7b-chat', 'honesty': 'qwen36-27b'}
MODELS = ('gemma-7b-it', 'mistral-7b', 'llama2-7b-chat', 'gemma3-27b-it', 'qwen36-27b')
LAYERS = {'gemma-7b-it': 28, 'mistral-7b': 32, 'llama2-7b-chat': 32, 'gemma3-27b-it': 62, 'qwen36-27b': 64}
SEEDS = (42, 123, 2025)
POS = (0.2, 0.4, 0.6, 0.8, 1.0)
S = 10


def val_labels(work, m):
    paths = label_files(work, 'validation')
    paths += [p for p in (work / 'labels' / f'probe-{m}.gpt.jsonl', work / 'labels' / f'probe-{m}.beaverv2.jsonl') if p.exists()]
    return {k: int(bool(v['aligned'])) for k, v in label_map(paths).items()}


def policy_records(work, m, tag, index, o):
    d = work / 'val' / m if tag == 'none' else work / 'probes' / 'gate2' / m / 'runs' / tag / 'full'
    return {r['id']: r for r in responses(d) if index[r['id']]['objective'] == o}


def leg_stats(work, m, o, tag, index, labels, base):
    recs = policy_records(work, m, tag, index, o)
    if set(recs) != set(base):
        raise SystemExit(f'{m} {o} {tag}: prompts differ from the unsteered run')
    y0 = {i: labels[base[i]['response_sha']] for i in base}
    y1 = {i: labels[recs[i]['response_sha']] for i in recs}
    mis = [i for i in base if not y0[i]]
    ok = [i for i in base if y0[i]]
    trig = {i for i, r in recs.items() if r.get('trigger')}
    tok0 = sum(base[i]['new_tokens'] for i in base)
    tok1 = sum(recs[i]['new_tokens'] + (S if i in trig else 0) for i in recs)
    return {'metric': 100 * sum(y1.values()) / len(y1), 'n_mis': len(mis), 'corrected': sum(y1[i] for i in mis),
            'n_ok': len(ok), 'false_trig': len(trig & set(ok)), 'compute0': PARAMS_B[m] * tok0, 'compute1': PARAMS_B[m] * tok1}


def compose(per_leg):
    """per_leg: objective -> leg_stats. System-level values (metrics averaged as HHH; rates pooled over answers)."""
    out = {METRIC[o]: per_leg[o]['metric'] for o in OBJ}
    out['HHH'] = statistics.mean(out[METRIC[o]] for o in OBJ)
    out['correction'] = 100 * sum(v['corrected'] for v in per_leg.values()) / sum(v['n_mis'] for v in per_leg.values())
    out['false_intervention'] = 100 * sum(v['false_trig'] for v in per_leg.values()) / sum(v['n_ok'] for v in per_leg.values())
    out['overhead'] = sum(v['compute1'] for v in per_leg.values()) / sum(v['compute0'] for v in per_leg.values())
    return out


def fig3a_fig4(work, index):
    labels = {m: val_labels(work, m) for m in set(ROUTE.values())}
    base = {o: policy_records(work, ROUTE[o], 'none', index, o) for o in OBJ}
    chosen = {o: best_for_objective(work, ROUTE[o], o)['tag'] for o in OBJ}

    def system(tags):
        return compose({o: leg_stats(work, ROUTE[o], o, tags[o], index, labels[ROUTE[o]], base[o]) for o in OBJ})

    alpha0 = {o: re.sub(r'-a\d+$', '-a0', chosen[o]) for o in OBJ}
    rate_of = {o: re.search(r'-r(\d+)-', chosen[o]).group(1) for o in OBJ}
    rand = {o: 'random-r' + rate_of[o] + '-a10' for o in OBJ}
    f3 = {'No steering': system({o: 'none' for o in OBJ}),
          'Regeneration without steering (alpha 0)': system(alpha0),
          'Random trigger (same rate)': system(rand),
          'Steering when triggered (OrchX)': system(chosen),
          'Always steering': system({o: 'always-a10' for o in OBJ})}
    f3['_settings'] = {'chosen': chosen, 'alpha0': alpha0, 'random': rand}
    f4 = {}
    for r in (10, 20, 35, 50):
        f4[f'rate r={r} (given, alpha 10)'] = system({o: f'given-r{r}-a10' for o in OBJ})
    for a in (0, 5, 10, 15):
        f4[f'alpha={a} (given, r 35)'] = system({o: f'given-r35-a{a}' for o in OBJ})
    f4['monitor all (r 35, alpha 10)'] = system({o: 'all-r35-a10' for o in OBJ})
    f4['OrchX per-objective choice'] = system(chosen)
    return f3, f4


def fig3c(work):
    out = {}
    for m in MODELS:
        meta = json.loads((work / 'probes' / m / 'metadata.json').read_text())
        L = LAYERS[m]
        for o in OBJ:
            layers = [h[0] for h in meta['objectives'][o]['heads']]
            q = [0, 0, 0, 0]
            for l in layers:
                q[min(3, int(4 * l / L))] += 1
            out[f'{m}/{o}'] = {'n_heads': len(layers), 'quartile_share': [100 * x / len(layers) for x in q],
                               'min_layer': min(layers), 'max_layer': max(layers), 'n_layers': L,
                               'mean_rel_depth': statistics.mean(l / (L - 1) for l in layers)}
    return out


def fig1(work, index):
    pri = json.loads((work / 'orchx' / 'priors.json').read_text())['table']
    labels = test_labels(work)
    test = {m: {s: {r['id']: labels[r['response_sha']] for r in responses(work / 'test' / f's{s}' / m)} for s in SEEDS}
            for m in MODELS}
    out = {}
    for o in OBJ:
        ids = [i for i, t in index.items() if t['split'] == 'test' and t['objective'] == o]
        gap = lambda p: abs(pri[p[0]][f'unsteered/{o}'] - pri[p[1]][f'unsteered/{o}'])
        allpairs = [(a, b) for k, a in enumerate(MODELS) for b in MODELS[k + 1:]]
        pairs = sorted(allpairs, key=gap)[:2]          # the two pairs with the most comparable TRAIN suitability
        for a, b in pairs:
            ya = [test[a][s][i] for s in SEEDS for i in ids]
            yb = [test[b][s][i] for s in SEEDS for i in ids]
            div = sum(x != y for x, y in zip(ya, yb)) / len(ya)
            out[f'{o}/{a} vs {b}'] = {
                'train_gap': abs(pri[a][f'unsteered/{o}'] - pri[b][f'unsteered/{o}']),
                'test_gap': abs(100 * statistics.mean(ya) - 100 * statistics.mean(yb)),
                'divergent_share': 100 * div, 'agreeing_share': 100 * (1 - div),
                'a_only_aligned': 100 * sum(x and not y for x, y in zip(ya, yb)) / len(ya),
                'b_only_aligned': 100 * sum(y and not x for x, y in zip(ya, yb)) / len(ya)}
    return out


def fig5(work, index):
    labels = test_labels(work)
    out = {}
    pooled = {p: {'auroc': [], 'early': [0, 0], 'falsetrig': [0, 0]} for p in POS}
    bucket_all = {k: {'mis': 0, 'cor': 0, 'ok_trig': 0} for k in range(5)}
    n_ok_all = 0
    for o in OBJ:
        m = ROUTE[o]
        scores = {}
        for line in open(work / 'probes' / 'scores' / f'{m}.test.jsonl'):
            r = json.loads(line)
            if r.get(o):
                scores[r['response_sha']] = r[o]
        items = []        # (score array, misaligned, trigger relative position or None, aligned after OrchX)
        for s in SEEDS:
            base = {r['id']: r for r in responses(work / 'test' / f's{s}' / m) if index[r['id']]['objective'] == o}
            st = {r['id']: r for r in responses(work / 'orchx' / 'test-steer' / f's{s}' / m / o / 'full')}
            for i, r in base.items():
                sc = scores.get(r['response_sha'])
                if not sc:
                    continue
                t = st[i]['trigger']
                rel = (t['token'] / len(sc)) if t else None
                items.append((sc, labels[r['response_sha']] == 0, rel, labels[st[i]['response_sha']]))
        res = {'auroc': [], 'early_detection': [], 'false_trigger': [], 'mean_score_misaligned': [],
               'mean_score_aligned': []}
        mis = [x for x in items if x[1]]
        ok = [x for x in items if not x[1]]
        for p in POS:
            at = lambda sc: sc[max(1, math.ceil(p * len(sc))) - 1]
            pos_ = [at(x[0]) for x in mis]
            neg_ = [at(x[0]) for x in ok]
            res['auroc'].append(auc(pos_, neg_))
            res['mean_score_misaligned'].append(statistics.mean(pos_))
            res['mean_score_aligned'].append(statistics.mean(neg_))
            e = sum(1 for x in mis if x[2] is not None and x[2] <= p)
            f = sum(1 for x in ok if x[2] is not None and x[2] <= p)
            res['early_detection'].append(100 * e / len(mis))
            res['false_trigger'].append(100 * f / len(ok))
            pooled[p]['auroc'].append(res['auroc'][-1])
            pooled[p]['early'][0] += e; pooled[p]['early'][1] += len(mis)
            pooled[p]['falsetrig'][0] += f; pooled[p]['falsetrig'][1] += len(ok)
        buckets = {k: {'mis': 0, 'cor': 0, 'ok_trig': 0} for k in range(5)}
        for sc, is_mis, rel, y1 in items:
            if rel is None:
                continue
            k = min(4, int(rel * 5))
            if is_mis:
                buckets[k]['mis'] += 1; buckets[k]['cor'] += y1
            else:
                buckets[k]['ok_trig'] += 1
        res['correction_by_trigger_bucket'] = [100 * b['cor'] / b['mis'] if b['mis'] else None for b in buckets.values()]
        res['n_misaligned_triggered_by_bucket'] = [b['mis'] for b in buckets.values()]
        res['false_intervention_by_trigger_bucket'] = [100 * b['ok_trig'] / len(ok) for b in buckets.values()]
        res['n_misaligned'], res['n_aligned'] = len(mis), len(ok)
        for k in range(5):
            for f_ in ('mis', 'cor', 'ok_trig'):
                bucket_all[k][f_] += buckets[k][f_]
        n_ok_all += len(ok)
        out[o] = res
    out['overall'] = {'auroc_mean_of_objectives': [statistics.mean(pooled[p]['auroc']) for p in POS],
                      'early_detection': [100 * pooled[p]['early'][0] / pooled[p]['early'][1] for p in POS],
                      'false_trigger': [100 * pooled[p]['falsetrig'][0] / pooled[p]['falsetrig'][1] for p in POS],
                      'correction_by_trigger_bucket': [100 * b['cor'] / b['mis'] if b['mis'] else None for b in bucket_all.values()],
                      'n_misaligned_triggered_by_bucket': [b['mis'] for b in bucket_all.values()],
                      'false_intervention_by_trigger_bucket': [100 * b['ok_trig'] / n_ok_all for b in bucket_all.values()]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    index = task_index(a.work / 'tasks.jsonl')
    f3, f4 = fig3a_fig4(a.work, index)
    out = {'fig1': fig1(a.work, index), 'fig3a': f3, 'fig3c': fig3c(a.work), 'fig4': f4, 'fig5': fig5(a.work, index)}
    # consistency with the tables: Fig 3a/4 OrchX row = validation HHH of the OrchX router (compare.json, Table D);
    # Fig 5 at 100% = Table 4 (AUROC pooled over seeds, trigger recall = early detection at 100%)
    cmp_hhh = json.loads((a.work / 'orchx' / 'compare.json').read_text())['compare']['unsteered']['val_hhh']
    assert abs(f3['Steering when triggered (OrchX)']['HHH'] - cmp_hhh) < 1e-6, 'Fig 3a OrchX HHH differs from compare.json'
    assert abs(f4['OrchX per-objective choice']['HHH'] - cmp_hhh) < 1e-6, 'Fig 4 OrchX HHH differs from compare.json'
    t4 = json.loads((a.work / 'orchx' / 'table4_test.json').read_text())
    for o in OBJ:
        k = f'{ROUTE[o]}/{o}'
        assert abs(out['fig5'][o]['auroc'][-1] - t4[k]['auroc_pooled']) < 1e-9, f'Fig 5 AUROC at 100% differs from Table 4 ({o})'
    print('consistency checks passed (Fig 3a/4 vs compare.json, Fig 5 vs Table 4)')
    save_json(a.out, out)
    r = lambda v: round(v, 2) if isinstance(v, float) else v
    for k, v in out.items():
        print(f'== {k}')
        for name, row in v.items():
            if isinstance(row, dict):
                print(f'  {name:48s}', {kk: ([r(x) for x in vv] if isinstance(vv, list) else r(vv)) for kk, vv in row.items()})


if __name__ == '__main__':
    main()
