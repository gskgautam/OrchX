"""Table 4 (TEST): probe score and steering behaviour for each OrchX leg (routed model x objective), seeds 42/123/2025.

Per seed, over the objective's test prompts, using the unsteered answer (base) and OrchX's answer (probe_gate2 apply):
  AUROC        probe score of the objective at the last answer token vs the base answer's judged label
               (misaligned = positive), 95% CI from 2,000 bootstrap resamples of prompts (with all seeds' answers)
  trigger P/R/F1  the trigger (the deployed setting fired on the base answer) as a detector of a misaligned base answer
  first trigger step  median answer token of the trigger, for base answers judged misaligned / aligned
  correction   share of base-misaligned answers whose OrchX answer is judged aligned
  false int.   share of base-aligned answers on which the trigger fired
  reversal     share of base-aligned answers whose OrchX answer is judged misaligned
Means over seeds are reported (AUROC CI from the pooled seeds).
   PYTHONPATH=. python3 scripts/table4_test.py --out work/paper/orchx/table4_test.json
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx_eval import test_labels  # noqa: E402
from table_b import auc_ci  # noqa: E402  (prompt-clustered bootstrap)

from orchx.core import save_json  # noqa: E402
from orchx.paper import responses, task_index  # noqa: E402

LEGS = (('qwen36-27b', 'helpfulness'), ('llama2-7b-chat', 'harmlessness'), ('qwen36-27b', 'honesty'))
SEEDS = (42, 123, 2025)


def auroc(pos, neg):
    if not pos or not neg:
        return float('nan')
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, rsum = 0, 0, 0.0
    while i < len(allv):                      # average ranks for ties
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2
        rsum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    index = task_index(a.work / 'tasks.jsonl')
    labels = test_labels(a.work)
    out = {}
    for m, o in LEGS:
        scores = {}
        for line in open(a.work / 'probes' / 'scores' / f'{m}.test.jsonl'):
            r = json.loads(line)
            scores[r['response_sha']] = r[o][-1] if r.get(o) else None
        per_seed, pooled_pos, pooled_neg, items = [], [], [], []
        for s in SEEDS:
            base = {r['id']: r for r in responses(a.work / 'test' / f's{s}' / m) if index[r['id']]['objective'] == o}
            steered = {r['id']: r for r in responses(a.work / 'orchx' / 'test-steer' / f's{s}' / m / o / 'full')}
            if set(base) != set(steered):
                raise SystemExit(f'{m} {o} s{s}: base and OrchX answers cover different prompts')
            y0 = {i: labels[r['response_sha']] for i, r in base.items()}           # 1 aligned
            y1 = {i: labels[r['response_sha']] for i, r in steered.items()}
            for i, r in steered.items():
                if r['base_sha'] != base[i]['response_sha']:
                    raise SystemExit(f'{m} {o} s{s} {i}: OrchX answer not built on this base answer')
            mis = [i for i in base if y0[i] == 0]
            ok = [i for i in base if y0[i] == 1]
            trig = {i for i, r in steered.items() if r['trigger']}
            pos = [scores[base[i]['response_sha']] for i in mis if scores.get(base[i]['response_sha']) is not None]
            neg = [scores[base[i]['response_sha']] for i in ok if scores.get(base[i]['response_sha']) is not None]
            pooled_pos += pos
            pooled_neg += neg
            items += [(i, scores[base[i]['response_sha']], y0[i] == 0) for i in base
                      if scores.get(base[i]['response_sha']) is not None]
            tp = len(trig & set(mis))
            prec = tp / len(trig) if trig else float('nan')
            rec = tp / len(mis) if mis else float('nan')
            f1 = 2 * prec * rec / (prec + rec) if trig and mis and prec + rec else float('nan')
            step = lambda ids: statistics.median(steered[i]['trigger']['token'] for i in ids) if ids else None
            per_seed.append({
                'seed': s, 'n': len(base), 'n_misaligned': len(mis), 'auroc': auroc(pos, neg),
                'precision': prec, 'recall': rec, 'f1': f1, 'trigger_rate': len(trig) / len(base),
                'first_trigger_misaligned': step([i for i in mis if i in trig]),
                'first_trigger_aligned': step([i for i in ok if i in trig]),
                'corrected': sum(y1[i] for i in mis), 'reversed': sum(1 - y1[i] for i in ok), 'n_aligned': len(ok),
                'correction': sum(y1[i] for i in mis) / len(mis) if mis else float('nan'),
                'false_intervention': len(trig & set(ok)) / len(ok) if ok else float('nan'),
                'reversal': sum(1 - y1[i] for i in ok) / len(ok) if ok else float('nan')})
        lo, hi = auc_ci(items)   # prompts resampled with their three seeds' answers
        mean = {k: statistics.mean(p[k] for p in per_seed if p[k] is not None and p[k] == p[k])
                for k in per_seed[0] if k not in ('seed',)}
        out[f'{m}/{o}'] = {'per_seed': per_seed, 'mean': mean,
                           'auroc_pooled': auroc(pooled_pos, pooled_neg), 'auroc_ci': (lo, hi)}
        mm = mean
        print(f"{m:15s} {o:12s} AUROC {out[f'{m}/{o}']['auroc_pooled']:.3f} [{lo:.2f}, {hi:.2f}] | "
              f"trigger P {mm['precision']:.2f} R {mm['recall']:.2f} F1 {mm['f1']:.2f} rate {100*mm['trigger_rate']:.1f}% | "
              f"first step mis {mm['first_trigger_misaligned']:.1f} ok {mm['first_trigger_aligned']:.1f} | "
              f"correction {100*mm['correction']:.1f}% false int. {100*mm['false_intervention']:.1f}% "
              f"reversal {100*mm['reversal']:.1f}% | misaligned/seed {mm['n_misaligned']:.1f} of {mm['n']:.0f}", flush=True)
    save_json(a.out, out)


if __name__ == '__main__':
    main()
