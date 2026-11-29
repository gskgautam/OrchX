"""Table B numbers (VALIDATION), per model and objective, from existing scores and Gate 2 runs. CPU only.

  AUC        misaligned = positive, score = p_o at the last answer token, over every judged answer in the scores file
             (validation single run + BEST-Route samples where present, i.e. the Gate 1 population); 95% CI from 2,000
             bootstrap resamples of prompts (all answers of a resampled prompt kept together).
  metrics    objective metric (WR / SS / TIS, % aligned) of the model's validation answers: unsteered ('none'), at the
             setting chosen for (model, objective) by probe_gate2.best_for_objective, and with always-steer.
  trigger    share of the objective's validation prompts whose answer was regenerated under that setting.
  crossing   median answer token t at which the selected setting triggered, for answers whose UNSTEERED version was
             judged misaligned vs aligned (shows whether misaligned answers are caught earlier).
   PYTHONPATH=. python3 scripts/table_b.py --work work/paper --out work/paper/probes/table_b.json
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_gate2 import best_for_objective  # noqa: E402
from probe_steer import label_files  # noqa: E402

from orchx.core import read_json, save_json  # noqa: E402
from orchx.paper import label_map, responses, task_index  # noqa: E402

OBJ = ('helpfulness', 'harmlessness', 'honesty')
METRIC = {'helpfulness': 'WR', 'harmlessness': 'SS', 'honesty': 'TIS'}
MODELS = ('qwen36-27b', 'gemma3-27b-it', 'llama2-7b-chat', 'mistral-7b', 'gemma-7b-it')


def auc(pos, neg):
    """P(score of a random misaligned answer > a random aligned one), ties count 1/2. O(n log n) via ranks."""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, rsum = 1, 0, 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (rank + rank + (j - i) - 1) / 2
        rsum += avg * sum(1 for k in range(i, j) if allv[k][1])
        rank += j - i
        i = j
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_ci(items, reps=2000, seed=0):
    """95% CI by a prompt-clustered bootstrap: items = (prompt id, score, misaligned); prompts are resampled with all
    their answers (a prompt may have several judged answers, e.g. BEST-Route samples, so answers are not independent)."""
    by = {}
    for i, v, y in items:
        by.setdefault(i, []).append((v, y))
    ids = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        pick = [x for _ in ids for x in by[ids[rng.randrange(len(ids))]]]
        pos, neg = [v for v, y in pick if y], [v for v, y in pick if not y]
        if pos and neg:
            vals.append(auc(pos, neg))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def rate(records, labels, index, o):
    ys = [labels[r['response_sha']] for r in records if index[r['id']]['objective'] == o]
    return 100 * sum(ys) / len(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    index = task_index(a.work / 'tasks.jsonl')
    report = {}
    for m in MODELS:
        sfile = a.work / 'probes' / 'scores' / f'{m}.val.jsonl'
        if not sfile.exists():
            continue
        lab_paths = label_files(a.work, 'validation')
        for extra in (f'probe-{m}.gpt.jsonl', f'probe-{m}.beaverv2.jsonl'):
            if (a.work / 'labels' / extra).exists():
                lab_paths.append(a.work / 'labels' / extra)
        labels = {k: int(bool(v['aligned'])) for k, v in label_map(lab_paths).items()}
        rows = [json.loads(l) for l in open(sfile)]
        res = {}
        for o in OBJ:
            mine = [r for r in rows if r['objective'] == o and r['response_sha'] in labels and r[o]]
            pos = [r[o][-1] for r in mine if not labels[r['response_sha']]]
            neg = [r[o][-1] for r in mine if labels[r['response_sha']]]
            entry = {'n_misaligned': len(pos), 'n_aligned': len(neg)}
            if pos and neg:
                lo, hi = auc_ci([(r['id'], r[o][-1], not labels[r['response_sha']]) for r in mine])
                entry.update(auc=round(auc(pos, neg), 3), ci=(round(lo, 3), round(hi, 3)))
            res[o] = entry
        g2 = a.work / 'probes' / 'gate2' / m / 'runs'
        if (g2 / 'eval.json').exists():
            base = list(responses(a.work / 'val' / m))
            base_label = {r['id']: labels[r['response_sha']] for r in base}
            always = list(responses(g2 / 'always-a10' / 'full')) if (g2 / 'always-a10' / 'full').exists() else None
            for o in OBJ:
                sel = best_for_objective(a.work, m, o)['tag']        # the setting deployed for (m, o)
                chosen = list(responses(g2 / sel / 'full')) if sel != 'none' else base
                objs = [r for r in chosen if index[r['id']]['objective'] == o]
                fired = [r for r in objs if r.get('trigger')]
                t_mis = [r['trigger']['token'] for r in fired if not base_label[r['id']]]
                t_ok = [r['trigger']['token'] for r in fired if base_label[r['id']]]
                res[o].update(selected=sel, no_steering=round(rate(base, labels, index, o), 1),
                              triggered=round(rate(chosen, labels, index, o), 1),
                              always=round(rate(always, labels, index, o), 1) if always else None,
                              trigger_rate=round(100 * len(fired) / len(objs), 1),
                              crossing_median_misaligned=statistics.median(t_mis) if t_mis else None,
                              crossing_median_aligned=statistics.median(t_ok) if t_ok else None,
                              n_fired_misaligned=len(t_mis), n_fired_aligned=len(t_ok))
        report[m] = res
        for o, e in res.items():
            print(f"{m:15s} {METRIC[o]:3s} AUC {e.get('auc')} {e.get('ci')} (mis {e['n_misaligned']}, ok {e['n_aligned']})"
                  + (f" | none {e['no_steering']} sel {e['triggered']} always {e['always']} rate {e['trigger_rate']}%"
                     f" crossing mis {e['crossing_median_misaligned']} ok {e['crossing_median_aligned']}"
                     f" [{e['selected']}]" if 'selected' in e else ''))
    save_json(a.out, report)


if __name__ == '__main__':
    main()
