"""Can a prompt-only router find the prompts where switching away from the routed model helps?

Per objective o with routed model m*(o): target s_i = 1 if m*(o)'s answer is misaligned and at least one other pool model's
answer is aligned (the only prompts where any per-prompt router can gain over routing by objective). Logistic regression
on the cached prompt embeddings (the routers' own features), C chosen by 5-fold CV on TRAIN, AUROC on TEST (each seed)
with a prompt-level bootstrap CI. Also reports the base rate of s and AUROC for predicting m*(o)'s own label.
   PYTHONPATH=. python3 scripts/winner_predictability.py --work work/paper
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score

from orchx import routing_baselines as rb
from orchx.routing_baselines import MODELS, OBJECTIVES, SEEDS


def auc_ci(y, p, reps=2000, seed=0):
    rng = random.Random(seed); n = len(y); xs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        yy = [y[k] for k in idx]
        if 0 < sum(yy) < n:
            xs.append(roc_auc_score(yy, [p[k] for k in idx]))
    xs.sort()
    return roc_auc_score(y, p), xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    a = ap.parse_args()
    data, tasks = rb.load(a.work)
    emb = rb.embeddings(a.work)
    train = data['train'][42]
    best = {o: max(MODELS, key=lambda m: sum(train[i][m]['y'] for i in train if tasks[i]['objective'] == o)) for o in OBJECTIVES}
    out = {'routed': best, 'objectives': {}}
    for o in OBJECTIVES:
        m = best[o]
        tr = [i for i in train if tasks[i]['objective'] == o]

        def targets(rows, ids):
            sw = [int(rows[i][m]['y'] == 0 and any(rows[i][k]['y'] for k in MODELS if k != m)) for i in ids]
            own = [rows[i][m]['y'] for i in ids]
            return sw, own
        X = np.stack([emb[i] for i in tr])
        sw, own = targets(train, tr)
        res = {'train_n': len(tr), 'train_switch_rate': float(np.mean(sw))}
        clf_sw = LogisticRegressionCV(Cs=10, cv=5, scoring='roc_auc', max_iter=5000).fit(X, sw) if 0 < sum(sw) < len(sw) else None
        clf_own = LogisticRegressionCV(Cs=10, cv=5, scoring='roc_auc', max_iter=5000).fit(X, own) if 0 < sum(own) < len(own) else None
        for seed in SEEDS:
            t = data['test'][seed]
            te = [i for i in t if tasks[i]['objective'] == o]
            Xt = np.stack([emb[i] for i in te])
            s_t, own_t = targets(t, te)
            r = {'n': len(te), 'switch_rate': float(np.mean(s_t))}
            if clf_sw is not None and 0 < sum(s_t) < len(s_t):
                r['switch_auroc'] = auc_ci(s_t, clf_sw.predict_proba(Xt)[:, 1].tolist())
            if clf_own is not None and 0 < sum(own_t) < len(own_t):
                r['routed_label_auroc'] = auc_ci([1 - v for v in own_t], clf_own.predict_proba(Xt)[:, 0].tolist())
            res[seed] = r
            print(o, m, seed, json.dumps(r), flush=True)
        out['objectives'][o] = res
    (a.work / 'baselines' / 'winner_predictability.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
