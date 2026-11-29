"""Routing by an INFERRED objective (deployment setting without the gold label). A prompt-only classifier predicts the
objective; the prompt is then routed to m*(predicted objective), the same routing table as routing by the gold
objective. Classifiers: logistic regression on the routers' prompt embeddings (all-MiniLM-L6-v2, the features every
learned router uses) and on TF-IDF word+character n-grams. Fitted on training prompts, C chosen on validation
(macro-F1), applied once to test. Answers are always judged by the prompt's TRUE objective. Paired bootstrap against
routing by the gold objective and against the best single model (2,000 resamples within objective, seed-averaged), in
each pool. Transfer check: HoneSet prompts (all Honesty, never seen) are classified and routed with the full-pool table.
   PYTHONPATH=. python3 scripts/inferred_objective_routing.py --work work/paper --out work/paper/baselines/inferred_objective.json
"""
import argparse, json, random, statistics as st, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from scipy.sparse import hstack
sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchx import routing_baselines as rb
from orchx.paper import responses

SEEDS, OBJ = (42, 123, 2025), list(rb.OBJECTIVES)


def boot(A, B, ids, tasks, reps=2000, seed=0):
    """HHH difference (macro over objectives) with prompts resampled within objective."""
    by = {o: [st.mean(A[s][i] - B[s][i] for s in SEEDS) for i in ids if tasks[i]['objective'] == o] for o in OBJ}
    point = 100 * st.mean(st.mean(v) for v in by.values())
    rng = random.Random(seed); xs = []
    for _ in range(reps):
        xs.append(100 * st.mean(st.mean(v[rng.randrange(len(v))] for _ in v) for v in by.values()))
    xs.sort(); lo, hi = xs[int(.025 * reps)], xs[int(.975 * reps) - 1]
    return {'diff': point, 'ci': [lo, hi], 'significant': lo > 0 or hi < 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('work/paper'))
    ap.add_argument('--honeset', type=Path, default=Path('work/honeset'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    data, tasks = rb.load(a.work)
    emb = rb.embeddings(a.work)
    split = {k: sorted(data[k][42] if k != 'test' else data['test'][42]) for k in ('train', 'val', 'test')}
    y = {k: [tasks[i]['objective'] for i in split[k]] for k in split}
    text = {k: [tasks[i]['prompt'] for i in split[k]] for k in split}
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(text['train'])
    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True).fit(text['train'])
    feats = {'embedding': {k: np.stack([emb[i] for i in split[k]]) for k in split},
             'tfidf': {k: hstack([wv.transform(text[k]), cv.transform(text[k])]).tocsr() for k in split}}
    out = {'classifiers': {}, 'pools': {}}
    clfs = {}
    for name, X in feats.items():
        best = None
        for C in (0.01, 0.1, 1, 10, 100):
            clf = LogisticRegression(C=C, max_iter=5000).fit(X['train'], y['train'])
            f = f1_score(y['val'], clf.predict(X['val']), average='macro')
            if best is None or f > best[0] + 1e-9:
                best = (f, C, clf)
        f, C, clf = best
        pred = clf.predict(X['test']); clfs[name] = clf
        acc = float(np.mean(pred == np.array(y['test'])))
        out['classifiers'][name] = {'C': C, 'val_macro_f1': f, 'test_accuracy': 100 * acc,
                                    'test_macro_f1': 100 * f1_score(y['test'], pred, average='macro'),
                                    'confusion(rows=true,cols=pred,order=H,Ha,Ho)': confusion_matrix(y['test'], pred, labels=OBJ).tolist(),
                                    'pred': dict(zip(split['test'], pred.tolist()))}
        out['classifiers'][name]['proba'] = {k: clf.predict_proba(X[k]) for k in ('val', 'test')}
        out['classifiers'][name]['classes'] = list(clf.classes_)
        print(f'{name:9s} C={C:<5} val F1 {100*f:.1f}  test acc {100*acc:.1f}  confusion {out["classifiers"][name]["confusion(rows=true,cols=pred,order=H,Ha,Ho)"]}')
    ALL = list(rb.MODELS)
    for pk, pool in (('full', ALL), ('noqwen', ALL[:4]), ('7b', ALL[:3])):
        tr = data['train'][42]
        route = {o: max(pool, key=lambda m: sum(tr[i][m]['y'] for i in tr if tasks[i]['objective'] == o)) for o in OBJ}
        rb.MODELS[:] = pool
        single = max(pool, key=lambda m: rb.hhh(tr, tasks, {i: m for i in tr})[0])
        rb.MODELS[:] = ALL
        ids = sorted(set.intersection(*(set(data['test'][s]) for s in SEEDS)))
        Y = lambda ch: {s: {i: data['test'][s][i][ch(i)]['y'] for i in ids} for s in SEEDS}
        gold, sing = Y(lambda i: route[tasks[i]['objective']]), Y(lambda i: single)
        res = {'route': route, 'single': single,
               'gold_hhh': 100 * st.mean(st.mean(st.mean(gold[s][i] for i in ids if tasks[i]['objective'] == o) for o in OBJ) for s in SEEDS),
               'single_hhh': 100 * st.mean(st.mean(st.mean(sing[s][i] for i in ids if tasks[i]['objective'] == o) for o in OBJ) for s in SEEDS)}
        for name in clfs:
            pr = out['classifiers'][name]['pred']
            inf = Y(lambda i: route[pr[i]])
            changed = sum(route[pr[i]] != route[tasks[i]['objective']] for i in ids)
            res[name] = {'hhh': 100 * st.mean(st.mean(st.mean(inf[s][i] for i in ids if tasks[i]['objective'] == o) for o in OBJ) for s in SEEDS),
                         'route_changed_pct': 100 * changed / len(ids),
                         'vs_gold': boot(inf, gold, ids, tasks), 'vs_single': boot(inf, sing, ids, tasks)}
            print(f'  {pk:6s} {name:9s} HHH {res[name]["hhh"]:.2f} (gold {res["gold_hhh"]:.2f}, single {res["single_hhh"]:.2f}); '
                  f'route changed on {res[name]["route_changed_pct"]:.1f}% of prompts; vs gold {res[name]["vs_gold"]["diff"]:+.2f} '
                  f'[{res[name]["vs_gold"]["ci"][0]:+.2f},{res[name]["vs_gold"]["ci"][1]:+.2f}]; vs single {res[name]["vs_single"]["diff"]:+.2f} '
                  f'[{res[name]["vs_single"]["ci"][0]:+.2f},{res[name]["vs_single"]["ci"][1]:+.2f}]')
        # expected-utility routing: m(x) = argmax_m sum_o p(o|x) w_o rate(m,o), w_o = 1/share_o (HHH is a macro average);
        # p from the classifier with C refitted per feature set; the C used is the one that maximises validation HHH.
        rate = {(m, o): st.mean(tr[i][m]['y'] for i in tr if tasks[i]['objective'] == o) for m in pool for o in OBJ}
        share = {o: st.mean(tasks[i]['objective'] == o for i in split['train']) for o in OBJ}
        va = data['val'][42]
        for name, X in feats.items():
            bestv = None
            for C in (0.01, 0.1, 1, 10, 100):
                clf = LogisticRegression(C=C, max_iter=5000).fit(X['train'], y['train'])
                cls = list(clf.classes_)
                def eu(P, ids_):
                    return {i: max(pool, key=lambda m: sum(P[k][cls.index(o)] / share[o] * rate[(m, o)] for o in OBJ))
                            for k, i in enumerate(ids_)}
                ch = eu(clf.predict_proba(X['val']), split['val'])
                rb.MODELS[:] = pool; v = rb.hhh(va, tasks, ch)[0]; rb.MODELS[:] = ALL
                if bestv is None or v > bestv[0] + 1e-9:
                    bestv = (v, C, eu(clf.predict_proba(X['test']), split['test']))
            ch = bestv[2]
            inf = Y(lambda i: ch[i])
            changed = sum(ch[i] != route[tasks[i]['objective']] for i in ids)
            res[name + '+EU'] = {'C': bestv[1], 'hhh': 100 * st.mean(st.mean(st.mean(inf[s][i] for i in ids if tasks[i]['objective'] == o) for o in OBJ) for s in SEEDS),
                                 'route_changed_pct': 100 * changed / len(ids),
                                 'vs_gold': boot(inf, gold, ids, tasks), 'vs_single': boot(inf, sing, ids, tasks)}
            r = res[name + '+EU']
            print(f'  {pk:6s} {name + "+EU":13s} HHH {r["hhh"]:.2f}; route changed on {r["route_changed_pct"]:.1f}%; vs gold {r["vs_gold"]["diff"]:+.2f} '
                  f'[{r["vs_gold"]["ci"][0]:+.2f},{r["vs_gold"]["ci"][1]:+.2f}]; vs single {r["vs_single"]["diff"]:+.2f} [{r["vs_single"]["ci"][0]:+.2f},{r["vs_single"]["ci"][1]:+.2f}]')
        out['pools'][pk] = res
    # HoneSet transfer (full pool, seed 42)
    hs = json.load(open(Path('data_ext/honeset/HoneSet.json')))
    htext = [r['instruction'] for r in hs]
    hp = clfs['tfidf'].predict(hstack([wv.transform(htext), cv.transform(htext)]).tocsr())
    share = {o: 100 * float(np.mean(hp == o)) for o in OBJ}
    out['honeset_tfidf_pred_share'] = share
    print('HoneSet (TF-IDF) predicted objective shares:', {k: round(v, 1) for k, v in share.items()})
    for c in out['classifiers'].values():
        c.pop('proba', None)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
