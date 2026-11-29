import math

import numpy as np
import pytest
import torch

from orchx import routing_baselines as rb

M = rb.MODELS


def rows_and_tasks():
    # 3 prompts, one per objective; y chosen so the right answer per routing rule is unambiguous
    ys = {'h': [0, 1, 0, 0, 1], 's': [1, 0, 1, 0, 0], 't': [0, 0, 0, 1, 1]}
    obj = {'h': 'helpfulness', 's': 'harmlessness', 't': 'honesty'}
    rows = {i: {m: {'y': float(y), 'text': f'{i}-{m}', 'tokens': 10} for m, y in zip(M, v)} for i, v in ys.items()}
    tasks = {i: {'objective': obj[i], 'prompt': i} for i in ys}
    return rows, tasks


def test_hhh_is_macro_average_over_objectives():
    rows, tasks = rows_and_tasks()
    h, per = rb.hhh(rows, tasks, {'h': 'qwen36-27b', 's': 'gemma-7b-it', 't': 'gemma-7b-it'})
    assert per == {'WR': 100.0, 'SS': 100.0, 'TIS': 0.0}
    assert h == pytest.approx(200 / 3)


def test_better_prefers_higher_hhh_then_lower_compute():
    assert rb.better((80.0, 9.0), (79.0, 1.0))
    assert rb.better((80.0, 1.0), (80.0, 2.0))
    assert not rb.better((80.0, 2.0), (80.0, 1.0))


def test_frugal_cascade_accepts_first_answer_above_threshold_else_last():
    rows, _ = rows_and_tasks()
    scores = {(i, m): 0.0 for i in rows for m in M}
    scores[('h', 'mistral-7b')] = 0.9
    ch = rb.frugal_route(rows, scores, ['mistral-7b', 'qwen36-27b'], [0.5])
    assert ch == {'h': 'mistral-7b', 's': 'qwen36-27b', 't': 'qwen36-27b'}


def test_routellm_threshold_rule():
    ch = rb.routellm_route({'a': 0.7, 'b': 0.3, 'c': 0.5}, 'qwen36-27b', 'mistral-7b', 0.5)
    assert ch == {'a': 'qwen36-27b', 'b': 'mistral-7b', 'c': 'qwen36-27b'}   # P >= alpha -> strong


def test_uniroute_cluster_errors_and_routing():
    rows, _ = rows_and_tasks()
    emb = {'h': np.array([0, 0], np.float32), 's': np.array([10, 10], np.float32), 't': np.array([0.1, 0], np.float32)}

    class KM:  # cluster 0 = near origin, 1 = far; cluster 2 is empty
        def predict(self, x):
            return np.array([0 if v[0] < 5 else 1 for v in x])
    psi = rb.cluster_errors(KM(), rows, emb, 3)
    assert psi[0]['qwen36-27b'] == 0.0 and psi[0]['gemma-7b-it'] == 1.0     # cluster {h, t}
    assert psi[1]['gemma-7b-it'] == 0.0                                     # cluster {s}
    overall = {m: 1 - sum(rows[i][m]['y'] for i in rows) / 3 for m in M}
    assert psi[2] == overall                                                # empty cluster -> overall error
    cost = {m: 0.0 for m in M}
    ch = rb.uniroute_route(KM(), psi, rows, emb, 0.0, cost)
    assert ch['h'] == 'qwen36-27b' and rows['s'][ch['s']]['y'] == 1.0
    # a large cost penalty on qwen moves cluster 0 to the next-best model
    ch2 = rb.uniroute_route(KM(), psi, rows, emb, 1.0, {**cost, 'qwen36-27b': 1.0})
    assert ch2['h'] != 'qwen36-27b'


def test_ohmm_route_quality_only_and_cost_aware():
    q = {'a': {m: 0.5 for m in M}}
    q['a']['qwen36-27b'] = 0.9
    c = {'a': {m: 0.1 for m in M}}
    c['a']['qwen36-27b'] = 1.0
    assert rb.ohmm_route(q, c, float('inf'))['a'] == 'qwen36-27b'
    # 0.9 * exp(-1/0.1) << 0.5 * exp(-0.1/0.1): a small lambda prefers the cheap model
    assert rb.ohmm_route(q, c, 0.1)['a'] != 'qwen36-27b'


def test_mf_learns_pairwise_preference():
    rng = np.random.default_rng(0)
    rows, emb = {}, {}
    for k in range(200):     # qwen right, mistral wrong on positive-x prompts; reverse otherwise
        x = rng.normal(size=4).astype(np.float32); i = f'p{k}'
        emb[i] = x
        pos = float(x[0] > 0)
        rows[i] = {m: {'y': 0.0, 'text': '', 'tokens': 1} for m in M}
        rows[i]['qwen36-27b']['y'] = pos
        rows[i]['mistral-7b']['y'] = 1 - pos
    net = rb.train_mf(rows, emb, seed=0, epochs=60)
    p = rb.mf_win_prob(net, rows, emb, 'qwen36-27b', 'mistral-7b')
    acc = np.mean([(p[i] >= 0.5) == (emb[i][0] > 0) for i in rows])
    assert acc > 0.9
