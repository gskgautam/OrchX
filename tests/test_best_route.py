import itertools

import pytest

from orchx import best_route as br


def cands(model, scores):
    return [{'sha': f'{model}-{k}', 'text': '', 'tokens': 10 * (k + 1)} for k in range(len(scores))]


def make(armo_small, proxy_small, armo_ref=0.5, armo_extra=0.0):
    rows = {m: cands(m, armo_small) for m in br.SMALL}
    rows[br.EXTRA] = cands(br.EXTRA, [0])
    rows[br.REF] = cands(br.REF, [0])
    armo, proxy = {f'{br.REF}-0': armo_ref, f'{br.EXTRA}-0': armo_extra}, {}
    for m in br.SMALL:
        for k, (a, p) in enumerate(zip(armo_small, proxy_small)):
            armo[f'{m}-{k}'], proxy[f'{m}-{k}'] = a, p
    return rows, armo, proxy


def test_option_targets_average_over_subsets_with_proxy_pick():
    # sample 4 is the only one beating the reference, and the proxy ranks it highest
    rows, armo, proxy = make([0, 0, 0, 0, 1], [0, 0.1, 0.2, 0.3, 0.9])
    t = br.option_targets(rows, armo, proxy)
    for n in range(1, 6):   # a subset hits iff it contains sample 4: C(4, n-1) / C(5, n) = n / 5
        assert t[('mistral-7b', n)] == pytest.approx(n / 5)
    assert t[(br.EXTRA, 1)] == 0.0


def test_option_targets_follow_proxy_not_ground_truth():
    # the proxy prefers a bad sample, so larger n does not help even though a good sample exists
    rows, armo, proxy = make([1, 0, 0, 0, 0], [0, 1, 1, 1, 1])
    t = br.option_targets(rows, armo, proxy)
    assert t[('mistral-7b', 1)] == pytest.approx(1 / 5)
    assert t[('mistral-7b', 5)] == 0.0


def test_route_cheapest_valid_else_reference():
    avg = {m: 100 for m in br.SMALL + (br.EXTRA, br.REF)}
    cost = br.est_cost(avg)
    probs = {o: 0.0 for o in br.OPTIONS}
    assert br.route(probs, cost, 0.5) == (br.REF, 1)
    probs[('gemma-7b-it', 2)] = probs[('llama2-7b-chat', 3)] = 0.9
    assert br.route(probs, cost, 0.5) == ('gemma-7b-it', 2)          # 8.5*2 < 6.7*3
    assert br.route(probs, cost, 0.95) == (br.REF, 1)


def test_answer_picks_proxy_best_of_first_n_and_counts_all_compute():
    rows, armo, proxy = make([0] * 5, [0.1, 0.5, 0.9, 0.2, 0.95])
    cand, k, comp = br.answer(rows, ('mistral-7b', 3), proxy)
    assert k == 2 and cand['sha'] == 'mistral-7b-2'
    assert comp == pytest.approx(7.2 * (10 + 20 + 30))
    assert br.answer(rows, (br.REF, 1), proxy)[1] == 0


def test_trainable_models_load_in_fp32():
    import torch
    from transformers import AutoTokenizer
    net = br.Router(br._snapshot(br.BACKBONE))
    assert all(p.dtype == torch.float32 for p in net.parameters())
    tok = AutoTokenizer.from_pretrained(br._snapshot(br.BACKBONE))
    assert net(**tok(['hello'], return_tensors='pt')).shape == (1, len(br.OPTIONS))
    proxy = br.ProxyRM(0, 'cpu')
    assert all(p.dtype == torch.float32 for p in proxy.net.parameters())
