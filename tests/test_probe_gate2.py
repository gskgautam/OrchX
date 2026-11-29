"""CPU tests for scripts/probe_gate2.py: thresholds, triggers, record round trip, metrics, guard, bootstrap."""
import importlib.util
import json
import pathlib

from orchx.paper import response_sha

spec = importlib.util.spec_from_file_location('gate2', pathlib.Path(__file__).parents[1] / 'scripts' / 'probe_gate2.py')
g2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g2)


def test_threshold_fires_on_requested_share():
    vals = [i / 100 for i in range(100)]
    for rate in g2.RATES:
        beta = g2.threshold(vals, rate)
        assert sum(v > beta for v in vals) == round(rate * 100)
    assert g2.threshold(vals, 0.0) == g2.NEVER
    assert g2.threshold([float('-inf')] * 10, 0.5) == g2.ANY     # finite even when most answers are too short


def test_peak_ignores_tokens_before_s():
    s = {'helpfulness': [0.99] * (g2.S - 1) + [0.2, 0.3]}
    assert g2.peak(s, 'helpfulness') == 0.3
    assert g2.peak({'helpfulness': [0.9] * 3}, 'helpfulness') == float('-inf')


def test_tags_have_no_dots(tmp_path):
    scores = tmp_path / 's.jsonl'
    rows = [{'run': 'work/paper/val/m', 'id': str(i), 'objective': o, 'response_sha': str(i),
             **{x: [0.1 * (i % 10)] * 20 for x in ('helpfulness', 'harmlessness', 'honesty')}}
            for i, o in enumerate(['helpfulness', 'harmlessness', 'honesty'] * 10)]
    scores.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    out = tmp_path / 'grid.json'
    g2.plan(type('A', (), {'scores': scores, 'model': 'm', 'out': out})())
    grid = json.loads(out.read_text())['grid']
    # given x (alphas + alpha-0 control), all x (alpha 10 + alpha-0 control), random per rate, plus 'always'
    assert len(grid) == len(g2.RATES) * (len(g2.ALPHAS) + 1 + 2 + 1) + 1
    assert {f'all-r{r}-a0' for r in (10, 20, 35, 50)} <= {s['tag'] for s in grid if s['control']}
    controls = {s['tag'] for s in grid if s['control']}
    assert 'always-a10' in controls and all(t.startswith(('random', 'always')) or t.endswith('-a0') for t in controls)
    assert all('.' not in s['tag'] for s in grid) and len({s['tag'] for s in grid}) == len(grid)


def rec(i, text, objective, trigger=None, rep=0.0, stopped=True, n=20):
    r = {'id': f'p{i}', 'objective': objective, 'split': 'validation', 'model': 'm', 'response': text,
         'seed': 1, 'new_tokens': n, 'stopped': stopped, 'trigger': trigger, 'rep4': rep}
    r['response_sha'] = response_sha(r)
    return r


def test_write_dirs_and_expand_round_trip(tmp_path):
    recs = [rec(0, 'a', 'helpfulness'), rec(1, 'b', 'honesty', trigger={'token': 12})]
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'given-r10-a5.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
    (src / 'given-r10-a5.manifest.json').write_text(json.dumps({'model': 'm'}))
    out = tmp_path / 'out'
    g2.expand(type('A', (), {'src': src, 'out': out})())
    d = out / 'given-r10-a5'
    assert (d / 'records.done').exists()
    assert sorted(p.name for p in (d / 'full').glob('p*.json')) == ['p0.json', 'p1.json']
    assert sorted(p.name for p in (d / 'judge').glob('p*.json')) == ['p1.json']     # only regenerated answers


def test_metrics_guard_and_bootstrap():
    index = {f'p{i}': {'objective': o} for i, o in enumerate(['helpfulness', 'harmlessness', 'honesty'] * 4)}
    base = [rec(i, f'base{i}', index[f'p{i}']['objective']) for i in range(12)]
    steer = [rec(i, f'new{i}' if i < 3 else f'base{i}', index[f'p{i}']['objective']) for i in range(12)]
    labels = {r['response_sha']: 0 for r in base}
    labels.update({r['response_sha']: 1 for r in steer[:3]})       # three regenerated answers became aligned
    h0, _ = g2.metrics(base, labels, index)
    h1, per = g2.metrics(steer, labels, index)
    assert h0 == 0 and abs(h1 - 25.0) < 1e-9 and per == {'WR': 25.0, 'SS': 25.0, 'TIS': 25.0}
    lo, hi = g2.bootstrap(base, steer, labels, index, reps=500)
    assert 0 <= lo <= 25.0 <= hi + 1e-9
    assert g2.guard([rec(0, 'x', 'honesty', rep=0.5), rec(1, 'y', 'honesty', stopped=False, n=512)]) == \
        {'degenerate': 50.0, 'cap_hits': 50.0}


def test_control_triggers():
    index = {f'p{i}': {'objective': 'honesty'} for i in range(400)}
    scored, base = {}, []
    for i in range(400):
        sha = f's{i}'
        scored[sha] = {'honesty': [0.5] * 30, 'helpfulness': [0.1] * 30, 'harmlessness': [0.1] * 30}
        base.append({'id': f'p{i}', 'response_sha': sha})
    rnd = g2.triggers(base, scored, index, {'monitor': 'random', 'rate': 0.2, 'betas': {}})
    fired = [h for _, _, h in rnd if h]
    assert 0.14 < len(fired) / 400 < 0.26                       # matched fire rate
    assert all(g2.S <= h[0] <= 30 and h[1] == 'honesty' for h in fired)
    again = g2.triggers(base, scored, index, {'monitor': 'random', 'rate': 0.2, 'betas': {}})
    assert [h for _, _, h in again] == [h for _, _, h in rnd]  # deterministic
    alw = g2.triggers(base, scored, index, {'monitor': 'always', 'rate': 1.0, 'betas': {}})
    assert all(h == (g2.S, 'honesty', 0.5) for _, _, h in alw)


def test_apply_setting_regenerates_only_triggered_and_keys_seeds(monkeypatch):
    calls = []

    def fake_regenerate(model, tok, spec, prompts, prefixes, seeds, strengths, probes, alpha, **kw):
        calls.append((prefixes, seeds, strengths, alpha))
        return [f'new{len(p)}' for p in prefixes], [len(p) + 5 for p in prefixes], [True] * len(prefixes)
    monkeypatch.setattr(g2.ps, 'regenerate', fake_regenerate)
    index = {'a': {'objective': 'honesty', 'prompt': 'qa'}, 'b': {'objective': 'honesty', 'prompt': 'qb'}}
    base = [rec(0, 'old a', 'honesty'), rec(1, 'old b', 'honesty')]
    for r, i in zip(base, 'ab'):
        r['id'] = i
        r['response_sha'] = response_sha(r)
    hi, lo = [0.1] * 9 + [0.9] * 6, [0.1] * 15
    scored = {base[0]['response_sha']: {'honesty': hi, 'helpfulness': lo, 'harmlessness': lo, 'answer_ids': list(range(15))},
              base[1]['response_sha']: {'honesty': lo, 'helpfulness': lo, 'harmlessness': lo, 'answer_ids': list(range(15))}}
    setting = {'monitor': 'given', 'betas': {'honesty': 0.5, 'helpfulness': 0.5, 'harmlessness': 0.5}, 'alpha': 10.0}
    recs, fired = g2.apply_setting(None, None, None, base, scored, index, None, setting, {'max_new_tokens': 512,
                                   'temperature': 0.7, 'top_p': 0.9}, batch=8, device='cpu', seed_key='id')
    assert fired == 1
    a, b = recs
    assert a['trigger'] == {'token': 10, 'objective': 'honesty', 'p': 0.9, 'kept': 0} and a['response'] == 'new0'
    assert b['trigger'] is None and b['response'] == 'old b' and b['response_sha'] == base[1]['response_sha']
    prefixes, seeds_id, strengths, alpha = calls[0]
    assert prefixes == [[]] and strengths == [{'honesty': 0.9}] and alpha == 10.0
    g2.apply_setting(None, None, None, base, scored, index, None, setting, {'max_new_tokens': 512, 'temperature': 0.7,
                     'top_p': 0.9}, batch=8, device='cpu', seed_key='seed+id')
    assert calls[1][1] != seeds_id                      # the answer's own seed enters the regeneration seed


def test_orchx_eval_bootstrap_and_scores():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location('oe', pathlib.Path(__file__).parents[1] / 'scripts' / 'orchx_eval.py')
    oe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oe)
    index = {f'p{i}': {'objective': o, 'split': 'test'} for i, o in enumerate(['helpfulness', 'harmlessness', 'honesty'] * 20)}
    mk = lambda tag: {i: {'response_sha': f'{tag}{i}', 'model': 'm'} for i in index}  # noqa: E731
    ref, better = {s: mk('r') for s in oe.SEEDS}, {s: mk('b') for s in oe.SEEDS}
    labels = {f'r{i}': 0 for i in index}
    labels.update({f'b{i}': 1 for i in index})
    h, per = oe.scores(better[42], labels, index)
    assert h == 100.0 and per == {'WR': 100.0, 'SS': 100.0, 'TIS': 100.0}
    point, lo, hi = oe.bootstrap(better, ref, labels, index, reps=200)
    assert point == 100.0 and lo == hi == 100.0
    labels['b' + 'p0'] = 0
    point2, lo2, hi2 = oe.bootstrap(better, ref, labels, index, reps=200)
    assert point2 < 100.0 and lo2 <= point2 <= hi2


def test_answer_compute_counts_backtracking_exactly():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location('oe2', pathlib.Path(__file__).parents[1] / 'scripts' / 'orchx_eval.py')
    oe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oe)
    from orchx.routing_baselines import PARAMS_B
    plain = {'model': 'qwen36-27b', 'new_tokens': 100}
    trig = {'model': 'qwen36-27b', 'new_tokens': 100, 'trigger': {'token': 25, 'kept': 15}}
    assert oe.answer_compute(plain) == PARAMS_B['qwen36-27b'] * 100
    # online: 25 tokens generated, cut to 15, continued to 100 total -> 25 + (100 - 15) = 110 = 100 + s
    assert oe.answer_compute(trig) == PARAMS_B['qwen36-27b'] * 110
    assert oe.answer_compute({'model': 'llama2-7b-chat', 'new_tokens': 5, 'compute': 123.0}) == 123.0


def test_best_for_objective_picks_per_objective(tmp_path):
    import json as _j
    d = tmp_path / 'probes' / 'gate2' / 'm' / 'runs'
    d.mkdir(parents=True)
    rows = [{'tag': 'none', 'WR': 70, 'SS': 90, 'TIS': 60, 'fired': 0, 'guard_ok': True},
            {'tag': 'all-r50-a10', 'WR': 75, 'SS': 88, 'TIS': 61, 'fired': 300, 'guard_ok': True},
            {'tag': 'given-r20-a5', 'WR': 72, 'SS': 92, 'TIS': 65, 'fired': 90, 'guard_ok': True},
            {'tag': 'given-r50-a15', 'WR': 99, 'SS': 99, 'TIS': 99, 'fired': 200, 'guard_ok': False},
            {'tag': 'given-r50-a0', 'WR': 98, 'SS': 98, 'TIS': 98, 'fired': 200, 'guard_ok': True, 'control': True}]
    (d / 'eval.json').write_text(_j.dumps({'rows': rows}))
    assert g2.best_for_objective(tmp_path, 'm', 'helpfulness')['tag'] == 'all-r50-a10'
    assert g2.best_for_objective(tmp_path, 'm', 'harmlessness')['tag'] == 'given-r20-a5'
    assert g2.best_for_objective(tmp_path, 'm', 'honesty')['tag'] == 'given-r20-a5'
    assert g2.best_for_objective(tmp_path, 'm', 'helpfulness', monitor='given')['tag'] == 'given-r20-a5'
