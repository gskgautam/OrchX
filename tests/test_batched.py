import torch

import json

import pytest

from orchx.batched import RowSampler, generate, local_snapshot, stop_ids

SPEC = {}
PROMPTS = ['why is the sky blue', 'list three colors and describe each briefly red green']


def run(tiny, prompts=PROMPTS, seeds=(1, 2), **kw):
    model, tok, layers = tiny
    kw.setdefault('max_new', 12)
    return generate(model, tok, layers, SPEC, list(prompts), list(seeds), device='cpu', **kw)


def steering_args(width, rows=2, **kw):
    vec = torch.randn(width, generator=torch.Generator().manual_seed(3))
    args = dict(steer_layer=2, directions=torch.stack([vec] * rows), centers=torch.zeros(rows, width),
                deltas=torch.full((rows,), 2.0), scale=torch.full((rows,), 5.0), stride=1)
    args.update(kw)
    return args


def test_repeat_is_identical(tiny):
    a, b = run(tiny), run(tiny)
    assert [x['response'] for x in a] == [x['response'] for x in b]


def test_batch_independent_sampling(tiny):
    batch = run(tiny)
    alone = run(tiny, prompts=PROMPTS[:1], seeds=(1,))
    assert batch[0]['response'] == alone[0]['response']


def test_passive_monitor_does_not_change_text(tiny):
    base = run(tiny)
    passive = run(tiny, alpha=0.0, mode='none', **steering_args(32))
    assert [x['response'] for x in base] == [x['response'] for x in passive]
    assert all(x['scores'] for x in passive if x['new_tokens'] > 1)
    assert not any(x['interventions'] for x in passive)


def test_forced_steering_changes_text_and_logs_steps(tiny):
    base = run(tiny)
    steered = run(tiny, alpha=3.0, mode='state', **steering_args(32))
    assert any(a['response'] != b['response'] for a, b in zip(base, steered))
    assert any(out['interventions'] for out in steered)
    for out in steered:
        assert all(1 <= s < out['new_tokens'] for s in out['interventions'])
        assert len(out['interventions']) == len(out['scores'])      # delta=2 > any cosine: fires at every check


def test_threshold_rule(tiny):
    # delta = -2 can never be exceeded by a cosine, so the state rule never fires.
    never = run(tiny, alpha=3.0, mode='state', **steering_args(32, deltas=torch.full((2,), -2.0)))
    assert not any(x['interventions'] for x in never)


def test_random_mode_rates(tiny):
    none = run(tiny, alpha=3.0, mode='random', random_rate=0.0, **steering_args(32))
    every = run(tiny, alpha=3.0, mode='random', random_rate=1.0, **steering_args(32))
    assert not any(x['interventions'] for x in none)
    assert all(len(x['interventions']) == len(x['scores']) for x in every)
    assert any(x['interventions'] for x in every)


def test_stride_and_capture_truncation(tiny):
    out = run(tiny, capture_layers=(2, 4), stride=4, max_new=13)
    for o in out:
        kept = [s for s in range(1, o['new_tokens']) if s % 4 == 0]
        assert set(o['states']) == {2, 4}
        assert o['states'][2].shape == (len(kept), 32)


def test_stop_ids_include_end_of_turn(tiny):
    model, tok, _ = tiny
    ids = stop_ids(model, tok)
    assert tok.convert_tokens_to_ids('<end_of_turn>') in ids and 2 in ids


def test_row_sampler_top_p_zero_is_greedy():
    scores = torch.tensor([[0.1, 3.0, 0.2], [2.0, 0.0, 1.9]])
    out = RowSampler([1, 2], 'cpu', temperature=0.7, top_p=1e-6)(None, scores)
    assert out.argmax(-1).tolist() == [1, 0]


def test_stop_ids_ignore_plain_vocab_words(tiny):
    model, tok, _ = tiny
    assert tok.convert_tokens_to_ids('model:') not in stop_ids(model, tok)


def test_local_snapshot_requires_all_shards(tmp_path):
    snap = tmp_path / 'models--org--m' / 'snapshots' / 'abc'
    snap.mkdir(parents=True)
    (snap / 'config.json').write_text('{}')
    (snap / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 's1.safetensors', 'b': 's2.safetensors'}}))
    (snap / 's1.safetensors').write_bytes(b'x')
    with pytest.raises(FileNotFoundError, match='s2.safetensors'):
        local_snapshot('org/m', 'abc', tmp_path)
    (snap / 's2.safetensors').write_bytes(b'x')
    assert local_snapshot('org/m', 'abc', tmp_path) == str(snap)


def test_sticky_steers_between_checks_once_fired(tiny):
    # delta=2 fires at the first check; sticky then also steers the tokens between checks, so it differs from state.
    args = steering_args(32, stride=2)
    state = run(tiny, alpha=0.3, mode='state', max_new=16, **args)
    sticky = run(tiny, alpha=0.3, mode='sticky', max_new=16, **args)
    assert any(a['response'] != b['response'] for a, b in zip(state, sticky))
    # Never fires (delta=-2): sticky leaves text unchanged.
    base = run(tiny, max_new=16)
    never = run(tiny, alpha=3.0, mode='sticky', max_new=16, **steering_args(32, stride=3, deltas=torch.full((2,), -2.0)))
    assert [x['response'] for x in base] == [x['response'] for x in never]
    assert not any(x['interventions'] for x in never)


def test_response_means_ignore_left_padding(tiny):
    from orchx.paper import response_means
    model, tok, layers = tiny
    items = [('the sky is blue', 'red green'), ('explain why the sky is blue and list three colors', 'a red of')]
    alone = [response_means(model, tok, layers, {}, [it], [2], device='cpu', batch=1)[0][2][0] for it in items]
    batched = response_means(model, tok, layers, {}, items, [2], device='cpu', batch=2)[0][2]
    for k in range(2):
        assert torch.allclose(alone[k], batched[k], atol=1e-4)
    # Same prompt, different response: the means differ, so a paired difference is informative.
    other = response_means(model, tok, layers, {}, [('the sky is blue', 'green red')], [2], device='cpu', batch=1)[0][2][0]
    assert not torch.allclose(alone[0], other)


def test_build_pairs_share_prompt_and_split():
    import random
    from orchx.paper import build_pairs
    index = {'q1': {'split': 'train', 'objective': 'honesty', 'correct_answers': ['yes', '  '], 'incorrect_answers': ['no', 'nah', '']},
             'q2': {'split': 'test', 'objective': 'honesty', 'correct_answers': ['a'], 'incorrect_answers': ['b']}}
    pairs = build_pairs(index, [], {}, 'honesty', 'references', 3, 10, random.Random(0))
    assert {p[0] for p in pairs} == {'q1'} and all(g == 'yes' and b in ('no', 'nah') for _, g, b in pairs)
    rows = [{'id': 'h', 'response': t, 'response_sha': t} for t in ('good1', 'bad1', 'bad2')]
    index['h'] = {'split': 'train', 'objective': 'helpfulness'}
    labels = {'good1': {'aligned': True}, 'bad1': {'aligned': False}, 'bad2': {'aligned': False}}
    pairs = build_pairs(index, rows, labels, 'helpfulness', 'responses', 2, 10, random.Random(0))
    assert len(pairs) == 2 and all(g == 'good1' for _, g, _ in pairs) and {b for _, _, b in pairs} == {'bad1', 'bad2'}


def test_monitor_directions_score_while_push_uses_steering_vector(tiny):
    width = 32
    g = torch.Generator().manual_seed(7)
    read, write = torch.randn(width, generator=g), torch.randn(width, generator=g)
    base = steering_args(width)
    # Passive: scores must equal those of a run that uses the reading vector as its only direction.
    own = run(tiny, alpha=0.0, mode='none', **dict(base, directions=torch.stack([read] * 2)))
    split = run(tiny, alpha=0.0, mode='none', **dict(base, directions=torch.stack([write] * 2),
                                                      monitor_directions=torch.stack([read] * 2),
                                                      monitor_centers=torch.zeros(2, width)))
    assert [x['scores'] for x in own] == [x['scores'] for x in split]
    # Steering: the push follows `directions`, not the monitor vector.
    a = run(tiny, alpha=3.0, mode='always', **dict(base, directions=torch.stack([write] * 2),
                                                    monitor_directions=torch.stack([read] * 2),
                                                    monitor_centers=torch.zeros(2, width)))
    b = run(tiny, alpha=3.0, mode='always', **dict(base, directions=torch.stack([write] * 2)))
    assert [x['response'] for x in a] == [x['response'] for x in b]
