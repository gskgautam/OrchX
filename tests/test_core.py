from orchx.core import split_prompts


def rows():
    for i in range(300):
        yield {'objective': 'helpfulness', 'prompt': f'Prompt number {i}'}
    yield {'objective': 'helpfulness', 'prompt': 'prompt   NUMBER 3'}      # duplicate after normalisation
    yield {'objective': 'harmlessness', 'prompt': 'Prompt number 3'}       # same group, other objective


def test_split_is_deterministic_and_grouped():
    a, b = list(split_prompts(rows(), 42)), list(split_prompts(rows(), 42))
    assert [r['split'] for r in a] == [r['split'] for r in b]
    assert len(a) == 301                                                   # one duplicate dropped
    by_group = {}
    for r in a:
        by_group.setdefault(r['group'], set()).add(r['split'])
    assert all(len(s) == 1 for s in by_group.values())                     # a prompt group never straddles splits
    share = sum(r['split'] == 'train' for r in a) / len(a)
    assert 0.7 < share < 0.9
