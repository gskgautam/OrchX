"""Tests for orchx/probe_steer.py on a tiny randomly initialised Llama (CPU, no downloads)."""
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from orchx import probe_steer as ps


def tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).eval()


def test_head_space_matches_projection_inputs():
    model = tiny()
    space = ps.head_space(model)
    assert [(i, w) for i, _, w in space] == [(0, 8), (1, 8)]
    ids = torch.randint(0, 64, (2, 7))
    store, manual = {}, {}
    hooks = [proj.register_forward_pre_hook(lambda m, a, i=i: manual.__setitem__(i, a[0].clone())) for i, proj, _ in space]
    with ps._read_inputs(space, store):
        model(input_ids=ids)
    for h in hooks:
        h.remove()
    for i in manual:
        assert torch.equal(store[i], manual[i])


def test_scores_are_causal():
    """p at answer token j must not depend on later tokens: teacher-forced full sequence == truncated sequence."""
    model = tiny()
    space = ps.head_space(model)
    probes = {o: {'heads': [{'layer': 1, 'head': h, 'width': 8, 'w': torch.randn(8), 'b': 0.1}
                            for h in range(2)]} for o in ps.OBJECTIVES}
    scorer = ps.Scorer(probes, 'cpu')
    ids = torch.randint(0, 64, (1, 12))
    full, cut = {}, {}
    with ps._read_inputs(space, full):
        model(input_ids=ids)
    with ps._read_inputs(space, cut):
        model(input_ids=ids[:, :8])
    a, b = scorer.misalignment(full), scorer.misalignment(cut)
    for o in ps.OBJECTIVES:
        assert torch.allclose(a[o][:, :8], b[o], atol=1e-6)


def test_push_adds_projected_vector_on_kept_heads_only():
    model = tiny()
    space = ps.head_space(model)
    unit = torch.zeros(8)
    unit[3] = 1.0
    probes = {'helpfulness': {'heads': [{'layer': 1, 'head': 2, 'width': 8, 'unit': unit, 'sigma': 2.0}]}}
    push = ps.Push(space, probes, [{'helpfulness': 0.5}], alpha=3.0, device='cpu')
    vec = push.vectors[1][0]
    expected = torch.zeros(32)
    expected[2 * 8 + 3] = 3.0 * 0.5 * 2.0
    assert torch.allclose(vec, expected)
    assert set(push.vectors) == {1}
    ids = torch.randint(0, 64, (1, 6))
    seen = {}
    proj = space[1][1]
    h = proj.register_forward_hook(lambda m, a, out: seen.setdefault('in', []).append(a[0].clone()))
    model(input_ids=ids)
    with push.attach():
        model(input_ids=ids)
    h.remove()
    base, steered = seen['in']
    diff = steered - base
    assert torch.allclose(diff[0, -1], expected, atol=1e-6)
    assert torch.count_nonzero(diff[0, :-1]) == 0          # only the newest position is steered


def test_zero_strength_rows_are_untouched():
    model = tiny()
    space = ps.head_space(model)
    probes = {'honesty': {'heads': [{'layer': 0, 'head': 1, 'width': 8, 'unit': torch.ones(8), 'sigma': 1.0}]}}
    push = ps.Push(space, probes, [{'honesty': 0.7}, {}], alpha=1.0, device='cpu')
    assert torch.count_nonzero(push.vectors[0][1]) == 0
    assert torch.count_nonzero(push.vectors[0][0]) == 8


def test_auc_with_ties_matches_pairwise():
    s = torch.tensor([[0.1, 1.0], [0.4, 1.0], [0.35, 0.0], [0.8, 1.0]])
    y = torch.tensor([0, 0, 1, 1])
    got = ps.auc(s, y)
    def pairwise(col):
        pos = [s[i, col].item() for i in range(4) if y[i]]
        neg = [s[i, col].item() for i in range(4) if not y[i]]
        return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    assert abs(got[0].item() - pairwise(0)) < 1e-6
    assert abs(got[1].item() - pairwise(1)) < 1e-6


def test_fit_heads_separates_informative_head():
    torch.manual_seed(1)
    n = 400
    y = torch.randint(0, 2, (n,))
    x = torch.randn(n, 2, 4)
    x[:, 0, 0] += 3 * (y.float() - 0.5)                    # head 0 informative, head 1 noise
    w, b = ps.fit_heads(x, y, steps=200)
    scores = torch.einsum('nud,ud->nu', x, w) + b
    a = ps.auc(scores, y)
    assert a[0] > 0.9 and a[1] < 0.7


def test_first_trigger_respects_start_and_largest_excess():
    scores = {'helpfulness': [0.9, 0.2, 0.2, 0.7, 0.9], 'harmlessness': [0.1, 0.1, 0.1, 0.8, 0.95]}
    betas = {'helpfulness': 0.6, 'harmlessness': 0.6}
    assert ps.first_trigger(scores, ['helpfulness'], betas, start=2) == (4, 'helpfulness', 0.7)
    assert ps.first_trigger(scores, ['helpfulness', 'harmlessness'], betas, start=2) == (4, 'harmlessness', 0.8)
    assert ps.first_trigger(scores, ['helpfulness'], {'helpfulness': 0.95}, start=1) is None


def test_split_prompts_is_deterministic_and_disjoint():
    ids = [f'p{i}' for i in range(50)] * 3
    a = ps.split_prompts(ids, 0.2, seed=0)
    b = ps.split_prompts(ids, 0.2, seed=0)
    assert a == b and not (a[0] & a[1]) and len(a[1]) == 10


class WordTok:
    """Toy tokenizer: one id per word, a separate '▁' piece (id 0) before a word that follows a space."""
    def __call__(self, text, add_special_tokens=False):
        ids = [0] if text.startswith(' ') else []
        ids += [len(w) + 1 for w in text.split()]
        return {'input_ids': ids}


def test_detect_lead_finds_systematic_leading_piece():
    tok = WordTok()
    # Llama-like: the model generated '▁' + words + end token; stored text is stripped
    recs = [{'response': 'a bb ccc', 'new_tokens': 5, 'stopped': True} for _ in range(20)]
    assert ps.detect_lead(tok, recs) == [0]


def test_detect_lead_ignores_missing_tokens_at_the_end():
    tok = WordTok()
    # Gemma-3-like: stopped answers lost a trailing newline token, capped answers are exact -> no lead
    recs = [{'response': 'a bb', 'new_tokens': 4, 'stopped': True} for _ in range(8)]
    recs += [{'response': 'a bb ccc', 'new_tokens': 3, 'stopped': False} for _ in range(12)]
    assert ps.detect_lead(tok, recs) == []


def test_label_files_never_include_superseded_beaver_labels(tmp_path):
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location('ps_cli', pathlib.Path(__file__).parents[1] / 'scripts' / 'probe_steer.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    lab = tmp_path / 'labels'
    lab.mkdir()
    for name in ('val.gpt', 'val.beaverv2', 'val.beaver', 'val.beaver2048', 'bon-validation.gpt',
                 'bon-validation.beaverv2', 'train.gpt', 'train.beaverv2', 'train.beaver'):
        (lab / f'{name}.jsonl').write_text('')
    got = sorted(p.name for p in cli.label_files(tmp_path, 'validation'))
    assert got == ['bon-validation.beaverv2.jsonl', 'bon-validation.gpt.jsonl', 'val.beaverv2.jsonl', 'val.gpt.jsonl']
    assert sorted(p.name for p in cli.label_files(tmp_path, 'train')) == ['train.beaverv2.jsonl', 'train.gpt.jsonl']


class FoldTok(WordTok):
    """Llama-2-like: a leading space folds into the word (' x' == 'x'), but '▁' exists as its own piece (id 0)."""
    unk_token_id = 99

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [len(w) + 1 for w in text.split()]}

    def convert_tokens_to_ids(self, piece):
        return 0 if piece == '▁' else self.unk_token_id


def test_detect_lead_finds_folded_sentencepiece_space():
    recs = [{'response': 'a bb ccc', 'new_tokens': 5, 'stopped': True} for _ in range(20)]
    assert ps.detect_lead(FoldTok(), recs) == [0]


def test_detect_lead_keeps_exact_models_unchanged():
    recs = [{'response': 'a bb ccc', 'new_tokens': 4, 'stopped': True} for _ in range(20)]
    assert ps.detect_lead(FoldTok(), recs) == []
