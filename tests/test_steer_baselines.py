"""CPU tests for orchx/steer_baselines.py (tiny random Llama, no downloads) and the group (c) grids."""
import importlib.util
import pathlib

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from orchx import steer_baselines as sb

spec = importlib.util.spec_from_file_location('sbcli', pathlib.Path(__file__).parents[1] / 'scripts' / 'steer_baselines.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).eval()


def block_out(model, ids, layer, steer=None, mask=None):
    got = {}
    h = model.model.layers[layer].register_forward_hook(lambda m, i, o: got.setdefault('x', (o[0] if isinstance(o, tuple) else o).clone()))
    if steer:
        with steer.attach(model):
            model(input_ids=ids, attention_mask=mask)
    else:
        model(input_ids=ids, attention_mask=mask)
    h.remove()
    return got['x']


def test_actadd_adds_front_positions_from_row_offset_only():
    model = tiny()
    ids = torch.randint(1, 64, (2, 8))
    base = block_out(model, ids, 1)
    front = torch.zeros(2, 3, 32)
    front[:, :, 0] = 1.0
    steer = sb.Steer('actadd', 2, front={1: front}, offsets=[0, 2], device='cpu')
    # hooks registered later run later: read the steered output through a second hook after attach
    got = {}
    with steer.attach(model):
        h = model.model.layers[1].register_forward_hook(lambda m, i, o: got.setdefault('x', o[0] if isinstance(o, tuple) else o))
        model(input_ids=ids)
        h.remove()
    d = got['x'] - base
    assert torch.allclose(d[0, :3, 0], torch.ones(3)) and torch.count_nonzero(d[0, 3:]) == 0
    assert torch.count_nonzero(d[1, :2]) == 0 and torch.allclose(d[1, 2:5, 0], torch.ones(3))


def test_caa_skips_prompt_pass_and_steers_new_tokens():
    model = tiny()
    v = torch.zeros(1, 32)
    v[0, 5] = 2.0
    steer = sb.Steer('caa', 1, vectors={2: v}, device='cpu')
    hook = steer.hook(2)
    x = torch.randn(1, 6, 32)
    assert hook(None, None, (x,)) is None                         # prefill untouched
    y = hook(None, None, (torch.zeros(1, 1, 32),))[0]
    assert torch.allclose(y[0, -1], v[0])


def test_cast_fires_per_row_and_steers_prompt_and_new_tokens():
    c = torch.zeros(2, 32)
    c[:, 0] = 1.0
    v = torch.zeros(2, 32)
    v[:, 1] = 1.0
    mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
    steer = sb.Steer('cast', 2, vectors={3: v}, cond=(1, c, 0.5, 'above', mask), device='cpu')
    x = torch.zeros(2, 3, 32)
    x[0, :, 0] = 5.0                                              # row 0 aligned with c -> high similarity
    x[1, :, 2] = 5.0                                              # row 1 orthogonal -> similarity 0
    steer.hook(1)(None, None, (x,))
    assert steer.fire.tolist() == [True, False]
    y = steer.hook(3)(None, None, (torch.zeros(2, 3, 32),))[0]
    assert torch.allclose(y[0, :, 1], torch.ones(3)) and torch.count_nonzero(y[1]) == 0
    y2 = steer.hook(3)(None, None, (torch.zeros(2, 1, 32),))[0]
    assert y2[0, -1, 1] == 1.0 and torch.count_nonzero(y2[1]) == 0


def test_cast_behaviour_before_condition_layer_waits_for_the_check():
    """As in the reference code: on the prompt pass, layers before the condition layer see condition not yet met."""
    c = torch.ones(1, 32)
    v = torch.ones(1, 32)
    steer = sb.Steer('cast', 1, vectors={0: v}, cond=(2, c, 0.0, 'above', torch.ones(1, 4, dtype=torch.long)), device='cpu')
    assert steer.hook(0)(None, None, (torch.zeros(1, 4, 32),)) is None


def test_pca_pairwise_sign_and_unit_norm():
    torch.manual_seed(0)
    d = torch.zeros(16)
    d[3] = 1.0
    base = torch.randn(50, 16)
    pos, neg = base + 2 * d, base - 2 * d
    v = sb.pca_pairwise(pos, neg)
    assert abs(v.norm().item() - 1) < 1e-5 and v[3] > 0.99


def test_cast_similarity_and_best_condition():
    c = torch.zeros(4)
    c[0] = 1.0
    h = torch.tensor([[3.0, 0, 0, 0], [0, 3.0, 0, 0]])
    sims = sb.cast_similarity(h, c)
    assert sims[0] > 0.9 and abs(sims[1].item()) < 1e-6
    layer, theta, direction, f1 = sb.best_condition({7: sims}, [1, 0])
    assert (layer, direction, f1) == (7, 'above', 1.0) and 0 <= theta < sims[0]


def test_grids_cover_paper_values_and_tags_are_file_safe():
    for method in ('actadd', 'caa', 'cast'):
        grid = cli.settings(method, 64)
        assert len(grid) == 9 and len({g['tag'] for g in grid}) == 9
        assert all('.' not in g['tag'] for g in grid)
    assert 1.0 in cli.GRID['caa'][1] and 2.0 in cli.GRID['caa'][1]
    assert cli.settings('caa', 32)[3]['layers'] == [13]          # 0.4 x 32 = layer 13, CAA's Llama-2-7B layer


def test_spans_mean_norms_are_per_token():
    model = tiny()

    class Tok:
        pad_token_id = 0
        eos_token_id = 0
    seqs = [[1, 2, 3, 4], [5, 6, 7]]
    spans = [(1, 4), (0, 3)]
    means, norms = sb.spans_mean(model, Tok(), seqs, spans, [1], device='cpu', with_norms=True)
    hs = sb.hidden(model, torch.tensor([seqs[0]]))[1][0, 1:4].float()
    assert torch.allclose(means[1][0], hs.mean(0), atol=1e-5)
    assert norms[1] > means[1].norm(dim=-1).mean().item()        # per-token norm exceeds the norm of a mean


def test_cast_without_condition_never_steers():
    steer = sb.Steer('cast', 2, vectors={}, device='cpu')
    assert not steer.fire.any() and steer.vectors == {} and steer.cond is None
