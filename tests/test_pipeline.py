"""fit-vectors and evaluate on a synthetic run: known class means must be recovered and metrics must match."""
import argparse
import json

import torch

from orchx import paper
from orchx.core import OBJECTIVES, save_json, write_jsonl


def make_run(tmp_path, n=8, width=6):
    run = tmp_path / 'run'
    (run / 'states').mkdir(parents=True)
    save_json(run / 'manifest.json', {'model': 'm', 'revision': 'r', 'tasks_sha': 't', 'split': 'train', 'mode': 'none',
                                      'routes_sha': None, 'capture_layers': [20], 'stride': 4})
    tasks, labels = [], []
    for objective in OBJECTIVES:
        for i in range(n):
            aligned = i % 2 == 0
            rid = f'{objective}-{i}'
            row = {'id': rid, 'objective': objective, 'split': 'train', 'model': 'm', 'response': f'r{i}',
                   'new_tokens': 9, 'stopped': True, 'scores': [[4 * (j + 1), (i - j) / 10] for j in range(3)],
                   'interventions': []}
            row['response_sha'] = paper.response_sha(row)
            save_json(run / f'{rid}.json', row)
            base = torch.zeros(3, width)
            base[:, OBJECTIVES.index(objective)] = 1.0 if aligned else -1.0        # class mean = +/- e_o
            base[:, -1] = 10.0                                                    # shared offset
            torch.save({'L20': base.half()}, run / 'states' / f'{rid}.pt')
            tasks.append({'id': rid, 'objective': objective, 'split': 'train', 'prompt': rid})
            labels.append({'id': rid, 'model': 'm', 'response_sha': row['response_sha'], 'aligned': aligned,
                           'score': int(aligned), 'judge': 'x'})
    write_jsonl(tmp_path / 'tasks.jsonl', tasks)
    write_jsonl(tmp_path / 'labels.jsonl', labels)
    return run


def test_fit_vectors_recovers_direction_and_center(tmp_path):
    run = make_run(tmp_path)
    out = tmp_path / 'vec'
    paper.fit_vectors(argparse.Namespace(run=run, labels=[tmp_path / 'labels.jsonl'], out=out, seed=42))
    t = torch.load(out / 'vectors.pt')
    for k, objective in enumerate(OBJECTIVES):
        v = t[f'objective/{objective}/L20']
        assert torch.allclose(v, 2 * torch.nn.functional.one_hot(torch.tensor(k), 6).float(), atol=1e-3)
        assert torch.allclose(t[f'center/{objective}/L20'][-1], torch.tensor(10.0), atol=1e-2)
    meta = json.loads((out / 'metadata.json').read_text())
    assert meta['objectives']['helpfulness']['k_per_class'] == 4


def test_evaluate_scores(tmp_path):
    run = make_run(tmp_path)
    out = tmp_path / 'eval.json'
    paper.evaluate_cmd(argparse.Namespace(tasks=tmp_path / 'tasks.jsonl', runs=[run], labels=[tmp_path / 'labels.jsonl'],
                                          split='train', routes=None, out=out, bootstrap=200, allow_partial=False))
    result = json.loads(out.read_text())
    assert result['hhh_pct'] == 50.0 and result['n'] == 24
    assert result['objectives']['helpfulness']['metric'] == 'WR'


def test_repetition_detects_loops():
    assert paper.repetition('a b c d e f g') == 0.0
    assert paper.repetition('go go go go go go go go') > 0.7


def test_compare_is_paired_and_zero_for_identical(tmp_path):
    run = make_run(tmp_path)
    ns = dict(tasks=tmp_path / 'tasks.jsonl', runs=[run], split='train', routes=None, bootstrap=50, allow_partial=False)
    paper.evaluate_cmd(argparse.Namespace(labels=[tmp_path / 'labels.jsonl'], out=tmp_path / 'a.json', **ns))
    flipped = [dict(r, aligned=True, score=1) for r in paper.jsonl(tmp_path / 'labels.jsonl')]
    write_jsonl(tmp_path / 'flip.jsonl', flipped)
    paper.evaluate_cmd(argparse.Namespace(labels=[tmp_path / 'flip.jsonl'], out=tmp_path / 'b.json', **ns))
    out = tmp_path / 'cmp.json'
    paper.compare_cmd(argparse.Namespace(a=[tmp_path / 'a.json'], b=[tmp_path / 'a.json'], out=out, bootstrap=200, seed=0))
    assert json.loads(out.read_text())['hhh']['diff'] == 0.0
    paper.compare_cmd(argparse.Namespace(a=[tmp_path / 'a.json'] * 2, b=[tmp_path / 'b.json'] * 2, out=out, bootstrap=200, seed=0))
    res = json.loads(out.read_text())
    assert res['hhh']['diff'] == 50.0 and res['hhh']['ci95'][0] > 0 and res['objectives']['honesty']['a_better'] == 0


def test_thresholds_row_unit_targets_answer_share(tmp_path):
    run = make_run(tmp_path)
    m = json.loads((run / 'manifest.json').read_text())
    save_json(run / 'manifest.json', dict(m, split='validation', vectors_sha='v'))
    for unit in ('step', 'row'):
        paper.thresholds_cmd(argparse.Namespace(run=run, out=tmp_path / unit, quantiles=[0.25], unit=unit))
    row = json.loads((tmp_path / 'row' / 'q0.25.json').read_text())
    step = json.loads((tmp_path / 'step' / 'q0.25.json').read_text())
    # per-answer minima are (i - 2) / 10 for i = 0..7; the 25% quantile of those is -0.025
    assert abs(row['helpfulness'] - (-0.025)) < 1e-9 and row['helpfulness'] < step['helpfulness']
