"""Prompt features shared by the OrchX router and every routing baseline.

Features = L2-normalised mean-pooled all-MiniLM-L6-v2 embedding of the prompt, concatenated with an objective
one-hot (omitted for the "w/o objective conditioning" ablation). Embeddings are cached per task file.
"""
from pathlib import Path

import numpy as np

from .core import OBJECTIVES, digest, file_digest


def _encoder(repo, revision, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .batched import local_snapshot

    path = local_snapshot(repo, revision)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def encode(texts, batch=128):
        out = []
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=256, return_tensors='pt').to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
    return encode


def embeddings(tasks_path, index, protocol, cache_dir, device='cpu'):
    """Return {task_id: embedding} for every task, computing and caching once per task file."""
    router = protocol['router']
    cache = Path(cache_dir) / f"emb-{file_digest(tasks_path)[:16]}-{digest([router['embedding_repo'], router['embedding_revision']])[:8]}.npz"
    if cache.exists():
        data = np.load(cache)
        return dict(zip(data['ids'].tolist(), data['emb']))
    ids = sorted(index)
    emb = _encoder(router['embedding_repo'], router['embedding_revision'], device)([index[i]['prompt'] for i in ids])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=np.array(ids), emb=emb)
    return dict(zip(ids, emb))


def matrix(ids, index, emb, objective=True):
    x = np.stack([emb[i] for i in ids])
    if not objective:
        return x
    onehot = np.zeros((len(ids), len(OBJECTIVES)), dtype=np.float32)
    for row, i in enumerate(ids):
        onehot[row, OBJECTIVES.index(index[i]['objective'])] = 1
    return np.concatenate([x, onehot], axis=1)
