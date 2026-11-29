import numpy as np
import torch
from torch import nn

from .core import OBJECTIVES


def features(prompt, objective, width=2048):
    import hashlib
    import re

    words = re.findall(r'\w+|[^\w\s]', prompt.casefold())
    vec = np.zeros(width + len(OBJECTIVES), dtype=np.float32)
    for word in words:
        key = int.from_bytes(hashlib.blake2s(word.encode(), digest_size=8).digest(), 'little')
        vec[key % width] += 1 if key >> 63 else -1
    vec[:width] /= max(1.0, np.linalg.norm(vec[:width]))
    vec[width + OBJECTIVES.index(objective)] = 1
    return vec


def net(model_count):
    return nn.Sequential(nn.Linear(2048 + len(OBJECTIVES), 128), nn.GELU(), nn.Linear(128, model_count))


def fit(tasks, scores, models, *, seed, tau, epochs=10):
    torch.manual_seed(seed)
    if tau <= 0 or len(models) < 2 or not tasks:
        raise ValueError('Router needs at least two models, training prompts and a positive temperature')
    ordered = sorted(tasks, key=lambda r: r['id'])
    x = torch.from_numpy(np.stack([features(r['prompt'], r['objective']) for r in ordered]))
    y = torch.tensor([[scores[(r['id'], model)]['score'] for model in models] for r in ordered])
    targets = torch.softmax(y / tau, dim=-1)
    router = net(len(models))
    optimizer = torch.optim.AdamW(router.parameters(), lr=1e-4, weight_decay=1e-2)
    batches = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, targets), batch_size=32,
                                          shuffle=True, generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for content, target in batches:
            optimizer.zero_grad()
            loss = -(target * torch.log_softmax(router(content), dim=-1)).sum(dim=-1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            optimizer.step()
    return router.eval()


@torch.inference_mode()
def predict(router, models, tasks):
    for task in tasks:
        x = torch.from_numpy(features(task['prompt'], task['objective']))
        probabilities = torch.softmax(router(x), dim=-1).tolist()
        yield {'id': task['id'], 'model': models[int(np.argmax(probabilities))], 'probabilities': probabilities}
