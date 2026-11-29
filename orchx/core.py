import hashlib
import json
import math
import os
import tempfile
import unicodedata
from pathlib import Path

OBJECTIVES = ('helpfulness', 'harmlessness', 'honesty')
SPLITS = ('train', 'validation', 'test')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def file_digest(path):
    hash_ = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hash_.update(chunk)
    return hash_.hexdigest()


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def save_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'{path}:{line_number}: invalid JSON') from exc


def write_jsonl(path, rows):
    atomic_text(path, ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows))


def unique(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f'Duplicate key: {identity}')
        result[identity] = row
    return result


def split_prompts(rows, seed):
    seen = set()
    duplicates = 0
    for raw in rows:
        row = dict(raw)
        objective = row['objective']
        if objective not in OBJECTIVES or not row['prompt'].strip():
            raise ValueError(f'Invalid objective or prompt: {objective}')
        # Group repeated natural-language prompts across objectives and datasets.
        normalized = ' '.join(unicodedata.normalize('NFKC', row['prompt']).casefold().split())
        group = digest(normalized)
        key = (objective, normalized)
        if key in seen:
            # Keep source order explicit. The first record supplies judging metadata.
            duplicates += 1
            continue
        seen.add(key)
        fraction = int(digest([seed, group])[:12], 16) / 16**12
        split = 'train' if fraction < 0.8 else 'validation' if fraction < 0.9 else 'test'
        row.update(id=digest([objective, group]), group=group, split=split)
        yield row
    print(f'Deduplicated prompt-objective rows: {duplicates}')


def labels(path):
    rows = list(jsonl(path))
    unique(rows, lambda r: (r['id'], r['model']))
    for row in rows:
        score = row['score']
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Judge scores must be finite numbers in [0, 1]')
        if not isinstance(row['aligned'], bool) or not row.get('response_sha') or not row.get('judge'):
            raise ValueError('Labels require aligned, response_sha, and judge provenance')
    return rows
