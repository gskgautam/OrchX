import os
from pathlib import Path

from .core import digest, file_digest, read_json


def checkpoint(spec):
    raw = os.environ.get(spec['path_env'])
    if not raw:
        raise ValueError(f"Set {spec['path_env']} to an immutable local Transformers snapshot")
    path = Path(raw).expanduser().resolve(strict=True)
    cfg = path / 'config.json'
    if not cfg.is_file():
        raise ValueError(f'Transformers config.json is missing: {path}')
    indexes = sorted(path.glob('*.index.json'))
    required = {n for index in indexes for n in read_json(index).get('weight_map', {}).values()}
    weights = sorted(path / name for name in required) if required else sorted(path.glob('*.safetensors'))
    if not weights:
        weights = sorted(path.glob('pytorch_model*.bin'))
    if not weights or any(not f.is_file() or not f.stat().st_size for f in weights):
        raise ValueError(f'Incomplete weight files in {path}')
    files = sorted(set(weights) | {f for f in path.iterdir() if f.is_file() and f.suffix in {'.json', '.model', '.jinja', '.txt'}})
    signatures = []
    for f in files:
        # Hugging Face cache blob names are content addresses. Standalone files are hashed.
        real = f.resolve()
        identity = real.name if real.parent.name == 'blobs' else file_digest(f)
        signatures.append((f.name, f.stat().st_size, identity))
    return path, digest(signatures)


def ollama_checkpoint(tag):
    model, variant = tag.split(':', 1)
    root = Path(os.environ.get('ORCHX_OLLAMA_MODELS', '~/.ollama/models')).expanduser()
    manifest = read_json(root / 'manifests/registry.ollama.ai/library' / model / variant)
    blobs = []
    for entry in [manifest['config'], *manifest['layers']]:
        path = root / 'blobs' / entry['digest'].replace(':', '-', 1)
        if not path.is_file() or path.stat().st_size != entry['size']:
            raise ValueError(f'Missing or incomplete blob: {entry["digest"]}')
        blobs.append((entry, path))
    return {'tag': tag, 'bytes': sum(e['size'] for e, _ in blobs),
            'model_blob': str(next(p for e, p in blobs if e['mediaType'].endswith('.model'))),
            'manifest_sha': digest(manifest)}


def load_model(spec, path, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dtype = torch.bfloat16 if device.startswith('cuda') else torch.float32
    args = {'torch_dtype': dtype, 'local_files_only': True, 'trust_remote_code': False,
            'device_map': {'': device}, 'attn_implementation': 'eager'}
    if spec['quantization'] == 'nf4':
        if not device.startswith('cuda'):
            raise ValueError('NF4 requires a CUDA device in this configuration')
        args['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                        bnb_4bit_compute_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(path, **args).eval()
    candidates = (('model', 'language_model', 'layers'), ('model', 'layers'), ('language_model', 'model', 'layers'))
    for names in candidates:
        decoder = model
        for name in names:
            decoder = getattr(decoder, name, None)
        if decoder is not None:
            break
    else:
        raise ValueError(f'Cannot locate decoder blocks for {type(model).__name__}')
    index = spec['layer'] - 1
    if not 0 <= index < len(decoder):
        raise ValueError(f'Layer {spec["layer"]} is unavailable in {len(decoder)} blocks')
    return model, tokenizer, decoder[index]
