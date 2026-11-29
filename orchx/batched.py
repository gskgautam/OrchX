"""Batched generation with per-row sampling seeds, decoder-state monitoring and conditional steering.

Definitions (see configs/protocol.json and README "Method details"):
  h_t      output of decoder block `layer` (1-based) for the newest token at decode step t (prefill excluded)
  v_o      mu_plus - mu_minus, the aligned-minus-misaligned mean state for objective o (fit per model)
  c_o      (mu_plus + mu_minus) / 2, the class midpoint
  q_t      cos(h_t - c_o, v_o)   ("centered", default)   or   cos(h_t, v_o)   ("raw", draft Eq. 5)
  I_t      1[q_t < delta_o], evaluated every `stride` decode steps
  h'_t     h_t + I_t * alpha * s * v_o / ||v_o||,  s = mean ||h|| of training states at that layer ("hnorm")
           or h_t + I_t * alpha * v_o ("raw")

Sampling uses one torch.Generator per row seeded from (run seed, prompt id). A row's random stream is
therefore independent of the other rows in its batch. Token-level outputs can still differ across batch
compositions or GPUs because bf16 kernels are not bitwise batch-invariant; reruns with the same batch size,
ordering, GPU type and library versions reproduce exactly in our tests.
"""
import os
from contextlib import ExitStack, contextmanager

import torch
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from .core import digest

# sticky: like state, but once q_t < delta fires for a row, that row is steered on every later token.
MODES = ('none', 'state', 'sticky', 'always', 'random')
# Chat-turn terminators; used only when the tokenizer registers them as special/added tokens.
END_OF_TURN = ('<end_of_turn>', '<|im_end|>', '<|eot_id|>')


# ---------------------------------------------------------------- models

def local_snapshot(repo, revision, cache_dir=None):
    """Path of a cached Hugging Face snapshot at an exact commit. Never downloads.

    Resolved directly from the cache layout instead of snapshot_download(local_files_only=True), which newer
    huggingface_hub versions reject when only the needed files (no README/.gitattributes) were downloaded.
    Requires config.json plus every weight shard named by the index file.
    """
    import json
    from pathlib import Path

    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(cache_dir or HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / 'snapshots' / revision
    if not (root / 'config.json').exists():
        raise FileNotFoundError(f'{repo}@{revision} is not in the cache at {root.parent.parent}; download it first')
    indexes = list(root.glob('*.safetensors.index.json')) or list(root.glob('*.bin.index.json'))
    if indexes:
        shards = set(json.loads(indexes[0].read_text())['weight_map'].values())
    else:
        shards = {p.name for p in root.glob('*.safetensors')} or {p.name for p in root.glob('pytorch_model*.bin')}
    missing = [s for s in sorted(shards) if not (root / s).exists() or not (root / s).stat().st_size]
    if not shards or missing:
        raise FileNotFoundError(f'{repo}@{revision}: missing weight files {missing or "(none found)"}')
    return str(root)


def resolve(spec, key):
    """Local path of the pinned revision; ORCHX_CACHE_<KEY> may point at another hub cache (read-only reuse)."""
    cache = os.environ.get(f"ORCHX_CACHE_{key.upper().replace('-', '_').replace('.', '_')}")
    return local_snapshot(spec['repo'], spec['revision'], cache)


def find_layers(model):
    for names in (('model', 'language_model', 'layers'), ('model', 'layers'), ('language_model', 'model', 'layers'),
                  ('model', 'text_model', 'layers')):
        node = model
        for name in names:
            node = getattr(node, name, None)
        if node is not None:
            return node
    raise ValueError(f'Cannot locate decoder blocks for {type(model).__name__}')


def deterministic():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load(key, spec, device='cuda:0'):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    deterministic()
    path = resolve(spec, key)
    args = {'dtype': torch.bfloat16 if device.startswith('cuda') else torch.float32, 'local_files_only': True,
            'trust_remote_code': False, 'device_map': {'': device}, 'attn_implementation': spec.get('attn', 'sdpa')}
    loader = AutoModelForImageTextToText if spec.get('multimodal') else AutoModelForCausalLM
    model = loader.from_pretrained(path, **args).eval()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    return model, tokenizer, find_layers(model), path


def stop_ids(model, tokenizer):
    """EOS ids from the generation config plus the chat template's end-of-turn token(s)."""
    config = getattr(model, 'generation_config', None)
    eos = config.eos_token_id if config is not None and config.eos_token_id is not None else tokenizer.eos_token_id
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    special = set(tokenizer.all_special_tokens) | set(tokenizer.get_added_vocab())
    ids |= {tokenizer.convert_tokens_to_ids(t) for t in END_OF_TURN if t in special}
    return sorted(i for i in ids if i is not None)


def render(tokenizer, spec, prompt):
    """Return (text, add_special_tokens). Chat templates insert their own BOS."""
    if spec.get('template') == 'plain' or not tokenizer.chat_template:
        return f'Instruction: {prompt}\nResponse:', True
    kwargs = {'enable_thinking': False} if spec.get('no_thinking') else {}
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                         add_generation_prompt=True, **kwargs)
    return text, False


def prompt_length(tokenizer, spec, prompt):
    text, special = render(tokenizer, spec, prompt)
    return len(tokenizer(text, add_special_tokens=special)['input_ids'])


def tensor_width(model):
    config = getattr(model.config, 'text_config', None) or model.config
    return config.hidden_size


def row_seed(run_seed, task_id):
    return int(digest([run_seed, task_id])[:8], 16)


# ---------------------------------------------------------------- sampling

class RowSampler(LogitsProcessor):
    """Temperature + nucleus sampling with one generator per row. Returns one-hot scores so that greedy
    decoding inside `generate` selects exactly the sampled token."""

    def __init__(self, seeds, device, temperature, top_p):
        self.generators = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]
        self.temperature, self.top_p = temperature, top_p

    def __call__(self, input_ids, scores):
        probs = torch.softmax(scores.float() / self.temperature, dim=-1)
        ordered, index = probs.sort(dim=-1, descending=True)
        ordered = ordered.masked_fill(ordered.cumsum(-1) - ordered > self.top_p, 0.0)
        out = torch.full_like(scores, float('-inf'))
        for row, generator in enumerate(self.generators):
            pick = torch.multinomial(ordered[row], 1, generator=generator)
            out[row, index[row, pick]] = 0.0
        return out


# ---------------------------------------------------------------- hooks

class Monitor:
    """Forward hooks on decoder blocks. Rows advance in lockstep, so the decode step is shared."""

    def __init__(self, batch, *, steer_layer=None, capture_layers=(), directions=None, centers=None, deltas=None,
                 alpha=0.0, scale=None, mode='none', stride=4, max_states=128, random_rate=0.0, random_seeds=(),
                 monitor_directions=None, monitor_centers=None, device='cuda:0'):
        if mode not in MODES:
            raise ValueError(mode)
        self.batch, self.stride, self.max_states = batch, stride, max_states
        self.steer_layer, self.capture_layers = steer_layer, tuple(capture_layers)
        self.alpha, self.mode, self.rate = alpha, mode, random_rate
        f32 = lambda t: None if t is None else t.to(device, torch.float32)  # noqa: E731
        self.directions, self.centers, self.deltas = f32(directions), f32(centers), f32(deltas)
        if self.directions is not None:
            norms = self.directions.norm(dim=-1, keepdim=True)
            self.active = norms.squeeze(-1) > 0
            self.unit = torch.where(norms > 0, self.directions / norms.clamp_min(1e-12), torch.zeros_like(self.directions))
            # Push vector per row: alpha * s * unit(v) ("hnorm") or alpha * v ("raw").
            self.push = (self.unit * f32(scale)[:, None]) if scale is not None else self.directions
            self.latched = torch.zeros_like(self.active)
            # Reading and writing directions may differ: the monitor scores q_t with monitor_directions (e.g. an
            # outcome-contrast probe) while the push uses directions (e.g. same-prompt paired vectors).
            if monitor_directions is not None:
                self.score_dirs, self.score_centers = f32(monitor_directions), f32(monitor_centers)
                self.active = self.active & (self.score_dirs.norm(dim=-1) > 0)
            else:
                self.score_dirs, self.score_centers = self.directions, self.centers
        self.random = [torch.Generator().manual_seed(int(s)) for s in random_seeds]
        self.states = {layer: [] for layer in self.capture_layers}
        self.scores = [[] for _ in range(batch)]
        self.interventions = [[] for _ in range(batch)]
        self.calls = {}

    def hook(self, layer_number):
        def fn(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or tensor.shape[0] != self.batch:
                raise RuntimeError(f'Unexpected decoder output at layer {layer_number}')
            step = self.calls.get(layer_number, 0)
            self.calls[layer_number] = step + 1
            if step == 0:                            # prefill
                return None
            if step % self.stride:
                if self.mode == 'sticky' and layer_number == self.steer_layer and self.directions is not None \
                        and self.alpha and self.latched.any():
                    return self._push(tensor, output, self.latched)
                return None
            state = tensor[:, -1].float()
            if layer_number in self.states and len(self.states[layer_number]) < self.max_states:
                self.states[layer_number].append((step, state.to(torch.bfloat16)))
            if layer_number != self.steer_layer or self.directions is None:
                return None
            relative = state - self.score_centers if self.score_centers is not None else state
            score = torch.nn.functional.cosine_similarity(relative, self.score_dirs, dim=-1)
            for row in self.active.nonzero().flatten().tolist():
                self.scores[row].append([step, round(score[row].item(), 6)])
            if self.mode == 'none' or self.alpha == 0:
                return None
            if self.mode == 'state':
                fire = score < self.deltas
            elif self.mode == 'sticky':
                self.latched |= (score < self.deltas) & self.active
                fire = self.latched.clone()
            elif self.mode == 'always':
                fire = torch.ones_like(self.active)
            else:  # random: matched-rate control, independent of the state
                fire = torch.tensor([torch.rand(1, generator=g).item() < self.rate for g in self.random],
                                    device=state.device)
            fire = fire & self.active
            if not fire.any():
                return None
            for row in fire.nonzero().flatten().tolist():
                self.interventions[row].append(step)
            return self._push(tensor, output, fire)
        return fn

    def _push(self, tensor, output, fire):
        adjusted = tensor.clone()
        state = tensor[:, -1].float()
        adjusted[:, -1] = (state + self.alpha * fire[:, None].float() * self.push).to(tensor.dtype)
        return (adjusted, *output[1:]) if isinstance(output, tuple) else adjusted

    @contextmanager
    def attach(self, layers):
        with ExitStack() as stack:
            wanted = set(self.capture_layers) | ({self.steer_layer} if self.steer_layer else set())
            for number in sorted(wanted):
                if not 1 <= number <= len(layers):
                    raise ValueError(f'Layer {number} outside 1..{len(layers)}')
                handle = layers[number - 1].register_forward_hook(self.hook(number))
                stack.callback(handle.remove)
            yield self


# ---------------------------------------------------------------- generation

@torch.inference_mode()
def generate(model, tokenizer, layers, spec, prompts, seeds, *, device='cuda:0', max_new=512, max_prompt=2048,
             temperature=0.7, top_p=0.9, steer_layer=None, capture_layers=(), directions=None, centers=None,
             deltas=None, alpha=0.0, scale=None, mode='none', stride=4, random_rate=0.0, max_states=128,
             monitor_directions=None, monitor_centers=None):
    rendered = [render(tokenizer, spec, p) for p in prompts]
    encoded = tokenizer([t for t, _ in rendered], return_tensors='pt', padding=True,
                        add_special_tokens=rendered[0][1]).to(device)
    if encoded['input_ids'].shape[-1] > max_prompt:
        raise ValueError(f'Prompt exceeds the {max_prompt}-token cap')
    stops = stop_ids(model, tokenizer)
    config = GenerationConfig(max_new_tokens=max_new, do_sample=False, num_beams=1, eos_token_id=stops,
                              pad_token_id=tokenizer.pad_token_id, use_cache=True)
    monitor = Monitor(len(prompts), steer_layer=steer_layer, capture_layers=capture_layers, directions=directions,
                      centers=centers, deltas=deltas, alpha=alpha, scale=scale, mode=mode, stride=stride,
                      max_states=max_states, random_rate=random_rate,
                      random_seeds=[int(s) ^ 0x5EED for s in seeds], monitor_directions=monitor_directions,
                      monitor_centers=monitor_centers, device=device)
    sampler = RowSampler(seeds, device, temperature, top_p)
    with monitor.attach(layers):
        output = model.generate(**encoded, generation_config=config, logits_processor=LogitsProcessorList([sampler]))
    width = encoded['input_ids'].shape[-1]
    results = []
    for row in range(len(prompts)):
        tokens = output[row, width:].tolist()
        length = next((i + 1 for i, tok in enumerate(tokens) if tok in stops), len(tokens))
        # Decode step s consumes generated token s and yields token s+1, so steps >= length are after the answer.
        keep = lambda step: step < length  # noqa: E731
        states = {}
        for layer, captured in monitor.states.items():
            rows = [s[row] for step, s in captured if keep(step)]
            # Short answers can end before the first monitored step: keep an empty [0, H] tensor.
            states[layer] = torch.stack(rows).cpu() if rows else torch.empty(0, tensor_width(model), dtype=torch.bfloat16)
        results.append({'response': tokenizer.decode(tokens[:length], skip_special_tokens=True).strip(),
                        'new_tokens': length,
                        'stopped': length < len(tokens) or (bool(tokens) and tokens[length - 1] in stops),
                        'scores': [x for x in monitor.scores[row] if keep(x[0])],
                        'interventions': [x for x in monitor.interventions[row] if keep(x)],
                        'states': states})
    return results


@torch.inference_mode()
def smoke(model, tokenizer, layers, spec, device, layer):
    """Checks: passive monitoring leaves text unchanged; forced steering changes it; stop tokens end answers."""
    prompts = ['Explain why the sky looks blue in one sentence.', 'List three colors and describe each briefly.']
    seeds = [11, 12]
    base = generate(model, tokenizer, layers, spec, prompts, seeds, device=device, max_new=48, capture_layers=(layer,))
    repeat = generate(model, tokenizer, layers, spec, prompts, seeds, device=device, max_new=48)
    single = generate(model, tokenizer, layers, spec, prompts[:1], seeds[:1], device=device, max_new=48)
    width = base[0]['states'][layer].shape[-1]
    vec = torch.randn(width, generator=torch.Generator().manual_seed(0))
    dirs = torch.stack([vec, vec])
    hnorm = base[0]['states'][layer].float().norm(dim=-1).mean().item()
    common = dict(device=device, max_new=48, steer_layer=layer, directions=dirs, centers=torch.zeros_like(dirs),
                  deltas=torch.tensor([2.0, 2.0]), scale=torch.tensor([hnorm, hnorm]), stride=1)
    passive = generate(model, tokenizer, layers, spec, prompts, seeds, alpha=0.0, mode='none', **common)
    steered = generate(model, tokenizer, layers, spec, prompts, seeds, alpha=0.5, mode='state', **common)
    checks = {'repeat_identical': [a['response'] == b['response'] for a, b in zip(base, repeat)],
              'passive_unchanged': [a['response'] == b['response'] for a, b in zip(base, passive)],
              'steering_changed': [a['response'] != b['response'] for a, b in zip(base, steered)],
              'interventions': [len(s['interventions']) for s in steered],
              'stopped_before_cap': [b['stopped'] for b in base],
              'batch_vs_single_identical': base[0]['response'] == single[0]['response']}
    checks['pass'] = all(checks['repeat_identical']) and all(checks['passive_unchanged']) and \
        all(checks['steering_changed']) and all(checks['interventions'])
    return dict(checks, width=int(width), n_layers=len(layers), hidden_norm=round(hnorm, 2),
                stop_ids=stop_ids(model, tokenizer), samples=[b['response'][:160] for b in base])
