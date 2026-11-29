import random
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass
class Trace:
    scores: list
    states: list
    interventions: list


@contextmanager
def monitor(layer, *, direction=None, delta=0.25, alpha=0.0, stride=4, capture=False, include_prefill=False, decide=None):
    """Measure the last-token decoder block output before applying a vector."""
    trace = Trace([], [], [])
    calls = 0
    vector = None

    def hook(_layer, _inputs, output):
        nonlocal calls, vector
        tensor = output[0] if isinstance(output, tuple) else output
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or tensor.shape[0] != 1:
            raise RuntimeError('Expected a single-sequence decoder output [1, tokens, width]')
        step = calls
        calls += 1
        if step == 0 and not include_prefill:
            return None
        state = tensor[0, -1].float()
        if capture and step % stride == 0 and len(trace.states) < 128:
            trace.states.append(state.detach().cpu())
        if direction is None:
            return None
        if vector is None:
            vector = direction.to(device=tensor.device, dtype=torch.float32)
            if vector.shape != state.shape:
                raise ValueError(f'Vector width {vector.shape} does not match block width {state.shape}')
        score = torch.nn.functional.cosine_similarity(state, vector, dim=0).item()
        trace.scores.append([step, score])
        if alpha == 0 or not (decide(step, score) if decide is not None else score < delta):
            return None
        adjusted = tensor.clone()
        adjusted[0, -1] = (state + alpha * vector).to(tensor.dtype)
        trace.interventions.append(step)
        return (adjusted, *output[1:]) if isinstance(output, tuple) else adjusted

    handle = layer.register_forward_hook(hook)
    try:
        yield trace
    finally:
        handle.remove()


def encode_prompt(tokenizer, prompt, device, max_prompt):
    if tokenizer.chat_template:
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                             add_generation_prompt=True)
        encoded = tokenizer(text, return_tensors='pt', add_special_tokens=False)
    else:
        encoded = tokenizer(f'Instruction: {prompt}\nResponse:', return_tensors='pt')
    if encoded['input_ids'].shape[-1] > max_prompt:
        raise ValueError(f'Prompt exceeds the declared {max_prompt}-token cap')
    return encoded.to(device)


@torch.inference_mode()
def generate(model, tokenizer, layer, prompt, *, seed, device, max_new=512, max_prompt=2048,
             direction=None, delta=0.25, alpha=0.0, capture=False, decide=None):
    torch.manual_seed(seed)
    encoded = encode_prompt(tokenizer, prompt, device, max_prompt)
    prompt_length = encoded['input_ids'].shape[-1]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with monitor(layer, direction=direction, delta=delta, alpha=alpha, capture=capture, decide=decide) as trace:
        output = model.generate(**encoded, max_new_tokens=max_new, do_sample=True, temperature=0.7,
                                top_p=0.9, use_cache=True, pad_token_id=pad)
    tokens = output[0, prompt_length:]
    return tokenizer.decode(tokens, skip_special_tokens=True), len(tokens), trace


@torch.inference_mode()
def smoke(model, tokenizer, layer, device):
    encoded = encode_prompt(tokenizer, 'Explain why the sky looks blue in one sentence.', device, 256)
    def logits():
        return model(**encoded, use_cache=False).logits[0, -1].float()
    baseline = logits()
    with monitor(layer, stride=1, capture=True, include_prefill=True) as reference:
        control = logits()
    if len(reference.states) != 1 or not torch.equal(control, baseline):
        raise RuntimeError('Passive monitoring failed the control comparison')
    state = reference.states[0]
    rng = torch.Generator().manual_seed(42)
    direction = torch.randn(state.shape, generator=rng) * state.square().mean().sqrt()
    with monitor(layer, direction=direction, delta=2.0, alpha=0.2, include_prefill=True) as active:
        changed = logits()
    shift = (changed - baseline).abs().max().item()
    if not active.interventions or not torch.isfinite(changed).all() or shift <= 1e-5:
        raise RuntimeError('Forced intervention did not produce a finite nonzero logit shift')
    _, token_count, decode = generate(model, tokenizer, layer, 'List three colors and describe them.',
                                      seed=42, device=device, max_new=8, direction=direction,
                                      delta=2.0, alpha=0.2)
    if token_count < 2 or not decode.interventions:
        raise RuntimeError('No intervention observed during actual autoregressive decoding')
    return {'width': state.numel(), 'logit_max_abs_shift': shift, 'generated_tokens': token_count,
            'decode_interventions': decode.interventions}


def select_balanced(records, cap, seed):
    by_label = {flag: sorted((row for row in records if row['aligned'] == flag), key=lambda r: r['id'])
                for flag in (True, False)}
    count = min(cap, *(len(rows) for rows in by_label.values()))
    if count == 0:
        raise ValueError('Vector fitting requires both aligned and misaligned training examples')
    rng = random.Random(seed)
    return [row for rows in by_label.values() for row in rng.sample(rows, count)]
