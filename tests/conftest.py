import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

WORDS = ['<pad>', '<s>', '</s>', '<unk>', '<end_of_turn>', 'user:', 'model:'] + \
        'the sky is blue why explain list three colors and describe each briefly red green a an of to in'.split()


def build_tiny():
    """A 4-layer random Llama with a word-level tokenizer and a chat template. CPU, fp32, eager attention."""
    torch.manual_seed(0)
    vocab = {w: i for i, w in enumerate(dict.fromkeys(WORDS))}
    core = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, bos_token='<s>', eos_token='</s>', pad_token='<pad>',
                                  unk_token='<unk>')
    tok.add_special_tokens({'additional_special_tokens': ['<end_of_turn>']})
    tok.chat_template = "{{ bos_token }}{% for m in messages %}user: {{ m['content'] }} {% endfor %}model:"
    tok.padding_side = 'left'
    config = LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = LlamaForCausalLM._from_config(config, attn_implementation='eager').eval()
    model.generation_config.eos_token_id = 2
    return model, tok, model.model.layers


@pytest.fixture(scope='session')
def tiny():
    return build_tiny()
