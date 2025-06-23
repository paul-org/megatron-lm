# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import os
import sys
import torch
import torch.multiprocessing as mp
from contextlib import contextmanager
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig


def add_arguments(parser):
    group = parser.add_argument_group(title='Llama saver')

    group.add_argument(
        '--hf-tokenizer-path',
        type=str,
        default='/t1data/project/tokenizers/bbpe',
        help='Huggingface tokenizer path.',
    )
    group.add_argument(
        '--megatron-path', type=str, required=True, help='Base directory of Megatron repository'
    )
    group.add_argument(
        '--target-tensor-parallel-size',
        default=1,
        help='Just for compatibility with Megatron, defaults to 1',
    )
    group.add_argument(
        '--target-pipeline-parallel-size',
        default=1,
        help='Just for compatibility with Megatron, defaults to 1',
    )

@contextmanager
def suspend_nn_inits():
    """
    create context manager for loading without init

    see https://github.com/huggingface/transformers/issues/26258
    """

    def skip(*args, **kwargs):
        return None

    saved_inits = (
        torch.nn.init.kaiming_uniform_,
        torch.nn.init.uniform_,
        torch.nn.init.normal_,
    )  # saving
    torch.nn.init.kaiming_uniform_ = torch.nn.init.uniform_ = torch.nn.init.normal_ = (
        skip  # replacing
    )
    try:
        yield
    finally:
        torch.nn.init.kaiming_uniform_, torch.nn.init.uniform_, torch.nn.init.normal_ = (
            saved_inits  # restoring
        )


def save_checkpoint(queue: mp.Queue, args):
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
    if args.megatron_path is not None:
        sys.path.insert(0, args.megatron_path)

    def queue_get(name=None):
        val = queue.get()
        if val == "exit":
            print("Loader exited, exiting saver")
            exit(1)
        if name is not None and args.checking and val["name"] != name:
            val_name = val["name"]
            print(f'Unexpected message. Expecting "{name}" but got "{val_name}". Exiting saver.')
            exit(1)
        if name is not None:
            print(f"received {name}")
        return val

    def check_message(msg):
        if not args.checking:
            return
        msg_name = msg.pop("name")
        if len(msg.keys()) > 0:
            print(f"Unexpected values in {msg_name}:")
            for key in msg.keys():
                print(f"   {key}")
            print(f"Exiting. If you want to ignore this, use the argument --no-checking.")
            exit(1)

    md = queue_get()

    # Verify compatibility of args
    assert hasattr(md, 'checkpoint_args')
    assert md.model_type == 'GPT'
    mag_conf = md.checkpoint_args
    vocab_size = args.true_vocab_size if args.true_vocab_size is not None else mag_conf.padded_vocab_size

    llama_conf = LlamaConfig(
        vocab_size=int(vocab_size),
        hidden_size=mag_conf.hidden_size,
        intermediate_size=mag_conf.ffn_hidden_size,
        num_hidden_layers=mag_conf.num_layers,
        num_attention_heads=mag_conf.num_attention_heads,
        num_key_value_heads=(
            mag_conf.num_query_groups
            if mag_conf.group_query_attention
            else mag_conf.num_attention_heads
        ),
        max_position_embeddings=mag_conf.max_position_embeddings,
        rms_norm_eps=(
            mag_conf.norm_epsilon
            if hasattr(mag_conf, 'norm_epsilon')
            else mag_conf.layernorm_epsilon
        ),
        tie_word_embeddings=not mag_conf.untie_embeddings_and_output_weights,
        rope_theta=mag_conf.rotary_base,
        attention_bias=mag_conf.add_bias_linear,
        attention_dropout=mag_conf.attention_dropout,
    )

    state_dict = {}

    def set_hf_param(name, tensor: torch.Tensor):
        weight_name = f'{name}.weight'
        if "embed_tokens" in weight_name or "lm_head" in weight_name:
            state_dict[weight_name] = tensor[:int(vocab_size), :].to(llama_conf.torch_dtype)
        else:
            state_dict[weight_name] = tensor.to(llama_conf.torch_dtype)

    set_hf_param('model.embed_tokens', queue_get("embeddings")["word embeddings"])
    for i_layer in range(llama_conf.num_hidden_layers):
        message = queue_get(f"transformer layer {i_layer}")
        suffix = f'model.layers.{i_layer}.'
        set_hf_param(suffix + 'input_layernorm', message["input norm weight"])
        set_hf_param(suffix + 'post_attention_layernorm', message["post norm weight"])
        set_hf_param(suffix + 'mlp.gate_proj', message["mlp l0 weight W"])
        set_hf_param(suffix + 'mlp.up_proj', message["mlp l0 weight V"])
        qkv_weight = message["qkv weight"]
        qkv_weight = qkv_weight.view(llama_conf.num_key_value_heads, -1, llama_conf.hidden_size)
        (query, key, value) = torch.split(
            qkv_weight,
            [
                llama_conf.hidden_size // llama_conf.num_key_value_heads,
                llama_conf.hidden_size // llama_conf.num_attention_heads,
                llama_conf.hidden_size // llama_conf.num_attention_heads,
            ],
            dim=1,
        )
        set_hf_param(suffix + 'self_attn.q_proj', query.reshape(-1, llama_conf.hidden_size))
        set_hf_param(suffix + 'self_attn.k_proj', key.reshape(-1, llama_conf.hidden_size))
        set_hf_param(suffix + 'self_attn.v_proj', value.reshape(-1, llama_conf.hidden_size))
        set_hf_param(suffix + 'self_attn.o_proj', message["dense weight"])
        set_hf_param(suffix + 'mlp.down_proj', message["mlp l1 weight"])
    set_hf_param('model.norm', queue_get('final norm')['weight'])

    tokenizer = AutoTokenizer.from_pretrained(args.hf_tokenizer_path)
    tokenizer.save_pretrained(args.save_dir)
    
    # Add <|endoftext|> as a bos, eos token
    llama_conf.bos_token_id = tokenizer.bos_token_id
    llama_conf.eos_token_id = tokenizer.bos_token_id

    if llama_conf.tie_word_embeddings:
        state_dict['lm_head.weight'] = state_dict['model.embed_tokens.weight']
    else:
        set_hf_param('lm_head', queue_get('output layer')['weight'])

    with suspend_nn_inits():
        print("Saving model to disk ...")
        model = AutoModelForCausalLM.from_config(llama_conf)
        if md.params_dtype == torch.bfloat16:
            model.bfloat16()
        elif md.params_dtype == torch.float16:
            model.half()
        model.load_state_dict(state_dict)
        model.save_pretrained(args.save_dir)

    print("done")
