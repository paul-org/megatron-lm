###############################################################################

# Copyright (c) 2021-, NVIDIA CORPORATION and 2023-, SKTelecom Foundation Model Team.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

###############################################################################

import argparse
import json
import os
import re
from collections import OrderedDict
import torch

from transformers import LlamaConfig, AutoModelForCausalLM, AutoTokenizer


###############################################################################

def compute_intermediate_size(n, ffn_dim_multiplier=1, multiple_of=256):
    return multiple_of * ((int(ffn_dim_multiplier * int(8 * n / 3)) + multiple_of - 1) // multiple_of)


def recursive_print(name, val, spaces=0):
    # Format the message.
    if name is None:
        msg = None
    else:
        fmt = "." * max(0, spaces - 2) + "# {:" + str(50 - spaces) + "s}"
        msg = fmt.format(name)

    # Print and recurse (if needed).
    if isinstance(val, dict):
        if msg is not None:
            print(msg)
        for k in val.keys():
            recursive_print(k, val[k], spaces + 2)
    elif isinstance(val, torch.Tensor):
        print(msg, ":", val.size())
    else:
        print(msg, ":", val)


def fix_query_key_value_ordering(param, checkpoint_version, num_splits, num_heads, num_key_value_heads, hidden_size_per_head):
    # Permutes layout of param tensor to [num_splits * num_heads * hidden_size, :]
    # for compatibility with later versions of NVIDIA Megatron-LM.
    # The inverse operation is performed inside Megatron-LM to read checkpoints:
    # https://github.com/NVIDIA/Megatron-LM/blob/v2.4/megatron/checkpointing.py#L209
    # If param is the weight tensor of the self-attention block, the returned tensor
    # will have to be transposed one more time to be read by HuggingFace Llama.

    print(f"param:{param.size()}, checkpoint_version:{checkpoint_version}, num_splits:{num_splits}, num_heads:{num_heads}, hidden_size_per_head:{hidden_size_per_head}")

    # 125M 버전의 경우 아래와 같이 출력됨
    # param:torch.Size([1280, 768]), checkpoint_version:3.0, num_splits:3, num_heads:12, hidden_size_per_head:64

    input_shape = param.size()
    if checkpoint_version == 1.0:
        pass
        # version 1.0 stores [num_heads * hidden_size * num_splits, :]
        # saved_shape = (num_heads, hidden_size, num_splits) + input_shape[1:]
        # param = param.view(*saved_shape)
        # param = param.transpose(0, 2)
        # param = param.transpose(1, 2).contiguous()
    elif checkpoint_version >= 2.0:
        # other versions store [num_heads * num_splits * hidden_size, :]
        # saved_shape = (num_heads, num_splits, hidden_size) + input_shape[1:]
        # param = param.view(*saved_shape)
        # param = param.transpose(0, 1).contiguous()

        # https://github.com/NVIDIA/Megatron-LM/commit/b042f8af60aa8e163b07a50c20cb030a3d6b8f47#diff-cfcaf53b88d3893379f5522e1e2a6d0b15eba6158e964fb1892415de482aadf8R267
        saved_shape = (num_key_value_heads, num_heads // num_key_value_heads + 2, hidden_size_per_head) + input_shape[1:]
        print(f"saved_shape:{saved_shape}")
        param = param.view(*saved_shape)

        # [sq, b, ng, (np/ng + 2) * hn] --> [sq, b, ng, np/ng * hn], [sq, b, ng, hn], [sq, b, ng, hn]
        (query, key, value) = torch.split(
             param,
             [
                 (
                     num_heads // num_key_value_heads
                 ),
                 1,
                 1
             ],
             dim=1
        )
        print(f"query:{query.size()}, key:{key.size()}, value:{value.size()}")
        return query.reshape(-1, saved_shape[-1]), key.reshape(-1, saved_shape[-1]), value.reshape(-1, saved_shape[-1])

    # param = param.view(*input_shape)
    # return param


####################################################################################################


def convert_megatron_checkpoint(args, input_state_dict, config):
    # The converted output model.
    output_state_dict = OrderedDict()

    # The number of heads.
    heads = config.num_attention_heads
    # The hidden_size per head.
    hidden_size_per_head = config.hidden_size // config.num_attention_heads
    # the number of query groups.
    num_key_value_heads = config.num_key_value_heads

    # Megatron-LM checkpoint version
    if "checkpoint_version" in input_state_dict.keys():
        checkpoint_version = input_state_dict["checkpoint_version"]
    else:
        checkpoint_version = 0.0

    # The model.
    def print_dict_recursive(data, prev_k):
        for k, val in data.items():

            if isinstance(val, dict):
                prev_k += " > " + k
                print(f"{prev_k}, {k}")
                print_dict_recursive(val, prev_k)
            elif isinstance(val, torch.Tensor):
                print(f"{prev_k}, {k}: {val.size()}, ({val.dtype})")
            else:
                print(f"{prev_k}, {k}: {val}")

    if args.precision in [32, "32"]:
        dtype = torch.float32
    elif args.precision in [16, "16", "16-mixed"]:
        dtype = torch.float16
    elif args.precision in ["bf16", "bf16-mixed"]:
        dtype = torch.bfloat16
    else:
        print(f"Precision string {args.precision} is not recognized, falling back to fp32")
        dtype = torch.float32  # fallback

    param_to_weights = lambda param: param.to(dtype)

    model = input_state_dict["model"]
    print_dict_recursive(model, "")

    # The language model.
    lm = model["language_model"]
    # The embeddings.
    embeddings = lm["embedding"]

    # The word embeddings.
    word_embeddings = embeddings["word_embeddings"]["weight"]
    # Truncate the embedding table to vocab_size rows.
    word_embeddings = word_embeddings[: config.vocab_size, :]
    output_state_dict["model.embed_tokens.weight"] = param_to_weights(word_embeddings)

    # The transformer.
    transformer = lm["transformer"] if "transformer" in lm.keys() else lm["encoder"]

    # The regex to extract layer names.
    layer_re = re.compile(r"layers\.(\d+)\.([a-z0-9_.]+)\.([a-z]+)")

    megatron_to_transformers = {
        "attention.dense": ".self_attn.o_proj.",
        "self_attention.dense": ".self_attn.o_proj.",
        "mlp.dense_h_to_4h": [".mlp.gate_proj.", ".mlp.up_proj."],
        "mlp.dense_4h_to_h": ".mlp.down_proj.",
    }

    # Extract the layers.
    for key, val in transformer.items():
        # Match the name.
        m = layer_re.match(key)

        # Stop if that's not a layer
        if m is None:
            break

        # The index of the layer.
        layer_idx = int(m.group(1))
        # The name of the operation.
        op_name = m.group(2)
        # Is it a weight or a bias?
        weight_or_bias = m.group(3)

        # The name of the layer.
        layer_name = f"model.layers.{layer_idx}"

        # For norm(s), simply store the layer norm.
        if op_name.endswith("norm"):
            if weight_or_bias == "weight":
                print(f"norm op_name:{op_name}")

                ln_name = "input_layernorm" if op_name.startswith("input") else "post_attention_layernorm"
                output_state_dict[layer_name + "." + ln_name + "." + weight_or_bias] = param_to_weights(val)
            else:
                pass

        # Transpose the QKV matrix.
        elif (
            op_name == "attention.query_key_value" or op_name == "self_attention.query_key_value"
        ) and weight_or_bias == "weight":

            query, key, value = fix_query_key_value_ordering(val, checkpoint_version, 3, heads, num_key_value_heads, hidden_size_per_head)

            # Store.
            output_state_dict[layer_name + ".self_attn.q_proj.weight"] = param_to_weights(query)
            output_state_dict[layer_name + ".self_attn.k_proj.weight"] = param_to_weights(key)
            output_state_dict[layer_name + ".self_attn.v_proj.weight"] = param_to_weights(value)

        # Transpose the bias.
        elif (
            op_name == "attention.query_key_value" or op_name == "self_attention.query_key_value"
        ) and weight_or_bias == "bias":
            query, key, value = fix_query_key_value_ordering(val, checkpoint_version, 3, heads, num_key_value_heads, hidden_size_per_head)
            # Store. No change of shape.
            output_state_dict[layer_name + ".self_attn.q_proj.bias"] = param_to_weights(query)
            output_state_dict[layer_name + ".self_attn.k_proj.bias"] = param_to_weights(key)
            output_state_dict[layer_name + ".self_attn.v_proj.bias"] = param_to_weights(value)

        # Transpose the weights.
        elif weight_or_bias == "weight":

            out_name = megatron_to_transformers[op_name]
            if 'mlp.dense_h_to_4h' == op_name:
                # h_to_4h 구현이 다름
                # megatron: https://gitlab.tde.sktelecom.com/GLMMODEL/Megatron-LM/-/blob/develop/megatron/model/transformer.py#L111-113
                # hf llama: https://github.com/huggingface/transformers/blob/172f42c512e1bf32554ef910fe82f07916b4d4af/src/transformers/models/llama/modeling_llama.py#L214
                # h_to_4h -> gate_proj, up_proj에 매칭됨
                # 쪼갠뒤 transpose 해야될지, transpose하고 쪼개야할지 봐야할듯, 메가트론에서 이미 값이 나온 상태에서 쪼개기 때문에 transpose를 적용한 뒤 쪼개보자
                # transpose를 적용한 뒤 쪼개니 성공
                output_state_dict[layer_name + out_name[0] + "weight"], output_state_dict[layer_name + out_name[1] + "weight"] = torch.chunk(val.transpose(0, 1), 2, dim=-1)
                output_state_dict[layer_name + out_name[0] + "weight"] = param_to_weights(output_state_dict[layer_name + out_name[0] + "weight"].transpose(0, 1))
                output_state_dict[layer_name + out_name[1] + "weight"] = param_to_weights(output_state_dict[layer_name + out_name[1] + "weight"].transpose(0, 1))
            else:
                output_state_dict[layer_name + out_name + "weight"] = param_to_weights(val)

        # Copy the bias.
        elif weight_or_bias == "bias":
            out_name = megatron_to_transformers[op_name]
            output_state_dict[layer_name + out_name + "bias"] = param_to_weights(val)

    # DEBUG.
    assert config.num_hidden_layers == layer_idx + 1

    # The final norm.
    output_state_dict["model.norm.weight"] = param_to_weights(transformer["final_norm.weight"])

    # For LM head, transformers' wants the matrix to weight embeddings.
    output_state_dict["lm_head.weight"] = param_to_weights(lm["output_layer"]["weight"]) if "output_layer" in lm else param_to_weights(word_embeddings)

    # It should be done!
    return output_state_dict


####################################################################################################


def main():
    # Create the argument parser.
    parser = argparse.ArgumentParser()
    parser.add_argument("--print-checkpoint-structure", action="store_true")
    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to checkpoint directory",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        help="Path to the tokenizer",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        help="Precision of output weights.",
    )
    args = parser.parse_args()

    if args.precision in [32, "32"]:
        dtype = torch.float32
    elif args.precision in [16, "16", "16-mixed"]:
        dtype = torch.float16
    elif args.precision in ["bf16", "bf16-mixed"]:
        dtype = torch.bfloat16
    else:
        print(f"Precision string {args.precision} is not recognized, falling back to fp32")
        dtype = torch.float32  # fallback

    print("Reading latest checkpointed iteration")
    with open(os.path.join(args.model_path, "latest_checkpointed_iteration.txt")) as f:
        line = f.read().strip()
    if line != "release":
        iteration = f"{int(line):07d}"
        partial_checkpoint_path = f"iter_{iteration}/mp_rank_00/model_optim_rng.pt"
    else:
        partial_checkpoint_path = f"release/mp_rank_00/model_optim_rng.pt"
    if os.path.exists(os.path.join(args.model_path, "merged")):
        partial_checkpoint_path = os.path.join("merged", partial_checkpoint_path)
    checkpoint_path = os.path.join(args.model_path, partial_checkpoint_path)
    save_path = os.path.join(args.model_path, "hf")

    print("Reading settings.json")
    with open(os.path.join(args.model_path, "settings.json")) as f:
        settings = json.load(f)

    print("Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)

    # Load the model.
    print(f"Extracting PyTorch state dictionary from {checkpoint_path}")
    input_state_dict = torch.load(checkpoint_path, map_location="cpu")

    ffn_dim_multiplier = 1
    multiple_of = 256
    config = LlamaConfig(
        vocab_size=input_state_dict["args"].padded_vocab_size,
        hidden_size=int(settings["hidden_size"]),
        intermediate_size=int(settings["ffn_hidden_size"]),  # compute_intermediate_size(int(settings["hidden_size"]), ffn_dim_multiplier, multiple_of),
        num_hidden_layers=int(settings["num_layers"]),
        num_attention_heads=int(settings["num_attention_heads"]),
        num_key_value_heads=int(settings["num_query_groups"]) if settings.get("group_query_attention", False) == "True" else int(settings["num_attention_heads"]),
        pretraining_tp=1,  # Setting config.pretraining_tp to a value different than 1 will activate the more accurate but slower computation of the linear layers, which should better match the original logits.
        hidden_act="silu",
        max_position_embeddings=int(settings["max_position_embeddings"]),
        tie_word_embeddings=not bool(settings["untie_embeddings_and_output_weights"]),
        resid_pdrop=float(settings["hidden_dropout"]),
        embd_pdrop=float(settings["hidden_dropout"]),
        attn_pdrop=float(settings["attention_dropout"]),
        rms_norm_eps=float(settings["norm_epsilon"]),
        initializer_range=0.02,
        rope_theta=int(settings["rotary_base"]),
        scale_attn_weights=True,
        gradient_checkpointing=False,
        use_cache=True,
        bos_token_id=tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        torch_dtype=dtype,
    )
    print(f"config:{config}")

    # Convert.
    print("Converting")
    state_dict = convert_megatron_checkpoint(args, input_state_dict, config)

    # Print the structure of converted state dict.
    if args.print_checkpoint_structure:
        recursive_print(None, state_dict)

    # Save tokenzier
    print(f"Saving tokenizer to {save_path}")
    tokenizer.save_pretrained(save_path)

    # Store the state_dict to file.
    print(f"Saving model to {save_path}\n")
    model = AutoModelForCausalLM.from_config(config)
    model.load_state_dict(state_dict)
    if bool(settings["bf16"]):
        model = model.bfloat16()
    elif bool(settings["fp16"]):
        model = model.half()
    model.save_pretrained(save_path)
    print("hf model")
    print(model)

    # generate test
    prompt = "안녕하세요"
    inputs = tokenizer(prompt, return_tensors="pt")
    generate_ids = model.generate(inputs.input_ids)
    print(f"prompt: {prompt}, generate:{tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]}")


###############################################################################

if __name__ == "__main__":
    main()

###############################################################################
