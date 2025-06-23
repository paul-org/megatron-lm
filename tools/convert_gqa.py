import argparse
import os
import torch


def convert(model, num_query_groups, conversion_method):
    # g: number of query groups
    # h: hidden size
    # n: number of attention heads
    # p: number of model parallel partitions
    # og: original number of query groups (source model)
    #     same as n/p if MHA
    # g/p: number of query groups / tensor_model_parallel_size
    # h/n: hidden_size / num_attention_heads (hidden_size_per_attention_head; kv_channels)
    # h/p: hidden_size / tensor_model_parallel_size
    # n/p: num_attention_heads / tensor_model_parallel_size
    # og/p: original number of query groups / tensor_model_parallel_size

    hidden_size = model["args"].hidden_size
    hidden_size_per_attention_head = model["args"].kv_channels
    num_attention_heads = model["args"].num_attention_heads
    num_layers = model["args"].num_layers
    tensor_model_parallel_size = model["args"].tensor_model_parallel_size
    orig_num_query_group = model["args"].num_query_groups if "num_query_groups" in model["args"] else num_attention_heads
    if orig_num_query_group < tensor_model_parallel_size:  # for some legacy models
        orig_num_query_group = num_attention_heads
    orig_num_query_groups_per_partition = orig_num_query_group // tensor_model_parallel_size

    assert num_query_groups % tensor_model_parallel_size == 0, "num_query_groups must be divisible by tensor_model_parallel_size"
    num_query_groups_per_partition = num_query_groups // tensor_model_parallel_size
    num_attention_heads_per_partition = num_attention_heads // tensor_model_parallel_size

    encoder = model["model"]["language_model"]["encoder"]

    for layer in range(num_layers):
        print(f"layer {layer}")

        # weight
        mixed_qkv = encoder[f"layers.{layer}.self_attention.query_key_value.weight"]
        print(f"mixed_qkv:{mixed_qkv.size()}, hidden_size:{hidden_size}")
        # TODO: GQA to MHA

        # mixed_qkv weight ordering reference:
        # https://gitlab.tde.sktelecom.com/GLMMODEL/Megatron-LM/-/blob/develop/tools/merge/convert_megatron_checkpoint.py#L69
        # [num_heads * num_splits * hidden_size_per_attention_head, :]

        # new shape reference:
        # https://github.com/NVIDIA/Megatron-LM/commit/b042f8af60aa8e163b07a50c20cb030a3d6b8f47#diff-cfcaf53b88d3893379f5522e1e2a6d0b15eba6158e964fb1892415de482aadf8R267
        new_tensor_shape = (
            orig_num_query_groups_per_partition,
            (
                (num_attention_heads_per_partition // orig_num_query_groups_per_partition + 2)
                * hidden_size_per_attention_head
            ),
            mixed_qkv.size()[-1]
        )

        # [(1 + 2 * og/p // n/p) * h/p, h] -> [og/p, (n/p // og/p + 2) * h/n, h]
        mixed_qkv = mixed_qkv.view(*new_tensor_shape)
        print(f"mixed_qkv.size():{mixed_qkv.size()}")

        # [og/p, (n/p // og/p + 2) * h/n, h] -> [og/p, n/p // og/p * h/n, h] + 2 * [og/p, h/n, h]
        (query, key, value) = torch.split(mixed_qkv,
                                          [
                                              num_attention_heads_per_partition // orig_num_query_groups_per_partition * hidden_size_per_attention_head,
                                              hidden_size_per_attention_head,
                                              hidden_size_per_attention_head
                                          ], dim=1)
        print(f"[source weight] query:{query.size()}, key:{key.size()}, value:{value.size()}")

        if orig_num_query_groups_per_partition > num_query_groups_per_partition:
            # og/p == n/p if MHA
            # [n/p, h/n, h] -> [g/p, n/p // g/p, h/n, h] -> [g/p, 1, h/n, h]
            if conversion_method == "mean":
                key = torch.mean(key.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head, hidden_size]), dim=1, keepdim=True)
                value = torch.mean(value.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head, hidden_size]), dim=1, keepdim=True)
            # [n/p, h/n, h] -> [g/p, h/n, h] -> [g/p, 1, h/n, h]
            elif conversion_method == "first":
                key = key.view([-1, hidden_size_per_attention_head, hidden_size])[::num_attention_heads_per_partition//num_query_groups_per_partition].unsqueeze(dim=1)
                value = value.view([-1, hidden_size_per_attention_head, hidden_size])[::num_attention_heads_per_partition//num_query_groups_per_partition].unsqueeze(dim=1)
            # [] -> [g/p, 1, h/n, h]
            else:  # random
                key = torch.randn((num_query_groups_per_partition, 1, hidden_size_per_attention_head, hidden_size))
                value = torch.randn((num_query_groups_per_partition, 1, hidden_size_per_attention_head, hidden_size))
        elif orig_num_query_groups_per_partition < num_query_groups_per_partition:
            # [og/p, h/n, h] -> [g/p, h/n, h] -> [g/p, 1, h/n, h]
            key = key.repeat_interleave(num_query_groups_per_partition // orig_num_query_groups_per_partition, dim=0).unsqueeze(dim=1)
            value = value.repeat_interleave(num_query_groups_per_partition // orig_num_query_groups_per_partition, dim=0).unsqueeze(dim=1)
        else:  # do nothing
            pass

        # [n/p, h/n, h] -> [g/p, n/p // g/p, h/n, h]
        query = query.reshape([num_query_groups_per_partition, -1, hidden_size_per_attention_head, hidden_size])
        # [g/p, n/p // g/p, h/n, h] + 2*[g/p, 1, h/n, h] -> [g/p, n/p // g/p + 2, h/n, h] -> [h/p + 2 * g/p * h/n, h]
        encoder[f"layers.{layer}.self_attention.query_key_value.weight"] = torch.cat((query, key, value), dim=1).view([-1, hidden_size])
        print(f"[weight conversion] query:{query.size()}, key:{key.size()}, value:{value.size()}")
        print("qkv weight: ", encoder[f"layers.{layer}.self_attention.query_key_value.weight"].size())

        ############################################################
        bias_layer_name = f"layers.{layer}.self_attention.query_key_value.bias"
        if bias_layer_name not in encoder:  # no bias model
            continue

        # bias
        mixed_qkv_bias = encoder[bias_layer_name]
        print("mixed_qkv_bias:", mixed_qkv_bias.size())

        # bias does not have the last dimension
        new_tensor_shape = (
            orig_num_query_groups_per_partition,
            (
                (num_attention_heads_per_partition // orig_num_query_groups_per_partition + 2)
                * hidden_size_per_attention_head
            ),
        )
        # [(1 + 2 * og/p // n/p) * h/p] -> [og/p, (n/p // og/p + 2) * h/n]
        mixed_qkv_bias = mixed_qkv_bias.view(*new_tensor_shape)
        # [og/p, (n/p // og/p + 2) * h/n] -> [og/p, n/p // og/p * h/n] + 2 * [og/p, h/n]
        (query, key, value) = torch.split(mixed_qkv,
                                          [
                                              num_attention_heads_per_partition // orig_num_query_groups_per_partition * hidden_size_per_attention_head,
                                              hidden_size_per_attention_head,
                                              hidden_size_per_attention_head
                                          ], dim=1)
        print(f"[source bias] query:{query.size()}, key:{key.size()}, value:{value.size()}")

        if orig_num_query_groups_per_partition > num_query_groups_per_partition:
            # [n/p, h/n] -> [g/p, n/p // g/p, h/n] -> [g/p, 1, h/n]
            if conversion_method == "mean":
                key = torch.mean(key.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head]), dim=1, keepdim=True)
                value = torch.mean(value.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head]), dim=1, keepdim=True)
            # [n/p, h/n] -> [g/p, h/n] -> [g/p, 1, h/n]
            elif conversion_method == "first":
                key = key.view([-1, hidden_size_per_attention_head])[::num_attention_heads_per_partition//num_query_groups_per_partition].unsqueeze(dim=1)
                value = value.view([-1, hidden_size_per_attention_head])[::num_attention_heads_per_partition//num_query_groups_per_partition].unsqueeze(dim=1)
            # [] -> [g/p, 1, h/n]
            else:  # random
                key = torch.randn(num_query_groups_per_partition, 1, hidden_size_per_attention_head)
                value = torch.randn(num_query_groups_per_partition, 1, hidden_size_per_attention_head)
        elif orig_num_query_groups_per_partition < num_query_groups_per_partition:
            # [og/p, h/n] -> [g/p, h/n] -> [g/p, 1, h/n]
            key = key.repeat_interleave(num_query_groups_per_partition // orig_num_query_groups_per_partition, dim=0).unsqueeze(dim=1)
            value = value.repeat_interleave(num_query_groups_per_partition // orig_num_query_groups_per_partition, dim=0).unsqueeze(dim=1)
        else:  # do nothing
            pass

        # [n/p, h/n] -> [g/p, n/p // g/p, h/n]
        query = query.reshape([num_query_groups_per_partition, -1, hidden_size_per_attention_head])
        # [g/p, n/p // g/p, h/n] + 2*[g/p, 1, h/n] -> [g/p, n/p // g/p + 2, h/n] -> [h/p + 2 * g/p * h/n]
        encoder[f"layers.{layer}.self_attention.query_key_value.bias"] = torch.cat((query, key, value), dim=1).view(-1)
        print(f"[bias conversion] query:{query.size()}, key:{key.size()}, value:{value.size()}")
        print("bias: ", encoder[f"layers.{layer}.self_attention.query_key_value.bias"].size())
        print()

    model["args"].group_query_attention = num_query_groups < num_attention_heads
    model["args"].num_query_groups = num_query_groups
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="model file")
    parser.add_argument("--output", help="output file")
    parser.add_argument("--conversion_method", type=str, default="mean",
                        choices=["first", "mean", "random"],
                        help="first: choose the first head, mean: mean pooling, random: random")
    parser.add_argument("--num_query_groups", type=int, default=1,
                        help="number of groups for query")
    args = parser.parse_args()

    model = torch.load(args.model, map_location="cpu", weights_only=False)
    model = convert(model, args.num_query_groups, args.conversion_method)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save(model, args.output)

    print(f"Done! Converted to {args.num_query_groups} groups.")
