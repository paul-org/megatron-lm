import argparse
import torch


def convert(model, num_query_groups, conversion_method):
    # g: number of query groups
    # h: hidden size
    # n: number of attention heads
    # p: number of model parallel partitions
    # h/n: hidden_size / num_attention_heads (kv_channels)
    # h/p: hidden_size / tensor_model_parallel_size

    hidden_size = model["args"].hidden_size
    hidden_size_per_attention_head = model["args"].kv_channels
    num_attention_heads = model["args"].num_attention_heads
    num_layers = model["args"].num_layers
    tensor_model_parallel_size = model["args"].tensor_model_parallel_size
    orig_num_query_group = model["args"].num_query_groups if num_query_groups in model["args"] else num_attention_heads

    assert num_query_groups % tensor_model_parallel_size == 0, "num_query_groups must be divisible by tensor_model_parallel_size"
    num_query_groups_per_partition = num_query_groups // tensor_model_parallel_size

    encoder = model["model"]["language_model"]["encoder"]

    for layer in range(num_layers):
        print(f"layer {layer}")

        # weight
        weight = encoder[f"layers.{layer}.self_attention.query_key_value.weight"]
        print("weight:", weight.size())
        # assume that the size of the weight is [3 * h/p, h]
        # TODO: GQA to MHA
        query, key, value = torch.split(weight, hidden_size // tensor_model_parallel_size, dim=0)
        # [h/p, h] -> [g/p, n/g, h/n, h] -> [g/p * h/n, h]
        if conversion_method == "mean":
            key = torch.mean(key.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head, hidden_size]), dim=1).view([-1, hidden_size])
            value = torch.mean(value.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head, hidden_size]), dim=1).view([-1, hidden_size])
        elif conversion_method == "first":
            key = key.view([-1, hidden_size_per_attention_head, hidden_size])[::num_attention_heads//num_query_groups_per_partition].reshape([-1, hidden_size])
            value = value.view([-1, hidden_size_per_attention_head, hidden_size])[::num_attention_heads//num_query_groups_per_partition].reshape([-1, hidden_size])
        else:  # random
            key = torch.randn((num_query_groups_per_partition * hidden_size_per_attention_head, hidden_size))
            value = torch.randn((num_query_groups_per_partition * hidden_size_per_attention_head, hidden_size))
        encoder[f"layers.{layer}.self_attention.query_key_value.weight"] = torch.cat((query, key, value), dim=0)
        print("query: ", query.size())
        print("key: ", key.size())
        print("value: ", value.size())
        print("weight: ", encoder[f"layers.{layer}.self_attention.query_key_value.weight"].size())

        # bias
        bias = encoder[f"layers.{layer}.self_attention.query_key_value.bias"]
        print("bias:", bias.size())
        # assume that the size of the bias is [3 * h/p]
        query, key, value = torch.split(bias, hidden_size // tensor_model_parallel_size, dim=0)
        # [h/p] -> [g/p, n/g, h/n] -> [g * h/n]
        if conversion_method == "mean":
            key = torch.mean(key.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head]), dim=1).view(-1)
            value = torch.mean(value.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head]), dim=1).view(-1)
        elif conversion_method == "first":
            key = key.view([-1, hidden_size_per_attention_head])[::num_attention_heads//num_query_groups_per_partition].reshape(-1)
            value = value.view([-1, hidden_size_per_attention_head])[::num_attention_heads//num_query_groups_per_partition].reshape(-1)
        else:  # random
            key = torch.randn(num_query_groups_per_partition * hidden_size_per_attention_head)
            value = torch.randn(num_query_groups_per_partition * hidden_size_per_attention_head)
        encoder[f"layers.{layer}.self_attention.query_key_value.bias"] = torch.cat((query, key, value), dim=0)
        print("query: ", query.size())
        print("key: ", key.size())
        print("value: ", value.size())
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

    model = torch.load(args.model, map_location="cpu")
    model = convert(model, args.num_query_groups, args.conversion_method)
    torch.save(model, args.output)
