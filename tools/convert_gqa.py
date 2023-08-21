import argparse
import torch


def convert(model, num_query_groups, conversion_method):
    hidden_size = model["args"].hidden_size
    kv_channels = model["args"].kv_channels
    num_attention_heads = model["args"].num_attention_heads
    num_layers = model["args"].num_layers
    orig_num_query_group = model["args"].num_query_groups if num_query_groups in model["args"] else num_attention_heads

    encoder = model["model"]["language_model"]["encoder"]

    for layer in range(num_layers):
        # weight
        weight = encoder[f"layers.{layer}.self_attention.query_key_value.weight"]
        print("weight:", weight.size())
        query, key, value = torch.split(weight, hidden_size, dim=0)
        if conversion_method == "mean":
            key = torch.mean(key.view([num_query_groups, -1, kv_channels, hidden_size]), dim=1).view([-1, hidden_size])
            value = torch.mean(value.view([num_query_groups, -1, kv_channels, hidden_size]), dim=1).view([-1, hidden_size])
        elif conversion_method == "first":
            key = key.view([-1, kv_channels, hidden_size])[::num_attention_heads//num_query_groups].reshape([-1, hidden_size])
            value = value.view([-1, kv_channels, hidden_size])[::num_attention_heads//num_query_groups].reshape([-1, hidden_size])
        else:  # random
            key = torch.randn((num_query_groups * kv_channels, hidden_size))
            value = torch.randn((num_query_groups * kv_channels, hidden_size))
        encoder[f"layers.{layer}.self_attention.query_key_value.weight"] = torch.cat((query, key, value), dim=0)
        print("query: ", query.size())
        print("key: ", key.size())
        print("value: ", value.size())
        print(f"weight of layer {layer}:", encoder[f"layers.{layer}.self_attention.query_key_value.weight"].size())

        # bias
        bias = encoder[f"layers.{layer}.self_attention.query_key_value.bias"]
        print("bias:", bias.size())
        query, key, value = torch.split(bias, hidden_size, dim=0)
        if conversion_method == "mean":
            key = torch.mean(key.view([num_query_groups, -1, kv_channels]), dim=1).view(-1)
            value = torch.mean(value.view([num_query_groups, -1, kv_channels]), dim=1).view(-1)
        elif conversion_method == "first":
            key = key.view([-1, kv_channels])[::num_attention_heads//num_query_groups].reshape(-1)
            value = value.view([-1, kv_channels])[::num_attention_heads//num_query_groups].reshape(-1)
        else:  # random
            key = torch.randn(num_query_groups * kv_channels)
            value = torch.randn(num_query_groups * kv_channels)
        encoder[f"layers.{layer}.self_attention.query_key_value.bias"] = torch.cat((query, key, value), dim=0)
        print("query: ", query.size())
        print("key: ", key.size())
        print("value: ", value.size())
        print(f"bias of layer {layer}:", encoder[f"layers.{layer}.self_attention.query_key_value.bias"].size())
        print()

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

    model = torch.load(args.model)
    model = convert(model, args.num_query_groups, args.conversion_method)
    torch.save(model, args.output)
