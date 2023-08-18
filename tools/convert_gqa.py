import argparse
import torch


def convert(model, num_query_groups):
    kv_channels = model["args"].kv_channels
    num_attention_heads = model["args"].num_attention_heads
    num_layers = model["args"].num_layers
    seq_length = model["args"].seq_length

    encoder = model["model"]["language_model"]["encoder"]

    for layer in range(num_layers):
        # weight
        weight = encoder[f"layers.{layer}.self_attention.query_key_value.weight"]
        print(f"weight:", weight.size())
        query, key, value = torch.split(weight, seq_length, dim=0)
        key = torch.mean(key.view([num_attention_heads, kv_channels, seq_length]), dim=0)
        value = torch.mean(value.view([num_attention_heads, kv_channels, seq_length]), dim=0)
        encoder[f"layers.{layer}.self_attention.query_key_value.weight"] = torch.concat([query, key, value], dim=0)
        print("query: ", query.size())
        print("key: ", key.size())
        print("value: ", value.size())
        print(f"layer {layer}:", encoder[f"layers.{layer}.self_attention.query_key_value.weight"].size())

        # bias
        bias = encoder[f"layers.{layer}.self_attention.query_key_value.bias"]
        print(f"bias:", bias.size())
        query, key, value = torch.split(bias, seq_length, dim=0)
        # assume num_query_groups == 1
        key = torch.mean(key.view([num_attention_heads, kv_channels]), dim=0)
        value = torch.mean(value.view([num_attention_heads, kv_channels]), dim=0)
        encoder[f"layers.{layer}.self_attention.query_key_value.bias"] = torch.concat([query, key, value], dim=0)
        print("query: ", query.size())
        print("key: ", key.size())
        print("value: ", value.size())
        print(f"layer {layer}:", encoder[f"layers.{layer}.self_attention.query_key_value.bias"].size())
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="model file")
    parser.add_argument("--output", help="output file")
    parser.add_argument("--num_query_groups", type=int, default=1, help="gpu id")
    args = parser.parse_args()

    model = torch.load(args.model)
    model = convert(model, args.num_query_groups)
    torch.save(model, args.output)
