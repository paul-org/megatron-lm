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
            num_attention_heads_per_partition,
            (
                3
                * hidden_size_per_attention_head
            ), 
            mixed_qkv.size()[-1]
        ) 
        
        mixed_qkv = mixed_qkv.view(*new_tensor_shape)
        print(f"mixed_qkv.size():{mixed_qkv.size()}")        

        # q, k, v shape: [num_attention_heads_per_partition, hidden_size_per_attention_head, hidden_size]
        (query, key, value) = torch.split(mixed_qkv, hidden_size_per_attention_head, dim=1) 
        print(f"[MHA weight] query:{query.size()}, key:{key.size()}, value:{value.size()}")

        # [num_attention_heads_per_partition, hidden_size_per_attention_head, hidden_size] -> [num_query_groups_per_partition, num_attention_heads_per_partition // num_query_groups_per_partition, hidden_size_per_attention_head, hidden_size]
        if conversion_method == "mean":            
            key = torch.mean(key.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head, hidden_size]), dim=1, keepdim=True)
            value = torch.mean(value.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head, hidden_size]), dim=1, keepdim=True)
        # elif conversion_method == "first":
        #     key = key.view([-1, hidden_size_per_attention_head, hidden_size])[::num_attention_heads//num_query_groups_per_partition].reshape([-1, hidden_size])
        #     value = value.view([-1, hidden_size_per_attention_head, hidden_size])[::num_attention_heads//num_query_groups_per_partition].reshape([-1, hidden_size])
        # else:  # random
        #     key = torch.randn((num_query_groups_per_partition * hidden_size_per_attention_head, hidden_size))
        #     value = torch.randn((num_query_groups_per_partition * hidden_size_per_attention_head, hidden_size))

        query = query.reshape([num_query_groups_per_partition, -1, hidden_size_per_attention_head, hidden_size])        
        encoder[f"layers.{layer}.self_attention.query_key_value.weight"] = torch.cat((query, key, value), dim=1).view([-1, hidden_size])
        print(f"[MHA -> GQA weight] query:{query.size()}, key:{key.size()}, value:{value.size()}")
        print("weight: ", encoder[f"layers.{layer}.self_attention.query_key_value.weight"].size())

        # bias
        mixed_qkv_bias = encoder[f"layers.{layer}.self_attention.query_key_value.bias"]
        print("mixed_qkv_bias:", mixed_qkv_bias.size())

        new_tensor_shape = (
            num_attention_heads_per_partition,
            (
                3
                * hidden_size_per_attention_head
            ), 
        ) 
        mixed_qkv_bias = mixed_qkv_bias.view(*new_tensor_shape)
        (query, key, value) = torch.split(mixed_qkv_bias, hidden_size_per_attention_head, dim=1) 
        print(f"[MHA bias] query:{query.size()}, key:{key.size()}, value:{value.size()}")

        # [num_heads * num_splits * hidden_size] -> [num_query_groups_per_partition, -1, hidden_size_per_attention_head]
        if conversion_method == "mean":
            key = torch.mean(key.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head]), dim=1, keepdim=True)
            value = torch.mean(value.view([num_query_groups_per_partition, -1, hidden_size_per_attention_head]), dim=1, keepdim=True)
        # elif conversion_method == "first":
        #     key = key.view([-1, hidden_size_per_attention_head])[::num_attention_heads//num_query_groups_per_partition].reshape(-1)
        #     value = value.view([-1, hidden_size_per_attention_head])[::num_attention_heads//num_query_groups_per_partition].reshape(-1)
        # else:  # random
        #     key = torch.randn(num_query_groups_per_partition * hidden_size_per_attention_head)
        #     value = torch.randn(num_query_groups_per_partition * hidden_size_per_attention_head)

        query = query.reshape([num_query_groups_per_partition, -1, hidden_size_per_attention_head])
        encoder[f"layers.{layer}.self_attention.query_key_value.bias"] = torch.cat((query, key, value), dim=1).view(-1)
        print(f"[MHA -> GQA bias] query:{query.size()}, key:{key.size()}, value:{value.size()}")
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
