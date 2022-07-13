import sys
import json

from transformers import GPT2Config

HF_PARAM_MAP = {
    "n_layer":  "LAYER_NUM",
    "n_embd":   "HIDDEN_SIZE",
    "n_head":   "NUM_ATTENTION_HEADS",
}


def read_sh_config(fn):
    config = {}

    with open(fn, 'r') as f:
        for line in f.readlines():
            if line.strip() != "" and line.strip()[0] != '#':
                var_name = line.strip().split('=')[0]
                var_value = int(line.strip().split('=')[1])
                model_size = var_name.split('_')[-1]
                var_name = '_'.join(var_name.split('_')[:-1])

                if config.get(model_size) is not None:
                    config[model_size][var_name] = var_value
                else:
                    config[model_size] = {
                        var_name: var_value
                    }

    print(config)

    return config


def get_hf_config(target_size_config):
    config = GPT2Config(
        n_embd=target_size_config[HF_PARAM_MAP['n_embd']],
        n_layer=target_size_config[HF_PARAM_MAP['n_layer']],
        n_head=target_size_config[HF_PARAM_MAP['n_head']],
        vocab_size=102400,
        n_positions=1024,
        n_ctx=1024,
        activation_function="gelu_new",
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        summary_type="cls_index",
        summary_use_proj=True,
        summary_activation=None,
        summary_proj_to_labels=True,
        summary_first_dropout=0.1,
        scale_attn_weights=True,
        gradient_checkpointing=False,
        use_cache=True,
        bos_token_id=0,
        pad_token_id=3,
        eos_token_id=1,
    )

    return config


def main(input_fn, output_fn, target_size):
    config = read_sh_config(input_fn)
    hf_config = get_hf_config(config[target_size])

    hf_config.to_json_file(output_fn)


if __name__ == '__main__':
    input_fn = sys.argv[1]
    output_fn = sys.argv[2]
    target_size = sys.argv[3]

    main(input_fn, output_fn, target_size)
