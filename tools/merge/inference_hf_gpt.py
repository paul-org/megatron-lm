import argparse
import torch
from transformers import GPT2LMHeadModel
from megatron.tokenizer.tokenizer import _KoGPTTokenizer as KoGPTTokenizer


def main():
    # Create the argument parser.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tok_path",
        type=str,
        default="tokenizer/kogpt_2021.8.6_tokenizer-102400.json",
        help="tokenizer path",
    )
    parser.add_argument(
        "--hf_model_path",
        type=str,
        default="checkpoints/gpt3_1B_0.1.6/pp_merged/merged/iter_0095980/mp_rank_00/",
        help="Path to the ZIP file containing the checkpoint",
    )
    args = parser.parse_args()
    tok = KoGPTTokenizer(args.tok_path, 0)
    model = GPT2LMHeadModel.from_pretrained(args.hf_model_path)
    model.eval()

    inputs = torch.tensor([tok.tokenize("오늘 날씨")])
    res = model.generate(
        inputs,
        max_length=32,
        do_sample=True,
        top_p=0.9,
        temperature=1.0,
        use_cache=True,
    )
    print(tok.detokenize(res[0].tolist()))


if __name__ == "__main__":
    main()
