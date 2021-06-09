import torch
from megatron.tokenizer.tokenizer import AbstractTokenizer


class TokenizerUtil(object):
    def __init__(self, tokenizer: AbstractTokenizer):
        self.tokenizer = tokenizer

    def __detokenize_1d(self, token):
        pad_id = self.tokenizer.tokenizer.token_to_id("<pad>")
        tokens_wo_pad = token[token != pad_id].tolist()
        return self.tokenizer.detokenize(tokens_wo_pad)

    def detokenize_wo_pad(self, tokens: torch.Tensor, sep="\n\n"):
        if tokens.ndim == 1:
            return self.__detokenize_1d(tokens)
        elif tokens.ndim == 2:
            return sep.join([self.__detokenize_1d(token) for token in tokens]) + sep
        else:
            raise NotImplementedError
