from collections import namedtuple
from pytest import fixture
from tools.preprocess_data import Encoder

documents = '{"text": "문장이다.\\n 문장이다.\\n 문장이다."}'


@fixture
def args():
    args = namedtuple("args", [])
    args.append_eod = True
    args.append_eos = False
    args.fast_tokenizing = False
    args.json_keys = ["text"]
    args.keep_newlines = False
    args.make_vocab_size_divisible_by = 128
    args.prepend_category = False
    args.prepend_title = False
    args.rank = 0
    args.split_sentences = False
    args.tensor_model_parallel_size = 1
    args.tokenizer_file = "tokenizer/kogpt2.5.0_tokenizer-51200.json"
    args.tokenizer_type = "KoGPTTokenizer"
    args.vocab_file = ""
    return args


def test_encode(args):
    encoder = Encoder(args)
    encoder.initializer()
    encoded = encoder.encode(documents)
    assert [[41460, 30147, 41460, 30147, 41460, 30085, 8]] == encoded[0]["text"]


def test_encode_with_fast_tokenizing(args):
    args.fast_tokenizing = True

    encoder = Encoder(args)
    encoder.initializer()
    encoded = encoder.encode(documents)
    assert [[41460, 30147, 41460, 30147, 41460, 30085, 8]] == encoded[0]["text"]


def test_encode_with_split_sentences(args):
    args.split_sentences = True

    encoder = Encoder(args)
    encoder.initializer()
    encoded = encoder.encode(documents)
    assert [[41460, 30085], [41460, 30085], [41460, 30085, 8]] == encoded[0]["text"]
