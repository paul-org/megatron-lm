from collections import namedtuple
from tools.preprocess_data import Encoder


documents = '{"text": "문장이다.\\n 문장이다.\\n 문장이다."}'

args = namedtuple('args', ['json_keys', 'split_sentences', 'split_paragraphs', 'keep_newlines', 'prepend_category', 'prepend_title'])
args.append_eod = True
args.append_eos = False
args.json_keys = ['text']
args.keep_newlines = False
args.make_vocab_size_divisible_by = 128
args.prepend_category = False
args.prepend_title = False
args.rank = 0
args.tensor_model_parallel_size = 1
args.tokenizer_file = "tools/kogpt2.5.0_tokenizer-51200.json"
args.tokenizer_type = "KoGPTTokenizer"
args.vocab_file = ""


def test_encode_paragraphs():
    args.split_paragraphs = True
    args.split_sentences = False

    encoder = Encoder(args)
    encoder.initializer()
    encoded = encoder.encode(documents)
    assert [[41460, 30147, 41460, 30147, 41460, 30085, 8]] == encoded[0]['text']


def test_encode_sentences():
    args.split_paragraphs = False
    args.split_sentences = True

    encoder = Encoder(args)
    encoder.initializer()
    encoded = encoder.encode(documents)
    assert [[41460, 30085], [41460, 30085], [41460, 30085, 8]] == encoded[0]['text']
