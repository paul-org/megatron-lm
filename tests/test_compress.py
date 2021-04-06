from megatron.text_generation_utils import compress


def test_compress():
    sample = [
        "첫째 샘플 첫째 문장입니다.\n",
        "첫째 샘플 둘째 문장입니다.\n",
        "\n",
        "둘째 샘플 단일 문장입니다.\n",
        "\n",
        "셋째 샘플 첫째 문장입니다.\n",
        "셋째 샘플 둘째 문장입니다.",
    ]

    assert 4 == len(compress(sample))
