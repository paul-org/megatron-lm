import itertools

MODEL_SIZE_LIST = ["125M", "1B", "8B", "18B", "39B"]

DATSET2TASKS = {
    "kobest": [
        "kobest_boolq",
        "kobest_nsmc",
        "kobest_copa",
        "kobest_hellaswag",
        "kobest_sau",
        "kobest_sentineg",
        "kobest_wic",
    ],
    "klue": [
        "klue_mrc",
        "klue_nli",
        "klue_re",
        "klue_sts",
        "klue_ynat",
    ],
    "koglue": [
        "cola",
        "kornli",
        "korsts",
        "nsmc",
        "paws",
        "qpairs",
        "semi_auto_eval",
    ],
    "dialogue": [
        "dialogue",
    ],
    "korquad": [
        "korquad",
    ],
    "mmlu": [
        "mmlu",
    ],
    "custom": [
        # "dacon_sum",  # not implemented
        # "sk_marketing_mms",  # not implemented
        # "mmlu",
        "sft",
    ],
}
TASKS = list(itertools.chain(*[DATSET2TASKS[t] for t in DATSET2TASKS.keys()]))

CATEGORY2TASKS = {
    "fewshot_gen": [
        "kobest_boolq",
        "kobest_nsmc",
        "kobest_sentineg",
        "kobest_wic",
    ],
    "fewshot": [
        "klue_nli",
        "klue_re",
        "klue_ynat",
        "kobest_boolq",
        "kobest_copa",
        "kobest_hellaswag",
        "kobest_sentineg",
        "kobest_wic",
        "mmlu",
    ],
    "text_classification": [
        "cola",
        "klue_nli",
        "klue_re",
        "klue_ynat",
        "kobest_boolq",
        "kobest_copa",
        "kobest_nsmc",
        "kobest_sau",
        "kobest_sentineg",
        "kobest_wic",
        "kornli",
        "nsmc",
        "paws",
        "qpairs",
    ],
    "text_generation": [
        "klue_mrc",
        "sft",
        "korquad",
        "mmlu",
        # "dacon_sum",  # not implemented
        # "sk_marketing_mms",  # not implemented
    ],
    "text_similarity": [
        "klue_sts",
        "korsts",
    ],
    "multiple_choice": [
        "kobest_hellaswag",
        # "mmlu",
    ]
}
