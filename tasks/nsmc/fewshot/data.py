import os
import numpy as np
import random

from torch.utils.data import Dataset
from typing import List, Tuple, Dict
from collections import Counter

from megatron import print_rank_0
from megatron import get_args


def get_fewshot_label_dict():
    label_dict = {
        0: "부정",
        1: "긍정"
    }
    return label_dict


def build_fewshot_samples(datapath, tokenizer, k, max_seq_length, pad_id, end_id, class_num=2):
    """build fewshot(k) samples given a single datapath"""

    def check_minimum_label_rate(check_list: List, labels: Dict, minimum_rate: float = 0.3):
        """check if a label count is over a minimum rate threshold """
        count = Counter(map(lambda x: int(x.split('\t')[-1]), check_list))
        for label in labels.keys():
            if (count.get(label, 0) / len(check_list)) < minimum_rate:
                return False
        return True

    def build_k_samples(dataset: List, k: int, index: int, seed: int = 1234) -> List:
        """build k sample including the specific data based on the given index"""

        random.seed(seed + index)
        must_have_sample = dataset[index]
        while True:
            k_candidates = random.sample(dataset, k)
            if k < 2:
                break
            if sum([int(sample.split('\t')[0]) == index for sample in k_candidates]) == 0 and \
               check_minimum_label_rate(k_candidates, get_fewshot_label_dict()):
                break

        return k_candidates + [must_have_sample]

    def label_converter(lable_index: int) -> str:
        """convert label index to a string"""
        label_dict = get_fewshot_label_dict()
        return label_dict[lable_index]

    def split_inputs(line: List[str]) -> Tuple[str, str]:
        """spilt inputs"""
        line = line.split('\t')
        return (line[1], line[2])

    args = get_args()

    with open(datapath, "r", encoding="utf-8") as f:
        lines = []
        for line in f:
            lines.append(line.strip())

    samples = []
    samples_ids = []
    num_samples = 0
    for idx, line in enumerate(lines[1:]):

        k_samples = build_k_samples(lines[1:], k, idx)
        for class_id in range(class_num):

            converted_target_text_label = label_converter(class_id)

            text_ids = []
            text = ''
            for ex_id, example in enumerate(k_samples):

                text_a, text_label = split_inputs(example)
                converted_text_label = label_converter(int(text_label))

                sep1 = '질문) '
                q1 = text_a + '\n'
                sep2 = '감정) '

                q1_ids = tokenizer.tokenize(q1)
                sep1_ids = tokenizer.tokenize(sep1)
                sep2_ids = tokenizer.tokenize(sep2)

                if ex_id == len(k_samples) - 1:
                    tok_text_label = converted_target_text_label
                    tok_text_label_ids = tokenizer.tokenize(tok_text_label)
                    label_ids = int(text_label)  # real tartget label
                else:
                    tok_text_label = converted_text_label + '\n'
                    tok_text_label_ids = tokenizer.tokenize(tok_text_label)

                text += sep1 + q1 + sep2 + tok_text_label
                text_ids += sep1_ids + q1_ids + sep2_ids + tok_text_label_ids

                end_of_token_index = min(len(text_ids), max_seq_length) - 1
                assert end_of_token_index > 0

                if ex_id == len(k_samples) - 1:
                    if len(text_ids) < max_seq_length:
                        text_ids.extend([pad_id] * (max_seq_length - len(text_ids)))
                    else:
                        text_ids = text_ids[:max_seq_length]

            samples.append(text)
            samples_ids.append(build_gpt_subtask_sample_fewshot(text_ids, label_ids, end_of_token_index, num_samples, class_id))
        num_samples += 1

    # save k-samples to a file
    label_dict = get_fewshot_label_dict()
    max_length_label = len(max(list(label_dict.values()), key=len))
    os.makedirs(os.path.dirname(args.sample_input_file), exist_ok=True)
    if args.sample_input_file:
        with open(args.sample_input_file, 'w') as out:
            samples_for_generation = samples[::len(label_dict)]
            for sample in samples_for_generation:
                for label in label_dict.values():
                    if label in sample[-max_length_label:]:
                        out.write(sample[: -len(label)] + '\n\n')
                        continue

    print_rank_0(f"> Fewshot({k}) Example")
    print_rank_0([samples[0][: -len(label)] for label in label_dict.values() if label in samples[0][-max_length_label:]][0])

    return samples_ids, samples


class NSMCFewShotDataset(Dataset):

    def __init__(self, dataset_name, datapath, tokenizer, max_seq_length=1024, end_token='</d>', pad_token='<pad>', k=5):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        end_id = self.tokenizer.tokenizer.token_to_id(end_token)
        pad_id = self.tokenizer.tokenizer.token_to_id(pad_token)
        class_num = len(get_fewshot_label_dict())

        self.samples, _ = build_fewshot_samples(datapath, tokenizer, k, max_seq_length, pad_id, end_id, class_num)

        print_rank_0('  >> total number of samples: {}'.format(
            len(self.samples)))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)


def build_gpt_subtask_sample_fewshot(ids, label, end_of_token_index, unique_id, class_id):
    """Convert to numpy and return a sample consumed by the batch producer."""

    ids_np = np.array(ids, dtype=np.int64)
    sample = ({'text': ids_np,
               'label': int(label),
               'end_of_token_index': int(end_of_token_index),
               'uid': int(unique_id),
               'cid': int(class_id)})

    return sample
