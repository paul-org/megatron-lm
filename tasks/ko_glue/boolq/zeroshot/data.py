import numpy as np
import pandas as pd

from torch.utils.data import Dataset
from typing import List, Tuple

from megatron import print_rank_0


def process_single_datapath_zero(datapath, tokenizer, max_seq_length, pad_id, end_id):
    """process single datapath"""

    def split_inputs(line: List[str]) -> Tuple[str, str, str]:
        """spilt inputs"""
        line = line.split('\t')
        return (line[3], line[4], line[5])

    def print_sample(line: List[str]) -> None:
        """print sample"""
        text_a, text_b, label = split_inputs(line)
        print_rank_0(text_a)
        print_rank_0(text_b)
        print_rank_0(label)

    with open(datapath, "r", encoding="utf-8") as f:
        lines = []
        for line in f:
            lines.append(line.strip())

    # check
    print_sample(lines[1])

    samples = []
    num_samples = 0

    for (i, line) in enumerate(lines[1:]):
        text_a, text_b, label = split_inputs(line)

        if text_a == "" or text_b == "":
            continue

        for class_id in range(2):
            if class_id == 0:
                text_label = '아니요.'
            else:
                text_label = '예.'

            q1_ids = tokenizer.tokenize(text_a + '\n')
            sep1 = tokenizer.tokenize('질문 : ')
            q2_ids = tokenizer.tokenize(text_b + '\n')
            sep2 = tokenizer.tokenize('답변 : ')
            tok_text_label = tokenizer.tokenize(text_label)

            label_ids = int(label)

            text_ids = q1_ids + sep1 + q2_ids + sep2 + tok_text_label

            end_of_token_index = min(len(text_ids), max_seq_length) - 1
            assert end_of_token_index > 0

            if len(text_ids) < max_seq_length:
                text_ids.extend([pad_id] * (max_seq_length - len(text_ids)))
            else:
                text_ids = text_ids[ :max_seq_length]

            samples.append(build_gpt_subtask_sample_zero(text_ids, label_ids, end_of_token_index, num_samples, class_id))
        num_samples += 1

    return samples


class BoolQZeroDataset(Dataset):

    def __init__(self, dataset_name, datapath, tokenizer, max_seq_length=1024, end_token='</d>', pad_token = '<pad>'):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        end_id = self.tokenizer.tokenizer.token_to_id(end_token)
        pad_id = self.tokenizer.tokenizer.token_to_id(pad_token)

        self.samples = process_single_datapath_zero(datapath, tokenizer, max_seq_length, pad_id, end_id)

        print_rank_0('  >> total number of samples: {}'.format(
            len(self.samples)))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)

def build_gpt_subtask_sample_zero(ids, label, end_of_token_index, unique_id, class_id):
    """Convert to numpy and return a sample consumed by the batch producer."""

    ids_np = np.array(ids, dtype=np.int64)
    sample = ({'text': ids_np,
               'label': int(label),
               'end_of_token_index': int(end_of_token_index),
               'uid': int(unique_id),
               'cid': int(class_id)})

    return sample
