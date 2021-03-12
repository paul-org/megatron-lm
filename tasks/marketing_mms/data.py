from copy import deepcopy
import numpy as np
import pandas as pd

from torch.utils.data import Dataset

from megatron import print_rank_0


def build_gpt_subtask_sample(ids, label, end_of_token_index, unique_id):
    """Convert to numpy and return a sample consumed by the batch producer."""

    ids_np = np.array(ids, dtype=np.int64)
    label_np = np.array(label, dtype=np.int64)
    sample = ({'text': ids_np,
               'label': label_np,
               'end_of_token_index': int(end_of_token_index),
               'uid': int(unique_id)})

    return sample

def process_single_datapath(datapath, tokenizer, max_seq_length, pad_id, end_id):
    ignore_idx = tokenizer.eod_id
    max_seq_length += 1

    data = pd.read_csv(datapath, sep=',')

    samples = []
    num_samples = 0

    # forward, reverse
    for idx in range(2):
        for i, line in data.iterrows():
            # forward
            if idx == 0:
                text_a = line['input']
                text_b = line['output']
                sep1 = tokenizer.tokenize('<unused0>')
                sep2 = tokenizer.tokenize('<unused2>')
            # reverse
            else:
                text_a = line['output']
                text_b = line['input']
                sep1 = tokenizer.tokenize('<unused1>')
                sep2 = tokenizer.tokenize('<unused2>')

            if text_a == "" or text_b == "":
                continue

            q1_ids = tokenizer.tokenize(text_a)
            q2_ids = tokenizer.tokenize(text_b)

            text_ids = q1_ids + sep1 + q2_ids + sep2

            #select end of token index
            if len(text_ids) < max_seq_length:
                text_ids.extend([ignore_idx] * (max_seq_length - len(text_ids)))
            else:
                text_ids = text_ids[:max_seq_length]
            end_of_token_index = min(len(text_ids), max_seq_length) - 1
            assert end_of_token_index > 0

            #select context
            ctx_len = len(q1_ids) + len(sep1)
            if ctx_len > max_seq_length:
                print_rank_0('warning: ctx_len > max_seq_length')
                continue

            label_ids = deepcopy(text_ids)
            label_ids[:ctx_len] =  [ignore_idx for i in range(ctx_len)]

            samples.append(build_gpt_subtask_sample(text_ids[:-1], label_ids[1:], end_of_token_index, num_samples))
            num_samples += 1

    return samples


class MMSDataset(Dataset):

    def __init__(self, dataset_name, datapath, tokenizer, max_seq_length=1024, end_token='</d>', pad_token = '<pad>'):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        end_id = self.tokenizer.tokenizer.token_to_id(end_token)
        pad_id = self.tokenizer.tokenizer.token_to_id(pad_token)

        self.samples = process_single_datapath(datapath, tokenizer, max_seq_length, pad_id, end_id)

        print_rank_0('  >> total number of samples: {}'.format(
            len(self.samples)))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)