import numpy as np
import pandas as pd

from torch.utils.data import Dataset

from megatron import print_rank_0


def build_gpt_subtask_sample(ids, label, end_of_token_index, unique_id):
    """Convert to numpy and return a sample consumed by the batch producer."""

    ids_np = np.array(ids, dtype=np.int64)
    sample = ({'text': ids_np,
               'label': int(label),
               'end_of_token_index': int(end_of_token_index),
               'uid': int(unique_id)})

    return sample

def process_single_datapath(datapath, tokenizer, max_seq_length, pad_id, end_id):

    data = pd.read_csv(datapath, sep='\\t')
    # data = pd.read_csv(datapath, sep='\t', error_bad_lines=False)

    gold_label_int_map = {'entailment': 0, 'contradiction': 1, 'neutral': 2}

    samples = []
    num_samples = 0

    for i, line in data.iterrows():

        try:
            text = line['sentence1'] + ' <unused0> ' + line['sentence2'] + ' <unused1> ' + \
                line['sentence2'] + ' <unused0> ' + line['sentence1'] + ' <unused1> '
        except TypeError:
            # line['sentence2'] 에 NaN 존재
            continue

        label_ids = int(gold_label_int_map[line['gold_label']])

        text_ids = tokenizer.tokenize(text)

        #select end of token index
        end_of_token_index = len(text_ids) -1

        if len(text_ids) < max_seq_length:
            text_ids.extend([pad_id] *(max_seq_length - len(text_ids)))

        else:
            text_ids = text_ids[:max_seq_length]

        samples.append(build_gpt_subtask_sample(text_ids, label_ids, end_of_token_index, num_samples))
        num_samples += 1

    return samples

class KoNLIDataset(Dataset):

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