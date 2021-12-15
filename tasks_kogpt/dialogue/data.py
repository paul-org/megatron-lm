import json
from tasks_kogpt.utils.dataframe_util import DataframeUtil
import numpy as np

from torch.utils.data import Dataset

from megatron import print_rank_0


def build_gpt_subtask_sample(ids, loss_mask, end_of_token_index, unique_id):
    """Convert to numpy and return a sample consumed by the batch producer."""

    ids_np = np.array(ids, dtype=np.int64)
    loss_mask = np.array(loss_mask, dtype=np.int64)
    sample = ({'text': ids_np,
               'loss_mask': loss_mask,
               'end_of_token_index': int(end_of_token_index),
               'uid': int(unique_id)})

    return sample


def read_json(fn, target_key='text', remove_target='화자3'):
    texts = []

    with open(fn) as f:
        for line in f.readlines():
            if line.strip() != '':
                text = json.loads(line.strip())[target_key]
                if remove_target not in text:
                    texts += [text]

    return texts


def process_single_datapath(datapath, tokenizer, max_seq_length, pad_id, task_type):
    ignore_idx = tokenizer.eod_id
    max_seq_length += 1

    docs = []
    with open(datapath, "r", encoding="utf-8") as f:
        for line in f.read().splitlines():
            doc = json.loads(line)
            if '화자3' not in line:
                docs.append(doc)

    samples = []
    num_samples = 0

    for (i, doc) in enumerate(docs):
        session = doc['text'].split('\n')
        sep = '<unused0>'
        tmp_input_ids = tokenizer.tokenize(sep.join(session))
        input_ids = []
        loss_mask = []
        for idx, utter in enumerate(session):
            input_ids += tokenizer.tokenize(utter)
            loss_mask += [0 if idx % 2 == 0 else 1] * len(tokenizer.tokenize(utter))

            if idx < len(session) - 1:
                input_ids += tokenizer.tokenize(sep)
                loss_mask += [0 if idx % 2 == 0 else 1]
        
        assert tmp_input_ids == input_ids
        assert len(input_ids) == len(loss_mask), '%d != %d' % (len(input_ids), len(loss_mask))

        end_of_token_index = min(len(input_ids), max_seq_length) - 1
        assert end_of_token_index > 0

        if len(input_ids) < max_seq_length:
            input_ids.extend([ignore_idx] * (max_seq_length - len(input_ids)))
            loss_mask.extend([1] * (max_seq_length - len(loss_mask)))
        else:
            input_ids = input_ids[:max_seq_length]
            loss_mask = loss_mask[:max_seq_length]

        samples.append(build_gpt_subtask_sample(
            input_ids,
            loss_mask,
            end_of_token_index,
            num_samples,
        ))
        num_samples += 1

    return samples


class DialogueDataset(Dataset):

    def __init__(self, dataset_name, datapath, tokenizer, max_seq_length=1024, pad_token = '<pad>', task_type=None):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.task_type = task_type
        pad_id = self.tokenizer.tokenizer.token_to_id(pad_token)

        self.samples = process_single_datapath(datapath, tokenizer, max_seq_length, pad_id, task_type)

        print_rank_0('  >> total number of samples: {}'.format(
            len(self.samples)))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)
