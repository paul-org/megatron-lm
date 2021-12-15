import json
import numpy as np
import re

from multiprocessing import Pool
from functools import partial
from torch.utils.data import Dataset

from megatron import print_rank_0


def build_gpt_subtask_sample(ids, loss_mask, end_of_token_index, unique_id):
    """Convert to numpy and return a sample consumed by the batch producer."""

    ids_np = np.array(ids, dtype=np.int64)
    loss_mask = np.array(loss_mask, dtype=np.int64)
    sample = {
        'text': ids_np,
        'loss_mask': loss_mask,
        'end_of_token_index': int(end_of_token_index),
        'uid': int(unique_id),
    }

    return sample


def process_single_session(
    doc,
    tokenizer,
    max_seq_length,
    sep,
    speaker_id_regex,
    target_speaker_id,
):
    session = doc['text'].split('\n')

    ignore_idx = tokenizer.eod_id
    input_ids, loss_mask = [], []
    
    for idx, utter in enumerate(session):
        for regex in speaker_id_regex:
            utter = re.sub(regex, target_speaker_id[idx % 2], utter)

        input_ids += tokenizer.tokenize(utter)
        loss_mask += [0 if idx % 2 == 0 else 1] * len(tokenizer.tokenize(utter))
        
        input_ids += tokenizer.tokenize(sep)
        loss_mask += [0 if idx % 2 == 0 else 1]
        
    input_ids += [tokenizer.eod]
    loss_mask += [1]
        
    assert len(input_ids) == len(loss_mask), '%d != %d' % (len(input_ids), len(loss_mask))

    end_of_token_index = min(len(input_ids), max_seq_length) - 1
    assert end_of_token_index > 0

    if len(input_ids) < max_seq_length:
        input_ids.extend([ignore_idx] * (max_seq_length - len(input_ids)))
        loss_mask.extend([0] * (max_seq_length - len(loss_mask)))
    else:
        input_ids = input_ids[:max_seq_length]
        loss_mask = loss_mask[:max_seq_length]

    sample = build_gpt_subtask_sample(
        input_ids,
        loss_mask,
        end_of_token_index,
        0
    )
    
    return sample


def process_single_datapath(
    datapath,
    tokenizer,
    max_seq_length,
    pad_id,
    sep='<unused0>',
    speaker_id_regex=[
        '^화자[0-9]:\s',
        '^[0-9]0대\s(남|여)성:\s',
        '^챗봇:\s',
    ],
    target_speaker_id=[
        "화자1: ",
        "화자2: ",
    ],
    num_workers=2,
):
    assert len(target_speaker_id) == 2, "You need to specify proper target speaker ID."
    max_seq_length += 1

    docs = []
    with open(datapath, "r", encoding="utf-8") as f:
        for line in f.read().splitlines():
            doc = json.loads(line)
            if '화자3' not in line:
                docs.append(doc)

    with Pool(processes=num_workers) as p:
        func = partial(
            process_single_session,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            sep=sep,
            speaker_id_regex=speaker_id_regex,
            target_speaker_id=target_speaker_id,
        )
        samples = p.map(func, docs)
        
    for i, sample in enumerate(samples):
        sample['uid'] = i

    return samples


class DialogueDataset(Dataset):

    def __init__(
        self,
        dataset_name,
        datapath,
        tokenizer,
        max_seq_length=1024,
        pad_token='<pad>',
        target_speaker_id=[
            "화자1: ",
            "화자2: ",
        ],
        num_workers=2,
    ):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.ignore_idx = self.tokenizer.eod_id
        pad_id = self.tokenizer.tokenizer.token_to_id(pad_token)

        self.samples = process_single_datapath(
            datapath,
            tokenizer,
            max_seq_length,
            pad_id,
            target_speaker_id=target_speaker_id,
            num_workers=num_workers,
        )

        print_rank_0('  >> total number of samples: {}'.format(
            len(self.samples)))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)
