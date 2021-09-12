import json
from tasks_kogpt.utils.dataframe_util import DataframeUtil
import numpy as np

from torch.utils.data import Dataset

from megatron import print_rank_0

def build_gpt_subtask_sample(ids, end_of_token_index, unique_id):
    """Convert to numpy and return a sample consumed by the batch producer."""

    ids_np = np.array(ids, dtype=np.int64)
    sample = ({'text': ids_np,
               'end_of_token_index': int(end_of_token_index),
               'uid': int(unique_id)})

    return sample

def process_single_datapath(datapath, tokenizer, max_seq_length, pad_id, task_type):
    ignore_idx = tokenizer.eod_id
    max_seq_length += 1

    docs = []
    with open(datapath, "r", encoding="utf-8") as f:
        for line in f.read().splitlines():
            doc = json.loads(line)
            docs.append(doc)

    samples = []
    num_samples = 0

    if task_type == 'abstractive':
        summary_index = 'abstractive_summary'
    elif task_type == 'extractive':
        summary_index = 'extractive_summary'

    for (i, doc) in enumerate(docs):
        article = ' '.join(doc['original_article']).strip()
        summary_doc = doc[summary_index]
        if summary_index == 'extractive_summary':
            summary_doc = ' '.join(summary_doc).strip()

        article_ids = tokenizer.tokenize(article)
        summary_ids = tokenizer.tokenize(summary_doc)
        sep1 = tokenizer.tokenize('<unused0>')
        text_ids = article_ids + sep1 + summary_ids

        end_of_token_index = min(len(text_ids), max_seq_length) - 1
        assert end_of_token_index > 0

        if len(text_ids) < max_seq_length:
            text_ids.extend([ignore_idx] * (max_seq_length - len(text_ids)))
        else:
            text_ids = text_ids[:max_seq_length]

        samples.append(build_gpt_subtask_sample(text_ids, end_of_token_index, num_samples))
        num_samples += 1

    return samples

class SummaryDataset(Dataset):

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
