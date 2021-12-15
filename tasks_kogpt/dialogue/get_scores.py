import os
import json
import re

# from nltk.translate.bleu_score import sentence_bleu
# from nltk.translate.bleu_score import corpus_bleu

import numpy as np
import torch
from torch.utils.data import Dataset

from megatron import get_args
from megatron import print_rank_0
from megatron import get_tokenizer
from megatron import mpu

from tasks_kogpt.utils.metric_file import MetricFile
from megatron.text_generation_utils import generate


def build_gpt_subtask_sample(
    context,
    context_ids,
    label,
    label_ids,
    unique_id,
):
    context_ids = np.array(context_ids, dtype=np.int64)
    label_ids = np.array(label_ids, dtype=np.int64)

    sample = {
        'uid': int(unique_id),
        'context': context,
        'context_ids': context_ids,
        'label': label,
        'label_ids': label_ids,
    }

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
):
    ignore_idx = tokenizer.eod_id
    max_seq_length += 1

    docs = []
    with open(datapath, "r", encoding="utf-8") as f:
        for line in f.read().splitlines():
            doc = json.loads(line)
            if '화자3' not in line:
                docs.append(doc)

    samples = []
    cnt = 0
    human_speaker_id = target_speaker_id[0]

    for i, doc in enumerate(docs):
        session = doc['text'].split('\n')

        for idx, utter in enumerate(session):
            for regex in speaker_id_regex:
                # session[idx] = re.sub(regex, '<unused%d>' % ((idx % 2) + 1), session[idx])
                utter = re.sub(regex, target_speaker_id[idx % 2], utter)

        # Each utterence from 2nd speaker becomes label.
        for j in range(1, len(session), 2):
            context = sep.join(session[:j]) + sep + session[j][:len(human_speaker_id.strip())]
            label = session[j][len(human_speaker_id.strip()):]
            
            context_ids = tokenizer.tokenize(context)
            label_ids = tokenizer.tokenize(label)

            end_of_token_index = min(len(context_ids), max_seq_length) - 1
            assert end_of_token_index > 0

            samples += [build_gpt_subtask_sample(
                context,
                context_ids,
                label,
                label_ids,
                cnt,
            )]
            cnt += 1

    return samples


class DialogueEvaluationDataset(Dataset):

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
    ):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        pad_id = self.tokenizer.tokenizer.token_to_id(pad_token)

        self.samples = process_single_datapath(
            datapath,
            tokenizer,
            max_seq_length,
            pad_id,
            target_speaker_id=target_speaker_id,
        )

        print_rank_0('  >> total number of samples: {}'.format(
            len(self.samples)))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)


def valid_bleu_metrics_func_provider():
    """Privde metrics callback function."""
    args = get_args()
    tokenizer = get_tokenizer()

    def single_dataset_provider(datapath):
        return DialogueEvaluationDataset(
            'dialogue_valid_metric',
            args.valid_data[0],
            tokenizer,
            args.seq_length,
            target_speaker_id=[
                args.speaker_id1,
                args.speaker_id2,
            ],
        )

    return dialogue_eval_func_provider(single_dataset_provider)


def dialogue_eval_func_provider(single_dataset_provider):
    """Provide function that calculates ppl"""
    args = get_args()

    # Build dataloaders.
    datapaths = args.valid_data
    datasets = []
    for datapath in datapaths:
        dataset = single_dataset_provider(datapath)
        datasets += [(
            dataset.dataset_name,
            dataset,
        )]

    def metrics_func(model, epoch, output_predictions=False):
        print_rank_0('calculating metrics ...')

        if output_predictions:
            assert mpu.get_data_parallel_world_size() == 1
            named_predictions = []
            names = "predictions"
        for name, dataset in datasets:
            output = calculate_metric_scores(
                name, model, dataset, epoch, output_predictions
            )

    return metrics_func


def _batch_generator(dataset):
    args = get_args()
    batch = []
    for sample in dataset:
        if (
                mpu.is_pipeline_first_stage()
                and mpu.get_tensor_model_parallel_rank() == 0
        ):
            context_length, context, label = len(sample["context_ids"]), sample['context'], sample['label']
        else:
            context_length, context, label = len(sample["context_ids"]), "", ""

        if context_length >= args.seq_length:
            # check this for all rank for prevent starvation
            print_rank_0(
                f"\nContext length {context_length}"
                "\nPlease give smaller context. the context is longer than sequence length"
            )
            continue

        context = context.strip()
        label = label.strip()
        batch.append((context_length, context, label))
        if len(batch) >= args.micro_batch_size:
            context_length_list, context_list, label_list = zip(*batch)
            yield list(context_length_list), list(context_list), list(label_list)
            batch = []

    if batch:
        # yield last batch
        context_length_list, context_list, label_list = zip(*batch)
        yield list(context_length_list), list(context_list), list(label_list)


def calculate_metric_scores(name, model, dataset, epoch, output_predictions):
    """Calculate correct over total answers and return prediction if the
    `output_predictions` is true."""
    args = get_args()
    tokenizer = get_tokenizer()

    sep_id = tokenizer.tokenize('<unused0>')[0]
    args.eos_id = sep_id

    #max_label_token_len = max([len(_data['label_ids']) for _data in dataset])

    # args setting for text generation
    # fix : batch processing is work well,
    # for test this,
    # run args.micro_batch_size = 1 vs args.micro_batch_size = 16
    # with '--greedy' option (if batch enabled, sampling random state will changed)
    # and get diff of two result.

    #args.micro_batch_size = 1  # micro batch size should be 1 for text generation

    origin_batch_size = args.micro_batch_size
    args.micro_batch_size *= 4  # maybe work, GPU memory will OK because this processing has no gradients. 

    model = model[0]

    if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
        if args.sample_output_file:
            os.makedirs(os.path.dirname(args.sample_output_file), exist_ok=True)
            fname_out = open(args.sample_output_file, "w+")

    context_list = []
    pred_tokens_list, label_tokens_list = [], []
    pred_list, label_list = [], []

    model.eval()
    with torch.no_grad():
        all_length = len(dataset)
        proceed = 0

        for iter_idx, batch in enumerate(_batch_generator(dataset)):
            context_length_arr, raw_text_arr, label_arr = batch
            decode_tokens_arr = generate(model, raw_text_arr, args.seq_length)

            if (
                mpu.get_tensor_model_parallel_rank() == 0
                and mpu.is_pipeline_first_stage()
            ):
                assert decode_tokens_arr is not None
                decode_tokens_arr = decode_tokens_arr[-1]
                assert len(decode_tokens_arr) == len(raw_text_arr)

                for decode_token, context_length, raw_text, label in zip(decode_tokens_arr,
                                                                         context_length_arr,
                                                                         raw_text_arr,
                                                                         label_arr):
                    try:
                        sep_idx = context_length + decode_token[context_length:].index(sep_id)
                    except ValueError:
                        sep_idx = len(decode_token)

                    decode_token = decode_token[context_length:sep_idx]
                    prediction = tokenizer.detokenize(decode_token).strip()

                    context_list += [raw_text]
                    label_tokens_list += [tokenizer.tokenize(label)]
                    pred_tokens_list += [decode_token]
                    label_list += [label]
                    pred_list += [prediction]

                    print('CONTEXT:', raw_text)
                    print('REF:', label)
                    print('HYP:', prediction)

                proceed += len(raw_text_arr)
                progress = proceed / all_length

        args.micro_batch_size = origin_batch_size

        if mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_first_stage():
            refs, hyps = [], []
            for idx, (label_tokens, pred_tokens) in enumerate(zip(label_tokens_list, pred_tokens_list)):
                ref = [list(map(str, label_tokens))]
                hyp = list(map(str, pred_tokens))

                refs += [ref]
                hyps += [hyp]

            results = []
            for context, label, pred in zip(context_list, label_list, pred_list):
                results += [{
                    'CONTEXT': context,
                    'REF': label,
                    'HYP': pred,
                }]
            results = {
                'RESULT': results,
            }

            dir_path = args.save if args.save is not None else '.'
            with open(dir_path + '/test_result.json', 'w') as f:
                f.write(json.dumps(
                    results,
                    indent=4,
                    ensure_ascii=False,
                ))
