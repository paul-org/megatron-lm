import os
import json
import re
from collections import OrderedDict

from nltk.translate.bleu_score import sentence_bleu
from nltk.translate.bleu_score import corpus_bleu

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import torch
from torch.utils.data import Dataset

from megatron import get_args
from megatron import print_rank_0
from megatron import print_rank_last
from megatron import get_tokenizer
from megatron import mpu

from tasks_kogpt.utils.metric_file import MetricFile
from megatron.text_generation_utils import get_token_stream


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
        'context': context,
        'context_ids': context_ids,
        'label': label,
        'label_ids': label_ids,
        'uid': int(unique_id),
    }

    return sample


def process_single_datapath(
    datapath,
    tokenizer,
    max_seq_length,
    pad_id,
    sep='<unused0>',
    speaker_id_regex=[
        '화자[0-9]:\s',
        '[1-9]0대\s(남|여)성:\s'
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

    for i, doc in enumerate(docs):
        session = doc['text'].split('\n')

        for idx in range(len(session)):
            for regex in speaker_id_regex:
                session[idx] = re.sub(regex, '<unused%d>' % ((idx % 2) + 1), session[idx])
                # session[idx] = re.sub(regex, '<user>' if idx % 2 == 0 else '<agent>', session[idx])

        # Each utterence from 2nd speaker becomes label.
        for j in range(1, len(session), 2):
            context = sep.join(session[:j]) + sep
            label = session[j]
            
            context_ids = tokenizer.tokenize(context)
            label_ids = tokenizer.tokenize(label)

            end_of_token_index = min(len(context_ids), max_seq_length) - 1
            assert end_of_token_index > 0

            # This data cannot be collated, because we commentized below lines.
            #
            # if len(context_ids) < max_seq_length:
            #     context_ids.extend([ignore_idx] * (max_seq_length - len(context_ids)))
            # else:
            #     context_ids = context_ids[:max_seq_length]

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
        )

        print_rank_0('  >> total number of samples: {}'.format(
            len(self.samples)))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)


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


def calculate_metric_scores(name, model, dataset, epoch, output_predictions):
    """Calculate correct over total answers and return prediction if the
    `output_predictions` is true."""
    args = get_args()
    tokenizer = get_tokenizer()

    max_label_token_len = max([len(_data['label']) for _data in dataset])

    # args setting for text generation
    args.out_seq_length = max_label_token_len
    args.micro_batch_size = 1  # micro batch size should be 1 for text generation

    model = model[0]

    if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
        input_pos = 0
        if args.sample_output_file:
            os.makedirs(os.path.dirname(args.sample_output_file), exist_ok=True)
            fname_out = open(args.sample_output_file, "w+")

    context_list = []
    pred_tokens_list, label_tokens_list = [], []
    pred_list, label_list = [], []

    model.eval()
    with torch.no_grad():
        for data_idx in range(len(dataset)):
            terminate_runs = 0
            raw_text_len = 0

            if (
                mpu.is_pipeline_first_stage()
                and mpu.get_tensor_model_parallel_rank() == 0
            ):
                raw_text = dataset[data_idx]["context"]
                input_pos += 1
                raw_text_len = len(raw_text)
                context_tokens = tokenizer.tokenize(raw_text)
                context_length = len(context_tokens)

                if context_length >= args.seq_length:
                    print(
                        "\nContext length",
                        context_length,
                        "\nPlease give smaller context. the context is longer than sequence length",
                        flush=True,
                    )
                    continue
            else:
                context_tokens = tokenizer.tokenize("EMPTY TEXT")
                context_length = 0

            input_info = [terminate_runs, raw_text_len, context_length]
            input_info_tensor = torch.cuda.LongTensor(input_info)
            torch.distributed.all_reduce(
                input_info_tensor, group=mpu.get_model_parallel_group()
            )
            terminate_runs = input_info_tensor[0].item()
            raw_text_len = input_info_tensor[1].item()
            context_length = input_info_tensor[2].item()

            # For pipeline parallel we send context tokens to other stages
            # so they get the lengths correct
            if (
                mpu.get_tensor_model_parallel_rank() == 0
                and args.pipeline_model_parallel_size > 1
            ):
                if mpu.is_pipeline_first_stage():
                    src = mpu.get_pipeline_model_parallel_first_rank()
                    group = mpu.get_pipeline_model_parallel_group()
                    context_tokens_tensor = torch.cuda.LongTensor(context_tokens)
                    torch.distributed.broadcast(context_tokens_tensor, src, group)
                else:
                    src = mpu.get_pipeline_model_parallel_first_rank()
                    group = mpu.get_pipeline_model_parallel_group()
                    context_tokens_tensor = torch.empty(
                        context_length,
                        dtype=torch.int64,
                        device=torch.device("cuda"),
                    )
                    torch.distributed.broadcast(context_tokens_tensor, src, group)
                    context_tokens = context_tokens_tensor.cpu().numpy().tolist()

            token_stream = get_token_stream(model, [context_tokens])
            for _, decode_tokens in enumerate(token_stream):
                pass

            sep_id = tokenizer.tokenize('<unused0>')[0]
            if mpu.get_tensor_model_parallel_rank() == 0:
                if mpu.is_pipeline_first_stage():
                    decode_tokens, _ = decode_tokens
                    decode_tokens = decode_tokens[0].cpu().numpy().tolist()
                    sep_idx = len(decode_tokens)
                    for i in range(context_length, len(decode_tokens), 1):
                        if decode_tokens[i] == sep_id:
                            sep_idx = i
                            break

                    prediction = tokenizer.detokenize(decode_tokens[context_length:sep_idx])

                    context_list += [raw_text]
                    label_tokens_list += [tokenizer.tokenize(dataset[data_idx]['label'])]
                    pred_tokens_list += [decode_tokens]
                    label_list += [dataset[data_idx]['label']]
                    pred_list += [prediction.strip()]

                    # print('CONTEXT:', raw_text.strip())
                    # print('REF:', dataset[data_idx]['label'].strip())
                    # print('HYP:', prediction.strip())

            raw_text = None

        if mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_first_stage():
            # >>> list_of_references = [[ref1a, ref1b, ref1c], [ref2a]]
            # >>> hypotheses = [hyp1, hyp2]
            # >>> corpus_bleu(list_of_references, hypotheses) 
            # 0.5920...
            refs, hyps = [], []
            bleu_scores = []
            for idx, (label_tokens, pred_tokens) in enumerate(zip(label_tokens_list, pred_tokens_list)):
                ref = [list(map(str, label_tokens))]
                hyp = list(map(str, pred_tokens))

                refs +=[ref]
                hyps += [hyp]
                bleu_scores += [sentence_bleu(ref, hyp)]
            total_bleu = corpus_bleu(refs, hyps)

            results = []
            for context, label, pred, bleu in zip(context_list, label_list, pred_list, bleu_scores):
                results += [{
                    'CONTEXT': context,
                    'REF': label,
                    'HYP': pred,
                    'BLEU': bleu,
                }]
            results = {
                'RESULT': results,
                'TOTAL_BLEU': total_bleu,
            }
            print('TOTAL BLEU: %.6f' % total_bleu)

            with open(args.save + '/test_result.json', 'w') as f:
                f.write(json.dumps(
                    results,
                    indent=4,
                    ensure_ascii=False,
                ))
