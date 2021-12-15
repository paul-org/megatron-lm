import os
import json
from collections import OrderedDict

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

    prediction_list, label_list = [], []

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

            if mpu.get_tensor_model_parallel_rank() == 0:
                if mpu.is_pipeline_first_stage():
                    decode_tokens, _ = decode_tokens
                    decode_tokens = decode_tokens[0].cpu().numpy().tolist()
                    trim_decode_tokens = tokenizer.detokenize(decode_tokens)[raw_text_len:]

                    prediction_list += [trim_decode_tokens.strip()]
                    label_list += [dataset[data_idx]['label']]

                    # generation debug and write result to a file
                    os.system("clear")
                    print(f"\nContext:\n{raw_text}")
                    print(f"\nMegatron-LM: {trim_decode_tokens}")
                    # fname_out.write("\nContext:\n")
                    # fname_out.write(raw_text)
                    # fname_out.write("\n\nMegatron-LM:")
                    # fname_out.write(trim_decode_tokens + "\n")

            raw_text = None

        if mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_first_stage():
            accuracy = accuracy_score(prediction_list, label_list)
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true=np.array(prediction_list),
                y_pred=np.array(label_list),
                average="weighted",
                beta=1.0,
                zero_division=0,
            )
            if args.valid_metric_file:
                metric_file = MetricFile(args.valid_metric_file)
                dataset = args.valid_dataset if args.task == "ppl" else args.task
                row = OrderedDict(
                    {
                        "model": metric_file.model_name,
                        "task": args.task,
                        "task_type": MetricFile.get_task_type(args),
                        "dataset": dataset,  # for ppl evaluation
                        "epoch": epoch + 1,  # finetune>0, else=0
                        "fewshot-k": args.fewshot_k,  # fewshot>=0, else=None
                        "total": len(prediction_list),
                        "correct": int(len(prediction_list) * accuracy),
                        "accuracy": accuracy * 100,
                        "precision": precision * 100,
                        "recall": recall * 100,
                        "f1": f1 * 100,
                    }
                )
                metric_file.append_to_tsv(row)

                fewshot_info = f"k={args.fewshot_k}" if args.fewshot_k else ""
            print(
                f" > |epoch: {epoch}| metrics for {name} {fewshot_info}"
                f" | accuracy = {accuracy*100:.2f} %"
                f" | precision = {precision*100:.2f} %"
                f" | recall = {recall*100:.2f} %"
                f" | f1 = {f1*100:.2f} %"
            )
