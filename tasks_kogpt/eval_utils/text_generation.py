# coding=utf-8

"""Span Prediction utilities."""

import os
import re
import torch
from torch.utils.data import Dataset
import numpy as np
from tqdm import tqdm
from collections import OrderedDict
from sklearn.metrics import accuracy_score
from rouge import Rouge

from megatron import get_args
from megatron import print_rank_0
from megatron import print_rank_last
from megatron import get_tokenizer
from megatron import mpu

from tasks_kogpt.ko_datasets import KoDatasets
from tasks_kogpt.finetune_utils import build_data_loader
from tasks_kogpt.utils.metric_file import MetricFile
from megatron.text_generation_utils import get_token_stream


class TextGenerationDataset(Dataset):
    def __init__(
        self,
        dataset_name,
        datapath,
        tokenizer,
        max_seq_length,
        eod_token="</d>",
        pad_token="<pad>",
        num_classes=0,
    ):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.num_classes = num_classes

        eod_id = self.tokenizer.tokenizer.token_to_id(eod_token)
        pad_id = self.tokenizer.tokenizer.token_to_id(pad_token)
        self.samples = self.process_single_datapath(
            datapath, tokenizer, max_seq_length, pad_id, eod_id
        )

        print_rank_0("  >> total number of samples: {}".format(len(self.samples)))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)

    def process_single_datapath(
        self, datapath, tokenizer, max_seq_length, pad_id, eod_id
    ):
        def split_text_label_tokens(text: str, label_start_idx: int):
            label_text = text[label_start_idx:]
            context_text = text[:label_start_idx]
            context_tokens = tokenizer.tokenize(context_text)
            label_tokens = tokenizer.tokenize(label_text)
            return context_text, label_text, context_tokens, label_tokens

        args = get_args()
        n_examples = args.global_batch_size * 2 if args.examples_data else 0
        dataset = KoDatasets.load_dataset(args.task, args.fewshot, datapath, n_examples)

        samples = []
        for idx, row in enumerate(dataset):
            text, label_start_idx = self.template_func(row)
            (
                context_text,
                label_text,
                context_tokens,
                label_tokens,
            ) = split_text_label_tokens(text, label_start_idx)
            text_ids = context_tokens + label_tokens
            end_of_token_index = min(len(text_ids), max_seq_length) - 1
            assert end_of_token_index > 0

            if len(text_ids) < max_seq_length + 1:
                text_ids.extend([eod_id] * (max_seq_length + 1 - len(text_ids)))
            else:
                continue

            sample = {
                "id": int(row["id"]),
                "text": np.array(text_ids, dtype=np.int64),  # context + label
                "context": str(context_text),  # context only
                "label_text": str(label_text),  # label only
                "label_tokens_len": int(len(label_tokens)),
                "end_of_token_index": int(end_of_token_index),
            }
            samples.append(sample)

            if idx == 0:
                print_rank_0(self.dataset_name)
                print_rank_0(f"<context>\n{context_text}\n\n<label>\n{label_text}")

        return samples


def accuracy_func_provider(single_dataset_provider):
    """Provide function that calculates accuracies."""
    args = get_args()

    # Build dataloaders.
    datapaths = args.valid_data
    dataloaders = []
    for datapath in datapaths:
        dataset = single_dataset_provider(datapath)
        if not hasattr(args, "orig_micro_batch_size"):
            args.orig_micro_batch_size = args.micro_batch_size
        dataloader = build_data_loader(
            dataset,
            args.orig_micro_batch_size,
            num_workers=args.num_workers,
            drop_last=(mpu.get_data_parallel_world_size() > 1),
        )
        dataloaders.append((dataset.dataset_name, dataloader))

    def metrics_func(model, epoch, output_predictions=False):
        print_rank_last("calculating metrics ...")

        if output_predictions:
            assert mpu.get_data_parallel_world_size() == 1
            named_predictions = []
            names = "predictions"
        for name, dataloader in dataloaders:
            output = calculate_correct_answers(
                name, model, dataloader, epoch, output_predictions
            )

    return metrics_func


def calculate_correct_answers(name, model, dataloader, epoch, output_predictions):
    """Calculate correct over total answers and return prediction if the
    `output_predictions` is true."""
    args = get_args()
    tokenizer = get_tokenizer()

    org_out_seq_length = args.out_seq_length
    org_micro_batch_size = args.micro_batch_size

    # dataloader
    ds = dataloader.dataset

    # args setting for text generation
    args.out_seq_length = max([_data["label_tokens_len"] for _data in ds])
    args.micro_batch_size = 1  # micro batch size should be 1 for text generation

    model = model[0]
    model.eval()
    with torch.no_grad():
        ids = []
        labels = []
        predicts = []
        contexts = []
        f1s = []

        for row in tqdm(ds, desc=f"{args.task} finetuning e{epoch + 1:02d}"):
            _id = row["id"]
            label = row["label_text"]
            context = row["context"]

            if (
                mpu.get_tensor_model_parallel_rank() == 0
                and mpu.is_pipeline_first_stage()
            ):
                context_tokens = tokenizer.tokenize(context)
                context_tokens_length = len(context_tokens)

                if context_tokens_length > args.seq_length:
                    print(
                        "\nContext length",
                        context_tokens_length,
                        "\nPlease give smaller context. the context is longer than sequence length",
                        flush=True,
                    )
                    continue
            else:
                context_tokens = tokenizer.tokenize("EMPTY TEXT")
                context_tokens_length = 0

            input_info = [context_tokens_length]
            input_info_tensor = torch.cuda.LongTensor(input_info)
            torch.distributed.all_reduce(
                input_info_tensor, group=mpu.get_model_parallel_group()
            )
            context_tokens_length = input_info_tensor[0].item()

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
                        context_tokens_length,
                        dtype=torch.int64,
                        device=torch.device("cuda"),
                    )
                    torch.distributed.broadcast(context_tokens_tensor, src, group)
                    context_tokens = context_tokens_tensor.cpu().numpy().tolist()

            token_stream = get_token_stream(model, [context_tokens])
            for _, decode_tokens in enumerate(token_stream):  # generate text
                pass

            if (
                mpu.get_tensor_model_parallel_rank() == 0
                and mpu.is_pipeline_first_stage()
            ):
                decode_tokens, _ = decode_tokens
                decode_tokens = decode_tokens[0].cpu().numpy().tolist()
                decode_tokens = [
                    t for t in decode_tokens if t not in [tokenizer.eod, tokenizer.pad]
                ]
                predict = tokenizer.detokenize(decode_tokens[context_tokens_length:])

                if predict == "":  # predict string must not be empty.
                    predict = "없음"

                try:
                    f1 = Rouge().get_scores([predict], [label], avg=True,)[
                        "rouge-l"
                    ]["f"]
                except ValueError as e:
                    f1 = 0.0
                    print(f"{e} _id: {_id}, predict: '{predict}', label: '{label}'")
                    predict = "없음"

                ids.append(_id)
                contexts.append(context)
                predicts.append(predict)
                labels.append(label)
                f1s.append(f1)

    model.train()  # ready for next epoch
    args.out_seq_length = org_out_seq_length  # ready for next epoch
    args.micro_batch_size = org_micro_batch_size  # ready for next epoch

    if mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_first_stage():
        rouge = Rouge()
        if args.valid_predict_file:
            args.valid_predict_file = re.sub(
                "\.e\d+\.", f".e{epoch + 1:02d}.", args.valid_predict_file
            )
            os.makedirs(os.path.dirname(args.valid_predict_file), exist_ok=True)
            predict_dict = [
                {
                    "id": int(_id),
                    "f1": rouge.get_scores([_predict], [_label], avg=True,)[
                        "rouge-l"
                    ]["f"],
                    "label": str(_label),
                    "predict": str(_predict),
                    "context": str(_context),
                }
                for _id, _label, _predict, _context in zip(
                    ids, labels, predicts, contexts
                )
            ]
            with open(args.valid_predict_file, "w") as f:
                for line in sorted(predict_dict, key=lambda x: x["id"]):
                    f.write(str(line))
                    f.write("\n")

        accuracy = accuracy_score(predicts, labels)
        scores = rouge.get_scores(predicts, labels, avg=True)["rouge-l"]
        precision, recall, f1 = scores["p"], scores["r"], scores["f"]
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
                    "total": len(predicts),
                    "correct": int(len(predicts) * accuracy),
                    "accuracy": accuracy * 100,
                    "precision": precision * 100,
                    "recall": recall * 100,
                    "f1": f1 * 100,
                }
            )
            metric_file.append_to_tsv(row)

        fewshot_info = f"k={args.fewshot_k}" if args.fewshot_k else ""
        print(
            f" > |epoch: {epoch+1}| metrics for {name} {fewshot_info}"
            f" | accuracy = {accuracy*100:.2f} %"
            f" | precision = {precision*100:.2f} %"
            f" | recall = {recall*100:.2f} %"
            f" | f1 = {f1*100:.2f} %"
        )


if __name__ == "__main__":
    for predicts, labels in [
        (["올드 스테이 입주자는 무엇을"], ["뉴 스테이 입주자는 무엇을"]),
        (["..."], ["뉴 스테이 입주자는 무엇을"]),
    ]:
        rouge = Rouge()
        scores = rouge.get_scores(predicts, labels, avg=True)["rouge-l"]
        print("precision:", scores["p"], "recall:", scores["r"], "f1:", scores["f"])
