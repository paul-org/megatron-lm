# coding=utf-8

"""Fewshot utilities."""

import os
import time
import datasets
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List
from tqdm import tqdm
from functools import partial
from collections import OrderedDict
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

from megatron import get_args
from megatron import print_rank_0
from megatron import print_rank_last
from megatron import is_last_rank
from megatron import get_tokenizer
from megatron import mpu
from megatron.schedules import get_forward_backward_func

from tasks_kogpt.finetune_utils import build_data_loader
from tasks_kogpt.utils.tokenizer_util import TokenizerUtil
from tasks_kogpt.utils.metric_file import MetricFile
from megatron.utils import get_ltor_masks_and_position_ids_and_pad_loss
from megatron.text_generation_utils import get_token_stream


class FewshotDataset(Dataset):
    def __init__(
        self,
        dataset_name,
        datapath,
        tokenizer,
        max_seq_length,
        eod_token="</d>",
        pad_token="<pad>",
        num_classes=2,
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
        def split_text_label_tokens(text: str, label_start_idx: int, strict=True):
            if not strict:
                tokens = tokenizer.tokenize(text)
                return tokens[:-1], [tokens[-1]]
            label_text = text[label_start_idx:]
            context_text = text[:label_start_idx].strip()
            context_tokens = tokenizer.tokenize(context_text)
            label_tokens = tokenizer.tokenize(" " + label_text)
            return context_text, label_text, context_tokens, label_tokens

        def _pad_or_cut(text_ids: List[int], pad_value=pad_id):
            if len(text_ids) < max_seq_length + 1:
                text_ids.extend([pad_value] * (max_seq_length + 1 - len(text_ids)))
            else:
                text_ids = text_ids[: max_seq_length + 1]
            return text_ids

        args = get_args()
        train_or_test = os.path.basename(datapath).replace(".jsonl", "").replace("test.", "")
        if args.examples_data:
            split = f"{train_or_test}[:10]+{train_or_test}[-10:]"
        else:
            split = train_or_test

        dataset_group = (
            "kobest_fewshot_datasets" if args.task.startswith("kobest") else "koglue_fewshot_datasets"
        )
        dataset = datasets.load_dataset(
            f"tasks_kogpt/{dataset_group}.py", args.task, split=split
        )

        samples = []
        for idx, row in enumerate(dataset):

            (
                context_text,
                label_text,
                cotext_tokens,
                label_tokens,
            ) = split_text_label_tokens(row["text"], row["label_start_idx"])
            target_label_mask = [0] * len(cotext_tokens) + [1] * len(label_tokens)
            text_ids = cotext_tokens + label_tokens
            end_of_token_index = min(len(text_ids), max_seq_length) - 1
            assert end_of_token_index > 0

            text_ids = _pad_or_cut(text_ids)
            target_label_mask = _pad_or_cut(target_label_mask, pad_value=0)
            sample = {
                "id": int(row["org_id"]),
                "label": int(row["label"]),
                "context_label": int(row["context_label"]),
                "text": np.array(text_ids, dtype=np.int64),
                "context": str(context_text),
                "label_text": str(row.get("label_str", "")),
                "context_label_token": np.array(label_tokens),
                "end_of_token_index": int(end_of_token_index),
                "target_label_mask": np.array(target_label_mask[1:]),
            }
            samples.append(sample)

            if idx == 0:
                print_rank_0(
                    "<context>\n{}\n\n<label>\n{}".format(context_text, label_text)
                )

        return samples


def process_batch(batch):
    """Process batch and produce inputs for the model."""
    args = get_args()
    tokenizer = get_tokenizer()

    assert args.tokenizer_type == "KoGPTTokenizer"

    text = batch["text"].long().cuda().contiguous()  # [bs, seq]
    tokens_x = text[:, :-1].contiguous()  # [bs, seq], prev text
    tokens_y = text[:, 1:].contiguous()  # [bs, seq], next text
    target_label_mask = batch["target_label_mask"].contiguous()
    labels = batch["label"].long().cuda().contiguous()

    # Get the masks and postition ids.
    (
        attention_mask,
        loss_eod_mask,
        position_ids,
        loss_pad_mask,
    ) = get_ltor_masks_and_position_ids_and_pad_loss(
        tokens_x,
        tokenizer.eod,
        args.reset_position_ids,
        args.reset_attention_mask,
        args.eod_mask_loss,
        args.pad_mask_loss,
        tokenizer.pad,
    )
    assert args.micro_batch_size >= tokens_x.shape[0]
    assert args.seq_length == tokens_x.shape[1]
    assert (
        tokens_x.shape
        == tokens_y.shape
        == loss_eod_mask.shape
        == target_label_mask.shape
    )
    assert tokens_x.shape == loss_pad_mask.shape == position_ids.shape
    assert [tokens_x.shape[0]] == list(labels.shape)
    assert [1, 1, tokens_x.shape[1], tokens_x.shape[1]] == list(attention_mask.shape)

    return (
        tokens_x,
        labels,
        tokens_y,
        attention_mask,
        loss_pad_mask,
        target_label_mask,
        position_ids,
    )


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

            if args.gen_based_eval:
                output = generation_based_accuracy_calculation(
                    name, model, dataloader, epoch, output_predictions
                )
            else:
                output = calculate_correct_answers(
                    name, model, dataloader, epoch, output_predictions
                )

    return metrics_func


def calculate_correct_answers(name, model, dataloader, epoch, output_predictions):
    """Calculate correct over total answers and return prediction if the
    `output_predictions` is true."""
    args = get_args()
    assert args.tokenizer_type == "KoGPTTokenizer"
    forward_backward_func = get_forward_backward_func()
    start_time = time.time()
    for m in model:
        m.eval()

    saved_micro_batch_size = args.micro_batch_size
    saved_global_batch_size = args.global_batch_size

    ds = dataloader.dataset
    if hasattr(ds, "sample_multiplier"):
        # If our dataset as a sample_multiplier attribute that means
        # each "sample" from the dataset actually has multiple samples
        # that will collapse into the batch dimension (for example in
        # the RACE dataset that has several options), we need to
        # account for that when setting the micro batch size.
        sample_multiplier = ds.sample_multiplier
    else:
        sample_multiplier = 1
    if not hasattr(args, "orig_global_batch_size") or not hasattr(
        args, "orig_micro_batch_size"
    ):
        args.orig_global_batch_size = args.global_batch_size
        args.orig_micro_batch_size = args.micro_batch_size
    micro_batch_size_times_data_parallel = (
        args.orig_micro_batch_size * args.data_parallel_size
    )
    num_micro_batches = (
        args.orig_global_batch_size // micro_batch_size_times_data_parallel
    )

    def loss_func(
        output_predictions,
        labels,
        tokens,
        loss_pad_mask,
        target_label_mask,
        output_tensor,
    ):
        tokenizer_util = TokenizerUtil(get_tokenizer())
        if args.debug_print:
            print(tokenizer_util.detokenize_wo_pad(tokens, sep="\n\n"))

        # Compute the correct answers.(apply target-label mask)
        loss_tensor = output_tensor.float() * target_label_mask.to(
            device="cuda"
        )  # [bs, seq] target label = 1, else= 0
        loss_wo_pad = torch.sum(loss_tensor, -1) / torch.sum(
            target_label_mask.to(device="cuda"), 1
        )  # normalize loss
        assert list(loss_wo_pad.shape) == [output_tensor.shape[0]]  # [bs]

        loss_dict = {}
        # Add output predictions.
        if output_predictions:
            loss_dict["losses"] = loss_wo_pad.cpu().numpy().tolist()  # [bs]
            loss_dict["context_labels"] = (
                batch["context_label"].numpy().tolist()
            )  # [bs]
            loss_dict["labels"] = labels.data.cpu().numpy().tolist()  # [bs]
            loss_dict["ids"] = batch["id"].cpu().numpy().tolist()  # [bs]
            loss_dict["texts"] = [tokenizer_util.detokenize_wo_pad(t) for t in tokens]

        return 0, loss_dict

    # defined inside to capture output_predictions
    def correct_answers_forward_step(batch, model):
        try:
            batch_ = next(batch)
        except BaseException:
            batch_ = batch

        (
            tokens_x,  # [bs, seq] batch['text'][:-1] prev text
            labels,  # [bs] task label=0, 1, 2, ...
            tokens_y,  # [bs, seq] batch['text'][1:] next text
            attention_mask,  # [1, 1, seq, seq] lower triangular, mask=1, else=0
            loss_pad_mask,  # [bs, seq] pad=0, else=1
            target_label_mask,  # [bs, seq] target label=1, else 0
            position_ids,  # [bs, seq]
        ) = process_batch(batch_)

        # Forward model.
        output_tensor = model(tokens_x, position_ids, attention_mask, labels=tokens_y)

        return output_tensor, partial(
            loss_func,
            output_predictions,
            labels,
            tokens_x,
            loss_pad_mask,
            target_label_mask,
        )

    def _remove_duplicates(ids, context_labels, labels, losses, texts):
        id2losses = {}
        for _id, context_label, loss in zip(ids, context_labels, losses):
            if _id in id2losses:
                id2losses[_id].update({context_label: loss})
                id2losses[_id] = dict(sorted(id2losses[_id].items()))
            else:
                id2losses[_id] = {context_label: loss}

        id2predict = {}
        for _id, losses in id2losses.items():
            assert (
                len(losses) == ds.num_classes
            ), f"len(losses) must be {ds.num_classes}, but {len(losses)}"
            id2predict[_id] = min(losses.keys(), key=lambda k: losses[k])

        # Add to the counters.
        ids_, labels_, predicts_, corrects_, texts_, losses_ = [], [], [], [], [], []
        for _id, context_label, label, text in zip(ids, context_labels, labels, texts):
            predict = id2predict[_id]
            if context_label == predict:
                ids_.append(_id)
                labels_.append(label)
                predicts_.append(predict)
                corrects_.append(int(predict == label))
                texts_.append(text)
                losses_.append(id2losses[_id])

        return ids_, labels_, predicts_, corrects_, texts_, losses_

    with torch.no_grad():
        # For all the batches in the dataset.
        total = 0
        correct = 0

        if output_predictions:
            # This option is only possible when data parallel size is 1.
            ids = []
            labels = []
            losses = []
            context_labels = []
            texts = []

        for batch in tqdm(dataloader, desc=f"{args.task} fewshot k{args.fewshot_k}"):
            # For evaluation only mode we use drop_last = False to get all the
            # samples, which means we might not have a full batch, so we
            # adjust batch_size here to actual batch size of data
            actual_batch_size = len(batch["label"])
            # ... applying sample_multiplier if necessary
            args.micro_batch_size = actual_batch_size * sample_multiplier
            args.global_batch_size = (
                actual_batch_size * sample_multiplier * num_micro_batches
            )

            loss_dicts = forward_backward_func(
                correct_answers_forward_step,
                batch,
                model,
                optimizer=None,
                timers=None,
                forward_only=True,
            )
            for loss_dict in loss_dicts:
                if output_predictions:
                    losses.extend(loss_dict["losses"])
                    context_labels.extend(loss_dict["context_labels"])
                    labels.extend(loss_dict["labels"])
                    ids.extend(loss_dict["ids"])
                    texts.extend(loss_dict["texts"])

        ids, labels, predicts, corrects, texts, losses = _remove_duplicates(
            ids, context_labels, labels, losses, texts
        )

        # write loss of samples to a file for debug
        if args.valid_predict_file and is_last_rank():
            os.makedirs(os.path.dirname(args.valid_predict_file), exist_ok=True)
            predict_dict = [
                {
                    "id": _id,
                    "label": label,
                    "predict": predict,
                    "correct": bool(correct),
                    "losses": list(loss.values()),
                    "text": text,
                }
                for _id, label, predict, correct, text, loss in zip(
                    ids, labels, predicts, corrects, texts, losses
                )
            ]
            with open(args.valid_predict_file, "w") as f:
                for line in sorted(predict_dict, key=lambda x: x["id"]):
                    f.write(str(line))
                    f.write("\n")

        total = len(corrects)
        correct = sum(corrects)

    for m in model:
        m.train()
    args.micro_batch_size = saved_micro_batch_size
    args.global_batch_size = saved_global_batch_size

    # Reduce.
    if mpu.is_pipeline_last_stage():
        unreduced = torch.cuda.LongTensor([correct, total])
        torch.distributed.all_reduce(unreduced, group=mpu.get_data_parallel_group())
        # Print on screen.
        correct_ans = unreduced[0].item()
        total_count = unreduced[1].item()
        percent = float(correct_ans) * 100.0 / float(total_count)
        elapsed_time = time.time() - start_time

        if is_last_rank():
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true=np.array(labels),
                y_pred=np.array(predicts),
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
                        "total": total_count,
                        "correct": correct_ans,
                        "accuracy": percent,
                        "precision": precision * 100,
                        "recall": recall * 100,
                        "f1": f1 * 100,
                    }
                )
                metric_file.append_to_tsv(row)

            fewshot_info = f"k={args.fewshot_k}" if args.fewshot_k else ""
            print_rank_last(
                f" > |epoch: {epoch}| metrics for {name} {fewshot_info}"
                f" | accuracy = {percent:.2f} %"
                f" | precision = {precision*100:.2f} %"
                f" | recall = {recall*100:.2f} %"
                f" | f1 = {f1*100:.2f} %"
                f" | elapsed time (sec): {elapsed_time:.3f}"
            )

    torch.distributed.barrier()

    if mpu.is_pipeline_last_stage():
        if output_predictions:
            return (
                correct_ans,
                total_count,
                (losses, labels, ids),
            )
        else:
            return (
                correct_ans,
                total_count,
            )
    else:
        if output_predictions:
            return 0, 0, ()
        else:
            return 0, 0


def generation_based_accuracy_calculation(
    name, model, dataloader, epoch, output_predictions
):

    args = get_args()
    tokenizer = get_tokenizer()

    # dataloader
    ds = dataloader.dataset
    max_label_token_len = max([len(_data["context_label_token"]) for _data in ds])

    # args setting for text generation
    args.out_seq_length = max_label_token_len
    args.micro_batch_size = 1  # micro batch size should be 1 for text generation

    model = model[0]

    if mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0:
        input_pos = 0
        if args.sample_output_file:
            os.makedirs(os.path.dirname(args.sample_output_file), exist_ok=True)
            fname_out = open(args.sample_output_file, "w+")

    context_count = 0
    prediction_list = []
    label_list = []
    model.eval()
    with torch.no_grad():
        while context_count < (len(ds) // 2):
            terminate_runs = 0
            raw_text_len = 0

            if (
                mpu.is_pipeline_first_stage()
                and mpu.get_tensor_model_parallel_rank() == 0
            ):
                data_idx = 2 * input_pos - 1
                raw_text = ds[data_idx]["context"]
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
                        context_length, dtype=torch.int64, device=torch.device("cuda")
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
                    trim_decode_tokens = tokenizer.detokenize(decode_tokens)[
                        raw_text_len:
                    ]
                    prediction_list.append(trim_decode_tokens.strip())
                    label_list.append(ds[data_idx]["label_text"])

                    # generation debug and write result to a file
                    os.system("clear")
                    print(f"\nContext:\n{raw_text}")
                    print(f"\nMegatron-LM: {trim_decode_tokens}")
                    fname_out.write("\nContext:\n")
                    fname_out.write(raw_text)
                    fname_out.write("\n\nMegatron-LM:")
                    fname_out.write(trim_decode_tokens + "\n")

            raw_text = None
            context_count += 1

        if mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_first_stage():
            accuracy = accuracy_score(prediction_list, label_list)
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true=np.array(prediction_list),
                y_pred=np.array(label_list),
                average="weighted",
                beta=1.0,
                zero_division=0,
            )

            fewshot_info = f"k={args.fewshot_k}" if args.fewshot_k else ""
            print(
                f" > |epoch: {epoch}| metrics for {name} {fewshot_info}"
                f" | accuracy = {accuracy*100:.2f} %"
                f" | precision = {precision*100:.2f} %"
                f" | recall = {recall*100:.2f} %"
                f" | f1 = {f1*100:.2f} %"
            )
