# coding=utf-8

"""Text Similarity utilities."""

import os
import time
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List
from tqdm import tqdm
from functools import partial
from collections import OrderedDict
from scipy.stats import pearsonr, spearmanr

from megatron import get_args
from megatron import print_rank_0
from megatron import print_rank_last
from megatron import is_last_rank
from megatron import get_tokenizer
from megatron import mpu
from megatron.schedules import get_forward_backward_func

from tasks_kogpt.finetune_utils import build_data_loader
from tasks_kogpt.utils.tokenizer_util import TokenizerUtil
from tasks_kogpt.utils.dataframe_util import DataframeUtil
from tasks_kogpt.finetune_utils import process_batch


class TextSimilarityDataset(Dataset):
    def __init__(
        self,
        dataset_name,
        datapath,
        tokenizer,
        max_seq_length,
        eod_token="</d>",
        pad_token="<pad>",
        num_classes=1,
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
        def _pad_or_cut(text_ids: List[int]):
            if len(text_ids) < max_seq_length:
                text_ids.extend([pad_id] * (max_seq_length - len(text_ids)))
            else:
                text_ids = text_ids[:max_seq_length]
            return text_ids

        def _text_sep(
            text1: str,
            text2: str = "",
            sep1: str = "<unused0>",
            sep2: str = "<unused1>",
        ):
            if len(text2) == 0:  # fewshot/zeroshot
                return tokenizer.tokenize(text1) + tokenizer.tokenize(sep1)
            else:  # finetune/evaluate
                return (
                    tokenizer.tokenize(text1)
                    + tokenizer.tokenize(sep1)
                    + tokenizer.tokenize(text2)
                    + tokenizer.tokenize(sep2)
                )

        df = DataframeUtil.load_from_jsonl_file(datapath)

        samples = []
        for _, row in df.iterrows():
            text_ids = _text_sep(row["text1"], row["text2"])
            end_of_token_index = min(len(text_ids), max_seq_length) - 1
            assert end_of_token_index > 0

            text_ids = _pad_or_cut(text_ids)
            sample = {
                "id": int(row["id"]),
                "label": float(row["label"]),
                "text": np.array(text_ids, dtype=np.int64),
                "end_of_token_index": int(end_of_token_index),
            }
            samples.append(sample)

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
        # correct = 0
        # total = 0
        # pearson_corr = 0.0
        # spearman_corr = 0.0
        if output_predictions:
            assert mpu.get_data_parallel_world_size() == 1
            named_predictions = []
            names = "predictions"
        for name, dataloader in dataloaders:
            output = calculate_correct_answers(
                name, model, dataloader, epoch, output_predictions
            )
        #     if not output_predictions:    # FIXME: BAGE remove or not?
        #         pearson_corr_sum, spearman_corr_sum, total_count = output
        #     else:
        #         (
        #             pearson_corr_sum,
        #             spearman_corr_sum,
        #             total_count,
        #             predictions,
        #         ) = output
        #         named_predictions.append((name, predictions))
        #         names += "_" + name
        #     pearson_corr += pearson_corr_sum
        #     spearman_corr += spearman_corr_sum
        #     total += total_count
        #     if is_last_rank():
        #         percent_pearson = float(pearson_corr) * 100.0 / float(total)
        #         percent_spearman = float(spearman_corr) * 100.0 / float(total)
        #         print(
        #             f" >> |epoch: {epoch}| overall: pearson corr. = {percent_pearson:.4f} % "
        #             f" spearman corr. = {percent_spearman:.4f} %"
        #         )
        # if output_predictions and is_last_rank(): # use args.valid_predic_file instead
        #     assert args.load is not None
        #     filename = os.path.join(args.load, names + ".pt")
        #     os.makedirs(os.path.dirname(filename), exist_ok=True)
        #     torch.save(named_predictions, filename)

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

    def loss_func(output_predictions, labels, tokens, loss_eod_mask, output_tensor):
        tokenizer_util = TokenizerUtil(get_tokenizer())
        if args.debug_print:
            print(tokenizer_util.detokenize_wo_pad(tokens, sep="\n\n"))

        logits = output_tensor
        # Compute the correct answers.
        predicted = torch.argmax(logits, dim=-1)
        corrects = predicted == labels

        loss_dict = {}
        # Add output predictions.
        if output_predictions and args.valid_predict_file:
            loss_dict["softmaxes"] = (  # [bs, class_num]
                torch.nn.Softmax(dim=-1)(logits.float()).data.cpu().numpy().tolist()
            )
            loss_dict["labels"] = labels.data.cpu().numpy().tolist()  # [bs]
            loss_dict["ids"] = batch["id"].cpu().numpy().tolist()  # [bs]
            loss_dict["predicts"] = predicted.cpu().numpy().tolist()  # [bs]
            loss_dict["texts"] = [tokenizer_util.detokenize_wo_pad(t) for t in tokens]

        # Add to the counters.
        loss_dict["total"] = labels.size(0)
        loss_dict["correct"] = corrects.sum().item()

        loss_dict["pearson"] = pearsonr(
            logits.squeeze().cpu().numpy(), labels.cpu().numpy()
        )[0]
        loss_dict["spearman"] = spearmanr(
            logits.squeeze().cpu().numpy(), labels.cpu().numpy()
        )[0]

        return 0, loss_dict

    # defined inside to capture output_predictions
    def correct_answers_forward_step(batch, model):
        try:
            batch_ = next(batch)
        except BaseException:
            batch_ = batch

        (
            tokens,  # [bs, seq] batch['text']
            cls_index,  # [bs] batch['end_of_token_index']
            labels,  # [bs] batch['label']
            attention_mask,  # [1, 1, seq, seq]
            loss_eod_mask,  # [bs, seq] eod=0, else=1
            position_ids,  # [bs, seq]
        ) = process_batch(batch_)

        # Forward model.
        output_tensor = model(tokens, attention_mask, cls_index=cls_index)

        return output_tensor, partial(
            loss_func,
            output_predictions,
            labels,
            tokens,
            loss_eod_mask,
        )

    with torch.no_grad():
        # For all the batches in the dataset.
        total = 0
        correct = 0
        pearson_corr = 0.0
        spearman_corr = 0.0

        if output_predictions:
            # This option is only possible when data parallel size is 1.
            assert (
                mpu.get_data_parallel_world_size() == 1
                and args.valid_predict_file is not None
            )
            ids = []
            labels = []
            softmaxes = []
            predicts = []
            texts = []

        for batch in tqdm(dataloader, desc=f"{args.task} finetuning"):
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
                    softmaxes.extend(loss_dict["softmaxes"])
                    predicts.extend(loss_dict["predicts"])
                    labels.extend(loss_dict["labels"])
                    ids.extend(loss_dict["ids"])
                    texts.extend(loss_dict["texts"])
                total += loss_dict["total"]
                correct += loss_dict["correct"]
                pearson_corr += loss_dict.get("pearson", 0)
                spearman_corr += loss_dict.get("spearman", 0)

        corrects = (np.array(predicts) == np.array(labels)).astype(int).tolist()

        # write loss of samples to a file for debug
        if args.valid_predict_file and output_predictions and is_last_rank():
            os.makedirs(os.path.dirname(args.valid_predict_file), exist_ok=True)
            predict_dict = [
                {
                    "id": _id,
                    "label": round(label, 2),
                    "predict": round(predict, 2),
                    "correct": bool(correct),
                    "softmax": softmax,
                    "text": text,
                }
                for _id, label, predict, correct, text, softmax in zip(
                    ids, labels, predicts, corrects, texts, softmaxes
                )
            ]
            with open(args.valid_predict_file, "w") as f:
                for line in sorted(predict_dict, key=lambda x: x["id"]):
                    f.write(str(line))
                    f.write("\n")

    for m in model:
        m.train()
    args.micro_batch_size = saved_micro_batch_size
    args.global_batch_size = saved_global_batch_size

    # Reduce.
    if mpu.is_pipeline_last_stage():
        unreduced = torch.cuda.FloatTensor([pearson_corr, spearman_corr, total])
        torch.distributed.all_reduce(unreduced, group=mpu.get_data_parallel_group())
        # Print on screen.
        pearson_corr_sum = unreduced[0].item()
        spearman_corr_sum = unreduced[1].item()
        total_count = unreduced[2].item()
        elapsed_time = time.time() - start_time

        # calculate pearson corr., spearman corr.
        pearson_corr_avg = float(pearson_corr_sum) * 100.0 / float(total_count)
        spearman_corr_avg = float(spearman_corr_sum) * 100.0 / float(total_count)
        if args.valid_metric_file and is_last_rank():
            row = OrderedDict(
                {
                    "task": args.task,
                    "corpus": args.valid_corpus,  # for ppl evaluation
                    "epochs": epoch + 1,  # finetune>0, else=0
                    "fewshot-k": args.fewshot_k,  # fewshot>=0, else=None
                    "pearson": pearson_corr_avg,
                    "spearman": spearman_corr_avg,
                }
            )
            DataframeUtil.append_to_tsv(row, args.valid_metric_file)

        fewshot_info = f"k={args.fewshot_k}" if args.fewshot_k else ""
        print_rank_last(
            f" > |epoch: {epoch}| metrics for {name} {fewshot_info}"
            f" | pearson corr. = {pearson_corr_avg:.4f}"
            f" | spearman corr. = {spearman_corr_avg:.4f}"
            f" | elapsed time (sec): {elapsed_time:.3f}"
        )

        if output_predictions:
            return (
                pearson_corr_sum,
                spearman_corr_sum,
                total_count,
                (softmaxes, labels, ids),
            )
        else:
            return pearson_corr_sum, spearman_corr_sum, total_count
    else:
        if output_predictions:
            return 0, 0, ()
        else:
            return 0, 0
