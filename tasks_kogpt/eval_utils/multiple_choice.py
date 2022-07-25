import os
import time
import re
import torch
import json
from torch.utils.data import Dataset
import numpy as np
from typing import List
from tqdm import tqdm
from functools import partial
from collections import OrderedDict
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import f1_score

from tasks.data_utils import build_sample
from tasks.data_utils import build_tokens_types_paddings_from_ids
from tasks.data_utils import clean_text

from megatron import get_args
from megatron import print_rank_0
from megatron import print_rank_last
from megatron import is_last_rank
from megatron import get_tokenizer
from megatron import mpu
from megatron.logger import MLFlowLogger
from megatron.schedules import get_forward_backward_func

from tasks_kogpt.ko_datasets import KoDatasets
from tasks_kogpt.finetune_utils import build_data_loader
from tasks_kogpt.utils.tokenizer_util import TokenizerUtil
from tasks_kogpt.utils.metric_file import MetricFile
from tasks_kogpt.finetune_utils import process_batch

NUM_CHOICES = 4
# MAX_QA_LENGTH = 128


class MultipleChoiceDataset(Dataset):

    def __init__(self, dataset_name, datapaths, tokenizer, max_seq_length,
                 max_qa_length, eod_token="</d>", pad_token="<pad>", num_classes=NUM_CHOICES):

        self.dataset_name = dataset_name
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.max_qa_length = max_qa_length
        self.num_classes = num_classes

        print_rank_0(' > building MultipleChoiceDataset for {}:'.format(
            self.dataset_name))

        string = '  > paths:'
        for path in datapaths:
            string += ' ' + path
        print_rank_0(string)

        eod_id = self.tokenizer.tokenizer.token_to_id(eod_token)
        pad_id = self.tokenizer.tokenizer.token_to_id(pad_token)
        self.samples = []
        for datapath in datapaths:
            self.samples.extend(self.process_single_datapath(datapath, tokenizer,
                                                        max_qa_length,
                                                        max_seq_length,
                                                        pad_id,
                                                        eod_id))

        print_rank_0('  >> total number of samples: {}'.format(
            len(self.samples)))

        # This indicates that each "sample" has multiple samples that
        # will collapse into batch dimension
        self.sample_multiplier = NUM_CHOICES

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


    def process_single_datapath(self, datapath, tokenizer, max_qa_length, max_seq_length, pad_id, eod_id):
        """Read in RACE files, combine, clean-up, tokenize, and convert to
        samples."""

        def _pad_or_cut(text_ids: List[int]):
            if len(text_ids) < max_seq_length:
                text_ids.extend([pad_id] * (max_seq_length - len(text_ids)))
            else:
                text_ids = text_ids[:max_seq_length]
            return text_ids

        args = get_args()
        n_examples = self.num_classes * 4 if args.examples_data else 0
        dataset = KoDatasets.load_dataset(args.task, args.fewshot, datapath, n_examples)


        print_rank_0('   > working on {}'.format(datapath))
        start_time = time.time()


        samples = []
        num_docs = 0
        num_questions = 0
        num_samples = 0

        for idx, row in enumerate(dataset):
            num_docs += 1
            num_questions += 1
            # Label.
            label = int(row['label'])
            assert label >= 0
            assert label < NUM_CHOICES

            # For each question, build num-choices samples.
            ids_list = []
            types_list = []
            paddings_list = []
            end_of_token_index_list = []
            # text가 text_1[SEP]text_2[SEP]면 어떨까
            choice_sents = row['text'].split('[SEP]')
            cls_id = self.tokenizer.tokenizer.token_to_id("<s>")
            sep_id = self.tokenizer.tokenizer.token_to_id("</d>")
            pad_id = self.tokenizer.tokenizer.token_to_id("<pad>")
            for choice_sent in choice_sents:
                for i, text_ids in enumerate(self.template_func({"text":choice_sent})):
                    end_of_token_index = int(min(len(text_ids), max_seq_length) - 1)
                    assert end_of_token_index > 0

                    # Trim if needed.
                    text_ids = _pad_or_cut(text_ids)

                    # Build the sample.
                    # 원래는 None자리가 context자리임. 입력이 query, context로 들어간 뒤 query[SEP]context 구조로 값이 나오는데
                    # 이미 query+context로 합친 값을 text_ids로 사용하기 때문에 context자리는 None으로 입력함
                    ids, types, paddings \
                        = build_tokens_types_paddings_from_ids(
                            text_ids, None, max_seq_length,
                            cls_id, sep_id, pad_id)

                    ids_list.append(ids)
                    types_list.append(types)
                    paddings_list.append(paddings)
                    end_of_token_index_list.append(end_of_token_index)

            # Convert to numpy and add to samples
            sample = build_sample(ids_list, types_list,
                                    paddings_list, label, num_samples)
            sample["end_of_token_index"] = np.array(end_of_token_index_list, dtype=np.int64)
            sample["id"] = int(row["id"])
            samples.append(sample)
            num_samples += 1
            if idx == 0:
                tokenizer_util = TokenizerUtil(get_tokenizer())
                text = tokenizer_util.detokenize_wo_pad(sample["text"], sep="\n\n")
                label = sample["label"]
                print_rank_0(f"<text>\n{text}\n\n<label>\n{label}")

        elapsed_time = time.time() - start_time
        print_rank_0('    > processed {} document, {} questions, and {} samples'
                    ' in {:.2f} seconds'.format(num_docs, num_questions,
                                                num_samples, elapsed_time))

        return samples

def accuracy_func_provider(single_dataset_provider):
    """Provide function that calculates accuracies."""
    args = get_args()

    # Build dataloaders.
    datapaths = args.valid_data
    dataloaders = []
    for datapath in datapaths:
        if "train" in datapath:
            batch_size = args.micro_batch_size
        else:
            batch_size = args.valid_micro_batch_size

        dataset = single_dataset_provider(datapath)
        dataloader = build_data_loader(
            dataset,
            batch_size,
            num_workers=args.num_workers,
            drop_last=True,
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
    assert args.tokenizer_type == "KoGPTTokenizer"
    forward_backward_func = get_forward_backward_func()
    start_time = time.time()
    for m in model:
        m.eval()

    saved_micro_batch_size = args.valid_micro_batch_size
    saved_global_batch_size = args.valid_global_batch_size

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
    if not hasattr(args, "orig_valid_global_batch_size") or not hasattr(
        args, "orig_valid_micro_batch_size"
    ):
        args.orig_valid_global_batch_size = args.valid_global_batch_size
        args.orig_valid_micro_batch_size = args.valid_micro_batch_size
    micro_batch_size_times_data_parallel = (
        args.orig_valid_micro_batch_size * args.data_parallel_size
    )
    num_micro_batches = (
        args.orig_valid_global_batch_size // micro_batch_size_times_data_parallel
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
        if output_predictions:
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

        if output_predictions:
            # This option is only possible when data parallel size is 1.
            ids = []
            labels = []
            softmaxes = []
            predicts = []
            texts = []

        for batch in tqdm(
            dataloader,
            desc=f"calculate_correct_answers {args.task} epoch {epoch+1}/{args.epochs}",
        ):
            # For evaluation only mode we use drop_last = False to get all the
            # samples, which means we might not have a full batch, so we
            # adjust batch_size here to actual batch size of data
            actual_batch_size = len(batch["label"])
            # ... applying sample_multiplier if necessary
            args.valid_micro_batch_size = actual_batch_size * sample_multiplier
            args.valid_global_batch_size = (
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

        corrects = (np.array(predicts) == np.array(labels)).astype(int).tolist()

        # write loss of samples to a file for debug
        if args.valid_predict_file and is_last_rank():
            args.valid_predict_file = re.sub(
                "\.e\d+\.", f".e{epoch + 1:02d}.", args.valid_predict_file
            )
            os.makedirs(os.path.dirname(args.valid_predict_file), exist_ok=True)
            predict_dict = [
                {
                    "id": _id,
                    "label": round(_label, 2),
                    "predict": round(_predict, 2),
                    "correct": bool(_correct),
                    "softmax": _softmax,
                    "text": _text,
                }
                for _id, _label, _predict, _correct, _text, _softmax in zip(
                    ids, labels, predicts, corrects, texts, softmaxes
                )
            ]
            with open(args.valid_predict_file, "w", encoding='utf8') as f:
                for line in sorted(predict_dict, key=lambda x: x["id"]):
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")

    for m in model:
        m.train()
    args.valid_micro_batch_size = saved_micro_batch_size
    args.valid_global_batch_size = saved_global_batch_size

    # Reduce.
    if mpu.is_pipeline_last_stage():
        unreduced = torch.cuda.LongTensor([correct, total])
        torch.distributed.all_reduce(unreduced, group=mpu.get_data_parallel_group())
        # Print on screen.
        correct_ans = unreduced[0].item()
        total_count = unreduced[1].item()
        accuracy = float(correct_ans) / float(total_count)
        elapsed_time = time.time() - start_time

        if is_last_rank():
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true=np.array(labels),
                y_pred=np.array(predicts),
                average="weighted",
                beta=1.0,
                zero_division=0,
            )
            macro_f1 = f1_score(
                y_true=np.array(labels), y_pred=np.array(predicts), average="macro"
            )
            micro_f1 = f1_score(
                y_true=np.array(labels), y_pred=np.array(predicts), average="micro"
            )

            metrics = {
                "val_accuracy": accuracy,
                "val_precision": precision,
                "val_recall": recall,
                "val_weighted_f1": f1,
                "val_macro_f1": macro_f1,
                "val_micro_f1": micro_f1,
            }
            MLFlowLogger.log_metrics(metrics, step=epoch)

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
                        "accuracy": accuracy * 100,
                        "precision": precision * 100,
                        "recall": recall * 100,
                        "f1": f1 * 100,
                    }
                )
                metric_file.append_to_tsv(row)

            fewshot_info = f"k={args.fewshot_k}" if args.fewshot_k else ""
            print_rank_last(
                f" > |epoch: {epoch+1}| metrics for {name} {fewshot_info}"
                f" | accuracy = {accuracy*100:.2f} %"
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
                (softmaxes, labels, ids),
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
