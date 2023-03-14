import os
import re
import string
import torch
import json
import numpy as np
from tqdm import tqdm
from collections import OrderedDict
from difflib import SequenceMatcher
from typing import Any, Dict, List, Sequence, Tuple

from megatron import get_args
from megatron import get_tokenizer
from megatron.core import mpu
from megatron.logger import MLFlowLogger

from tasks_kogpt.utils.metric_file import MetricFile
from megatron.text_generation import generate

from torch.nn.parallel.distributed import DistributedDataParallel as torchDDP
from megatron.model import DistributedDataParallel as LocalDDP
from megatron.model import Float16Module
from megatron.utils import unwrap_model

NORMALIZE_CHAR_PATTERN = re.compile(r"[\'\"《》<>〈〉]\(\)\‘\’")
PUNCTUATION_SET = set(string.punctuation)


def normalize_answer_for_klue_mrc(answer: str) -> str:
    """Excludes useless characters in answer string.
    Args:
        answer: The raw text of answer.
    Returns:
        The normalized answer.
    """
    answer = NORMALIZE_CHAR_PATTERN.sub(" ", answer.lower())
    answer = "".join(c for c in answer if c not in PUNCTUATION_SET)
    answer = " ".join(answer.split())
    return answer


def rouge_w_score_for_klue_mrc(pred: str, label: str, beta: int = 1) -> float:
    """Calculates character level ROUGE-W score https://en.wikipedia.org/wiki/ROUGE_(metric)"""
    if label == "":
        return float(pred == label)

    matcher = SequenceMatcher(None, pred, label)
    longest_common_consecutive_sequence_length = matcher.find_longest_match(
        0, len(pred), 0, len(label)
    ).size

    precision = (
        longest_common_consecutive_sequence_length / len(pred) if len(pred) else 0.0
    )
    recall = (
        longest_common_consecutive_sequence_length / len(label) if len(label) else 0.0
    )

    if precision + recall == 0.0:
        return 0.0

    return (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall)


def compute_em_and_rouge_w_score_for_klue_mrc(
    pred: str, labels: List[str]
) -> Tuple[float, float]:
    """Calculates Exact Match(EM) and ROUGE-W scores for single example.
    The maximum EM and ROUGE-W scores will be returned among the multiple labels.
    Args:
        pred: The predicted answer of single example.
        label: The ground truth answer of single example.
    Returns:
        Exact Match(EM), ROUGE-W score
    """
    em_scores, rouge_scores = [0.0], [0.0]

    for label in labels:
        em_scores.append(float(pred == label))
        rouge_scores.append(rouge_w_score_for_klue_mrc(pred, label))

    return max(em_scores), max(rouge_scores)


def evaluate_for_klue_mrc(
    labels: List[List[str]], predictions: List[str]
) -> Dict[str, float]:
    """Calculate average EM and ROUGE-W scores of total evaluation examples.
    Args:
        labels: List of ground_truth.
        predictions: List of prediction.
    Returns:
        Average Exact Match(EM), ROUGE-W score
    """
    exact_match_scores, rouge_scores = [], []

    for label, pred in zip(labels, predictions):
        pred_answer = normalize_answer_for_klue_mrc(pred)
        ground_truths = (
            [normalize_answer_for_klue_mrc(answer) for answer in label]
            if label
            else [""]
        )

        em, rouge = compute_em_and_rouge_w_score_for_klue_mrc(
            pred_answer, ground_truths
        )
        exact_match_scores.append(em)
        rouge_scores.append(rouge)

    return {"exact_match": np.mean(exact_match_scores), "rouge": np.mean(rouge_scores)}


def calculate_squad_correct_answers(name, model, dataloader, epoch):
    """Calculate correct over total answers and return prediction if the
    `output_predictions` is true."""
    args = get_args()
    tokenizer = get_tokenizer()
    model = model[0]

    # unwrap model: DistributedDataParallel -> Float16Module -> GPT3Model
    unwrapped_model = unwrap_model(model, (torchDDP, LocalDDP, Float16Module))
    unwrapped_model.parallel_output = False  # ready to generate text
    model.eval()

    # args setting for text generation
    saved_micro_batch_size = args.valid_micro_batch_size
    saved_global_batch_size = args.valid_global_batch_size

    # set seq_length
    out_seq_length = args.seq_length

    ids = []
    predicts = []
    contexts = []
    ems = []
    rouges = []
    answers = []

    with torch.no_grad():
        for batch in tqdm(
            dataloader,
            desc=f"calculate_squad_correct_answers {args.task} epoch {epoch+1}/{args.epochs}",
        ):
            # batch text generation with greedy decoding
            generated = generate(
                model, batch["context"], out_seq_length, top_k_sampling=1
            )

            # decoding
            for i, (_id, ans, context, context_len) in enumerate(
                zip(
                    batch["id"],
                    batch["answers"],
                    batch["context"],
                    batch["context_len"],
                )
            ):
                decode_tokens = generated[0][i].tolist()
                predict = tokenizer.detokenize(decode_tokens[context_len:]).strip()
                answer = ans.split(
                    "[SEP]"
                )  # get list of answer by split ans string with [SEP] token

                if not predict:  # predict string must not be empty.
                    predict = "없음"

                try:
                    score = evaluate_for_klue_mrc(
                        labels=[answer], predictions=[predict]
                    )
                    em, rouge = score["exact_match"], score["rouge"]
                except ValueError as e:
                    em, rouge = 0.0, 0.0
                    print(f"{e} _id: {_id}, predict: '{predict}', answer: '{answer}'")
                    predict = "없음"

                ids.append(_id)
                contexts.append(context)
                predicts.append(predict)
                answers.append(answer)
                ems.append(em)
                rouges.append(rouge)

        unwrapped_model.parallel_output = True  # ready to train
        model.train()  # ready for next epoch
        args.valid_micro_batch_size = saved_micro_batch_size
        args.valid_global_batch_size = saved_global_batch_size

        # Reduce.
        if mpu.is_pipeline_last_stage():
            if args.valid_predict_file:
                args.valid_predict_file = re.sub(
                    "\.e\d+\.", f".e{epoch + 1:02d}.", args.valid_predict_file
                )
                os.makedirs(os.path.dirname(args.valid_predict_file), exist_ok=True)

                predict_dict = [
                    {
                        "id": int(_id),
                        "em": float(_em),
                        "rouge-w": float(_rouge),
                        "label": _answers,
                        "predict": str(_predict),
                        "context": str(_context),
                    }
                    for _id, _answers, _predict, _context, _em, _rouge in zip(
                        ids, answers, predicts, contexts, ems, rouges
                    )
                ]
                with open(args.valid_predict_file, "w", encoding="utf8") as f:
                    for line in sorted(predict_dict, key=lambda x: x["id"]):
                        f.write(json.dumps(line, ensure_ascii=False) + "\n")  # for

            eval_score = evaluate_for_klue_mrc(answers, predicts)
            exact_match, rouge_w = eval_score["exact_match"], eval_score["rouge"]
            metrics = {"exact_match": exact_match, "rouge_w": rouge_w}
            print(f"metrics:{metrics}")  # for debug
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
                        "total": len(predicts),
                        "correct": int(len(predicts) * exact_match),
                        "exact_match": exact_match * 100,
                        "rouge_w": rouge_w * 100,
                    }
                )
                metric_file.append_to_tsv(row)

            fewshot_info = f"k={args.fewshot_k}" if args.fewshot_k else ""
            print(
                f" > |epoch: {epoch+1}| metrics for {name} {fewshot_info}"
                f" | exact_match = {exact_match*100:.2f} %"
                f" | rouge_w = {rouge_w*100:.2f} %"
            )
