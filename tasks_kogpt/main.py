# coding=utf-8
# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Main tasks functionality."""

import os
import sys
import traceback

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))
)

from functools import partial
from megatron import get_args
from megatron.initialize import initialize_megatron
from tools.run_text_generation_server import add_text_generate_args
from tasks_kogpt.common import TASKS, CATEGORY2TASKS
from tasks_kogpt.utils.file_util import FileUtil


def get_tasks_args(parser):
    """Provide extra arguments required for tasks."""
    group = parser.add_argument_group(title="tasks")

    group.add_argument(
        "--date", type=str, required=True, help="Execution date. (Job Group)"
    )
    group.add_argument("--task", type=str, required=True, help="Task name.")
    group.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of finetuning epochs. Zero results in evaluation only.",
    )
    group.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default=None,
        help="Pretrained checkpoint used for finetunning.",
    )
    group.add_argument(
        "--train-data",
        nargs="+",
        default=None,
        help="Whitespace separated paths or corpora names for training.",
    )
    group.add_argument(
        "--valid-data", nargs="*", default=None, help="path(s) to the validation data."
    )
    group.add_argument(
        "--examples-data",
        action="store_true",
        help="whether to load examples or full data",
    )
    group.add_argument(
        "--debug-print",
        action="store_true",
        help="whether to print debug messages or not",
    )
    group.add_argument(
        "--valid-predict-file",
        help="Path to the prediction log of validation w/ --valid-data",
    )
    group.add_argument(
        "--valid-metric-file",
        help="Path to the metrics result of validation w/ --valid-data",
    )
    group.add_argument(
        "--valid-corpus", default="", help="Corpus name which is used in the evaluation"
    )
    group.add_argument(
        "--overlapping-eval",
        type=int,
        default=32,
        help="Sliding window for overlapping evaluation.",
    )
    group.add_argument(
        "--strict-lambada",
        action="store_true",
        help="Use more difficult formulation of lambada.",
    )
    group.add_argument(
        "--gen-based-eval",
        action="store_true",
        help="Evaluate a model based on text generation",
    )

    group.add_argument(
        "--sample-output-file",
        type=str,
        default=None,
        help="Output file got from --sample-input-file",
    )
    group.add_argument(
        "--fewshot-k",
        type=int,
        help="Number of k samples for fewshot generation. "
        "-1 means traditional evaluation w/o in context learning.",
    )

    # Retriever args
    group.add_argument(
        "--qa-data-dev", type=str, default=None, help="Path to the QA dataset dev file."
    )
    group.add_argument(
        "--qa-data-test",
        type=str,
        default=None,
        help="Path to the QA dataset test file.",
    )

    # Faiss arguments for retriever
    group.add_argument(
        "--faiss-use-gpu",
        action="store_true",
        help="Whether create the FaissMIPSIndex on GPU",
    )
    group.add_argument(
        "--faiss-match",
        type=str,
        default="string",
        choices=["regex", "string"],
        help="Answer matching logic type",
    )
    group.add_argument(
        "--faiss-topk-retrievals",
        type=int,
        default=100,
        help="Number of blocks to use as top-k during retrieval",
    )

    # to make different batch size on validation step
    group.add_argument(
        "--valid-micro-batch-size",
        type=int,
        default=None,
        help="Use this batch size for validation set only "
        "in finetune/fewshot/fewshot_gen tasks",
    )
    group.add_argument(
        "--valid-global-batch-size",
        type=int,
        default=None,
        help="Use this batch size for validation set only "
        "in finetune/fewshot/fewshot_gen tasks",
    )
    group.add_argument(
        "--valid-interval",
        type=int,
        default=None,
        help="Set this value when debugging code only. "
        "Interval between running calculate metrics on "
        "validation set.",
    )

    return parser


def add_parsers(parser, argument_list):
    """Add multiple parsers"""
    for arg in argument_list:
        parser = arg(parser)
    return parser


if __name__ == "__main__":
    args_list = partial(
        add_parsers, argument_list=[get_tasks_args, add_text_generate_args]
    )
    initialize_megatron(extra_args_provider=args_list)

    args = get_args()

    if args.num_layers_per_virtual_pipeline_stage is not None:
        print(
            "Interleaved pipeline schedule is not yet supported for downstream tasks."
        )
        exit()

    if args.fewshot or args.finetune or args.task.lower() == "ppl":
        if not os.path.exists(args.pretrained_checkpoint):
            raise Exception(
                f"Pretrained checkpoint file doest not exist in '{args.pretrained_checkpoint}'"
            )

    if args.gen_based_eval or args.task.lower() in CATEGORY2TASKS["text_generation"]:
        # `generate` on text generation doesn't support `checkpoint activations`
        args.activations_checkpoint_method = None

    if args.fewshot:
        args.finetune = False
        args.epochs = 0
        args.no_load_optim = True
        args.no_load_rng = True
        args.pad_mask_loss = True

    slurm_job_id = os.getenv("SLURM_JOB_ID", None)
    if slurm_job_id:
        prefix = slurm_job_id
    else:
        prefix = "example" if args.examples_data else "full"

    if args.valid_predict_file:
        args.valid_predict_file = FileUtil.set_prefix(
            args.valid_predict_file, f"{prefix}."
        )
    if args.valid_metric_file:
        args.valid_metric_file = FileUtil.set_prefix(
            args.valid_metric_file, f"{prefix}."
        )

    if args.valid_micro_batch_size is None:
        args.valid_micro_batch_size = args.micro_batch_size
        if args.rank == 0:
            print(
                "setting valid micro batch size to {}".format(
                    args.valid_micro_batch_size
                ),
                flush=True,
            )
    assert args.valid_micro_batch_size > 0

    if args.valid_global_batch_size is None:
        args.valid_global_batch_size = (
            args.valid_micro_batch_size * args.data_parallel_size
        )
        if args.rank == 0:
            print(
                "setting valid global batch size to {}".format(
                    args.valid_global_batch_size
                ),
                flush=True,
            )
    assert args.valid_global_batch_size > 0

    try:
        if args.task in TASKS:
            if args.finetune:
                exec(f"from tasks_kogpt.{args.task}.finetune import main")
            elif args.fewshot:
                if args.gen_based_eval:
                    try:
                        exec(f"from tasks_kogpt.{args.task}.fewshot_gen import main")
                    except Exception:
                        raise NotImplementedError(
                            f"Task {args.task} is not implemented for generation based fewshot."
                        )
                else:
                    exec(f"from tasks_kogpt.{args.task}.fewshot import main")
            else:
                raise NotImplementedError(f"Task {args.task} is not implemented.")
        elif args.task.lower() == "ppl":
            from tasks_kogpt.ppl.evaluate import main
        else:
            raise NotImplementedError(f"Task {args.task} is not implemented.")
    except Exception as e:
        traceback.print_exc()
        exit()

    main()
