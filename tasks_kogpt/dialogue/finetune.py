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

"""summarization."""

from functools import partial

from megatron import get_args
from megatron import print_rank_0
from megatron import get_timers
from megatron import get_tokenizer
from megatron import mpu
from megatron.model.gpt_model import GPTModel
from megatron.utils import average_losses_across_data_parallel_group
from megatron.utils import get_ltor_masks_and_position_ids
from pretrain_gpt import loss_func
from tasks.finetune_utils import (
    build_data_loader,
    finetune,
)

from .data import DialogueDataset
from .get_scores import (
    DialogueEvaluationDataset,
    dialogue_eval_func_provider,
)


def train_valid_datasets_provider():
    """Provide train and validation datasets."""
    args = get_args()
    tokenizer = get_tokenizer()
    train_dataset = DialogueDataset(
        'dialogue_train',
        args.train_data[0],
        tokenizer,
        args.seq_length,
    )
    valid_dataset = DialogueDataset(
        'dialogue_valid',
        args.valid_data[0],
        tokenizer,
        args.seq_length,
    )

    return train_dataset, valid_dataset


def model_provider(pre_process=True, post_process=True):
    """Build the model."""
    print_rank_0('building multichoice model for dialogue ...')
    model = GPTModel(
        num_tokentypes=0,
        parallel_output=True,
        pre_process=pre_process,
        post_process=post_process,
    )
    return model


def metrics_func_provider():
    """Privde metrics callback function."""
    args = get_args()
    tokenizer = get_tokenizer()

    def single_dataset_provider(datapath):
        return DialogueEvaluationDataset(
            'dialogue_valid_metric',
            args.valid_data[0],
            tokenizer,
            args.seq_length,
        )

    return dialogue_eval_func_provider(single_dataset_provider)


def process_batch(batch):
    """Process batch and produce inputs for the model."""
    args = get_args()
    tokenizer = get_tokenizer()

    tokens = batch['text'].long()
    loss_mask = batch['loss_mask'].long()

    labels = tokens[:, 1:].long().cuda().contiguous()
    tokens = tokens[:, :-1].cuda().contiguous()
    loss_mask = loss_mask[:, 1:].long().cuda().contiguous()

    cls_index = batch['end_of_token_index'].long().cuda().contiguous()
    # print_rank_0("tokens:{}".format(tokens.shape))
    # print_rank_0("labels:{}".format(labels.shape))
    # Get the masks and postition ids.
    attention_mask, _, position_ids = get_ltor_masks_and_position_ids(
        tokens,
        tokenizer.eod,
        args.reset_position_ids,
        args.reset_attention_mask,
        args.eod_mask_loss,
    )

    return tokens, labels, cls_index, loss_mask, attention_mask, position_ids


def _cross_entropy_forward_step(batch, model):
    """Simple forward step with cross-entropy loss."""
    timers = get_timers()

    # Get the batch.
    timers('batch-generator').start()
    try:
        batch_ = next(batch)
    except BaseException:
        batch_ = batch

    tokens, labels, _, loss_mask, attention_mask, position_ids = process_batch(batch_)
    timers('batch-generator').stop()

    # Forward pass through the model.
    output_tensor = model(tokens, position_ids, attention_mask, labels=labels)

    return output_tensor, partial(loss_func, loss_mask)


def main():
    args = get_args()
    
    # if args.epochs > 0:
    #     finetune(
    #         train_valid_datasets_provider,
    #         model_provider,
    #         forward_step=_cross_entropy_forward_step,
    #         end_of_epoch_callback_provider=None,
    #     )
    # else:
    #     args.checkpoint_activations = False
    #     args.no_load_optim = True
    #     args.no_load_rng = True

    #     finetune(
    #         train_valid_datasets_provider,
    #         model_provider,
    #         forward_step=_cross_entropy_forward_step,
    #         end_of_epoch_callback_provider=metrics_func_provider,
    #     )

    args = get_args()
    args.checkpoint_activations = False
    args.epochs = 1

    finetune(
        train_valid_datasets_provider,
        model_provider,
        forward_step=_cross_entropy_forward_step,
        end_of_epoch_callback_provider=metrics_func_provider,
    )
