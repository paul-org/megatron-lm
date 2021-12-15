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

import math

from functools import partial

from megatron import get_args
from megatron import is_last_rank
from megatron import print_rank_0
from megatron import print_rank_last
from megatron import get_timers
from megatron import get_tokenizer
from megatron import mpu

from megatron.training import evaluate
from megatron.model.gpt_model import GPTModel
from megatron.utils import get_ltor_masks_and_position_ids
from pretrain_gpt import loss_func
from tasks_kogpt.finetune_utils import (
    _build_train_valid_dataloaders,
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
        parallel_output=False,
        pre_process=pre_process,
        post_process=post_process,
    )
    return model


def metrics_func_provider():
    """Privde metrics callback function."""
    train_dataset, valid_dataset = train_valid_datasets_provider()
    train_dataloader, valid_dataloader = _build_train_valid_dataloaders(
        train_dataset,
        valid_dataset,
    )    

    def metrics_func(model, epoch, output_predictions=False):
        total_loss_dict = evaluate(
            _cross_entropy_forward_step,
            valid_dataloader,
            model,
            verbose=False,
        )
        if is_last_rank():
            log = []
            length = 0
            string = ' validation loss at epoch {} | '.format(epoch)
            for key in total_loss_dict:
                string += '{} value: {:.6E} | '.format(key, total_loss_dict[key].item())
                ppl = math.exp(min(20, total_loss_dict[key].item()))
                string += '{} PPL: {:.6E} | '.format(key, ppl)
            log.append(string)
            length = max(length, len(string))

            print_rank_last('-' * (length + 1))
            print_rank_last('[PPL Dataset Evaluation]'+'\n')
            print_rank_last('\n'.join(log))
            print_rank_last('-' * (length + 1))

    return metrics_func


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


def evaluate_and_print_results_for_ppl(
    prefix,
    forward_step_func,
    data_iterator_list,
    model,
    iteration,
    ppl_cross_entropy_max=20,
    verbose=False
):
    args = get_args()
    log = []
    length = 0

    for ppl_ds_name, data_iterator in data_iterator_list:
        total_loss_dict = evaluate(forward_step_func, data_iterator, model, verbose)
        string = ' {} : validation loss at {} | '.format(ppl_ds_name, prefix)
        for key in total_loss_dict:
            string += '{} value: {:.6E} | '.format(key, total_loss_dict[key].item())
            ppl = math.exp(min(ppl_cross_entropy_max, total_loss_dict[key].item()))
            string += '{} PPL: {:.6E} | '.format(key, ppl)
            # if is_last_rank():
            #     writer.add_scalar('PPL Corpus/{}| {} value-validation'.format(ppl_ds_name, key),
            #                       total_loss_dict[key].item(),
            #                       iteration)
            #     writer.add_scalar('PPL Corpus/{}| {} ppl-validation'.format(ppl_ds_name, key), ppl, iteration)
            #     writer.add_scalar('PPL Corpus/{}| {} value-validation vs samples'.format(ppl_ds_name, key),
            #                       total_loss_dict[key].item(),
            #                       args.consumed_train_samples)
            #     writer.add_scalar('PPL Corpus/{}| {} ppl-validation vs samples'.format(ppl_ds_name, key), ppl,
            #                       args.consumed_train_samples)
        log.append(string)
        length = max(length, len(string))

    print_rank_last('-' * (length + 1))
    print_rank_last('[PPL Dataset Evaluation]'+'\n')
    print_rank_last('\n'.join(log))
    print_rank_last('-' * (length + 1))

    if is_last_rank():
        with open(args.save + '/ppl.txt', 'w') as f:
            f.write('\n'.join(log))


def metrics_func_provider2():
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


def main():
    args = get_args()
    args.epochs = 1
    args.activations_checkpoint_method = None

    finetune(
        train_valid_datasets_provider,
        model_provider,
        forward_step=_cross_entropy_forward_step,
        end_of_epoch_callback_provider=metrics_func_provider,
    )

    args.epochs = 0
    args.consumed_train_samples = 0
    args.consumed_valid_samples = 0
    finetune(
        train_valid_datasets_provider,
        model_provider,
        forward_step=_cross_entropy_forward_step,
        end_of_epoch_callback_provider=metrics_func_provider2,
    )
