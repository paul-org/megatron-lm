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

import torch
from megatron import get_args
from megatron import print_rank_0
from megatron import get_timers
from megatron import get_tokenizer
from megatron import mpu
from megatron.model.gpt_model import GPTModel, GPTModelFirstStage, GPTModelIntermediateStage, GPTModelLastStage
from megatron.utils import average_losses_across_data_parallel_group
from megatron.utils import get_ltor_masks_and_position_ids
from tasks.finetune_utils import build_data_loader
from tasks.finetune_utils import finetune
from tasks.summarization.data import SummaryDataset

def train_valid_datasets_provider(task_type='abstractive'):
    """Provide train and validation datasets."""
    args = get_args()
    tokenizer = get_tokenizer()
    train_dataset = SummaryDataset('summary_train', args.train_data[0],
                               tokenizer, args.seq_length, task_type=task_type)
    valid_dataset = SummaryDataset('summary_test', args.valid_data[0],
                               tokenizer, args.seq_length, task_type=task_type)


    return train_dataset, valid_dataset


def model_provider(pre_process=True, post_process=True):
    """Build the model."""
    args = get_args()
    print_rank_0('building multichoice model for summarization ...')
    print_rank_0("world size :{}".format(mpu.get_pipeline_model_parallel_world_size()))
    if mpu.get_pipeline_model_parallel_world_size() > 1:
        # Determine model based on position of stage in pipeline.

        if mpu.is_pipeline_first_stage():
            model = GPTModelFirstStage(num_tokentypes=0)
        elif mpu.is_pipeline_last_stage():
            model = GPTModelLastStage(num_tokentypes=0, parallel_output=True)
        else:
            model = GPTModelIntermediateStage(num_tokentypes=0)
    else:
        model = GPTModel(num_tokentypes=0, parallel_output=True)

    return model


def ppl_func_provider(single_dataset_provider):
    """Provide function that calculates ppl"""
    args = get_args()

    # Build dataloaders.
    datapaths = args.valid_data
    dataloaders = []
    for datapath in datapaths:
        dataset = single_dataset_provider(datapath)
        dataloader = build_data_loader(
            dataset, args.micro_batch_size, num_workers=args.num_workers,
            drop_last=(mpu.get_data_parallel_world_size() > 1))
        dataloaders.append((dataset.dataset_name, dataloader))

    def metrics_func(model, epoch, output_predictions=False):
        print_rank_0('calculating metrics ...')

    return metrics_func


def metrics_func_provider():
    """Privde metrics callback function."""
    args = get_args()
    tokenizer = get_tokenizer()
    task_type = 'abstractive'

    def single_dataset_provider(datapath):
        return SummaryDataset('summary_metric', args.valid_data[0],
                               tokenizer, args.seq_length, task_type=task_type)

    return ppl_func_provider(single_dataset_provider)


def process_batch(batch):
    """Process batch and produce inputs for the model."""
    args = get_args()
    tokenizer = get_tokenizer()

    tokens = batch['text'].long()
    labels = tokens[:,1:].long().cuda().contiguous()
    tokens = tokens[:, :-1].cuda().contiguous()

    cls_index = batch['end_of_token_index'].long().cuda().contiguous()
    # print("tokens:{}".format(tokens.shape))
    # print("labels:{}".format(labels.shape))
    # Get the masks and postition ids.
    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        tokens,
        tokenizer.eod,
        args.reset_position_ids,
        args.reset_attention_mask,
        args.eod_mask_loss)

    return tokens, labels, cls_index, loss_mask, attention_mask, position_ids


def _cross_entropy_forward_step(batch, model, input_tensor):
    args = get_args()
    """Simple forward step with cross-entropy loss."""
    timers = get_timers()

    # Get the batch.
    timers('batch-generator').start()
    try:
        batch_ = next(batch)
    except BaseException:
        batch_ = batch

    tokens, labels, cls_index, loss_mask, attention_mask, position_ids = process_batch(batch_)
    timers('batch-generator').stop()

    # Forward pass through the model.
    if mpu.is_pipeline_first_stage():
        assert input_tensor is None
        if mpu.is_pipeline_last_stage():
            output_tensor = model(tokens, position_ids, attention_mask,
                                labels=labels)
        else:
            output_tensor = model(tokens, position_ids, attention_mask)
    elif mpu.is_pipeline_last_stage():
        assert input_tensor is not None
        output_tensor = model(input_tensor, attention_mask, labels=labels)
    else:
        assert input_tensor is not None
        output_tensor = model(input_tensor, attention_mask)


    if mpu.is_pipeline_last_stage():
        losses = output_tensor.float()
        loss_mask = loss_mask.view(-1).float()
        # print_rank_0(loss_mask)
        # print_rank_0(loss_mask.sum())
        loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum()

        # TODO: test
        # logits = output_tensor
        # # Cross-entropy loss.
        # loss_func = torch.nn.CrossEntropyLoss()
        # loss = loss_func(logits.contiguous().float(), labels)

        # Reduce loss for logging.
        averaged_loss = average_losses_across_data_parallel_group([loss])

        return loss, {'lm loss': averaged_loss[0]}
    return output_tensor


def main():
    finetune(train_valid_datasets_provider, model_provider,
             forward_step=_cross_entropy_forward_step,
             end_of_epoch_callback_provider=metrics_func_provider)