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

"""BoolQ."""

import time

import torch
from tqdm import tqdm
from megatron import get_args
from megatron import print_rank_0
from megatron import get_timers
from megatron import get_tokenizer
from megatron import mpu
from megatron.training import communicate
from megatron import print_rank_last, is_last_rank
from megatron.model.gpt_model import GPTModel, GPTModelFirstStage, GPTModelIntermediateStage, GPTModelLastStage
from megatron.utils import get_ltor_masks_and_position_ids_and_pad_loss
from tasks.finetune_utils import build_data_loader
from tasks.finetune_utils import finetune
from tasks.ko_glue.boolq.fewshot.data import BoolQFewShotDataset, get_fewshot_label_dict


def train_valid_datasets_provider():
    """Provide train and validation datasets."""
    args = get_args()
    tokenizer = get_tokenizer()
    train_dataset = BoolQFewShotDataset('boolq_train', args.train_data[0],
                                        tokenizer, args.seq_length, k=args.fewshot_k)
    valid_dataset = BoolQFewShotDataset('boolq_test', args.valid_data[0],
                                        tokenizer, args.seq_length, k=args.fewshot_k)

    return train_dataset, valid_dataset


def model_provider(**kwargs):
    """Build the model."""
    args = get_args()
    print_rank_0('building model for fewshot evaluation ...')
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


def metrics_func_provider():
    """Privde metrics callback function."""
    args = get_args()
    tokenizer = get_tokenizer()

    def single_dataset_provider(datapath):
        return BoolQFewShotDataset('boolq_fewshot_metric', datapath, tokenizer, args.seq_length, k=args.fewshot_k)

    return accuracy_func_provider(single_dataset_provider)


def process_batch(batch):
    """Process batch and produce inputs for the model."""
    args = get_args()
    tokenizer = get_tokenizer()

    tokens_ = batch['text'].long().cuda().contiguous()
    tokens_ = torch.cat((tokens_, tokens_[:, -1:]), dim=1)
    tokens = tokens_[:, :-1].contiguous()
    labels = tokens_[:, 1:].contiguous()
    org_label = batch['label'].long().cuda().contiguous()

    # Get the masks and postition ids.
    attention_mask, loss_mask, position_ids, loss_pad_mask = get_ltor_masks_and_position_ids_and_pad_loss(
        tokens,
        tokenizer.eod,
        args.reset_position_ids,
        args.reset_attention_mask,
        args.eod_mask_loss,
        args.pad_mask_loss,
        tokenizer.pad
    )

    return tokens, labels, org_label, loss_mask, loss_pad_mask, attention_mask, position_ids


def accuracy_func_provider(single_dataset_provider):
    """Provide function that calculates accuracies."""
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
        print_rank_last('calculating metrics ...')
        correct = 0
        total = 0
        for name, dataloader in dataloaders:

            output = calculate_correct_answers(name, model, dataloader,
                                               epoch, output_predictions)
            correct_ans, total_count = output
            correct += correct_ans
            total += total_count
        if is_last_rank():
            percent = float(correct) * 100.0 / float(total)
            print(' >> |epoch: {}| overall: correct / total = {} / {} = '
                  '{:.4f} %'.format(epoch, correct, total, percent))

    return metrics_func


def calculate_correct_answers(name, model, dataloader,
                              epoch, output_predictions):
    """Calculate correct over total answers and return prediction if the
    `output_predictions` is true."""
    args = get_args()
    tokenizer = get_tokenizer()
    start_time = time.time()
    model.eval()
    saved_batch_size = args.micro_batch_size
    with torch.no_grad():
        # For all the batches in the dataset.
        total = 0
        correct = 0
        loss_dict = {}
        for batch in tqdm(dataloader, desc="batches from dataloader"):
            # Run the model forward.
            tokens, labels_, org_label, loss_mask, loss_pad_mask, attention_mask, position_ids = process_batch(batch)
            # For evaluation only mode we use drop_last = False to get all the
            # samples, which means we might not have a full batch, so we
            # adjust batch_size here to actual batch size of data
            actual_batch_size = len(labels_)
            # ... applying sample_multiplier if necessary
            ds = dataloader.dataset
            if hasattr(ds, 'sample_multiplier'):
                actual_batch_size *= ds.sample_multiplier
            args.micro_batch_size = actual_batch_size

            if not mpu.is_pipeline_first_stage():
                input_tensor, _ = communicate(
                    tensor_send_next=None,
                    tensor_send_prev=None,
                    recv_forward=True,
                    recv_backward=False)
            else:
                input_tensor = None

            # Forward pass through the model.
            if mpu.is_pipeline_first_stage():
                assert input_tensor is None
                if mpu.is_pipeline_last_stage():
                    output_tensor = model(tokens, position_ids, attention_mask,
                                          labels=labels_)
                else:
                    output_tensor = model(tokens, position_ids, attention_mask)
            elif mpu.is_pipeline_last_stage():
                assert input_tensor is not None
                output_tensor = model(input_tensor, attention_mask, labels=labels_)
            else:
                assert input_tensor is not None
                output_tensor = model(input_tensor, attention_mask)

            if mpu.is_pipeline_last_stage():

                losses = output_tensor.float()
                pad_masked_losses = losses * loss_pad_mask
                adjusted_loss = torch.sum(pad_masked_losses, 1) / torch.sum(loss_pad_mask, 1)

                u_id_list = batch['uid'].numpy()
                c_id_list = batch['cid'].numpy()
                loss_list = adjusted_loss.cpu().numpy()
                for u_id, c_id, _loss, _token, _label, _org_label in zip(u_id_list, c_id_list, loss_list, tokens, labels_, org_label):

                    tokens_wo_pad = _token[_token != tokenizer.tokenizer.token_to_id('<pad>')].tolist()
                    detokenized_text = tokenizer.detokenize(tokens_wo_pad)

                    # print the sample
                    if u_id in range(1):
                        print_rank_last(' > {}'.format('=' * 50))
                        print_rank_last(' > Loss evaluation for class \'{}\''.format(c_id))
                        print_rank_last(' > [uid-{}|predict-{}|original_label-{}]loss-{:.5f}|token-\n{}\n'.format(
                                        u_id, c_id, _org_label, _loss, detokenized_text))
                    try:
                        loss_dict[u_id]['loss'].update({c_id: _loss})
                    except KeyError:
                        loss_dict[u_id] = {'loss': {c_id: _loss}, 'label': _org_label,
                                           'detokenized_text': detokenized_text}

            else:
                communicate(
                    tensor_send_next=output_tensor,
                    tensor_send_prev=None,
                    recv_forward=False,
                    recv_backward=False)

    if mpu.is_pipeline_last_stage():

        # model.train()
        args.micro_batch_size = saved_batch_size

        # write loss to a file for debug
        loss_file_path = f"{args.sample_output_file}.loss.mbz.{str(args.micro_batch_size)}.k.{str(args.fewshot_k)}"
        with open(loss_file_path, 'w') as f:
            for key, value in dict(sorted(loss_dict.items())).items():
                f.write('%s:%s\n' % (key, value))

        # calculate correction
        class_num = len(get_fewshot_label_dict())
        total = 0
        correct = 0
        for u_id, predict_info in loss_dict.items():

            loss, label = predict_info['loss'], predict_info['label'].item()
            assert class_num == len(loss)
            predicted = min(loss, key=lambda k: loss[k])

            if predicted == label:
                correct += 1
            total += 1

        # All reduce for accuracy
        unreduced = torch.cuda.LongTensor([correct, total])
        torch.distributed.all_reduce(unreduced,
                                     group=mpu.get_data_parallel_group())

        # Print on screen.
        correct_ans = unreduced[0].item()
        total_count = unreduced[1].item()
        percent = float(correct_ans) * 100.0 / float(total_count)
        elapsed_time = time.time() - start_time
        print_rank_last(' > |epoch: {}| metrics for {}|fewshot-k({}): correct / total '
                        '= {} / {} = {:.4f} %, elapsed time (sec): {:.3f}'.format(
                            epoch, name, args.fewshot_k, correct_ans, total_count,
                            percent, elapsed_time))

        return correct_ans, total_count

    return 0, 0


def main():
    finetune(train_valid_datasets_provider, model_provider,
             end_of_epoch_callback_provider=metrics_func_provider)
