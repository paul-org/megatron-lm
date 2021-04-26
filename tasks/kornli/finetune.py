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

"""Race."""

from megatron import get_args
from megatron import print_rank_0
from megatron import get_tokenizer
from megatron import mpu
from megatron.model.classification_gpt import Classification, ClassificationFirstStage, ClassificationIntermediateStage, ClassificationLastStage
from tasks.eval_utils import accuracy_func_provider
from tasks.finetune_utils import finetune
from tasks.kornli.data import KoNLIDataset

NUM_CLASSES = 3

def train_valid_datasets_provider():
    """Provide train and validation datasets."""
    args = get_args()
    tokenizer = get_tokenizer()
    train_dataset = KoNLIDataset('konli_train', args.train_data[0],
                                 tokenizer, args.seq_length)
    valid_dataset = KoNLIDataset('konli_test', args.valid_data[0],
                                 tokenizer, args.seq_length)

    return train_dataset, valid_dataset


def model_provider(pre_process=True, post_process=True):
    """Build the model."""
    args = get_args()
    print_rank_0('building multichoice model for Konli ...')
    print_rank_0("world size :{}".format(mpu.get_pipeline_model_parallel_world_size()))
    if mpu.get_pipeline_model_parallel_world_size() > 1:
        # Determine model based on position of stage in pipeline.

        if mpu.is_pipeline_first_stage():
            model = ClassificationFirstStage(num_classes=NUM_CLASSES, num_tokentypes=0)
        elif mpu.is_pipeline_last_stage():
            model = ClassificationLastStage(num_classes=NUM_CLASSES, num_tokentypes=0)
        else:
            model = ClassificationIntermediateStage(num_classes=NUM_CLASSES, num_tokentypes=0)
    else:
        model = Classification(num_classes=NUM_CLASSES, num_tokentypes=0)

    return model


def metrics_func_provider():
    """Privde metrics callback function."""
    args = get_args()
    tokenizer = get_tokenizer()

    def single_dataset_provider(datapath):
        return KoNLIDataset('konli_metric', datapath, tokenizer, args.seq_length)

    return accuracy_func_provider(single_dataset_provider)


def main():

    finetune(train_valid_datasets_provider, model_provider,
             end_of_epoch_callback_provider=metrics_func_provider)
