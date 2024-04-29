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

"""PPL evaluation datasets."""
import os
import itertools

from megatron.training import get_args
from megatron.training.utils import print_rank_0
from megatron.training import get_tokenizer
from megatron.core.datasets.indexed_dataset import IndexedDataset
from tasks.zeroshot_gpt.datasets import _LMDataset

MAX_TEST_DOCS = 500


def build_dataset(task):
    """Helper function to select and build dataset."""
    return _build_kogpt_dataset()


def _build_kogpt_dataset():
    """"""
    args = get_args()
    tokenizer = get_tokenizer()

    assert len(args.valid_data) == 1

    tokenized_docs = IndexedDataset(args.valid_data[0])
    tokenized_docs = [i.tolist() for i in tokenized_docs[:MAX_TEST_DOCS]]

    num_original_tokens = sum(
        [
            len(tokenizer.detokenize(i).replace("\n", " ").split(" "))
            for i in tokenized_docs
        ]
    )

    tokenized_data = list(itertools.chain.from_iterable(tokenized_docs))
    num_tokenized_tokens = len(tokenized_data)
    val_dataset = _LMDataset(
        tokenized_data, # tokenized_data was passed originally
        args.seq_length,
        tokenizer.eod,
        num_original_tokens,
        num_tokenized_tokens,
        args.overlapping_eval,
    )
    val_dataset.name = os.path.basename(args.valid_data[0])
    print_rank_0(
        f" > number of original tokens: {num_original_tokens}, number of tokenized "
        f"tokens: {num_tokenized_tokens}"
    )
    return val_dataset
