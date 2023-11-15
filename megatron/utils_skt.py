import json
import numpy as np
import os
import torch

from megatron import get_args
from megatron import print_rank_0
from megatron.core import mpu
from megatron.core.datasets.gpt_dataset import GPTDataset
from megatron.core.datasets.indexed_dataset import MMapIndexedDataset
from megatron.core.datasets.utils import Split
from megatron.data.data_samplers import build_pretraining_data_loader


def build_ppl_data_iterator(build_ppl_datasets_provider):
    args = get_args()
    ppl_dataloader_list = []
    print_rank_0("> building ppl datasets ...")

    if mpu.get_tensor_model_parallel_rank() == 0:
        ppl_iters = (args.train_iters // args.eval_interval + 1) * args.eval_iters

        # test_iters = args.eval_iters
        ppl_num_samples = ppl_iters * args.global_batch_size

        # Build the datasets.
        ppl_ds_list = build_ppl_datasets_provider(ppl_num_samples)

        # Build dataloders.
        ppl_dataloader_list = [
            (
                name,
                build_pretraining_data_loader(ppl_dataset, args.consumed_valid_samples),
            )
            for name, ppl_dataset in ppl_ds_list
        ]

    # Build iterators.
    ppl_dataloader_list = [
        (name, iter(data_loader)) for name, data_loader in ppl_dataloader_list
    ]

    return ppl_dataloader_list


def build_ppl_datasets(
    data_prefix, ppl_num_samples, config
):
    """build ppl datasets"""
    if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        for prefix in data_prefix:
            # make npy cache
            _ = MMapIndexedDataset(prefix)

    torch.distributed.barrier()

    ppl_datasets = []
    for prefix in data_prefix:
        indexed_dataset = MMapIndexedDataset(prefix)
        num_of_documents = len(indexed_dataset)
        documents = np.arange(0, num_of_documents, step=1, dtype=np.int32)
        name = prefix.split("/")[-1]
        ppl_dataset = GPTDataset(
            indexed_dataset,
            documents,
            ppl_num_samples,
            Split.test,
            config
        )
        ppl_datasets.append((name, ppl_dataset))

    print_rank_0(" > finished building indexed ppl dataset ")

    return ppl_datasets


def save_settings(args):
    settings_path = args.save_settings_path
    if not settings_path:
        return

    print(f" > save settings to: {settings_path}")
    os.makedirs(os.path.dirname(settings_path), exist_ok=True)
    with open(settings_path, "w") as f:
        json.dump({key: str(getattr(args, key)) for key in vars(args)}, f, indent=2)
