import json
import numpy as np
import os
import torch

from megatron.training import get_args
from megatron.training.utils import print_rank_0
from megatron.core import parallel_state
from megatron.core.datasets.gpt_dataset import GPTDataset
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.utils import Split
from megatron.legacy.data.data_samplers import build_pretraining_data_loader


def build_ppl_data_iterator(build_ppl_datasets_provider):
    args = get_args()
    ppl_dataloader_list = []
    print_rank_0("> building ppl datasets ...")

    ppl_iters = (args.train_iters // args.eval_interval + 1) * args.eval_iters
    ppl_num_samples = ppl_iters * args.global_batch_size

    # Build the datasets for rank zero
    # The other ranks will use the cached datasets.
    if torch.distributed.get_rank() == 0:
        ppl_ds_list = build_ppl_datasets_provider(ppl_num_samples)
    torch.distributed.barrier()

    if parallel_state.get_tensor_model_parallel_rank() == 0:
        # Build datasets except for rank zero.
        if torch.distributed.get_rank() != 0:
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
    ppl_datasets = []

    for prefix in data_prefix:
        name = os.path.basename(prefix)
        ppl_dataset = build_indexed_dataset(prefix, ppl_num_samples, config)
        ppl_datasets.append((name, ppl_dataset))

    print_rank_0(" > finished building indexed ppl dataset ")

    assert len(ppl_datasets) > 0, "no ppl dataset found"
    return ppl_datasets


def build_indexed_dataset(prefix, ppl_num_samples, config):
    indexed_dataset = IndexedDataset(prefix)
    num_of_documents = len(indexed_dataset)
    documents = np.arange(0, num_of_documents, step=1, dtype=np.int32)
    ppl_dataset = GPTDataset(
                indexed_dataset,
                documents,
                ppl_num_samples,
                Split.test,
                config
            )

    return ppl_dataset


def save_settings(args):
    settings_path = args.save_settings_path
    if not settings_path:
        return

    print_rank_0(f" > save settings to: {settings_path}")
    os.makedirs(os.path.dirname(settings_path), exist_ok=True)
    with open(settings_path, "w") as f:
        json.dump({key: str(getattr(args, key)) for key in vars(args)}, f, indent=2)
