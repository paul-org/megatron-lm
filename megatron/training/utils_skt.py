import json
import numpy as np
import os
import torch

from megatron.training import get_args
from megatron.training import get_tokenizer
from megatron.training.utils import print_rank_0
from megatron.core import parallel_state
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.gpt_dataset import GPTDataset
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.utils import Split
from megatron.legacy.data.data_samplers import build_pretraining_data_loader


def build_ppl_data_iterator():
    args = get_args()
    ppl_dataloader_list = []
    print_rank_0("> building ppl datasets ...")

    ppl_iters = (args.train_iters // args.ppl_eval_interval + 1) * args.eval_iters
    ppl_num_samples = ppl_iters * args.global_batch_size

    # Build the datasets for rank zero
    # The other ranks will use the cached datasets.
    if torch.distributed.get_rank() == 0:
        ppl_ds_list = build_ppl_datasets_provider(args.ppl_data_path, ppl_num_samples)
    torch.distributed.barrier()

    if parallel_state.get_tensor_model_parallel_rank() == 0:
        # Build datasets except for rank zero.
        if torch.distributed.get_rank() != 0:
            ppl_ds_list = build_ppl_datasets_provider(args.ppl_data_path, ppl_num_samples)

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


def build_ppl_datasets_provider(data_prefix, ppl_num_samples):
    """Build a list of ppl datasets.

    Args:
        num_samples: number of samples per PPL dataset
    """
    print_rank_0("> building ppl datasets for GPT ...")

    """build ppl datasets"""
    ppl_datasets = []

    for prefix in data_prefix:
        name = os.path.basename(prefix)
        ppl_dataset = ppl_dataset_provider(prefix, ppl_num_samples)
        ppl_datasets.append((name, ppl_dataset))

    assert len(ppl_datasets) > 0, "No ppl dataset found"
    print_rank_0("> finished building indexed ppl dataset")
    return ppl_datasets


def ppl_dataset_provider(prefix, num_samples):
    """Build the train test and validation datasets.

    Args:
        train_val_test_num_samples : A list containing the number of samples in train test and validation.
    """
    args = get_args()

    config = make_config(prefix, args)

    print_rank_0("> building a PPL dataset for GPT ...")

    _, _, ppl_test_ds = BlendedMegatronDatasetBuilder(
        GPTDataset,
        [0, 0, num_samples],
        is_dataset_built_on_rank,
        config
    ).build()

    print_rank_0("> finished creating a PPL dataset ...")

    return ppl_test_ds


def make_config(prefix, args):
    tokenizer = get_tokenizer()

    return GPTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=None,
        blend_per_split=[
            None, None, ([prefix], None)
        ],
        split=None,
        num_dataset_builder_threads=args.num_dataset_builder_threads,
        path_to_cache=args.data_cache_path,
        mmap_bin_files=args.mmap_bin_files,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        create_attention_mask=args.create_attention_mask_in_dataloader,
    )


def is_dataset_built_on_rank():
    return (
        parallel_state.is_pipeline_first_stage() or parallel_state.is_pipeline_last_stage()
    ) and parallel_state.get_tensor_model_parallel_rank() == 0


def save_settings(args):
    settings_path = args.save_settings_path
    if not settings_path:
        return

    print_rank_0(f" > save settings to: {settings_path}")
    os.makedirs(os.path.dirname(settings_path), exist_ok=True)
    with open(settings_path, "w") as f:
        json.dump({key: str(getattr(args, key)) for key in vars(args)}, f, indent=2)
