import json
import math
import os

from megatron import get_args
from megatron import get_tensorboard_writer
from megatron import is_last_rank
from megatron import print_rank_last
from megatron.core import mpu
from megatron.data.data_samplers import build_pretraining_data_loader
from megatron.data.gpt_dataset import GPTDataset, get_indexed_dataset_


def build_ppl_data_iterator(build_ppl_datasets_provider):
    args = get_args()
    ppl_dataloader_list = []
    print_rank_last("> building ppl datasets ...")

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
    data_prefix, data_impl, ppl_num_samples, seq_length, seed, skip_warmup, idx_path
):
    """build ppl datasets"""

    ppl_datasets = []
    # Indexed dataset.
    for prefix in data_prefix:
        indexed_dataset = get_indexed_dataset_(prefix, data_impl, skip_warmup)
        total_num_of_documents = indexed_dataset.sizes.shape[0]
        documents = np.arange(0, total_num_of_documents, step=1, dtype=np.int32)
        name = prefix.split("/")[-1]
        ppl_dataset = GPTDataset(
            name,
            prefix,
            documents,
            indexed_dataset,
            ppl_num_samples,
            seq_length,
            seed,
            idx_path,
        )
        ppl_datasets.append((name, ppl_dataset))

    print_rank_last(" > finished building indexed ppl dataset ")

    return ppl_datasets



def ppl_datasets_provider(num_samples):
    args = get_args()

    print_rank_last("> building ppl datasets for GPT ...")
    ppl_ds_list = build_ppl_datasets(
        data_prefix=args.ppl_data_path,
        data_impl=args.data_impl,
        ppl_num_samples=num_samples,
        seq_length=args.seq_length,
        seed=args.seed,
        skip_warmup=(not args.mmap_warmup),
        idx_path=args.idx_path,
    )
    print_rank_last("> finished creating evaluation ppl datasets ...")

    return ppl_ds_list


def save_settings(args):

    settings_path = args.save_settings_path
    if not settings_path:
        return

    print(f" > save settings to: {settings_path}")
    os.makedirs(os.path.dirname(settings_path), exist_ok=True)
    with open(settings_path, "w") as f:
        json.dump({key: str(getattr(args, key)) for key in vars(args)}, f, indent=2)
