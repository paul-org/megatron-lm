# -*- coding: utf-8 -*-
"""KoBEST HellaSwag"""

from megatron.training import get_args
from megatron.training.utils import print_rank_0
from megatron.training import get_tokenizer
from megatron.model.multiple_choice_gpt import MultipleChoice
from tasks_kogpt.eval_utils.multiple_choice import accuracy_func_provider
from tasks_kogpt.finetune_utils import finetune
from megatron.training.arguments import core_transformer_config_from_args
from .data import KoBestHellaSwagDataset, KoBestHellaSwagFinetuneDataset


def train_valid_datasets_provider():
    """Provide train and validation datasets."""
    args = get_args()
    tokenizer = get_tokenizer()
    train_dataset = KoBestHellaSwagFinetuneDataset(
        f"{args.task}_train", args.train_data[0], tokenizer, args.seq_length
    )
    valid_dataset = KoBestHellaSwagFinetuneDataset(
        f"{args.task}_test", args.valid_data[0], tokenizer, args.seq_length
    )

    return train_dataset, valid_dataset


def model_provider(pre_process=True, post_process=True):
    """Build the model."""
    args = get_args()
    config = core_transformer_config_from_args(args)

    print_rank_0(f"building text MultipleChoice model for {args.task} ...")
    model = MultipleChoice(
        config=config,
        # num_classes=KoBestHellaSwagDataset.num_classes,
        num_tokentypes=0,
        pre_process=pre_process,
        post_process=post_process,
    )

    return model


def metrics_func_provider():
    """Privde metrics callback function."""
    args = get_args()
    tokenizer = get_tokenizer()

    def single_dataset_provider(datapath):
        return KoBestHellaSwagFinetuneDataset(
            f"{args.task}_finetune", datapath, tokenizer, args.seq_length
        )

    return accuracy_func_provider(single_dataset_provider)


def main():
    finetune(
        train_valid_datasets_provider,
        model_provider,
        end_of_epoch_callback_provider=metrics_func_provider,
    )
