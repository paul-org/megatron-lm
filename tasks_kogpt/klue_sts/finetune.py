# coding=utf-8
"""KLUE STS"""

from megatron.training import get_args
from megatron.training.utils import print_rank_0
from megatron.training import get_tokenizer
from megatron.model.classification_gpt import Classification
from tasks_kogpt.eval_utils.text_similarity import accuracy_func_provider
from tasks_kogpt.finetune_utils import finetune
from tasks_kogpt.finetune_utils import _mse_forward_step
from megatron.training.arguments import core_transformer_config_from_args
from .data import KlueSTSDataset


def train_valid_datasets_provider():
    """Provide train and validation datasets."""
    args = get_args()
    tokenizer = get_tokenizer()
    train_dataset = KlueSTSDataset(
        f"{args.task}_train", args.train_data[0], tokenizer, args.seq_length, is_train=True
    )
    valid_dataset = KlueSTSDataset(
        f"{args.task}_test", args.valid_data[0], tokenizer, args.seq_length, is_train=False
    )

    return train_dataset, valid_dataset


def model_provider(pre_process=True, post_process=True):
    """Build the model."""
    args = get_args()
    config = core_transformer_config_from_args(args)

    print_rank_0(f"building text similarity model for {args.task} ...")
    model = Classification(
        config=config,
        num_classes=KlueSTSDataset.num_classes,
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
        return KlueSTSDataset(
            f"{args.task}_finetune", datapath, tokenizer, args.seq_length, is_train=False
        )

    return accuracy_func_provider(single_dataset_provider)


def main():
    finetune(
        train_valid_datasets_provider,
        model_provider,
        forward_step=_mse_forward_step,
        end_of_epoch_callback_provider=metrics_func_provider,
    )
