# coding=utf-8
"""summarization."""

from functools import partial

from megatron.training import get_args
from megatron.training.utils import print_rank_0
from megatron.training import get_timers
from megatron.training import get_tokenizer
from megatron.core import parallel_state
from megatron.core.models.gpt import GPTModel
from megatron.training.utils import get_ltor_masks_and_position_ids
from pretrain_gpt import loss_func
from tasks.finetune_utils import build_data_loader, finetune
from megatron.training.arguments import core_transformer_config_from_args
from .data import SummaryDataset


def train_valid_datasets_provider(task_type='abstractive'):
    """Provide train and validation datasets."""
    args = get_args()
    tokenizer = get_tokenizer()
    train_dataset = SummaryDataset(
        f"{args.task}_train", args.train_data[0], tokenizer, args.seq_length, task_type=task_type
    )
    valid_dataset = SummaryDataset(
        f"{args.task}_test", args.valid_data[0], tokenizer, args.seq_length, task_type=task_type
    )

    return train_dataset, valid_dataset


def model_provider(pre_process=True, post_process=True):
    """Build the model."""
    args = get_args()
    config = core_transformer_config_from_args(args)

    print_rank_0(f"building multichoice model for {args.task} ...")
    model = GPTModel(
        config=config,
        num_tokentypes=0,
        parallel_output=True,
        pre_process=pre_process,
        post_process=post_process
    )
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
            drop_last=(parallel_state.get_data_parallel_world_size() > 1))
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
    labels = tokens[:, 1:].long().cuda().contiguous()
    tokens = tokens[:, :-1].cuda().contiguous()

    cls_index = batch['end_of_token_index'].long().cuda().contiguous()
    # print_rank_0("tokens:{}".format(tokens.shape))
    # print_rank_0("labels:{}".format(labels.shape))
    # Get the masks and postition ids.
    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        tokens,
        tokenizer.eod,
        args.reset_position_ids,
        args.reset_attention_mask,
        args.eod_mask_loss)

    return tokens, labels, cls_index, loss_mask, attention_mask, position_ids


def _cross_entropy_forward_step(batch, model):
    """Simple forward step with cross-entropy loss."""
    timers = get_timers()

    # Get the batch.
    timers('batch-generator').start()
    try:
        batch_ = next(batch)
    except BaseException:
        batch_ = batch

    tokens, labels, _, loss_mask, attention_mask, position_ids = process_batch(batch_)
    timers('batch-generator').stop()

    # Forward pass through the model.
    output_tensor = model(tokens, position_ids, attention_mask, labels=labels)

    return output_tensor, partial(loss_func, loss_mask)


def main():
    finetune(train_valid_datasets_provider, model_provider,
             forward_step=_cross_entropy_forward_step,
             end_of_epoch_callback_provider=metrics_func_provider)
