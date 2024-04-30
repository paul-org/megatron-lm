from megatron.training import get_args
from megatron.training.utils import print_rank_0
from megatron.core.models.gpt import GPTModel
from tasks_kogpt.finetune_utils import finetune

from .finetune import (
    train_valid_datasets_provider,
    _cross_entropy_forward_step,
)
from .get_scores import valid_bleu_metrics_func_provider


def model_provider(pre_process=True, post_process=True):
    """Build the model."""
    print_rank_0('building multichoice model for dialogue ...')
    model = GPTModel(
        num_tokentypes=0,
        parallel_output=False,
        pre_process=pre_process,
        post_process=post_process,
    )
    return model


def main():
    args = get_args()
    args.activations_checkpoint_method = None

    finetune(
        train_valid_datasets_provider,
        model_provider,
        forward_step=_cross_entropy_forward_step,
        end_of_epoch_callback_provider=valid_bleu_metrics_func_provider,
    )
