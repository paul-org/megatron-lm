from megatron import get_args
from tasks_kogpt.finetune_utils import finetune

from .finetune import (
    train_valid_datasets_provider,
    model_provider,
    _cross_entropy_forward_step,
    valid_bleu_metrics_func_provider,
)

def main():
    args = get_args()
    args.activations_checkpoint_method = None

    finetune(
        train_valid_datasets_provider,
        model_provider,
        forward_step=_cross_entropy_forward_step,
        end_of_epoch_callback_provider=valid_bleu_metrics_func_provider,
    )
