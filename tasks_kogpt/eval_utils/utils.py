import torch

from megatron.training.utils import get_ltor_masks_and_position_ids


def get_ltor_masks_and_position_ids_and_pad_loss(
    data,
    eod_token,
    reset_position_ids,
    reset_attention_mask,
    eod_mask_loss,
    pad_mask_loss,
    pad_token,
):
    """Build masks and position id for left to right model."""

    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        data, eod_token, reset_position_ids, reset_attention_mask, eod_mask_loss
    )

    assert pad_token is not None
    loss_pad_mask = torch.ones(data.size(), dtype=torch.float, device=data.device)
    if pad_mask_loss:
        loss_pad_mask[data == pad_token] = 0.0

    return attention_mask, loss_mask, position_ids, loss_pad_mask
