# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from typing import Tuple

import torch
import torch.nn.functional as F

from megatron.core.jit import jit_fuser
from megatron.core.tensor_parallel.cross_entropy import VocabParallelCrossEntropy
from megatron.core.tensor_parallel.utils import VocabUtility


@jit_fuser
def calculate_logits_max(vocab_parallel_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates the maximum logits of the predicted tokens.
    """

    vocab_parallel_logits, logits_max = VocabParallelCrossEntropy.calculate_logits_max(
        vocab_parallel_logits
    )

    return vocab_parallel_logits, logits_max


@jit_fuser
def calculate_predicted_logits(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    logits_max: torch.Tensor,
    vocab_start_index: int,
    vocab_end_index: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Calculates the predicted logits for the tokens.
    """
    (target_mask, masked_target_1d, predicted_logits, sum_exp_logits, exp_logits) = (
        VocabParallelCrossEntropy.calculate_predicted_logits(
            vocab_parallel_logits, target, logits_max, vocab_start_index, vocab_end_index
        )
    )

    predicted_logits_sum_exp_logits = torch.cat((predicted_logits, sum_exp_logits))

    return target_mask, masked_target_1d, predicted_logits_sum_exp_logits, exp_logits


@jit_fuser
def calculate_simpo_loss(
    exp_logits: torch.Tensor, predicted_logits_sum_exp_logits: torch.Tensor, loss_mask: torch.Tensor, beta: float, gamma: float, sft_loss_coeff: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates the final cross entropy loss for the tokens.
    """
    split_val = predicted_logits_sum_exp_logits.size()[0] // 2
    predicted_logits, sum_exp_logits = torch.split(predicted_logits_sum_exp_logits, split_val)
    # predicted_logits: [seq_len, 2*bsz]
    # sum_exp_logits: [seq_len, 2*bsz]
    
    logprobs = predicted_logits - torch.log(sum_exp_logits)
    chosen_logprobs = logprobs[:,::2]
    chosen_loss_mask = loss_mask[:,::2]
    rejected_logprobs = logprobs[:,1::2]
    rejected_loss_mask = loss_mask[:,1::2]
    
    # Length normalization
    chosen_norm = chosen_loss_mask / chosen_loss_mask.sum(dim=0, keepdim=True)
    chosen_logprobs = chosen_logprobs * chosen_norm
    rejected_norm = rejected_loss_mask / rejected_loss_mask.sum(dim=0, keepdim=True)
    rejected_logprobs = rejected_logprobs * rejected_norm
    
    logratios = chosen_logprobs - rejected_logprobs
    gamma_logratios = gamma / beta
    dpo_logits = logratios - gamma_logratios
    
    loss = -F.logsigmoid(beta * dpo_logits)
    
    if sft_loss_coeff > 0:
        sft_loss = torch.log(sum_exp_logits[:,::2]) - predicted_logits[:,::2]
        loss = loss + sft_loss * sft_loss_coeff
    
    # Normalize and optionally smooth logits
    exp_logits.div_(sum_exp_logits.unsqueeze(dim=-1))

    return exp_logits, dpo_logits, chosen_norm, rejected_norm, loss


@jit_fuser
def calculate_gradients(
    softmax: torch.Tensor,
    grad_output: torch.Tensor,
    target_mask: torch.Tensor,
    masked_target_1d: torch.Tensor,
) -> torch.Tensor:
    """
    Calculate the logits gradients scaled based on the CE loss
    """
    (grad_2d, arange_1d, softmax_update, grad_input) = (
        VocabParallelCrossEntropy.prepare_gradient_calculation_operands(softmax, target_mask)
    )

    grad_input = VocabParallelCrossEntropy.calculate_gradients(
        grad_2d, arange_1d, masked_target_1d, softmax_update, grad_input, grad_output
    )

    grad_input = grad_input.to(torch.bfloat16)

    return grad_input


class _VocabParallelSimPO(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, loss_mask, beta, gamma, sft_loss_coeff, tp_group):
        """
        Forward implementation for the SimPO loss.
        """
        vocab_parallel_logits, logits_max = calculate_logits_max(vocab_parallel_logits)
        torch.distributed.all_reduce(logits_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)

        # Get the partition's vocab indices
        get_vocab_range = VocabUtility.vocab_range_from_per_partition_vocab_size
        partition_vocab_size = vocab_parallel_logits.size()[-1]
        vocab_start_index, vocab_end_index = get_vocab_range(
            partition_vocab_size, tp_group.rank(), tp_group.size()
        )

        (target_mask, masked_target_1d, predicted_logits_sum_exp_logits, exp_logits) = (
            calculate_predicted_logits(
                vocab_parallel_logits, target, logits_max, vocab_start_index, vocab_end_index
            )
        )

        # All reduce is needed to get the chunks from other GPUs.
        # In the fused case, tensors are batches to invoke a single
        # AllReduce call
        torch.distributed.all_reduce(
            predicted_logits_sum_exp_logits, op=torch.distributed.ReduceOp.SUM, group=tp_group
        )

        exp_logits, dpo_logits, chosen_norm, rejected_norm, loss = calculate_simpo_loss(exp_logits, predicted_logits_sum_exp_logits, loss_mask, beta, gamma, sft_loss_coeff)

        ctx.save_for_backward(exp_logits, target_mask, masked_target_1d, dpo_logits, chosen_norm, rejected_norm)

        # also save scalars that are needed but not tensors
        ctx.beta = beta
        ctx.sft_loss_coeff = sft_loss_coeff

        return loss

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass for SimPO loss.
        """
        (
            exp_logits, 
            target_mask, 
            masked_target_1d, 
            dpo_logits, 
            chosen_norm, 
            rejected_norm
        ) = ctx.saved_tensors
        
        beta = ctx.beta
        sft_loss_coeff = ctx.sft_loss_coeff
        
        seq_len = exp_logits.size(0)
        two_bsz = exp_logits.size(1)  # 2*bsz

        z = beta * dpo_logits
        sigma_neg_z = torch.sigmoid(-z)
        
        # Calculate coefficients for chosen and rejected examples
        chosen_coeff = (beta * sigma_neg_z - sft_loss_coeff) * grad_output * chosen_norm
        rejected_coeff = (-beta * sigma_neg_z) * grad_output * rejected_norm
        
        # Construct per-example gradient
        dlogp_per_example = torch.zeros(seq_len, two_bsz, device=exp_logits.device, dtype=exp_logits.dtype)
        dlogp_per_example[:, ::2] = chosen_coeff
        dlogp_per_example[:, 1::2] = rejected_coeff
        
        # Expand dlogp_per_example to match softmax dimensions
        dlogp_per_example_expanded = dlogp_per_example.unsqueeze(-1)
        
        # Calculate gradients using the softmax (exp_logits)
        # grad_logits = softmax * (dlogp - sum(softmax * dlogp))
        softmax_times_grad = exp_logits * dlogp_per_example_expanded
        
        # Subtract the target positions
        grad_2d = softmax_times_grad - torch.where(
            target_mask.unsqueeze(-1).expand_as(softmax_times_grad),
            dlogp_per_example_expanded.expand_as(softmax_times_grad),
            torch.zeros_like(softmax_times_grad)
        )
        
        grad_vocab_parallel_logits = grad_2d.to(torch.bfloat16)

        return (
            grad_vocab_parallel_logits,
            None, None, None, None, None, None
        )


def fused_vocab_parallel_simpo(vocab_parallel_logits, target, loss_mask, beta, gamma, sft_loss_coeff, tp_group):
    """
    Performs cross entropy loss when logits are split across tensor parallel ranks

    Args:
        vocab_parallel_logits: logits split across tensor parallel ranks
                               dimension is [sequence_length, batch_size, hidden_size]

        target: correct vocab ids of dimseion [sequence_length, micro_batch_size]
        tp_group: the tensor parallel group over which to all reduce

    """    
    return _VocabParallelSimPO.apply(vocab_parallel_logits, target, loss_mask, beta, gamma, sft_loss_coeff, tp_group)
