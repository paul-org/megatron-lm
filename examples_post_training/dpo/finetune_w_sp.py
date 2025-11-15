"""Pretrain GPT."""

import os
import torch
from functools import partial
from contextlib import nullcontext
import inspect
import io
import json
import yaml
import sys
import gc
import pickle
import zlib
from tqdm import tqdm
import transformers
import numpy as np
import pandas as pd
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from typing import List, Optional, Tuple, Union
from megatron.core import mpu, tensor_parallel, parallel_state
from megatron.core.enums import ModelType
from megatron.core.rerun_state_machine import get_rerun_state_machine
import megatron.legacy.model
from megatron.core.models.gpt import GPTModel
from megatron.core.utils import StragglerDetector
from megatron.core.transformer.spec_utils import import_module
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.yaml_arguments import core_transformer_config_from_yaml
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.heterogeneous.heterogeneous_layer_specs import (
    get_gpt_heterogeneous_layer_spec,
)

from megatron.training import get_args, get_timers, get_tokenizer, pretrain, print_rank_0
from megatron.training.utils import (
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    get_ltor_masks_and_position_ids
)

import megatron.legacy.model  # isort: skip

# NOTE: Loading `megatron.legacy.model` earlier fails due to circular import

from megatron.post_training.arguments import add_modelopt_args, modelopt_args_enabled
from megatron.post_training.loss_func import loss_func as loss_func_modelopt
from megatron.post_training.model_provider import model_provider as model_provider_modelopt
from megatron.post_training.non_loss_data_func import report_draft_acceptance_length

has_nvidia_modelopt = True


import prompt_builder
from get_preference_dataset import get_batch_iterator

stimer = StragglerDetector()
EOD="<|endoftext|>"
IGNORE_INDEX = -100


def _make_r_io_base(f, mode: str):
    if not isinstance(f, io.IOBase):
        f = open(f, mode=mode)
    return f


def jload(f, mode="r"):
    """Load a .json file into a dictionary."""
    f = _make_r_io_base(f, mode)
    jdict = json.load(f)
    f.close()
    return jdict


def yload(f, mode="r"):
    f = _make_r_io_base(f, mode)
    ydict = yaml.load(f, Loader=yaml.FullLoader)
    f.close()
    return ydict


def get_eod_id():
    tokenizer = get_tokenizer()
    hf_tokenizer = tokenizer._tokenizer
    return hf_tokenizer.convert_tokens_to_ids(EOD)


def get_pad_id():
    tok = get_tokenizer()._tokenizer
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None or pad_id == -1:
        return get_eod_id()
    return pad_id


def load_filelist_by_split(dataset_path, split='train'):
    df = pd.read_csv(dataset_path)
    filtered_df = df[df["split"].isin([split])]
    file_list = filtered_df["dir_or_path"].tolist()
    return file_list


def model_provider(
    pre_process=True, post_process=True, vp_stage: Optional[int] = None
) -> Union[GPTModel, megatron.legacy.model.GPTModel]:
    """Builds the model.

    If you set the use_legacy_models to True, it will return the legacy GPT model and if not the mcore GPT model.

    Args:
        pre_process (bool, optional): Set to true if you need to compute embedings. Defaults to True.
        post_process (bool, optional): Set to true if you need to want to compute output logits/loss. Defaults to True.


    Returns:
        Union[GPTModel, megatron.legacy.model.GPTModel]: The returned model
    """
    args = get_args()

    if has_nvidia_modelopt and modelopt_args_enabled(args):  # [ModelOpt]
        return model_provider_modelopt(pre_process, post_process)

    use_te = args.transformer_impl == "transformer_engine"

    if args.record_memory_history:
        torch.cuda.memory._record_memory_history(
            True,
            # keep 100,000 alloc/free events from before the snapshot
            trace_alloc_max_entries=100000,
            # record stack information for the trace events
            trace_alloc_record_context=True,
        )

        def oom_observer(device, alloc, device_alloc, device_free):
            # snapshot right after an OOM happened
            print('saving allocated state during OOM')
            snapshot = torch.cuda.memory._snapshot()
            from pickle import dump

            dump(
                snapshot,
                open(f"oom_rank-{torch.distributed.get_rank()}_{args.memory_snapshot_path}", 'wb'),
            )

        torch._C._cuda_attach_out_of_memory_observer(oom_observer)

    print_rank_0('building GPT model ...')
    # Experimental loading arguments from yaml
    if args.yaml_cfg is not None:
        config = core_transformer_config_from_yaml(args, "language_model")
    else:
        config = core_transformer_config_from_args(args)

    if args.use_legacy_models:
        raise ValueError("Legacy models are not supported for DPO")
    else:  # using core models
        if args.spec is not None:
            transformer_layer_spec = import_module(args.spec)
        else:
            if args.num_experts:
                # Define the decoder block spec
                transformer_layer_spec = get_gpt_decoder_block_spec(
                    config, use_transformer_engine=use_te, normalization=args.normalization
                )
            elif args.heterogeneous_layers_config_path is not None:
                transformer_layer_spec = get_gpt_heterogeneous_layer_spec(config, use_te)
            else:
                # Define the decoder layer spec
                if use_te:
                    transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
                        args.num_experts,
                        args.moe_grouped_gemm,
                        args.qk_layernorm,
                        args.multi_latent_attention,
                        args.moe_use_legacy_grouped_gemm,
                    )
                else:
                    transformer_layer_spec = get_gpt_layer_local_spec(
                        args.num_experts,
                        args.moe_grouped_gemm,
                        args.qk_layernorm,
                        args.multi_latent_attention,
                        args.moe_use_legacy_grouped_gemm,
                        normalization=args.normalization,
                    )
        mtp_block_spec = None
        if args.mtp_num_layers is not None:
            mtp_block_spec = get_gpt_mtp_block_spec(
                config, transformer_layer_spec, use_transformer_engine=use_te
            )

        model = GPTModel(
            config=config,
            transformer_layer_spec=transformer_layer_spec,
            vocab_size=args.padded_vocab_size,
            max_sequence_length=args.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
            parallel_output=True,
            share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
            position_embedding_type=args.position_embedding_type,
            rotary_percent=args.rotary_percent,
            rotary_base=args.rotary_base,
            rope_scaling=args.use_rope_scaling,
            mtp_block_spec=mtp_block_spec,
            vp_stage=vp_stage,
            training_mode='simpo',
            dpo_beta=args.dpo_beta,
            simpo_gamma=args.simpo_gamma,
            sft_loss_coeff=args.dpo_sft_loss_coeff,
        )

        if args.freeze_decoder:
            for param in model.decoder.parameters():
                param.requires_grad = False

    return model


def get_batch(data_iterator):
    """Generate a batch."""
    # TODO: this is pretty hacky, find a better way
    if (not mpu.is_pipeline_first_stage()) and (not mpu.is_pipeline_last_stage()):
        return None, None, None, None, None, None

    args = get_args()

    # Broadcast data since only TP rank-0 has the data_iterator.
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None
    data_b = tensor_parallel.broadcast_data(["input_ids", "loss_mask"], data, torch.int64)
    

    # Unpack the data received.
    tokens_ = data_b["input_ids"]
    loss_mask_ = data_b["loss_mask"]
    
    
    # Unsqueeze inputs 
    # DPO use dummy microbatch
    assert len(tokens_.shape) == 3 and tokens_.shape[0] == 1
    assert len(loss_mask_.shape) == 3 and loss_mask_.shape[0] == 1
    tokens_ = tokens_.squeeze(dim=0)
    loss_mask_ = loss_mask_.squeeze(dim=0)
    
    # print(f"[DEBUG] tokens_ shape: {tokens_.shape}, loss_mask_ shape: {loss_mask_.shape}, cu_lengths shape: {cu_lengths.shape}")

    tokens = tokens_[:, : args.seq_length].contiguous()
    loss_mask = loss_mask_[:, : args.seq_length].contiguous()
    labels = tokens_[:, 1 : 1 + args.seq_length].contiguous()
    # answer_only_loss_mask = data_b["loss_mask"][:, 1 : 1 + args.seq_length].contiguous()

    # If cu_lengths and max_length are non-dummy, construct PackedSeqParams. Otherwise, leave it at None.
    # if cu_lengths.shape != torch.Size([1, 1]):
    #     assert (
    #         cu_lengths.shape[0] == max_length.shape[0] == 1
    #     ), "micro-batch-size must be 1 for packing"
    #     cu_lengths = cu_lengths[0]
    #     max_length = max_length[0]

    # Get the masks and postition ids.
    attention_mask, _, position_ids = get_ltor_masks_and_position_ids(
        tokens, get_eod_id(), args.reset_position_ids, args.reset_attention_mask, args.eod_mask_loss
    )
    #loss_mask = loss_mask * answer_only_loss_mask.to(dtype=loss_mask.dtype)

    # Medusa label and loss_mask preparation
    #
    # Explanation:
    #
    # To predict 1 + k labels, an input tokens need to have additional k tokens. Given
    # sequence length s, then overall s + 1 + k tokens are fed from the dataset.
    #
    # inputs = tokens[0:s]
    # labels = tokens[1:1+s]
    # kth medusa head labels = tokens[1+k:1+k+s]
    #
    # Examples: (s=5, k=2)
    #
    #                   | 0 1 2 3 4 5 6 7 |
    # ------------------|-----------------|
    # tokens            | x x x x x x x x |
    # inputs            | x x x x x       |
    # lm_head labels    |   x x x x x     | (next token prediction)
    # 1st medusa labels |     x x x x x   | (next-next token prediction)
    # 2nd medusa labels |       x x x x x | (next-next-next token prediction)
    #
    for i in range(args.export_num_medusa_heads):
        new_labels = tokens_[:, 2 + i : 2 + i + args.seq_length]
        new_loss_mask = data_b["loss_mask"][:, 2 + i : 2 + i + args.seq_length].to(
            dtype=loss_mask.dtype
        )
        labels = torch.cat((labels, new_labels), dim=-1)
        loss_mask = torch.cat((loss_mask, new_loss_mask), dim=-1)

    if args.export_num_medusa_heads > 0:
        loss_mask = loss_mask.view(args.export_num_medusa_heads + 1, -1)

    # if args.export_num_eagle_layers > 0:
    #    loss_mask = loss_mask[:, 1:]

    # MTP label and loss_mask preparation
    # Examples: (s=5, k=2)
    #
    #                   | 0 1 2 3 4 5 |
    # ------------------|-------------|
    # tokens            | x x x x x x |
    # inputs            | x x x x x   |
    # lm_head labels    |   x x x x x | (next token prediction)
    # mtp_0 labels      |     x x x x | (next-next token prediction)
    # mtp_1 labels      |       x x x | (next-next-next token prediction)
    #
    # mtp_i_labels = labels[:, 1 + i :]
    # So we do not need to prepare extra labels for mtp
    # Modelopt will shift labels and reuse them
    #
    # loss_mask
    if args.export_num_mtp > 0:
        loss_masks = []
        for i in range(args.export_num_mtp):
            new_loss_mask = data_b["loss_mask"][:, 2 + i : 1 + args.seq_length].to(
                dtype=loss_mask.dtype, device=loss_mask.device
            )
            if i in args.export_freeze_mtp:
                new_loss_mask = torch.zeros_like(
                    new_loss_mask, dtype=loss_mask.dtype, device=loss_mask.device
                )
            loss_masks.append(new_loss_mask)
        loss_mask = torch.cat(loss_masks, dim=-1)

    labels = labels.contiguous()
    loss_mask = loss_mask.contiguous()


    # base code: https://gitlab.tde.sktelecom.com/GLMMODEL/megatron-vlm/-/blob/develop/examples/a_x_vlm/multimodal_patch/train_ax4vl_nr.py?ref_type=heads#L154
    # If context parallel is enabled, must shard inputs to CP ranks.
    packed_seq_params = None
    if args.reset_attention_mask:
        data_b.update(tensor_parallel.broadcast_data(["cu_lengths"], data, torch.int32))
        cu_lengths = data_b["cu_lengths"]
        
        # Fix shape issues with cu_lengths
        # Original shape from dataset is [1, 2, n] where n is the number of elements
        assert len(cu_lengths.shape) == 3, f"Expected cu_lengths shape to be 3D, got {cu_lengths.shape}"
        
        # Remove the dummy batch dimension
        if cu_lengths.shape[0] == 1:
            cu_lengths = cu_lengths.squeeze(dim=0)
        
        # Ensure the last value matches the sequence length
        cu_lengths[:,-1] = tokens.shape[1]
        
        # Calculate max sequence length between adjacent cumulative lengths
        max_length = (cu_lengths[:,1:] - cu_lengths[:,:-1]).max(dim=1).values
        
        if args.context_parallel_size > 1:
            assert tokens.shape[0] == 1, "micro-batch-size > 1 not supported yet with CP"
            packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_lengths,
                cu_seqlens_kv=cu_lengths,
                cu_seqlens_q_padded=cu_lengths.clone(),
                cu_seqlens_kv_padded=cu_lengths.clone(),
                max_seqlen_q=max_length,
                max_seqlen_kv=max_length,
            )

        elif args.sequence_parallel:
            assert tokens.shape[0] == 1, "micro-batch-size > 1 not supported yet with SP"
            seq_len = cu_lengths[-1].item()
            # CP expects sequence length is divisible by CP size so apply padding.
            mp_padding_needed = get_padding(
                seq_len, args.context_parallel_size,
                args.tensor_model_parallel_size, args.sequence_parallel,
            )
            if mp_padding_needed > 0:
                tokens, position_ids, labels, loss_mask = [torch.nn.functional.pad(item, (0, mp_padding_needed)) for item in (tokens, position_ids, labels, loss_mask)]
                cu_lengths[-1] = cu_lengths[-1] + mp_padding_needed
                max_length = torch.max(max_length, cu_lengths[-1]-cu_lengths[-2])
            packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_lengths,
                cu_seqlens_kv=cu_lengths,
                max_seqlen_q=max_length,
                max_seqlen_kv=max_length,
            )
        else:
            assert args.seq_length % args.tensor_model_parallel_size == 0, "seq_length must be divisible by tensor_model_parallel_size when using SP and PP"
            #cu_lengths[-1] = torch.tensor(args.decoder_seq_length, device=cu_lengths.device, dtype=cu_lengths.dtype)
            #max_length = torch.max(max_length, cu_lengths[-1]-cu_lengths[-2])
            packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_lengths,
                cu_seqlens_kv=cu_lengths,
                max_seqlen_q=max_length,
                max_seqlen_kv=max_length,
            )


    batch = {
        "tokens": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    # slice batch along sequence dimension for context parallelism
    batch = get_batch_on_this_cp_rank(batch)
    batch["packed_seq_params"] = packed_seq_params
    
    # Debug information to help diagnose shape issues
    if os.environ.get('DEBUG_SHAPES', '0') == '1':
        print(f"[DEBUG get_batch] tokens shape: {tokens.shape}")
        print(f"[DEBUG get_batch] labels shape: {labels.shape}")
        print(f"[DEBUG get_batch] loss_mask shape: {loss_mask.shape}")
        if packed_seq_params is not None:
            print(f"[DEBUG get_batch] cu_seqlens_q shape: {packed_seq_params.cu_seqlens_q.shape}")
            print(f"[DEBUG get_batch] max_seqlen_q shape: {packed_seq_params.max_seqlen_q.shape if packed_seq_params.max_seqlen_q is not None else None}")


    assert tokens.shape[1] == args.seq_length, \
    f"tokens shape mismatch: {tokens.shape}, expected {args.seq_length}"
    assert labels.shape[1] == args.seq_length, \
    f"labels shape mismatch: {labels.shape}, expected {args.seq_length}"
    assert loss_mask.shape[1] == args.seq_length, \
    f"loss_mask shape mismatch: {loss_mask.shape}, expected {args.seq_length}"

    return (
        batch['tokens'],
        batch['labels'],
        batch['loss_mask'],
        batch['attention_mask'],
        batch['position_ids'],
        batch['packed_seq_params'],
    )

# define spiky loss as a variation of 20% or more
SPIKY_LOSS_FACTOR = 10


def loss_func(
    loss_mask: torch.Tensor, output_tensor: torch.Tensor, model: Optional[GPTModel] = None
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses
        model (GPTModel, optional): The model (can be wrapped)

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks
    """
    args = get_args()

    # if has_nvidia_modelopt and modelopt_args_enabled(args):  # [ModelOpt]
    #     return loss_func_modelopt(loss_mask, output_tensor, model=model)

    losses = output_tensor.view(-1).float()
    loss = torch.sum(losses)

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
    # Check for spiky loss
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=False,
        )

    # num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    # loss = loss * parallel_state.get_context_parallel_world_size()
    num_tokens = torch.tensor(1, device=loss_mask.device).to(torch.int)
    # reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])
    reporting_loss = loss.clone().detach().view(1)

    # return (loss, num_tokens, {'dpo loss': reporting_loss})
    return (loss, {'dpo loss': reporting_loss})


def non_loss_data_func(model: GPTModel):
    """Callback to compute the acceptance length."""
    report_draft_acceptance_length(model)


def forward_step(data_iterator, model: GPTModel):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (GPTModel): The GPT Model
    """
    args = get_args()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        (
            tokens,
            labels,
            loss_mask,
            attention_mask,
            position_ids,
            packed_seq_params
        ) = get_batch(data_iterator)
    timers('batch-generator').stop()

    with stimer:
        if args.use_legacy_models:
            output_tensor = model(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                packed_seq_params=packed_seq_params
            )
        else:
            output_tensor = model(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params
            )

    # [ModelOpt]: model is needed to access ModelOpt distillation losses
    return output_tensor, partial(loss_func, loss_mask, model=model)


def is_dataset_built_on_rank():
    return (
        parallel_state.is_pipeline_first_stage(ignore_virtual=True)
        or parallel_state.is_pipeline_last_stage(ignore_virtual=True)
    ) and parallel_state.get_tensor_model_parallel_rank() == 0


def check_and_fix_prompt_builder_config(config, model_name=None):
    args = get_args()
    rank = torch.distributed.get_rank()

    # Collator change available, but do this.
    assertion = {
        #'max_seq_length': args.seq_length
    }
    seed = args.seed or 0

    for i, dataset in enumerate(config['datasets']):
        overwrite = {
            'do_padding': False,
            'do_shuffle': True,
            'label_ignore_index': IGNORE_INDEX,
            'dataset_key_mapping': {
                'label_ids': 'labels',
            },
            'seed': seed + rank + i,
            'seed_for_parallel': seed + i,
            'max_seq_length': args.seq_length,
            'use_label_ids': False
        }
        print_rank_0(f" > dataset {i} overwrite: {overwrite}")

        param = dataset['parameter']
        for key in param:
            if key.endswith('args'):
                val = param[key]
                for k, v in assertion.items():
                    assert val.get(k, v) == v, f"Key {k} value must: {v}, but actual: {val.get(k)}"

                for k, v in overwrite.items():
                    val[k] = v

    if model_name is not None:
        if 'tokenizer' not in config:
            config['tokenizer'] = args.tokenizer_model
        if 'PLM' not in config:
            config['PLM'] = model_name

    # TODO
    # if 'default_builder' not in config and len(config['datasets']) == 1:
    #    config['default_builder'] = config['datasets'][0]['name']

    return config


def train_valid_test_dpo_datasets_provider(train_val_test_num_samples):

    def set_train_iters(num_train_samples):
        args.train_iters = num_train_samples // args.global_batch_size * args.epochs
        print_rank_0(f" > number of training samples is {num_train_samples}")
        print_rank_0(f" > number of training epochs is {args.epochs}")
        print_rank_0(f" > will train for {args.train_iters} iters")

    def set_eval_iters(num_eval_samples):
        args.eval_iters = num_eval_samples // args.global_batch_size

    def set_save_interval(num_train_samples):
        if args.save_interval_ratio > 0.0:
            train_iters_per_epoch = num_train_samples // args.global_batch_size
            args.save_interval = max(1, int(train_iters_per_epoch * args.save_interval_ratio))
        print_rank_0(f" > will save every {args.save_interval} iters")

    print_rank_0("> building train, validation, and test DPO datasets ...")
    args = get_args()
    tokenizer = get_tokenizer()

    if not isinstance(tokenizer._tokenizer, transformers.PreTrainedTokenizerBase):
        raise ValueError("DPODataset only supports transformers.PreTrainedTokenizerBase!")

    if args.micro_batch_size > 1:
        raise ValueError("DPODataloader only supports micro_batch_size=1.")
    
    # Providing additional Medusa arguments to prepare the data
    kwargs = {
        "seq_length": args.seq_length,
        # Optional kwargs
        "num_shards": mpu.get_data_parallel_world_size(),
        "shard_index": mpu.get_data_parallel_rank(),
        "num_medusa_heads": args.export_num_medusa_heads,
        "enforce_eos": args.enforce_eos,
    }

    model_name = None
    if args.load:
        model_name = os.path.basename(args.load)
        
    ### Get preference dataset
    # csv file loading 
    assert len(args.data_path) == 1, "data_path must be a single csv file"
    data_path = args.data_path[0]
    
    if data_path.endswith(".csv"):
        train_dataset_names = load_filelist_by_split(data_path, 'train')
        valid_dataset_names = load_filelist_by_split(data_path, 'valid')
        print_rank_0(f'(CSV) Train Dataset list = {train_dataset_names}')
        print_rank_0(f'(CSV) Valid Dataset list = {valid_dataset_names}')
    else:
        # otherwise, file list loading
        if ":" in data_path:
            train_dataset_names, valid_dataset_names = data_path.split(':')
            train_dataset_names = train_dataset_names.strip().split(",")
            valid_dataset_names = valid_dataset_names.strip().split(",")
            print_rank_0(f'Train Dataset list = {train_dataset_names}')
            print_rank_0(f'Valid Dataset list = {valid_dataset_names}')
        else:
            dataset_names = [data_path] if isinstance(data_path, str) else data_path
            train_dataset_names = dataset_names
            valid_dataset_names = dataset_names
            print_rank_0(f'Dataset list = {dataset_names}')
    
    # prompt_builer loading
    assert args.prompt_builder_config_path, "prompt_builder_config_path is required"
    builder = prompt_builder.from_pretrained(tokenizer._tokenizer, args.prompt_builder_config_path)
    
    tokenizer.pad_token = builder.pad_token
    tokenizer._tokenizer.pad_token = builder.pad_token
    tokenizer.pad_token_id = builder.pad_token_id
    tokenizer._tokenizer.pad_token_id = builder.pad_token_id
    tokenizer.eos_token = builder.eod_token
    tokenizer._tokenizer.eos_token = builder.eod_token
    tokenizer.eos_token_id = builder.eod_token_id
    tokenizer._tokenizer.eos_token_id = builder.eod_token_id

    builder.param.max_seq_length = args.seq_length
    builder.param.max_output_length = args.seq_length - args.max_prompt_length
    builder.param.do_padding = False
    if hasattr(builder.param, 'cut_logic_try_max_count'):
        builder.param.cut_logic_try_max_count = 1
    
    assert args.dpo_mode, "dpo_mode is required"
    data_iterator_kwargs = dict(
        tokenizer=tokenizer._tokenizer,
        model_max_length=args.seq_length,
        max_prompt_length=args.max_prompt_length,
        builder=builder,
        dpo_mode=args.dpo_mode,
        shuffle=True,
    )
    train_data_iterator_kwargs = dict(names=train_dataset_names)
    train_data_iterator_kwargs.update(data_iterator_kwargs)
    valid_data_iterator_kwargs = dict(names=valid_dataset_names)
    valid_data_iterator_kwargs.update(data_iterator_kwargs)

    train_iterator = get_batch_iterator(
        **train_data_iterator_kwargs,
        split='train',
        n_epochs=1,
        batch_size=1,
        silent=mpu.get_data_parallel_rank() != 0,
        cache_dir=None,
        seed=args.seed,
        lazy_loading=False,
    )
    total_train_samples = len(train_iterator)
    print_rank_0(f'Loaded Training data {total_train_samples} / {args.epochs} epochs / {total_train_samples // args.global_batch_size} iters')
        
    valid_iterator = get_batch_iterator(
        **valid_data_iterator_kwargs, 
        split='test', 
        n_epochs=1, 
        batch_size=1, 
        silent=mpu.get_data_parallel_rank() != 0, 
        cache_dir=None,
        lazy_loading=False,
    )

    if args.use_sequence_packing:
        # dataset_class = DPOPackingDataset
        raise NotImplementedError("Sequence packing is not supported for DPO")
    else:
        dataset_class = DPODataset
        print_rank_0(" > do not use sequence packing for DPO")

    train_ds = dataset_class(train_iterator, **kwargs)
    valid_ds = dataset_class(valid_iterator, **kwargs)

    set_train_iters(len(train_ds))
    set_eval_iters(len(valid_ds))
    set_save_interval(len(train_ds))

    """Build post-training datasets."""
    print_rank_0(' > post-training dataset sizes:')
    print_rank_0('    train raw:      {} | train packing      {}'.format(len(train_iterator), len(train_ds)))
    print_rank_0('    validation raw: {} | validation packing {}'.format(len(valid_iterator), len(valid_ds)))
    print_rank_0('    train iters: {}, valid iters: {}'.format(args.train_iters, args.eval_iters))

    #if args.save is not None:
    #    # save prompt_builder config.
    #    os.makedirs(args.save, exist_ok=True)
    #    jdump(config, os.path.join(args.save, 'prompt_builder.json'))

    return train_ds, valid_ds, None


class DPOPackingDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        raw_dataset: torch.utils.data.Dataset,
        seq_length: int,
        num_medusa_heads: int = 0,
        num_shards: int = 1,
        shard_index: int = 0,
        enforce_eos: bool = False,
    ):
        """A simple dataset implementation for supervised fine-tuning.

        The raw data is processed and packed to an indexed dataset on the fly. Users
        specify the total number of packed samples and the dataloader (or sampler)
        access the packed dataset by indices. When the packed dataset length is smaller
        than the index, the packing process fetches the raw data in a cyclic fashion
        until the packed dataset has sufficient length.

        Args:
            data_path: Path to the json or jsonl file
            tokenizer: hf tokenizer
            seq_length: max sequence length
            num_medusa_heads: number of medusa heads will incease the sample sequence
                length for training additional medusa prediction heads
        """
        self._raw_samples = raw_dataset
        self._length_list = raw_dataset.get_seq_length_array()
        assert len(self._raw_samples) == len(self._length_list), f"length list size mismatch, raw_samples: {len(self._raw_samples)}, length_list: {len(self._length_list)}"
        self.seq_length = seq_length
        self.enforce_eos = enforce_eos
        self.data_transformation = lambda data: data
        self.num_shards = num_shards
        self.shard_index = shard_index
        self.num_medusa_heads = num_medusa_heads
        self.indexed_dataset = []
        self._raw_sample_index = 0
        self.filtered_count = 0
        self._leftover = None
        self.build_indexed_dataset()

        if self.enforce_eos:
            print_rank_0(f"[DPOPackingDataset] enforce_eos=True | "
                         f"packed={len(self.indexed_dataset)}")
        else:
            print_rank_0("enforce_eos is disabled. leftover is not used")

    def build_indexed_dataset(self):
        """Build the indexed dataset by processing and packing raw data."""
        while True:
            packed_samples = self._process_and_pack_example()
            if packed_samples:
                self.indexed_dataset.append(packed_samples)
            else:
                break

    def __len__(self):
        return len(self.indexed_dataset)
    
    def __getitem__(self, idx):
        """Get the idx packed data.

        The packed data index is different from the raw data index where a packed sample
        of sequence-length may require concatenting multiple raw data. When all raw data
        are used up, the last packed data is throw away, and we have a packed dataset
        in memory. The packed data index may exceed the length of the packed dataset
        which will just wrap in a cyclic fashion.
        """
        #idx = idx // self.num_shards
        # TBD: enable sharding by DP
        target_len = self.seq_length + 1 + self.num_medusa_heads
        sample_indices = self.indexed_dataset[idx]

        input_ids_list = []
        loss_mask_list = []
        token_count_list = []

        for i in sample_indices:
            processed_sample = self._process_example(self._raw_samples[i])
            if processed_sample is None:
                raise ValueError("None processed sample found in packed samples")

            input_ids_list.append(processed_sample['input_ids'])
            loss_mask_list.append(processed_sample['loss_mask'])
            token_count_list.append(processed_sample['token_count'])

        input_ids = torch.cat(input_ids_list, dim=1)
        loss_mask = torch.cat(loss_mask_list, dim=1)

        current_len = input_ids.shape[-1]
        pad_len = target_len - current_len
        if pad_len > 0:
            input_ids[:,-1] = get_pad_id()
            input_ids = torch.cat([input_ids, torch.full((2,pad_len), get_pad_id())], dim=1)
            input_ids [:,-1] = get_eod_id()
            loss_mask = torch.cat([loss_mask, torch.full((2,pad_len), 0)], dim=1)
        elif pad_len < 0:
            input_ids = input_ids[:, :target_len]
            loss_mask = loss_mask[:, :target_len]
        token_count_list[-1] += pad_len

        # Cumulative sample lengths are needed for packing, otherwise use dummy values.
        cu_lengths = np.cumsum([0] + token_count_list)
        max_length = np.max(token_count_list)

        assert input_ids.shape[-1] == loss_mask.shape[-1] == target_len, \
            f"Length mismatch: input_ids={len(input_ids)}, " \
            f"loss_mask={len(loss_mask)}, target_len={target_len}"
    
        # Create cu_lengths tensor with proper shape for broadcasting
        # Make sure cu_lengths has the same batch size as input_ids (which is 2 for chosen/rejected)
        cu_lengths_tensor = torch.tensor(cu_lengths, dtype=torch.int32).unsqueeze(0)
        
        # Debug information to help diagnose shape issues
        if os.environ.get('DEBUG_SHAPES', '0') == '1':
            print(f"[DEBUG] input_ids shape: {input_ids.shape}")
            print(f"[DEBUG] loss_mask shape: {loss_mask.shape}")
            print(f"[DEBUG] cu_lengths shape: {cu_lengths_tensor.shape}")
            print(f"[DEBUG] max_length shape: {torch.tensor(max_length, dtype=torch.int32).unsqueeze(0).shape}")
            print(f"[DEBUG] token_count_list: {token_count_list}")
        
        return {
            'input_ids': input_ids.to(torch.long),
            'loss_mask': loss_mask.to(torch.long),
            'token_count': torch.tensor(sum(token_count_list), dtype=torch.long),
            'cu_lengths': cu_lengths_tensor,
            'max_length': torch.tensor(max_length, dtype=torch.int32).unsqueeze(0),
        }


    def _process_and_pack_example(self):
        args = get_args()

        """Process multiple raw data and pack them into fixed sequence length."""
        target_len = self.seq_length + 1 + self.num_medusa_heads
        current_packed_sample_indices = []
        current_packed_samples_token_count = 0

        while current_packed_samples_token_count < target_len:
            if self._leftover is not None:
                current_sample_index = self._leftover
                self._leftover = None
            else:
                if self._raw_sample_index >= len(self._raw_samples):
                    break
                current_sample_index = self._raw_sample_index
                self._raw_sample_index += 1

            sample_len = self._length_list[current_sample_index] + 1 # +1 for EOD
            if args.context_parallel_size > 1 and args.reset_attention_mask: 
                pad_size = get_padding(
                    sample_len, args.context_parallel_size, 
                    args.tensor_model_parallel_size, args.sequence_parallel
                )
                if pad_size > 0:
                    sample_len += pad_size

            if sample_len > target_len:
                continue

            if current_packed_samples_token_count + sample_len > target_len:
                if self.enforce_eos:
                    self._leftover = current_sample_index
                    break
                else:
                    current_packed_sample_indices.append(current_sample_index)
                    current_packed_samples_token_count += sample_len
                    break
            else:
                current_packed_sample_indices.append(current_sample_index)
                current_packed_samples_token_count += sample_len

        return current_packed_sample_indices


    def _process_example(self, example):
        args = get_args()
        tokenizer = get_tokenizer()
        padding_value = get_pad_id()
        eod_value = get_eod_id()
        
        # We always add eos between samples for training purpose.
        chosen_input_ids = example['chosen_input_ids'] # [1, chosen_seq_len]
        chosen_loss_mask = example['chosen_labels'] != IGNORE_INDEX # [1, chosen_seq_len]
        rejected_input_ids = example['rejected_input_ids'] # [1, rejected_seq_len]
        rejected_loss_mask = example['rejected_labels'] != IGNORE_INDEX # [1, rejected_seq_len]
        
        # Check batch size shape
        assert chosen_input_ids.shape[0] == 1
        assert rejected_input_ids.shape[0] == 1
        assert chosen_loss_mask.shape[0] == 1
        assert rejected_loss_mask.shape[0] == 1
        
        if chosen_input_ids.shape[-1] < rejected_input_ids.shape[-1]:
            pad_len = rejected_input_ids.shape[-1] - chosen_input_ids.shape[-1]
            chosen_input_ids = torch.cat([chosen_input_ids, torch.full((1, pad_len), padding_value)], dim=1)
            chosen_loss_mask = torch.cat([chosen_loss_mask, torch.full((1, pad_len), 0)], dim=1)
        elif chosen_input_ids.shape[-1] > rejected_input_ids.shape[-1]:
            pad_len = chosen_input_ids.shape[-1] - rejected_input_ids.shape[-1]
            rejected_input_ids = torch.cat([rejected_input_ids, torch.full((1, pad_len), padding_value)], dim=1)
            rejected_loss_mask = torch.cat([rejected_loss_mask, torch.full((1, pad_len), 0)], dim=1)
        else:
            pass
        
        assert chosen_input_ids.shape == rejected_input_ids.shape
        assert chosen_input_ids.shape == chosen_loss_mask.shape
        assert rejected_input_ids.shape == rejected_loss_mask.shape
        
        input_ids = torch.cat([chosen_input_ids, rejected_input_ids], dim=0)  # [2, max_seq_len]
        loss_mask = torch.cat([chosen_loss_mask, rejected_loss_mask], dim=0)  # [2, max_seq_len]

        input_ids = torch.cat([input_ids, torch.full((2, 1), get_eod_id())], dim=1)
        loss_mask = torch.cat([loss_mask, torch.full((2, 1), 0)], dim=1)
        
        # base code: https://gitlab.tde.sktelecom.com/GLMMODEL/megatron-vlm/-/blob/develop/examples/a_x_vlm/multimodal_patch/ax4vl_nr/dataset_helpers.py?ref_type=heads#L426-438
        if args.context_parallel_size > 1 and args.reset_attention_mask: 
            seq_len=input_ids.shape[-1]
            mp_padding_needed = get_padding(
                seq_len, args.context_parallel_size, 
                args.tensor_model_parallel_size, args.sequence_parallel
            )
            if mp_padding_needed > 0:
                input_ids[:,-1] = get_pad_id()
                input_ids = torch.cat([input_ids, torch.full((2,mp_padding_needed), get_pad_id())], dim=1)
                input_ids [:,-1] = get_eod_id()
                loss_mask = torch.cat([loss_mask, torch.full((2,mp_padding_needed), 0)], dim=1)

        assert input_ids.shape == loss_mask.shape
        assert input_ids.shape[-1] <= self.seq_length + 1 # seq_length longer than seq_length + 1 shold be filtered out before _process_example

        processed_example = {
            'input_ids': input_ids,
            'loss_mask': loss_mask,
            'token_count': input_ids.shape[-1],
        }
        return processed_example    


class DPODataset(torch.utils.data.Dataset):

    def __init__(
        self,
        raw_dataset,  # DataIterator
        seq_length: int,
        num_medusa_heads: int = 0,
        num_shards: int = 1,
        shard_index: int = 0,
        **kwargs,
    ):
        self.seq_length = seq_length
        self.data_transformation = lambda data: data
        self.num_shards = num_shards
        self.shard_index = shard_index
        self._raw_samples = self.process_examples(raw_dataset)

    def __len__(self):
        return len(self._raw_samples)


    def __getitem__(self, idx):
        """Get the idx packed data.

        The packed data index is different from the raw data index where a packed sample
        of sequence-length may require concatenting multiple raw data. When all raw data
        are used up, the last packed data is throw away, and we have a packed dataset
        in memory. The packed data index may exceed the length of the packed dataset
        which will just wrap in a cyclic fashion.
        """
        #idx = idx // self.num_shards
        # TBD: enable sharding by DP
   
        torch_sample = {}
        sample = self._raw_samples[idx]
        sample = zlib.decompress(sample)
        sample = pickle.loads(sample)
        for key, val in sample.items():
            if isinstance(val, torch.Tensor):
                torch_sample[key] = val.to(torch.long)
            else:
                torch_sample[key] = torch.LongTensor(val)
        return torch_sample
    

    def _process_example(self, example):
        chosen_input_ids = example['chosen_input_ids'] # [1, chosen_seq_len]
        chosen_loss_mask = example['chosen_labels'] != IGNORE_INDEX # [1, chosen_seq_len]
        rejected_input_ids = example['rejected_input_ids'] # [1, rejected_seq_len]
        rejected_loss_mask = example['rejected_labels'] != IGNORE_INDEX # [1, rejected_seq_len]
        
        # Check batch size shape
        assert chosen_input_ids.shape[0] == 1
        assert rejected_input_ids.shape[0] == 1
        assert chosen_loss_mask.shape[0] == 1
        assert rejected_loss_mask.shape[0] == 1
        
        # Add padding for shorter sequence
        padding_value = get_pad_id()
        
        if chosen_input_ids.shape[-1] < rejected_input_ids.shape[-1]:
            pad_len = rejected_input_ids.shape[-1] - chosen_input_ids.shape[-1]
            chosen_input_ids = torch.cat([chosen_input_ids, torch.full((1, pad_len), padding_value)], dim=1)
            chosen_loss_mask = torch.cat([chosen_loss_mask, torch.full((1, pad_len), 0)], dim=1)
        elif chosen_input_ids.shape[-1] > rejected_input_ids.shape[-1]:
            pad_len = chosen_input_ids.shape[-1] - rejected_input_ids.shape[-1]
            rejected_input_ids = torch.cat([rejected_input_ids, torch.full((1, pad_len), padding_value)], dim=1)
            rejected_loss_mask = torch.cat([rejected_loss_mask, torch.full((1, pad_len), 0)], dim=1)
        else:
            pass
        
        assert chosen_input_ids.shape == rejected_input_ids.shape
        assert chosen_input_ids.shape == chosen_loss_mask.shape
        assert rejected_input_ids.shape == rejected_loss_mask.shape

        input_ids = torch.cat([chosen_input_ids, rejected_input_ids], dim=0)  # [2, max_seq_len]
        loss_mask = torch.cat([chosen_loss_mask, rejected_loss_mask], dim=0)  # [2, max_seq_len]
        
        if input_ids.shape[-1] > self.seq_length + 1:
            print(f"[DEBUG] input_ids.shape[-1] > self.seq_length + 1: {input_ids.shape[-1]} > {self.seq_length + 1}")
            return None
        else:
            input_ids = torch.cat([input_ids, torch.full((2, self.seq_length + 1 - input_ids.shape[-1]), get_eod_id())], dim=1)
            loss_mask = torch.cat([loss_mask, torch.full((2, self.seq_length + 1 - loss_mask.shape[-1]), 0)], dim=1)

        processed_example = {
            'input_ids': input_ids, # [2, self.seq_length + 1]
            'loss_mask': loss_mask, # [2, self.seq_length + 1]
            'token_count': input_ids.shape[0] * input_ids.shape[1]
        }
        return processed_example
    
    
    def process_examples(self, examples: List[dict]):
        """Process a list of raw examples and return a list of processed examples."""
        processed_examples = []
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else -1
        
        if rank >= 0 and world_size > 0:
            # Properly divide examples among ranks to avoid overlap or gaps
            chunk_size = len(examples) // world_size + 1
            start_index = rank * chunk_size
            # Last rank takes any remaining examples
            end_index = start_index + chunk_size if rank < world_size - 1 else len(examples)
            
            processed_examples_per_rank = []
            for example in tqdm(examples[start_index:end_index], desc="Processing DPODataset examples", mininterval=120):
                processed_example = self._process_example(example)
                if processed_example is not None:
                    processed_example = pickle.dumps(processed_example)
                    processed_example = zlib.compress(processed_example)
                    processed_examples_per_rank.append(processed_example)
                
            print(f"[DEBUG [{rank}/{world_size}] processed_examples length: ", len(processed_examples_per_rank))
            torch.distributed.barrier()
            
            num_chunks = 16
            print("[DEBUG] start gather all data")
            # Fix: Create proper deep copy to avoid overwriting
            gather_processed_examples = [[None] * world_size for _ in range(num_chunks)]
            for i in range(num_chunks):
                chunk_size = len(processed_examples_per_rank) // num_chunks + 1
                start_idx = min(i * chunk_size, len(processed_examples_per_rank))
                end_idx = min(start_idx + chunk_size, len(processed_examples_per_rank))
                if start_idx < len(processed_examples_per_rank):
                    processed_examples_per_chunk = processed_examples_per_rank[start_idx:end_idx]
                    print(f"[DEBUG [{rank}/{world_size}] processed_examples_per_chunk length: ", len(processed_examples_per_chunk))
                else:
                    processed_examples_per_chunk = []
                    print(f"[DEBUG [{rank}/{world_size}] processed_examples_per_chunk length: 0")
                torch.distributed.all_gather_object(gather_processed_examples[i], processed_examples_per_chunk)
                
                gc.collect()
                torch.cuda.empty_cache()
            
            print(f"[DEBUG {rank}] finish gather all data")
            
            for idx_r in range(world_size):
                for idx_c in range(num_chunks):
                    processed_examples.extend(gather_processed_examples[idx_c][idx_r])
        else:
            for example in tqdm(examples, desc="Processing DPODataset examples", mininterval=120):
                processed_example = self._process_example(example)
                if processed_example is not None:
                    processed_examples.append(processed_example)

        return processed_examples



def get_padding(
    seq_len, cp_size, tp_size, has_sp, decoder_tp_comm_overlap=False, decoder_seq_len=None
):
    """Calculate padding needed for SP and/or CP.

    Args:
        seq_len (int): Model sequence length.
        cp_size (int): Context parallel size.
        tp_size (int): Tensor parallel size.
        has_sp (bool): Model uses sequence parallelism.
        decoder_tp_comm_overlap (bool): Decoder (LLM) uses tensor parallel communication overlap.
        decoder_seq_len (int): Decoder (LLM) maximum sequence length.

    Returns:
        padding (int): Padding needed given model configuration.
    """

    padding = 0
    # TP Comm overlap is performed with combined text+image embeddings.
    if has_sp and decoder_tp_comm_overlap:
        # If TP Comm Overlap is enabled for combined text+image embedding in LM backbone,
        # user needs to provide decoder_seq_len with any potential padding needed for SP+CP
        assert (
            decoder_seq_len is not None
        ), "Please provide decoder seq length when using TP comm overlap for LM backbone"
        padding = decoder_seq_len - seq_len
    elif has_sp or cp_size > 1:
        padding_factor = 1
        if has_sp and cp_size > 1:
            # Padding to multiple of tp_size * cp_size * 2 when using CP + SP.
            padding_factor = tp_size * cp_size * 2
        elif cp_size > 1:
            padding_factor = cp_size * 2
        elif has_sp:
            padding_factor = tp_size

        padding = int((seq_len + padding_factor - 1) // padding_factor * padding_factor) - seq_len

    return padding


if __name__ == "__main__":

    # Temporary for transition to core datasets
    train_valid_test_dpo_datasets_provider.is_distributed = True

    pretrain(
        train_valid_test_dpo_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
        extra_args_provider=add_modelopt_args
    )

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()