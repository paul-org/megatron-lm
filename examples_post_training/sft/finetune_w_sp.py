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
import transformers
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from typing import List, Optional, Tuple, Union
from megatron.core import parallel_state
from megatron.core import mpu
from megatron.core.enums import ModelType
from megatron.core.rerun_state_machine import get_rerun_state_machine
import megatron.legacy.model
from megatron.core import mpu, tensor_parallel
from megatron.core.models.gpt import GPTModel
from megatron.core.utils import StragglerDetector
from megatron.core.transformer.spec_utils import import_module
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
        model = megatron.legacy.model.GPTModel(
            config,
            num_tokentypes=0,
            parallel_output=True,
            pre_process=pre_process,
            post_process=post_process,
        )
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
        )

        if args.freeze_decoder:
            for param in model.decoder.parameters():
                param.requires_grad = False

    return model


def get_batch(data_iterator):
    """Generate a batch."""
    # TODO: this is pretty hacky, find a better way
    if (not mpu.is_pipeline_first_stage()) and (not mpu.is_pipeline_last_stage()):
        return None, None, None, None, None

    args = get_args()

    # Items and their type.
    keys = ["input_ids", "loss_mask"]
    datatype = torch.int64

    # Broadcast data since only TP rank-0 has the data_iterator.
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None
    data_b = tensor_parallel.broadcast_data(keys, data, datatype)

    # Unpack the data received.
    tokens_ = data_b["input_ids"]
    loss_mask_ = data_b["loss_mask"]
    tokens = tokens_[:, : args.seq_length].contiguous()
    loss_mask = loss_mask_[:, : args.seq_length].contiguous()
    labels = tokens_[:, 1 : 1 + args.seq_length].contiguous()


    #answer_only_loss_mask = data_b["loss_mask"][:, 1 : 1 + args.seq_length].contiguous()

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

    batch = {
        "tokens": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    # slice batch along sequence dimension for context parallelism
    batch = get_batch_on_this_cp_rank(batch)


    assert tokens.shape[1] == args.seq_length, \
    f"tokens shape mismatch: {tokens.shape}, expected {args.seq_length}"
    assert labels.shape[1] == args.seq_length, \
    f"labels shape mismatch: {labels.shape}, expected {args.seq_length}"
    assert loss_mask.shape[1] == args.seq_length, \
    f"loss_mask shape mismatch: {loss_mask.shape}, expected {args.seq_length}"

    return batch.values()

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

    if has_nvidia_modelopt and modelopt_args_enabled(args):  # [ModelOpt]
        return loss_func_modelopt(loss_mask, output_tensor, model=model)

    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)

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

    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])

    return (loss, num_tokens, {'lm loss': reporting_loss})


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
        tokens, labels, loss_mask, attention_mask, position_ids = get_batch(
            data_iterator)
    timers('batch-generator').stop()

    with stimer:
        if args.use_legacy_models:
            output_tensor = model(tokens, position_ids, attention_mask, labels=labels)
        else:
            output_tensor = model(
                tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask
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


def train_valid_test_sft_datasets_provider(train_val_test_num_samples):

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

    print_rank_0("> building train, validation, and test SFT datasets ...")
    args = get_args()
    tokenizer = get_tokenizer()

    if not isinstance(tokenizer._tokenizer, transformers.PreTrainedTokenizerBase):
        raise ValueError("SFTDataset only supports transformers.PreTrainedTokenizerBase!")

    if args.micro_batch_size > 1:
        raise ValueError("SFTDataloader only supports micro_batch_size=1.")
    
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

    config = jload(args.prompt_builder_config_path)
    config = check_and_fix_prompt_builder_config(
        config, model_name=model_name
    )

    training, validation, config = prompt_builder.get_datasets(tokenizer._tokenizer, config, lazy_load=False)

    print_rank_0(f"After filtering, {len(training)} training samples remain.")
    if isinstance(validation, dict):
        merged_validation = []
        for k in validation:
            merged_validation.extend([validation[k][i] for i in range(len(validation[k])) if len(validation[k][i]['input_ids']) <= args.seq_length - 1])
    else:
        merged_validation = [validation[i] for i in range(len(validation)) if len(validation[i]['input_ids']) <= args.seq_length - 1]
    print_rank_0(f"After filtering, {len(merged_validation)} validation samples remain.")

    if args.use_sequence_packing:
        dataset_class = SFTPackingDataset
        print_rank_0(" > use sequence packing for SFT")
    else:
        dataset_class = SFTDataset
        print_rank_0(" > do not use sequence packing for SFT")

    train_ds = dataset_class(training, **kwargs)
    valid_ds = dataset_class(merged_validation, **kwargs)

    set_train_iters(len(train_ds))
    set_eval_iters(len(valid_ds))
    set_save_interval(len(train_ds))

    """Build post-training datasets."""
    print_rank_0(' > post-training dataset sizes:')
    print_rank_0('    train raw:      {} | train packing      {}'.format(len(training), len(train_ds)))
    print_rank_0('    validation raw: {} | validation packing {}'.format(len(merged_validation), len(valid_ds)))
    print_rank_0('    train iters: {}, valid iters: {}'.format(args.train_iters, args.eval_iters))

    #if args.save is not None:
    #    # save prompt_builder config.
    #    os.makedirs(args.save, exist_ok=True)
    #    jdump(config, os.path.join(args.save, 'prompt_builder.json'))

    return train_ds, valid_ds, None


class SFTPackingDataset(torch.utils.data.Dataset):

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
        assert len(self._raw_samples) == len(self._length_list), "length list size mismatch"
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
            print_rank_0(f"[SFTPackingDataset] enforce_eos=True | "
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

        for indices in self.indexed_dataset[idx]:
            current_packed_samples = [self._process_example(self._raw_samples[i]) for i in indices]
            if any([obj is None for obj in current_packed_samples]):
                raise ValueError("None processed sample found in packed samples")
        
        target_len = self.seq_length + 1 + self.num_medusa_heads
        packed_samples = {}
        for key in ['input_ids', 'loss_mask']:
            concat = np.concatenate([obj[key] for obj in current_packed_samples])
            if len(concat) < target_len:
                pad_len = target_len - len(concat)
                if key == "input_ids":
                    concat = np.pad(concat, (0, pad_len), constant_values=get_pad_id())
                else:
                    concat = np.pad(concat, (0, pad_len), constant_values=0)
            elif len(concat) > target_len:
                concat = concat[:target_len]

            packed_samples[key] = concat  

        packed_samples['token_count'] = sum([obj['token_count'] for obj in current_packed_samples])

        assert len(packed_samples['input_ids']) == len(packed_samples['loss_mask']) == target_len, \
            f"Length mismatch: input_ids={len(packed_samples['input_ids'])}, " \
            f"loss_mask={len(packed_samples['loss_mask'])}, target_len={target_len}"
    
        torch_sample = {}
        for key, val in packed_samples.items():
            torch_sample[key] = torch.LongTensor(val)
        return torch_sample


    def _process_and_pack_example(self):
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

        # We always add eos between samples for training purpose.
        input_ids = example['input_ids']
        loss_mask = example['loss_mask']

        if 'labels' in example and example['labels'] and example['labels'][-1] != IGNORE_INDEX:
            input_ids = np.append(input_ids, example['labels'][-1])
            loss_mask = np.append(loss_mask, 0)

        input_ids = np.append(input_ids, get_eod_id())
        loss_mask = np.append(loss_mask, 0)

        assert len(input_ids) == len(loss_mask)
        assert len(input_ids) <= self.seq_length + 1 # seq_length longer than seq_length + 1 shold be filtered out before _process_example

        processed_example = {
            'input_ids': input_ids,
            'loss_mask': loss_mask,
            'token_count': len(input_ids),
        }
        return processed_example    


class SFTDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        raw_dataset: torch.utils.data.Dataset,
        seq_length: int,
        num_medusa_heads: int = 0,
        num_shards: int = 1,
        shard_index: int = 0,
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
        for key, val in self._raw_samples[idx].items():
            torch_sample[key] = torch.LongTensor(val)
        return torch_sample
    

    def _process_example(self, example):

        # We always add eos between samples for training purpose.
        input_ids = example['input_ids']
        loss_mask = example['loss_mask']
        # loss mask type: bool

        if 'labels' in example and example['labels'] and example['labels'][-1] != IGNORE_INDEX:
            input_ids = np.append(input_ids, example['labels'][-1])
            loss_mask = np.append(loss_mask, 0)

        assert len(input_ids) == len(loss_mask)

        if len(input_ids) > self.seq_length + 1:
            return None
        else:
            input_ids = np.concatenate([input_ids, np.array([get_eod_id()]* (self.seq_length + 1 - len(input_ids)))])
            loss_mask = np.concatenate([loss_mask, np.array([0]* (self.seq_length + 1 - len(loss_mask)))])

        processed_example = {
            'input_ids': input_ids,
            'loss_mask': loss_mask,
            'token_count': len(input_ids),
        }
        return processed_example
    
    
    def process_examples(self, examples: List[dict]):
        """Process a list of raw examples and return a list of processed examples."""
        processed_examples = []
        for example in examples:
            processed_example = self._process_example(example)
            if processed_example is not None:
                processed_examples.append(processed_example)
        return processed_examples


if __name__ == "__main__":

    # Temporary for transition to core datasets
    train_valid_test_sft_datasets_provider.is_distributed = True

    pretrain(
        train_valid_test_sft_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
        extra_args_provider=add_modelopt_args,
        non_loss_data_func=non_loss_data_func,
    )

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()