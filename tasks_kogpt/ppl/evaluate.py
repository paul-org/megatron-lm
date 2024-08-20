# Copyright (c) 2023, SKtelecom. All rights reserved.

"""GPT PPL evaluation."""
from datetime import datetime
import os
import sys
import math
from pathlib import Path

import torch
import megatron.legacy.model
from megatron.training import get_args
from megatron.training.utils import print_rank_0, is_last_rank
from megatron.training import get_tokenizer
from megatron.training.checkpointing import load_checkpoint
from megatron.core import parallel_state, tensor_parallel
from megatron.training import get_model
from megatron.training.utils import get_ltor_masks_and_position_ids, unwrap_model
from megatron.core.pipeline_parallel.p2p_communication import recv_forward, send_forward
from megatron.core.transformer.spec_utils import import_module
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.yaml_arguments import core_transformer_config_from_yaml
from tasks_kogpt.finetune_utils import build_data_loader

from .datasets import build_dataset

# These are needed to unwrap the model, would be nice to put these in megatron.utils if possible?
from torch.nn.parallel.distributed import DistributedDataParallel as torchDDP
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.models.gpt import GPTModel
from megatron.legacy.model import Float16Module
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)


def write_rank_0(message, file):
    import json
    """If distributed is initialized, print only on rank 0."""
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            with open(file, 'at', encoding='utf-8') as f:
                try:
                    f.write(json.dumps(message, ensure_ascii=False))
                    f.write('\n')
                except:
                    print_rank_0(message)
                    pass
    else:
        try:
            with open(file, 'at', encoding="utf-8") as f:
                f.write(json.dumps(message, ensure_ascii=False))
                f.write('\n')
        except:
            print_rank_0(message)
            pass


def get_model_provider(eval_metric):
    """Based on evaluation metric set the parallel-output flag and
    return the model provider."""

    def model_provider(pre_process=True, post_process=True):
        """Build the model."""
        args = get_args()
        use_te = args.transformer_impl == "transformer_engine"

        print_rank_0('building GPT model ...')
        # Experimental loading arguments from yaml
        if args.yaml_cfg is not None:
            config = core_transformer_config_from_yaml(args, "language_model")
        else:
            config = core_transformer_config_from_args(args)


        if eval_metric == "loss":
            parallel_output = True
        elif eval_metric == "accuracy":
            parallel_output = False
        else:
            raise NotImplementedError(
                "output type for {} evaluation metric "
                "is not supported.".format(eval_metric)
            )

        print_rank_0("building GPT model ...")
        if not args.use_legacy_models:
            if args.spec is not None:
                transformer_layer_spec = import_module(args.spec)
            else:
                if use_te:
                    transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(args.num_experts, args.moe_grouped_gemm, args.qk_layernorm)
                else:
                    transformer_layer_spec = get_gpt_layer_local_spec(args.num_experts, args.moe_grouped_gemm, args.qk_layernorm)

            model = GPTModel(
                config=config,
                transformer_layer_spec=transformer_layer_spec,
                vocab_size=args.padded_vocab_size,
                max_sequence_length=args.max_position_embeddings,
                pre_process=pre_process,
                post_process=post_process,
                fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
                parallel_output=parallel_output,
                share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
                position_embedding_type=args.position_embedding_type,
                rotary_percent=args.rotary_percent,
                rotary_base=args.rotary_base,
            )
        else:
            assert (
                args.context_parallel_size == 1
            ), "Context parallelism is only supported with Megatron Core!"

            model = megatron.legacy.model.GPTModel(
                config,
                num_tokentypes=0,
                parallel_output=parallel_output,
                pre_process=pre_process,
                post_process=post_process,
            )

        return model


    return model_provider


def process_batch(batch):
    """Process batch and produce inputs for the model."""
    args = get_args()
    tokenizer = get_tokenizer()

    loss_mask = batch["pad_mask"].long().cuda().contiguous().byte()
    tokens_ = batch["text"].long().cuda().contiguous()
    labels = tokens_[:, 1:].contiguous()
    tokens = tokens_[:, :-1].contiguous()

    # Get the masks and postition ids.
    attention_mask, _, position_ids = get_ltor_masks_and_position_ids(
        tokens,
        tokenizer.eod,
        args.reset_position_ids,
        args.reset_attention_mask,
        args.eod_mask_loss,
    )

    return tokens, labels, attention_mask, position_ids, loss_mask


def forward_step(batch, model, eval_metric, config, save_path):
    """Forward step."""

    # Get the batch.
    tokens, labels, attention_mask, position_ids, loss_mask = process_batch(batch)

    # Tell the model what our actual batch size will be
    args = get_args()
    args.micro_batch_size = len(labels)
    tensor_shape = (args.seq_length, args.micro_batch_size, args.hidden_size)
    input_tensor = recv_forward(tensor_shape, config)

    # Forward pass through the model.
    unwrapped_model = unwrap_model(model, (torchDDP, DDP, Float16Module))
    unwrapped_model.set_input_tensor(input_tensor)
    output = model(tokens, position_ids, attention_mask)

    send_forward(output, config)

    if parallel_state.is_pipeline_last_stage():
        # For loss, return the unreduced loss.
        if eval_metric == "loss":
            losses = tensor_parallel.vocab_parallel_cross_entropy(
                output.contiguous().float(), labels.contiguous()
            )
            unreduced_num_bytes, unreduced_num_chars = 0, 0
            for i, loss in enumerate(losses):
                tokenizer = get_tokenizer()
                # get tokens where loss is calculated
                valid_tokens = tokens[i] * loss_mask[i]
                valid_tokens = valid_tokens[valid_tokens.nonzero().squeeze().detach()]
                input_sample = tokenizer.detokenize(tokens[i].tolist()).strip().replace('\n','')
                valid_sample = tokenizer.detokenize(valid_tokens.tolist()).strip().replace('\n','')
                ppl = torch.exp((torch.sum(loss*loss_mask[i]))/((loss_mask[i] == 1).sum())).item()
                # get |bytes|
                unreduced_num_bytes += len(valid_sample.encode())
                # get |character|
                unreduced_num_chars += len(valid_sample)
                try:
                    if valid_tokens.size()[0] != 0:
                        print_rank_0("length of valid_tokens: {}".format(valid_tokens.size()))
                        print_rank_0("sample: {}".format(input_sample))
                        print_rank_0("loss: {}".format(loss))
                        print_rank_0("ppl: {}\n".format(ppl))
                        if save_path is not None:
                            write_rank_0({'sample': input_sample, 'ppl': ppl}, save_path)
                except IndexError:
                    print_rank_0("IndexError! valid_tokens size: {}".format(valid_tokens.size()))


            loss = torch.sum(losses.view(-1) * loss_mask.contiguous().view(-1).float())
            return loss, (unreduced_num_bytes, unreduced_num_chars)

        # For accuracy, return the number of correctly predicted samples.
        if eval_metric == "accuracy":
            outputs = torch.argmax(output, -1)
            correct = (outputs == labels).float()
            correct[(1 - loss_mask).bool()] = 1
            correct = correct.prod(-1)
            return correct.sum()

        raise NotImplementedError(
            "forward method for evaluation metric {} "
            "is not implemented.".format(eval_metric)
        )
    return None, (None, None)


def evaluate(data_loader, model, eval_metric, save_path):
    """Evaluation."""
    args = get_args()
    config = core_transformer_config_from_args(args)

    # Turn on evaluation mode which disables dropout.
    model.eval()

    total_output = 0.0
    total_num_bytes, total_num_chars = 0, 0
    with torch.no_grad():
        # For all the batches in the dataset.
        for iteration, batch in enumerate(data_loader):
            if iteration % args.log_interval == 0:
                val_loss = total_output / (data_loader.dataset.num_tokenized_tokens - 1)
                print_rank_0(
                    "> working on iteration: {}/{} | loss: {} | ppl: {}".format(
                        iteration,
                        len(data_loader),
                        val_loss,
                        math.exp(min(20, val_loss)),
                    )
                )

            # Forward evaluation.
            output, (num_bytes, num_chars) = forward_step(batch, model, eval_metric, config, save_path)

            # Reduce across processes.
            if parallel_state.is_pipeline_last_stage():
                torch.distributed.all_reduce(
                    output, group=parallel_state.get_data_parallel_group()
                )

                total_output += output
                if num_bytes:
                    total_num_bytes += num_bytes
                if num_chars:
                    total_num_chars += num_chars

    return total_output, (total_num_bytes, total_num_chars)


def evaluate_and_print_results(task, dataset_nm, data_loader, model, eval_metric, save_path):
    """Evaluate and print results on screen."""

    output, (total_num_bytes, total_num_chars) = evaluate(data_loader, model, eval_metric, save_path)

    string = " validation results on {}({}) | ".format(task, dataset_nm)
    if is_last_rank():
        if eval_metric == "loss":
            num_tokenized_tokens = data_loader.dataset.num_tokenized_tokens
            num_original_tokens = data_loader.dataset.num_original_tokens
            val_loss = output / (num_tokenized_tokens - 1)
            ppl = math.exp(min(20, val_loss))
            token_ratio = (num_tokenized_tokens - 1) / (num_original_tokens - 1)
            adjusted_ppl = math.exp(min(20, val_loss * token_ratio))
            # ppl = 2^{\frac{num_total_bytes}{num_total_words}*bpb}
            ## therefore, bpb = \frac{num_total_words}{num_total_bytes}log_{2}{ppl}
            # bpc (bits per characters) = \frac{bpw*num_total_words}{num_total_characters}
            # bpb (bits per bytes) = \frac{bpw*num_total_words}{num_total_bytes}
            ## where bpw is bits per words
            ## therefore, bpc = \frac{num_total_bytes}{num_total_characters} * bpb
            bpb = (num_tokenized_tokens / total_num_bytes) * math.log2(ppl)
            bpc = (total_num_bytes / total_num_chars) * bpb
            string += "avg loss: {:.4E} | ".format(val_loss)
            string += "ppl: {:.4E} | ".format(ppl)
            string += "adjusted ppl: {:.4E} | ".format(adjusted_ppl)
            string += "token ratio: {} | ".format(token_ratio)
            string += "bpb: {:.4E} | ".format(bpb)
            string += "bpc: {:.4E} |".format(bpc)

        elif eval_metric == "accuracy":
            num_examples = len(data_loader.dataset)
            acc = output / num_examples
            string += "number correct: {:.4E} | ".format(output)
            string += "total examples: {:.4E} | ".format(num_examples)
            string += "avg accuracy: {:.4E}".format(acc)

        else:
            raise NotImplementedError(
                "evaluation method for {} metric is not "
                "implemented yet.".format(eval_metric)
            )

        length = len(string) + 1
        print("-" * length)
        print(string)
        print("-" * length)


def main():
    """Main program."""
    args = get_args()
    print_rank_0(args)

    if args.num_layers_per_virtual_pipeline_stage is not None:
        print("Interleaved pipeline schedule is not yet supported for text generation.")
        exit()

    eval_metric = "loss"

    # Set up model and load checkpoint.
    model = get_model(get_model_provider(eval_metric))
    if args.pretrained_checkpoint is not None:
        args.load = args.pretrained_checkpoint
        _ = load_checkpoint(model, None, None)

    assert len(model) == 1, "Above condition should have caught this"
    model = model[0]

    # Data stuff.
    dataset = build_dataset(args.task)
    dataloader = build_data_loader(
        dataset, args.micro_batch_size, args.num_workers, drop_last=False
    )

    # Run evaluation.
    save_dir = "{}/logs/ppl_results".format(sys.path[0])
    postfix = datetime.now().strftime("%Y_%m_%d-%I_%M_%S_%p")
    save_path = os.path.join(save_dir, "{}_{}_{}.jsonl".format(args.pretrained_checkpoint.split("/")[-1], dataset.name, postfix))
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    print_rank_0("output_file_path: {}".format(save_path))
    evaluate_and_print_results(args.task, dataset.name, dataloader, model, eval_metric, save_path)

    print_rank_0("done :-)")
