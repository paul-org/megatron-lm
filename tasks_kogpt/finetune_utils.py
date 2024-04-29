# coding=utf-8

"""Finetune utilities."""

from functools import partial
import os

import torch

from megatron.training import get_args, get_num_microbatches
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.utils import print_rank_0
from megatron.training import get_timers
from megatron.training import get_tokenizer
from megatron.training.checkpointing import load_checkpoint
from megatron.training.checkpointing import save_checkpoint
from megatron.core import mpu
from megatron.core.enums import ModelType
from megatron.core.utils import get_model_config
from megatron.training.logger import MLFlowLogger
from megatron.training.training import evaluate_and_print_results
from megatron.training import get_model
from megatron.training.training import setup_model_and_optimizer
from megatron.training.training import train_step
from megatron.training.training import training_log
from megatron.training.utils import average_losses_across_data_parallel_group
from megatron.training.utils import calc_params_l2_norm
from megatron.training.utils import check_adlr_autoresume_termination
from megatron.training.utils import get_ltor_masks_and_position_ids
from megatron.training.utils_skt import save_settings

from pretrain_gpt import loss_func as pretrain_gpt_loss_func

from tasks_kogpt.common import CATEGORY2TASKS


def process_batch(batch):
    """Process batch and produce inputs for the model."""
    args = get_args()
    tokenizer = get_tokenizer()

    # For BERT
    if args.tokenizer_type in ["BertWordPieceLowerCase"]:
        tokens = batch["text"].long().cuda().contiguous()
        types = batch["types"].long().cuda().contiguous()
        labels = batch["label"].long().cuda().contiguous()
        attention_mask = batch["padding_mask"].float().cuda().contiguous()
        if args.fp16:
            attention_mask = attention_mask.half()

        return tokens, types, labels, attention_mask

    # Assume the others are GPT
    if args.task.lower() in CATEGORY2TASKS["text_generation"]:  # text generation
        text = batch["text"]  # context + label, [bs, seq]
        tokens = text[:, :-1].long().cuda().contiguous()  # prev text, [bs, seq]
        labels = text[:, 1:].long().cuda().contiguous()  # next text, [bs, seq]
    elif args.task.lower() in CATEGORY2TASKS["text_similarity"]:  # text regression
        tokens = batch["text"].long().cuda().contiguous()
        labels = batch["label"].float().cuda().contiguous()  # similarity score
    elif (
        args.task.lower() in CATEGORY2TASKS["text_classification"]
    ):  # text classification
        tokens = batch["text"].long().cuda().contiguous()
        labels = batch["label"].long().cuda().contiguous()  # class id
    elif (
        args.task.lower() in CATEGORY2TASKS["multiple_choice"]
    ):  # multiple choice
        tokens = batch["text"].long().cuda().contiguous() # context + ending_1 [SEP] context + ending_2 [SEP] ... contex + ending_4
        labels = batch["label"].long().cuda().contiguous()  # class id
    else:
        raise Exception(f"task '{args.task.lower()}' isn't defined for finetuning.")

    cls_index = batch["end_of_token_index"].long().cuda().contiguous()
    if len(tokens.size()) == 3: # HellaSwag
        bs, num_choice, seq_len = tokens.size()
        tokens = tokens.view(bs * num_choice, seq_len) # reshape [bs, num_choice, seq_len] -> bs * num_choice, seq_len
        cls_index = cls_index.view(bs * num_choice) # reshape [bs, num_choice] -> bs * num_choice

    # loss eod mask
    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        tokens,
        tokenizer.eod,
        args.reset_position_ids,
        args.reset_attention_mask,
        args.eod_mask_loss,
    )

    # context loss mask for text generation
    if args.task.lower() in CATEGORY2TASKS["text_generation"]:
        for loss_mask_item, ctx_len in zip(loss_mask, batch['context_len']):
            loss_mask_item[:ctx_len-1] = 0
    if args.fp16:
        attention_mask = attention_mask.half()

    return tokens, cls_index, labels, attention_mask, loss_mask, position_ids


def cross_entropy_loss_func(labels, output_tensor):
    logits = output_tensor

    # Cross-entropy loss.
    loss_func = torch.nn.CrossEntropyLoss()
    loss = loss_func(logits.contiguous().float(), labels)

    # Reduce loss for logging.
    averaged_loss = average_losses_across_data_parallel_group([loss])

    return loss, {"lm loss": averaged_loss[0]}


def mse_loss_func(labels, output_tensor):
    logits = output_tensor

    # MSE loss
    loss_func = torch.nn.functional.mse_loss
    loss = loss_func(logits.squeeze().contiguous().float(), labels.float())

    # Reduce loss for logging.
    averaged_loss = average_losses_across_data_parallel_group([loss])

    return loss, {"lm loss": averaged_loss[0]}


def _cross_entropy_forward_step(batch, model):
    """Simple forward step with cross-entropy loss."""
    args = get_args()

    # Get the batch.
    timers = get_timers()
    timers("batch-generator").start()
    try:
        batch_ = next(batch)
    except BaseException:
        batch_ = batch

    if (
        args.task.lower() in CATEGORY2TASKS["text_generation"]
    ):  # text generation (predict next token)
        tokens, _, labels, attention_mask, loss_mask, position_ids = process_batch(
            batch_
        )
    elif (
        args.task.lower() in CATEGORY2TASKS["text_similarity"]
        or args.task.lower() in CATEGORY2TASKS["text_classification"]
        or args.task.lower() in CATEGORY2TASKS["multiple_choice"]
    ):  # regression or classification
        tokens, cls_index, labels, attention_mask, _, _ = process_batch(batch_)
    else:
        raise Exception(f"task '{args.task.lower()}' isn't defined for finetuning.")
    timers("batch-generator").stop()

    # Forward model.
    if (
        args.task.lower() in CATEGORY2TASKS["text_generation"]
    ):  # text generation (predict next token)
        output_tensor = model(tokens, position_ids, attention_mask, labels=labels)
        return output_tensor, partial(pretrain_gpt_loss_func, loss_mask)
    elif (
        args.task.lower() in CATEGORY2TASKS["text_similarity"]
        or args.task.lower() in CATEGORY2TASKS["text_classification"]
        or args.task.lower() in CATEGORY2TASKS["multiple_choice"]
    ):  # regression or classification
        output_tensor = model(tokens, attention_mask, cls_index=cls_index)
        return output_tensor, partial(cross_entropy_loss_func, labels)
    else:
        raise Exception(f"task '{args.task.lower()}' isn't defined for finetuning.")


def _mse_forward_step(batch, model):
    """Simple forward step with cross-entropy loss."""
    timers = get_timers()

    # Get the batch.
    timers("batch-generator", log_level=2).start()
    try:
        batch_ = next(batch)
    except BaseException:
        batch_ = batch
    args = get_args()
    tokens, cls_index, labels, attention_mask, _, _ = process_batch(batch_)
    timers("batch-generator").stop()

    # Forward model.
    output_tensor = model(tokens, attention_mask, cls_index=cls_index)

    return output_tensor, partial(mse_loss_func, labels)


def build_data_loader(dataset, micro_batch_size, num_workers, drop_last,
        task_collate_fn=None):
    """Data loader. Note that batch-size is the local (per GPU) batch-size."""

    # Sampler.
    world_size = mpu.get_data_parallel_world_size()
    rank = mpu.get_data_parallel_rank()
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank
    )

    # Data loader. Note that batch size is the per GPU batch size.
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=micro_batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=True,
        collate_fn=task_collate_fn
    )

    return data_loader


def _build_infinite_size_dataloader(dataloader):
    """Build a looped dataloader with infinite size."""

    iterator = dataloader.__iter__()
    while True:
        try:
            yield iterator.__next__()
        except StopIteration:
            iterator = dataloader.__iter__()


def _build_train_valid_dataloaders(train_dataset, valid_dataset,
    task_collate_fn=None):
    """Traing and validation dataloaders."""
    args = get_args()

    print_rank_0("building train and validation dataloaders ...")
    # Training dataset.
    train_dataloader = build_data_loader(
        train_dataset, args.micro_batch_size, args.num_workers, True,
        task_collate_fn
    )
    # Set the training iterations.
    args.train_iters_per_epoch = len(train_dataloader)
    args.train_iters = args.epochs * args.train_iters_per_epoch
    # Validation dataset. For this dataset, we do not need to set up
    # shuffling so we can just use a simple infinite loop.
    valid_dataloader_ = build_data_loader(
        valid_dataset, args.valid_micro_batch_size, args.num_workers, True,
        task_collate_fn
    )
    valid_dataloader = _build_infinite_size_dataloader(valid_dataloader_)

    # Now that we've built the data loaders, set batch_size arguments
    # to the actual batch size the model will see for this dataset.
    # This is necessary so pipeline transfers know what size they are
    # and the LR schedule, which is based on samples seen, gets set
    # correctly.
    args.orig_micro_batch_size = args.micro_batch_size
    args.orig_global_batch_size = args.global_batch_size
    args.orig_valid_micro_batch_size = args.valid_micro_batch_size
    args.orig_valid_global_batch_size = args.valid_global_batch_size
    if hasattr(train_dataset, "sample_multiplier"):
        # If our dataset as a sample_multiplier attribute that means
        # each "sample" from the dataset actually has multiple samples
        # that will collapse into the batch dimension (for example in
        # the RACE dataset that has several options), we need to
        # account for that when setting the micro batch size.
        args.micro_batch_size *= train_dataset.sample_multiplier
        args.global_batch_size *= train_dataset.sample_multiplier
        args.valid_micro_batch_size *= train_dataset.sample_multiplier
        args.valid_global_batch_size *= train_dataset.sample_multiplier

    return train_dataloader, valid_dataloader


def _train(
    model,
    optimizer,
    lr_scheduler,
    forward_step,
    train_dataloader,
    valid_dataloader,
    end_of_epoch_callback,
):
    """Train the model."""
    args = get_args()
    timers = get_timers()
    config = core_transformer_config_from_args(args)
    model[0].config = config
    config = get_model_config(model[0])

    # Add scale_loss function to config
    config.grad_scale_func = optimizer.scale_loss

    assert get_num_microbatches() == 1, "finetuning with gradient accumulation doesn't currently work"

    task_type = "finetune"
    if bool(args.fewshot):
        if bool(args.gen_based_eval):
            task_type = "fewshot_gen"
        else:
            task_type = "fewshot"

    print_rank_0("initializing mlflow")
    use_last_rank = args.task not in ["klue_mrc", "sft"]
    MLFlowLogger.initialize(f"GLM {task_type} {args.task}", use_last_rank=use_last_rank)
    print_rank_0("initializing mlflow done")
    if args.iteration == 0:
        MLFlowLogger.log_hparams(args)

        tags = {
            "date": args.date,
            "task_type": task_type,
            "task": args.task,
            "pretrained_checkpoint": os.path.basename(args.pretrained_checkpoint),
            "num_classes": int(train_dataloader.dataset.num_classes),
            "global_batch_size": int(args.global_batch_size),
            "micro_batch_size": int(args.micro_batch_size),
            "valid_global_batch_size": int(args.valid_global_batch_size),
            "valid_micro_batch_size": int(args.valid_micro_batch_size),
            "split": args.split,
            "distributed_backend": args.distributed_backend,
            "world_size": int(args.world_size),
            "tp": int(args.tensor_model_parallel_size),
            "pp": int(args.transformer_pipeline_model_parallel_size),
            "dp": int(
                int(args.world_size)
                / int(args.tensor_model_parallel_size)
                / int(args.transformer_pipeline_model_parallel_size)
            ),
            "seed": int(args.seed),
            "seq_length": int(args.seq_length),
            "vocab_file": os.path.basename(args.vocab_file),
            "padded_vocab_size": int(args.padded_vocab_size),
            "recompute_granularity": args.recompute_granularity,
            "recompute_method": args.recompute_method,
            "epochs": int(args.epochs),
            "iter_per_epoch": int(args.iter_per_epoch),
            "optimizer": args.optimizer,
            "lr": float(args.lr),
            "min_lr": float(args.min_lr),
            "lr_decay_style": args.lr_decay_style,
            "weight_decay": float(args.weight_decay),
            "valid_metric_file": args.valid_metric_file,
            "valid_predict_file": args.valid_predict_file,
            "tensorboard_dir": args.tensorboard_dir,
        }
        MLFlowLogger.log_tags(tags)

    # Turn on training mode which enables dropout.
    for m in model:
        m.train()

    # Tracking loss.
    losses_dict_sum = {}

    # Starting epoch and iteration
    start_epoch = args.iteration // args.train_iters_per_epoch
    start_iteration = args.iteration % args.train_iters_per_epoch
    iteration = args.iteration

    # Memory reporting flag.
    report_memory_flag = True

    # For each remaining epoch
    timers("interval-time", log_level=0).start(barrier=True)
    for epoch in range(start_epoch, args.epochs):
        print_rank_0("working on epoch {} ...".format(epoch + 1))

        # Set the data loader epoch to shuffle the index iterator.
        train_dataloader.sampler.set_epoch(args.seed + epoch)
        MLFlowLogger.log_metric("epoch", epoch)

        # For all the batches in the dataset.
        for iteration_, batch in enumerate(train_dataloader):

            # Ignore the iterations before starting value
            if iteration_ < start_iteration:
                continue
            # Set to zero so the next epoch does not skip any batches.
            start_iteration = 0

            # Train for one step.
            out = train_step(forward_step, batch, model, optimizer, lr_scheduler, config)
            losses_dict, skipped_iter, grad_norm, num_zeros_in_grad = out
            iteration += 1

            MLFlowLogger.log_metrics(losses_dict, step=epoch)  # loss

            # Logging.
            params_norm = None
            if args.log_params_norm:
                params_norm = calc_params_l2_norm(model)                
            report_memory_flag = training_log(
                losses_dict,
                losses_dict_sum,
                optimizer.param_groups[0]["lr"],
                args.decoupled_lr,
                iteration,
                optimizer.get_loss_scale().item(),
                report_memory_flag,
                skipped_iter,
                grad_norm,
                params_norm,
                num_zeros_in_grad,
            )

            # Autoresume
            if args.adlr_autoresume and (
                iteration % args.adlr_autoresume_interval == 0
            ):
                check_adlr_autoresume_termination(
                    iteration, model, optimizer, lr_scheduler
                )

            # Checkpointing
            if (
                args.save
                and args.save_interval
                and iteration % args.save_interval == 0
                and not args.save_last_epoch_only
            ):
                save_checkpoint(iteration, model, optimizer, lr_scheduler, args.num_floating_point_operations_so_far)

            if args.eval_interval and iteration % args.eval_interval == 0:
                prefix = "iteration {}".format(iteration)
                evaluate_and_print_results(
                    prefix,
                    forward_step,
                    valid_dataloader,
                    model,
                    iteration,
                    None,
                    config,
                    False,
                )  # val_loss

            if args.valid_interval and iteration % args.valid_interval == 0:
                # Evaluate metrics
                end_of_epoch_callback(model, epoch, output_predictions=True)

        # Checkpointing at the end of each epoch.
        if args.save and (not args.save_last_epoch_only or epoch + 1 == args.epochs):
            save_checkpoint(iteration, model, optimizer, lr_scheduler, args.num_floating_point_operations_so_far)
            if torch.distributed.get_rank() == 0:
                save_settings(args)

        # Callback at the end of each epoch.
        if end_of_epoch_callback is not None:
            end_of_epoch_callback(model, epoch, output_predictions=True)

    MLFlowLogger.finalize()


def finetune(
    train_valid_datasets_provider,
    model_provider,
    forward_step=_cross_entropy_forward_step,
    end_of_epoch_callback_provider=None,
):
    """Main finetune function used across all tasks."""
    args = get_args()
    timers = get_timers()

    assert (
        args.rampup_batch_size is None
    ), "batch size scaling is not supported for finetuning"

    # Train and validation data loaders.
    timers("train/valid/test dataset/dataloder", log_level=0).start()
    if args.epochs > 0:
        train_dataset, valid_dataset = train_valid_datasets_provider()
        train_dataloader, valid_dataloader = _build_train_valid_dataloaders(
            train_dataset, valid_dataset
        )
    else:
        args.train_iters = 0
    timers("train/valid/test dataset/dataloder").stop()

    # Build calback function.
    timers("callback function", log_level=0).start()
    end_of_epoch_callback = None
    if end_of_epoch_callback_provider is not None:
        end_of_epoch_callback = end_of_epoch_callback_provider()
    timers("callback function").stop()

    # Build model, optimizer and learning rate scheduler.
    timers("model and optimizer", log_level=0).start()
    if args.epochs > 0:
        args.finetune = False
        model, optimizer, lr_scheduler = setup_model_and_optimizer(
            model_provider, ModelType.encoder_or_decoder
        )
        args.finetune = True
    else:
        model = get_model(model_provider)
        args.iteration = 0
    timers("model and optimizer").stop()

    # If pretrained checkpoint is provided and we have not trained for
    # any iteration (i.e., iteration is zero), then load the pretrained
    # checkpoint.
    timers("pretrained checkpoint", log_level=0).start(barrier=True)
    if args.iteration == 0 and args.pretrained_checkpoint is not None:
        original_load = args.load
        args.load = args.pretrained_checkpoint
        _ = load_checkpoint(model, None, None)
        args.load = original_load
        # This is critical when only model is loaded. We should make sure
        # main parameters are also updated.
        if args.epochs > 0:
            optimizer.reload_model_params()
    timers("pretrained checkpoint").stop()

    # Print setup timing.
    print_rank_0("done with setups ...")
    timers.log(
        [
            "train/valid/test dataset/dataloder",
            "callback function",
            "model and optimizer",
            "pretrained checkpoint",
        ]
    , barrier=True)
    print_rank_0("training ...")

    # Finetune the model.
    if args.epochs > 0:
        _train(
            model,
            optimizer,
            lr_scheduler,
            forward_step,
            train_dataloader,
            valid_dataloader,
            end_of_epoch_callback,
        )
    # Or just evaluate.
    else:
        if end_of_epoch_callback is not None:
            print_rank_0("evaluation only mode, setting epoch to -1")
            end_of_epoch_callback(model, epoch=-1, output_predictions=True)
    print_rank_0("done :-)")
