
import logging
import re
import types
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

from megatron.core.parallel_state import (
    get_pipeline_model_parallel_rank,
    get_pipeline_model_parallel_world_size,
    get_virtual_pipeline_model_parallel_world_size,
)
from megatron.core.pipeline_parallel.schedules import get_tensor_shapes
from megatron.core.utils import (
    get_model_config,
    get_model_type,
    get_model_xattn,
)

logger = logging.getLogger(__name__)


def get_tensor_shapes_adjust_fn_for_simpo(
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
) -> Union[Callable, None]:
    if (
        forward_only
        or get_pipeline_model_parallel_world_size() == 1
        or get_virtual_pipeline_model_parallel_world_size() is not None
    ):
        return None
    # Unwrap
    if isinstance(model, list):
        model = model[0]
    while hasattr(model, "module"):
        model = model.module

    def adjust_tensor_shapes(*args, **kwargs):
        rank = get_pipeline_model_parallel_rank()
        config = get_model_config(model)
        model_type = get_model_type(model)
        encoder_decoder_xattn = get_model_xattn(model)

        recv_tensor_shapes = get_tensor_shapes(
            rank=rank - 1,
            model_type=model_type,
            seq_length=seq_length,
            micro_batch_size=micro_batch_size * 2,
            decoder_seq_length=decoder_seq_length,
            config=config,
            encoder_decoder_xattn=encoder_decoder_xattn,
        )
        send_tensor_shapes = get_tensor_shapes(
            rank=rank,
            model_type=model_type,
            seq_length=seq_length,
            micro_batch_size=micro_batch_size * 2,
            decoder_seq_length=decoder_seq_length,
            config=config,
            encoder_decoder_xattn=encoder_decoder_xattn,
        )
        
        return recv_tensor_shapes, send_tensor_shapes

    return adjust_tensor_shapes