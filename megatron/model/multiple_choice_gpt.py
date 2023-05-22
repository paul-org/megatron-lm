# coding=utf-8
# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multiple choice model."""

import torch

from megatron import get_args, print_rank_last
from megatron import mpu
from megatron.model.enums import AttnMaskType
from megatron.model.language_model import get_language_model
from megatron.model.utils import get_linear_layer
from megatron.model.utils import init_method_normal
from megatron.model.utils import scaled_init_method_normal
from .module import MegatronModule


class MultipleChoice(MegatronModule):

    def __init__(self,
                 num_tokentypes=0,
                 pre_process=True,
                 post_process=True):
        super(MultipleChoice, self).__init__(share_word_embeddings=False)
        args = get_args()

        init_method = init_method_normal(args.init_method_std)
        self.pre_process = pre_process
        self.post_process = post_process

        self.language_model, self._language_model_key = get_language_model(
            num_tokentypes=num_tokentypes,
            add_pooler=False, # True -> False (gpt settings)
            encoder_attn_mask_type=AttnMaskType.causal, # padding -> causal (gpt settings)
            init_method=init_method,
            scaled_init_method=scaled_init_method_normal(args.init_method_std,
                                                         args.num_layers),
            pre_process=self.pre_process,
            post_process=self.post_process)

        # Multi-choice head.
        if self.post_process:
            self.multichoice_dropout = torch.nn.Dropout(args.hidden_dropout)
            self.multichoice_head = get_linear_layer(args.hidden_size, 1,
                                                     init_method)
            self._multichoice_head_key = 'multichoice_head'

    def set_input_tensor(self, input_tensor):
        """See megatron.model.transformer.set_input_tensor()"""
        self.language_model.set_input_tensor(input_tensor)

    def forward(self, model_input, attention_mask, tokentype_ids=None, cls_index=None):

        # [batch, choices, sequence] --> [batch * choices, sequence] -->
        #    transformer --> [batch, choices] --> softmax

        # Ensure the shape is [batch-size, choices, sequence]
        input_ids = model_input

        # assert len(attention_mask.shape) == 3 # 현재 작동하지 않음 (attention_mask 생성 부분이 달라짐)
        # 추후에 hellaswag 외의 태스크가 추가될 경우 arg 쓰는 방향으로 수정
        num_choices = 4 # 원래는 attention_mask으로 유추하게 해야되는데, attention_mask이 예시와 다르게 들어와서 4로 셋팅

        # Position ids.
        squeezed_position_ids = torch.arange(input_ids.shape[-1], dtype=torch.long, device=input_ids.device)
        position_ids = squeezed_position_ids.unsqueeze(0).expand_as(input_ids)

        lm_output = self.language_model(
            input_ids,
            position_ids,
            attention_mask,
            tokentype_ids=tokentype_ids
        )

        if self.post_process:
            # lm output : (seq_len, batch_size, hidden_dim)
            # cls_index : (batch_size)
            assert lm_output.dim() == 3
            assert cls_index is not None

            # extract end token for each batch
            cls_index = cls_index.unsqueeze(-1)
            cls_index = cls_index.expand((-1, lm_output.size(-1))).unsqueeze(0)
            pooled_output = lm_output.gather(0, cls_index).squeeze(0)
            multichoice_output = self.multichoice_dropout(pooled_output)
            multichoice_logits = self.multichoice_head(multichoice_output)

            # Reshape back to separate choices.
            multichoice_logits = multichoice_logits.view(-1, num_choices)

            return multichoice_logits
        return lm_output

    def state_dict_for_save_checkpoint(self, destination=None, prefix='',
                                       keep_vars=False):
        """For easy load when model is combined with other heads,
        add an extra key."""

        state_dict_ = {}
        state_dict_[self._language_model_key] \
            = self.language_model.state_dict_for_save_checkpoint(
                prefix=prefix, keep_vars=keep_vars)
        if self.post_process:
            state_dict_[self._multichoice_head_key] \
                = self.multichoice_head.state_dict(
                    prefix=prefix, keep_vars=keep_vars)
        return state_dict_

    def load_state_dict(self, state_dict, strict=True):
        """Customized load."""

        self.language_model.load_state_dict(
            state_dict[self._language_model_key], strict=strict)
        if self.post_process:
            if self._multichoice_head_key in state_dict:
                self.multichoice_head.load_state_dict(
                    state_dict[self._multichoice_head_key], strict=strict)
            else:
                print_rank_last('***WARNING*** could not find {} in the checkpoint, '
                                'initializing to random'.format(
                                    self._multichoice_head_key))
