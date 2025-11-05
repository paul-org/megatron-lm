import datasets
import torch
import os
import tqdm
import numpy as np
import random
import logging
from torch.nn.utils.rnn import pad_sequence
from collections import defaultdict
from typing import Dict, List, Optional, Callable, Union, Tuple, Iterable
from prompt_builder.dataset import ls_jsonl_path
import prompt_builder
from prompt_builder.tasks.general import GeneralTurn, GeneralBuilder
# import packing_utils

def sort_array_by_index(array, index):
    ranked_index = sorted(range(len(array)), key=lambda x: (index[x], x))  # add x for original keep order
    return [array[i] for i in ranked_index]


def example2prompt(builder, example, rng=None, get_gt_length=False, general_include_key=[], general_exclude_key=[]):
    old_setting = builder.param.cut_logic_try_max_count, builder.param.cut_logic_priority

    def _is_general(file_name):
        is_excluded = any([exclude_key in file_name for exclude_key in general_exclude_key])
        if is_excluded:
            return False
        else:
            return any([include_key in file_name for include_key in general_include_key])

    def _revert_setting():
        builder.param.cut_logic_try_max_count, builder.param.cut_logic_priority = old_setting

    # if function is too long in negative, remove function is OK.
    function_cnt = len(example.get('meta', {}).get('functions', []))
    if example.get('source') not in {'function_call', 'bypass'} and function_cnt and hasattr(builder.param, 'cut_logic_try_max_count'):  # noqa
        builder.param.cut_logic_try_max_count = 3000
        builder.param.cut_logic_priority = ['function_smart']

    is_general = _is_general(example.get('file_name', ''))
    doc_id = example.get('doc_id', '')
    ground_truth = None
    if 'talks' in example:
        if 'role' in example['talks'][-1]:
            while example['talks'] and example['talks'][-1]['role'] == 'assistant':
                ground_truth = example['talks'][-1]['msg']
                del example['talks'][-1]
        elif example.get('target') and len(example['talks']) % 2 != example['target']:
            ground_truth = example['talks'][-1]['msg']
            del example['talks'][-1]
        data = builder.SessionClass.from_dict(example, strict_=False)
    else:
        while example['messages'] and example['messages'][-1]['role'] == 'assistant':
            # change last turn to 'user'
            # accept only assistant's turn.
            ground_truth = example['messages'][-1]['content']
            del example['messages'][-1]
        data = prompt_builder.input_converter.convert_input2(builder, example)

    try:
        data = builder.data_to_example(data, rng=rng)
    except prompt_builder.BuilderInputDataError as e:
        print(
            f"[Skip] length over, builder.data_to_example fail: {e}, in data: {doc_id}", flush=True,
        )
        data = None
    except prompt_builder.BuilderException as e:
        s = str(e)
        if 'Cutting logic bug' in s:
            data = None  # temporary logic
        else:
            raise e

    _revert_setting()
    if get_gt_length:
        if ground_truth and is_general:
            ground_truth_len = len(builder.tokenizer._tokenizer.tokenize(ground_truth))
        else:
            ground_truth_len = None
        return data, ground_truth_len
    else:
        return data
    

def _refine_text(text):
    if isinstance(text, dict) and 'response' in text:
        text = text['response']
    text = text.strip()
    return '\n'.join(x.rstrip() for x in text.split('\n'))


def _get_content(builder, candidate, rng=None):
    if isinstance(candidate, dict):
        # openai chat format
        if "tool_calls" in candidate:
            candidate = {
                "msg": candidate["content"],
                "function_call": [tool_call["function"] for tool_call in candidate["tool_calls"]]
            }
        candidate["speaker"] = "assistant"
        candidate["role"] = "assistant"
        candidate["not_trainable"] = 0

        general_turn = GeneralTurn.from_dict(candidate)
        general_turn.init(builder, rng, None)
        return _refine_text(general_turn.get_content())
    else:
        return _refine_text(candidate)


def example2preference(builder, example, *, do_shuffle=False, rng=None, margin_map=None, max_candidate_length=256, sort=False):
    assert isinstance(builder, GeneralBuilder)
    assert not (do_shuffle and sort), 'do_shuffle and sort is exclusive.'

    if 'preference' in example:  # TODO
        # assert 'output1' not in example and 'output_1' not in example
        preference = example['preference']
        if 'ranks' in preference:
            ranks = preference['ranks']
            candidate_list = preference['responses']
        else:
            ranks = []
            candidate_list = []
            for el in preference['elements']:
                ranks.append(el['rank'])
                candidate_list.append(el['response'])
        margins = preference.get('margin', None)

    else:
        prefix = 'output' if 'output1' in example else 'output_'
        ranks = example.get('ranks', None)
        margins = example.get('margin', None)
        candidate_list = []
        for i in range(max_candidate_length):
            key = f"{prefix}{i + 1}"
            if i > 1 and key not in example:
                break
            candidate_list.append(example[key])
    assert len(candidate_list) > 1

    candidate_list = [_get_content(builder, candidate, rng) for candidate in candidate_list]
    assert ranks is None or len(set(ranks)) > 1

    if margins is not None and margin_map:
        if isinstance(margins, list):
            for margin in margins:
                for i, m in enumerate(margin):
                    sign = -1 if m < 0 else 1
                    margin[i] = sign * margin_map[str(m).lstrip('-')]
        else:
            margins = margin_map[str(margins)]
            assert margins >= 0, "margin value must be >= 0"

    if isinstance(margins, list):
        # assertion.
        length = len(margins)
        for i in range(length):
            for j in range(i + 1, length):
                if margins[i][j] == -margins[j][i]:
                    pass
                elif margins[j][i] == 0:
                    margins[j][i] = -margins[i][j]
                else:
                    raise ValueError("Margin matrix invalid, must margins[i][j] == -margins[j][i]")

    candidate_num = len(candidate_list)

    if not ranks:
        ranks = list(range(candidate_num))  # ascending order, first is win.

    assert len(ranks) == candidate_num, f"Rank:{len(ranks)} vs {candidate_num}"

    if do_shuffle or sort:
        indexes = list(range(len(ranks)))
        if do_shuffle:
            if rng is None:
                rng = np.random
            rng.shuffle(indexes)
        else:
            indexes = sorted(indexes, key=lambda x: (ranks[x], x))  # sort by rank, but keep original order
        ranks = sort_array_by_index(ranks, indexes)
        candidate_list = sort_array_by_index(candidate_list, indexes)
        if isinstance(margins, list):
            margins = sort_array_by_index(
                [sort_array_by_index(x, indexes) for x in margins],
                indexes
            )
    return candidate_list, ranks, margins


class TemporarilySeededRandom:
    def __init__(self, seed):
        """Temporarily set the random seed, and then restore it when exiting the context."""
        self.seed = seed
        self.stored_state = None
        self.stored_np_state = None

    def __enter__(self):
        # Store the current random state
        self.stored_state = random.getstate()
        self.stored_np_state = np.random.get_state()

        # Set the random seed
        random.seed(self.seed)
        np.random.seed(self.seed)

    def __exit__(self, exc_type, exc_value, traceback):
        # Restore the random state
        random.setstate(self.stored_state)
        np.random.set_state(self.stored_np_state)
        
    
def _get_length_grouped_indices(lengths, global_batch_size, generator):
    """
    Return a list of indices so that each slice of `global_batch_size` consecutive indices correspond to elements of similar
    lengths. To do this, the indices are:

    - sorted by length
    - grouped in global batches of size 'local_batch_size * world_size'
    - randomly permuted by group

    The result is the concatenation of all global batches.
    """

    perm_indices = torch.randperm(len(lengths), generator=generator).tolist()
    perm_lengths = [lengths[i] for i in perm_indices]
    remain_count = len(lengths) % global_batch_size

    if remain_count:
        remain = perm_indices[-remain_count:]
        perm_indices = perm_indices[:-remain_count]
        perm_lengths = perm_lengths[:-remain_count]
    else:
        remain = []

    perm_sorted_indices = sorted(list(range(len(perm_lengths))), key=lambda i: perm_lengths[i])
    sorted_indices = [perm_indices[i] for i in perm_sorted_indices]

    slide_start_idx = torch.randint(0, global_batch_size, (1, ), generator=generator).item()
    sorted_indices = sorted_indices[slide_start_idx:] + sorted_indices[:slide_start_idx]

    batch_sorted_indices = [sorted_indices[i: i + global_batch_size] for i in range(0, len(lengths), global_batch_size)]
    batch_perm = torch.randperm(len(batch_sorted_indices), generator=generator).tolist()
    batch_sorted_indices = [batch_sorted_indices[i] for i in batch_perm]
    flat_sorted_indices = [i for batch in batch_sorted_indices for i in batch]
    return flat_sorted_indices + remain


def _get_skt_comparison(builder, rows, dataset_rng, ignore_not_exists, desc='Processing SKT comparison', silent=False):
    data = defaultdict(lambda: defaultdict(list))
    for row in tqdm.tqdm(rows, desc=desc, disable=silent, mininterval=60):
        example = example2prompt(builder, row, rng=dataset_rng)
        if example is None:
            continue
        
        query_ids = example.input_ids
        prompt = builder.tokenizer.detokenize(query_ids, skip_special_tokens=False)

        try:
            candidates, ranks, margin = example2preference(builder, row, sort=True)
            if margin is None:
                margin = 0
        except KeyError:
            if ignore_not_exists:
                margin = 0
                candidates = ['Dummy1ForOnlineDPO', 'Dummy2ForOnlineDPO']
                ranks = [1, 2]
            else:
                raise

        if "common_output_prefix" in row and row["common_output_prefix"]:
            prompt = prompt + row["common_output_prefix"]

        if "exclude_output_eos" in row and row["exclude_output_eos"]:
            exclude_output_eos = True
        else:
            exclude_output_eos = False

        # Multi-rank 처리
        for i in range(len(candidates)):
            chosen_response = candidates[i]
            if ranks[i] > 1 or ranks[i] != ranks[0]:
                # do not use first rank is not 1st, maybe this is low quality.
                continue
            for j in range(i + 1, len(candidates)):
                if ranks[i] == ranks[j]:
                    continue

                if 'sft_target' not in data[prompt]:
                    data[prompt]['sft_target'] = chosen_response
                m = margin[0][-1] if isinstance(margin, list) else margin
                rejected_response = candidates[j]

                n_responses = len(data[prompt]['responses'])
                data[prompt]['pairs'].append((n_responses, n_responses + 1))
                data[prompt]['responses'].extend([chosen_response, rejected_response])
                data[prompt]['margin'].append(m)
                data[prompt]['exclude_output_eos'].append(exclude_output_eos)
                
    return data

def get_skt_comparison_distributed(path, builder, split, silent=False, ignore_not_exists=False):
    
    try:
        dataset = datasets.load_dataset("json", data_files=path.strip(), split='train', encoding='utf-8-sig')
    except:
        import json
        dataset = []
        for jsonl_path in ls_jsonl_path(path):
            with open(jsonl_path, 'r', encoding='utf-8-sig') as f:
                dataset.extend([json.loads(line) for line in f])
    
    dataset_rng = np.random.RandomState(seed=2)
     
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else -1

    if rank >= 0 and world_size > 0:
        total_size = len(dataset)
        per_rank = (total_size // world_size) + 1
        start_idx = rank * per_rank
        end_idx = start_idx + per_rank if rank != world_size - 1 else total_size
        end_idx = min(end_idx, total_size)
        dataset_per_rank = dataset[start_idx:end_idx]
        
        num_chunk = 16
        data = defaultdict(lambda: defaultdict(list))
        
        for i in range(num_chunk):
            chunk_length = len(dataset_per_rank) // num_chunk + 1
            chunked_dataset_per_rank = dataset_per_rank[i*chunk_length:(i+1)*chunk_length]
            
            chunked_data_per_rank = _get_skt_comparison(builder, chunked_dataset_per_rank, dataset_rng, ignore_not_exists, desc=f'Processing SKT comparison (rank {rank})', silent=silent)
            chunked_data_per_rank = json.loads(json.dumps(chunked_data_per_rank, ensure_ascii=False))
            
            gathered_data = [[] for _ in range(world_size)]
            torch.distributed.all_gather_object(gathered_data, chunked_data_per_rank)
            
            for gd in gathered_data:
                data.update(gd)
                            
            torch.distributed.barrier()
    else:
        data = _get_skt_comparison(builder, dataset, dataset_rng, ignore_not_exists, desc='Processing SKT comparison', silent=silent)
        
    return data

def get_skt_comparison(path, builder, split, silent=False, ignore_not_exists=False):
    """
        Will be deprecated. (use get_skt_comparison_distributed instead)
    """
    
    # logging.info(f'Loading dataset ({path.strip()} split) from Titan...')
    try:
        dataset = datasets.load_dataset("json", data_files=path.strip(), split='train', encoding='utf-8-sig')
    except:
        import json
        dataset = []
        for jsonl_path in ls_jsonl_path(path):
            with open(jsonl_path, 'r', encoding='utf-8-sig') as f:
                dataset.extend([json.loads(line) for line in f])

    data = defaultdict(lambda: defaultdict(list))
    dataset_rng = np.random.RandomState(seed=2)
    for row in tqdm.tqdm(dataset, desc='Processing SKT comparison', disable=silent):
        example = example2prompt(builder, row, rng=dataset_rng)
        if example is None:
            continue
        query_ids = example.input_ids
        prompt = builder.tokenizer.detokenize(query_ids, skip_special_tokens=False)

        try:
            candidates, ranks, margin = example2preference(builder, row, sort=True)
            if margin is None:
                margin = 0
        except KeyError:
            if ignore_not_exists:
                margin = 0
                candidates = ['Dummy1ForOnlineDPO', 'Dummy2ForOnlineDPO']
                ranks = [1, 2]
            else:
                raise

        if "common_output_prefix" in row and row["common_output_prefix"]:
            prompt = prompt + row["common_output_prefix"]

        if "exclude_output_eos" in row and row["exclude_output_eos"]:
            exclude_output_eos = True
        else:
            exclude_output_eos = False

        # Multi-rank 처리
        for i in range(len(candidates)):
            chosen_response = candidates[i]
            if ranks[i] > 1 or ranks[i] != ranks[0]:
                # do not use first rank is not 1st, maybe this is low quality.
                continue
            for j in range(i + 1, len(candidates)):
                if ranks[i] == ranks[j]:
                    continue

                if 'sft_target' not in data[prompt]:
                    data[prompt]['sft_target'] = chosen_response
                m = margin[0][-1] if isinstance(margin, list) else margin
                rejected_response = candidates[j]

                n_responses = len(data[prompt]['responses'])
                data[prompt]['pairs'].append((n_responses, n_responses + 1))
                data[prompt]['responses'].extend([chosen_response, rejected_response])
                data[prompt]['margin'].append(m)
                data[prompt]['exclude_output_eos'].append(exclude_output_eos)

    return data

def get_dataset(name: str, split: str, builder=None, silent: bool = False, cache_dir: str = None, ignore_not_exists=False):
    # data = get_skt_comparison(name, builder, split, silent=silent, ignore_not_exists=ignore_not_exists)
    data = get_skt_comparison_distributed(name, builder, split, silent=silent, ignore_not_exists=ignore_not_exists)

    assert len(data) > 0, (name, split)
    assert len(set({'responses', 'pairs', 'sft_target'}) - set(list(data.values())[0].keys())) == 0, \
        f"Essential keys ('responses', 'pairs', 'sft_target') are missing!: {list(list(data.values())[0].keys())}"

    return data


def get_collate_fn(tokenizer) -> Callable[[List[Dict]], Dict[str, Union[List, torch.Tensor]]]:
    """Returns a collate function for the given tokenizer.
    
       The collate function takes a list of examples (dicts, where values are lists of
         ints [tokens] or strings [the original texts]) and returns a batch of examples,
         PyTorch tensors padded to the maximum length. Strings are passed through."""
    def collate_fn(batch):
        # first, pad everything to the same length
        padded_batch = {}
        for k in batch[0].keys():
            if k.endswith('_input_ids') or k.endswith('_attention_mask') or k.endswith('_labels'):
                if 'prompt' in k:  # adapted from https://stackoverflow.com/questions/73256206
                    to_pad = [torch.LongTensor(ex[k][::-1]) for ex in batch]
                else:
                    to_pad = [torch.LongTensor(ex[k]) for ex in batch]
                if k.endswith('_input_ids'):
                    padding_value = tokenizer.pad_token_id
                elif k.endswith('_labels'):
                    padding_value = -100
                elif k.endswith('_attention_mask'):
                    padding_value = 0
                else:
                    raise ValueError(f"Unexpected key in batch '{k}'")

                padded_batch[k] = pad_sequence(to_pad, batch_first=True, padding_value=padding_value)
                if 'prompt' in k:  # for the prompt, flip back so padding is on left side
                    padded_batch[k] = padded_batch[k].flip(dims=[1])
            elif k == "margin" or k == "packed_ids":
                padded_batch[k] = torch.LongTensor([ex[k] for ex in batch])
            else:
                padded_batch[k] = [ex[k] for ex in batch]

        return padded_batch
    return collate_fn


def tokenize_batch_element(prompt: str, 
                           chosen: str, 
                           rejected: str,
                           margin: float, 
                           truncation_mode: str, 
                           tokenizer, 
                           max_length: int, 
                           max_prompt_length: int,
                           exclude_output_eos: bool = False,
                           ignore_rejected_eos: bool = False,
                           KL: str = None,
                           use_packing: bool = False,
                           ) -> Dict:
    """Tokenize a single batch element.
    
       At this stage, we don't convert to PyTorch tensors yet; we just handle the truncation
         in case the prompt + chosen or prompt + rejected responses is/are too long. First
         we truncate the prompt; if we're still too long, we truncate the chosen/rejected.
       
       We also create the labels for the chosen/rejected responses, which are of length equal to
         the sum of the length of the prompt and the chosen/rejected response, with -100 for the
         prompt tokens.
    """
    
    prompt_tokens = tokenizer(prompt, add_special_tokens=False)
    tokens_dict = {
        "chosen": tokenizer(chosen, add_special_tokens=False),
        "rejected": tokenizer(rejected, add_special_tokens=False),
    }
    if KL is not None:
        tokens_dict['KL'] = tokenizer(KL, add_special_tokens=False)

    for key, _tokens in tokens_dict.items():
        if tokenizer.eos_token_id in _tokens['input_ids']:
            print(f"{key} response contains {tokenizer.eos_token} token: {_tokens['input_ids']}, {tokenizer.decode(_tokens['input_ids'])}")
        assert tokenizer.eos_token_id not in _tokens['input_ids'], f"{key} response contains EOS token"

    if not exclude_output_eos:
        for key, _tokens in tokens_dict.items():
            _tokens['input_ids'].append(tokenizer.eos_token_id)
            _tokens['attention_mask'].append(1)

    if use_packing:
        longer_response_length = sum([len(x['input_ids']) for x in tokens_dict.values()])
    else:
        longer_response_length = max([len(x['input_ids']) for x in tokens_dict.values()])
    

    # if combined sequence is too long, truncate the prompt
    if len(prompt_tokens['input_ids']) + longer_response_length > max_length:
        if truncation_mode == 'keep_start':
            prompt_tokens = {k: v[:max_prompt_length] for k, v in prompt_tokens.items()}
        elif truncation_mode == 'keep_end':
            prompt_tokens = {k: v[-max_prompt_length:] for k, v in prompt_tokens.items()}
        else:
            raise ValueError(f'Unknown truncation mode: {truncation_mode}')

    # if that's still too long, truncate the response
    if len(prompt_tokens['input_ids']) + longer_response_length > max_length:
        # print(f"Truncating response because of length: {len(prompt_tokens['input_ids'])} + {longer_response_length} > {max_length}")
        for key, _tokens in tokens_dict.items():
            tokens_dict[key] = {k: v[:max_length - max_prompt_length] for k, v in _tokens.items()}

    prompt_len = len(prompt_tokens['input_ids'])
    chosen_response_only_len = len(tokens_dict['chosen']['input_ids'])
    rejected_response_only_len = len(tokens_dict['rejected']['input_ids'])
    KL_response_only_len = len(tokens_dict['KL']['input_ids']) if KL else 0

    batch = {
        'prompt': prompt,
        'chosen': prompt + chosen,
        'rejected': prompt + rejected,
        'chosen_response_only': chosen,
        'rejected_response_only': rejected,
        'margin': margin,
        'prompt_len': prompt_len,
        'chosen_response_only_len': chosen_response_only_len,
        'rejected_response_only_len': rejected_response_only_len,
    }

    if KL is not None:
        batch['KL'] = prompt + KL
        batch['KL_response_only'] = KL
        batch['KL_response_only_len'] = KL_response_only_len

    # Create labels
    for key, _tokens in tokens_dict.items():
        tokens_dict[key] = {k: prompt_tokens[k] + _tokens[k] for k in _tokens}
        tokens_dict[key]['labels'] = tokens_dict[key]['input_ids'][:]
        tokens_dict[key]['labels'][:len(prompt_tokens['input_ids'])] = [-100] * len(prompt_tokens['input_ids'])
    
    # Ignore EOS token of rejected sequence
    if not exclude_output_eos and ignore_rejected_eos:
        tokens_dict['rejected']['labels'][-1] = -100
        if 'KL' in tokens_dict:
            tokens_dict['KL']['labels'][-1] = -100
    
    # packing
    if use_packing:
        # input_ids_list = [tokens_dict['chosen']['input_ids'], tokens_dict['rejected']['input_ids']]
        # labels_list = [tokens_dict['chosen']['labels'], tokens_dict['rejected']['labels']]
        # if KL is not None:
        #     input_ids_list.append(tokens_dict['KL']['input_ids'])
        #     labels_list.append(tokens_dict['KL']['labels'])
        
        # len_overlap = len(prompt_tokens['input_ids'])
        # packed_input_ids, packed_ids = packing_utils.make_packed_inputs(input_ids_list, len_overlap)
        # packed_labels, _ = packing_utils.make_packed_inputs(labels_list, len_overlap)

        # batch.update({
        #     'packed_input_ids': packed_input_ids,
        #     'packed_labels': packed_labels,
        #     'packed_ids': packed_ids,
        # })
        raise NotImplementedError
    else:
        for k, toks in tokens_dict.items():
            for type_key, tokens in toks.items():
                if type_key == 'token_type_ids':
                    continue
                batch[f'{k}_{type_key}'] = tokens

    return batch


class DataLoader:
    def __len__(self) -> int:
        raise NotImplementedError

    def step_size(self) -> int:
        raise NotImplementedError

    def __iter__(self) -> Iterable:
        raise NotImplementedError


class Preference:
    def __init__(self, chosen, rejected, truncation_mode, margin=0, exclude_output_eos=False):
        self.chosen = chosen
        self.rejected = rejected
        self.margin = margin
        self.exclude_output_eos = exclude_output_eos
        self.truncation_mode = truncation_mode


class Example:
    def __init__(self):
        self.pair: List[Preference] = []
        self.sft = None
        self.prompt = None

    def __len__(self):
        return len(self.pair)

    def extend(self, prompt, data, truncation_mode):
        if self.prompt is None:
            self.prompt = prompt
        if self.sft is None:
            self.sft = data['sft_target']

        for i, (c_idx, r_idx) in enumerate(data['pairs']):
            chosen, rejected = data['responses'][c_idx], data['responses'][r_idx]
            margin = data['margin'][i] if 'margin' in data else 0
            eos = data['exclude_output_eos'][i] if 'exclude_output_eos' in data else False
            self.pair.append(Preference(chosen, rejected, truncation_mode, margin=margin, exclude_output_eos=eos))


def get_batch_iterator(names: List[str],
                       tokenizer,
                       split: str = 'train',
                       batch_size: int = 1,
                       shuffle: bool = True,
                       model_max_length: int = 512,
                       max_prompt_length: int = 128,
                       n_epochs: Optional[int] = None,
                       n_examples: Optional[int] = None,
                       seed:int = 0,
                       silent: bool = False,
                       cache_dir: Optional[str] = None,
                       builder = None,
                       ignore_rejected_eos=False,
                       dpo_mode: str = 'dpo',
                       ignore_not_exists=False,
                       data_per_prompt=None,
                       use_packing: bool = False,
                       sorted_batch: bool = False,
                       sort_by_prompt: bool = False,
                       lazy_loading: bool = True,
                       **kwargs) -> DataLoader:
    """Get an iterator over batches of data. Stops after n_epochs or n_examples, whichever comes first.

    Args:
        names: Names of datasets to use.
        tokenizer: Tokenizer to use.
        split: Which split to use.
        batch_size: Batch size.
        shuffle: Whether to shuffle the data after each epoch.
        model_max_length: Maximum length of the combined prompt + response.
        max_prompt_length: Maximum length of the prompt.
        sft_mode: Whether to use SFT mode (i.e., return sft_target instead of chosen/rejected). In sft mode, we just return chosen_input_ids, but they contain the sft_target.
        n_epochs: Number of epochs to run for. This or n_examples must be specified.
        n_examples: Number of examples to run for. This or n_epochs must be specified.
        seed: Random seed.
        silent: Whether to silence the progress bar(s).
        cache_dir: Directory to cache the datasets in.
    """
    assert n_epochs is not None or n_examples is not None, "Must specify either n_epochs or n_examples"
    assert data_per_prompt is None or data_per_prompt > 0, f"data_per_prompt must > 0, actual: {data_per_prompt}"

    class BatchIterator(DataLoader):
        """
        Output data format:
        batch = {
            'prompt': prompt,
            'chosen': prompt + chosen,
            'rejected': prompt + rejected,
            'chosen_response_only': chosen,
            'rejected_response_only': rejected,
            'margin': margin,
            'prompt_len': prompt_len,
            'chosen_response_only_len': chosen_response_only_len,
            'rejected_response_only_len': rejected_response_only_len,
        }
        """
        
        def __init__(self):
            if silent:
                datasets.logging.disable_progress_bar()
                datasets.logging.set_verbosity_error()

            flat_data = defaultdict(Example)
            self._length = 0
            self._length_array = None

            with TemporarilySeededRandom(seed if seed is not None else 0):
                self.rng = np.random.RandomState(np.random.randint(0, 2**32))

                for name in names:
                    truncation_mode = 'keep_end' # if name == 'hh' else 'keep_start'
                    for prompt, data in get_dataset(
                            name,
                            split,
                            builder=builder,
                            silent=silent,
                            cache_dir=cache_dir,
                            ignore_not_exists=ignore_not_exists
                    ).items():
                        flat_data[prompt].extend(prompt, data, truncation_mode)
            print(f"Finished loading {len(flat_data)} prompts")
            self.flat_data = list(flat_data.values())
            del flat_data
            self._length = sum([min(len(x), data_per_prompt or len(x)) for x in self.flat_data])
            self.generator = torch.manual_seed(seed if seed is not None else 0)
            
            self.lazy_loading = lazy_loading
            self.data = None
            if not lazy_loading:
                self.data = []
                rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
                world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else -1

                if rank >= 0 and world_size > 0:
                    start_idx = rank * (self._length // world_size + 1)
                    end_idx = start_idx + (self._length // world_size + 1)
                    
                    self.flat_data = self.flat_data[start_idx:end_idx]
                    
                    data_per_rank = []
                    for count, item in tqdm.tqdm(enumerate(self), mininterval=120):
                        data_per_rank.append(item)
                    
                    num_chunks = 16
                    # split data_per_rank into num_chunks and gather
                    gather_data = [[None] * world_size for _ in range(num_chunks)]
                    for i in range(num_chunks):
                        start_idx = i * (len(data_per_rank) // num_chunks + 1)
                        end_idx = min(start_idx + (len(data_per_rank) // num_chunks + 1), len(data_per_rank))
                        if start_idx < len(data_per_rank):
                            data_per_chunk = data_per_rank[start_idx:end_idx]
                        else:
                            data_per_chunk = []
                        torch.distributed.all_gather_object(gather_data[i], data_per_chunk)
                    
                    self.data = []
                    for idx_r in range(world_size):
                        for idx_c in range(num_chunks):
                            self.data.extend(gather_data[idx_c][idx_r])
                else:
                    for count, item in tqdm.tqdm(enumerate(self), mininterval=120):
                        if count >= self._length:
                            break
                        self.data.append(item)
                    

        def __len__(self):
            return self._length
        
        def get_seq_length_array(self):
            assert self.data is not None, f"getting length array is disabled because loading process is not done."
            if self._length_array is None:
                self._length_array = []
                for example in self.data:
                    self._length_array.append(max(
                        example['chosen_input_ids'].shape[-1], 
                        example['rejected_input_ids'].shape[-1]
                    ))
            return self._length_array

        def step_size(self):
            if n_examples is not None:
                n = n_examples // batch_size
                if n_examples % batch_size:
                    n += 1
                return n
            else:
                return int(n_epochs * len(self)) // batch_size

        def sampling_pair(self, list_of_pairs):
            '''

            Args:
                list_of_pairs: list of pair list

            Returns:
                list of sampled pair
            '''
            list_of_pair = []
            for pairs in list_of_pairs:
                idx_list = list(range(len(pairs)))
                if len(idx_list) > 1:
                    self.rng.shuffle(idx_list)
                if data_per_prompt:
                    idx_list = idx_list[:data_per_prompt]

                list_of_pair.extend([pairs[i] for i in idx_list])
            return list_of_pair

        def __getitem__(self, i):
            assert self.data is not None, f"Indexing is disabled because the lazy_loading option is enabled"
            
            return self.data[i]

        def __iter__(self):
            if self.lazy_loading and self.data is not None:
                if n_epochs is None:
                    total_step = self._length
                else:
                    total_step = self._length * n_epochs
                
                for step in range(total_step):
                    yield self.data[step % self._length]
                    
                if not silent:
                    print(f'Finished generating {n_epochs} epochs on {split} split')
            else:
                collate_fn = get_collate_fn(tokenizer)

                epoch_idx = 0
                example_idx = 0
                done = False
                batch = []

                gather_by_prompt = defaultdict(list)
                for idx, example in enumerate(self.flat_data):
                    for pair in example.pair:
                        tokenized_example = tokenize_batch_element(
                            prompt=example.prompt,
                            chosen=pair.chosen,
                            rejected=pair.rejected,
                            margin=pair.margin,
                            truncation_mode=pair.truncation_mode,
                            tokenizer=tokenizer,
                            max_length=model_max_length,
                            max_prompt_length=max_prompt_length,
                            exclude_output_eos=pair.exclude_output_eos,
                            ignore_rejected_eos=ignore_rejected_eos,
                            use_packing=use_packing,
                            KL=self.flat_data[(idx + 1) % len(self.flat_data)].pair[0].chosen if dpo_mode == 'kto' else None
                        )
                        gather_by_prompt[tokenized_example['prompt']].append(tokenized_example)

                while True:
                    if n_epochs is not None and epoch_idx >= n_epochs:
                        if not silent:
                            print(f'Finished generating {n_epochs} epochs on {split} split')
                        break

                    if shuffle and sorted_batch:
                        raise NotImplementedError('Shuffle and sorted_batch cannot be applied together')

                    if shuffle:
                        list_of_pairs = list(gather_by_prompt.values())
                        self.rng.shuffle(list_of_pairs)
                        pair_list = self.sampling_pair(list_of_pairs)

                    if sorted_batch:
                        # Discard remaining samples from previous epochs
                        batch = []

                        if sort_by_prompt:
                            prompt_list = list(gather_by_prompt.keys())
                            data_lengths = [gather_by_prompt[p][0]['prompt_len'] for p in prompt_list]
                            sorted_indices = _get_length_grouped_indices(data_lengths, batch_size, self.generator)
                            pair_list = self.sampling_pair([gather_by_prompt[prompt_list[i]] for i in sorted_indices])
                        else:
                            pair_list = self.sampling_pair(list(gather_by_prompt.values()))
                            data_lengths = []
                            for pair in pair_list:
                                prompt_len = pair['prompt_len']
                                response_lens = [pair['chosen_response_only_len'], pair['rejected_response_only_len']]
                                if 'KL_response_only_len' in pair:
                                    response_lens.append(pair['KL_response_only_len'])
                                if use_packing:
                                    data_lengths.append(prompt_len + sum(response_lens))
                                else:
                                    data_lengths.append(prompt_len + max(response_lens))
                            sorted_indices = _get_length_grouped_indices(data_lengths, batch_size, self.generator)
                            pair_list = [pair_list[i] for i in sorted_indices]
                        if not silent:
                            print(f'Finished sorting {len(pair_list)} pairs')

                    for pair in pair_list:
                        if done:
                            break

                        batch.append(pair)
                        example_idx += 1
                        if len(batch) == batch_size:
                            yield collate_fn(batch)
                            if n_examples is not None and example_idx >= n_examples:
                                if not silent:
                                    print(f'FINISHED {n_examples} EXAMPLES on {split} split')
                                done = True
                            batch = []
                    if done:
                        break

                    epoch_idx += 1
    
    return BatchIterator()


def strings_match_up_to_spaces(str_a: str, str_b: str) -> bool:
    """Returns True if str_a and str_b match up to spaces, False otherwise."""
    for idx in range(min(len(str_a), len(str_b)) - 2):
        if str_a[idx] != str_b[idx]:
            if str_a[idx] != ' ' and str_b[idx] != ' ':
                return False
            else:
                if str_a[idx] == ' ':
                    str_a = str_a[:idx] + str_a[idx + 1:]
                else:
                    str_b = str_b[:idx] + str_b[idx + 1:]

    return True
