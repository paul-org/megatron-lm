import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import sys

def initialize_token(tokenizer_new, tokenizer_old, model_old, model_new, new_token_id):
    """
    새로운 토큰의 가중치를 초기화하는 함수
    """
    if new_token_id in tokenizer_new.all_special_ids:
        return
    new_token = tokenizer_new.decode(new_token_id)
    subwords = tokenizer_old.tokenize(new_token)
    subword_ids = tokenizer_old.convert_tokens_to_ids(subwords)
    
    with torch.no_grad():
        subword_embeddings = model_old.get_input_embeddings().weight[subword_ids]
        avg_embedding = torch.mean(subword_embeddings, dim=0)
        model_new.get_input_embeddings().weight[new_token_id] = avg_embedding

        subword_embeddings = model_old.lm_head.weight[subword_ids]
        avg_embedding = torch.mean(subword_embeddings, dim=0)
        model_new.lm_head.weight[new_token_id] = avg_embedding

def extend_model(base_model_name, tokenizer_old, tokenizer_new, save_path=None):
    """
    토크나이저를 확장하고 새로운 토큰의 가중치를 초기화하는 함수
    
    Args:
        base_model_name (str): 기본 모델 이름 또는 경로
        save_path (str, optional): 저장할 경로
    """
    model_old = AutoModelForCausalLM.from_pretrained(base_model_name)
    model_new = AutoModelForCausalLM.from_pretrained(base_model_name)
    
    # 모델의 임베딩 레이어 리사이즈
    model_new.resize_token_embeddings(tokenizer_new.vocab_size)
    
    # 병렬 처리로 새로운 토큰 초기화
    new_token_ids = range(tokenizer_new.vocab_size)
    with ThreadPoolExecutor(max_workers=64) as executor:
        ret = list(tqdm(executor.map(
            lambda token_id: initialize_token(tokenizer_new, tokenizer_old, model_old, model_new, token_id),
            new_token_ids
        ), total=len(new_token_ids)))
        
    model_new.config.bos_token_id = tokenizer_new.bos_token_id
    model_new.config.eos_token_id = tokenizer_new.eos_token_id
    model_new.generation_config.bos_token_id = tokenizer_new.bos_token_id
    model_new.generation_config.eos_token_id = tokenizer_new.eos_token_id
    
    if save_path:
        tokenizer_new.save_pretrained(f'{save_path}')
        model_new.save_pretrained(f'{save_path}')
    
    return tokenizer_new, model_new


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python init_pararell.py <base_model_name> <new_tokenizer_path> <save_path>")
        sys.exit(1)

    base_model_name = sys.argv[1]
    target_tokenizer_path = sys.argv[2]
    save_path = sys.argv[3]

    tokenizer_old = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer_new = AutoTokenizer.from_pretrained(target_tokenizer_path)
    tokenizer_new, model_new = extend_model(base_model_name, tokenizer_old, tokenizer_new, save_path)