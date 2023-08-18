import json
import sys
import requests
from transformers import AutoTokenizer

TOKENS_TO_GENERATE = 512  # default
tokenizer = AutoTokenizer.from_pretrained("/t1data/project/tokenizers/bbpe")


def generate_text_interactive(url: str):

    while True:
        prompt = input('\n시작 문구를 입력해주세요 ("quit"을 치면 종료합니다): ').strip()
        if prompt.strip() == "quit":
            sys.exit(0)

        text = speak_to_lm(url, prompt)
        print(f"\nMegatron-LM API 출력:\n{text}")


def generate_text_from_file(url: str, filename: str):
    with open(filename, "r") as f:
        inputs = []
        for line in f.readlines():
            line = line.strip()
            if line:
                inputs.append(line)
            else:
                prompt = "\n".join(inputs)
                inputs = []
                print(f"Context: \n{prompt}")

                text = speak_to_lm(url, prompt)
                print(f"Output: \n{text}\n")


def speak_to_lm(url: str, prompt: str, seed: int = 42):
    input_length = len(tokenizer.tokenize(prompt))
    data = json.dumps(
        {
            "prompts": [prompt],
            "tokens_to_generate": TOKENS_TO_GENERATE,
            "random_seed": seed,
        },
        ensure_ascii=False
    )
    data = data.encode("utf-8")
    response = requests.put(url, data, headers={"Content-Type": "application/json"})
    resp_json = response.json()
    if "bbpe" in tokenizer.name_or_path:
        return tokenizer.decode([tokenizer.vocab[token] for token in resp_json["segments"][0][input_length:]])
    else:  # cbpe
        return ''.join(resp_json["segments"][0][input_length:]).replace('▁', ' ').strip()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please tell the ip address")
        sys.exit(0)

    ip_port = sys.argv[1]
    url = f"http://{ip_port}/api"
    if len(sys.argv) > 2:
        filename = sys.argv[2]
        generate_text_from_file(url, filename)
    else:
        generate_text_interactive(url)
