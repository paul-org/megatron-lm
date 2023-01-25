import json
import sys
import requests

TOKENS_TO_GENERATE = 64  # default


def generate_text_interactive(url: str):

    while True:
        prompt = input('\n시작 문구를 입력해주세요 ("quit"을 치면 종료합니다): ').strip()
        if prompt.strip() == "quit":
            sys.exit(0)

        resp_json = speak_to_lm(url, prompt)
        print("입력을 포함한 출력: ")
        print(resp_json["text"][0])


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

                resp_json = speak_to_lm(url, prompt)
                print("Output: \n{}\n".format(resp_json["text"][0]), flush=True)


def speak_to_lm(url, prompt, seed=42):
    data = json.dumps(
        {
            "prompts": [prompt],
            "tokens_to_generate": TOKENS_TO_GENERATE,
            "random_seed": seed,
        }
    )
    response = requests.put(url, data, headers={"Content-Type": "application/json"})
    resp_json = response.json()
    return resp_json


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
