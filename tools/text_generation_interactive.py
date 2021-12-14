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
import json
import sys
import requests

TOKENS_TO_GENERATE = 64  # default


if __name__ == "__main__":
    ip = sys.argv[1]
    url = f"http://{ip}:5000/api"
    while True:
        prompt = input("Enter prompt (type \"quit\" to quit): ")
        if prompt.strip() == "quit":
            sys.exit(0)

        data = json.dumps({"prompts": [prompt], "tokens_to_generate": TOKENS_TO_GENERATE})
        response = requests.put(url, data, headers={"Content-Type": "application/json"})
        resp_json = response.json()
        print("Megatron-LM: ")
        print(resp_json["text"][0])
