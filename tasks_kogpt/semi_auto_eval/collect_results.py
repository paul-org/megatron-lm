import argparse
import json


def define_argparser():
    p = argparse.ArgumentParser()

    p.add_argument("--input_fn", required=True)
    p.add_argument("--output_fn", required=True)
    p.add_argument("--category", required=True)

    config = p.parse_args()

    return config


def read_json(fn):
    with open(fn, "r") as f:
        js = json.load(f)

    return js


def append(fn, new_js, category):
    try:
        with open(fn, "r") as f:
            js = json.load(f)
    except FileNotFoundError:
        js = {}

    js[category] = new_js[category]

    with open(fn, "w", encoding="utf-8") as f:
        f.write(json.dumps(js, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    config = define_argparser()
    js = read_json(config.input_fn)
    append(config.output_fn, js, config.category)
