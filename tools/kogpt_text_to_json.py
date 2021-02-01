import argparse
import json
import os
import sys
from os import listdir
from os.path import isdir, isfile, join
from itertools import repeat
from multiprocessing import Pool


parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, required=True,
                    help='Path to input TEXT. MUST be a directory')

parser.add_argument('--output', type=str, required=True,
                    help='Path to output jsonl (Megatron-LM)')

parser.add_argument('--n-worker', type=int, default=1,
                    help='workers for MP')


args = parser.parse_args()


def to_jsonl(src, text, id, title):
    to_dict = {
        'src': src,
        'text': text,
        'typ': "Kor",
        'id': id,
        'title': title
    }
    return json.dumps(to_dict, ensure_ascii=False)


def chunks_to_jsonl(input, output_path, start=0):
    with open(input, 'rt') as f:
        src = '.'.join(os.path.split(input)[-1].split('.')[:-1])
        document = []
        jsonl = []
        for line in f:
            if line == '\n':
                to_json = to_jsonl(src, "".join(document), start,
                                   document[0])
                start += 1
                jsonl.append(to_json)
                document = []
            else:
                document.append(line)
        if len(document) > 0:
            to_json = to_jsonl(src, "".join(document), start,
                               document[0])
            jsonl.append(to_json)
        with open(os.path.join(output_path, src + '.json'), 'wt', encoding='utf-8') as fw:
            for js in jsonl:
                fw.write(js + os.linesep)


if __name__ == '__main__':
    if not isdir(args.input):
        print(f'input {args.input} is not a directory')
        sys.exit(-1)

    onlyfiles = [os.path.join(args.input, f) for f in listdir(
        args.input) if isfile(join(args.input, f))]

    with Pool(args.n_worker) as p:
        p.starmap(chunks_to_jsonl, zip(onlyfiles, repeat(args.output)))
