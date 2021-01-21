import argparse
import os
import json
from os import listdir
from os.path import isfile, join
from itertools import repeat
from multiprocessing import Pool


parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, required=True,
                    help='Path to input TEXT')

parser.add_argument('--output', type=str, required=True,
                    help='Path to output jsonl(Megatron-LM)')

parser.add_argument('--n-worker', type=int, default=1,
                    help='workers for MP')


args = parser.parse_args()


def chunks_to_jsonl(input, output_path, start=0):
    with open(input, 'rt') as f:
        src = '.'.join(os.path.split(input)[-1].split('.')[:-1])
        document = []
        jsonl = []
        all_lines = f.readlines()
        for l in all_lines:
            if l == '\n':
                to_dic = {
                    'src': src,
                    'text': "".join(document),
                    'typ': "Kor",
                    'id': start,
                    'title': document[0]
                }
                to_dic = json.dumps(to_dic)
                start += 1
                jsonl.append(to_dic)
                document = []
            else:
                document.append(l)
        if len(document) > 0:
            to_dic = {
                'src': src,
                'text': "".join(document),
                'typ': "Kor",
                'id': start,
                'title': document[0]
            }
            to_dic = json.dumps(to_dic)
            jsonl.append(to_dic)
        print(len(jsonl))
        with open(os.path.join(output_path, src + '.json'), 'wt', encoding='utf-8') as fw:
            for js in jsonl:
                fw.write(js + os.linesep)


if __name__ == '__main__':

    onlyfiles = [os.path.join(args.input, f) for f in listdir(
        args.input) if isfile(join(args.input, f))]

    with Pool(args.n_worker) as p:
        p.starmap(chunks_to_jsonl, zip(onlyfiles, repeat(args.output)))
