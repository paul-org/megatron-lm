import argparse
import copy

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--first_model_path', type=str, required=True,
                    help='model path(pipe paralleled model)')

parser.add_argument('--second_model_path', type=str, required=True,
                    help='model path(pipe paralleled model)')

parser.add_argument('--output_model_path', type=str, required=True,
                    help='Path to output model path')


args = parser.parse_args()


def layers_replace(ln):
    to_replace = {'layers.0.': 'layers.12.',
                  'layers.1.': 'layers.13.',
                  'layers.2.': 'layers.14.',
                  'layers.3.': 'layers.15.',
                  'layers.4.': 'layers.16.',
                  'layers.5.': 'layers.17.',
                  'layers.6.': 'layers.18.',
                  'layers.7.': 'layers.19.',
                  'layers.8.': 'layers.20.',
                  'layers.9.': 'layers.21.',
                  'layers.10.': 'layers.22.',
                  'layers.11.': 'layers.23.'
                  }
    for k, v in to_replace.items():
        ln = ln.replace(k, v)
    return ln


if __name__ == '__main__':
    """
    이 스크립트는 24개 레이어를 가진 1B 두개의 pipe 병렬화된 체크포인트를 병합하는 스크립트임
    테스트가 완료된 뒤 기능 확장 필요.
    """
    first = torch.load(args.first_model_path, map_location='cpu')
    second = torch.load(args.second_model_path, map_location='cpu')
    combined = copy.deepcopy(first)
    combined['args'].pipeline_model_parallel_size = 1

    for k, v in second['model']['language_model']['encoder'].items():
        to_layer = layers_replace(k)
        combined['model']['language_model']['encoder'].update({
            to_layer: v})
        print(f'adding from {k} to {to_layer}')
    torch.save(combined, args.output_model_path)