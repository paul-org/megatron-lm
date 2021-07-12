import argparse
import copy

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--pipeline-model-paths', nargs='*', required=True,
                    help='model path(pipe paralleled model:'
                       'model paths form: model1-path model2-path ...'
                    )
parser.add_argument('--pipeline-model-parallel-size', type=int, default=2,
                       help='Degree of pipeline model parallelism.')
parser.add_argument('--num-layers', type=int, default=None,
                       help='Number of transformer layers.')
parser.add_argument('--output_model_path', type=str, required=True,
                    help='Path to output model path')

args = parser.parse_args()


def layers_replace(ln, pipelined_idx, num_pp, num_layer):
    """
    layer numbers are replace with new layer numbers taken into account for a pipelined index
    layer numbers -> 'pipelined_idx * (num_layer / num_pp) + (num_layer / num_pp)'

    ex) num_layer:24, num_pp:2, pipelined_idx:1
    eventually, layer numbers are replaced like a mapping table below

    Mapping table
    ---------------------------
    'layers.0.' -> 'layers.12.',
    'layers.1.' -> 'layers.13.',
    'layers.2.' -> 'layers.14.',
    'layers.3.' -> 'layers.15.',
    'layers.4.' -> 'layers.16.',
    'layers.5.' -> 'layers.17.',
    'layers.6.' -> 'layers.18.',
    'layers.7.' -> 'layers.19.',
    'layers.8.' -> 'layers.20.',
    'layers.9.' -> 'layers.21.',
    'layers.10.' -> 'layers.22.',
    'layers.11.' -> 'layers.23.'
    ----------------------------
    """

    assert num_layer % num_pp == 0, 'current layers cannot be pipelined: num. of layer:{num_layer}, num. of pp:{num_pp}'

    num_piped_layer= (num_layer // num_pp)
    for idx in range(num_piped_layer):
        layer_nm = f'layers.{idx}.'
        replace_layer_nm = f'layers.{(pipelined_idx * num_piped_layer) + idx}.'
        ln = ln.replace(layer_nm, replace_layer_nm)

    return ln


if __name__ == '__main__':
    """
    This script for merge pipelined checkpoints into one.
    """

    num_layer = args.num_layers
    num_pp = args.pipeline_model_parallel_size
    pipelined_model_paths = args.pipeline_model_paths

    assert isinstance(pipelined_model_paths, list) and len(pipelined_model_paths) == int(num_pp), 'pp_model_paths are invalid. They should be equal to a pipeline_model_parallel_size'

    for model_idx, model_path in enumerate(pipelined_model_paths):
        pipelined_model = torch.load(model_path, map_location='cpu')
        #print(f'>loaded the {model_idx}-th pipelined model')

        if 'encoder' in pipelined_model['model']['language_model'].keys():
            encoder_name = 'encoder'
        elif 'transformer' in pipelined_model['model']['language_model'].keys():
            encoder_name = 'transformer'
        else:
            raise NotImplementedError

        if model_idx == 0:
            combined = copy.deepcopy(pipelined_model)
            combined['args'].pipeline_model_parallel_size = 1
        else:
            for k, v in pipelined_model['model']['language_model'][encoder_name].items():
                to_layer = layers_replace(k, model_idx, num_pp, num_layer)
                combined['model']['language_model'][encoder_name].update({
                    to_layer: v})
                print(f'adding from {k} to {to_layer}')
            torch.save(combined, args.output_model_path)
