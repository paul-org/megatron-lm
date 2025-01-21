import json
import os

from megatron.training.utils import print_rank_0


def save_settings(args):
    config_path = args.skt_config_path
    if not config_path:
        return

    print_rank_0(f" > save settings to: {config_path}")
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, "w") as f:
        json.dump({key: str(getattr(args, key)) for key in vars(args)}, f, ensure_ascii=False, indent=2)
