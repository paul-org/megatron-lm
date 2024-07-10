import json
import os

from megatron.training.utils import print_rank_0


def save_settings(args):
    settings_path = args.save_settings_path
    if not settings_path:
        return

    print_rank_0(f" > save settings to: {settings_path}")
    os.makedirs(os.path.dirname(settings_path), exist_ok=True)
    with open(settings_path, "w") as f:
        json.dump({key: str(getattr(args, key)) for key in vars(args)}, f, indent=2)
