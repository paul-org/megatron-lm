import json


def load_args_from_file(args):
    if not args.load_settings_path:
        return

    settings_path = args.load_settings_path
    try:
        print(f"Loading existing settings file at {settings_path}")
        with open(settings_path) as f:
            for key, value in json.load(f).items():
                if value not in [None, "none", "None"]:
                    setattr(args, key, value)
    except FileNotFoundError:
        print(f"No settings file at {settings_path}")
