import json
import sys


def add_parser(sub):
    p = sub.add_parser("presets")
    p.add_argument("--show", default=None)
    return p


def main(args):
    from riboltz2.jobs import TARGET_PRESETS, preset_ids
    if args.show is None:
        print(json.dumps(preset_ids()))
        return 0
    if args.show not in TARGET_PRESETS:
        sys.stderr.write("unknown_preset=%s\n" % args.show)
        return 2
    print(json.dumps(TARGET_PRESETS[args.show], indent=1))
    return 0
