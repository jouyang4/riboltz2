import argparse
import importlib
import sys

COMMANDS = ("run", "predict", "jobs", "presets", "anchors", "features", "classify", "sites")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="riboltz2")
    sub = ap.add_subparsers(dest="command", required=True)
    mods = {}
    for name in COMMANDS:
        try:
            mods[name] = importlib.import_module("riboltz2.cmd_" + name)
        except ModuleNotFoundError as e:
            if e.name != "riboltz2.cmd_" + name:
                mods[name] = e
            continue
        mods[name].add_parser(sub)
    for name, m in mods.items():
        if isinstance(m, Exception):
            p = sub.add_parser(name)
            p.set_defaults(_missing=m.name)
    args = ap.parse_args(argv)
    if getattr(args, "_missing", None):
        sys.stderr.write("missing_dependency=%s command=%s\n" % (args._missing, args.command))
        return 3
    return int(mods[args.command].main(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
