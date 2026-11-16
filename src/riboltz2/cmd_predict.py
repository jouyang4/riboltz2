import importlib.util
import sys


def add_parser(sub):
    p = sub.add_parser("predict")
    p.add_argument("--jobs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run-id", action="append", default=None, dest="run_ids")
    p.add_argument("--cache", default=None)
    p.add_argument("--structures-dir", default=None)
    p.add_argument("--msa-server-url", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(args):
    if not args.dry_run:
        for name in ("torch", "boltz"):
            if importlib.util.find_spec(name) is None:
                sys.stderr.write("missing_dependency=%s command=predict\n" % name)
                return 3
    from riboltz2.predict import run_jobs
    return run_jobs(args.jobs, args.out, run_ids=args.run_ids, cache=args.cache, structures_dir=args.structures_dir, msa_server_url=args.msa_server_url, resume=args.resume, dry_run=args.dry_run)
