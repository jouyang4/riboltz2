import sys

from riboltz2 import anchors


def add_parser(sub):
    p = sub.add_parser("anchors")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pdb")
    g.add_argument("--cif")
    p.add_argument("--query")
    p.add_argument("--all-types", action="store_true")
    p.add_argument("--structures-dir", default="structures_cache")
    p.add_argument("--out")
    return p


def main(args):
    path = args.cif or anchors.fetch_cif(args.pdb, args.structures_dir)
    rows = anchors.list_chains(path)
    if args.query:
        try:
            rows = anchors.resolve(args.query, rows, protein_only=not args.all_types)
        except ValueError as e:
            sys.stderr.write("%s\n" % e)
            return 2
        if not rows:
            sys.stderr.write("no_match=%s\n" % args.query)
            return 2
    elif not args.all_types:
        rows = [r for r in rows if r["type"].startswith("polypeptide")]
    text = anchors.to_tsv(rows)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
    else:
        sys.stdout.write(text)
    return 0
