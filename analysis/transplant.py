import argparse
import csv
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from riboltz2.transplant import transplant

INDEX = os.path.join(ROOT, "structures", "index.csv")
KEYS = ("context_atoms", "context_exact_frac", "context_rmsd", "context_paired_frac", "binder_atoms", "n_atoms", "n_chains", "bytes", "sha256")


def template(code, cache):
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, code + ".cif")
    if not os.path.exists(p):
        urllib.request.urlretrieve("https://files.rcsb.org/download/%s.cif" % code, p)
    return p


def job(a):
    row, cache = a
    return transplant(os.path.join(ROOT, row["prediction_path"]), template(row["context_template_pdb"], cache), row["prediction_binder_chain"], os.path.join(ROOT, row["path"]), out_chain=row["binder_chain"], exclude=[c for c in row["exclude_chains"].split(";") if c], binder_uniprot=row["binder_uniprot"] or None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "reproduced", "cache"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--case")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(INDEX, encoding="utf-8")))
    todo = [r for r in rows if r["prediction_path"] and (a.case is None or r["case"] == a.case)]
    for c in sorted({r["context_template_pdb"] for r in todo}):
        template(c, a.cache)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, [(r, a.cache) for r in todo]))
    for r, m in zip(todo, res):
        if m["chain"] != r["binder_chain"]:
            raise SystemExit("error=chain_renamed path=%s chain=%s" % (r["path"], m["chain"]))
        r.update({k: str(m[k]) for k in KEYS})
        print("path=%s context_rmsd=%s context_exact_frac=%s" % (r["path"], m["context_rmsd"], m["context_exact_frac"]))
    with open(INDEX, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
