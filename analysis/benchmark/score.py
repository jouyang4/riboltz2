import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VARIANTS = ("exactframe", "nativeframe", "base")


def parse_name(path):
    import scoring_posthoc as sp

    m = sp.FILENAME_RE.match(os.path.basename(path))
    if not m:
        return {}
    gd = m.groupdict()
    return {"batch": int(gd["batch"]), "rank": int(gd["rank"]), "uniprot": gd["uniprot"], "pdb": gd["pdb"].upper(), "suffix": int(gd["suffix"])}


def build_rows(args):
    rows = []
    if args.manifest:
        m = pd.read_csv(args.manifest)
        for r in m.to_dict("records"):
            rows.append(r)
        return rows
    if len(args.pred) != len(args.native):
        raise ValueError("n_pred=%d n_native=%d" % (len(args.pred), len(args.native)))
    for i, (p, n) in enumerate(zip(args.pred, args.native)):
        row = {"filename": os.path.basename(p), "pred_path": p, "ref_path": n}
        row.update(parse_name(p))
        if args.uniprot:
            row["uniprot"] = args.uniprot[i if len(args.uniprot) > 1 else 0]
        if args.pdb:
            row["pdb"] = args.pdb[i if len(args.pdb) > 1 else 0].upper()
        if args.template:
            row["template_path"] = args.template[i if len(args.template) > 1 else 0]
        if args.target_seq:
            row["target_seq"] = args.target_seq[i if len(args.target_seq) > 1 else 0]
        if args.pred_target_chain:
            row["pred_target_chain"] = args.pred_target_chain[i if len(args.pred_target_chain) > 1 else 0]
        rows.append(row)
    return rows


def score_posthoc(rows, variant):
    if variant == "base":
        import scoring_base as mod

        fn = mod.score_one_prediction
    else:
        import scoring_posthoc as mod

        fn = mod.score_one_prediction_exactframe if variant == "exactframe" else mod.score_one_prediction_native_frame
    out = []
    for row in rows:
        r = fn(row)
        r["route"] = "posthoc"
        r["variant"] = variant
        out.append(r)
        print("route=posthoc variant=%s filename=%s tm_score=%s dockq=%s error=%s" % (variant, r.get("filename"), r.get("tm_score"), r.get("dockq"), r.get("error")))
    return out


def score_pipeline(rows, self_template):
    import scoring_pipeline as mod
    import scoring_posthoc as sp

    out = []
    for row in rows:
        seq = row.get("target_seq")
        if not isinstance(seq, str) or not seq:
            seq = sp.fetch_uniprot_sequence(row.get("uniprot", "")) if row.get("uniprot") else None
        tmpl = row.get("template_path")
        if not isinstance(tmpl, str) or not tmpl:
            tmpl = row["pred_path"] if self_template else None
        chain = row.get("pred_target_chain")
        if not isinstance(chain, str) or not chain:
            chain = None
        r = mod.score_prediction(row["pred_path"], row["ref_path"], target_seq=seq, template_path=tmpl, pred_target_chain=chain)
        r["filename"] = row["filename"]
        r["uniprot"] = row.get("uniprot", "")
        r["pdb"] = row.get("pdb", "")
        r["route"] = "pipeline"
        r["variant"] = "self_template" if (self_template and tmpl == row["pred_path"]) else ("template" if tmpl else "native_template_fallback")
        out.append(r)
        print("route=pipeline variant=%s filename=%s tm_score=%s target_rmsd=%s error=%s" % (r["variant"], r["filename"], r.get("tm_score"), r.get("target_rmsd"), r.get("error")))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", default=[])
    ap.add_argument("--native", nargs="+", default=[])
    ap.add_argument("--manifest")
    ap.add_argument("--uniprot", nargs="+")
    ap.add_argument("--pdb", nargs="+")
    ap.add_argument("--template", nargs="+")
    ap.add_argument("--target-seq", nargs="+")
    ap.add_argument("--pred-target-chain", nargs="+")
    ap.add_argument("--route", choices=("posthoc", "pipeline", "both"), default="both")
    ap.add_argument("--variant", choices=VARIANTS, default="exactframe")
    ap.add_argument("--self-template", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = build_rows(args)
    res = []
    if args.route in ("posthoc", "both"):
        res += score_posthoc(rows, args.variant)
    if args.route in ("pipeline", "both"):
        res += score_pipeline(rows, args.self_template)
    df = pd.DataFrame(res)
    front = [c for c in ("filename", "uniprot", "pdb", "route", "variant") if c in df.columns]
    df = df[front + [c for c in df.columns if c not in front]]
    d = os.path.dirname(args.out)
    if d:
        os.makedirs(d, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("rows=%d out=%s" % (len(df), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
