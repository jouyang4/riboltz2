import glob
import os
import sys
import tempfile


def add_parser(sub):
    p = sub.add_parser("features")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pred", nargs="+")
    g.add_argument("--pred-dir")
    b = p.add_mutually_exclusive_group()
    b.add_argument("--binder-chain")
    b.add_argument("--binder-uniprot")
    b.add_argument("--binder-uniprot-field", type=int)
    p.add_argument("--binder-fasta")
    p.add_argument("--ribosome-cif")
    p.add_argument("--chain-table", choices=("auto", "asrun_7K00", "cif"), default="auto")
    p.add_argument("--contact-genes", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--no-rosetta", action="store_true")
    p.add_argument("--rosetta-seed", type=int, default=42)
    return p


def binder_id(args, F, path):
    if args.binder_chain:
        return None
    if args.binder_uniprot:
        return args.binder_uniprot
    if args.binder_uniprot_field is not None:
        return os.path.splitext(os.path.basename(path))[0].split("_")[args.binder_uniprot_field]
    return next(iter(F.UNIPROT_CACHE))


def main(args):
    import pandas as pd
    from riboltz2 import features as F

    files = sorted(args.pred) if args.pred else sorted(glob.glob(os.path.join(args.pred_dir, "*.cif")))
    if not files:
        sys.stdout.write("error=no_cif_files\n")
        return 2
    if not (args.binder_chain or args.binder_uniprot or args.binder_uniprot_field is not None or args.binder_fasta):
        sys.stdout.write("error=missing_binder_argument\n")
        return 2
    n_seq = F.load_binder_fasta(args.binder_fasta) if args.binder_fasta else 0
    if not args.binder_chain:
        need = sorted({binder_id(args, F, f) for f in files} - set(F.UNIPROT_CACHE))
        if need:
            F.init_requests()
    if not args.no_rosetta:
        try:
            F.init_rosetta(args.rosetta_seed)
        except ModuleNotFoundError as e:
            sys.stdout.write("error=missing_dependency module=%s flag=--no-rosetta\n" % e.name)
            return 3
    n_ref = F.load_reference(args.ribosome_cif, args.chain_table) if args.ribosome_cif else 0
    n_genes = 0
    if args.ribosome_cif and args.contact_genes:
        F.init_requests()
        n_genes = F.load_gene_names()
    print("stage=features n_files=%d rosetta=%d rosetta_seed=%s binder_sequences=%d reference_atoms=%d chain_table=%s contact_genes=%d" % (
        len(files), int(F.USE_ROSETTA), args.rosetta_seed if F.USE_ROSETTA else "none", n_seq, n_ref,
        F.CHAIN_TABLE_SOURCE, n_genes), flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, f in enumerate(files):
            row = F.featurize(f, binder_id(args, F, f), tmpdir, target_chain=args.binder_chain)
            rows.append(row)
            print("stage=features i=%d n=%d stem=%s target_chain=%s error=%s rosetta_error=%s seconds=%.2f" % (
                i + 1, len(files), row["stem"], row.get("target_chain"), row.get("error"),
                row.get("rosetta_error"), row["extraction_time_s"]), flush=True)
    df = pd.DataFrame(rows)
    cols = [c for c in F.OUTPUT_COLS if c in df.columns] + [c for c in df.columns if c not in F.OUTPUT_COLS]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    df[cols].to_csv(args.out, index=False)
    n_err = int(df["error"].notna().sum()) if "error" in df.columns else 0
    print("stage=features_done out=%s rows=%d errors=%d" % (args.out, len(df), n_err), flush=True)
    return 0
