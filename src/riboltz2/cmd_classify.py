import os
import sys

DEFAULT_MODELS = (
    "models/structural_classifier_v5/structural_classifier_v4_2.joblib",
    "models/structural_classifier_v5/structural_classifier_v5.joblib",
)
PASSTHROUGH = ("stem", "uniprot_id", "target_chain", "chain_identity", "error", "rosetta_error")
BURIAL = ("n_target_atoms", "n_clash_atoms", "frac_clashing", "n_total_clashes", "contact_chains",
          "contact_genes", "contact_uniprots", "contact_descriptions", "n_contact_chains", "contact_details")


def add_parser(sub):
    p = sub.add_parser("classify")
    p.add_argument("--features", required=True)
    p.add_argument("--model", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--severe-fraction", type=float, default=0.15)
    return p


def load_bundle(path):
    import joblib
    bundle = joblib.load(path)
    kind = "regressor" if bundle.get("task") == "regression" or not hasattr(bundle["model"], "predict_proba") else "classifier"
    return bundle, kind


def feature_matrix(df, feature_cols, prefix=""):
    import numpy as np
    cols = [prefix + c for c in feature_cols]
    missing = [c for c in cols if c not in df.columns]
    X = np.full((len(df), len(cols)), np.nan)
    for j, c in enumerate(cols):
        if c in df.columns:
            X[:, j] = df[c].astype(float).values
    nan_mask = np.isnan(X)
    X[nan_mask] = 0.0
    return X, nan_mask.sum(axis=1).astype(int), missing


def predict(bundle, kind, X):
    model = bundle["model"]
    if kind == "classifier":
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def rosetta_missing(df, feature_cols, prefix=""):
    ros = [prefix + c for c in feature_cols if c.startswith("rosetta_")]
    present = [c for c in ros if c in df.columns]
    if len(present) < len(ros):
        return True
    ok = df["error"].isna() if "error" in df.columns else df[present[0]].notna() | True
    if "rosetta_requested" in df.columns and not df["rosetta_requested"].astype(str).str.lower().isin(["true", "1"]).any():
        return True
    return bool(df.loc[ok, present].isna().all().all())


def score_frame(df, bundles, threshold=0.5, severe_fraction=0.15, prefix=""):
    import numpy as np
    import pandas as pd
    out = pd.DataFrame({c: df[c].values for c in PASSTHROUGH if c in df.columns})
    failed = df["error"].notna().values if "error" in df.columns else np.zeros(len(df), bool)
    has_burial = "frac_clashing" in df.columns
    if has_burial:
        frac = df["frac_clashing"].astype(float).values
        interior = np.where(np.isnan(frac), False, frac >= severe_fraction)
        out["is_interior"] = interior
    for bundle, kind in bundles:
        tag = str(bundle.get("version", "model"))
        X, n_imputed, _ = feature_matrix(df, bundle["feature_cols"], prefix)
        score = predict(bundle, kind, X).astype(float)
        score[failed] = np.nan
        raw = np.where(failed, -1, (score >= threshold).astype(int))
        call = raw.copy()
        override = np.zeros(len(df), bool)
        if has_burial:
            override = (raw == 1) & interior
            call[override] = 0
        out["n_features_imputed"] = np.where(failed, -1, n_imputed)
        out[tag + "_kind"] = kind
        out[tag + "_score"] = score
        out[tag + "_call_raw"] = raw
        out[tag + "_interior_override"] = override
        out[tag + "_call"] = call
    for c in BURIAL:
        if c in df.columns:
            out[c] = df[c].values
    out["interior_check"] = "RUN" if has_burial else "NOT_RUN"
    return out


def main(args):
    import pandas as pd
    df = pd.read_csv(args.features)
    bundles = []
    for path in args.model:
        bundle, kind = load_bundle(path)
        if rosetta_missing(df, bundle["feature_cols"]):
            sys.stdout.write("error=rosetta_features_missing model=%s features=%s trained_variant=none\n" % (path, args.features))
            return 2
        bundles.append((bundle, kind))
        print("stage=classify model=%s version=%s kind=%s n_features=%d" % (
            path, bundle.get("version"), kind, len(bundle["feature_cols"])), flush=True)
    out = score_frame(df, bundles, threshold=args.threshold, severe_fraction=args.severe_fraction)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    for bundle, kind in bundles:
        tag = str(bundle.get("version", "model"))
        print("stage=classify_done version=%s rows=%d call_raw_pos=%d interior_override=%d call_pos=%d failed=%d threshold=%s" % (
            tag, len(out), int((out[tag + "_call_raw"] == 1).sum()), int(out[tag + "_interior_override"].sum()),
            int((out[tag + "_call"] == 1).sum()), int((out[tag + "_call_raw"] == -1).sum()), args.threshold), flush=True)
    print("stage=classify_written out=%s interior_check=%s" % (args.out, out["interior_check"].iloc[0] if len(out) else "NOT_RUN"), flush=True)
    return 0
