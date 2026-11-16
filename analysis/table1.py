import os

import pandas as pd

RANKED = os.path.join("data", "yome_screen", "yome_ranked.csv")
POSES = os.path.join("data", "yome_screen", "yome_all_poses.csv")
GENES = os.path.join("data", "yome_screen", "cytosolic_yome_genes.csv")
N_ROWS = 15


def compute(out=None):
    r = pd.read_csv(RANKED)
    t = r[r["in_table_1"].astype(str) == "True"].sort_values("rank").head(N_ROWS).reset_index(drop=True)
    v = {"yome.n_proteins": len(pd.read_csv(GENES)), "yome.n_ranked": len(r), "yome.n_poses": len(pd.read_csv(POSES)), "table1.n_rows": len(t)}
    for i, row in t.iterrows():
        v["table1.%02d.uniprot" % (i + 1)] = row["uniprot_id"]
        v["table1.%02d.prob" % (i + 1)] = float(row["classifier_probability"])
        v["table1.%02d.ptm" % (i + 1)] = float(row["predicted_TM"])
    if out:
        t = t.assign(rank=range(1, len(t) + 1))
        t[["rank", "uniprot_id", "classifier_probability", "predicted_TM", "ribosomal_contacts", "stem"]].to_csv(os.path.join(out, "table1.csv"), index=False)
    return v
