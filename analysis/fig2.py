import csv
import glob
import json
import os
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

WT = os.path.join("structures", "hel2", "wt", "prediction")
LPXG = os.path.join("structures", "hel2", "lpxg", "prediction")
CORE = os.path.join("data", "hel2", "anchor_core_definition.json")
PROJECTION = os.path.join("data", "hel2", "hel2_core_projection_scores.tsv")
FIG2G = os.path.join("data", "hel2", "fig2g_counts.csv")
ORTHOLOGS = os.path.join("data", "hel2_orthologs", "c_terminal_motifs_per_species.csv")
BINDER = "Hel2"
COPIES = ("R1", "R2")
CUTOFFS = (3.0, 4.0, 5.0)
MOTIFS = {"LPSL": (459, 462), "LPTL": (498, 501), "LPQL": (573, 576)}
BLADES = ((7, 51), (52, 95), (96, 140), (141, 185), (186, 230), (231, 274), (275, 319))
ASC1_OFFSET = 6


def models(d):
    return [gemmi.read_structure(f)[0] for f in sorted(glob.glob(os.path.join(d, "*.cif")))]


def heavy(chain, lo=None, hi=None, keep=None):
    xyz, res = [], []
    for r in chain:
        n = r.seqid.num
        if (lo is not None and not lo <= n <= hi) or (keep is not None and n not in keep):
            continue
        for a in r:
            if a.element.name not in ("H", "D"):
                xyz.append(a.pos.tolist())
                res.append(n)
    return np.array(xyz, dtype=float).reshape(-1, 3), np.array(res)


def interface(m, cutoff):
    hx, hr = heavy(m[BINDER])
    out = set()
    for c in COPIES:
        d, _ = cKDTree(heavy(m[c])[0]).query(hx, k=1)
        out |= set(hr[d <= cutoff].tolist())
    return out


def conserved(ms, cutoff):
    return sorted(set.intersection(*[interface(m, cutoff) for m in ms]))


def substitutions(a, b):
    sa = {r.seqid.num: gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in a[BINDER]}
    sb = {r.seqid.num: gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in b[BINDER]}
    return ";".join("%s%d%s" % (sa[i], i, sb[i]) for i in sorted(sa) if sa[i] != sb.get(i, sa[i]))


def core_projection(ms, core):
    count = {}
    for m in ms:
        t = cKDTree(heavy(m[BINDER], keep=set(core))[0])
        for c in COPIES:
            rx, rr = heavy(m[c])
            near = set(rr[t.query(rx, k=1)[0] <= 5.0].tolist())
            for r in m[c]:
                count[(c, r.seqid.num)] = count.get((c, r.seqid.num), 0) + int(r.seqid.num in near)
    return count


def blade_counts(ms):
    out = {k: [0] * len(BLADES) for k in MOTIFS}
    for m in ms:
        for c in COPIES:
            rx, rr = heavy(m[c])
            t = cKDTree(rx)
            for name, (lo, hi) in MOTIFS.items():
                mx, _ = heavy(m[BINDER], lo, hi)
                hits = [j for p in t.query_ball_point(mx, 5.0) for j in p]
                if not hits:
                    continue
                per = [int(sum(1 for j in hits if a <= rr[j] + ASC1_OFFSET <= b)) for a, b in BLADES]
                out[name][int(np.argmax(per))] += 1
    return out


def compute(out=None):
    wt, mu = models(WT), models(LPXG)
    v = {"hel2.n_seeds.wt": len(wt), "hel2.n_seeds.lpxg": len(mu), "hel2.lpxg.substitutions": sorted({substitutions(wt[0], m) for m in mu})}
    core = {}
    for cut in CUTOFFS:
        core[cut] = conserved(wt, cut)
        v["fig2g.wt.n_residues_all_seeds.%dA" % cut] = len(core[cut])
    v["fig2b.core_equals_definition"] = core[5.0] == json.load(open(CORE))["core"]
    proj = core_projection(wt, core[5.0])
    table = list(csv.DictReader(open(PROJECTION), delimiter="\t"))
    v["fig2b.n_rows"] = len(table)
    v["fig2b.n_rows_equal_table"] = sum(1 for r in table if proj.get((r["copy"], int(r["resid"]))) == int(r["wt_coreproj"]))
    v["fig2b.max_seeds"] = max(proj.values())
    for name, counts in blade_counts(wt).items():
        v["fig2c.blade_counts.%s" % name] = counts
    o = pd.read_csv(ORTHOLOGS)
    for k in ("fungi", "metazoa"):
        g = o[o["kingdom"] == k]
        v["figS2.%s.n" % k] = len(g)
        v["figS2.%s.frac_strand" % k] = float(g["strand"].mean())
        v["figS2.%s.frac_fpxl" % k] = float(g["fpxl"].mean())
    g = pd.read_csv(FIG2G)
    for cut, w in zip(CUTOFFS, g["wt"]):
        v["fig2g.table.wt.%dA" % cut] = int(w)
    if out:
        import fig2g_bar

        cols = lambda p: (g[p].to_numpy(float), g[p + "_ci_low"].to_numpy(float), g[p + "_ci_high"].to_numpy(float))
        fig2g_bar.make_bar_figure(Path(out), "fig2g", data={"wt": cols("wt"), "mut": cols("mutant")})
        pd.DataFrame([{"copy": c, "resid": r, "resid_Asc1": r + ASC1_OFFSET, "wt_coreproj": n} for (c, r), n in sorted(proj.items())]).to_csv(os.path.join(out, "fig2b_core_projection.csv"), index=False)
    return v
