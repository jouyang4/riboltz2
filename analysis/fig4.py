import csv
import glob
import os

import gemmi
import numpy as np
from scipy.spatial import cKDTree

FIG = os.path.join("structures", "eif2a", "eif2a_7r4x_6zmw.pdb")
POSES = os.path.join("structures", "eif2a", "*", "prediction", "seed_*.cif")
REF_US3 = "D"
MRNA = "7"
MIMIC = (448, 502)
CUTOFF = 4.0


def ca(chain):
    return {r.seqid.num: (r.name, np.array(r.find_atom("CA", "*").pos.tolist())) for r in chain if r.find_atom("CA", "*")}


def kabsch(A, B):
    a, b = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - a).T @ (B - b))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, b - R @ a


def channel(E, P1, ref, tree, mres):
    p1 = ca(P1)
    off = max(range(-20, 21), key=lambda o: sum(1 for k, (n, _) in p1.items() if k + o in ref and ref[k + o][0] == n))
    ks = [k for k in p1 if k + off in ref and ref[k + off][0] == p1[k][0]]
    R, t = kabsch(np.array([p1[k][1] for k in ks]), np.array([ref[k + off][1] for k in ks]))
    xyz, res = [], []
    for r in E:
        if MIMIC[0] <= r.seqid.num <= MIMIC[1]:
            for a in r:
                xyz.append(a.pos.tolist())
                res.append(r.seqid.num)
    d, j = tree.query(np.array(xyz) @ R.T + t, k=1)
    near = d <= CUTOFF
    nt = sorted(set(mres[j[near]].tolist()))
    return len(set(np.array(res)[near].tolist())), float(d.min()), "%d-%d" % (nt[0], nt[-1]) if nt else ""


def compute(out=None):
    st = gemmi.read_structure(FIG)
    ref = ca(st[0][REF_US3])
    m = st[2][MRNA]
    tree = cKDTree(np.array([a.pos.tolist() for r in m for a in r]))
    mres = np.array([r.seqid.num for r in m for a in r])
    rows = [("fig4a", "42") + channel(st[1]["E"], st[0][REF_US3], ref, tree, mres)]
    for p in sorted(glob.glob(POSES)):
        s = gemmi.read_structure(p)[0]
        rows.append((p.split(os.sep)[-3], os.path.basename(p)[5:-4]) + channel(s["E"], s["P1"], ref, tree, mres))
    v = {}
    for run in sorted({r[0] for r in rows}):
        rr = [r for r in rows if r[0] == run]
        v["fig4.%s.n_poses" % run] = len(rr)
        v["fig4.%s.n_poses_mimic_in_channel" % run] = sum(1 for r in rr if r[2] >= 20)
    if out:
        w = csv.writer(open(os.path.join(out, "fig4_mrna_channel.csv"), "w", newline=""))
        w.writerow(["run", "seed", "n_res_448_502_within_4A_mRNA", "min_dist_A", "mRNA_nt"])
        w.writerows(rows)
    return v
