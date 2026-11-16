import gzip
import hashlib
import os
import re

import gemmi
import numpy as np
from scipy.spatial import cKDTree

BACKBONE = ("CA", "C4'")
EXACT = 0.001
NEAR = 1.0


def xyz(chains):
    return np.array([a.pos.tolist() for ch in chains for r in ch for a in r])


def labels(chains):
    return [(r.name, a.name) for ch in chains for r in ch for a in r]


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - pc @ R.T


def cigar(s):
    n = ""
    for c in s:
        if c.isdigit():
            n += c
        else:
            yield int(n), c
            n = ""


def backbone_pairs(pch, tch):
    al = gemmi.align_string_sequences([r.name for r in pch], [r.name for r in tch], [])
    i = j = 0
    pairs = []
    for n, op in cigar(al.cigar_str()):
        for _ in range(n):
            if op == "M":
                for nm in BACKBONE:
                    x, y = pch[i].find_atom(nm, "*"), tch[j].find_atom(nm, "*")
                    if x and y:
                        pairs.append((x.pos.tolist(), y.pos.tolist()))
                i += 1
                j += 1
            elif op == "I":
                i += 1
            else:
                j += 1
    return al.match_count / max(len(pch), 1), pairs


def fit(ctx, tmodel):
    P = xyz(ctx)
    T = xyz(tmodel)
    kd = cKDTree(T)
    best = None
    for s in sorted(ctx, key=lambda c: -len(c))[:4]:
        for t in tmodel:
            if len(t) < 0.5 * len(s):
                continue
            ident, pairs = backbone_pairs(s, t)
            if ident < 0.5 or len(pairs) < 10:
                continue
            R, tr = kabsch(np.array([p for p, _ in pairs]), np.array([q for _, q in pairs]))
            d, _ = kd.query(P @ R.T + tr)
            f = float((d < NEAR).mean())
            if best is None or f > best[0]:
                best = (f, R, tr)
    if best is None:
        raise RuntimeError("error=no_seed_alignment")
    _, R, tr = best
    pl = labels(ctx)
    tl = labels(tmodel)
    for thr in (3.0, 2.0, NEAR, NEAR):
        d, k = kd.query(P @ R.T + tr)
        m = np.array([pl[i] == tl[k[i]] for i in range(len(pl))]) & (d < thr)
        if (d < EXACT).mean() > 0.5:
            m = d < EXACT
        R, tr = kabsch(P[m], T[k[m]])
    d, k = kd.query(P @ R.T + tr)
    paired = np.array([pl[i] == tl[k[i]] for i in range(len(pl))]) & (d < NEAR)
    return R, tr, {
        "context_atoms": int(len(P)),
        "context_exact_frac": round(float((d < EXACT).mean()), 4),
        "context_rmsd": round(float(np.sqrt((d[paired] ** 2).mean())), 4),
        "context_paired_frac": round(float(paired.mean()), 4),
    }


def chain_name(name, taken):
    base = re.sub(r"[^A-Za-z0-9]", "", str(name or "")) or "X"
    out, i = base, 1
    while out in taken:
        out = "%s%d" % (base, i)
        i += 1
    return out


REF_COLS = ["id", "db_name", "db_code", "entity_id", "pdbx_db_accession"]


def _s(v):
    return gemmi.cif.as_string(v)


def source_metadata(path, entity_map=None):
    b = gemmi.cif.read(str(path)).sole_block()
    em = entity_map or {}
    nid = lambda e: em.get(e, e)
    desc = {nid(_s(r[0])): _s(r[1]) for r in b.find("_entity.", ["id", "pdbx_description"])}
    seq = {nid(_s(r[0])): re.sub(r"\s+", "", _s(r[1])) for r in b.find("_entity_poly.", ["entity_id", "pdbx_seq_one_letter_code_can"])}
    refs = [[_s(r[0]), _s(r[1]), nid(_s(r[2])), _s(r[3])] for r in b.find("_struct_ref.", ["db_name", "db_code", "entity_id", "pdbx_db_accession"])]
    return {"desc": desc, "seq": seq, "refs": refs}


def set_column(block, cat, key, col, values):
    ids = block.find(cat, [key])
    if not len(ids):
        return
    vals = [values.get(_s(r[0])) for r in ids]
    if not block.find(cat, [col]):
        block.find_loop_item(cat + key).loop.add_columns([cat + col], "?")
    for r, v in zip(block.find(cat, [key, col]), vals):
        r[1] = gemmi.cif.quote(v) if v else "?"


def write_metadata(block, meta, extra_refs=()):
    set_column(block, "_entity.", "id", "pdbx_description", meta["desc"])
    set_column(block, "_entity_poly.", "entity_id", "pdbx_seq_one_letter_code_can", meta["seq"])
    if not extra_refs:
        return
    item = block.find_loop_item("_struct_ref.id")
    if item is None or item.loop is None:
        lp = block.init_loop("_struct_ref.", REF_COLS)
        n0 = 0
    else:
        lp = item.loop
        n0 = lp.length()
    tags = [t[len("_struct_ref."):] for t in lp.tags]
    for i, (db, code, eid, acc) in enumerate(extra_refs, n0 + 1):
        val = {"id": str(i), "db_name": db, "db_code": code, "entity_id": eid, "pdbx_db_accession": acc}
        lp.add_row([gemmi.cif.quote(val[t]) if val.get(t) else "?" for t in tags])


def merge_metadata(parts):
    out = {"desc": {}, "seq": {}, "refs": []}
    for p in parts:
        out["desc"].update(p["desc"])
        out["seq"].update(p["seq"])
        out["refs"].extend(p["refs"])
    return out


def next_entity_id(st):
    nums = [int(e.name) for e in st.entities if e.name.isdigit()]
    return str(max(nums) + 1 if nums else len(st.entities) + 1)


def transplant(pred_path, template_path, binder_chain, out_path, out_chain=None, exclude=(), binder_uniprot=None):
    pst = gemmi.read_structure(str(pred_path))
    pst.remove_hydrogens()
    tst = gemmi.read_structure(str(template_path))
    tst.setup_entities()
    ctx = [ch for ch in pst[0] if ch.name != binder_chain and ch.name not in set(exclude)]
    R, tr, m = fit(ctx, tst[0])
    binder = next(ch for ch in pst[0] if ch.name == binder_chain)
    out = chain_name(out_chain or binder_chain, {ch.name for ch in tst[0]})
    nc = gemmi.Chain(out)
    for r in binder:
        nr = gemmi.Residue()
        nr.name, nr.seqid, nr.het_flag = r.name, r.seqid, "A"
        nr.entity_type, nr.subchain = gemmi.EntityType.Polymer, out
        for a in r:
            na = a.clone()
            na.pos = gemmi.Position(*(np.array(a.pos.tolist()) @ R.T + tr))
            nr.add_atom(na)
        nc.add_residue(nr)
    tatoms = xyz(tst[0])
    tst[0].add_chain(nc)
    eid = next_entity_id(tst)
    ent = gemmi.Entity(eid)
    ent.entity_type = gemmi.EntityType.Polymer
    ent.polymer_type = gemmi.PolymerType.PeptideL
    ent.subchains = [out]
    ent.full_sequence = [r.name for r in binder]
    tst.entities.append(ent)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    meta = source_metadata(template_path)
    meta["desc"][eid] = out
    meta["seq"][eid] = gemmi.one_letter_code([r.name for r in binder])
    doc = tst.make_mmcif_document()
    write_metadata(doc.sole_block(), meta, [["UNP", out, eid, binder_uniprot]] if binder_uniprot else [])
    data = doc.as_string().encode()
    if str(out_path).endswith(".gz"):
        with open(out_path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as fh:
            fh.write(data)
    else:
        with open(out_path, "wb") as fh:
            fh.write(data)
    chk = gemmi.read_structure(str(out_path))
    got_t = xyz([ch for ch in chk[0] if ch.name != out])
    got_b = xyz([ch for ch in chk[0] if ch.name == out])
    want_b = xyz([binder]) @ R.T + tr
    if got_t.shape != tatoms.shape or float(np.abs(got_t - tatoms).max()) >= 1e-3:
        raise RuntimeError("error=template_coords_changed path=%s" % out_path)
    if got_b.shape != want_b.shape or float(np.abs(got_b - want_b).max()) >= 1e-3:
        raise RuntimeError("error=binder_coords_changed path=%s" % out_path)
    m.update({"chain": out, "binder_atoms": int(len(got_b)), "n_atoms": int(len(got_t) + len(got_b)), "n_chains": len(chk[0]), "bytes": os.path.getsize(out_path), "sha256": hashlib.sha256(open(out_path, "rb").read()).hexdigest()})
    return m
