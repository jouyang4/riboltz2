import argparse
import gzip
import hashlib
import json
import os
import sys
import urllib.request

import gemmi
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from riboltz2.transplant import merge_metadata, source_metadata, write_metadata

OUT = os.path.join(ROOT, "src", "riboltz2", "references", "ecoli_disome_7QG8_7QGH.cif.gz")
PARTS = (("7QG8", ""), ("7QGH", "b"))
SHA256 = "22eec356f3017b21c8df3a6e4505e6555f3480a622ba62d1efc1c66b0f62b70b"


def fetch(code, cache):
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, code + ".cif")
    if not os.path.exists(p):
        urllib.request.urlretrieve("https://files.rcsb.org/download/%s.cif" % code, p)
    return p


def build(cache, out):
    merged = gemmi.Structure()
    merged.name = "7QG8_7QGH"
    model = gemmi.Model("1")
    metas, src, offset = [], [], 0
    for code, suf in PARTS:
        p = fetch(code, cache)
        st = gemmi.read_structure(p)
        st.setup_entities()
        emap = {e.name: str(int(e.name) + offset) for e in st.entities}
        for ch in st[0]:
            nc = ch.clone()
            nc.name = ch.name + suf
            for r in nc:
                r.subchain = r.subchain + suf
            model.add_chain(nc)
            src.append(np.array([a.pos.tolist() for r in ch for a in r]))
        for e in st.entities:
            e.name = emap[e.name]
            e.subchains = [s + suf for s in e.subchains]
            merged.entities.append(e)
        metas.append(source_metadata(p, emap))
        offset = max(int(v) for v in emap.values())
    names = [c.name for c in model]
    if len(set(names)) != len(names):
        raise SystemExit("error=duplicate_chain")
    merged.add_model(model)
    doc = merged.make_mmcif_document()
    write_metadata(doc.sole_block(), merge_metadata(metas))
    doc.sole_block().set_pair("_struct.title", gemmi.cif.quote("7QG8+7QGH EMD-13952"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as fh:
        fh.write(doc.as_string().encode())
    chk = gemmi.read_structure(out)
    got = np.array([a.pos.tolist() for ch in chk[0] for r in ch for a in r])
    diff = float(np.abs(got - np.concatenate(src)).max())
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    return {"path": os.path.relpath(out, ROOT), "chains": len(chk[0]), "atoms": len(got), "max_coord_diff": diff, "sha256": sha, "sha256_match": sha == SHA256}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "reproduced", "cache"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    print(json.dumps(build(a.cache, a.out)))


if __name__ == "__main__":
    main()
