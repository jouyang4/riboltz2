import os
import re
import urllib.request

import gemmi

RCSB_URL = "https://files.rcsb.org/download/%s.cif"
UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/%s.fasta"
ACCESSION = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}$")
BACTERIAL = re.compile(r"^[ub]([SL][0-9]+)$")
COLUMNS = ("chain", "entity", "type", "length", "uniprot", "name")
MIN_IDENTITY = 0.7


def fetch_cif(pdb_id, directory):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "%s.cif" % pdb_id.upper())
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        tmp = path + ".part"
        urllib.request.urlretrieve(RCSB_URL % pdb_id.upper(), tmp)
        os.replace(tmp, path)
    return path


def fetch_uniprot_sequence(accession):
    with urllib.request.urlopen(UNIPROT_URL % accession.upper(), timeout=60) as r:
        text = r.read().decode()
    return "".join(l.strip() for l in text.splitlines() if l and not l.startswith(">"))


def _s(v):
    return gemmi.cif.as_string(v) if v is not None else ""


def list_chains(cif_path):
    block = gemmi.cif.read(cif_path).sole_block()
    names = {_s(r[0]): _s(r[1]) for r in block.find("_entity.", ["id", "pdbx_description"])}
    refs = {}
    for r in block.find("_struct_ref.", ["entity_id", "db_name", "pdbx_db_accession"]):
        if _s(r[1]).upper() == "UNP":
            refs.setdefault(_s(r[0]), [])
            if _s(r[2]) not in refs[_s(r[0])]:
                refs[_s(r[0])].append(_s(r[2]))
    rows = []
    for r in block.find("_entity_poly.", ["entity_id", "type", "pdbx_strand_id", "pdbx_seq_one_letter_code_can"]):
        eid = _s(r[0])
        seq = re.sub(r"\s+", "", _s(r[3]))
        for chain in _s(r[2]).split(","):
            chain = chain.strip()
            if chain:
                rows.append({"chain": chain, "entity": eid, "type": _s(r[1]), "length": len(seq), "uniprot": ";".join(refs.get(eid, [])), "name": names.get(eid, ""), "sequence": seq})
    return rows


def identity(query_seq, chain_seq):
    from Bio.Align import PairwiseAligner

    if not query_seq or not chain_seq:
        return 0.0
    al = PairwiseAligner()
    al.mode = "local"
    al.match_score = 1.0
    al.mismatch_score = -1.0
    al.open_gap_score = -2.0
    al.extend_gap_score = -0.5
    a = al.align(query_seq, chain_seq)[0]
    same = 0
    for (qs, qe), (cs, ce) in zip(*a.aligned):
        same += sum(1 for i in range(qe - qs) if query_seq[qs + i] == chain_seq[cs + i])
    return same / float(min(len(query_seq), len(chain_seq)))


def by_sequence(query_seq, pool, min_identity=MIN_IDENTITY):
    scores = {}
    for r in pool:
        if r["entity"] not in scores:
            scores[r["entity"]] = identity(query_seq, r["sequence"])
    if not scores:
        return []
    best = max(scores, key=scores.get)
    if scores[best] < min_identity:
        return []
    return [r for r in pool if r["entity"] == best]


def _by_name(q, pool):
    word = re.compile(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(q), re.IGNORECASE)
    hit = [r for r in pool if word.search(r["name"])]
    if not hit and len(q) >= 4:
        hit = [r for r in pool if q.lower() in r["name"].lower()]
    return hit


def resolve(query, rows, protein_only=True, fetch=fetch_uniprot_sequence):
    q = query.strip()
    pool = [r for r in rows if not protein_only or r["type"].startswith("polypeptide")]
    if not q:
        return []
    exact = [r for r in pool if r["chain"] == q]
    if exact:
        return exact
    if ACCESSION.match(q.upper()):
        hit = [r for r in pool if q.upper() in r["uniprot"].split(";")]
        if hit:
            return hit
        if fetch is not None:
            hit = by_sequence(fetch(q), [r for r in pool if r["type"].startswith("polypeptide")])
            if hit:
                return hit
    hit = _by_name(q, pool)
    m = BACTERIAL.match(q)
    if not hit and m:
        hit = [r for r in _by_name(m.group(1), pool) if re.search(r"\b[35]0S\b", r["name"])]
    if len({r["entity"] for r in hit}) > 1:
        raise ValueError("ambiguous_anchor=%s candidates=%s" % (q, "|".join(sorted({"%s:%s" % (r["chain"], r["name"]) for r in hit}))))
    return hit


def to_tsv(rows):
    lines = ["\t".join(COLUMNS)]
    for r in rows:
        lines.append("\t".join(str(r[c]) for c in COLUMNS))
    return "\n".join(lines) + "\n"
