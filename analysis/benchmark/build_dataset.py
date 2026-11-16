import argparse
import json
import os
import sys
import time

import pandas as pd
import requests

DATA = os.path.join("data", "benchmark")
BATCH_SIZE = 25
SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/%s.json"
FILTERS = json.load(open(os.path.join(DATA, "dataset_filters.json"), encoding="utf-8"))
NON_BASAL_KEYWORDS = FILTERS["NON_BASAL_KEYWORDS"]
FALSE_POSITIVE_FILTERS = FILTERS["FALSE_POSITIVE_FILTERS"]
ALLOW_UNIPROT_API = False
STATS = {"uniprot_api_calls": 0, "uniprot_api_errors": 0, "uncached": 0}

GQL_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    struct { title }
    rcsb_accession_info { initial_release_date }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        entity_id
        auth_asym_ids
        reference_sequence_identifiers {
          database_name
          database_accession
        }
      }
      entity_poly { rcsb_entity_polymer_type }
      rcsb_polymer_entity { pdbx_description }
      rcsb_entity_source_organism { ncbi_scientific_name ncbi_taxonomy_id }
    }
  }
}
"""


class UniProtCache:

    def __init__(self, filename):
        self.filename = filename
        self.cache = {}
        self.load()
        self.modified = False

    def load(self):
        if os.path.exists(self.filename):
            try:
                with open(self.filename, 'r') as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}

    def save(self):
        if self.modified:
            with open(self.filename, 'w') as f:
                json.dump(self.cache, f)
            self.modified = False

    def get(self, uniprot_id):
        return self.cache.get(uniprot_id)

    def set(self, uniprot_id, is_ribosomal, name=''):
        self.cache[uniprot_id] = {'is_ribosomal': is_ribosomal, 'name': name}
        self.modified = True


uniprot_mem = UniProtCache(os.path.join(DATA, "uniprot_ribo_cache.json"))


def check_uniprot_is_ribosomal(uniprot_id):
    if not uniprot_id:
        return False
    cached = uniprot_mem.get(uniprot_id)
    if cached:
        return cached['is_ribosomal']
    if not ALLOW_UNIPROT_API:
        STATS["uncached"] += 1
        return False
    try:
        url = UNIPROT_URL % uniprot_id
        STATS["uniprot_api_calls"] += 1
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            STATS["uniprot_api_errors"] += 1
            print("stage=uniprot status=%s id=%s" % (resp.status_code, uniprot_id))
            return False
        data = resp.json()
        desc_block = data.get('proteinDescription', {}) or {}
        rec_name = desc_block.get('recommendedName', {}).get('fullName', {}).get('value', '')
        if not rec_name:
            sub_names = desc_block.get('submissionNames') or []
            if sub_names:
                rec_name = sub_names[0].get('fullName', {}).get('value', '')
        name_lower = rec_name.lower()
        keywords_raw = data.get('keywords') or []
        keywords = [k.get('name', '').lower() for k in keywords_raw]
        cross_refs = data.get('uniProtKBCrossReferences') or []
        go_terms = []
        for ref in cross_refs:
            if ref.get('database') == 'GO':
                go_terms.append(ref.get('id'))
        is_structural = False
        if 'ribosomal protein' in name_lower or 'ribosomal subunit protein' in name_lower:
            is_structural = True
        if 'GO:0003735' in go_terms:
            is_structural = True
        if 'ribosomal protein' in keywords:
            is_structural = True
        if is_structural:
            for bad_word in FALSE_POSITIVE_FILTERS:
                if bad_word in name_lower:
                    is_structural = False
                    break
        uniprot_mem.set(uniprot_id, is_structural, rec_name)
        time.sleep(0.1)
        return is_structural
    except Exception as e:
        STATS["uniprot_api_errors"] += 1
        print("stage=uniprot error=%s id=%s" % (type(e).__name__, uniprot_id))
        return False


def download_structure(pdb_id, filepath_base):
    cif_url = f'https://files.rcsb.org/download/{pdb_id}.cif'
    fasta_url = f'https://www.rcsb.org/fasta/entry/{pdb_id}'
    try:
        with requests.get(cif_url, stream=True) as r:
            r.raise_for_status()
            with open(f'{filepath_base}.cif', 'wb') as f:
                for chunk in r.iter_content(chunk_size=16384):
                    f.write(chunk)
        with requests.get(fasta_url) as r:
            r.raise_for_status()
            with open(f'{filepath_base}.fasta', 'wb') as f:
                f.write(r.content)
        return True
    except Exception as e:
        print("stage=download error=%s pdb=%s" % (type(e).__name__, pdb_id))
        if os.path.exists(f'{filepath_base}.cif'):
            os.remove(f'{filepath_base}.cif')
        return False


def rcsb_search():
    search_query = {'query': {'type': 'group', 'logical_operator': 'and', 'nodes': [{'type': 'terminal', 'service': 'full_text', 'parameters': {'value': 'Ribosome'}}, {'type': 'terminal', 'service': 'text', 'parameters': {'attribute': 'rcsb_entry_info.polymer_entity_count_protein', 'operator': 'greater', 'value': 5}}]}, 'return_type': 'entry', 'request_options': {'return_all_hits': True}}
    res = requests.post(SEARCH_URL, json=search_query).json()
    all_hits = res.get('result_set') or []
    worklist = [h.get('identifier') if isinstance(h, dict) else h for h in all_hits]
    return [pid for pid in worklist if pid]


def fetch_entries(batch):
    g_res = requests.post(GRAPHQL_URL, json={'query': GQL_QUERY, 'variables': {'ids': batch}})
    json_data = g_res.json()
    data_block = json_data.get('data') or {}
    return data_block.get('entries') or []


def classify_entry(entry):
    pdb_id = entry.get('rcsb_id')
    struct_info = entry.get('struct') or {}
    title = struct_info.get('title') or ''
    is_non_basal = any((kw in title.lower() for kw in NON_BASAL_KEYWORDS))
    tag = 1 if is_non_basal else 0
    n_binders = 0
    binder_ids = []
    entities = entry.get('polymer_entities') or []
    for ent in entities:
        poly_info = ent.get('entity_poly') or {}
        if poly_info.get('rcsb_entity_polymer_type') != 'Protein':
            continue
        identifiers = ent.get('rcsb_polymer_entity_container_identifiers') or {}
        refs = identifiers.get('reference_sequence_identifiers') or []
        uniprot = next((r.get('database_accession') for r in refs if r.get('database_name') == 'UniProt'), None)
        if not uniprot:
            n_binders += 1
            continue
        if not check_uniprot_is_ribosomal(uniprot):
            n_binders += 1
            binder_ids.append(uniprot)
    primary_binder = binder_ids[0] if binder_ids else 'Unknown' if n_binders > 0 else 'None'
    return {"pdb_id": pdb_id, "tag": tag, "n_binders": n_binders, "primary_binder": primary_binder, "binder_ids": ";".join(binder_ids)}


def entries_to_tables(entries):
    erows, prows = [], []
    for entry in entries:
        pdb_id = entry.get('rcsb_id')
        erows.append({"pdb_id": pdb_id, "title": (entry.get('struct') or {}).get('title') or '', "initial_release_date": ((entry.get('rcsb_accession_info') or {}).get('initial_release_date') or '')[:10]})
        for ent in entry.get('polymer_entities') or []:
            ids = ent.get('rcsb_polymer_entity_container_identifiers') or {}
            refs = ids.get('reference_sequence_identifiers') or []
            org = ent.get('rcsb_entity_source_organism') or []
            prows.append({
                "pdb_id": pdb_id,
                "entity_id": ids.get('entity_id'),
                "polymer_type": (ent.get('entity_poly') or {}).get('rcsb_entity_polymer_type'),
                "auth_asym_ids": ";".join(ids.get('auth_asym_ids') or []),
                "reference_sequence_identifiers": ";".join("%s:%s" % (r.get('database_name'), r.get('database_accession')) for r in refs),
                "pdbx_description": (ent.get('rcsb_polymer_entity') or {}).get('pdbx_description') or '',
                "ncbi_scientific_name": ";".join(str(o.get('ncbi_scientific_name')) for o in org if o.get('ncbi_scientific_name')),
                "ncbi_taxonomy_id": ";".join(str(o.get('ncbi_taxonomy_id')) for o in org if o.get('ncbi_taxonomy_id')),
            })
    return pd.DataFrame(erows), pd.DataFrame(prows)


def tables_to_entries(edf, pdf):
    out = []
    groups = {k: g for k, g in pdf.groupby("pdb_id", sort=False)}
    for e in edf.fillna("").to_dict("records"):
        ents = []
        g = groups.get(e["pdb_id"])
        if g is not None:
            for p in g.fillna("").to_dict("records"):
                refs = []
                for tok in [t for t in str(p["reference_sequence_identifiers"]).split(";") if t]:
                    db, acc = tok.split(":", 1)
                    refs.append({"database_name": db, "database_accession": acc})
                ents.append({"rcsb_polymer_entity_container_identifiers": {"entity_id": str(p["entity_id"]), "reference_sequence_identifiers": refs}, "entity_poly": {"rcsb_entity_polymer_type": p["polymer_type"]}})
        out.append({"rcsb_id": e["pdb_id"], "struct": {"title": e["title"]}, "polymer_entities": ents})
    return out


def online_entries(ids):
    entries = []
    for i in range(0, len(ids), BATCH_SIZE):
        batch = ids[i:i + BATCH_SIZE]
        got = None
        for attempt in range(4):
            try:
                got = fetch_entries(batch)
                break
            except Exception as e:
                print("stage=graphql error=%s batch=%d attempt=%d" % (type(e).__name__, i // BATCH_SIZE, attempt))
                time.sleep(2 * (attempt + 1))
        if got is None:
            raise RuntimeError("graphql_failed batch=%d" % (i // BATCH_SIZE))
        entries.extend(got)
        if (i // BATCH_SIZE) % 20 == 0:
            print("stage=graphql batch=%d entries=%d" % (i // BATCH_SIZE, len(entries)))
    return entries


def load_snapshot():
    edf = pd.read_csv(os.path.join(DATA, "rcsb_entries.csv"), dtype=str, keep_default_na=False)
    pdf = pd.read_csv(os.path.join(DATA, "rcsb_polymer_entities.csv"), dtype=str, keep_default_na=False)
    return edf, pdf


def selection_counts():
    cand = pd.read_csv(os.path.join(DATA, "rcsb_candidates.csv"), keep_default_na=False)
    sid = json.load(open(os.path.join(DATA, "structure_ids.json"), encoding="utf-8"))
    run = pd.read_csv(os.path.join(DATA, "prediction_run_log.csv"))
    scores = pd.read_csv(os.path.join(DATA, "benchmark_scores.csv"))
    saved = cand[cand.status == "saved"]
    ok = saved[~saved.download_failed.astype(str).isin(["True", "true"])]
    auto = ok[(ok.n_binders.astype(int) <= 2) & (ok.primary_binder != "Unknown")]
    auto_names = set("%s_%s_%s_%s.cif" % (r.tag, r.n_binders, r.primary_binder, r.pdb_id) for r in auto.itertuples())
    sid_cifs = set(f for v in sid.values() for f in v if f.endswith(".cif"))
    excl = FILTERS["missing_uniprot_ids"]
    kept = set(f for f in sid_cifs if not any(b in f for b in excl))
    ren = FILTERS["renamed_inputs"]
    kept = set(ren.get(f, f) for f in kept)
    inputs = set(run.input_cif)
    preds = set(scores.filename.str.replace("_2.cif", ".cif", regex=False))
    c = {
        "rcsb_query_hits": int(len(cand)),
        "skipped_pure_ribosome": int((cand.status != "saved").sum()),
        "saved_ge1_nonribosomal": int(len(saved)),
        "download_failed": int(len(saved) - len(ok)),
        "downloaded_candidates": int(len(ok)),
        "auto_select_n_le_2_known_binder": int(len(auto)),
        "structure_ids_cifs": int(len(sid_cifs)),
        "structure_ids_uniprot_keys": int(len(sid)),
        "auto_select_not_in_structure_ids": int(len(auto_names - sid_cifs)),
        "structure_ids_not_in_auto_select": int(len(sid_cifs - auto_names)),
        "structure_ids_after_exclusions": int(len(kept)),
        "run_log_inputs": int(len(inputs)),
        "exclusions_vs_run_log_symmetric_difference": int(len(kept ^ inputs)),
        "predictions": int(len(preds)),
        "predictions_not_in_run_log_inputs": int(len(preds - inputs)),
        "predictions_n_binders_1": int((scores["rank"] == 1).sum()),
        "predictions_n_binders_2": int((scores["rank"] == 2).sum()),
        "predictions_unique_uniprot": int(scores.uniprot.nunique()),
        "predictions_unique_pdb": int(scores.pdb.nunique()),
        "run_log_inputs_unique_uniprot": int(run.uniprot.nunique()),
        "run_log_errors": int(run.drop_duplicates("input_cif", keep="last").error.notna().sum()),
    }
    return c


def classification_table(entries):
    rows = [classify_entry(e) for e in entries]
    return pd.DataFrame(rows)


def build_manifest(cls):
    scores = pd.read_csv(os.path.join(DATA, "benchmark_scores.csv"))
    run = pd.read_csv(os.path.join(DATA, "prediction_run_log.csv"))
    run = run[run.output_cif.notna()].drop_duplicates("output_cif", keep="last")
    edf, pdf = load_snapshot()
    m = scores[["filename", "pdb", "uniprot", "batch", "rank", "pred_target_chain", "native_target_chain", "native_target_method", "L_ref_target", "pred_target_len", "n_pred_chains", "n_native_chains", "excluded"]].rename(columns={"batch": "tag", "rank": "n_binders", "excluded": "excluded_L_ref_le_30"})
    m["uniprot_name"] = [(uniprot_mem.get(u) or {}).get("name", "") for u in m.uniprot]
    org = {}
    tax = {}
    desc = {}
    for p in pdf.to_dict("records"):
        accs = [t.split(":", 1)[1] for t in p["reference_sequence_identifiers"].split(";") if t.startswith("UniProt:")]
        for a in accs:
            org.setdefault((p["pdb_id"], a), p["ncbi_scientific_name"])
            tax.setdefault((p["pdb_id"], a), p["ncbi_taxonomy_id"])
            desc.setdefault((p["pdb_id"], a), p["pdbx_description"])
    m["rcsb_entity_description"] = [desc.get((p, u), "") for p, u in zip(m.pdb, m.uniprot)]
    m["organism"] = [org.get((p, u), "") for p, u in zip(m.pdb, m.uniprot)]
    m["ncbi_taxonomy_id"] = [tax.get((p, u), "") for p, u in zip(m.pdb, m.uniprot)]
    m = m.merge(edf.rename(columns={"pdb_id": "pdb", "title": "rcsb_title"})[["pdb", "initial_release_date", "rcsb_title"]], on="pdb", how="left")
    c = cls.rename(columns={"pdb_id": "pdb", "tag": "reclassified_tag", "n_binders": "reclassified_n_binders", "primary_binder": "reclassified_primary_binder"})[["pdb", "reclassified_tag", "reclassified_n_binders", "reclassified_primary_binder"]]
    m = m.merge(c, on="pdb", how="left")
    keep = ["output_cif", "run_index", "native_target_chain_mapped", "map_confidence", "pocket_radius_A", "context_chain_fragments", "context_residues", "anchor_max_distance_A", "anchor_chain", "anchor_res", "anchor_native_chain", "anchor_native_resnum", "binder_chain", "template_atoms", "template_chains", "clamped_atoms", "template_rmsd", "bb_atoms", "target_rmsd", "aligned_res", "tm_score", "l_ref"]
    r = run[keep].rename(columns={"output_cif": "filename", "template_rmsd": "pipeline_template_rmsd", "bb_atoms": "pipeline_bb_atoms", "target_rmsd": "pipeline_target_rmsd", "aligned_res": "pipeline_aligned_res", "tm_score": "pipeline_tm_score", "l_ref": "pipeline_l_ref"})
    m = m.merge(r, on="filename", how="left")
    for col in ("run_index", "context_chain_fragments", "context_residues", "anchor_res", "anchor_native_resnum", "template_atoms", "template_chains", "clamped_atoms", "pipeline_bb_atoms", "pipeline_aligned_res", "pipeline_l_ref", "reclassified_tag", "reclassified_n_binders"):
        m[col] = m[col].astype("Int64")
    return m.sort_values("filename").reset_index(drop=True)


def main(argv=None):
    global ALLOW_UNIPROT_API
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--ids", choices=("search", "candidates", "benchmark"), default="benchmark")
    ap.add_argument("--uniprot-api", action="store_true")
    ap.add_argument("--write-snapshot", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--download-dir")
    ap.add_argument("--out-dir", default=os.path.join("reproduced", "benchmark"))
    args = ap.parse_args(argv)
    ALLOW_UNIPROT_API = args.uniprot_api
    os.makedirs(args.out_dir, exist_ok=True)
    failed = 0

    counts = selection_counts()
    for k, v in counts.items():
        print("count=%s value=%d" % (k, v))
    json.dump(counts, open(os.path.join(args.out_dir, "dataset_counts.json"), "w"), indent=1)

    scores = pd.read_csv(os.path.join(DATA, "benchmark_scores.csv"))
    cand = pd.read_csv(os.path.join(DATA, "rcsb_candidates.csv"), keep_default_na=False)
    if args.online:
        if args.ids == "search":
            ids = rcsb_search()
            print("stage=search hits=%d logged_hits=%d new=%d dropped=%d" % (len(ids), len(cand), len(set(ids) - set(cand.pdb_id)), len(set(cand.pdb_id) - set(ids))))
        elif args.ids == "candidates":
            ids = list(cand.pdb_id)
        else:
            ids = sorted(scores.pdb.unique())
        entries = online_entries(ids)
        edf, pdf = entries_to_tables(entries)
        if args.write_snapshot:
            edf.to_csv(os.path.join(DATA, "rcsb_entries.csv"), index=False, lineterminator="\n")
            pdf.to_csv(os.path.join(DATA, "rcsb_polymer_entities.csv"), index=False, lineterminator="\n")
            print("stage=snapshot entries=%d polymer_entities=%d" % (len(edf), len(pdf)))
    else:
        edf, pdf = load_snapshot()
        entries = tables_to_entries(edf, pdf)
    cls = classification_table(entries)
    cls.to_csv(os.path.join(args.out_dir, "classification_%s.csv" % (args.ids if args.online else "snapshot")), index=False)
    print("stage=classify entries=%d uncached_uniprot_lookups=%d uniprot_api_calls=%d uniprot_api_errors=%d" % (len(cls), STATS["uncached"], STATS["uniprot_api_calls"], STATS["uniprot_api_errors"]))

    ref = cand.set_index("pdb_id")
    j = cls[cls.pdb_id.isin(ref.index)].copy()
    j["log_status"] = ref.loc[j.pdb_id, "status"].values
    j["log_n"] = ref.loc[j.pdb_id, "n_binders"].astype(int).values
    j["log_binder"] = ref.loc[j.pdb_id, "primary_binder"].values
    j["log_tag"] = ref.loc[j.pdb_id, "tag"].astype(str).values
    j["same_n"] = j.n_binders == j.log_n
    j["same_binder"] = j.primary_binder == j.log_binder
    j["same_tag"] = (j.tag.astype(str) == j.log_tag) | (j.log_tag == "")
    j["same_all"] = j.same_n & j.same_binder & j.same_tag
    j.to_csv(os.path.join(args.out_dir, "classification_vs_download_log.csv"), index=False)
    print("stage=compare_download_log n=%d same_n_binders=%d same_primary_binder=%d same_tag=%d same_all=%d" % (len(j), int(j.same_n.sum()), int(j.same_binder.sum()), int(j.same_tag.sum()), int(j.same_all.sum())))

    b = scores[["filename", "pdb", "uniprot", "batch", "rank"]].merge(cls, left_on="pdb", right_on="pdb_id", how="left")
    b["same_n"] = b["rank"] == b.n_binders
    b["same_tag"] = b["batch"] == b.tag
    b["uniprot_in_binders"] = [u in str(x).split(";") for u, x in zip(b.uniprot, b.binder_ids)]
    print("stage=compare_benchmark n=%d classified=%d same_n_binders=%d same_tag=%d target_uniprot_in_binder_ids=%d n_binders_eq_1=%d n_binders_eq_2=%d n_binders_gt_2=%d" % (len(b), int(b.pdb_id.notna().sum()), int(b.same_n.sum()), int(b.same_tag.sum()), int(b.uniprot_in_binders.sum()), int((b.n_binders == 1).sum()), int((b.n_binders == 2).sum()), int((b.n_binders > 2).sum())))

    if args.online and args.ids != "benchmark":
        print("checks=0 failed=0")
        return 0
    man = build_manifest(cls)
    out = os.path.join(args.out_dir, "benchmark_manifest.csv")
    man.to_csv(out, index=False, lineterminator="\n")
    shipped = os.path.join(DATA, "benchmark_manifest.csv")
    if args.write_manifest:
        man.to_csv(shipped, index=False, lineterminator="\n")
    same = os.path.exists(shipped) and open(shipped, "rb").read() == open(out, "rb").read()
    print("check=manifest_identical rows=%d cols=%d ok=%s" % (len(man), man.shape[1], same))
    failed += 0 if same else 1
    exp = json.load(open(os.path.join("expected", "benchmark.json"), encoding="utf-8")) if os.path.exists(os.path.join("expected", "benchmark.json")) else {}
    n = 1
    for k, v in counts.items():
        e = exp.get("dataset." + k)
        if e is None:
            continue
        ok = v == e["value"]
        n += 1
        failed += 0 if ok else 1
        print("check=dataset.%s value=%d expected=%d ok=%s" % (k, v, e["value"], ok))
    print("checks=%d failed=%d" % (n, failed))
    if args.download_dir:
        os.makedirs(args.download_dir, exist_ok=True)
        for r in cls[cls.n_binders > 0].itertuples():
            fname = f'{r.tag}_{r.n_binders}_{r.primary_binder}_{r.pdb_id}'
            download_structure(r.pdb_id, os.path.join(args.download_dir, fname))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
