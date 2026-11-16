import csv
import gc
import hashlib
import json
import os
import re
import shutil
import time
from copy import deepcopy

import gemmi
import numpy as np
import yaml

try:
    import torch
except ImportError:
    torch = None

from riboltz2.config import *
from riboltz2.structure import candidate_rcsb_ids, download_structure, sanitize_id
from riboltz2.carve import extract_free_and_context_coords, kabsch_align
from riboltz2.clamp import patch_and_verify, patch_state, post_predict_clamp_stamp
from riboltz2.boltz_io import coords_to_cif, load_boltz2_model, prepare_boltz_cache, process_boltz_job
from riboltz2.iterate import _load_complete_run_summary_if_available, _now_string, _save_run_summary, _write_condition_failure, prepare_initial_state, run_prediction_resumable, run_short_iterations_resumable
from riboltz2.jobs import load_target_jobs, selected_triplets
from riboltz2.transplant import transplant

SUMMARY_COLUMNS = ["run_id", "seed", "full_cif", "full_chain", "full_context_rmsd", "full_context_exact_frac", "cif", "binder_chain", "free_chains", "status", "plddt", "ptm", "iptm", "n_context_atoms", "n_free_atoms", "context_rmsd_pre_stamp", "context_rmsd_final", "radius", "n_iterations", "sampling_steps", "hard_clamp", "stamped", "template_rcsb", "seconds"]
CLAMP_GATE_RMSD = 1.0
FILTER_KEYS = ("force_include_chains", "carve_center_chains")
CLEAN_SUFFIX = "_CLEAN"


def emit(stage, **fields):
    print(" ".join(["stage=%s" % stage] + ["%s=%s" % (k, v) for k, v in fields.items()]), flush=True)


def coerce_residue_filter(value):
    if value is None:
        return None
    if isinstance(value, tuple):
        return value
    if isinstance(value, dict):
        lo, hi = value["range"]
        return (int(lo), int(hi))
    return [int(x) for x in value]


def prepare_job(triplet, structures_dir):
    for key in FILTER_KEYS:
        if triplet.get(key):
            triplet[key] = {str(cid): coerce_residue_filter(v) for cid, v in triplet[key].items()}
    if triplet.get("anchor_include_range") is not None:
        lo, hi = triplet["anchor_include_range"]
        triplet["anchor_include_range"] = (int(lo), int(hi))
    if triplet.get("template_path"):
        src = str(triplet["template_path"])
        if not os.path.exists(src):
            raise FileNotFoundError("error=template_path_not_found path=%s" % src)
        template_id = sanitize_id(triplet.get("template_rcsb") or os.path.splitext(os.path.basename(src))[0]).upper()
        dst = os.path.join(structures_dir, "%s.cif" % template_id)
        if os.path.abspath(src) != os.path.abspath(dst):
            with open(src, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            template_id = "%s_LOCAL_%s" % (template_id, digest[:8].upper())
            dst = os.path.join(structures_dir, "%s.cif" % template_id)
            if not os.path.exists(dst):
                gemmi.read_structure(src).make_mmcif_document().write_file(dst)
            emit("local_template", run_id=triplet["run_id"], template_rcsb=template_id, sha256=digest, template_path=json.dumps(src))
        triplet["template_rcsb"] = template_id
        triplet["template_rcsb_candidates"] = [template_id]
    if bool(triplet.get("clean_template", False)):
        cleaned = []
        for rcsb_id in candidate_rcsb_ids(triplet):
            clean_id = rcsb_id if rcsb_id.endswith(CLEAN_SUFFIX) else rcsb_id + CLEAN_SUFFIX
            dst = os.path.join(structures_dir, "%s.cif" % clean_id)
            if not os.path.exists(dst):
                try:
                    structure = gemmi.read_structure(download_structure(rcsb_id))
                except Exception as exc:
                    emit("clean_template_skipped", run_id=triplet["run_id"], template_rcsb=rcsb_id, error_type=type(exc).__name__)
                    continue
                report = clean_structure(structure)
                structure.make_mmcif_document().write_file(dst)
                with open(os.path.join(structures_dir, "%s.clean.json" % clean_id), "w") as f:
                    json.dump(report, f, indent=1)
                emit("clean_template", run_id=triplet["run_id"], template_rcsb=rcsb_id, residues_before=report["residues_before"], residues_after=report["residues_after"], dropped_unmappable=sum(report["dropped_unmappable"].values()), retained_modified=sum(report["retained_modified"].values()))
            cleaned.append(clean_id)
        if not cleaned:
            raise RuntimeError("error=no_template_could_be_cleaned run_id=%s" % triplet["run_id"])
        triplet["template_rcsb"] = cleaned[0]
        triplet["template_rcsb_candidates"] = cleaned
    return triplet


def clean_structure(structure):
    n0 = sum(len(ch) for ch in structure[0])
    structure.setup_entities()
    structure.remove_ligands_and_waters()
    structure.remove_hydrogens()
    structure.remove_alternative_conformations()
    dropped = {}
    modified = {}
    for chain in structure[0]:
        for i in range(len(chain) - 1, -1, -1):
            info = gemmi.find_tabulated_residue(chain[i].name)
            code = str(info.one_letter_code or "").upper()
            ok = len(code) == 1 and re.match(r"[A-Z]", code) is not None
            if not ok:
                dropped[chain[i].name] = dropped.get(chain[i].name, 0) + 1
                del chain[i]
            elif not info.is_standard():
                modified[chain[i].name] = modified.get(chain[i].name, 0) + 1
    structure.remove_empty_chains()
    n1 = sum(len(ch) for ch in structure[0])
    return {"residues_before": n0, "residues_after": n1, "dropped_unmappable": dropped, "retained_modified": modified}


def residue_has_letter(resname):
    try:
        info = gemmi.find_tabulated_residue(resname)
    except Exception:
        return (False, None)
    code = str(info.one_letter_code or "").upper()
    ok = len(code) == 1 and "A" <= code <= "Z"
    return (ok, info.kind)


def template_check(state):
    chains = []
    for new_id, info in state["template_info"].items():
        n_letter = 0
        n_shifted = 0
        kinds = set()
        for tpl_num, _orig_num, resname in info["res_list"]:
            ok, kind = residue_has_letter(resname)
            if not ok:
                continue
            n_letter += 1
            kinds.add(str(kind))
            if int(tpl_num) != n_letter:
                n_shifted += 1
        is_rna = bool(kinds) and all(k.endswith("RNA") for k in kinds)
        chains.append({"template_chain": new_id, "orig_chain": info["orig_id"], "mol_type": info["mol_type"], "n_res": int(info["n_res"]), "n_seq": len(info["seq"]), "n_shifted": n_shifted, "kinds": sorted(kinds), "mol_type_matches_kinds": (info["mol_type"] == "rna") == is_rna})
    tokens, bad_tokens = constraint_tokens(state["yaml_path"])
    report = {"n_chains": len(chains), "n_chains_shifted": sum(1 for c in chains if c["n_shifted"] > 0), "n_residues_shifted": sum(c["n_shifted"] for c in chains), "n_chains_mistyped": sum(1 for c in chains if not c["mol_type_matches_kinds"]), "n_template_atoms": int(len(state["template_coords"])), "n_constraint_tokens": len(tokens), "n_constraint_tokens_out_of_range": len(bad_tokens), "constraint_tokens_out_of_range": bad_tokens, "chains": chains}
    with open(os.path.join(state["work_dir"], "template_check.json"), "w") as f:
        json.dump(report, f, indent=1)
    emit("template_check", run_id=state["triplet"]["run_id"], phase=state["phase_label"], chains=report["n_chains"], template_atoms=report["n_template_atoms"], chains_shifted=report["n_chains_shifted"], residues_shifted=report["n_residues_shifted"], chains_mistyped=report["n_chains_mistyped"], constraint_tokens=report["n_constraint_tokens"], constraint_tokens_out_of_range=report["n_constraint_tokens_out_of_range"])
    if bool(state["triplet"].get("strict_template", False)) and (report["n_chains_shifted"] or report["n_chains_mistyped"] or report["n_constraint_tokens_out_of_range"]):
        raise RuntimeError("error=template_bookkeeping run_id=%s chains_shifted=%d chains_mistyped=%d constraint_tokens_out_of_range=%d" % (state["triplet"]["run_id"], report["n_chains_shifted"], report["n_chains_mistyped"], report["n_constraint_tokens_out_of_range"]))
    return report


def constraint_tokens(yaml_path):
    with open(yaml_path) as f:
        job = yaml.safe_load(f)
    lengths = {}
    for entry in job.get("sequences") or []:
        for key, value in entry.items():
            if key != "templates":
                lengths[str(value["id"])] = len(value["sequence"])
    tokens = []
    for constraint in job.get("constraints") or []:
        if "pocket" in constraint:
            tokens.extend(constraint["pocket"]["contacts"])
        if "contact" in constraint:
            tokens.extend([constraint["contact"]["token1"], constraint["contact"]["token2"]])
        if "bond" in constraint:
            tokens.extend([constraint["bond"]["atom1"][:2], constraint["bond"]["atom2"][:2]])
    bad = [[str(t[0]), int(t[1])] for t in tokens if str(t[0]) not in lengths or not 1 <= int(t[1]) <= lengths[str(t[0])]]
    return ([[str(t[0]), int(t[1])] for t in tokens], bad)


def context_fit(state, struct_data, coords_flat, align):
    free_coords, ctx_pred, ctx_tpl = extract_free_and_context_coords(coords_flat, struct_data, state["template_lookup"], state["template_coords"], state["free_chain_names"])
    if len(ctx_pred) < 4:
        return None
    if align:
        R, t = kabsch_align(ctx_pred, ctx_tpl)
        delta = (R @ ctx_pred.T).T + t - ctx_tpl
    else:
        R, t = (np.eye(3), np.zeros(3))
        delta = ctx_pred - ctx_tpl
    return {"rmsd": float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))), "n": int(len(ctx_pred)), "n_free": int(sum(len(v) for v in free_coords.values())), "R": R, "t": t}


def write_final_pose(state, struct_data, coords_raw, out_path, hard_clamp, stamp):
    coords_raw = np.asarray(coords_raw)
    coords_flat = coords_raw[0] if coords_raw.ndim == 3 else coords_raw
    pre = context_fit(state, struct_data, coords_flat, True)
    if pre is None:
        raise RuntimeError("error=too_few_context_atoms run_id=%s" % state["run_id"])
    stamped = bool(hard_clamp) and bool(stamp)
    if stamped:
        final = post_predict_clamp_stamp(coords_raw, struct_data, state["template_coords"], state["template_lookup"], state["template_chain_names"], state["triplet"]["binder_id"])
        final = np.asarray(final)
        final = final[0] if final.ndim == 3 else final
    else:
        final = coords_flat.astype(np.float64).copy()
        valid = ~np.isnan(final).any(axis=1)
        final[valid] = (pre["R"] @ final[valid].T).T + pre["t"]
        final = final.astype(np.float32)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    coords_to_cif(final, struct_data, out_path)
    post = context_fit(state, struct_data, final, False)
    return {"context_rmsd_pre_stamp": pre["rmsd"], "context_rmsd_final": post["rmsd"], "n_context_atoms": pre["n"], "n_free_atoms": pre["n_free"], "stamped": stamped}


def final_cif_path(out, run_id, seed):
    return os.path.join(out, "final", "prediction", "%s__seed%d.cif" % (run_id, int(seed)))


def source_template_id(triplet):
    tid = str(triplet["template_rcsb"]).upper()
    tid = tid[: -len(CLEAN_SUFFIX)] if tid.endswith(CLEAN_SUFFIX) else tid
    return re.sub(r"_LOCAL_[0-9A-F]{8}$", "", tid)


def full_cif_path(out, run_id, seed, template_id):
    return os.path.join(out, "final", "%s__seed%d_%s.cif.gz" % (run_id, int(seed), template_id))


def write_full_complex(triplet, free_chain_names, pred_path, out, run_id, seed):
    tid = source_template_id(triplet)
    tpath = str(triplet.get("template_path") or "")
    if not os.path.exists(tpath):
        tpath = os.path.join(STRUCTURES_DIR, "%s.cif" % tid)
    if not os.path.exists(tpath):
        tpath = download_structure(tid)
    binder = triplet["binder_id"]
    exclude = [c for c in free_chain_names if c != binder]
    path = full_cif_path(out, run_id, seed, tid)
    m = transplant(pred_path, tpath, binder, path, out_chain=triplet.get("binder_name") or triplet.get("binder_uniprot") or binder, exclude=exclude, binder_uniprot=triplet.get("binder_uniprot"))
    return {"full_cif": os.path.relpath(path, out), "full_chain": m["chain"], "full_context_rmsd": m["context_rmsd"], "full_context_exact_frac": m["context_exact_frac"]}


def read_summary(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {(r["run_id"], int(r["seed"])): r for r in csv.DictReader(f)}


def write_summary(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
    os.replace(tmp, path)


def job_record(triplet):
    return json.loads(json.dumps({k: v for k, v in triplet.items() if not str(k).startswith("_")}, default=str))


def selected_seeds(triplet):
    return [int(s) for s in list(triplet.get("seeds", SEEDS_10))[: int(triplet.get("n_seeds", 10))]]


def final_radius(initial_state, iteration_log):
    return float(iteration_log[-1]["radius"]) if iteration_log else float(initial_state["initial_radius"])


def load_jobs(job_source, run_ids):
    if not os.path.exists(job_source):
        raise FileNotFoundError("error=jobs_file_not_found path=%s" % job_source)
    jobs = load_target_jobs(job_source, [])
    ids = [sanitize_id(j["run_id"]) for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError("error=duplicate_run_id n_jobs=%d n_unique=%d" % (len(ids), len(set(ids))))
    configure(TARGET_TRIPLETS=jobs, RUN_IDS=list(run_ids) if run_ids else None)
    return selected_triplets()


def run_dry(triplets, out, structures_dir):
    records = []
    for triplet in triplets:
        run_id = sanitize_id(triplet["run_id"])
        record = job_record(triplet)
        prepare_job(triplet, structures_dir)
        state = prepare_initial_state(triplet)
        with open(os.path.join(state["work_dir_root"], "job.json"), "w") as f:
            json.dump(record, f, indent=1)
        check = template_check(state)
        emit("dry_run", run_id=run_id, template_rcsb=triplet["template_rcsb"], anchor_chain_ids=",".join(triplet["anchor_chain_ids"]), binder_chain=triplet["binder_id"], constraints=state["constraint_report"].get("n_total_constraints"), radius=state["initial_radius"], atom_estimate=state["initial_atom_count_estimate"], carve_tries=state["initial_carve_tries"], chains=check["n_chains"], template_atoms=check["n_template_atoms"], free_chains=",".join(state["free_chain_names"]), yaml=state["yaml_path"])
        records.append({"run_id": run_id, "yaml_path": state["yaml_path"], "template_path": state["template_path"], "radius": state["initial_radius"], "template_check": check})
    return records


def run_jobs(job_source, out, run_ids=None, cache=None, structures_dir=None, msa_server_url=None, resume=False, dry_run=False):
    out = os.path.abspath(out)
    structures_dir = os.path.abspath(structures_dir or os.path.join(out, "structures"))
    for d in (out, structures_dir, os.path.join(out, "runs"), os.path.join(out, "checkpoints"), os.path.join(out, "final", "prediction")):
        os.makedirs(d, exist_ok=True)
    settings = {"STRUCTURES_DIR": structures_dir, "LOCAL_ROOT": os.path.join(out, "runs"), "DRIVE_OUTPUT_BASE": os.path.join(out, "checkpoints"), "RESUME": bool(resume), "OVERWRITE_EXISTING": not bool(resume), "TRUST_LOCAL_OUTPUTS": False, "RETRY_FAILED": True}
    if cache:
        settings["BOLTZ_CACHE"] = os.path.abspath(os.path.expanduser(cache))
    if msa_server_url:
        settings["MSA_SERVER_URL"] = msa_server_url
    cfg = configure(**settings)
    triplets = load_jobs(job_source, run_ids)
    emit("start", jobs=len(triplets), out=out, structures_dir=structures_dir, resume=bool(resume), dry_run=bool(dry_run))
    if dry_run:
        run_dry(triplets, out, structures_dir)
        emit("done", jobs=len(triplets), failed=0)
        return 0
    if torch is None:
        raise ModuleNotFoundError("error=missing_dependency name=torch", name="torch")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    summary_path = os.path.join(out, "summary.csv")
    rows = read_summary(summary_path)
    if not resume:
        selected_ids = {sanitize_id(t["run_id"]) for t in triplets}
        rows = {k: v for k, v in rows.items() if k[0] not in selected_ids}
    if any(bool(t.get("hard_clamp", True)) for t in triplets):
        patch_info = patch_and_verify()
        emit("patch", boltz_version=patch_info["boltz_version"], markers=patch_info["markers"], missing=patch_info["missing"], unshared=patch_info["unshared"], boltz_path=patch_info["boltz_path"])
    else:
        state_now = patch_state()
        emit("patch", boltz_version=state_now["boltz_version"], applied=False, markers_found=state_now["markers_found"])
    os.makedirs(os.path.expanduser(cfg["BOLTZ_CACHE"]), exist_ok=True)
    cache_dir, mol_dir = prepare_boltz_cache()
    status_records = []
    for triplet in triplets:
        run_id = sanitize_id(triplet["run_id"])
        record = job_record(triplet)
        seeds = selected_seeds(triplet)
        hard_clamp = bool(triplet.get("hard_clamp", True))
        emit("run", run_id=run_id, seeds=len(seeds), hard_clamp=hard_clamp, n_iterations=int(triplet.get("n_iterations", 1)), sampling_steps=int(triplet.get("sampling_steps", 500)))
        done_before = [s for s in seeds if (run_id, s) in rows and rows[(run_id, s)].get("status") == "done" and os.path.exists(final_cif_path(out, run_id, s))]
        if resume and len(done_before) == len(seeds) and _load_complete_run_summary_if_available(triplet) is not None:
            emit("run_skipped", run_id=run_id, seeds_done=len(done_before))
            status_records.append({"run_id": run_id, "status": "complete_skipped", "completed_final_seeds": len(seeds), "expected_final_seeds": len(seeds)})
            continue
        model_net = None
        t_run = time.time()
        try:
            prepare_job(triplet, structures_dir)
            initial_state = prepare_initial_state(triplet)
            with open(os.path.join(initial_state["work_dir_root"], "job.json"), "w") as f:
                json.dump(record, f, indent=1)
            template_check(initial_state)
            emit("carve", run_id=run_id, phase="phase1", radius=initial_state["initial_radius"], atom_estimate=initial_state["initial_atom_count_estimate"], tries=initial_state["initial_carve_tries"], template_atoms=len(initial_state["template_coords"]), anchor_chain_ids=",".join(triplet["anchor_chain_ids"]))
            phase1_data_module, phase1_struct_data = process_boltz_job(initial_state["yaml_path"], initial_state["work_dir"], mol_dir)
            initial_state["data_module"] = phase1_data_module
            initial_state["struct_data"] = phase1_struct_data
            model_net, device = load_boltz2_model(triplet, cache_dir)
            emit("model", run_id=run_id, device=device)
            t0 = time.time()
            phase1_result = run_prediction_resumable(initial_state, phase1_data_module, phase1_struct_data, model_net, device, seed=int(triplet.get("phase1_seed", 42)), save_dir=os.path.join(initial_state["output_dir"], "phase1"), label="phase1", use_free_init=True)
            phase1_fit = context_fit(initial_state, phase1_struct_data, phase1_result["coords_flat"], True)
            emit("phase1", run_id=run_id, seed=int(triplet.get("phase1_seed", 42)), resumed=bool(phase1_result.get("resumed", False)), context_rmsd=None if phase1_fit is None else round(phase1_fit["rmsd"], 4), n_context_atoms=None if phase1_fit is None else phase1_fit["n"], seconds=round(time.time() - t0, 1))
            final_state, iteration_log = run_short_iterations_resumable(initial_state, phase1_result, model_net, device, mol_dir)
            for entry in iteration_log:
                emit("iteration", run_id=run_id, iter_num=entry["iter_num"], kabsch_rmsd=round(entry["kabsch_rmsd"], 4), radius=entry["radius"], atom_estimate=entry["atom_count_estimate"], chains=entry["n_chains"], residues=entry["n_residues"])
            if iteration_log:
                template_check(final_state)
            radius = final_radius(initial_state, iteration_log)
            seed_results = []
            seed_failures = []
            for seed in seeds:
                seed_dir = os.path.join(final_state["output_dir"], "final_seeds", "seed_%d" % seed)
                row = {"run_id": run_id, "seed": seed, "cif": "", "binder_chain": triplet["binder_id"], "free_chains": ";".join(final_state["free_chain_names"]), "status": "failed", "radius": radius, "n_iterations": int(triplet.get("n_iterations", 1)), "sampling_steps": int(triplet.get("sampling_steps", 500)), "hard_clamp": hard_clamp, "template_rcsb": triplet["template_rcsb"]}
                t0 = time.time()
                cif_path = final_cif_path(out, run_id, seed)
                if os.path.exists(cif_path):
                    os.remove(cif_path)
                try:
                    result = run_prediction_resumable(final_state, final_state["data_module"], final_state["struct_data"], model_net, device, seed=seed, save_dir=seed_dir, label="seed_%d" % seed, use_free_init=True)
                    pose = write_final_pose(final_state, final_state["struct_data"], result["coords_raw"], cif_path, hard_clamp, bool(triplet.get("stamp_final", True)))
                    clamp_ok = (not hard_clamp) or pose["context_rmsd_pre_stamp"] < CLAMP_GATE_RMSD
                    row.update(pose)
                    row.update({k: result.get("confidence", {}).get(k, "") for k in ("plddt", "ptm", "iptm")})
                    row.update({"cif": os.path.relpath(cif_path, out), "status": "done" if clamp_ok else "clamp_failed"})
                    try:
                        row.update(write_full_complex(triplet, final_state["free_chain_names"], cif_path, out, run_id, seed))
                        emit("full_complex", run_id=run_id, seed=seed, cif=row["full_cif"], chain=row["full_chain"], context_rmsd=row["full_context_rmsd"], context_exact_frac=row["full_context_exact_frac"])
                    except Exception as exc:
                        emit("full_complex_failed", run_id=run_id, seed=seed, error_type=type(exc).__name__, error=json.dumps(str(exc)[:300]))
                    row["seconds"] = round(time.time() - t0, 1)
                    seed_results.append({"seed": seed, "status": row["status"], "cif_path": result["cif_path"], "final_cif_path": cif_path, "confidence": result.get("confidence", {}), "resumed": bool(result.get("resumed", False)), "context_rmsd_pre_stamp": pose["context_rmsd_pre_stamp"], "context_rmsd_final": pose["context_rmsd_final"]})
                    emit("seed", run_id=run_id, seed=seed, status=row["status"], resumed=bool(result.get("resumed", False)), context_rmsd_pre_stamp=round(pose["context_rmsd_pre_stamp"], 4), context_rmsd_final=round(pose["context_rmsd_final"], 6), n_context_atoms=pose["n_context_atoms"], n_free_atoms=pose["n_free_atoms"], seconds=row["seconds"], cif=row["cif"])
                except Exception as exc:
                    row["seconds"] = round(time.time() - t0, 1)
                    seed_failures.append({"seed": seed, "status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
                    emit("seed_failed", run_id=run_id, seed=seed, error_type=type(exc).__name__)
                    if STOP_ON_SEED_FAILURE:
                        raise
                rows[(run_id, seed)] = row
                write_summary(summary_path, rows)
            n_ok = sum(1 for s in seed_results if s["status"] == "done")
            run_status = "complete" if n_ok == len(seeds) else "partial"
            run_summary = {"schema_version": CHECKPOINT_SCHEMA_VERSION, "status": run_status, "run_id": run_id, "job": record, "template_rcsb": triplet["template_rcsb"], "binder_id": triplet["binder_id"], "free_chain_names": list(final_state.get("free_chain_names", [])), "free_sequence_lengths": {k: len(v) for k, v in final_state.get("free_sequences", {}).items()}, "anchor_chain_ids": triplet.get("anchor_chain_ids"), "anchor_chain_alignment": triplet.get("_anchor_alignment_by_chain", {}), "constraint_report": final_state.get("constraint_report", {}), "phase1": {"cif_path": phase1_result["cif_path"], "confidence": phase1_result.get("confidence", {}), "resumed": bool(phase1_result.get("resumed", False)), "radius": initial_state["initial_radius"]}, "iterations": iteration_log, "seeds": seed_results, "seed_failures": seed_failures, "expected_final_seeds": len(seeds), "completed_final_seeds": n_ok, "output_dir": final_state["output_dir"], "drive_output": final_state["drive_output"], "seconds": round(time.time() - t_run, 1), "updated_at": _now_string()}
            _save_run_summary(json.loads(json.dumps(run_summary, default=str)), final_state)
            status_records.append({"run_id": run_id, "status": run_status, "completed_final_seeds": n_ok, "expected_final_seeds": len(seeds)})
            emit("run_done", run_id=run_id, status=run_status, seeds_done=n_ok, seeds_expected=len(seeds), seconds=round(time.time() - t_run, 1))
        except Exception as exc:
            _write_condition_failure(run_id, exc)
            status_records.append({"run_id": run_id, "status": "condition_failed", "completed_final_seeds": 0, "expected_final_seeds": len(seeds), "error_type": type(exc).__name__, "error": str(exc)})
            emit("run_failed", run_id=run_id, error_type=type(exc).__name__, error=json.dumps(str(exc)[:500]))
            if STOP_ON_CONDITION_FAILURE:
                raise
        finally:
            if model_net is not None:
                del model_net
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
    with open(os.path.join(out, "run_status.json"), "w") as f:
        json.dump(status_records, f, indent=1)
    write_summary(summary_path, rows)
    failed = sum(1 for r in status_records if r["status"] not in ("complete", "complete_skipped"))
    emit("done", jobs=len(triplets), failed=failed, summary=summary_path)
    return 1 if failed else 0
