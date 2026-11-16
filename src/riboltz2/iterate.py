import os
import re
import gc
import sys
import csv
import json
import time
import site
import yaml
import math
import shutil
import random
import string
import traceback
import urllib.request
from pathlib import Path
from dataclasses import asdict
from copy import deepcopy
from Bio.Align import PairwiseAligner
import numpy as np
import gemmi
try:
    import torch
except ImportError:
    torch = None
from riboltz2.config import *
from riboltz2.structure import load_template_structure_and_resolve_anchor, resolve_free_protein_sequences, sanitize_id
from riboltz2.carve import _carve_center_specs_for_triplet, _iter_chain_residue_filter, adaptive_carve, extract_free_and_context_coords, force_specs_for_triplet, kabsch_align
from riboltz2.clamp import anchor_contact_centroid, create_clamp_mask_all_chains
from riboltz2.boltz_io import build_template_and_job, coords_to_cif, copy_flat_files, extract_chain_ca_coords, get_output_coords, process_boltz_job, set_all_seeds, summarize_confidence


def prepare_initial_state(triplet):
    run_id = sanitize_id(triplet['run_id'])
    work_dir = os.path.join(LOCAL_ROOT, run_id)
    output_dir = os.path.join(work_dir, 'output')
    drive_output = os.path.join(DRIVE_OUTPUT_BASE, run_id)
    if os.path.exists(work_dir) and bool(globals().get('OVERWRITE_EXISTING', False)):
        shutil.rmtree(work_dir)
    elif os.path.exists(work_dir) and bool(globals().get('RESUME', True)):
        pass
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(drive_output, exist_ok=True)
    free_sequences, anchor_seq = resolve_free_protein_sequences(triplet)
    binder_seq = free_sequences[triplet['binder_id']]
    cif_path, structure, full_model = load_template_structure_and_resolve_anchor(triplet, anchor_seq)
    center_specs = _carve_center_specs_for_triplet(triplet)
    anchor_atoms = {}
    for cid, res_filter in center_specs.items():
        arr = []
        try:
            chain = full_model[cid]
        except Exception as e:
            raise RuntimeError(f'error=carve_center_chain_missing cid={cid!r} template_rcsb={triplet["template_rcsb"]}') from e
        for res in _iter_chain_residue_filter(chain, res_filter):
            for atom in res:
                arr.append([atom.pos.x, atom.pos.y, atom.pos.z])
        if not arr:
            raise RuntimeError(f'error=carve_center_chain_empty cid={cid!r} res_filter={res_filter!r}')
        anchor_atoms[cid] = np.asarray(arr, dtype=np.float64)
    free_atom_estimate = max(1, sum((len(seq) * 8 for seq in free_sequences.values())))
    kept, final_radius, atom_count, tries = adaptive_carve(anchor_atoms, full_model, triplet.get('pocket_radius', 20.0), force_specs_for_triplet(triplet), free_atom_estimate, int(triplet.get('target_atom_cap', 16000)), float(triplet.get('radius_min', 8.0)), float(triplet.get('radius_step', 1.0)), int(triplet.get('radius_max_tries', 8)), log_prefix=run_id)
    phase1_dir = os.path.join(output_dir, 'phase1_job')
    state = build_template_and_job(triplet, full_model, kept, phase1_dir, free_sequences, 'phase1')
    state.update({'run_id': run_id, 'work_dir_root': work_dir, 'output_dir': output_dir, 'drive_output': drive_output, 'cif_path': cif_path, 'full_structure': structure, 'full_model': full_model, 'free_sequences': free_sequences, 'binder_seq': binder_seq, 'anchor_seq': anchor_seq, 'initial_radius': final_radius, 'initial_atom_count_estimate': atom_count, 'initial_carve_tries': tries})
    return state


def run_prediction(state, data_module, struct_data, model_net, device, seed, save_dir, label, use_free_init=True):
    triplet = state['triplet']
    set_all_seeds(seed)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    data_module.setup('predict')
    dataloader = data_module.predict_dataloader()
    out = None
    init_xyz = None
    if use_free_init and triplet.get('free_init_near_anchor', False):
        init_xyz = anchor_contact_centroid(state['template_coords'], state['template_lookup'], (state['constraint_report'].get('anchor_pocket') or {}).get('contacts') or (state['constraint_report'].get('cue2_smr_mrna_bias') or {}).get('target_contacts') or [])
        if init_xyz is not None:
            pass
    for batch_idx, batch in enumerate(dataloader):
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        total_atoms = int(batch['atom_pad_mask'].sum().item())
        if bool(triplet.get('hard_clamp', True)):
            cc, cm, free_atom_indices, fic, fim = create_clamp_mask_all_chains(batch, state['template_coords'], state['template_lookup'], struct_data, state['template_chain_names'], free_chain_names=state['free_chain_names'], free_init_anchor_xyz=init_xyz)
            batch['clamp_coords'] = cc
            batch['clamp_mask'] = cm
            if fic is not None:
                batch['free_init_coords'] = fic
                batch['free_init_mask'] = fim
            clamped_atoms = int(cm.sum().item())
        else:
            clamped_atoms = 0
        with torch.no_grad():
            try:
                out = model_net.predict_step(batch, batch_idx)
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    torch.cuda.empty_cache()
                    gc.collect()
                    raise RuntimeError(f'error=out_of_memory label={label}') from e
                raise
        break
    if out is None:
        raise RuntimeError(f'error=prediction_no_output label={label}')
    coords_raw, coords_flat = get_output_coords(out)
    confidence = summarize_confidence(out)
    os.makedirs(save_dir, exist_ok=True)
    cif_path = os.path.join(save_dir, f'{label}.cif')
    coords_to_cif(coords_flat, struct_data, cif_path)
    np.save(os.path.join(save_dir, 'coords.npy'), coords_raw)
    for key in ['plddt', 'ptm', 'iptm', 'pae']:
        if key in out:
            val = out[key]
            if isinstance(val, torch.Tensor):
                val = val.detach().cpu().numpy()
            np.save(os.path.join(save_dir, f'{key}.npy'), val)
    for chain_name in state['free_chain_names']:
        ca = extract_chain_ca_coords(cif_path, chain_name)
        if ca is not None:
            np.save(os.path.join(save_dir, f'{chain_name.lower()}_ca.npy'), ca)
    with open(os.path.join(save_dir, 'confidence_summary.json'), 'w') as f:
        json.dump(confidence, f, indent=2)
    drive_dir = os.path.join(state['drive_output'], os.path.relpath(save_dir, state['output_dir']))
    copy_flat_files(save_dir, drive_dir)
    del out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return {'label': label, 'seed': int(seed), 'save_dir': save_dir, 'cif_path': cif_path, 'coords_raw': coords_raw, 'coords_flat': coords_flat, 'confidence': confidence}


def build_iteration_state(prev_state, kept, iter_num, mol_dir):
    triplet = prev_state['triplet']
    iter_dir = os.path.join(prev_state['output_dir'], f'iter_{iter_num}_job')
    state = build_template_and_job(triplet, prev_state['full_model'], kept, iter_dir, prev_state['free_sequences'], f'iter_{iter_num}')
    state.update({'run_id': prev_state['run_id'], 'work_dir_root': prev_state['work_dir_root'], 'output_dir': prev_state['output_dir'], 'drive_output': prev_state['drive_output'], 'cif_path': prev_state['cif_path'], 'full_structure': prev_state['full_structure'], 'full_model': prev_state['full_model'], 'free_sequences': prev_state['free_sequences'], 'binder_seq': prev_state['binder_seq'], 'anchor_seq': prev_state.get('anchor_seq')})
    data_module, struct_data = process_boltz_job(state['yaml_path'], iter_dir, mol_dir)
    state['data_module'] = data_module
    state['struct_data'] = struct_data
    return state


def run_short_iterations(initial_state, phase1_result, model_net, device, mol_dir):
    triplet = initial_state['triplet']
    n_iterations = int(triplet.get('n_iterations', 1))
    if n_iterations <= 0:
        return (initial_state, [])
    prev_state = initial_state
    prev_coords = phase1_result['coords_flat']
    prev_struct_data = initial_state['struct_data']
    iteration_log = []
    final_state = initial_state
    for pass_idx in range(1, n_iterations + 1):
        iter_num = pass_idx + 1
        free_coords, ctx_pred, ctx_tpl = extract_free_and_context_coords(prev_coords, prev_struct_data, prev_state['template_lookup'], prev_state['template_coords'], prev_state['free_chain_names'])
        if len(ctx_pred) < 50:
            raise RuntimeError(f'error=too_few_context_atoms ctx_pred={len(ctx_pred)}')
        R, t = kabsch_align(ctx_pred, ctx_tpl)
        aligned_ctx = (R @ ctx_pred.T).T + t
        rmsd = float(np.sqrt(np.mean(np.sum((aligned_ctx - ctx_tpl) ** 2, axis=1))))
        target_atoms = {}
        for chain_name in prev_state['free_chain_names']:
            arr = free_coords.get(chain_name, np.zeros((0, 3)))
            if len(arr) == 0:
                continue
            target_atoms[chain_name] = (R @ arr.T).T + t
        if not target_atoms:
            raise RuntimeError('error=no_free_chain_atoms')
        free_atom_estimate = sum((len(v) for v in free_coords.values()))
        kept, final_radius, atom_count, tries = adaptive_carve(target_atoms, initial_state['full_model'], triplet.get('iter_pocket_radius', 15.0), force_specs_for_triplet(triplet), free_atom_estimate, int(triplet.get('target_atom_cap', 16000)), float(triplet.get('radius_min', 8.0)), float(triplet.get('radius_step', 1.0)), int(triplet.get('radius_max_tries', 8)), log_prefix=initial_state['run_id'])
        iter_state = build_iteration_state(prev_state, kept, iter_num, mol_dir)
        iteration_log.append({'iter_num': iter_num, 'pass_idx': pass_idx, 'kabsch_rmsd': rmsd, 'radius': final_radius, 'atom_count_estimate': atom_count, 'tries': tries, 'chains': sorted(kept.keys()), 'n_chains': len(kept), 'n_residues': int(sum((len(v) for v in kept.values()))), 'constraint_report': iter_state['constraint_report']})
        final_state = iter_state
        if pass_idx < n_iterations:
            refine_dir = os.path.join(initial_state['output_dir'], f'iter_{iter_num}_refine')
            refine = run_prediction(iter_state, iter_state['data_module'], iter_state['struct_data'], model_net, device, seed=int(triplet.get('iter_seed', 777)), save_dir=refine_dir, label=f'iter_{iter_num}_refine', use_free_init=True)
            prev_state = iter_state
            prev_coords = refine['coords_flat']
            prev_struct_data = iter_state['struct_data']
    summary_path = os.path.join(initial_state['output_dir'], 'iteration_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(iteration_log, f, indent=2)
    shutil.copy2(summary_path, os.path.join(initial_state['drive_output'], 'iteration_summary.json'))
    return (final_state, iteration_log)


def _now_string():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def _prediction_required_files(label):
    return [f'{label}.cif', 'coords.npy', 'confidence_summary.json']


def _prediction_drive_dir(state, save_dir):
    rel = os.path.relpath(save_dir, state['output_dir'])
    return os.path.join(state['drive_output'], rel)


def _prediction_complete_in_dir(pred_dir, label, require_done=False):
    if not pred_dir or not os.path.isdir(pred_dir):
        return False
    done_path = os.path.join(pred_dir, 'DONE.json')
    if require_done and (not os.path.exists(done_path)):
        return False
    for name in _prediction_required_files(label):
        path = os.path.join(pred_dir, name)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return False
    try:
        arr = np.load(os.path.join(pred_dir, 'coords.npy'), mmap_mode='r')
        if arr.ndim not in (2, 3) or arr.shape[-1] != 3:
            return False
    except Exception:
        return False
    return True


def _copy_dir_files(src_dir, dst_dir):
    if not os.path.isdir(src_dir):
        return
    os.makedirs(dst_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        src = os.path.join(src_dir, name)
        dst = os.path.join(dst_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, dst)


def _write_json_both(local_dir, drive_dir, name, payload):
    os.makedirs(local_dir, exist_ok=True)
    os.makedirs(drive_dir, exist_ok=True)
    payload = dict(payload)
    payload.setdefault('timestamp', _now_string())
    for root in [local_dir, drive_dir]:
        with open(os.path.join(root, name), 'w') as f:
            json.dump(payload, f, indent=2)


def _mark_prediction_done(state, save_dir, label, seed, confidence=None):
    drive_dir = _prediction_drive_dir(state, save_dir)
    payload = {'schema_version': CHECKPOINT_SCHEMA_VERSION, 'status': 'done', 'run_id': state['run_id'], 'label': label, 'seed': int(seed), 'required_files': _prediction_required_files(label), 'confidence': confidence or {}}
    _write_json_both(save_dir, drive_dir, 'DONE.json', payload)
    failed_local = os.path.join(save_dir, 'FAILED.json')
    failed_drive = os.path.join(drive_dir, 'FAILED.json')
    for p in [failed_local, failed_drive]:
        if os.path.exists(p):
            os.remove(p)


def _mark_prediction_failed(state, save_dir, label, seed, exc):
    drive_dir = _prediction_drive_dir(state, save_dir)
    payload = {'schema_version': CHECKPOINT_SCHEMA_VERSION, 'status': 'failed', 'run_id': state['run_id'], 'label': label, 'seed': int(seed), 'error_type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc(limit=8)}
    _write_json_both(save_dir, drive_dir, 'FAILED.json', payload)


def _load_prediction_result_from_dir(pred_dir, state, save_dir, label, seed):
    coords_raw = np.load(os.path.join(pred_dir, 'coords.npy'))
    coords_flat = coords_raw[0] if coords_raw.ndim == 3 else coords_raw
    conf_path = os.path.join(pred_dir, 'confidence_summary.json')
    try:
        with open(conf_path) as f:
            confidence = json.load(f)
    except Exception:
        confidence = {}
    return {'label': label, 'seed': int(seed), 'save_dir': save_dir, 'cif_path': os.path.join(save_dir, f'{label}.cif'), 'coords_raw': coords_raw, 'coords_flat': coords_flat, 'confidence': confidence, 'resumed': True}


def _restore_prediction_if_available(state, save_dir, label, seed):
    if not bool(globals().get('RESUME', True)) or bool(globals().get('OVERWRITE_EXISTING', False)):
        return None
    drive_dir = _prediction_drive_dir(state, save_dir)
    candidates = [drive_dir]
    if bool(globals().get('TRUST_LOCAL_OUTPUTS', False)):
        candidates.append(save_dir)
    for pred_dir in candidates:
        if not _prediction_complete_in_dir(pred_dir, label, require_done=False):
            continue
        os.makedirs(save_dir, exist_ok=True)
        if os.path.abspath(pred_dir) != os.path.abspath(save_dir):
            _copy_dir_files(pred_dir, save_dir)
        result = _load_prediction_result_from_dir(save_dir, state, save_dir, label, seed)
        if not os.path.exists(os.path.join(drive_dir, 'DONE.json')):
            _mark_prediction_done(state, save_dir, label, seed, result.get('confidence', {}))
        return result
    failed_path = os.path.join(drive_dir, 'FAILED.json')
    if os.path.exists(failed_path) and (not bool(globals().get('RETRY_FAILED', True))):
        raise RuntimeError(f'error=previous_failure_retry_disabled label={label} failed_path={failed_path}')
    return None


def run_prediction_resumable(state, data_module, struct_data, model_net, device, seed, save_dir, label, use_free_init=True):
    existing = _restore_prediction_if_available(state, save_dir, label, seed)
    if existing is not None:
        return existing
    if bool(globals().get('OVERWRITE_EXISTING', False)):
        drive_dir = _prediction_drive_dir(state, save_dir)
        for d in [save_dir, drive_dir]:
            if os.path.isdir(d):
                shutil.rmtree(d)
    try:
        result = run_prediction(state, data_module, struct_data, model_net, device, seed=int(seed), save_dir=save_dir, label=label, use_free_init=use_free_init)
        _mark_prediction_done(state, save_dir, label, seed, result.get('confidence', {}))
        return result
    except Exception as exc:
        _mark_prediction_failed(state, save_dir, label, seed, exc)
        raise


def run_short_iterations_resumable(initial_state, phase1_result, model_net, device, mol_dir):
    triplet = initial_state['triplet']
    n_iterations = int(triplet.get('n_iterations', 1))
    if n_iterations <= 0:
        return (initial_state, [])
    prev_state = initial_state
    prev_coords = phase1_result['coords_flat']
    prev_struct_data = initial_state['struct_data']
    iteration_log = []
    final_state = initial_state
    for pass_idx in range(1, n_iterations + 1):
        iter_num = pass_idx + 1
        free_coords, ctx_pred, ctx_tpl = extract_free_and_context_coords(prev_coords, prev_struct_data, prev_state['template_lookup'], prev_state['template_coords'], prev_state['free_chain_names'])
        if len(ctx_pred) < 50:
            raise RuntimeError(f'error=too_few_context_atoms ctx_pred={len(ctx_pred)}')
        R, t = kabsch_align(ctx_pred, ctx_tpl)
        aligned_ctx = (R @ ctx_pred.T).T + t
        rmsd = float(np.sqrt(np.mean(np.sum((aligned_ctx - ctx_tpl) ** 2, axis=1))))
        target_atoms = {}
        for chain_name in prev_state['free_chain_names']:
            arr = free_coords.get(chain_name, np.zeros((0, 3)))
            if len(arr) == 0:
                continue
            target_atoms[chain_name] = (R @ arr.T).T + t
        if not target_atoms:
            raise RuntimeError('error=no_free_chain_atoms')
        free_atom_estimate = sum((len(v) for v in free_coords.values()))
        kept, final_radius, atom_count, tries = adaptive_carve(target_atoms, initial_state['full_model'], triplet.get('iter_pocket_radius', 15.0), force_specs_for_triplet(triplet), free_atom_estimate, int(triplet.get('target_atom_cap', 16000)), float(triplet.get('radius_min', 8.0)), float(triplet.get('radius_step', 1.0)), int(triplet.get('radius_max_tries', 8)), log_prefix=initial_state['run_id'])
        iter_state = build_iteration_state(prev_state, kept, iter_num, mol_dir)
        iteration_log.append({'iter_num': iter_num, 'pass_idx': pass_idx, 'kabsch_rmsd': rmsd, 'radius': final_radius, 'atom_count_estimate': atom_count, 'tries': tries, 'chains': sorted(kept.keys()), 'n_chains': len(kept), 'n_residues': int(sum((len(v) for v in kept.values()))), 'constraint_report': iter_state['constraint_report']})
        final_state = iter_state
        if pass_idx < n_iterations:
            refine_dir = os.path.join(initial_state['output_dir'], f'iter_{iter_num}_refine')
            refine = run_prediction_resumable(iter_state, iter_state['data_module'], iter_state['struct_data'], model_net, device, seed=int(triplet.get('iter_seed', 777)), save_dir=refine_dir, label=f'iter_{iter_num}_refine', use_free_init=True)
            prev_state = iter_state
            prev_coords = refine['coords_flat']
            prev_struct_data = iter_state['struct_data']
    summary_path = os.path.join(initial_state['output_dir'], 'iteration_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(iteration_log, f, indent=2)
    shutil.copy2(summary_path, os.path.join(initial_state['drive_output'], 'iteration_summary.json'))
    return (final_state, iteration_log)


def _expected_seed_drive_cif(run_id, seed):
    return os.path.join(DRIVE_OUTPUT_BASE, run_id, 'final_seeds', f'seed_{int(seed)}', f'seed_{int(seed)}.cif')


def _expected_seed_drive_done(run_id, seed):
    return os.path.join(DRIVE_OUTPUT_BASE, run_id, 'final_seeds', f'seed_{int(seed)}', 'DONE.json')


def _seed_complete_on_drive(run_id, seed):
    pred_dir = os.path.join(DRIVE_OUTPUT_BASE, run_id, 'final_seeds', f'seed_{int(seed)}')
    return _prediction_complete_in_dir(pred_dir, f'seed_{int(seed)}', require_done=False)


def _load_complete_run_summary_if_available(triplet):
    if not bool(globals().get('RESUME', True)) or bool(globals().get('OVERWRITE_EXISTING', False)):
        return None
    run_id = sanitize_id(triplet['run_id'])
    summary_path = os.path.join(DRIVE_OUTPUT_BASE, run_id, 'run_summary.json')
    if not os.path.exists(summary_path):
        return None
    seeds = list(triplet.get('seeds', SEEDS_20))[:int(triplet.get('n_seeds', 20))]
    if not all((_seed_complete_on_drive(run_id, seed) for seed in seeds)):
        return None
    try:
        with open(summary_path) as f:
            summary = json.load(f)
    except Exception:
        return None
    summary['status'] = 'complete'
    summary['resumed_from_drive_summary'] = True
    return summary


def _write_condition_failure(run_id, exc):
    local_dir = os.path.join(LOCAL_ROOT, run_id, 'output')
    drive_dir = os.path.join(DRIVE_OUTPUT_BASE, run_id)
    payload = {'schema_version': CHECKPOINT_SCHEMA_VERSION, 'status': 'failed', 'run_id': run_id, 'error_type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc(limit=12)}
    _write_json_both(local_dir, drive_dir, 'CONDITION_FAILED.json', payload)


def _save_run_summary(run_summary, final_state):
    summary_path = os.path.join(final_state['output_dir'], 'run_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(run_summary, f, indent=2)
    shutil.copy2(summary_path, os.path.join(final_state['drive_output'], 'run_summary.json'))


def _resolve_seed_cif_for_packaging(run_summary, seed_entry):
    seed = int(seed_entry['seed'])
    run_id = sanitize_id(run_summary['run_id'])
    candidates = [seed_entry.get('cif_path'), _expected_seed_drive_cif(run_id, seed)]
    for path in candidates:
        if path and os.path.exists(path) and (os.path.getsize(path) > 0):
            return path
    return None
