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
from riboltz2.structure import build_template_chain, chain_sequence, infer_mol_type, load_all_template_coords, safe_single_char_ids
from riboltz2.constraints import build_all_constraints


def set_all_seeds(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def copy_flat_files(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        src = os.path.join(src_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dir, name))


def coords_to_cif(coords, struct_data, out_path):
    structure = gemmi.Structure()
    model = gemmi.Model('1')
    chains_data = struct_data['chains']
    residues_data = struct_data['residues']
    atoms_data = struct_data['atoms']
    for chain_data in chains_data:
        chain_name = str(chain_data['name']).strip()
        chain = gemmi.Chain(chain_name)
        res_start = int(chain_data['res_idx'])
        res_count = int(chain_data['res_num'])
        for ri in range(res_count):
            res_data = residues_data[res_start + ri]
            res_name = str(res_data['name']).strip()
            res_num = int(res_data['res_idx']) + 1
            atom_start = int(res_data['atom_idx'])
            atom_count = int(res_data['atom_num'])
            residue = gemmi.Residue()
            residue.name = res_name
            residue.seqid = gemmi.SeqId(str(res_num))
            for ai in range(atom_count):
                atom_data = atoms_data[atom_start + ai]
                atom = gemmi.Atom()
                atom.name = str(atom_data['name']).strip()
                atom.element = gemmi.Element(atom.name[0] if atom.name else 'C')
                x, y, z = coords[atom_start + ai]
                if np.isnan(x) or np.isnan(y) or np.isnan(z):
                    x, y, z = (0.0, 0.0, 0.0)
                atom.pos = gemmi.Position(float(x), float(y), float(z))
                atom.occ = 1.0
                atom.b_iso = 30.0
                residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
    structure.spacegroup_hm = 'P 1'
    structure.make_mmcif_document().write_file(str(out_path))


def extract_chain_ca_coords(cif_path, chain_name):
    st = gemmi.read_structure(str(cif_path))
    for chain in st[0]:
        if chain.name == chain_name:
            cas = []
            for res in chain:
                for atom in res:
                    if atom.name.strip() == 'CA':
                        cas.append([atom.pos.x, atom.pos.y, atom.pos.z])
            return np.array(cas, dtype=np.float32) if cas else None
    return None


def get_output_coords(out):
    if 'coords' in out:
        coords = out['coords']
    elif 'sample_atom_coords' in out:
        coords = out['sample_atom_coords']
    else:
        raise KeyError(f'error=no_coordinate_tensor out_keys={list(out.keys())}')
    if isinstance(coords, torch.Tensor):
        coords = coords.detach().cpu().numpy()
    coords_flat = coords[0] if coords.ndim == 3 else coords
    return (coords, coords_flat)


def summarize_confidence(out):
    summary = {}
    for key in ['plddt', 'ptm', 'iptm']:
        if key not in out:
            continue
        val = out[key]
        if isinstance(val, torch.Tensor):
            val = val.detach().cpu().numpy()
        try:
            summary[key] = float(np.nanmean(val))
        except Exception:
            pass
    return summary


def prepare_boltz_cache():
    from boltz.main import download_boltz2
    cache = Path(os.path.expanduser(BOLTZ_CACHE))
    cache.mkdir(exist_ok=True)
    download_boltz2(cache)
    mol_dir = cache / 'mols'
    return (cache, mol_dir)


def process_boltz_job(yaml_path, out_dir, mol_dir):
    from boltz.main import process_inputs, BoltzProcessedInput
    from boltz.data.types import Manifest
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    out_dir = Path(out_dir)
    process_inputs(data=[Path(yaml_path)], out_dir=out_dir, ccd_path=mol_dir, mol_dir=mol_dir, msa_server_url=MSA_SERVER_URL, msa_pairing_strategy='greedy', use_msa_server=True, boltz2=True)
    manifest = Manifest.load(out_dir / 'processed' / 'manifest.json')
    processed_dir = out_dir / 'processed'
    processed = BoltzProcessedInput(manifest=manifest, targets_dir=processed_dir / 'structures', msa_dir=processed_dir / 'msa', constraints_dir=processed_dir / 'constraints' if (processed_dir / 'constraints').exists() else None, template_dir=processed_dir / 'templates' if (processed_dir / 'templates').exists() else None)
    data_module = Boltz2InferenceDataModule(manifest=processed.manifest, target_dir=processed.targets_dir, msa_dir=processed.msa_dir, mol_dir=mol_dir, num_workers=0, constraints_dir=processed.constraints_dir, template_dir=processed.template_dir)
    struct_npz = list((out_dir / 'processed' / 'structures').glob('*.npz'))[0]
    struct_data = np.load(struct_npz, allow_pickle=True)
    return (data_module, struct_data)


def load_boltz2_model(triplet, cache):
    from boltz.main import Boltz2DiffusionParams, PairformerArgsV2, MSAModuleArgs, BoltzSteeringParams
    from boltz.model.models.boltz2 import Boltz2
    diffusion_params = Boltz2DiffusionParams()
    pairformer_args = PairformerArgsV2()
    msa_args = MSAModuleArgs(use_paired_feature=True)
    steering_args = BoltzSteeringParams()
    steering_args.fk_steering = bool(triplet.get('fk_steering', True))
    steering_args.physical_guidance_update = bool(triplet.get('physical_guidance_update', True))
    steering_args.contact_guidance_update = bool(triplet.get('contact_guidance_update', True))
    if triplet.get('num_particles') is not None:
        steering_args.num_particles = int(triplet['num_particles'])
    predict_args = {'recycling_steps': int(triplet.get('recycling_steps', 3)), 'sampling_steps': int(triplet.get('sampling_steps', 500)), 'diffusion_samples': int(triplet.get('diffusion_samples', 1)), 'max_parallel_samples': int(triplet.get('max_parallel_samples', 1)), 'write_confidence_summary': True, 'write_full_pae': True, 'write_full_pde': False}
    checkpoint = Path(cache) / 'boltz2_conf.ckpt'
    try:
        model_net = Boltz2.load_from_checkpoint(checkpoint, strict=True, predict_args=predict_args, map_location='cpu', diffusion_process_args=asdict(diffusion_params), ema=False, pairformer_args=asdict(pairformer_args), msa_args=asdict(msa_args), steering_args=asdict(steering_args))
    except RuntimeError as e:
        model_net = Boltz2.load_from_checkpoint(checkpoint, strict=False, predict_args=predict_args, map_location='cpu', diffusion_process_args=asdict(diffusion_params), ema=False, pairformer_args=asdict(pairformer_args), msa_args=asdict(msa_args), steering_args=asdict(steering_args))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_net = model_net.to(device)
    model_net.eval()
    if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(True)
    if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    return (model_net, device)


def build_template_and_job(triplet, full_model, kept, work_dir, free_sequences, phase_label):
    os.makedirs(work_dir, exist_ok=True)
    free_sequences = dict(free_sequences)
    free_chain_names = list(free_sequences.keys())
    binder_id = triplet['binder_id']
    anchor_chain_ids = list(triplet['anchor_chain_ids'])
    anchor_set = set(anchor_chain_ids)
    template_struct = gemmi.Structure()
    template_model = gemmi.Model('1')
    template_info = {}
    for idx, old_id in enumerate(anchor_chain_ids):
        if old_id not in kept:
            raise RuntimeError(f'error=anchor_chain_not_kept old_id={old_id}')
        new_id = f'P{idx + 1}'
        new_chain, orig2tpl, tpl2orig, res_list = build_template_chain(new_id, full_model[old_id], keep_residues=kept[old_id])
        if not res_list:
            raise RuntimeError(f'error=anchor_chain_empty old_id={old_id}')
        template_model.add_chain(new_chain)
        seq = chain_sequence(new_chain)
        anchor_alignment = (triplet.get('_anchor_alignment_by_chain') or {}).get(old_id, {})
        template_info[new_id] = {'orig_id': old_id, 'new_id': new_id, 'is_anchor': True, 'seq': seq, 'mol_type': infer_mol_type(seq), 'orig2tpl': orig2tpl, 'tpl2orig': tpl2orig, 'res_list': res_list, 'n_res': len(res_list), 'anchor_alignment': anchor_alignment}
    context_orig_ids = [cid for cid in sorted(kept.keys()) if cid not in anchor_set]
    reserved_ids = set(free_chain_names) | {'P'}
    context_ids = safe_single_char_ids(len(context_orig_ids), reserved=reserved_ids)
    for new_id, old_id in zip(context_ids, context_orig_ids):
        new_chain, orig2tpl, tpl2orig, res_list = build_template_chain(new_id, full_model[old_id], keep_residues=kept[old_id])
        if not res_list:
            continue
        template_model.add_chain(new_chain)
        seq = chain_sequence(new_chain)
        if len(seq) < 3:
            continue
        template_info[new_id] = {'orig_id': old_id, 'new_id': new_id, 'is_anchor': False, 'seq': seq, 'mol_type': infer_mol_type(seq), 'orig2tpl': orig2tpl, 'tpl2orig': tpl2orig, 'res_list': res_list, 'n_res': len(res_list)}
    template_struct.add_model(template_model)
    template_struct.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
    template_struct.spacegroup_hm = 'P 1'
    template_path = os.path.join(work_dir, 'template.cif')
    template_struct.make_mmcif_document().write_file(template_path)
    if all((len(ch.name) == 1 for ch in template_model)):
        template_struct.write_pdb(template_path.replace('.cif', '.pdb'))
    template_coords, template_atom_info, template_chain_names, template_lookup = load_all_template_coords(template_path)
    job = {'version': 1, 'sequences': []}
    for cid, seq in free_sequences.items():
        job['sequences'].append({'protein': {'id': cid, 'sequence': seq}})
    for new_id, info in template_info.items():
        seq = info['seq']
        if len(seq) < 3:
            continue
        mol_type = info['mol_type']
        job['sequences'].append({mol_type: {'id': new_id, 'sequence': seq}, 'templates': [{'cif': os.path.abspath(template_path), 'chain_id': new_id, 'template_id': new_id, 'force': True, 'threshold': 1.0}]})
    constraints, constraint_report = build_all_constraints(triplet, template_info, free_sequences=free_sequences)
    job['constraints'] = constraints
    yaml_path = os.path.join(work_dir, 'job.yaml')
    with open(yaml_path, 'w') as f:
        yaml.safe_dump(job, f, sort_keys=False)
    return {'triplet': triplet, 'phase_label': phase_label, 'work_dir': work_dir, 'template_path': template_path, 'yaml_path': yaml_path, 'template_info': template_info, 'template_coords': template_coords, 'template_atom_info': template_atom_info, 'template_chain_names': template_chain_names, 'template_lookup': template_lookup, 'constraint_report': constraint_report, 'free_chain_names': free_chain_names}
