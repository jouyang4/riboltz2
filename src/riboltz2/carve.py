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


def kabsch_align(P, Q):
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    P0 = P - p_mean
    Q0 = Q - q_mean
    C = P0.T @ Q0
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(Wt.T @ V.T))
    D = np.diag([1.0, 1.0, d])
    R = Wt.T @ D @ V.T
    t = q_mean - R @ p_mean
    return (R, t)


def extract_free_and_context_coords(pred_coords_flat, struct_data, template_lookup, template_coords, free_chain_names):
    atoms_sd = struct_data['atoms']
    residues_sd = struct_data['residues']
    chains_sd = struct_data['chains']
    free_chain_names = set(free_chain_names)
    free_coords = {cn: [] for cn in free_chain_names}
    context_pred = []
    context_tpl = []
    for chain_data in chains_sd:
        chain_name = str(chain_data['name']).strip()
        res_start = int(chain_data['res_idx'])
        res_num_total = int(chain_data['res_num'])
        for res_offset in range(res_num_total):
            res_idx = res_start + res_offset
            res_data = residues_sd[res_idx]
            atom_start = int(res_data['atom_idx'])
            atom_num = int(res_data['atom_num'])
            res_num = int(res_data['res_idx']) + 1
            for ai in range(atom_num):
                atom_idx = atom_start + ai
                x, y, z = pred_coords_flat[atom_idx]
                if np.isnan(x) or np.isnan(y) or np.isnan(z):
                    continue
                if chain_name in free_chain_names:
                    free_coords[chain_name].append([x, y, z])
                else:
                    atom_data = atoms_sd[atom_idx]
                    atom_name = str(atom_data['name']).strip()
                    key = (chain_name, res_num, atom_name)
                    if key in template_lookup:
                        context_pred.append([x, y, z])
                        context_tpl.append(template_coords[template_lookup[key]])
    for cn in free_chain_names:
        free_coords[cn] = np.array(free_coords[cn], dtype=np.float64) if free_coords[cn] else np.zeros((0, 3), dtype=np.float64)
    return (free_coords, np.array(context_pred, dtype=np.float64), np.array(context_tpl, dtype=np.float64))


def carve_shell(target_atoms_by_chain, full_model, radius):
    dummy_cell = gemmi.UnitCell(1000, 1000, 1000, 90, 90, 90)
    ns = gemmi.NeighborSearch(full_model, dummy_cell, float(radius))
    ns.populate()
    kept = {}
    for atoms_arr in target_atoms_by_chain.values():
        for xyz in atoms_arr:
            pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
            for mark in ns.find_atoms(pos, '\x00', radius=float(radius)):
                cra = mark.to_cra(full_model)
                kept.setdefault(cra.chain.name, set()).add(cra.residue.seqid.num)
    return kept


def force_include_chain_residues(kept, full_model, chain_specs):
    for chain_id, res_filter in chain_specs.items():
        try:
            chain = full_model[chain_id]
        except Exception:
            continue
        kept.setdefault(chain_id, set())
        for res in chain:
            rn = res.seqid.num
            if res_filter is None:
                kept[chain_id].add(rn)
            elif isinstance(res_filter, tuple) and len(res_filter) == 2:
                if res_filter[0] <= rn <= res_filter[1]:
                    kept[chain_id].add(rn)
            elif rn in set(res_filter):
                kept[chain_id].add(rn)
    return kept


def estimate_atom_count(kept, full_model, free_atom_estimate=0):
    atom_count = int(free_atom_estimate)
    for chain_id, res_nums in kept.items():
        try:
            chain = full_model[chain_id]
        except Exception:
            continue
        res_nums = set(res_nums)
        for res in chain:
            if res.seqid.num in res_nums:
                atom_count += sum((1 for _ in res))
    return atom_count


def adaptive_carve(target_atoms_by_chain, full_model, start_radius, force_specs, free_atom_estimate, atom_cap, radius_min, radius_step, max_tries, log_prefix):
    radius = float(start_radius)
    last = None
    for attempt in range(int(max_tries)):
        kept = carve_shell(target_atoms_by_chain, full_model, radius)
        kept = force_include_chain_residues(kept, full_model, force_specs)
        atom_count = estimate_atom_count(kept, full_model, free_atom_estimate)
        last = (kept, radius, atom_count, attempt + 1)
        if atom_count <= atom_cap:
            return last
        if radius - radius_step < radius_min:
            return last
        radius -= radius_step
    return last


def force_specs_for_triplet(triplet):
    include_range = triplet.get('anchor_include_range')
    specs = {cid: include_range for cid in triplet['anchor_chain_ids']}
    for cid, res_filter in (triplet.get('force_include_chains') or {}).items():
        specs[cid] = res_filter
    return specs


def _iter_chain_residue_filter(chain, res_filter):
    for res in chain:
        rn = int(res.seqid.num)
        if res_filter is None:
            yield res
        elif isinstance(res_filter, tuple) and len(res_filter) == 2:
            if int(res_filter[0]) <= rn <= int(res_filter[1]):
                yield res
        elif rn in set((int(x) for x in res_filter)):
            yield res


def _carve_center_specs_for_triplet(triplet):
    if triplet.get('carve_center_chains'):
        return dict(triplet['carve_center_chains'])
    include_range = triplet.get('anchor_include_range')
    return {cid: include_range for cid in triplet['anchor_chain_ids']}
