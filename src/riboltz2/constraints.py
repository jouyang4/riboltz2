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


def _resolve_anchor_contacts_from_triplet(triplet, template_info, contact_uniprot=None, contact_orig=None, contact_tpl=None):
    contacts = []
    anchor_infos = [info for info in template_info.values() if info.get('is_anchor')]
    if not anchor_infos:
        raise RuntimeError('error=no_anchor_chain_in_template')
    contact_uniprot = contact_uniprot if contact_uniprot is not None else triplet.get('anchor_contact_uniprot_residues')
    contact_orig = contact_orig if contact_orig is not None else triplet.get('anchor_contact_orig_residues')
    contact_tpl = contact_tpl if contact_tpl is not None else triplet.get('anchor_contact_template_residues')
    for info in anchor_infos:
        if contact_uniprot:
            u2orig = (info.get('anchor_alignment') or {}).get('uniprot_to_orig_resnum', {})
            for u_num in contact_uniprot:
                orig_num = u2orig.get(int(u_num))
                if orig_num is not None and int(orig_num) in info['orig2tpl']:
                    contacts.append([info['new_id'], int(info['orig2tpl'][int(orig_num)])])
        if not contacts and contact_orig:
            for orig_num in contact_orig:
                if int(orig_num) in info['orig2tpl']:
                    contacts.append([info['new_id'], int(info['orig2tpl'][int(orig_num)])])
        if not contacts and contact_tpl:
            for tpl_num in contact_tpl:
                if 1 <= int(tpl_num) <= info['n_res']:
                    contacts.append([info['new_id'], int(tpl_num)])
    return (contacts, anchor_infos)


def build_anchor_pocket_constraint(triplet, template_info):
    if not triplet.get('anchor_pocket_enabled', False):
        return ([], {'enabled': False, 'reason': 'anchor_pocket_enabled is False', 'binder': triplet['binder_id']})
    binder_id = triplet['binder_id']
    contacts, anchor_infos = _resolve_anchor_contacts_from_triplet(triplet, template_info)
    if len(contacts) < 2:
        info = anchor_infos[0]
        n = int(info['n_res'])
        fallback = sorted(set([max(1, int(round(n * 0.25))), max(1, int(round(n * 0.5))), max(1, int(round(n * 0.7))), max(1, int(round(n * 0.9)))]))
        contacts = [[info['new_id'], r] for r in fallback if 1 <= r <= n]
    if len(contacts) < 2:
        raise RuntimeError(f'error=pocket_contacts_lt_2 anchor_name={triplet["anchor_name"]}')
    constraints = [{'pocket': {'binder': binder_id, 'contacts': contacts, 'max_distance': float(triplet.get('lax_pocket_dist', 20.0)), 'force': bool(triplet.get('pocket_force', False))}}]
    return (constraints, {'enabled': True, 'binder': binder_id, 'anchor_name': triplet['anchor_name'], 'contacts': contacts, 'contact_uniprot_residues': triplet.get('anchor_contact_uniprot_residues'), 'resolved_anchor_chain_ids': list(triplet.get('anchor_chain_ids') or []), 'anchor_alignment_by_chain': triplet.get('_anchor_alignment_by_chain', {}), 'max_distance': float(triplet.get('lax_pocket_dist', 20.0)), 'force': bool(triplet.get('pocket_force', False))})


def build_smr_mrna_bias_constraints(triplet, template_info):
    cfg = triplet.get('cue2_smr_mrna_bias')
    if not cfg:
        return ([], {'enabled': False})
    binder_id = triplet['binder_id']
    binder_residues = [int(x) for x in cfg.get('binder_residues', [])]
    if not binder_residues:
        raise ValueError('error=bias_missing_binder_residues')
    target_contacts, _anchor_infos = _resolve_anchor_contacts_from_triplet(triplet, template_info, contact_uniprot=cfg.get('target_contact_uniprot_residues'), contact_orig=cfg.get('target_contact_orig_residues'), contact_tpl=cfg.get('target_contact_template_residues'))
    if len(target_contacts) < 1:
        raise RuntimeError('error=bias_target_contacts_unresolved')
    pair_mode = str(cfg.get('pair_mode', 'paired')).lower()
    if pair_mode == 'paired':
        if len(target_contacts) != len(binder_residues):
            raise RuntimeError(f'error=bias_paired_count_mismatch binder_residues={len(binder_residues)} target_contacts={len(target_contacts)}')
        pairs = list(zip(binder_residues, target_contacts))
    elif pair_mode == 'all_by_all':
        pairs = [(b, t) for b in binder_residues for t in target_contacts]
    else:
        raise ValueError(f'error=bias_unknown_pair_mode pair_mode={pair_mode!r}')
    constraints = []
    max_distance = float(cfg.get('max_distance', 12.0))
    force = bool(cfg.get('force', True))
    for binder_res, target in pairs:
        constraints.append({'contact': {'token1': [binder_id, int(binder_res)], 'token2': [target[0], int(target[1])], 'max_distance': max_distance, 'force': force}})
    return (constraints, {'enabled': True, 'kind': 'binder_anchor_contact_bias', 'binder_chain': binder_id, 'binder_residues': binder_residues, 'target_contacts': target_contacts, 'target_contact_uniprot_residues': cfg.get('target_contact_uniprot_residues'), 'pair_mode': pair_mode, 'max_distance': max_distance, 'force': force, 'n_contact_constraints': len(constraints), 'contact_pairs': [{'binder': [binder_id, b], 'target': [t[0], int(t[1])]} for b, t in pairs]})


_THREE_TO_ONE = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'HSD': 'H', 'HSE': 'H', 'HSP': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'MSE': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'SEC': 'U', 'PYL': 'O', 'ASX': 'B', 'GLX': 'Z', 'UNK': 'X'}


def _resname_to_one_letter(resname):
    return _THREE_TO_ONE.get(str(resname).upper().strip(), 'X')


def _template_chain_candidates(template_info, preferred_orig_chain=None, candidate_orig_chains=None):
    infos = list(template_info.values())
    ordered = []
    wanted = []
    if preferred_orig_chain is not None:
        wanted.append(str(preferred_orig_chain))
    wanted.extend((str(x) for x in candidate_orig_chains or []))
    seen_new = set()
    for orig in wanted:
        for info in infos:
            if str(info.get('orig_id')) == orig and info.get('new_id') not in seen_new:
                ordered.append(info)
                seen_new.add(info.get('new_id'))
    for info in infos:
        if info.get('new_id') not in seen_new:
            ordered.append(info)
            seen_new.add(info.get('new_id'))
    return ordered


def _chain_sequence_records(chain_info):
    records = []
    for tpl, orig, name in chain_info.get('res_list', []):
        records.append({'tpl': int(tpl), 'orig': int(orig), 'resname': str(name).upper(), 'aa': _resname_to_one_letter(name)})
    return (records, ''.join((r['aa'] for r in records)))


def _motif_hint_distance(records, start_idx, motif_len, orig_hint):
    if not orig_hint or len(orig_hint) != motif_len:
        return 0
    return sum((abs(records[start_idx + j]['orig'] - int(orig_hint[j])) for j in range(motif_len)))


def _best_window_by_simple_alignment(records, seq, motif):
    motif_len = len(motif)
    if not records or motif_len == 0 or len(records) < motif_len:
        return None
    best = None
    for i in range(0, len(records) - motif_len + 1):
        frag = seq[i:i + motif_len]
        score = 0
        for a, b in zip(frag, motif):
            if a == b:
                score += 3
            elif a == 'X' or b == 'X':
                score -= 1
            else:
                score -= 2
        if motif_len >= 1 and frag[0] == motif[0]:
            score += 1
        if motif_len >= 2 and frag[1] == motif[1]:
            score += 1
        cand = {'start': i, 'fragment': frag, 'score': score, 'match_type': 'approximate_sequence_window'}
        if best is None or cand['score'] > best['score']:
            best = cand
    return best


def _resolve_HI_motif_by_sequence(template_info, cfg):
    motif = re.sub('[^A-Z]', '', str(cfg.get('motif_sequence', 'HI')).upper())
    orig_hint = [int(x) for x in cfg.get('motif_orig_residue_hint', cfg.get('motif_orig_residues', []))]
    preferred_orig_chain = cfg.get('target_orig_chain', 'Cb')
    candidate_orig_chains = cfg.get('target_orig_chain_candidates', [])
    chain_candidates = _template_chain_candidates(template_info, preferred_orig_chain=preferred_orig_chain, candidate_orig_chains=candidate_orig_chains)
    scanned = []
    exact_hits = []
    approximate_hits = []
    for chain_info in chain_candidates:
        records, seq = _chain_sequence_records(chain_info)
        scanned.append({'orig_chain': chain_info.get('orig_id'), 'template_chain': chain_info.get('new_id'), 'n_res': len(records), 'sequence_contains_motif': motif in seq})
        if len(records) < len(motif) or not motif:
            continue
        for i in range(0, len(records) - len(motif) + 1):
            frag = seq[i:i + len(motif)]
            if frag == motif:
                exact_hits.append({'chain_info': chain_info, 'records': records, 'start': i, 'fragment': frag, 'match_type': 'exact_sequence_motif', 'hint_distance': _motif_hint_distance(records, i, len(motif), orig_hint), 'preferred_chain_penalty': 0 if str(chain_info.get('orig_id')) == str(preferred_orig_chain) else 100000})
        if not exact_hits:
            approx = _best_window_by_simple_alignment(records, seq, motif)
            if approx is not None:
                approx.update({'chain_info': chain_info, 'records': records, 'hint_distance': _motif_hint_distance(records, approx['start'], len(motif), orig_hint), 'preferred_chain_penalty': 0 if str(chain_info.get('orig_id')) == str(preferred_orig_chain) else 100000})
                approximate_hits.append(approx)
    hits = exact_hits if exact_hits else approximate_hits
    if not hits:
        return (None, {'motif_sequence': motif, 'motif_orig_residue_hint': orig_hint, 'preferred_orig_chain': preferred_orig_chain, 'scanned_chains': scanned, 'match_type': 'not_found', 'warning': 'motif_not_resolved'})
    hits.sort(key=lambda h: (h.get('preferred_chain_penalty', 0), h.get('hint_distance', 0), -h.get('score', 9999)))
    hit = hits[0]
    chain_info = hit['chain_info']
    records = hit['records']
    start = int(hit['start'])
    motif_records = records[start:start + len(motif)]
    resolved = {'target_info': chain_info, 'target_new_id': chain_info['new_id'], 'motif_template_residues': [r['tpl'] for r in motif_records], 'motif_orig_residues': [r['orig'] for r in motif_records], 'motif_resnames': [r['resname'] for r in motif_records], 'motif_sequence_observed': ''.join((r['aa'] for r in motif_records)), 'match_type': hit['match_type'], 'match_score': hit.get('score'), 'hint_distance': hit.get('hint_distance'), 'target_orig_chain': chain_info.get('orig_id'), 'target_template_chain': chain_info.get('new_id'), 'preferred_orig_chain': preferred_orig_chain, 'scanned_chains': scanned, 'n_exact_hits': len(exact_hits)}
    if str(chain_info.get('orig_id')) != str(preferred_orig_chain):
        resolved['warning'] = f'preferred_orig_chain={preferred_orig_chain!r} selected_orig_chain={chain_info.get("orig_id")!r}'
    return (resolved, resolved)


def build_cue2_es10_HI_clamp_constraints(triplet, template_info):
    cfg = triplet.get('cue2_es10_HI_clamp')
    if not cfg:
        return ([], None)
    binder_id = triplet['binder_id']
    motif_resolution, motif_report = _resolve_HI_motif_by_sequence(template_info, cfg)
    if motif_resolution is None:
        report = {'enabled': False, 'skipped': True, 'reason': motif_report.get('warning', 'motif_not_found'), **motif_report}
        return ([], report)
    target_new_id = motif_resolution['target_new_id']
    motif_tpl = [int(x) for x in motif_resolution['motif_template_residues']]
    binder_residues = [int(x) for x in cfg.get('binder_residues', [122, 152])]
    max_distance = float(cfg.get('max_distance', 5.0))
    force = bool(cfg.get('force', True))
    pair_mode = str(cfg.get('pair_mode', 'all_by_all')).lower()
    if pair_mode == 'paired' and len(binder_residues) == len(motif_tpl):
        pairs = list(zip(binder_residues, motif_tpl))
    else:
        if pair_mode not in {'all_by_all', 'paired'}:
            pass
        elif pair_mode == 'paired':
            pass
        pair_mode = 'all_by_all'
        pairs = [(b_res, t_res) for b_res in binder_residues for t_res in motif_tpl]
    constraints = []
    for binder_res, target_tpl_res in pairs:
        constraints.append({'contact': {'token1': [binder_id, int(binder_res)], 'token2': [target_new_id, int(target_tpl_res)], 'max_distance': max_distance, 'force': force}})
    report = {'enabled': True, 'binder_chain': binder_id, 'binder_residues': binder_residues, 'pair_mode': pair_mode, 'max_distance': max_distance, 'force': force, 'n_contact_constraints': len(constraints), 'contact_pairs': [{'binder': [binder_id, b], 'target': [target_new_id, t]} for b, t in pairs], **motif_resolution}
    return (constraints, report)


def build_ubiquitinated_es7_constraints(triplet, template_info, free_sequences):
    if not triplet.get('include_ubiquitinated_es7', False):
        return ([], {'enabled': False})
    if 'Ub1' not in free_sequences or 'Ub2' not in free_sequences:
        raise RuntimeError('error=ub_free_chains_missing')
    ub1_len = len(free_sequences['Ub1'])
    ub2_len = len(free_sequences['Ub2'])
    if ub1_len != ub2_len:
        raise RuntimeError(f'error=ub_lengths_differ ub1_len={ub1_len} ub2_len={ub2_len}')
    if ub1_len < 76:
        raise RuntimeError(f'error=ub_truncated ub1_len={ub1_len}')
    es7_orig_chain = triplet.get('es7_orig_chain')
    candidates = [info for info in template_info.values() if info.get('orig_id') == es7_orig_chain]
    if not candidates:
        raise RuntimeError(f'error=es7_chain_not_in_template es7_orig_chain={es7_orig_chain!r}')
    es7_info = candidates[0]
    orig2tpl = es7_info['orig2tpl']
    chosen_orig = None
    chosen_res_name = None
    for candidate in [triplet.get('es7_ub_lys_primary', 83)] + list(triplet.get('es7_ub_lys_fallbacks', [])):
        candidate = int(candidate)
        if candidate not in orig2tpl:
            continue
        for tpl_num, orig_num, rname in es7_info['res_list']:
            if int(orig_num) == candidate:
                chosen_res_name = str(rname)
                break
        if chosen_res_name == 'LYS':
            chosen_orig = candidate
            break
    if chosen_orig is None:
        for tpl_num, orig_num, rname in es7_info['res_list']:
            if str(rname) == 'LYS' and 70 <= int(orig_num) <= 100:
                chosen_orig = int(orig_num)
                chosen_res_name = str(rname)
                break
    if chosen_orig is None:
        raise RuntimeError('error=es7_lysine_not_found')
    es7_chain = es7_info['new_id']
    es7_tpl = int(orig2tpl[int(chosen_orig)])
    constraints = [{'bond': {'atom1': [es7_chain, es7_tpl, 'NZ'], 'atom2': ['Ub1', ub1_len, 'C']}}, {'contact': {'token1': [es7_chain, es7_tpl], 'token2': ['Ub1', ub1_len], 'max_distance': 3.0, 'force': True}}, {'bond': {'atom1': ['Ub1', 63, 'NZ'], 'atom2': ['Ub2', ub2_len, 'C']}}, {'contact': {'token1': ['Ub1', 63], 'token2': ['Ub2', ub2_len], 'max_distance': 3.0, 'force': True}}]
    return (constraints, {'enabled': True, 'es7_original_chain': es7_orig_chain, 'es7_template_chain': es7_chain, 'es7_ubiquitination_site_orig': int(chosen_orig), 'es7_ubiquitination_site_template': es7_tpl, 'ubiquitin_chain_length': int(ub1_len), 'constraints': {'es7_K_to_Ub1_G76_bond': [[es7_chain, es7_tpl, 'NZ'], ['Ub1', ub1_len, 'C']], 'Ub1_K63_to_Ub2_G76_bond': [['Ub1', 63, 'NZ'], ['Ub2', ub2_len, 'C']]}})


def build_all_constraints(triplet, template_info, free_sequences=None):
    free_sequences = free_sequences or {}
    constraints = []
    report = {'anchor_pocket': None, 'cue2_smr_mrna_bias': None, 'cue2_es10_HI_clamp': None, 'ubiquitinated_es7': None}
    anchor_constraints, anchor_report = build_anchor_pocket_constraint(triplet, template_info)
    constraints.extend(anchor_constraints)
    report['anchor_pocket'] = anchor_report
    smr_constraints, smr_report = build_smr_mrna_bias_constraints(triplet, template_info)
    constraints.extend(smr_constraints)
    report['cue2_smr_mrna_bias'] = smr_report
    clamp_constraints, clamp_report = build_cue2_es10_HI_clamp_constraints(triplet, template_info)
    constraints.extend(clamp_constraints)
    report['cue2_es10_HI_clamp'] = clamp_report or {'enabled': False}
    ub_constraints, ub_report = build_ubiquitinated_es7_constraints(triplet, template_info, free_sequences)
    constraints.extend(ub_constraints)
    report['ubiquitinated_es7'] = ub_report
    generic_constraints, generic_report = build_generic_constraints(triplet, template_info, free_sequences)
    constraints.extend(generic_constraints)
    report['generic'] = generic_report
    report['n_total_constraints'] = len(constraints)
    return (constraints, report)


def _site_chain_id(triplet, chain_id):
    chain_id = str(chain_id)
    return triplet["binder_id"] if chain_id == "binder" else chain_id


def _free_chain_residue(free_sequences, chain_id, residue):
    if residue == "last":
        if chain_id not in free_sequences:
            raise ValueError(f"error=last_residue_needs_free_chain chain={chain_id}")
        return int(len(free_sequences[chain_id]))
    return int(residue)


def _template_info_for_orig_chain(template_info, orig_chain):
    for info in template_info.values():
        if str(info.get("orig_id")) == str(orig_chain):
            return info
    return None


def resolve_constraint_site(triplet, template_info, free_sequences, site):
    site = dict(site)
    if site.get("chain") is not None:
        cid = _site_chain_id(triplet, site["chain"])
        residues = site.get("residues")
        if residues is None:
            residues = [site["residue"]]
        return ([[cid, _free_chain_residue(free_sequences, cid, r)] for r in residues], {"kind": "chain", "chain": cid})
    if any(site.get(k) for k in ("anchor_uniprot_residues", "anchor_orig_residues", "anchor_template_residues")):
        contacts, _anchor_infos = _resolve_anchor_contacts_from_triplet(triplet, template_info, contact_uniprot=site.get("anchor_uniprot_residues") or [], contact_orig=site.get("anchor_orig_residues") or [], contact_tpl=site.get("anchor_template_residues") or [])
        return (contacts, {"kind": "anchor", "resolved": len(contacts)})
    if site.get("orig_chain") is None:
        raise ValueError(f"error=unknown_site_spec keys={sorted(site)}")
    if site.get("motif_sequence"):
        cfg = {"target_orig_chain": site["orig_chain"], "target_orig_chain_candidates": site.get("orig_chain_candidates", [site["orig_chain"]]), "motif_sequence": site["motif_sequence"], "motif_orig_residue_hint": site.get("motif_orig_residue_hint", [])}
        resolution, report = _resolve_HI_motif_by_sequence(template_info, cfg)
        if resolution is None:
            return ([], dict(report, kind="motif"))
        return ([[resolution["target_new_id"], int(x)] for x in resolution["motif_template_residues"]], dict(report, kind="motif"))
    info = _template_info_for_orig_chain(template_info, site["orig_chain"])
    if info is None:
        return ([], {"kind": "orig_chain", "missing_orig_chain": site["orig_chain"]})
    if site.get("orig_residue_candidates") is not None:
        want = site.get("resname")
        names = {int(orig_num): str(rname) for _tpl_num, orig_num, rname in info["res_list"]}
        chosen = None
        for candidate in site["orig_residue_candidates"]:
            candidate = int(candidate)
            if candidate in info["orig2tpl"] and (want is None or names.get(candidate) == want):
                chosen = candidate
                break
        if chosen is None and site.get("orig_residue_window") is not None:
            lo, hi = site["orig_residue_window"]
            for _tpl_num, orig_num, rname in info["res_list"]:
                if (want is None or str(rname) == want) and int(lo) <= int(orig_num) <= int(hi):
                    chosen = int(orig_num)
                    break
        if chosen is None:
            return ([], {"kind": "orig_residue_candidates", "orig_chain": site["orig_chain"], "resolved_orig_residue": None})
        return ([[info["new_id"], int(info["orig2tpl"][chosen])]], {"kind": "orig_residue_candidates", "orig_chain": site["orig_chain"], "template_chain": info["new_id"], "resolved_orig_residue": chosen})
    requested = [int(x) for x in site.get("orig_residues", [])]
    contacts = [[info["new_id"], int(info["orig2tpl"][x])] for x in requested if x in info["orig2tpl"]]
    return (contacts, {"kind": "orig_chain", "orig_chain": site["orig_chain"], "template_chain": info["new_id"], "requested": len(requested), "resolved": len(contacts)})


def build_pocket_constraints(triplet, template_info, free_sequences):
    constraints = []
    reports = []
    for spec in triplet.get("pocket_constraints") or []:
        contacts = []
        site_reports = []
        for site in spec.get("contacts", []):
            resolved, site_report = resolve_constraint_site(triplet, template_info, free_sequences, site)
            contacts.extend(resolved)
            site_reports.append(site_report)
        if len(contacts) < int(spec.get("min_contacts", 1)):
            raise RuntimeError(f"error=pocket_contacts_unresolved run_id={triplet['run_id']} resolved={len(contacts)}")
        pocket = {"binder": _site_chain_id(triplet, spec.get("binder") or "binder"), "contacts": contacts, "max_distance": float(spec.get("max_distance", 20.0)), "force": bool(spec.get("force", False))}
        constraints.append({"pocket": pocket})
        reports.append({"enabled": True, "sites": site_reports, **pocket})
    return (constraints, reports)


def build_contact_constraints(triplet, template_info, free_sequences):
    constraints = []
    reports = []
    for spec in triplet.get("contact_constraints") or []:
        first, first_report = resolve_constraint_site(triplet, template_info, free_sequences, spec["site1"])
        second, second_report = resolve_constraint_site(triplet, template_info, free_sequences, spec["site2"])
        if not first or not second:
            if spec.get("skip_if_unresolved", False):
                reports.append({"enabled": False, "skipped": True, "site1": first_report, "site2": second_report})
                continue
            raise RuntimeError(f"error=contact_site_unresolved run_id={triplet['run_id']} n_site1={len(first)} n_site2={len(second)}")
        pair_mode = str(spec.get("pair_mode", "paired")).lower()
        if pair_mode == "paired":
            if len(first) != len(second):
                raise RuntimeError(f"error=paired_contact_count_mismatch run_id={triplet['run_id']} n_site1={len(first)} n_site2={len(second)}")
            pairs = list(zip(first, second))
        elif pair_mode == "all_by_all":
            pairs = [(a, b) for a in first for b in second]
        else:
            raise ValueError(f"error=unknown_pair_mode pair_mode={pair_mode!r}")
        max_distance = float(spec.get("max_distance", 12.0))
        force = bool(spec.get("force", True))
        for a, b in pairs:
            constraints.append({"contact": {"token1": [a[0], int(a[1])], "token2": [b[0], int(b[1])], "max_distance": max_distance, "force": force}})
        reports.append({"enabled": True, "pair_mode": pair_mode, "max_distance": max_distance, "force": force, "n_contact_constraints": len(pairs), "contact_pairs": [{"token1": [a[0], int(a[1])], "token2": [b[0], int(b[1])]} for a, b in pairs], "site1": first_report, "site2": second_report})
    return (constraints, reports)


def build_bond_constraints(triplet, template_info, free_sequences):
    constraints = []
    reports = []
    for spec in triplet.get("bond_constraints") or []:
        first, first_report = resolve_constraint_site(triplet, template_info, free_sequences, spec["atom1"])
        second, second_report = resolve_constraint_site(triplet, template_info, free_sequences, spec["atom2"])
        if len(first) != 1 or len(second) != 1:
            raise RuntimeError(f"error=bond_site_unresolved run_id={triplet['run_id']} n_atom1={len(first)} n_atom2={len(second)}")
        atom1 = [first[0][0], int(first[0][1]), str(spec["atom1"]["atom"])]
        atom2 = [second[0][0], int(second[0][1]), str(spec["atom2"]["atom"])]
        constraints.append({"bond": {"atom1": atom1, "atom2": atom2}})
        companion = spec.get("companion_contact")
        if companion:
            constraints.append({"contact": {"token1": atom1[:2], "token2": atom2[:2], "max_distance": float(companion.get("max_distance", 3.0)), "force": bool(companion.get("force", True))}})
        reports.append({"enabled": True, "atom1": atom1, "atom2": atom2, "companion_contact": bool(companion), "site1": first_report, "site2": second_report})
    return (constraints, reports)


def build_generic_constraints(triplet, template_info, free_sequences=None):
    free_sequences = free_sequences or {}
    constraints = []
    report = {}
    for key, builder in (("pocket_constraints", build_pocket_constraints), ("contact_constraints", build_contact_constraints), ("bond_constraints", build_bond_constraints)):
        built, built_report = builder(triplet, template_info, free_sequences)
        constraints.extend(built)
        report[key] = built_report
    return (constraints, report)
