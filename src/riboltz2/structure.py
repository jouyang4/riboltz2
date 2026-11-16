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


def log(msg, prefix='RIBOLTZ2'):
    pass


def sanitize_id(text):
    text = re.sub('[^A-Za-z0-9_.-]+', '_', str(text)).strip('_')
    return text or 'run'


PDB_SAFE_POOL = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)


def safe_single_char_ids(n, reserved=()):
    pool = [c for c in PDB_SAFE_POOL if c not in set(reserved)]
    if n > len(pool):
        raise RuntimeError(f'error=chain_id_pool_exhausted n={n} pool={len(pool)}')
    return pool[:n]


def download_structure(rcsb_id):
    rcsb_id = str(rcsb_id).upper()
    cif_path = os.path.join(STRUCTURES_DIR, f'{rcsb_id}.cif')
    if not os.path.exists(cif_path):
        urllib.request.urlretrieve(f'https://files.rcsb.org/download/{rcsb_id}.cif', cif_path)
    return cif_path


def fetch_uniprot_sequence(uniprot_id):
    if not uniprot_id:
        raise ValueError('error=missing_uniprot_accession')
    url = f'https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta'
    with urllib.request.urlopen(url) as response:
        data = response.read().decode('utf-8')
    seq = ''.join((line.strip() for line in data.splitlines() if not line.startswith('>')))
    seq = re.sub('[^A-Z]', '', seq.upper())
    if not seq:
        raise RuntimeError(f'error=empty_uniprot_sequence uniprot_id={uniprot_id}')
    return seq


def chain_sequence_with_resnums(chain, mol_type=None):
    seq = []
    resnums = []
    for res in chain:
        try:
            info = gemmi.find_tabulated_residue(res.name)
        except Exception:
            continue
        if mol_type == 'protein' and info.kind != gemmi.ResidueKind.AA:
            continue
        if mol_type == 'rna' and info.kind != gemmi.ResidueKind.RNA:
            continue
        code = str(info.one_letter_code or '').upper()
        if not code or code in {'?', '\x00'}:
            continue
        if len(code) != 1 or not re.match('[A-Z]', code):
            continue
        seq.append(code)
        resnums.append(int(res.seqid.num))
    return (''.join(seq), resnums)


def chain_sequence(chain):
    seq, _ = chain_sequence_with_resnums(chain, mol_type=None)
    return seq


def infer_mol_type(seq):
    seq = (seq or '').upper()
    if seq and set(seq) <= set('ACGU'):
        return 'rna'
    return 'protein'


def candidate_rcsb_ids(triplet):
    ids = []
    if triplet.get('template_rcsb'):
        ids.append(str(triplet['template_rcsb']).upper())
    for rid in triplet.get('template_rcsb_candidates') or []:
        ids.append(str(rid).upper())
    deduped = []
    seen = set()
    for rid in ids:
        if rid and rid not in seen:
            deduped.append(rid)
            seen.add(rid)
    if not deduped:
        raise ValueError('error=missing_template_rcsb')
    return deduped


def local_align_uniprot_to_chain(uniprot_seq, chain_seq, chain_resnums):
    uniprot_seq = re.sub('[^A-Z]', '', str(uniprot_seq or '').upper())
    chain_seq = re.sub('[^A-Z]', '', str(chain_seq or '').upper())
    if len(uniprot_seq) < 20 or len(chain_seq) < 20 or len(chain_seq) != len(chain_resnums):
        return None
    aligner = PairwiseAligner()
    aligner.mode = 'local'
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    try:
        alignment = aligner.align(uniprot_seq, chain_seq)[0]
    except Exception:
        return None
    aligned = alignment.aligned
    matches = 0
    aligned_pairs = 0
    ref_aligned = 0
    chain_aligned = 0
    uniprot_to_orig_resnum = {}
    chain_index_to_uniprot = {}
    for (r0, r1), (c0, c1) in zip(aligned[0], aligned[1]):
        r0, r1, c0, c1 = (int(r0), int(r1), int(c0), int(c1))
        block_len = min(r1 - r0, c1 - c0)
        ref_aligned += max(0, r1 - r0)
        chain_aligned += max(0, c1 - c0)
        for offset in range(block_len):
            ri = r0 + offset
            ci = c0 + offset
            if ri >= len(uniprot_seq) or ci >= len(chain_seq):
                continue
            aligned_pairs += 1
            if uniprot_seq[ri] == chain_seq[ci]:
                matches += 1
            u_num = ri + 1
            s_num = int(chain_resnums[ci])
            uniprot_to_orig_resnum[u_num] = s_num
            chain_index_to_uniprot[ci] = u_num
    if aligned_pairs == 0:
        return None
    return {'score': float(alignment.score), 'identity': float(matches / aligned_pairs), 'aligned_pairs': int(aligned_pairs), 'uniprot_coverage': float(ref_aligned / max(1, len(uniprot_seq))), 'chain_coverage': float(chain_aligned / max(1, len(chain_seq))), 'uniprot_len': int(len(uniprot_seq)), 'chain_len': int(len(chain_seq)), 'uniprot_to_orig_resnum': uniprot_to_orig_resnum, 'chain_index_to_uniprot': chain_index_to_uniprot}


def resolve_anchor_chain_ids_by_alignment(full_model, anchor_seq, triplet):
    min_identity = float(triplet.get('anchor_alignment_min_identity', 0.65))
    min_chain_cov = float(triplet.get('anchor_alignment_min_chain_coverage', 0.5))
    min_uniprot_cov = float(triplet.get('anchor_alignment_min_uniprot_coverage', 0.5))
    n_chains = int(triplet.get('anchor_chain_count', 1))
    hits = []
    for chain in full_model:
        chain_id = chain.name
        seq, resnums = chain_sequence_with_resnums(chain, mol_type='protein')
        aln = local_align_uniprot_to_chain(anchor_seq, seq, resnums)
        if aln is None:
            continue
        aln['chain_id'] = chain_id
        aln['chain_sequence'] = seq
        hits.append(aln)
    hits.sort(key=lambda h: (h['identity'], h['chain_coverage'], h['uniprot_coverage'], h['score']), reverse=True)
    accepted = [h for h in hits if h['identity'] >= min_identity and h['chain_coverage'] >= min_chain_cov and (h['uniprot_coverage'] >= min_uniprot_cov)]
    if not accepted:
        preview = [{'chain_id': h['chain_id'], 'identity': round(h['identity'], 3), 'chain_coverage': round(h['chain_coverage'], 3), 'uniprot_coverage': round(h['uniprot_coverage'], 3), 'score': round(h['score'], 1)} for h in hits[:8]]
        raise RuntimeError(f'error=anchor_chain_unresolved min_identity={min_identity} min_chain_cov={min_chain_cov} min_uniprot_cov={min_uniprot_cov} preview={preview}')
    selected = accepted[:n_chains]
    alignment_by_chain = {h['chain_id']: h for h in selected}
    return ([h['chain_id'] for h in selected], alignment_by_chain, hits)


def load_template_structure_and_resolve_anchor(triplet, anchor_seq):
    errors = []
    hardcoded_chain_ids = triplet.get('anchor_chain_ids')
    for rcsb_id in candidate_rcsb_ids(triplet):
        try:
            cif_path = download_structure(rcsb_id)
            structure = gemmi.read_structure(cif_path)
            full_model = structure[0]
            if hardcoded_chain_ids:
                resolved = list(hardcoded_chain_ids)
                alignment_by_chain = {}
                for cid in resolved:
                    _ = full_model[cid]
                    seq, resnums = chain_sequence_with_resnums(full_model[cid], mol_type='protein')
                    aln = local_align_uniprot_to_chain(anchor_seq, seq, resnums)
                    if aln is not None:
                        aln['chain_id'] = cid
                        aln['chain_sequence'] = seq
                        alignment_by_chain[cid] = aln
            else:
                resolved, alignment_by_chain, _hits = resolve_anchor_chain_ids_by_alignment(full_model, anchor_seq, triplet)
            triplet['template_rcsb'] = rcsb_id
            triplet['anchor_chain_ids'] = resolved
            triplet['_anchor_alignment_by_chain'] = alignment_by_chain
            for cid in resolved:
                aln = alignment_by_chain.get(cid, {})
            return (cif_path, structure, full_model)
        except Exception as e:
            errors.append(f'{rcsb_id}: {type(e).__name__}: {e}')
    raise RuntimeError(f'error=no_template_with_resolvable_anchor errors={" | ".join(errors)}')


def build_template_chain(new_id, orig_chain, keep_residues=None):
    new_chain = gemmi.Chain(new_id)
    orig2tpl = {}
    tpl2orig = {}
    res_list = []
    renum = 1
    keep_set = None if keep_residues is None else set(keep_residues)
    for res in orig_chain:
        if keep_set is not None and res.seqid.num not in keep_set:
            continue
        new_res = res.clone()
        new_res.seqid = gemmi.SeqId(str(renum))
        new_chain.add_residue(new_res)
        orig2tpl[res.seqid.num] = renum
        tpl2orig[renum] = res.seqid.num
        res_list.append((renum, res.seqid.num, res.name))
        renum += 1
    return (new_chain, orig2tpl, tpl2orig, res_list)


def load_all_template_coords(template_path):
    st = gemmi.read_structure(str(template_path))
    m = st[0]
    coords, atom_info, chain_names = ([], [], [])
    for chain in m:
        if chain.name not in chain_names:
            chain_names.append(chain.name)
        for res in chain:
            for atom in res:
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                atom_info.append((chain.name, res.seqid.num, atom.name.strip()))
    lookup = {(cn, rn, an): i for i, (cn, rn, an) in enumerate(atom_info)}
    return (np.array(coords, dtype=np.float32), atom_info, chain_names, lookup)


def apply_binder_mutations(seq, mutations, label='binder'):
    seq = re.sub('[^A-Z]', '', str(seq or '').upper())
    if not mutations:
        return seq
    arr = list(seq)
    for mut in mutations:
        if isinstance(mut, dict):
            pos = int(mut['position'])
            from_aa = mut.get('from')
            to_aa = str(mut['to']).upper()
        else:
            if len(mut) == 2:
                pos, to_aa = mut
                from_aa = None
            elif len(mut) == 3:
                pos, from_aa, to_aa = mut
            else:
                raise ValueError(f'error=unsupported_mutation_spec mut={mut!r}')
            pos = int(pos)
            to_aa = str(to_aa).upper()
        if pos < 1 or pos > len(arr):
            raise ValueError(f'error=mutation_outside_sequence label={label} pos={pos} to_aa={to_aa} arr={len(arr)}')
        old = arr[pos - 1]
        if from_aa is not None and old != str(from_aa).upper():
            raise ValueError(f'error=mutation_from_residue_mismatch label={label} from_aa={from_aa} pos={pos} old={old} pos2={pos}')
        arr[pos - 1] = to_aa
    return ''.join(arr)


def _clean_protein_sequence(seq):
    return re.sub('[^A-Z]', '', str(seq or '').upper())


def _fetch_ubiquitin_unit(uniprot_id):
    full = fetch_uniprot_sequence(uniprot_id)
    unit = _clean_protein_sequence(full[:76])
    if len(unit) != 76:
        raise RuntimeError(f'error=ubiquitin_unit_length unit={len(unit)}')
    if unit[62] != 'K':
        raise RuntimeError(f'error=ubiquitin_unit_k63 unit={unit[62]!r}')
    if not unit.endswith('LRGG'):
        pass
    return unit


def resolve_free_protein_sequences(triplet):
    free_specs = [{'id': triplet['binder_id'], 'name': triplet.get('binder_name') or triplet['binder_id'], 'uniprot': triplet.get('binder_uniprot'), 'sequence': triplet.get('binder_sequence'), 'mutations': triplet.get('binder_mutations') or []}]
    for spec in triplet.get('extra_free_proteins') or []:
        free_specs.append(dict(spec))
    if triplet.get('include_mbf1', False):
        free_specs.append({'id': 'Mbf1', 'name': 'Mbf1', 'uniprot': triplet.get('mbf1_uniprot'), 'sequence': triplet.get('mbf1_sequence'), 'mutations': []})
    if triplet.get('include_ubiquitinated_es7', False):
        free_specs.extend([{'id': 'Ub1', 'name': 'Ub1', 'uniprot': triplet.get('ubiquitin_uniprot'), 'sequence_source': 'ubiquitin_unit', 'mutations': []}, {'id': 'Ub2', 'name': 'Ub2', 'uniprot': triplet.get('ubiquitin_uniprot'), 'sequence_source': 'ubiquitin_unit', 'mutations': []}])
    free_sequences = {}
    for spec in free_specs:
        cid = str(spec['id'])
        if cid in free_sequences:
            raise ValueError(f'error=duplicate_free_chain_id cid={cid!r} run_id={triplet["run_id"]}')
        if spec.get('sequence'):
            seq = _clean_protein_sequence(spec['sequence'])
        elif spec.get('sequence_source') == 'ubiquitin_unit':
            seq = _fetch_ubiquitin_unit(spec.get('uniprot'))
        else:
            seq = fetch_uniprot_sequence(spec.get('uniprot'))
        seq = apply_binder_mutations(seq, spec.get('mutations') or [], label=spec.get('name') or cid)
        free_sequences[cid] = seq
    anchor_seq = triplet.get('anchor_sequence')
    if anchor_seq:
        anchor_seq = _clean_protein_sequence(anchor_seq)
    elif triplet.get('anchor_uniprot'):
        anchor_seq = fetch_uniprot_sequence(triplet.get('anchor_uniprot'))
    else:
        anchor_seq = None
    return (free_sequences, anchor_seq)


def get_triplet_sequences(triplet):
    free_sequences, anchor_seq = resolve_free_protein_sequences(triplet)
    return (free_sequences[triplet['binder_id']], anchor_seq)
