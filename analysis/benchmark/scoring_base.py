import math
import re
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from Bio import Align
from scipy.spatial import cKDTree

REF_DIR = Path("reproduced/benchmark/rcsb_references")

CONTACT_CUTOFF_A = 5.0
CLASH_CUTOFF_A = 2.0
MIN_TEMPLATE_ALIGNMENT_ATOMS = 3
MIN_TARGET_ALIGNMENT_ATOMS = 5
FILENAME_RE = re.compile('(?P<batch>\\d+)_(?P<rank>\\d+)_(?P<uniprot>[^_]+)_(?P<pdb>[0-9A-Za-z]{4})_(?P<suffix>\\d+)\\.cif$')

def download_reference_cif(pdb_id, ref_dir=REF_DIR, retries=3, sleep_s=0.8):
    pdb_id = str(pdb_id).upper()
    out = Path(ref_dir) / f'{pdb_id}.cif'
    if out.exists() and out.stat().st_size > 1000:
        return (str(out), None)
    urls = [f'https://files.rcsb.org/download/{pdb_id}.cif', f'https://models.rcsb.org/{pdb_id}.bcif']
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urls[0], timeout=30) as r:
                data = r.read()
            if len(data) < 1000:
                raise ValueError(f'download_bytes_lt_1000 pdb={pdb_id}: {len(data)}')
            out.write_bytes(data)
            return (str(out), None)
        except Exception as exc:
            last_err = exc
            time.sleep(sleep_s * (attempt + 1))
    return (None, f'{type(last_err).__name__}: {last_err}')
AA3TO1 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M', 'SEC': 'U', 'PYL': 'O', 'ASX': 'B', 'GLX': 'Z', 'UNK': 'X'}
NUC3TO1 = {'A': 'A', 'G': 'G', 'C': 'C', 'U': 'U', 'I': 'I', 'DA': 'A', 'DG': 'G', 'DC': 'C', 'DT': 'T', 'DI': 'I', 'ADE': 'A', 'GUA': 'G', 'CYT': 'C', 'URA': 'U', 'THY': 'T'}
AA_NAMES = set(AA3TO1)
NUC_NAMES = set(NUC3TO1)
WATER_NAMES = {'HOH', 'WAT', 'DOD'}

def safe_read_structure(path):
    path = str(path)
    try:
        st = gemmi.read_structure(path)
        if len(st) > 0 and len(st[0]) > 0:
            return st
    except Exception:
        pass
    doc = gemmi.cif.read(path)
    block = doc.sole_block()
    return gemmi.make_structure_from_block(block)

def _atom_coord(atom):
    return np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)

def _is_hydrogen(atom):
    try:
        return atom.element.name.upper() in {'H', 'D'}
    except Exception:
        return atom.name.strip().upper().startswith(('H', 'D'))

def _residue_kind(resname):
    rn = resname.strip().upper()
    if rn in AA_NAMES:
        return 'protein'
    if rn in NUC_NAMES:
        return 'rna'
    return None

def _residue_code(resname, kind):
    rn = resname.strip().upper()
    if kind == 'protein':
        return AA3TO1.get(rn, 'X')
    if kind == 'rna':
        return NUC3TO1.get(rn, 'X')
    return 'X'

def _find_rep_atom(residue, kind):
    preferred = ['CA'] if kind == 'protein' else ['P', "C4'", 'C4*', "C3'", 'C3*']
    for aname in preferred:
        atom = residue.find_atom(aname, '\x00')
        if atom is not None:
            return atom
    for atom in residue:
        if not _is_hydrogen(atom):
            return atom
    return None

def extract_polymer_chains(structure):
    model = structure[0]
    chains = []
    for chain in model:
        residues = []
        seq_chars = []
        kind_votes = []
        for residue in chain:
            rn = residue.name.strip().upper()
            if rn in WATER_NAMES:
                continue
            kind = _residue_kind(rn)
            if kind is None:
                continue
            rep_atom = _find_rep_atom(residue, kind)
            if rep_atom is None:
                continue
            heavy = []
            for atom in residue:
                if not _is_hydrogen(atom):
                    heavy.append(_atom_coord(atom))
            if not heavy:
                continue
            kind_votes.append(kind)
            residues.append({'resname': rn, 'seqid': str(residue.seqid), 'seqnum': residue.seqid.num, 'icode': residue.seqid.icode, 'kind': kind, 'code': _residue_code(rn, kind), 'rep': _atom_coord(rep_atom), 'heavy': np.vstack(heavy).astype(np.float64)})
            seq_chars.append(_residue_code(rn, kind))
        if len(residues) < 2:
            continue
        kind = Counter(kind_votes).most_common(1)[0][0]
        n_kind = sum((r['kind'] == kind for r in residues))
        if n_kind / max(len(residues), 1) < 0.8:
            continue
        if any((r['kind'] != kind for r in residues)):
            residues = [r for r in residues if r['kind'] == kind]
            seq_chars = [r['code'] for r in residues]
        rep_coords = np.vstack([r['rep'] for r in residues]).astype(np.float64)
        chains.append({'chain_id': chain.name, 'kind': kind, 'seq': ''.join(seq_chars), 'residues': residues, 'rep_coords': rep_coords, 'length': len(residues)})
    return chains

def read_chains(path):
    st = safe_read_structure(path)
    return extract_polymer_chains(st)

def make_aligner():
    a = Align.PairwiseAligner()
    a.mode = 'local'
    a.match_score = 2.0
    a.mismatch_score = -1.0
    a.open_gap_score = -0.5
    a.extend_gap_score = -0.1
    return a
ALIGNER = make_aligner()

def seq_alignment_pairs(seq_a, seq_b):
    if not seq_a or not seq_b:
        return []
    alns = ALIGNER.align(seq_a, seq_b)
    if not alns:
        return []
    aln = alns[0]
    pairs = []
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        for ia, ib in zip(range(a0, a1), range(b0, b1)):
            pairs.append((ia, ib))
    return pairs

def seq_score_ratio(seq_a, seq_b):
    if not seq_a or not seq_b:
        return 0.0
    score = float(ALIGNER.score(seq_a, seq_b))
    return score / max(2.0 * min(len(seq_a), len(seq_b)), 1.0)

def kabsch(P, Q):
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    cp = P.mean(axis=0)
    cq = Q.mean(axis=0)
    Pc = P - cp
    Qc = Q - cq
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, np.sign(d)])
    R = Vt.T @ D @ U.T
    t = cq - R @ cp
    aligned = (R @ P.T).T + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))
    return (R, t, rmsd)

def apply_rt(coords, R, t):
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim == 1:
        return R @ coords + t
    return (R @ coords.T).T + t

def tm_score_from_aligned(pred_aligned, ref_coords, L_ref):
    pred_aligned = np.asarray(pred_aligned, dtype=np.float64)
    ref_coords = np.asarray(ref_coords, dtype=np.float64)
    L_ref = int(L_ref)
    if L_ref < 16 or len(pred_aligned) == 0:
        return 0.0
    d0 = max(1.24 * (L_ref - 15) ** (1.0 / 3.0) - 1.8, 0.5)
    d2 = np.sum((pred_aligned - ref_coords) ** 2, axis=1)
    return float(np.sum(1.0 / (1.0 + d2 / d0 ** 2)) / L_ref)

def parse_uniprot_chain_candidates_from_mmcif(cif_path, uniprot):
    candidates = set()
    uniprot = str(uniprot).upper()
    try:
        block = gemmi.cif.read(str(cif_path)).sole_block()
    except Exception:
        return candidates

    def loop_dict(prefix):
        cat = block.find(prefix, [])
        return cat
    try:
        ref_id = list(block.find_values('_struct_ref.id'))
        db_code = list(block.find_values('_struct_ref.db_code'))
        db_name = list(block.find_values('_struct_ref.db_name'))
        db_acc = list(block.find_values('_struct_ref.pdbx_db_accession'))
        matching_ref_ids = set()
        n = max(len(ref_id), len(db_code), len(db_name), len(db_acc))
        for i in range(n):
            vals = []
            for arr in [db_code, db_name, db_acc]:
                if i < len(arr):
                    vals.append(str(arr[i]).upper())
            if any((uniprot in v for v in vals)):
                if i < len(ref_id):
                    matching_ref_ids.add(str(ref_id[i]))
        if matching_ref_ids:
            seq_ref_ids = list(block.find_values('_struct_ref_seq.ref_id'))
            strands = list(block.find_values('_struct_ref_seq.pdbx_strand_id'))
            for rid, strand in zip(seq_ref_ids, strands):
                if str(rid) in matching_ref_ids:
                    for c in re.split('[,; ]+', str(strand).strip()):
                        if c and c not in {'.', '?'}:
                            candidates.add(c)
    except Exception:
        pass
    return candidates
_uniprot_seq_cache = {}

def fetch_uniprot_sequence(uniprot, timeout=20):
    uniprot = str(uniprot)
    if uniprot in _uniprot_seq_cache:
        return _uniprot_seq_cache[uniprot]
    url = f'https://rest.uniprot.org/uniprotkb/{uniprot}.fasta'
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            txt = r.read().decode('utf-8', errors='replace')
        seq = ''.join((line.strip() for line in txt.splitlines() if not line.startswith('>')))
        seq = re.sub('[^A-Z]', '', seq.upper())
        if len(seq) >= 5:
            _uniprot_seq_cache[uniprot] = seq
            return seq
    except Exception:
        pass
    _uniprot_seq_cache[uniprot] = None
    return None

def choose_native_target_chain(native_chains, native_cif_path, uniprot, pred_chains=None):
    by_id = {c['chain_id']: c for c in native_chains if c['kind'] == 'protein'}
    candidates = parse_uniprot_chain_candidates_from_mmcif(native_cif_path, uniprot)
    candidates = [by_id[c] for c in candidates if c in by_id]
    if candidates:
        return (sorted(candidates, key=lambda c: c['length'], reverse=True)[0], 'native_mmcif_uniprot')
    uni_seq = fetch_uniprot_sequence(uniprot)
    if uni_seq:
        scored = [(seq_score_ratio(uni_seq, c['seq']), c) for c in by_id.values()]
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored and scored[0][0] > 0.25:
            return (scored[0][1], 'uniprot_fasta_alignment')
    if pred_chains:
        pred_proteins = [c for c in pred_chains if c['kind'] == 'protein']
        pred_proteins = sorted(pred_proteins, key=lambda c: c['length'], reverse=True)
        for pc in pred_proteins:
            scored = [(seq_score_ratio(pc['seq'], nc['seq']), nc) for nc in by_id.values()]
            scored.sort(key=lambda x: x[0], reverse=True)
            if scored and scored[0][0] > 0.35:
                return (scored[0][1], f'prediction_sequence_fallback:{pc['chain_id']}')
    if by_id:
        return (sorted(by_id.values(), key=lambda c: c['length'], reverse=True)[0], 'longest_native_protein_fallback')
    return (None, 'no_native_protein_chain')

def choose_native_target_candidates(native_chains, native_cif_path, uniprot, pred_chains=None, max_candidates=12):
    by_id = {c['chain_id']: c for c in native_chains if c['kind'] == 'protein'}
    if not by_id:
        return ([], 'no_native_protein_chain')
    mmcif_ids = parse_uniprot_chain_candidates_from_mmcif(native_cif_path, uniprot)
    mmcif_candidates = [by_id[c] for c in mmcif_ids if c in by_id]
    if mmcif_candidates:
        mmcif_candidates = sorted(mmcif_candidates, key=lambda c: (c['length'], c['chain_id']), reverse=True)
        return ([(c, 'native_mmcif_uniprot') for c in mmcif_candidates[:max_candidates]], 'native_mmcif_uniprot')
    uni_seq = fetch_uniprot_sequence(uniprot)
    if uni_seq:
        scored = [(seq_score_ratio(uni_seq, c['seq']), c) for c in by_id.values()]
        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [(c, 'uniprot_fasta_alignment') for ratio, c in scored if ratio > 0.25]
        if hits:
            return (hits[:max_candidates], 'uniprot_fasta_alignment')
    if pred_chains:
        pred_proteins = sorted([c for c in pred_chains if c['kind'] == 'protein'], key=lambda c: c['length'], reverse=True)
        hits = []
        seen = set()
        for pc in pred_proteins:
            scored = [(seq_score_ratio(pc['seq'], nc['seq']), nc) for nc in by_id.values()]
            scored.sort(key=lambda x: x[0], reverse=True)
            for ratio, nc in scored:
                if ratio > 0.35 and nc['chain_id'] not in seen:
                    seen.add(nc['chain_id'])
                    hits.append((nc, f'prediction_sequence_fallback:{pc['chain_id']}'))
            if hits:
                return (hits[:max_candidates], hits[0][1])
    fallback = sorted(by_id.values(), key=lambda c: c['length'], reverse=True)[:1]
    return ([(fallback[0], 'longest_native_protein_fallback')], 'longest_native_protein_fallback')

def choose_pred_target_chain(pred_chains, native_target_chain):
    pred_proteins = [c for c in pred_chains if c['kind'] == 'protein']
    if not pred_proteins or native_target_chain is None:
        return (None, 0.0)
    scored = [(seq_score_ratio(c['seq'], native_target_chain['seq']), c) for c in pred_proteins]
    scored.sort(key=lambda x: x[0], reverse=True)
    return (scored[0][1], float(scored[0][0]))

def map_receptor_chains(pred_chains, native_chains, pred_target_chain, native_target_chain, min_ratio=0.2):
    pred_receptors = [c for c in pred_chains if c['chain_id'] != pred_target_chain['chain_id']]
    native_receptors = [c for c in native_chains if c['chain_id'] != native_target_chain['chain_id']]
    candidates = []
    for pc in pred_receptors:
        for nc in native_receptors:
            if pc['kind'] != nc['kind']:
                continue
            ratio = seq_score_ratio(pc['seq'], nc['seq'])
            if ratio >= min_ratio:
                n_pairs = len(seq_alignment_pairs(pc['seq'], nc['seq']))
                candidates.append((ratio, n_pairs, pc, nc))
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    used_pred = set()
    used_native = set()
    mapping = []
    for ratio, n_pairs, pc, nc in candidates:
        if pc['chain_id'] in used_pred or nc['chain_id'] in used_native:
            continue
        used_pred.add(pc['chain_id'])
        used_native.add(nc['chain_id'])
        mapping.append({'pred': pc, 'native': nc, 'seq_ratio': float(ratio), 'n_aligned': int(n_pairs)})
    return mapping

def receptor_superposition(pred_to_native_mapping):
    pred_pts = []
    native_pts = []
    chain_logs = []
    for mp in pred_to_native_mapping:
        pc = mp['pred']
        nc = mp['native']
        pairs = seq_alignment_pairs(pc['seq'], nc['seq'])
        if len(pairs) < 2:
            continue
        pidx = [i for i, j in pairs]
        nidx = [j for i, j in pairs]
        pred_pts.append(pc['rep_coords'][pidx])
        native_pts.append(nc['rep_coords'][nidx])
        chain_logs.append(f'{pc['chain_id']}->{nc['chain_id']}:{len(pairs)}:{mp['seq_ratio']:.2f}')
    if not pred_pts:
        return (None, None, math.nan, [], 'no_receptor_points')
    P = np.vstack(pred_pts)
    Q = np.vstack(native_pts)
    if len(P) < MIN_TEMPLATE_ALIGNMENT_ATOMS:
        return (None, None, math.nan, chain_logs, f'too_few_receptor_points:{len(P)}')
    R, t, rmsd = kabsch(P, Q)
    return (R, t, rmsd, chain_logs, None)

def aligned_target_arrays(pred_target, native_target, R, t):
    pairs = seq_alignment_pairs(pred_target['seq'], native_target['seq'])
    if len(pairs) < MIN_TARGET_ALIGNMENT_ATOMS:
        return None
    pidx = [i for i, j in pairs]
    nidx = [j for i, j in pairs]
    pred_aligned = apply_rt(pred_target['rep_coords'][pidx], R, t)
    native_coords = native_target['rep_coords'][nidx]
    rmsd = float(np.sqrt(np.mean(np.sum((pred_aligned - native_coords) ** 2, axis=1))))
    tm = tm_score_from_aligned(pred_aligned, native_coords, native_target['length'])
    pred_to_native = {i: j for i, j in pairs}
    native_to_pred = {j: i for i, j in pairs}
    return {'pairs': pairs, 'pred_indices': pidx, 'native_indices': nidx, 'pred_aligned': pred_aligned, 'native_coords': native_coords, 'rmsd': rmsd, 'tm_score': tm, 'pred_to_native': pred_to_native, 'native_to_pred': native_to_pred}

def chain_alignment_maps(pred_to_native_mapping):
    maps = {}
    native_chain_by_pred = {}
    for mp in pred_to_native_mapping:
        pc = mp['pred']
        nc = mp['native']
        pairs = seq_alignment_pairs(pc['seq'], nc['seq'])
        maps[pc['chain_id']] = {i: j for i, j in pairs}
        native_chain_by_pred[pc['chain_id']] = nc['chain_id']
    return (maps, native_chain_by_pred)

def _collect_heavy_atoms_for_contacts_target(chain, residue_index_map=None, transform=None):
    coords = []
    labels = []
    for idx, res in enumerate(chain['residues']):
        out_idx = residue_index_map.get(idx) if residue_index_map is not None else idx
        if out_idx is None:
            continue
        arr = np.asarray(res['heavy'], dtype=np.float64)
        if transform is not None:
            R, t = transform
            arr = apply_rt(arr, R, t)
        for row in arr:
            coords.append(row)
            labels.append(out_idx)
    if not coords:
        return (np.empty((0, 3), dtype=np.float64), [])
    return (np.vstack(coords), labels)

def _collect_heavy_atoms_for_contacts_receptors(chains, residue_maps_by_chain=None, native_chain_by_pred=None, transform=None):
    coords = []
    labels = []
    for chain in chains:
        cid = chain['chain_id']
        if residue_maps_by_chain is not None:
            res_map = residue_maps_by_chain.get(cid, {})
            native_cid = native_chain_by_pred.get(cid)
            if native_cid is None:
                continue
        else:
            res_map = None
            native_cid = cid
        for idx, res in enumerate(chain['residues']):
            if res_map is not None:
                out_idx = res_map.get(idx)
                if out_idx is None:
                    continue
            else:
                out_idx = idx
            arr = np.asarray(res['heavy'], dtype=np.float64)
            if transform is not None:
                R, t = transform
                arr = apply_rt(arr, R, t)
            for row in arr:
                coords.append(row)
                labels.append((native_cid, out_idx))
    if not coords:
        return (np.empty((0, 3), dtype=np.float64), [])
    return (np.vstack(coords), labels)

def residue_contact_set(target_coords, target_labels, receptor_coords, receptor_labels, cutoff=CONTACT_CUTOFF_A):
    if len(target_coords) == 0 or len(receptor_coords) == 0:
        return set()
    tree_t = cKDTree(target_coords)
    tree_r = cKDTree(receptor_coords)
    raw_pairs = tree_t.query_ball_tree(tree_r, cutoff)
    contacts = set()
    for ti, rlist in enumerate(raw_pairs):
        if not rlist:
            continue
        tlab = target_labels[ti]
        for ri in rlist:
            contacts.add((tlab, receptor_labels[ri][0], receptor_labels[ri][1]))
    return contacts

def count_heavy_atom_clashes(target_coords, receptor_coords, cutoff=CLASH_CUTOFF_A):
    if len(target_coords) == 0 or len(receptor_coords) == 0:
        return 0
    tree_t = cKDTree(target_coords)
    tree_r = cKDTree(receptor_coords)
    return int(sum((len(x) for x in tree_t.query_ball_tree(tree_r, cutoff))))

def rmsd_for_contact_interface(pred_target, native_target, pred_to_native_mapping, target_maps, R, t, native_contacts):
    if not native_contacts:
        return (math.nan, 0)
    native_target_iface = {c[0] for c in native_contacts}
    native_receptor_iface = {(c[1], c[2]) for c in native_contacts}
    pred_target_pts = []
    native_target_pts = []
    for native_idx in sorted(native_target_iface):
        pred_idx = target_maps['native_to_pred'].get(native_idx)
        if pred_idx is None:
            continue
        if pred_idx >= len(pred_target['rep_coords']) or native_idx >= len(native_target['rep_coords']):
            continue
        pred_target_pts.append(apply_rt(pred_target['rep_coords'][pred_idx], R, t))
        native_target_pts.append(native_target['rep_coords'][native_idx])
    pred_rec_maps, native_chain_by_pred = chain_alignment_maps(pred_to_native_mapping)
    pred_rec_pts = []
    native_rec_pts = []
    native_lookup = {mp['native']['chain_id']: mp['native'] for mp in pred_to_native_mapping}
    pred_lookup = {mp['pred']['chain_id']: mp['pred'] for mp in pred_to_native_mapping}
    reverse_maps = {}
    for pcid, nmap in pred_rec_maps.items():
        for pidx, nidx in nmap.items():
            ncid = native_chain_by_pred[pcid]
            reverse_maps[ncid, nidx] = (pcid, pidx)
    for ncid, nidx in sorted(native_receptor_iface):
        key = (ncid, nidx)
        if key not in reverse_maps:
            continue
        pcid, pidx = reverse_maps[key]
        pc = pred_lookup.get(pcid)
        nc = native_lookup.get(ncid)
        if pc is None or nc is None:
            continue
        if pidx >= len(pc['rep_coords']) or nidx >= len(nc['rep_coords']):
            continue
        pred_rec_pts.append(apply_rt(pc['rep_coords'][pidx], R, t))
        native_rec_pts.append(nc['rep_coords'][nidx])
    P_parts = []
    Q_parts = []
    if pred_target_pts:
        P_parts.append(np.vstack(pred_target_pts))
        Q_parts.append(np.vstack(native_target_pts))
    if pred_rec_pts:
        P_parts.append(np.vstack(pred_rec_pts))
        Q_parts.append(np.vstack(native_rec_pts))
    if not P_parts:
        return (math.nan, 0)
    P = np.vstack(P_parts)
    Q = np.vstack(Q_parts)
    val = float(np.sqrt(np.mean(np.sum((P - Q) ** 2, axis=1))))
    return (val, int(len(P)))

def dockq_formula(fnat, irmsd, lrmsd):
    if not np.isfinite(fnat):
        return math.nan
    if not np.isfinite(irmsd):
        irmsd = 999.0
    if not np.isfinite(lrmsd):
        lrmsd = 999.0
    return float((fnat + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0)

def score_one_prediction(row):
    base = {'filename': row['filename'], 'uniprot': row['uniprot'], 'pdb': row['pdb'], 'pred_path': row['pred_path'], 'ref_path': row.get('ref_path', None)}
    try:
        if pd.isna(row.get('ref_path', np.nan)) or not row.get('ref_path'):
            raise FileNotFoundError(f'missing=ref_path pdb={row['pdb']}')
        pred_chains = read_chains(row['pred_path'])
        native_chains = read_chains(row['ref_path'])
        if not pred_chains:
            raise ValueError('n_polymer_chains=0 file=prediction')
        if not native_chains:
            raise ValueError('n_polymer_chains=0 file=native')
        native_candidates, native_target_method0 = choose_native_target_candidates(native_chains, row['ref_path'], row['uniprot'], pred_chains=pred_chains)
        if not native_candidates:
            raise ValueError(f'native_target_chain=unresolved method={native_target_method0}')
        setup_trials = []
        for native_target_i, native_method_i in native_candidates:
            pred_target_i, pred_target_seq_ratio_i = choose_pred_target_chain(pred_chains, native_target_i)
            if pred_target_i is None:
                continue
            receptor_mapping_i = map_receptor_chains(pred_chains, native_chains, pred_target_i, native_target_i)
            R_i, t_i, template_rmsd_i, chain_logs_i, superpose_err_i = receptor_superposition(receptor_mapping_i)
            finite_rmsd = float(template_rmsd_i) if np.isfinite(template_rmsd_i) else 1000000000.0
            setup_trials.append({'native_target': native_target_i, 'native_target_method': native_method_i, 'pred_target': pred_target_i, 'pred_target_seq_ratio': pred_target_seq_ratio_i, 'receptor_mapping': receptor_mapping_i, 'R': R_i, 't': t_i, 'template_rmsd': template_rmsd_i, 'chain_logs': chain_logs_i, 'superpose_err': superpose_err_i, 'rank_tuple': (1 if superpose_err_i is None else 0, len(receptor_mapping_i), -finite_rmsd, pred_target_seq_ratio_i)})
        if not setup_trials:
            raise ValueError('n_setup_trials=0')
        setup_trials.sort(key=lambda x: x['rank_tuple'], reverse=True)
        setup = setup_trials[0]
        native_target = setup['native_target']
        native_target_method = setup['native_target_method']
        pred_target = setup['pred_target']
        pred_target_seq_ratio = setup['pred_target_seq_ratio']
        receptor_mapping = setup['receptor_mapping']
        R = setup['R']
        t = setup['t']
        template_rmsd = setup['template_rmsd']
        chain_logs = setup['chain_logs']
        superpose_err = setup['superpose_err']
        if superpose_err is not None:
            pairs = seq_alignment_pairs(pred_target['seq'], native_target['seq'])
            if len(pairs) < MIN_TARGET_ALIGNMENT_ATOMS:
                raise ValueError(f'{superpose_err};n_target_pairs_lt_min')
            pidx = [i for i, j in pairs]
            nidx = [j for i, j in pairs]
            R, t, self_rmsd = kabsch(pred_target['rep_coords'][pidx], native_target['rep_coords'][nidx])
            template_rmsd = math.nan
            chain_logs = []
            alignment_mode = f'target_self_fallback_after_{superpose_err}'
        else:
            alignment_mode = 'receptor_template_superposition'
        target_arrays = aligned_target_arrays(pred_target, native_target, R, t)
        if target_arrays is None:
            raise ValueError('n_target_aligned_lt_min')
        target_pred_to_native = target_arrays['pred_to_native']
        pred_rec_maps, native_chain_by_pred = chain_alignment_maps(receptor_mapping)
        mapped_pred_receptors = [mp['pred'] for mp in receptor_mapping]
        mapped_native_receptors = [mp['native'] for mp in receptor_mapping]
        native_target_atoms, native_target_labels = _collect_heavy_atoms_for_contacts_target(native_target)
        native_rec_atoms, native_rec_labels = _collect_heavy_atoms_for_contacts_receptors(mapped_native_receptors)
        native_contacts = residue_contact_set(native_target_atoms, native_target_labels, native_rec_atoms, native_rec_labels, cutoff=CONTACT_CUTOFF_A)
        pred_target_atoms, pred_target_labels = _collect_heavy_atoms_for_contacts_target(pred_target, residue_index_map=target_pred_to_native, transform=(R, t))
        pred_rec_atoms, pred_rec_labels = _collect_heavy_atoms_for_contacts_receptors(mapped_pred_receptors, residue_maps_by_chain=pred_rec_maps, native_chain_by_pred=native_chain_by_pred, transform=(R, t))
        model_contacts = residue_contact_set(pred_target_atoms, pred_target_labels, pred_rec_atoms, pred_rec_labels, cutoff=CONTACT_CUTOFF_A)
        common_contacts = native_contacts & model_contacts
        n_nat = len(native_contacts)
        n_model = len(model_contacts)
        n_common = len(common_contacts)
        fnat = n_common / n_nat if n_nat else math.nan
        precision = n_common / n_model if n_model else math.nan
        f1 = 2 * precision * fnat / (precision + fnat) if np.isfinite(precision) and np.isfinite(fnat) and (precision + fnat > 0) else math.nan
        fnonnat = 1.0 - precision if np.isfinite(precision) else math.nan
        irmsd, n_irmsd_atoms = rmsd_for_contact_interface(pred_target, native_target, receptor_mapping, target_arrays, R, t, native_contacts)
        lrmsd = target_arrays['rmsd']
        dockq = dockq_formula(fnat, irmsd, lrmsd)
        clashes_2a = count_heavy_atom_clashes(pred_target_atoms, pred_rec_atoms, cutoff=CLASH_CUTOFF_A)
        out = {**base, 'error': None, 'alignment_mode': alignment_mode, 'tm_score': round(float(target_arrays['tm_score']), 4), 'target_rmsd_lrmsd': round(float(lrmsd), 4), 'template_rmsd': round(float(template_rmsd), 4) if np.isfinite(template_rmsd) else np.nan, 'dockq': round(float(dockq), 4) if np.isfinite(dockq) else np.nan, 'fnat': round(float(fnat), 4) if np.isfinite(fnat) else np.nan, 'fnonnat': round(float(fnonnat), 4) if np.isfinite(fnonnat) else np.nan, 'contact_precision': round(float(precision), 4) if np.isfinite(precision) else np.nan, 'contact_f1': round(float(f1), 4) if np.isfinite(f1) else np.nan, 'irmsd': round(float(irmsd), 4) if np.isfinite(irmsd) else np.nan, 'n_irmsd_rep_atoms': n_irmsd_atoms, 'native_contacts': n_nat, 'model_contacts': n_model, 'common_contacts': n_common, 'target_receptor_clashes_2A': clashes_2a, 'n_pred_chains': len(pred_chains), 'n_native_chains': len(native_chains), 'n_mapped_receptor_chains': len(receptor_mapping), 'mapped_receptor_log': ';'.join(chain_logs), 'pred_target_chain': pred_target['chain_id'], 'native_target_chain': native_target['chain_id'], 'native_target_method': native_target_method, 'pred_target_seq_ratio': round(float(pred_target_seq_ratio), 4), 'n_target_aligned': len(target_arrays['pairs']), 'L_ref_target': native_target['length'], 'pred_target_len': pred_target['length'], 'native_target_len': native_target['length']}
        return out
    except Exception as exc:
        return {**base, 'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc(limit=3)}
