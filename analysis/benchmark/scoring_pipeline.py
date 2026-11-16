import os
import re
import warnings

import gemmi
import numpy as np
from Bio import Align

warnings.filterwarnings("ignore")

PROTEIN_BACKBONE = 'CA'
NUCLEIC_BACKBONE = 'P'
_NUC_NAMES = {'A', 'U', 'G', 'C', 'DA', 'DT', 'DG', 'DC', 'ADE', 'URA', 'GUA', 'CYT', 'THY'}
_AA3TO1 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M', 'SEC': 'U', 'PYL': 'O'}
_NUC3TO1 = {'A': 'A', 'G': 'G', 'C': 'C', 'U': 'U', 'DA': 'A', 'DG': 'G', 'DC': 'C', 'DT': 'T', 'ADE': 'A', 'GUA': 'G', 'CYT': 'C', 'URA': 'U', 'THY': 'T'}

def safe_read_structure(path):
    try:
        st = gemmi.read_structure(path)
        if len(st) > 0 and len(st[0]) > 0:
            return st
    except Exception:
        pass
    doc = gemmi.cif.read(path)
    block = doc.sole_block()
    return gemmi.make_structure_from_block(block)

def extract_chain_data(chain):
    poly = chain.get_polymer()
    if not poly or len(poly) < 2:
        return None
    nuc_count = sum((1 for r in list(poly)[:10] if r.name.strip() in _NUC_NAMES))
    is_nuc = nuc_count > len(list(poly)[:10]) * 0.5
    atom_name = NUCLEIC_BACKBONE if is_nuc else PROTEIN_BACKBONE
    lookup = _NUC3TO1 if is_nuc else _AA3TO1
    seq_chars, coords = ([], [])
    for residue in chain:
        atom = residue.find_atom(atom_name, '\x00')
        if atom is None:
            continue
        code = lookup.get(residue.name.strip(), 'X')
        seq_chars.append(code)
        coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
    if len(coords) < 2:
        return None
    return {'seq': ''.join(seq_chars), 'coords': np.array(coords, dtype=np.float64), 'type': 'rna' if is_nuc else 'protein', 'chain_id': chain.name}

def get_all_chains(structure):
    result = {}
    model = structure[0]
    for chain in model:
        data = extract_chain_data(chain)
        if data is not None:
            result[chain.name] = data
    return result

def _make_aligner():
    a = Align.PairwiseAligner()
    a.mode = 'local'
    a.match_score = 2
    a.mismatch_score = -1
    a.open_gap_score = -0.5
    a.extend_gap_score = -0.1
    return a

def seq_align_pair(seq_a, seq_b):
    aligner = _make_aligner()
    alignments = aligner.align(seq_a, seq_b)
    if not alignments:
        return ([], [])
    aln = alignments[0]
    idxs_a, idxs_b = ([], [])
    for (s1s, s1e), (s2s, s2e) in zip(aln.aligned[0], aln.aligned[1]):
        for ia, ib in zip(range(s1s, s1e), range(s2s, s2e)):
            idxs_a.append(ia)
            idxs_b.append(ib)
    return (idxs_a, idxs_b)

def kabsch(P, Q):
    cp, cq = (P.mean(0), Q.mean(0))
    Pc, Qc = (P - cp, Q - cq)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    sign = np.diag([1, 1, np.sign(d)])
    R = Vt.T @ sign @ U.T
    t = cq - R @ cp
    aligned = (R @ P.T).T + t
    rmsd = np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1)))
    return (R, t, rmsd)

def tm_score(pred_coords, ref_coords, L_ref):
    if L_ref < 16:
        return 0.0
    d0 = max(1.24 * (L_ref - 15) ** (1.0 / 3.0) - 1.8, 0.5)
    d_sq = np.sum((pred_coords - ref_coords) ** 2, axis=1)
    return float(np.sum(1.0 / (1.0 + d_sq / d0 ** 2)) / L_ref)

def find_target_chain(chains, target_seq):
    aligner = _make_aligner()
    best_cid, best_ratio = (None, 0.0)
    for cid, data in chains.items():
        if data['type'] != 'protein':
            continue
        score = aligner.score(target_seq, data['seq'])
        max_possible = 2 * max(len(data['seq']), 1)
        ratio = score / max_possible
        if ratio > best_ratio:
            best_ratio = ratio
            best_cid = cid
    return (best_cid, best_ratio)

def score_prediction(pred_path, orig_path, target_seq=None, template_path=None, pred_target_chain=None):
    try:
        pred_st = safe_read_structure(pred_path)
        orig_st = safe_read_structure(orig_path)
        pred_chains = get_all_chains(pred_st)
        orig_chains = get_all_chains(orig_st)
        if not pred_chains:
            return {'error': 'n_polymer_chains=0 file=prediction'}
        if not orig_chains:
            return {'error': 'n_polymer_chains=0 file=original'}
        if target_seq:
            if pred_target_chain is None:
                pred_target_cid, _ = find_target_chain(pred_chains, target_seq)
            else:
                pred_target_cid = pred_target_chain
            orig_target_cid, _ = find_target_chain(orig_chains, target_seq)
        else:
            protein_cids = sorted((cid for cid, d in pred_chains.items() if d['type'] == 'protein'))
            pred_target_cid = protein_cids[-1] if protein_cids else None
            if pred_target_cid:
                orig_target_cid, _ = find_target_chain(orig_chains, pred_chains[pred_target_cid]['seq'])
            else:
                orig_target_cid = None
        if pred_target_cid is None:
            return {'error': 'missing=target_chain file=prediction'}
        if orig_target_cid is None:
            return {'error': 'missing=target_chain file=original'}
        if template_path and os.path.exists(template_path):
            tmpl_st = safe_read_structure(template_path)
            tmpl_chains = get_all_chains(tmpl_st)
        else:
            tmpl_chains = {k: v for k, v in orig_chains.items() if k != orig_target_cid}
        pred_template = {k: v for k, v in pred_chains.items() if k != pred_target_cid}
        aligner = _make_aligner()
        all_pred_tmpl_coords = []
        all_tmpl_ref_coords = []
        used_tmpl = set()
        match_log = []
        for pcid, pdata in sorted(pred_template.items()):
            best_tcid, best_score = (None, 0)
            for tcid, tdata in tmpl_chains.items():
                if tcid in used_tmpl or tdata['type'] != pdata['type']:
                    continue
                sc = aligner.score(pdata['seq'], tdata['seq'])
                if sc > best_score:
                    best_score = sc
                    best_tcid = tcid
            if best_tcid is None:
                continue
            used_tmpl.add(best_tcid)
            idxs_p, idxs_t = seq_align_pair(pdata['seq'], tmpl_chains[best_tcid]['seq'])
            if len(idxs_p) < 2:
                continue
            pc = pdata['coords'][idxs_p]
            tc = tmpl_chains[best_tcid]['coords'][idxs_t]
            all_pred_tmpl_coords.append(pc)
            all_tmpl_ref_coords.append(tc)
            match_log.append(f'{pcid}<->{best_tcid}({len(idxs_p)})')
        if not all_pred_tmpl_coords:
            return {'error': 'n_template_chains_matched=0'}
        pred_tmpl_all = np.concatenate(all_pred_tmpl_coords)
        tmpl_ref_all = np.concatenate(all_tmpl_ref_coords)
        R, t, template_rmsd = kabsch(pred_tmpl_all, tmpl_ref_all)
        template_flag = ''
        if template_rmsd > 2.0:
            template_flag = f'template_rmsd={template_rmsd:.2f} template_rmsd_gt=2.0'
        pred_tgt = pred_chains[pred_target_cid]
        orig_tgt = orig_chains[orig_target_cid]
        idxs_pt, idxs_ot = seq_align_pair(pred_tgt['seq'], orig_tgt['seq'])
        if len(idxs_pt) < 5:
            return {'error': f'n_target_pairs_lt_5 n=({len(idxs_pt)})'}
        pred_tgt_coords = pred_tgt['coords'][idxs_pt]
        orig_tgt_coords = orig_tgt['coords'][idxs_ot]
        pred_tgt_aligned = (R @ pred_tgt_coords.T).T + t
        L_ref = len(orig_tgt['coords'])
        tgt_rmsd = float(np.sqrt(np.mean(np.sum((pred_tgt_aligned - orig_tgt_coords) ** 2, axis=1))))
        tms = tm_score(pred_tgt_aligned, orig_tgt_coords, L_ref)
        return {'tm_score': round(tms, 4), 'target_rmsd': round(tgt_rmsd, 2), 'template_rmsd': round(template_rmsd, 2), 'template_flag': template_flag, 'n_template_atoms': len(pred_tmpl_all), 'n_target_aligned': len(idxs_pt), 'L_ref_target': L_ref, 'template_chain_matches': ', '.join(match_log), 'pred_target_chain': pred_target_cid, 'orig_target_chain': orig_target_cid, 'error': None}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {'error': str(e)}
