import json
import os
import time
from collections import defaultdict
from pathlib import Path

import freesasa
import gemmi
import numpy as np
from Bio.Align import PairwiseAligner
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist

ROSETTA_INIT_FLAGS = '-mute all -ignore_unrecognized_res true -ignore_zero_occupancy false'
USE_ROSETTA = False
SFXN = None
pose_from_pdb = None
InterfaceAnalyzerMover = None
requests = None
UNIPROT_CACHE = {}
_7k00_kdtree = None
_7k00_all_chain_ids = []
_7k00_chain_all_atoms = {}


three_to_one = lambda x: protein_letters_3to1[x.capitalize()]


HBOND_DON = {'N', 'NE', 'NE1', 'NE2', 'ND1', 'ND2', 'NH1', 'NH2', 'NZ', 'OG', 'OG1', 'OH', 'SG'}


HBOND_ACC = {'O', 'OD1', 'OD2', 'OE1', 'OE2', 'OG', 'OG1', 'OH', 'ND1', 'NE2', 'SD', 'SG'}


POS_Q = {'ARG': ['NH1', 'NH2', 'NE'], 'LYS': ['NZ'], 'HIS': ['ND1', 'NE2']}


NEG_Q = {'ASP': ['OD1', 'OD2'], 'GLU': ['OE1', 'OE2']}


GEO_FEATS = ['delta_sasa_total', 'delta_sasa_target', 'delta_sasa_receptor', 'hydrophobic_fraction', 'n_hbonds', 'n_salt_bridges', 'n_contacts_8A', 'n_contacts_12A', 'n_if_res_target', 'n_if_res_receptor', 'clash_count', 'sc_approx', 'gap_distance_mean', 'gap_distance_std', 'interface_planarity']


ROS_FEATS = ['rosetta_dG', 'rosetta_dSASA', 'rosetta_packstat', 'rosetta_nres_total', 'rosetta_dG_per_res', 'rosetta_delta_unsat', 'rosetta_total_hbond_E']


def fetch_uniprot_sequence(uniprot_id, retries=3):
    if uniprot_id in UNIPROT_CACHE:
        return UNIPROT_CACHE[uniprot_id]
    url = f'https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta'
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                lines = resp.text.strip().split('\n')
                seq = ''.join((l.strip() for l in lines if not l.startswith('>')))
                UNIPROT_CACHE[uniprot_id] = seq
                return seq
            elif resp.status_code == 429:
                time.sleep(2 ** attempt)
            else:
                return None
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return None


def extract_chain_sequence(structure, chain_id):
    seq = []
    for res in structure[0][chain_id].get_residues():
        if is_aa(res, standard=True):
            try:
                seq.append(three_to_one(res.get_resname()))
            except KeyError:
                seq.append('X')
    return ''.join(seq)


def identify_target_chain(structure, uniprot_seq):
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5
    best_chain, best_score, best_identity = (None, -np.inf, 0.0)
    for chain in structure[0].get_chains():
        cid = chain.id
        chain_seq = extract_chain_sequence(structure, cid)
        if len(chain_seq) < 10:
            continue
        alignments = aligner.align(uniprot_seq, chain_seq)
        score = alignments.score
        aln = alignments[0]
        n_matches = 0
        for (ts, te), (qs, qe) in zip(aln.aligned[0], aln.aligned[1]):
            for tp, qp in zip(range(ts, te), range(qs, qe)):
                if uniprot_seq[tp] == chain_seq[qp]:
                    n_matches += 1
        identity = n_matches / max(len(uniprot_seq), 1)
        if score > best_score:
            best_score = score
            best_chain = cid
            best_identity = identity
    return (best_chain, best_identity)


def get_atoms_by_chains(structure, chain_ids, protein_only=True):
    atoms = []
    for chain in structure[0].get_chains():
        if chain.id in chain_ids:
            for res in chain.get_residues():
                if protein_only and (not is_aa(res, standard=True)):
                    continue
                for atom in res.get_atoms():
                    atoms.append(atom)
    return atoms


def atoms_to_coords(atoms):
    return np.array([a.get_vector().get_array() for a in atoms])


def get_cb_coords(atoms):
    coords, seen = ([], set())
    for a in atoms:
        res = a.get_parent()
        rid = (res.get_parent().id, res.get_id())
        if rid in seen:
            continue
        if a.get_name() == 'CB':
            coords.append(a.get_vector().get_array())
            seen.add(rid)
        elif a.get_name() == 'CA' and res.get_resname() == 'GLY':
            coords.append(a.get_vector().get_array())
            seen.add(rid)
    return np.array(coords) if coords else np.empty((0, 3))


class ProteinOnlySelect(Select):

    def __init__(self, chain_ids):
        self.chain_ids = chain_ids

    def accept_chain(self, chain):
        return chain.id in self.chain_ids

    def accept_residue(self, residue):
        return is_aa(residue, standard=True)


class AllResidueSelect(Select):

    def __init__(self, chain_ids):
        self.chain_ids = chain_ids

    def accept_chain(self, chain):
        return chain.id in self.chain_ids

    def accept_residue(self, residue):
        return True

    def accept_atom(self, atom):
        return True


def save_chains_pdb_protein(structure, chain_ids, filepath):
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(filepath), ProteinOnlySelect(chain_ids))


def save_chains_pdb_all(structure, chain_ids, filepath):
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(filepath), AllResidueSelect(chain_ids))


def compute_sasa(pdb_path):
    try:
        s = freesasa.Structure(str(pdb_path))
        return freesasa.calc(s).totalArea()
    except:
        return None


def compute_delta_sasa(structure, target_chain, receptor_chains, tmpdir):
    all_chains = {target_chain} | set(receptor_chains)
    p_cx = os.path.join(tmpdir, 'cx.pdb')
    p_t = os.path.join(tmpdir, 'tgt.pdb')
    p_r = os.path.join(tmpdir, 'rec.pdb')
    save_chains_pdb_protein(structure, all_chains, p_cx)
    save_chains_pdb_protein(structure, {target_chain}, p_t)
    save_chains_pdb_protein(structure, set(receptor_chains), p_r)
    sa_cx, sa_t, sa_r = (compute_sasa(p_cx), compute_sasa(p_t), compute_sasa(p_r))
    if any((v is None for v in [sa_cx, sa_t, sa_r])):
        return (None, None, None, None)
    dt = sa_t + sa_r - sa_cx
    frac = sa_t / max(sa_t + sa_r, 1e-06)
    try:
        c_cx = freesasa.classifyResults(freesasa.calc(freesasa.Structure(p_cx)), freesasa.Structure(p_cx))
        c_t = freesasa.classifyResults(freesasa.calc(freesasa.Structure(p_t)), freesasa.Structure(p_t))
        c_r = freesasa.classifyResults(freesasa.calc(freesasa.Structure(p_r)), freesasa.Structure(p_r))
        hf = (c_t['Apolar'] + c_r['Apolar'] - c_cx['Apolar']) / max(dt, 1e-06)
    except:
        hf = np.nan
    return (dt, dt * frac, dt * (1 - frac), hf)


def count_hbonds(t_atoms, r_atoms, cutoff=3.5):
    td = np.array([a.get_vector().get_array() for a in t_atoms if a.get_name() in HBOND_DON])
    ta = np.array([a.get_vector().get_array() for a in t_atoms if a.get_name() in HBOND_ACC])
    rd = np.array([a.get_vector().get_array() for a in r_atoms if a.get_name() in HBOND_DON])
    ra = np.array([a.get_vector().get_array() for a in r_atoms if a.get_name() in HBOND_ACC])
    c = 0
    if len(td) > 0 and len(ra) > 0:
        c += np.sum(cdist(td, ra) < cutoff)
    if len(rd) > 0 and len(ta) > 0:
        c += np.sum(cdist(rd, ta) < cutoff)
    return c


def _charged(atoms, d):
    c = [a.get_vector().get_array() for a in atoms if a.get_parent().get_resname() in d and a.get_name() in d[a.get_parent().get_resname()]]
    return np.array(c) if c else np.empty((0, 3))


def count_salt_bridges(t_atoms, r_atoms, cutoff=4.0):
    c = 0
    tp, tn, rp, rn = (_charged(t_atoms, POS_Q), _charged(t_atoms, NEG_Q), _charged(r_atoms, POS_Q), _charged(r_atoms, NEG_Q))
    if len(tp) > 0 and len(rn) > 0:
        c += np.sum(cdist(tp, rn) < cutoff)
    if len(tn) > 0 and len(rp) > 0:
        c += np.sum(cdist(tn, rp) < cutoff)
    return c


def count_contacts(cb_t, cb_r, cutoff):
    if len(cb_t) == 0 or len(cb_r) == 0:
        return 0
    return int(np.sum(cdist(cb_t, cb_r) < cutoff))


def count_interface_res(cb_t, cb_r, cutoff=8.0):
    if len(cb_t) == 0 or len(cb_r) == 0:
        return (0, 0)
    d = cdist(cb_t, cb_r)
    return (int(np.any(d < cutoff, axis=1).sum()), int(np.any(d < cutoff, axis=0).sum()))


def count_clashes(t_atoms, r_atoms, cutoff=2.0):
    tc, rc = (atoms_to_coords(t_atoms), atoms_to_coords(r_atoms))
    if len(tc) == 0 or len(rc) == 0:
        return 0
    return sum((len(x) for x in KDTree(rc).query_ball_point(tc, r=cutoff)))


def compute_sc_approx(t_atoms, r_atoms, if_cut=5.0, nr=8.0):
    tc, rc = (atoms_to_coords(t_atoms), atoms_to_coords(r_atoms))
    if len(tc) < 5 or len(rc) < 5:
        return np.nan
    tr, tt = (KDTree(rc), KDTree(tc))
    tm = tr.query(tc)[0] < if_cut
    rm = tt.query(rc)[0] < if_cut
    if tm.sum() < 3 or rm.sum() < 3:
        return np.nan

    def _n(coords, all_c, mask):
        tree = KDTree(all_c)
        ns = []
        ifc = coords[mask]
        for pt in ifc:
            idx = tree.query_ball_point(pt, r=nr)
            if len(idx) < 3:
                ns.append(np.zeros(3))
                continue
            v = pt - all_c[idx].mean(0)
            nm = np.linalg.norm(v)
            ns.append(v / nm if nm > 1e-08 else np.zeros(3))
        return (np.array(ns), ifc)
    tn, ti = _n(tc, tc, tm)
    rn, ri = _n(rc, rc, rm)
    sv = []
    _, it = KDTree(ri).query(ti)
    for i in range(len(ti)):
        j = it[i]
        d = ri[j] - ti[i]
        dn = np.linalg.norm(d)
        if dn < 1e-08:
            continue
        dh = d / dn
        sv.append(np.dot(tn[i], dh) * np.dot(rn[j], -dh))
    _, ir = KDTree(ti).query(ri)
    for i in range(len(ri)):
        j = ir[i]
        d = ti[j] - ri[i]
        dn = np.linalg.norm(d)
        if dn < 1e-08:
            continue
        dh = d / dn
        sv.append(np.dot(rn[i], dh) * np.dot(tn[j], -dh))
    return float(np.median(sv)) if sv else np.nan


def compute_gap_stats(t_atoms, r_atoms, if_cut=5.0):
    tc, rc = (atoms_to_coords(t_atoms), atoms_to_coords(r_atoms))
    if len(tc) < 3 or len(rc) < 3:
        return (np.nan, np.nan)
    d2r = KDTree(rc).query(tc)[0]
    d2t = KDTree(tc).query(rc)[0]
    g = np.concatenate([d2r[d2r < if_cut], d2t[d2t < if_cut]])
    return (float(np.mean(g)), float(np.std(g))) if len(g) > 0 else (np.nan, np.nan)


def compute_planarity(cb_t, cb_r, cutoff=8.0):
    if len(cb_t) == 0 or len(cb_r) == 0:
        return np.nan
    d = cdist(cb_t, cb_r)
    ti = cb_t[np.any(d < cutoff, axis=1)]
    ri = cb_r[np.any(d < cutoff, axis=0)]
    if len(ti) == 0 or len(ri) == 0:
        return np.nan
    a = np.vstack([ti, ri])
    if len(a) < 4:
        return np.nan
    c = a - a.mean(0)
    _, _, Vt = np.linalg.svd(c)
    return float(np.sqrt(np.mean(np.abs(c @ Vt[-1]) ** 2)))


def compute_rosetta_features(structure, target_chain, receptor_chains, tmpdir):
    if not USE_ROSETTA:
        return {}
    all_chains = {target_chain} | set(receptor_chains)
    pdb_path = os.path.join(tmpdir, 'rosetta_full.pdb')
    save_chains_pdb_all(structure, all_chains, pdb_path)
    try:
        pose = pose_from_pdb(pdb_path)
    except Exception as e:
        return {'rosetta_error': f'pose_load: {e}'}
    try:
        SFXN(pose)
    except Exception as e:
        return {'rosetta_error': f'score_fail: {e}'}
    receptor_str = ''.join(sorted(receptor_chains))
    interface_def = f'{target_chain}_{receptor_str}'
    try:
        iam = InterfaceAnalyzerMover()
        iam.set_interface(interface_def)
        iam.set_scorefunction(SFXN)
        iam.set_compute_packstat(True)
        iam.set_compute_interface_sc(True)
        iam.set_compute_interface_delta_hbond_unsat(True)
        iam.set_compute_interface_energy(True)
        iam.set_pack_separated(True)
        iam.set_pack_input(False)
        iam.apply(pose)
        dG = iam.get_interface_dG()
        nres_s1 = iam.get_side1_nres()
        nres_s2 = iam.get_side2_nres()
        nres_total = nres_s1 + nres_s2
        return {'rosetta_dG': dG, 'rosetta_dSASA': iam.get_interface_delta_sasa(), 'rosetta_packstat': iam.get_interface_packstat(), 'rosetta_nres_side1': nres_s1, 'rosetta_nres_side2': nres_s2, 'rosetta_nres_total': nres_total, 'rosetta_dG_per_res': dG / max(nres_total, 1), 'rosetta_delta_unsat': iam.get_interface_delta_hbond_unsat(), 'rosetta_total_hbond_E': iam.get_total_Hbond_E(), 'rosetta_crossterm_E': iam.get_crossterm_interface_energy(), 'rosetta_separated_E': iam.get_separated_interface_energy(), 'rosetta_side1_score': iam.get_side1_score(), 'rosetta_side2_score': iam.get_side2_score(), 'rosetta_complexed_sasa': iam.get_complexed_sasa(), 'rosetta_error': None}
    except Exception as e:
        return {'rosetta_error': f'iam_fail: {e}'}


_7K00_CHAIN_UNIPROT = {'A': {'type': 'rRNA', 'description': '16S rRNA'}, 'B': {'type': 'protein', 'description': '30S ribosomal protein S2', 'uniprot': 'P0A7V0'}, 'C': {'type': 'protein', 'description': '30S ribosomal protein S3', 'uniprot': 'P0A7V3'}, 'D': {'type': 'protein', 'description': '30S ribosomal protein S4', 'uniprot': 'P0A7V8'}, 'E': {'type': 'protein', 'description': '30S ribosomal protein S5', 'uniprot': 'P0A7W1'}, 'F': {'type': 'protein', 'description': '30S ribosomal protein S6', 'uniprot': 'P02358'}, 'G': {'type': 'protein', 'description': '30S ribosomal protein S7', 'uniprot': 'P02359'}, 'H': {'type': 'protein', 'description': '30S ribosomal protein S8', 'uniprot': 'P0A7W7'}, 'I': {'type': 'protein', 'description': '30S ribosomal protein S9', 'uniprot': 'P0A7X3'}, 'J': {'type': 'protein', 'description': '30S ribosomal protein S10', 'uniprot': 'P0A7R5'}, 'K': {'type': 'protein', 'description': '30S ribosomal protein S11', 'uniprot': 'P0A7R9'}, 'L': {'type': 'protein', 'description': '30S ribosomal protein S12', 'uniprot': 'P0A7S3'}, 'M': {'type': 'protein', 'description': '30S ribosomal protein S13', 'uniprot': 'P0A7S9'}, 'N': {'type': 'protein', 'description': '30S ribosomal protein S14', 'uniprot': 'P0AG59'}, 'O': {'type': 'protein', 'description': '30S ribosomal protein S15', 'uniprot': 'P0ADZ4'}, 'P': {'type': 'protein', 'description': '30S ribosomal protein S16', 'uniprot': 'P0A7T3'}, 'Q': {'type': 'protein', 'description': '30S ribosomal protein S17', 'uniprot': 'P0AG63'}, 'R': {'type': 'protein', 'description': '30S ribosomal protein S18', 'uniprot': 'P0A7T7'}, 'S': {'type': 'protein', 'description': '30S ribosomal protein S19', 'uniprot': 'P0A7U3'}, 'T': {'type': 'protein', 'description': '30S ribosomal protein S20', 'uniprot': 'P0A7U7'}, 'U': {'type': 'protein', 'description': '30S ribosomal protein S21', 'uniprot': 'P68679'}, 'a': {'type': 'rRNA', 'description': '23S rRNA'}, 'b': {'type': 'rRNA', 'description': '5S rRNA'}, 'c': {'type': 'protein', 'description': '50S ribosomal protein L2', 'uniprot': 'P60422'}, 'd': {'type': 'protein', 'description': '50S ribosomal protein L3', 'uniprot': 'P60438'}, 'e': {'type': 'protein', 'description': '50S ribosomal protein L4', 'uniprot': 'P60723'}, 'f': {'type': 'protein', 'description': '50S ribosomal protein L5', 'uniprot': 'P62399'}, 'g': {'type': 'protein', 'description': '50S ribosomal protein L6', 'uniprot': 'P0AG55'}, 'h': {'type': 'protein', 'description': '50S ribosomal protein L9', 'uniprot': 'P0A7R1'}, 'i': {'type': 'protein', 'description': '50S ribosomal protein L13', 'uniprot': 'P0AA10'}, 'j': {'type': 'protein', 'description': '50S ribosomal protein L14', 'uniprot': 'P0ADY3'}, 'k': {'type': 'protein', 'description': '50S ribosomal protein L15', 'uniprot': 'P02413'}, 'l': {'type': 'protein', 'description': '50S ribosomal protein L16', 'uniprot': 'P0ADY7'}, 'm': {'type': 'protein', 'description': '50S ribosomal protein L17', 'uniprot': 'P0AG44'}, 'n': {'type': 'protein', 'description': '50S ribosomal protein L18', 'uniprot': 'P0C018'}, 'o': {'type': 'protein', 'description': '50S ribosomal protein L19', 'uniprot': 'P0A7K6'}, 'p': {'type': 'protein', 'description': '50S ribosomal protein L20', 'uniprot': 'P0A7L3'}, 'q': {'type': 'protein', 'description': '50S ribosomal protein L21', 'uniprot': 'P0AG48'}, 'r': {'type': 'protein', 'description': '50S ribosomal protein L22', 'uniprot': 'P61175'}, 's': {'type': 'protein', 'description': '50S ribosomal protein L23', 'uniprot': 'P0ADZ0'}, 't': {'type': 'protein', 'description': '50S ribosomal protein L24', 'uniprot': 'P60624'}, 'u': {'type': 'protein', 'description': '50S ribosomal protein L25', 'uniprot': 'P68919'}, 'v': {'type': 'protein', 'description': '50S ribosomal protein L27', 'uniprot': 'P0A7L8'}, 'w': {'type': 'protein', 'description': '50S ribosomal protein L28', 'uniprot': 'P0A7M2'}, 'x': {'type': 'protein', 'description': '50S ribosomal protein L29', 'uniprot': 'P0A7M6'}, 'y': {'type': 'protein', 'description': '50S ribosomal protein L30', 'uniprot': 'P0AG51'}, 'z': {'type': 'protein', 'description': '50S ribosomal protein L32', 'uniprot': 'P0A7N4'}, '0': {'type': 'protein', 'description': '50S ribosomal protein L33', 'uniprot': 'P0A7N9'}, '1': {'type': 'protein', 'description': '50S ribosomal protein L34', 'uniprot': 'P0A7P5'}, '2': {'type': 'protein', 'description': '50S ribosomal protein L35', 'uniprot': 'P0A7Q1'}, '3': {'type': 'protein', 'description': '50S ribosomal protein L36', 'uniprot': 'P0A7Q6'}, '4': {'type': 'protein', 'description': '50S ribosomal protein L31', 'uniprot': 'P0A7M9'}, 'X': {'type': 'rRNA', 'description': 'mRNA'}, 'Y': {'type': 'tRNA', 'description': 'A-site tRNA-val'}, 'Z': {'type': 'tRNA', 'description': 'P-site tRNA-fMet'}, '5': {'type': 'tRNA', 'description': 'E-site tRNA'}}


_GENE_CACHE = {}


def fetch_gene_name(uniprot_id):
    if uniprot_id in _GENE_CACHE:
        return _GENE_CACHE[uniprot_id]
    try:
        url = f'https://rest.uniprot.org/uniprotkb/{uniprot_id}.json'
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            genes = data.get('genes', [{}])
            gene_name = genes[0].get('geneName', {}).get('value', '') if genes else ''
            _GENE_CACHE[uniprot_id] = gene_name
            return gene_name
    except Exception:
        pass
    _GENE_CACHE[uniprot_id] = ''
    return ''


CLASH_CUTOFF = 2.0


SEVERE_FRAC_THRESH = 0.15


CONTACT_CUTOFF = 5.0


CLASSIFIER_THRESHOLD = 0.5


def identify_7k00_contacts(target_coords, contact_cutoff=5.0):
    if len(target_coords) == 0:
        return []
    contacts_by_chain = defaultdict(lambda: {'n_contacts': 0, 'min_dist': float('inf')})
    neighbors = _7k00_kdtree.query_ball_point(target_coords, r=contact_cutoff)
    for atom_neighbors in neighbors:
        for idx in atom_neighbors:
            chain_id = _7k00_all_chain_ids[idx]
            contacts_by_chain[chain_id]['n_contacts'] += 1
    result = []
    for chain_id, info in contacts_by_chain.items():
        chain_coords = _7k00_chain_all_atoms.get(chain_id)
        if chain_coords is not None:
            dists = cdist(target_coords, chain_coords).min(axis=0)
            min_dist = float(dists.min())
        else:
            min_dist = float('inf')
        lookup = _7K00_CHAIN_UNIPROT.get(chain_id, {})
        result.append({'7k00_chain': chain_id, 'n_contacts': info['n_contacts'], 'min_distance': min_dist, 'chain_type': lookup.get('type', 'unknown'), 'description': lookup.get('description', ''), 'uniprot_id': lookup.get('uniprot', ''), 'gene_name': lookup.get('gene', '')})
    result.sort(key=lambda x: -x['n_contacts'])
    return result


def check_interior_clashes(target_coords, clash_cutoff=2.0, severe_fraction=0.15):
    if len(target_coords) == 0:
        return (False, 0, 0.0, 0)
    clash_neighbors = _7k00_kdtree.query_ball_point(target_coords, r=clash_cutoff)
    n_total_clashes = sum((len(x) for x in clash_neighbors))
    n_clashing_atoms = sum((1 for x in clash_neighbors if len(x) > 0))
    frac_clashing = n_clashing_atoms / len(target_coords)
    is_interior = frac_clashing >= severe_fraction
    return (is_interior, n_clashing_atoms, frac_clashing, n_total_clashes)


FEATURE_COLS = GEO_FEATS + ROS_FEATS
ROSETTA_EXTRA = ['rosetta_nres_side1', 'rosetta_nres_side2', 'rosetta_crossterm_E', 'rosetta_separated_E',
                 'rosetta_side1_score', 'rosetta_side2_score', 'rosetta_complexed_sasa']
BURIAL_COLS = ['n_target_atoms', 'n_clash_atoms', 'frac_clashing', 'n_total_clashes', 'is_interior',
               'contact_chains', 'contact_genes', 'contact_uniprots', 'contact_descriptions', 'contact_details',
               'n_contact_chains']
CHAIN_TABLE_SOURCE = None
ASRUN_7K00_CHAIN_UNIPROT = _7K00_CHAIN_UNIPROT
OUTPUT_COLS = (['stem', 'uniprot_id', 'filepath', 'target_chain', 'chain_identity', 'n_chains'] + GEO_FEATS
               + ROS_FEATS + ROSETTA_EXTRA + ['rosetta_error', 'error', 'extraction_time_s', 'rosetta_requested']
               + BURIAL_COLS)


def init_rosetta(seed=None):
    global USE_ROSETTA, SFXN, pose_from_pdb, InterfaceAnalyzerMover
    import pyrosetta
    from pyrosetta import pose_from_pdb as _pose_from_pdb
    from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover as _iam
    flags = ROSETTA_INIT_FLAGS
    if seed is not None:
        flags = flags + ' -run:constant_seed true -run:jran %d' % int(seed)
    pyrosetta.init(flags, silent=True)
    pose_from_pdb = _pose_from_pdb
    InterfaceAnalyzerMover = _iam
    SFXN = ScoreFunctionFactory.create_score_function('ref2015')
    USE_ROSETTA = True
    return pyrosetta.__version__ if hasattr(pyrosetta, '__version__') else ''


def init_requests():
    global requests
    import requests as _requests
    requests = _requests


def load_binder_fasta(path):
    name = None
    n = 0
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                tok = line[1:].split()[0]
                parts = tok.split('|')
                name = parts[1] if len(parts) >= 3 else tok
                UNIPROT_CACHE[name] = ''
                n += 1
            elif name is not None:
                UNIPROT_CACHE[name] += line
    return n


def chain_table_from_cif(cif_path, _7k00_gemmi):
    _7k00_gemmi.setup_entities()
    _7k00_model = _7k00_gemmi[0]
    desc = {}
    try:
        block = gemmi.cif.read(cif_path).sole_block()
        for row in block.find('_entity.', ['id', 'pdbx_description']):
            desc[row.str(0)] = row.str(1)
    except Exception:
        desc = {}
    table = {}
    for chain in _7k00_model:
        polymer = chain.get_polymer()
        if len(polymer) == 0:
            continue
        ent = _7k00_gemmi.get_entity_of(polymer)
        if ent is None:
            continue
        ptype = polymer.check_polymer_type()
        info = {'type': 'protein' if ptype in (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD) else ptype.name,
                'description': desc.get(ent.name, '')}
        acc = [d.accession_code for d in getattr(ent, 'dbrefs', []) if d.accession_code]
        if acc:
            info['uniprot'] = acc[0]
        table[chain.name] = info
    return table


def load_gene_names():
    for chain_id, info in _7K00_CHAIN_UNIPROT.items():
        up = info.get('uniprot')
        if up:
            gene = fetch_gene_name(up)
            info['gene'] = gene
            time.sleep(0.05)
        else:
            info['gene'] = ''
    return sum(1 for info in _7K00_CHAIN_UNIPROT.values() if info.get('gene'))


def load_reference(cif_path, chain_table='auto'):
    global _7k00_kdtree, _7k00_all_chain_ids, _7k00_chain_all_atoms, _7K00_CHAIN_UNIPROT, CHAIN_TABLE_SOURCE
    _7k00_gemmi = gemmi.read_structure(cif_path)
    _7k00_model = _7k00_gemmi[0]
    _7k00_all_coords = []
    _7k00_all_chain_ids = []
    for chain in _7k00_model:
        for res in chain:
            for atom in res:
                _7k00_all_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                _7k00_all_chain_ids.append(chain.name)
    _7k00_all_coords = np.array(_7k00_all_coords, dtype=np.float32)
    _7k00_kdtree = KDTree(_7k00_all_coords)
    _7k00_chain_all_atoms = {}
    for chain in _7k00_model:
        coords = []
        for res in chain:
            for atom in res:
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
        if coords:
            _7k00_chain_all_atoms[chain.name] = np.array(coords, dtype=np.float32)
    if chain_table == 'auto':
        chain_table = 'asrun_7K00' if _7k00_gemmi.name.upper() == '7K00' else 'cif'
    if chain_table == 'cif':
        _7K00_CHAIN_UNIPROT = chain_table_from_cif(cif_path, _7k00_gemmi)
    else:
        _7K00_CHAIN_UNIPROT = ASRUN_7K00_CHAIN_UNIPROT
    CHAIN_TABLE_SOURCE = chain_table
    return len(_7k00_all_coords)


PDB_CHAIN_IDS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'


def shorten_chain_ids(structure):
    chains = list(structure[0].get_chains())
    used = {c.id for c in chains if len(c.id) == 1}
    free = [x for x in PDB_CHAIN_IDS if x not in used]
    renamed = {}
    for c in chains:
        if len(c.id) > 1:
            if not free:
                raise ValueError('error=too_many_chains_for_pdb')
            renamed[c.id] = free.pop(0)
    for old, new in renamed.items():
        structure[0][old].id = new
    return renamed


def extract_all_features(cif_path, uniprot_id, tmpdir, target_chain=None):
    parser_local = MMCIFParser(QUIET=True)
    try:
        structure = parser_local.get_structure('s', cif_path)
        renamed = shorten_chain_ids(structure)
    except Exception as e:
        return {'error': f'parse_fail: {e}'}
    original = {new: old for old, new in renamed.items()}
    if target_chain is not None:
        target_chain = renamed.get(target_chain, target_chain)
    if target_chain is None:
        uniprot_seq = UNIPROT_CACHE.get(uniprot_id)
        if uniprot_seq is None:
            uniprot_seq = fetch_uniprot_sequence(uniprot_id)
        if uniprot_seq is None:
            return {'error': 'no_uniprot_seq'}
        target_chain, identity = identify_target_chain(structure, uniprot_seq)
        if target_chain is None or identity < 0.3:
            return {'error': f'no_matching_chain (best identity={identity:.2f})'}
    else:
        identity = np.nan
        if target_chain not in [c.id for c in structure[0].get_chains()]:
            return {'error': 'no_matching_chain'}
    all_chains = [c.id for c in structure[0].get_chains()]
    receptor_chains = [c for c in all_chains if c != target_chain]
    if not receptor_chains:
        return {'error': 'no_receptor_chains'}
    t_atoms = get_atoms_by_chains(structure, {target_chain}, protein_only=True)
    r_atoms = get_atoms_by_chains(structure, set(receptor_chains), protein_only=True)
    if len(t_atoms) < 10:
        return {'error': 'too_few_target_atoms'}
    cb_t = get_cb_coords(t_atoms)
    cb_r = get_cb_coords(r_atoms)
    f = {'target_chain': original.get(target_chain, target_chain), 'chain_identity': identity, 'n_chains': len(all_chains)}
    dt, dt_t, dt_r, hf = compute_delta_sasa(structure, target_chain, receptor_chains, tmpdir)
    f['delta_sasa_total'] = dt
    f['delta_sasa_target'] = dt_t
    f['delta_sasa_receptor'] = dt_r
    f['hydrophobic_fraction'] = hf
    f['n_hbonds'] = count_hbonds(t_atoms, r_atoms)
    f['n_salt_bridges'] = count_salt_bridges(t_atoms, r_atoms)
    f['n_contacts_8A'] = count_contacts(cb_t, cb_r, 8.0)
    f['n_contacts_12A'] = count_contacts(cb_t, cb_r, 12.0)
    nit, nir = count_interface_res(cb_t, cb_r, 8.0)
    f['n_if_res_target'] = nit
    f['n_if_res_receptor'] = nir
    f['clash_count'] = count_clashes(t_atoms, r_atoms)
    f['sc_approx'] = compute_sc_approx(t_atoms, r_atoms)
    gm, gs = compute_gap_stats(t_atoms, r_atoms)
    f['gap_distance_mean'] = gm
    f['gap_distance_std'] = gs
    f['interface_planarity'] = compute_planarity(cb_t, cb_r)
    if USE_ROSETTA:
        ros = compute_rosetta_features(structure, target_chain, receptor_chains, tmpdir)
        f.update(ros)
    f['error'] = None
    return f


def burial_and_contacts(cif_path, target_chain_id):
    result = {}
    pred_gemmi = gemmi.read_structure(cif_path)
    target_coords = []
    for res in pred_gemmi[0][target_chain_id]:
        for atom in res:
            target_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
    target_coords = np.array(target_coords, dtype=np.float32)
    is_interior, n_clash_atoms, frac_clash, n_total_clashes = check_interior_clashes(
        target_coords, clash_cutoff=CLASH_CUTOFF, severe_fraction=SEVERE_FRAC_THRESH)
    result['n_target_atoms'] = int(len(target_coords))
    result['n_clash_atoms'] = n_clash_atoms
    result['frac_clashing'] = float(frac_clash)
    result['n_total_clashes'] = n_total_clashes
    result['is_interior'] = bool(is_interior)
    contacts = identify_7k00_contacts(target_coords, contact_cutoff=CONTACT_CUTOFF)
    result['contact_chains'] = '; '.join((c['7k00_chain'] for c in contacts))
    result['contact_genes'] = '; '.join((c['gene_name'] for c in contacts if c['gene_name']))
    result['contact_uniprots'] = '; '.join((c['uniprot_id'] for c in contacts if c['uniprot_id']))
    result['contact_descriptions'] = '; '.join((c['description'] for c in contacts if c['description']))
    result['contact_details'] = json.dumps(contacts)
    result['n_contact_chains'] = len(contacts)
    return result


def featurize(cif_path, uniprot_id, tmpdir, target_chain=None):
    t0 = time.time()
    row = {'stem': Path(cif_path).stem, 'uniprot_id': uniprot_id, 'filepath': str(cif_path)}
    feats = extract_all_features(str(cif_path), uniprot_id, tmpdir, target_chain=target_chain)
    row.update(feats)
    row['rosetta_requested'] = bool(USE_ROSETTA)
    if not feats.get('error') and _7k00_kdtree is not None:
        try:
            row.update(burial_and_contacts(str(cif_path), feats['target_chain']))
        except Exception as e:
            row['error'] = f'contact_analysis: {e}'
    row['extraction_time_s'] = time.time() - t0
    return row
