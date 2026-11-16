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


def patch_boltz_for_hard_clamping():

    def find_boltz_path():
        try:
            import boltz
            return os.path.dirname(boltz.__file__)
        except ImportError:
            for sp in site.getsitepackages():
                candidate = os.path.join(sp, 'boltz')
                if os.path.exists(candidate):
                    return candidate
            raise RuntimeError('error=boltz_not_found')
    BOLTZ_PATH = find_boltz_path()
    DIFFUSION_PATH = os.path.join(BOLTZ_PATH, 'model', 'modules', 'diffusionv2.py')
    BOLTZ2_MODEL_PATH = os.path.join(BOLTZ_PATH, 'model', 'models', 'boltz2.py')
    for fpath in [DIFFUSION_PATH, BOLTZ2_MODEL_PATH]:
        backup = fpath + '.backup'
        if os.path.exists(backup):
            shutil.copy(backup, fpath)
        else:
            shutil.copy(fpath, backup)
    with open(DIFFUSION_PATH, 'r') as f:
        code = f.read()
    _PATCH_VERSION_MARKER = 'if _bc != clamp_mask.shape[0]:'
    _already_patched = _PATCH_VERSION_MARKER in code
    if not _already_patched:
        backup = DIFFUSION_PATH + '.orig'
        if 'clamp_coords=None' in code and os.path.exists(backup):
            shutil.copy(backup, DIFFUSION_PATH)
            with open(DIFFUSION_PATH, 'r') as f:
                code = f.read()
        code = code.replace('def sample(\n        self,\n        atom_mask,\n        num_sampling_steps=None,\n        multiplicity=1,\n        max_parallel_samples=None,\n        steering_args=None,\n        **network_condition_kwargs,\n    ):', 'def sample(\n        self,\n        atom_mask,\n        num_sampling_steps=None,\n        multiplicity=1,\n        max_parallel_samples=None,\n        steering_args=None,\n        clamp_coords=None,\n        clamp_mask=None,\n        free_init_coords=None,\n        free_init_mask=None,\n        **network_condition_kwargs,\n    ):')
        code = code.replace('shape = (*atom_mask.shape, 3)\n\n        # get the schedule', 'shape = (*atom_mask.shape, 3)\n\n        # === HARD CLAMP SETUP (Procrustes) ===\n        use_clamping = clamp_coords is not None and clamp_mask is not None\n        if use_clamping:\n            clamp_coords = clamp_coords.repeat_interleave(multiplicity, 0).to(atom_mask.device)\n            clamp_mask  = clamp_mask.repeat_interleave(multiplicity, 0).to(atom_mask.device)\n            clamp_mask_3d = clamp_mask.unsqueeze(-1).expand(-1, -1, 3)\n            _ncl = clamp_mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1).float()\n            _cl_com = (clamp_coords * clamp_mask_3d.float()).sum(dim=1, keepdim=True) / _ncl\n            clamp_ref = (clamp_coords - _cl_com).float()\n            print(f"stage=clamp_setup clamped_atoms={clamp_mask[0].sum().item():.0f}")\n\n            _use_free_init_hints = (free_init_coords is not None\n                                    and free_init_mask is not None)\n            if _use_free_init_hints:\n                free_init_coords = free_init_coords.repeat_interleave(multiplicity, 0).to(atom_mask.device)\n                free_init_mask = free_init_mask.repeat_interleave(multiplicity, 0).to(atom_mask.device)\n                free_init_mask_3d = free_init_mask.unsqueeze(-1).expand(-1, -1, 3)\n                print(f"stage=clamp_setup free_hint_atoms={free_init_mask[0].sum().item():.0f}")\n        else:\n            use_clamping = False\n            _use_free_init_hints = False\n        # === END SETUP ===\n\n        # get the schedule')
        code = code.replace('atom_coords = init_sigma * torch.randn(shape, device=self.device)\n        token_repr = None', 'atom_coords = init_sigma * torch.randn(shape, device=self.device)\n\n        # === HARD CLAMP INIT ===\n        if use_clamping:\n            _init_noise = init_sigma * torch.randn_like(clamp_ref)\n            atom_coords = torch.where(\n                clamp_mask_3d,\n                (clamp_ref + _init_noise).to(atom_coords.dtype),\n                atom_coords,\n            )\n\n            _free_mask = (~clamp_mask) & atom_mask.bool()\n            if _free_mask.any():\n                _cl_com_init = (clamp_ref * clamp_mask_3d.float()).sum(1, keepdim=True) / clamp_mask.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1).float()\n                _n_free = _free_mask.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1).float()\n\n                _free_offsets = 30.0 * torch.randn_like(atom_coords)\n                _free_init = _cl_com_init + _free_offsets + init_sigma * torch.randn_like(atom_coords)\n\n                if _use_free_init_hints:\n                    _hint_coords_centered = (free_init_coords - _cl_com).float()\n                    _hint_init = _hint_coords_centered + 3.0 * torch.randn_like(atom_coords) + init_sigma * torch.randn_like(atom_coords)\n                    _free_init = torch.where(free_init_mask_3d, _hint_init, _free_init)\n\n                _free_mask_3d = _free_mask.unsqueeze(-1).expand(-1, -1, 3)\n                atom_coords = torch.where(\n                    _free_mask_3d,\n                    _free_init.to(atom_coords.dtype),\n                    atom_coords,\n                )\n                if _use_free_init_hints:\n                    print("stage=clamp_init free=hint_or_sphere sphere_A=30")\n                else:\n                    print("stage=clamp_init free=sphere sphere_A=30")\n            print("stage=clamp_init clamped=template_plus_noise")\n        # === END INIT ===\n\n        token_repr = None')
        code = code.replace('if self.alignment_reverse_diff:\n                with torch.autocast("cuda", enabled=False):\n                    atom_coords_noisy = weighted_rigid_align(\n                        atom_coords_noisy.float(),\n                        atom_coords_denoised.float(),\n                        atom_mask.float(),\n                        atom_mask.float(),\n                    )', 'if self.alignment_reverse_diff and not use_clamping:\n                with torch.autocast("cuda", enabled=False):\n                    atom_coords_noisy = weighted_rigid_align(\n                        atom_coords_noisy.float(),\n                        atom_coords_denoised.float(),\n                        atom_mask.float(),\n                        atom_mask.float(),\n                    )')
        code = code.replace('atom_coords = atom_coords_next\n\n        return dict(sample_atom_coords=atom_coords', '# === HARD CLAMP OVERRIDE (NaN-proof Procrustes) ===\n            if use_clamping:\n                _bc = atom_coords_next.shape[0]\n                if _bc != clamp_mask.shape[0]:\n                    clamp_mask = clamp_mask[:_bc]\n                    clamp_mask_3d = clamp_mask_3d[:_bc]\n                    clamp_ref = clamp_ref[:_bc]\n                with torch.amp.autocast("cuda", enabled=False):\n                    _ac  = atom_coords_next.float()\n                    _ref = clamp_ref.float()\n                    _m   = clamp_mask\n                    _m3  = clamp_mask_3d.float()\n                    _nc  = _m.sum(1, keepdim=True).unsqueeze(-1).clamp(min=1).float()\n\n                    _has_nan_clamped = torch.isnan(_ac) & _m3.bool()\n                    if _has_nan_clamped.any():\n                        _ac = torch.where(_has_nan_clamped, _ref, _ac)\n\n                    _pred_com = (_ac  * _m3).sum(1, keepdim=True) / _nc\n                    _ref_com  = (_ref * _m3).sum(1, keepdim=True) / _nc\n\n                    _pred_c = (_ac  - _pred_com) * _m3\n                    _ref_c  = (_ref - _ref_com)  * _m3\n\n                    _H = torch.einsum("bni,bnj->bij", _ref_c, _pred_c)\n                    _H = _H + 1e-6 * torch.eye(3, device=_H.device).unsqueeze(0)\n\n                    try:\n                        _U, _S, _Vh = torch.linalg.svd(_H)\n                        _det = torch.det(_Vh.mT @ _U.mT)\n                        _sign = torch.eye(3, device=_ac.device).unsqueeze(0).expand(_ac.shape[0], -1, -1).clone()\n                        _sign[:, 2, 2] = _det.sign()\n                        _R = _Vh.mT @ _sign @ _U.mT\n                        _aligned = torch.einsum("bij,bnj->bni", _R, _ref - _ref_com) + _pred_com\n                    except Exception as _svd_e:\n                        if step_idx % 50 == 0:\n                            print(f"stage=clamp step={step_idx+1} svd=fallback error={type(_svd_e).__name__}")\n                        _aligned = _ref - _ref_com + _pred_com\n\n                _REPULSE_SIGMA_THRESH = 200.0\n                _REPULSE_MIN_DIST = 4.0\n                _REPULSE_STRENGTH = 5.0\n                _REPULSE_TOP_K = 4\n                _REPULSE_SUBSAMPLE = 5\n                if sigma_t < _REPULSE_SIGMA_THRESH:\n                    with torch.amp.autocast("cuda", enabled=False):\n                        _free_mask_here = (~clamp_mask) & atom_mask.bool()\n                        for b in range(atom_coords_next.shape[0]):\n                            _fi = _free_mask_here[b].nonzero(as_tuple=True)[0]\n                            _ci = clamp_mask[b].nonzero(as_tuple=True)[0]\n                            if len(_fi) == 0 or len(_ci) == 0:\n                                continue\n                            _ci_sub = _ci[::_REPULSE_SUBSAMPLE]\n                            _fc = atom_coords_next[b, _fi].float()\n                            _tc = _aligned[b, _ci_sub].float()\n                            _dists = torch.cdist(_fc, _tc)\n                            _k = min(_REPULSE_TOP_K, _dists.shape[1])\n                            _topk_d, _topk_i = _dists.topk(_k, dim=1, largest=False)\n                            _mask = _topk_d < _REPULSE_MIN_DIST\n                            if _mask.any():\n                                _fc_exp = _fc.unsqueeze(1).expand(-1, _k, -1)\n                                _nearest_tc = _tc[_topk_i]\n                                _direction = _fc_exp - _nearest_tc\n                                _dnorm = _direction.norm(dim=2, keepdim=True).clamp(min=0.01)\n                                _direction = _direction / _dnorm\n                                _anneal = 1.0 - (sigma_t / _REPULSE_SIGMA_THRESH)\n                                _overlap = (_REPULSE_MIN_DIST - _topk_d).clamp(min=0.0)\n                                _push_per_pair = _direction * (\n                                    _overlap.unsqueeze(-1) / _REPULSE_MIN_DIST\n                                ) * _REPULSE_STRENGTH * _anneal\n                                _push_per_pair = _push_per_pair * _mask.unsqueeze(-1).float()\n                                _push = _push_per_pair.sum(dim=1)\n                                _MAX_PUSH = 6.0\n                                _push_norm = _push.norm(dim=1, keepdim=True).clamp(min=1e-6)\n                                _push_scale = (_MAX_PUSH / _push_norm).clamp(max=1.0)\n                                _push = _push * _push_scale\n                                atom_coords_next[b, _fi] += _push.to(atom_coords_next.dtype)\n\n                _clamp_noise = sigma_t * torch.randn_like(atom_coords_next)\n                atom_coords_next = torch.where(\n                    clamp_mask_3d,\n                    (_aligned + _clamp_noise).to(atom_coords_next.dtype),\n                    atom_coords_next,\n                )\n\n                _free_nan = torch.isnan(atom_coords_next) & (~clamp_mask_3d)\n                if _free_nan.any():\n                    _replacement = sigma_t * torch.randn_like(atom_coords_next)\n                    with torch.amp.autocast("cuda", enabled=False):\n                        _clamp_com_now = (_aligned * _m3).sum(1, keepdim=True) / _nc\n                    _replacement = _replacement + _clamp_com_now.to(_replacement.dtype)\n                    atom_coords_next = torch.where(_free_nan, _replacement, atom_coords_next)\n\n                if step_idx % 50 == 0 or step_idx == num_sampling_steps - 1:\n                    with torch.no_grad():\n                        _has_nan = torch.isnan(atom_coords_next).any().item()\n                        _free_m = (~_m) & atom_mask.bool()\n                        if _free_m[0].any() and not _has_nan:\n                            _free_com = atom_coords_next[0, _free_m[0]].mean(0)\n                            _clamp_com_log = _aligned[0, _m[0]].mean(0)\n                            _sep = (_free_com - _clamp_com_log).norm().item()\n                        else:\n                            _sep = float(\'nan\')\n                        print(f"stage=clamp step={step_idx+1} steps={num_sampling_steps} sigma={sigma_t:.3f} free_clamp_com_A={_sep:.1f} nan={int(bool(_has_nan))}")\n\n                if sigma_t < 1.0 and torch.isnan(atom_coords_next).any():\n                    print(f"stage=clamp step={step_idx+1} error=nan sigma={sigma_t:.3f}")\n                    break\n            # === END CLAMP ===\n\n            atom_coords = atom_coords_next\n\n        return dict(sample_atom_coords=atom_coords')
        with open(DIFFUSION_PATH, 'w') as f:
            f.write(code)
    with open(BOLTZ2_MODEL_PATH, 'r') as f:
        code = f.read()
    _BOLTZ2_PATCH_MARKER = 'free_init_coords=feats.get'
    _boltz2_already_patched = _BOLTZ2_PATCH_MARKER in code
    if not _boltz2_already_patched:
        backup = BOLTZ2_MODEL_PATH + '.orig'
        if 'clamp_coords=feats.get' in code and os.path.exists(backup):
            shutil.copy(backup, BOLTZ2_MODEL_PATH)
            with open(BOLTZ2_MODEL_PATH, 'r') as f:
                code = f.read()
        code = code.replace('struct_out = self.structure_module.sample(\n                        s_trunk=s.float(),\n                        s_inputs=s_inputs.float(),\n                        feats=feats,\n                        num_sampling_steps=num_sampling_steps,\n                        atom_mask=feats["atom_pad_mask"].float(),\n                        multiplicity=diffusion_samples,\n                        max_parallel_samples=max_parallel_samples,\n                        steering_args=self.steering_args,\n                        diffusion_conditioning=diffusion_conditioning,\n                    )', 'struct_out = self.structure_module.sample(\n                        s_trunk=s.float(),\n                        s_inputs=s_inputs.float(),\n                        feats=feats,\n                        num_sampling_steps=num_sampling_steps,\n                        atom_mask=feats["atom_pad_mask"].float(),\n                        multiplicity=diffusion_samples,\n                        max_parallel_samples=max_parallel_samples,\n                        steering_args=self.steering_args,\n                        diffusion_conditioning=diffusion_conditioning,\n                        clamp_coords=feats.get("clamp_coords"),\n                        clamp_mask=feats.get("clamp_mask"),\n                        free_init_coords=feats.get("free_init_coords"),\n                        free_init_mask=feats.get("free_init_mask"),\n                    )')
        with open(BOLTZ2_MODEL_PATH, 'w') as f:
            f.write(code)
    mods = [m for m in sys.modules.keys() if m.startswith('boltz')]
    for m in mods:
        del sys.modules[m]
    return {'boltz_path': BOLTZ_PATH, 'diffusion_path': DIFFUSION_PATH, 'model_path': BOLTZ2_MODEL_PATH}


def create_clamp_mask_all_chains(feats, template_coords, template_lookup, struct_data, template_chain_names, free_chain_names=None, free_init_anchor_xyz=None):
    if free_chain_names is None:
        free_chain_names = []
    free_chain_names = set(free_chain_names)
    template_chain_names = set(template_chain_names)
    batch_size = feats['atom_pad_mask'].shape[0]
    n_atoms = feats['atom_pad_mask'].shape[1]
    dev = feats['atom_pad_mask'].device
    clamp_coords = torch.zeros(batch_size, n_atoms, 3, dtype=torch.float32, device=dev)
    clamp_mask = torch.zeros(batch_size, n_atoms, dtype=torch.bool, device=dev)
    use_hints = free_init_anchor_xyz is not None
    free_init_coords = None
    free_init_mask = None
    if use_hints:
        free_init_coords = torch.zeros(batch_size, n_atoms, 3, dtype=torch.float32, device=dev)
        free_init_mask = torch.zeros(batch_size, n_atoms, dtype=torch.bool, device=dev)
        anchor_tensor = torch.tensor(list(free_init_anchor_xyz), dtype=torch.float32, device=dev)
    residues = struct_data['residues']
    atoms = struct_data['atoms']
    chains = struct_data['chains']
    free_atom_indices = []
    for chain_data in chains:
        chain_name = str(chain_data['name']).strip()
        res_start = int(chain_data['res_idx'])
        res_num_total = int(chain_data['res_num'])
        for res_offset in range(res_num_total):
            res_idx = res_start + res_offset
            res_data = residues[res_idx]
            atom_start = int(res_data['atom_idx'])
            atom_num = int(res_data['atom_num'])
            res_num = int(res_data['res_idx']) + 1
            for ai in range(atom_num):
                atom_idx = atom_start + ai
                if atom_idx >= n_atoms:
                    break
                if chain_name in free_chain_names:
                    free_atom_indices.append(atom_idx)
                    if use_hints:
                        for b in range(batch_size):
                            free_init_coords[b, atom_idx] = anchor_tensor
                            free_init_mask[b, atom_idx] = True
                    continue
                if chain_name not in template_chain_names:
                    continue
                atom_name = str(atoms[atom_idx]['name']).strip()
                key = (chain_name, res_num, atom_name)
                if key in template_lookup:
                    tidx = template_lookup[key]
                    value = torch.tensor(template_coords[tidx], dtype=torch.float32, device=dev)
                    for b in range(batch_size):
                        clamp_coords[b, atom_idx] = value
                        clamp_mask[b, atom_idx] = True
    return (clamp_coords, clamp_mask, free_atom_indices, free_init_coords, free_init_mask)


def anchor_contact_centroid(template_coords, template_lookup, contacts):
    coords = []
    preferred_atoms = ['CA', "C4'", 'P', 'N', 'C', 'O']
    for chain_id, res_num in contacts:
        hit = None
        for atom_name in preferred_atoms:
            key = (chain_id, int(res_num), atom_name)
            if key in template_lookup:
                hit = template_coords[template_lookup[key]]
                break
        if hit is None:
            for (cn, rn, an), idx in template_lookup.items():
                if cn == chain_id and rn == int(res_num):
                    hit = template_coords[idx]
                    break
        if hit is not None:
            coords.append(hit)
    if not coords:
        return None
    arr = np.asarray(coords, dtype=np.float32)
    return tuple((float(x) for x in arr.mean(axis=0)))


def _field(rec, *names, default=None):
    nameset = set(rec.dtype.names or [])
    for name in names:
        if name in nameset:
            return rec[name]
    if default is not None:
        return default
    raise KeyError(f'error=missing_struct_field names={names} dtype_names={rec.dtype.names}')


def _norm_text(x):
    if isinstance(x, bytes):
        x = x.decode()
    return str(x).strip()


def post_predict_clamp_stamp(coords_out, struct_data, template_coords, template_lookup, template_chain_names, target_chain_new_id):
    if coords_out.ndim == 3:
        coords = coords_out[0].copy().astype(np.float64)
    else:
        coords = coords_out.copy().astype(np.float64)
    atoms = struct_data['atoms']
    residues = struct_data['residues']
    chains = struct_data['chains']
    pred_indices = []
    tmpl_pts = []
    for chain_data in chains:
        chain_name = _norm_text(_field(chain_data, 'name', 'chain_name', default=''))
        if chain_name == target_chain_new_id or chain_name not in template_chain_names:
            continue
        res_start = int(_field(chain_data, 'res_idx', 'residue_idx', 'res_start', default=0))
        res_num = int(_field(chain_data, 'res_num', 'residue_num', 'num_residues', default=0))
        for res_offset in range(res_num):
            res_idx = res_start + res_offset
            if res_idx >= len(residues):
                break
            res_data = residues[res_idx]
            res_num_1 = res_offset + 1
            atom_start = int(_field(res_data, 'atom_idx', 'atom_start', default=0))
            atom_num = int(_field(res_data, 'atom_num', 'num_atoms', default=0))
            for atom_offset in range(atom_num):
                atom_idx = atom_start + atom_offset
                if atom_idx >= len(atoms) or atom_idx >= len(coords):
                    break
                atom_data = atoms[atom_idx]
                atom_name = _norm_text(_field(atom_data, 'name', 'atom_name', default=''))
                key = (chain_name, res_num_1, atom_name)
                tidx = template_lookup.get(key)
                if tidx is None:
                    continue
                pred_coord = coords[atom_idx]
                tmpl_coord = template_coords[tidx].astype(np.float64)
                if np.isnan(pred_coord).any() or np.isnan(tmpl_coord).any():
                    continue
                pred_indices.append(atom_idx)
                tmpl_pts.append(tmpl_coord)
    if len(pred_indices) < 4:
        return coords_out
    pred_pts = coords[pred_indices]
    tmpl_pts = np.asarray(tmpl_pts, dtype=np.float64)
    pred_center = pred_pts.mean(axis=0)
    tmpl_center = tmpl_pts.mean(axis=0)
    H = (pred_pts - pred_center).T @ (tmpl_pts - tmpl_center)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(d)]) @ U.T
    t = tmpl_center - R @ pred_center
    valid = ~np.isnan(coords).any(axis=1)
    coords[valid] = (R @ coords[valid].T).T + t
    for i, atom_idx in enumerate(pred_indices):
        coords[atom_idx] = tmpl_pts[i]
    rmsd = np.sqrt(np.mean(np.sum((coords[pred_indices] - tmpl_pts) ** 2, axis=1)))
    return coords.astype(np.float32)


SUPPORTED_BOLTZ_VERSIONS = ("2.2.1",)
PATCH_MARKERS = {
    "diffusion_path": [
        "clamp_coords=None,",
        "free_init_mask=None,",
        "# === HARD CLAMP SETUP (Procrustes) ===",
        "clamp_ref = (clamp_coords - _cl_com).float()",
        "# === HARD CLAMP INIT ===",
        "_free_offsets = 30.0 * torch.randn_like(atom_coords)",
        "if self.alignment_reverse_diff and not use_clamping:",
        "# === HARD CLAMP OVERRIDE (NaN-proof Procrustes) ===",
        "if _bc != clamp_mask.shape[0]:",
        "_REPULSE_SIGMA_THRESH = 200.0",
        "_REPULSE_MIN_DIST = 4.0",
        "_REPULSE_STRENGTH = 5.0",
        "_REPULSE_TOP_K = 4",
        "_REPULSE_SUBSAMPLE = 5",
        "_MAX_PUSH = 6.0",
        "(_aligned + _clamp_noise).to(atom_coords_next.dtype),",
        "# === END CLAMP ===",
    ],
    "model_path": [
        'clamp_coords=feats.get("clamp_coords"),',
        'clamp_mask=feats.get("clamp_mask"),',
        'free_init_coords=feats.get("free_init_coords"),',
        'free_init_mask=feats.get("free_init_mask"),',
    ],
}


def boltz_version():
    try:
        from importlib.metadata import version
        return version("boltz")
    except Exception:
        return "unknown"


def boltz_source_paths():
    from importlib.util import find_spec
    spec = find_spec("boltz")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("error=boltz_not_installed")
    root = list(spec.submodule_search_locations)[0]
    return {
        "boltz_path": root,
        "diffusion_path": os.path.join(root, "model", "modules", "diffusionv2.py"),
        "model_path": os.path.join(root, "model", "models", "boltz2.py"),
    }


def missing_patch_markers(patch_info):
    missing = []
    for key, markers in PATCH_MARKERS.items():
        with open(patch_info[key], "r") as f:
            code = f.read()
        for marker in markers:
            if code.count(marker) != 1:
                missing.append("%s:%d:%s" % (os.path.basename(patch_info[key]), code.count(marker), marker))
    return missing


def assert_patch_applied(patch_info):
    missing = missing_patch_markers(patch_info)
    if missing:
        raise RuntimeError("error=hard_clamp_patch_not_applied boltz_version=%s supported=%s n_missing=%d missing=%s" % (boltz_version(), ",".join(SUPPORTED_BOLTZ_VERSIONS), len(missing), json.dumps(missing)))
    return {"boltz_version": boltz_version(), "markers": sum(len(v) for v in PATCH_MARKERS.values()), "missing": 0}


def file_sha256(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def unshare_boltz_sources(paths):
    unshared = []
    for key in ("diffusion_path", "model_path"):
        fpath = paths[key]
        if os.stat(fpath).st_nlink > 1:
            tmp = fpath + ".unshare"
            shutil.copy2(fpath, tmp)
            os.replace(tmp, fpath)
            unshared.append(fpath)
    return unshared


def check_boltz_backups(paths):
    for key in ("diffusion_path", "model_path"):
        fpath = paths[key]
        backup = fpath + ".backup"
        if not os.path.exists(backup):
            continue
        with open(fpath, "r") as f:
            code = f.read()
        if not any(marker in code for marker in PATCH_MARKERS[key]) and file_sha256(fpath) != file_sha256(backup):
            raise RuntimeError("error=stale_boltz_backup path=%s boltz_version=%s" % (backup, boltz_version()))


def patch_and_verify():
    paths = boltz_source_paths()
    check_boltz_backups(paths)
    unshared = unshare_boltz_sources(paths)
    patch_info = patch_boltz_for_hard_clamping()
    try:
        patch_info.update(assert_patch_applied(patch_info))
    except RuntimeError:
        restore_boltz_backup()
        raise
    patch_info["unshared"] = len(unshared)
    return patch_info


def restore_boltz_backup(remove_backups=False):
    restored = []
    paths = boltz_source_paths()
    for key in ("diffusion_path", "model_path"):
        fpath = paths[key]
        backup = fpath + ".backup"
        if os.path.exists(backup):
            shutil.copy(backup, fpath)
            restored.append(fpath)
            if remove_backups:
                os.remove(backup)
    mods = [m for m in sys.modules.keys() if m.startswith("boltz")]
    for m in mods:
        del sys.modules[m]
    return restored


def patch_state():
    paths = boltz_source_paths()
    present = {}
    for key, markers in PATCH_MARKERS.items():
        with open(paths[key], "r") as f:
            code = f.read()
        present[key] = sum(1 for marker in markers if marker in code)
    total = sum(len(v) for v in PATCH_MARKERS.values())
    found = sum(present.values())
    return {"boltz_version": boltz_version(), "markers_found": found, "markers_total": total, "patched": found == total, "pristine": found == 0, "backup": all(os.path.exists(paths[k] + ".backup") for k in ("diffusion_path", "model_path"))}
