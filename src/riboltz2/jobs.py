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
from riboltz2.structure import sanitize_id

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_package_json(name):
    with open(os.path.join(PACKAGE_DIR, name), encoding="utf-8") as handle:
        return json.load(handle)


PRESET_FILE = load_package_json("presets.json")
DEFAULT_INFERENCE_SETTINGS = PRESET_FILE["default_settings"]
TARGET_PRESETS = PRESET_FILE["presets"]
DEFAULT_SETTINGS = DEFAULT_INFERENCE_SETTINGS
PRESETS = TARGET_PRESETS
CLI_OVERRIDE_KEYS = ("hard_clamp", "n_seeds", "sampling_steps", "n_iterations")


def merge_dicts(base, override):
    merged = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_job_preset(name):
    if not name:
        return {}
    if name not in TARGET_PRESETS:
        raise KeyError(f'error=unknown_preset name={name}')
    preset = deepcopy(TARGET_PRESETS[name])
    parent = preset.pop('preset', None)
    if parent:
        preset = merge_dicts(resolve_job_preset(parent), preset)
    return preset


def normalize_job(job, global_settings=None):
    raw = deepcopy(job)
    preset_name = raw.pop('preset', None)
    normalized = merge_dicts(resolve_job_preset(preset_name), raw)
    settings = deepcopy(DEFAULT_INFERENCE_SETTINGS)
    settings.update(global_settings or {})
    settings.update(normalized.pop('settings', {}) or {})
    for key, value in settings.items():
        normalized.setdefault(key, value)
    normalized['run_id'] = sanitize_id(normalized.get('run_id') or normalized.get('binder_name') or normalized.get('binder_uniprot'))
    if not normalized.get('binder_sequence') and (not normalized.get('binder_uniprot')):
        raise ValueError(f'error=missing_binder run_id={normalized["run_id"]}')
    if not normalized.get('template_rcsb') and (not normalized.get('template_rcsb_candidates')):
        raise ValueError(f'error=missing_template run_id={normalized["run_id"]}')
    if not normalized.get('anchor_name'):
        normalized['anchor_name'] = normalized.get('anchor_uniprot') or 'anchor'
    return normalized


def load_target_jobs(job_source, fallback_jobs):
    if not job_source or not os.path.exists(job_source):
        return [normalize_job(j) for j in fallback_jobs]
    with open(job_source) as f:
        payload = json.load(f)
    if isinstance(payload, list):
        raw_jobs = payload
        settings = {}
    elif isinstance(payload, dict):
        settings = payload.get('settings') or {}
        if 'jobs' in payload:
            raw_jobs = payload['jobs']
        elif 'run_id' in payload or 'preset' in payload:
            raw_jobs = [payload]
        else:
            raise ValueError('error=job_file_no_jobs_array')
    else:
        raise ValueError('error=job_file_not_object_or_array')
    if not raw_jobs:
        raise ValueError('error=job_file_empty')
    jobs = [normalize_job(j, settings) for j in raw_jobs]
    return jobs


def selected_triplets():
    if RUN_IDS is None:
        return TARGET_TRIPLETS
    wanted = set(RUN_IDS)
    picked = [t for t in TARGET_TRIPLETS if t['run_id'] in wanted]
    missing = wanted - {t['run_id'] for t in picked}
    if missing:
        raise ValueError(f'error=unknown_run_id missing={sorted(missing)}')
    return picked


TRUE_VALUES = {'1', 'true', 't', 'yes', 'y', 'on'}


FALSE_VALUES = {'0', 'false', 'f', 'no', 'n', 'off'}


def parse_bool(value):
    if value is None or value == '':
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    raise ValueError(f'error=unparsable_boolean value={value!r}')


def parse_number(value):
    if value is None or value == '':
        return None
    text = str(value).strip()
    try:
        if any((ch in text for ch in ['.', 'e', 'E'])):
            return float(text)
        return int(text)
    except ValueError:
        return value


def parse_list(value):
    if value is None or value == '':
        return None
    if isinstance(value, list):
        return value
    text = str(value).strip()
    if not text:
        return None
    if text.startswith('['):
        return json.loads(text)
    return [parse_number(x.strip()) for x in text.split(',') if x.strip()]


def parse_mutations(value):
    if value is None or value == '':
        return []
    if isinstance(value, list):
        return value
    text = str(value).strip()
    if not text:
        return []
    if text.startswith('['):
        return json.loads(text)
    mutations = []
    for token in re.split('[;,]\\s*', text):
        match = re.fullmatch('([A-Za-z]?)(\\d+)([A-Za-z])', token.strip())
        if not match:
            raise ValueError(f'error=unparsable_mutation_token token={token!r}')
        from_aa, pos, to_aa = match.groups()
        item = {'position': int(pos), 'to': to_aa.upper()}
        if from_aa:
            item['from'] = from_aa.upper()
        mutations.append(item)
    return mutations


def normalize_row(row):
    normalized = {}
    list_fields = {'template_rcsb_candidates', 'anchor_chain_ids', 'anchor_contact_uniprot_residues', 'anchor_contact_orig_residues', 'anchor_contact_template_residues', 'seeds', 'anchor_include_range'}
    bool_fields = {'hard_clamp', 'pocket_force', 'free_init_near_anchor', 'fk_steering', 'physical_guidance_update', 'contact_guidance_update'}
    for key, value in row.items():
        if value is None or value == '':
            continue
        if key == 'binder_mutations':
            normalized[key] = parse_mutations(value)
        elif key in list_fields:
            normalized[key] = parse_list(value)
        elif key in bool_fields:
            parsed = parse_bool(value)
            if parsed is not None:
                normalized[key] = parsed
        elif key in DEFAULT_SETTINGS or key in {'anchor_chain_count', 'num_particles'}:
            normalized[key] = parse_number(value)
        else:
            normalized[key] = value
    return normalized


def load_input(path):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        with path.open(newline='') as handle:
            return {'jobs': list(csv.DictReader(handle))}
    with path.open() as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return {'jobs': payload}
    if isinstance(payload, dict) and 'jobs' not in payload and ('run_id' in payload):
        return {'jobs': [payload]}
    if not isinstance(payload, dict) or 'jobs' not in payload:
        raise ValueError('error=input_not_job_list_or_object')
    return payload


def write_payload(payload, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w') as handle:
        json.dump(payload, handle, indent=2)
    return output


def preset_ids():
    return list(TARGET_PRESETS.keys())


def build_payload(raw_payload, hard_clamp=None, n_seeds=None, sampling_steps=None, n_iterations=None):
    settings = dict(raw_payload.get("settings") or {})
    forced = {}
    if hard_clamp is not None:
        forced["hard_clamp"] = bool(hard_clamp)
    if n_seeds is not None:
        forced["n_seeds"] = int(n_seeds)
    if sampling_steps is not None:
        forced["sampling_steps"] = int(sampling_steps)
    if n_iterations is not None:
        forced["n_iterations"] = int(n_iterations)
    settings.update(forced)
    rows = [normalize_row(job) for job in raw_payload["jobs"]]
    for row in rows:
        if row.get("template_path") and not row.get("preset") and not row.get("template_rcsb") and not row.get("template_rcsb_candidates"):
            row["template_rcsb"] = sanitize_id(os.path.splitext(os.path.basename(str(row["template_path"])))[0]).upper()
    jobs = [normalize_job(row, settings) for row in rows]
    for job in jobs:
        job.update(forced)
    return {"version": 1, "settings": settings, "jobs": jobs}


def schema_errors(payload):
    import jsonschema
    validator = jsonschema.Draft202012Validator(load_package_json("job_schema.json"))
    return ["/".join(str(x) for x in err.absolute_path) + ":" + str(err.validator) for err in sorted(validator.iter_errors(payload), key=lambda e: list(str(x) for x in e.absolute_path))]


def validate_payload(payload):
    errors = schema_errors(payload)
    if errors:
        raise ValueError("error=job_schema_violation n=%d first=%s" % (len(errors), errors[0]))
    run_ids = [job["run_id"] for job in payload["jobs"]]
    duplicates = sorted({r for r in run_ids if run_ids.count(r) > 1})
    if duplicates:
        raise ValueError("error=duplicate_run_id run_ids=%s" % ",".join(duplicates))
    for job in payload["jobs"]:
        seeds = list(job.get("seeds") or [])
        if not seeds or int(job.get("n_seeds", 10)) < 1:
            raise ValueError("error=no_seeds run_id=%s" % job["run_id"])
        if int(job.get("n_seeds", 10)) > len(seeds):
            raise ValueError("error=n_seeds_exceeds_seed_list run_id=%s n_seeds=%d len_seeds=%d" % (job["run_id"], int(job.get("n_seeds", 10)), len(seeds)))
        if len(set(int(s) for s in seeds)) != len(seeds):
            raise ValueError("error=duplicate_seed run_id=%s" % job["run_id"])
        if not job.get("anchor_chain_ids") and not job.get("anchor_uniprot") and not job.get("anchor_sequence"):
            raise ValueError("error=missing_anchor run_id=%s" % job["run_id"])
    return len(payload["jobs"])
