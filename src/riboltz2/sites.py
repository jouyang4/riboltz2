import collections
import io
import os
import pickle
import tarfile
import time
import zipfile

import numpy as np

PT_DTYPES = {'FloatStorage': 'float32', 'DoubleStorage': 'float64', 'HalfStorage': 'float16', 'LongStorage': 'int64', 'IntStorage': 'int32'}
ESM_MODEL = 'esm2_t30_150M_UR50D'
ESM_LAYER = 30
MAX_LEN = 1022
N_SEGMENTS = 8
EMBEDDINGS_TAR = 'ppi_embeddings_esm2_t30_150M.tar'
RP_FASTA = 'ecoli_ribosomal_proteins_uniprot.fasta'
ECOLI_KW0689_83333 = ('P02358', 'P02359', 'P02413', 'P0A7J3', 'P0A7J7', 'P0A7K2', 'P0A7K6', 'P0A7L0', 'P0A7L3', 'P0A7L8', 'P0A7M2', 'P0A7M6', 'P0A7M9', 'P0A7N1', 'P0A7N4', 'P0A7N9', 'P0A7P5', 'P0A7Q1', 'P0A7Q6', 'P0A7R1', 'P0A7R5', 'P0A7R9', 'P0A7S3', 'P0A7S9', 'P0A7T3', 'P0A7T7', 'P0A7U3', 'P0A7U7', 'P0A7V0', 'P0A7V3', 'P0A7V8', 'P0A7W1', 'P0A7W7', 'P0A7X3', 'P0AA10', 'P0ADY3', 'P0ADY7', 'P0ADZ0', 'P0ADZ4', 'P0AG44', 'P0AG48', 'P0AG51', 'P0AG55', 'P0AG59', 'P0AG63', 'P0AG67', 'P0C018', 'P60422', 'P60438', 'P60624', 'P60723', 'P61175', 'P62399', 'P68679', 'P68919', 'Q2EEQ2')
ECOLI_FALLBACK_54 = ('P0AG67', 'P0A7V0', 'P0A7V3', 'P0A7V8', 'P0A7W1', 'P02358', 'P02359', 'P0A7W7', 'P0A7X3', 'P0A7R5', 'P0A7R9', 'P0A7S3', 'P0A7S9', 'P0AG59', 'P0ADZ4', 'P0A7T3', 'P0AG63', 'P0A7T7', 'P0A7U3', 'P0A7U7', 'P68679', 'P0A7L0', 'P60422', 'P60438', 'P60723', 'P62399', 'P0AG55', 'P0A7K2', 'P0A7J7', 'P0A7J3', 'P0A7J6', 'P0AA10', 'P0ADY3', 'P02413', 'P0ADY7', 'P0AG44', 'P0C018', 'P0A7L8', 'P0A7L3', 'P0AG48', 'P61175', 'P0ADZ0', 'P60624', 'P68919', 'P0A7K6', 'P0A7M2', 'P0A7M6', 'P0AG51', 'P0A7M9', 'P0A7N4', 'P0A7N9', 'P0A7P0', 'P0A7P5', 'P0A7Q1')
RIBOSOMES = {'ecoli': {'candidates': ECOLI_KW0689_83333, 'min_length': 80, 'template_rcsb': '7K00', 'organism_id': '83333'}}


def _mean_pool_rows(x):
    if x.ndim == 1:
        return x.astype(np.float32)
    return x.mean(axis=0).astype(np.float32)


def build_segments(x, n_segments=8):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        L = x.shape[0]
        if L == 0:
            return [np.zeros((x.shape[1],), dtype=np.float32) for _ in range(n_segments)]
        boundaries = np.linspace(0, L, n_segments + 1, dtype=int)
        segs = []
        for i in range(n_segments):
            s, e = (boundaries[i], boundaries[i + 1])
            if e <= s:
                seg = x[s:s + 1]
            else:
                seg = x[s:e]
            segs.append(_mean_pool_rows(seg))
        return segs
    if x.ndim == 1:
        D = x.shape[0]
        boundaries = np.linspace(0, D, n_segments + 1, dtype=int)
        segs = []
        for i in range(n_segments):
            s, e = (boundaries[i], boundaries[i + 1])
            if e <= s:
                e = min(D, s + 1)
            segs.append(x[s:e].astype(np.float32))
        return segs
    raise ValueError(f'ndim={x.ndim}')


def global_vector(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        return x.mean(axis=0).astype(np.float32)
    return x.astype(np.float32)


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    m = min(len(a), len(b))
    return float(np.dot(a[:m], b[:m]) / (np.linalg.norm(a[:m]) * np.linalg.norm(b[:m]) + 1e-08))


def segment_matrix_features(seg_a, seg_b):
    S = min(len(seg_a), len(seg_b))
    sims = np.zeros((S, S), dtype=np.float32)
    for i in range(S):
        for j in range(S):
            sims[i, j] = cosine(seg_a[i], seg_b[j])
    flat = sims.reshape(-1)
    top = np.sort(flat)[::-1]
    row_max = sims.max(axis=1)
    col_max = sims.max(axis=0)
    return np.array([float(top[0]), float(top[:3].mean()) if len(top) >= 3 else float(top.mean()), float(top[:5].mean()) if len(top) >= 5 else float(top.mean()), float(flat.mean()), float(flat.std()), float(row_max.mean()), float(col_max.mean()), float(row_max.std()), float(col_max.std())], dtype=np.float32)


def pair_features(xa, xb, n_segments=8):
    ga = global_vector(xa)
    gb = global_vector(xb)
    diff = np.abs(ga - gb)
    prod = ga * gb
    avg = 0.5 * (ga + gb)
    dot = float(np.dot(ga, gb))
    cos = cosine(ga, gb)
    l1 = float(np.abs(ga - gb).sum())
    l2 = float(np.linalg.norm(ga - gb))
    seg_a = build_segments(xa, n_segments=n_segments)
    seg_b = build_segments(xb, n_segments=n_segments)
    seg_f = segment_matrix_features(seg_a, seg_b)
    global_f = np.concatenate([diff, prod, avg, np.array([dot, cos, l1, l2], dtype=np.float32)]).astype(np.float32)
    return np.concatenate([global_f, seg_f]).astype(np.float32)


def predict(models, meta, X):
    base = np.column_stack([m.predict_proba(X)[:, 1] for m in models.values()])
    return meta.predict_proba(base)[:, 1]


def generate_esm_embeddings_residue(sequences_dict, batch_size=4, max_len=1022):
    import esm
    import torch
    if not sequences_dict:
        return {}
    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    embeddings = {}
    items = sorted(sequences_dict.items())
    for start in range(0, len(items), batch_size):
        batch = [(uid, seq[:max_len]) for uid, seq in items[start:start + batch_size]]
        _, _, tokens = batch_converter(batch)
        tokens = tokens.to(device)
        with torch.no_grad():
            results = model(tokens, repr_layers=[30], return_contacts=False)
        reps = results['representations'][30]
        for i, (uid, seq) in enumerate(batch):
            seq_len = min(len(seq), max_len)
            embeddings[uid] = reps[i, 1:seq_len + 1, :].cpu().numpy().astype(np.float32)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings


def fetch_uniprot_sequences(uniprot_ids):
    import requests
    sequences = {}
    for i, uid in enumerate(sorted(uniprot_ids)):
        url = f'https://rest.uniprot.org/uniprotkb/{uid}.fasta'
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=15)
                if resp.status_code == 200:
                    lines = resp.text.strip().split('\n')
                    seq = ''.join((l.strip() for l in lines if not l.startswith('>')))
                    if seq:
                        sequences[uid] = seq
                    break
                elif resp.status_code == 429:
                    time.sleep(2 ** attempt)
                else:
                    break
            except Exception as e:
                time.sleep(1)
    return sequences


def rank_queries(models, meta, query_emb, emb, usable_queries, usable_ribo, top_k, n_segments=N_SEGMENTS):
    results = []
    for idx, qid in enumerate(usable_queries):
        q_emb = query_emb[qid]
        X_pairs = np.asarray([pair_features(emb[r], q_emb, n_segments=n_segments) for r in usable_ribo], dtype=np.float32)
        scores = predict(models, meta, X_pairs)
        ranked_indices = np.argsort(-scores)
        top_chains = [usable_ribo[i] for i in ranked_indices[:top_k]]
        top_scores = [float(scores[i]) for i in ranked_indices[:top_k]]
        results.append((qid, top_chains, top_scores))
    return results


def parse_fasta(path):
    out = []
    name = None
    seq = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if name is not None:
                    out.append((name, ''.join(seq)))
                name = line[1:]
                seq = []
            elif line:
                seq.append(line)
    if name is not None:
        out.append((name, ''.join(seq)))
    return out


def header_fields(header):
    parts = header.split('|')
    acc = parts[1] if len(parts) >= 3 else header.split()[0]
    rest = parts[2] if len(parts) >= 3 else ''
    desc = rest.split(' OS=')[0]
    desc = desc.split(' ', 1)[1] if ' ' in desc else ''
    gene = rest.split(' GN=')[1].split(' ')[0] if ' GN=' in rest else ''
    return (acc, desc, gene)


def load_rp_table(path):
    rows = {}
    for header, seq in parse_fasta(path):
        acc, desc, gene = header_fields(header)
        rows[acc] = {'name': desc, 'gene': gene, 'length': len(seq), 'sequence': seq}
    return rows


def _rebuild_tensor(storage, offset, size, stride, *rest):
    size = tuple((int(n) for n in size))
    stride = tuple((int(s) for s in stride))
    if any((n == 0 for n in size)):
        return np.zeros(size, dtype=storage.dtype)
    span = int(offset) + sum(((n - 1) * s for n, s in zip(size, stride))) + 1
    if span > storage.shape[0]:
        raise ValueError('storage_len=%d span=%d' % (storage.shape[0], span))
    item = storage.dtype.itemsize
    view = np.lib.stride_tricks.as_strided(storage[int(offset):], shape=size, strides=tuple((s * item for s in stride)), writeable=False)
    return np.array(view)


class _PtUnpickler(pickle.Unpickler):

    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf = zf
        self.prefix = prefix

    def find_class(self, module, name):
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return _rebuild_tensor
        if module == 'torch' and name in PT_DTYPES:
            return np.dtype(PT_DTYPES[name])
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        raise pickle.UnpicklingError('class=%s.%s' % (module, name))

    def persistent_load(self, pid):
        dtype, key, numel = (pid[1], pid[2], pid[4])
        raw = self.zf.read('%sdata/%s' % (self.prefix, key))
        return np.frombuffer(raw, dtype=dtype.newbyteorder('<'))[:int(numel)]


def load_pt(data):
    if data[:2] == b'PK':
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            pkl = [n for n in zf.namelist() if n.endswith('/data.pkl')][0]
            obj = _PtUnpickler(io.BytesIO(zf.read(pkl)), zf, pkl[:-len('data.pkl')]).load()
        return np.asarray(obj, dtype=np.float32)
    import torch
    obj = torch.load(io.BytesIO(data), map_location='cpu')
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().float().numpy()
    return np.asarray(obj, dtype=np.float32)


def load_embeddings_tar(path, ids=None):
    emb = {}
    with tarfile.open(path) as t:
        for m in t.getmembers():
            if not m.name.endswith('.pt'):
                continue
            pid = os.path.basename(m.name)[:-3]
            if ids is not None and pid not in ids:
                continue
            emb[pid] = load_pt(t.extractfile(m).read())
    return emb


def load_embeddings_dir(path, ids=None):
    emb = {}
    for fname in sorted(os.listdir(path)):
        if not fname.endswith('.pt'):
            continue
        pid = fname[:-3]
        if ids is not None and pid not in ids:
            continue
        with open(os.path.join(path, fname), 'rb') as f:
            emb[pid] = load_pt(f.read())
    return emb


def load_embeddings(path, ids=None):
    if os.path.isdir(path):
        return load_embeddings_dir(path, ids)
    return load_embeddings_tar(path, ids)


def data_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (os.getcwd(), os.path.dirname(os.path.dirname(here))):
        d = os.path.join(base, 'data', 'ppi')
        if os.path.exists(os.path.join(d, EMBEDDINGS_TAR)):
            return d
    raise FileNotFoundError('missing=data/ppi/%s' % EMBEDDINGS_TAR)


def candidate_ids(ribosome, rp_table, exclude=()):
    cfg = RIBOSOMES[ribosome]
    ids = set(cfg['candidates'])
    short = {u for u in ids if u in rp_table and rp_table[u]['length'] < cfg['min_length']}
    return ids - short - set(exclude)


def load_bundle(path):
    import joblib
    bundle = joblib.load(path)
    return (bundle['models'], bundle['meta'])


def rank_sites(queries, bundle_path, ribosome='ecoli', top_k=6, embeddings=None, rp_fasta=None, query_embeddings=None, exclude=(), n_segments=N_SEGMENTS):
    d = None
    if embeddings is None or rp_fasta is None:
        d = data_dir()
    embeddings = embeddings or os.path.join(d, EMBEDDINGS_TAR)
    rp_fasta = rp_fasta or os.path.join(d, RP_FASTA)
    rp_table = load_rp_table(rp_fasta)
    cand = candidate_ids(ribosome, rp_table, exclude)
    rp_emb = load_embeddings(embeddings, cand)
    usable_ribo = sorted([r for r in cand if r in rp_emb])
    qids = [q for q, _ in queries]
    q_emb = {}
    if query_embeddings:
        q_emb.update(load_embeddings(query_embeddings, set(qids)))
    todo = {q: s for q, s in queries if q not in q_emb and s}
    if todo:
        q_emb.update(generate_esm_embeddings_residue(todo))
    usable_queries = [q for q in qids if q in q_emb]
    models, meta = load_bundle(bundle_path)
    ranked = rank_queries(models, meta, q_emb, rp_emb, usable_queries, usable_ribo, top_k, n_segments=n_segments)
    cfg = RIBOSOMES[ribosome]
    seqs = dict(queries)
    rows = []
    for qid, chains, scores in ranked:
        for i, (r, s) in enumerate(zip(chains, scores), 1):
            rows.append({'query': qid, 'site_rank': i, 'anchor_uniprot': r, 'anchor_gene': rp_table.get(r, {}).get('gene', ''), 'anchor_name': rp_table.get(r, {}).get('name', ''), 'score': s, 'template_rcsb': cfg['template_rcsb'], 'n_candidates': len(usable_ribo), 'query_length': len(seqs.get(qid) or '') or int(np.asarray(q_emb[qid]).shape[0])})
    return rows
