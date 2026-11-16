import csv
import sys

SITE_COLUMNS = ('query', 'site_rank', 'anchor_uniprot', 'anchor_gene', 'anchor_name', 'score', 'template_rcsb', 'n_candidates', 'query_length')


def add_parser(sub):
    p = sub.add_parser('sites')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--fasta')
    g.add_argument('--uniprot', nargs='+')
    p.add_argument('--ribosome', default='ecoli', choices=['ecoli'])
    p.add_argument('--bundle', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--top-k', type=int, default=6)
    p.add_argument('--embeddings')
    p.add_argument('--rp-fasta')
    p.add_argument('--query-embeddings')
    p.add_argument('--exclude', nargs='*', default=[])
    return p


def read_queries(args):
    from riboltz2 import sites
    if args.fasta:
        out = []
        for header, seq in sites.parse_fasta(args.fasta):
            acc = sites.header_fields(header)[0]
            out.append((acc, seq))
        return out
    if args.query_embeddings:
        return [(u, None) for u in args.uniprot]
    seqs = sites.fetch_uniprot_sequences(args.uniprot)
    missing = [u for u in args.uniprot if u not in seqs]
    if missing:
        raise ValueError('uniprot_fetch_failed=%s' % ','.join(missing))
    return [(u, seqs[u]) for u in args.uniprot]


def main(args):
    from riboltz2 import sites
    queries = read_queries(args)
    print('stage=queries n=%d ribosome=%s top_k=%d esm=%s layer=%d' % (len(queries), args.ribosome, args.top_k, sites.ESM_MODEL, sites.ESM_LAYER))
    rows = sites.rank_sites(queries, args.bundle, ribosome=args.ribosome, top_k=args.top_k, embeddings=args.embeddings, rp_fasta=args.rp_fasta, query_embeddings=args.query_embeddings, exclude=args.exclude)
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=SITE_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ranked = sorted({r['query'] for r in rows})
    print('stage=done out=%s rows=%d queries_ranked=%d n_candidates=%s' % (args.out, len(rows), len(ranked), rows[0]['n_candidates'] if rows else 0))
    if len(ranked) != len(queries):
        sys.stderr.write('unranked=%s\n' % ','.join(sorted(set(q for q, _ in queries) - set(ranked))))
        return 2
    return 0
