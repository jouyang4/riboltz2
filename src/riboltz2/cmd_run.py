import json
import os
import re
import sys

from riboltz2 import anchors

MUTATION = re.compile(r"^([A-Za-z]?)([0-9]+)([A-Za-z])$")
REFERENCES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "references.json"), encoding="utf-8"))


def add_parser(sub):
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--run-id")
    p.add_argument("--preset")
    p.add_argument("--binder-uniprot")
    p.add_argument("--binder-sequence")
    p.add_argument("--binder-name")
    p.add_argument("--binder-mutations")
    t = p.add_mutually_exclusive_group()
    t.add_argument("--reference", choices=sorted(REFERENCES))
    t.add_argument("--pdb")
    t.add_argument("--template-path")
    p.add_argument("--anchor")
    p.add_argument("--contacts")
    p.add_argument("--pocket-radius", type=float)
    p.add_argument("--n-seeds", type=int)
    p.add_argument("--n-iterations", type=int)
    p.add_argument("--sampling-steps", type=int)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--hard-clamp", dest="hard_clamp", action="store_true", default=None)
    g.add_argument("--no-hard-clamp", dest="hard_clamp", action="store_false")
    c = p.add_mutually_exclusive_group()
    c.add_argument("--clean-template", dest="clean_template", action="store_true", default=True)
    c.add_argument("--no-clean-template", dest="clean_template", action="store_false")
    p.add_argument("--structures-dir")
    p.add_argument("--cache")
    p.add_argument("--msa-server-url")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def parse_mutations(text):
    out = []
    for tok in re.split(r"[\s,;]+", (text or "").strip()):
        if not tok:
            continue
        m = MUTATION.match(tok)
        if not m:
            raise ValueError("bad_mutation=%s" % tok)
        d = {"position": int(m.group(2)), "to": m.group(3).upper()}
        if m.group(1):
            d["from"] = m.group(1).upper()
        out.append(d)
    return out


def parse_ints(text):
    return [int(t) for t in re.split(r"[\s,;]+", (text or "").strip()) if t]


def build_request(args):
    job = {}
    ref = REFERENCES.get(getattr(args, "reference", None) or "")
    if ref and ref.get("path"):
        args.template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ref["path"])
        job["template_rcsb"] = ref["template_id"]
    elif ref:
        args.pdb = ref["pdb"]
    if args.preset:
        job = {"preset": args.preset}
    else:
        if not (args.binder_uniprot or args.binder_sequence):
            raise ValueError("missing=binder_uniprot|binder_sequence")
        if not (args.pdb or args.template_path):
            raise ValueError("missing=reference|pdb|template_path")
        if not args.anchor:
            raise ValueError("missing=anchor")
        if args.binder_sequence:
            job["binder_sequence"] = re.sub(r"\s+", "", args.binder_sequence).upper()
        else:
            job["binder_uniprot"] = args.binder_uniprot.strip().upper()
        if args.template_path:
            job["template_path"] = args.template_path
            cif = args.template_path
        else:
            job["template_rcsb"] = args.pdb.strip().upper()
            cif = anchors.fetch_cif(job["template_rcsb"], args.structures_dir or os.path.join(args.out, "structures"))
        hit = anchors.resolve(args.anchor, anchors.list_chains(cif))
        if not hit:
            raise ValueError("no_match_anchor=%s" % args.anchor)
        job["anchor_chain_ids"] = [r["chain"] for r in hit]
        job["anchor_chain_count"] = len(hit)
        job["anchor_name"] = hit[0]["name"] or args.anchor
        is_accession = bool(anchors.ACCESSION.match(args.anchor.strip().upper())) and not any(r["chain"] == args.anchor.strip() for r in hit)
        if is_accession:
            job["anchor_uniprot"] = args.anchor.strip().upper()
        contacts = parse_ints(args.contacts)
        if contacts:
            job["anchor_contact_uniprot_residues" if is_accession else "anchor_contact_orig_residues"] = contacts
        if args.pocket_radius is not None:
            job["pocket_radius"] = args.pocket_radius
        if args.clean_template:
            job["clean_template"] = True
    if args.run_id:
        job["run_id"] = args.run_id
    if args.binder_name:
        job["binder_name"] = args.binder_name
    muts = parse_mutations(args.binder_mutations)
    if muts:
        job["binder_mutations"] = muts
    return {"jobs": [job]}


def main(args):
    from riboltz2 import cli

    os.makedirs(args.out, exist_ok=True)
    try:
        req = build_request(args)
    except ValueError as e:
        sys.stderr.write("%s\n" % e)
        return 2
    req_path = os.path.join(args.out, "request.json")
    jobs_path = os.path.join(args.out, "jobs.json")
    json.dump(req, open(req_path, "w", encoding="utf-8"), indent=1)
    a = ["jobs", "--input", req_path, "--output", jobs_path]
    if args.n_seeds is not None:
        a += ["--n-seeds", str(args.n_seeds)]
    if args.n_iterations is not None:
        a += ["--n-iterations", str(args.n_iterations)]
    if args.sampling_steps is not None:
        a += ["--sampling-steps", str(args.sampling_steps)]
    if args.hard_clamp is not None:
        a += ["--hard-clamp" if args.hard_clamp else "--no-hard-clamp"]
    rc = cli.main(a)
    if rc:
        return rc
    b = ["predict", "--jobs", jobs_path, "--out", args.out]
    for flag, val in (("--structures-dir", args.structures_dir), ("--cache", args.cache), ("--msa-server-url", args.msa_server_url)):
        if val:
            b += [flag, val]
    if args.resume:
        b.append("--resume")
    if args.dry_run:
        b.append("--dry-run")
    return cli.main(b)
