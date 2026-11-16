def add_parser(sub):
    p = sub.add_parser("jobs")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n-seeds", type=int, default=None)
    p.add_argument("--sampling-steps", type=int, default=None)
    p.add_argument("--n-iterations", type=int, default=None)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--hard-clamp", action="store_true", default=None, dest="hard_clamp")
    group.add_argument("--no-hard-clamp", action="store_false", dest="hard_clamp")
    return p


def main(args):
    from riboltz2.jobs import build_payload, load_input, validate_payload, write_payload
    payload = build_payload(load_input(args.input), hard_clamp=args.hard_clamp, n_seeds=args.n_seeds, sampling_steps=args.sampling_steps, n_iterations=args.n_iterations)
    n = validate_payload(payload)
    output = write_payload(payload, args.output)
    print("jobs=%d output=%s run_ids=%s" % (n, output, ",".join(job["run_id"] for job in payload["jobs"])))
    return 0
