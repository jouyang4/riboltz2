import importlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODULES = ("fig1", "fig2", "fig3", "fig4", "fig5", "table1")
OUT = "reproduced"


def same(value, paper, tol):
    if isinstance(paper, (str, bool, list)) or value is None:
        return value == paper
    return abs(float(value) - float(paper)) <= float(tol)


def main(argv=None):
    os.chdir(ROOT)
    sys.path.insert(0, HERE)
    only = set((argv if argv is not None else sys.argv[1:]))
    os.makedirs(OUT, exist_ok=True)
    got = {}
    for name in MODULES:
        if only and name not in only:
            continue
        got.update(importlib.import_module(name).compute(OUT))
    paper = json.load(open(os.path.join(HERE, "values.json"), encoding="utf-8"))
    failed = 0
    checks = 0
    for key, e in paper.items():
        if key.split(".")[0] not in {k.split(".")[0] for k in got}:
            continue
        checks += 1
        v = got.get(key)
        ok = same(v, e["paper"], e.get("tol", 0))
        failed += 0 if ok else 1
        print("key=%s value=%s paper=%s ok=%d" % (key, json.dumps(v), json.dumps(e["paper"]), ok))
    json.dump(got, open(os.path.join(OUT, "values.json"), "w", encoding="utf-8"), indent=1, sort_keys=True, default=float)
    print("checks=%d failed=%d out=%s" % (checks, failed, OUT))
    return 1 if failed or not checks else 0


if __name__ == "__main__":
    sys.exit(main())
