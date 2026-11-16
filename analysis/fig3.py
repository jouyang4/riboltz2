import os

import fig3f

PANELS = (("mrna", "cat_Asite"), ("clamp", "f152_hi"))


def compute(out=None):
    rows, by_condition = fig3f.load_table()
    data = {name: fig3f.lanes_from_table(by_condition, col) for name, col in PANELS}
    v = {"fig3f.n_poses": len(rows), "fig3f.n_per_condition": sorted({len(x) for x in by_condition.values()})}
    specs = fig3f.panels(data["mrna"], data["clamp"])
    for (name, _), spec in zip(PANELS, specs):
        lanes = ["WT", spec["shown"], "W122A"]
        holm, raw = fig3f.pairwise(spec["data"], lanes)
        for (a, b), p in holm.items():
            key = "fig3f.%s.%s_vs_%s" % (name, a.replace("/", "_"), b.replace("/", "_"))
            v[key + ".p_holm"] = float(p)
            v[key + ".star"] = fig3f.star(p)
    if out:
        fig3f.make_figure(data["mrna"], data["clamp"], os.path.join(out, "fig3f"))
    return v
