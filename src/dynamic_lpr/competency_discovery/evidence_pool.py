"""Independent KC-only evidence sampling for cognitive discovery (E1/E2)."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from ..adapters import load, digest

def build_pool(mapping, items, graph, seed=42, groups=5, per_group=10):
    rng = random.Random(seed)
    names = {n["id"]: {k:n[k] for k in ("name","path") if k in n}
             for n in graph["nodes"]}
    by_kc = defaultdict(list)
    for q, ks in sorted(mapping.items()):
        ks = sorted(set(map(str, ks)))
        if len(ks) == 1 and str(q) in items:
            by_kc["KC:"+ks[0]].append(str(q))
    eligible = sorted(k for k, qs in by_kc.items()
                      if len(qs) >= per_group and k in names)
    if len(eligible) < groups:
        raise ValueError("Insufficient eligible single-KC groups")
    chosen = rng.sample(eligible, groups)
    result = []
    for kc in chosen:
        qs = rng.sample(by_kc[kc], per_group)
        result.append({"kc":kc,"metadata":names[kc],
                       "discovery":qs[:per_group//2],
                       "verification":qs[per_group//2:]})
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("artifacts/competency_discovery/pool.json"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--groups", type=int, default=5)
    p.add_argument("--per-group", type=int, default=10)
    a = p.parse_args()
    if a.groups < 2 or a.per_group < 4:
        p.error("Require at least two groups and four items per group")
    root = a.processed / "data"
    kc = root / "graph/ability_graph_v2/direct_node_relations_v1_4/kc/preprocessed_v1/kc_graph_preprocessed_v1.json"
    mp = root / "questions/question_kc.json"
    ip = root / "questions/items.jsonl"
    items = {}
    with ip.open(encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            q = str(row["question_id"])
            if q in items:
                raise ValueError("Duplicate question: "+q)
            items[q] = row
    groups = build_pool(load(mp), items, load(kc), a.seed, a.groups, a.per_group)
    ids = [q for g in groups for split in ("discovery","verification") for q in g[split]]
    report = {"schema":"competency-evidence-pool-v0.1","seed":a.seed,
              "groups":groups,"item_fields":sorted({k for q in ids for k in items[q]}),
              "items":{q:items[q] for q in ids},
              "sha256":{str(p):digest(p) for p in (kc,mp,ip)},
              "limitations":["Random distinct KC groups do not guarantee distinct curriculum branches.",
                             "Difficulty and near-duplicate content are not controlled yet.",
                             "No cognitive labels or competency validity are inferred."]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Saved",len(ids),"questions to",a.out)
    print("Item fields:",report["item_fields"])

if __name__ == "__main__":
    main()
