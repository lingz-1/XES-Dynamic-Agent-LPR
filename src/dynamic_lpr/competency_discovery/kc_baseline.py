"""Independent KC-only candidate retrieval without Agent cognitive tasks.

The same locked goals and qDKT simulator are used. This baseline searches the
catalog question-KC mapping, NOT the Agent's inspected evidence set.
"""
from collections import defaultdict


def kc_catalog_report(mapping, targets, eligible, state, per_kc=20):
    if per_kc<1:
        raise ValueError("per_kc must be positive")
    targets=list(targets)
    wanted=set(targets)
    by_kc=defaultdict(list)
    for q,ks in mapping.items():
        q=str(q)
        if q not in eligible:
            continue
        normalized={"KC:"+str(k).removeprefix("KC:") for k in ks}
        for k in normalized & wanted:
            by_kc[k].append(q)
    selected=set()
    for kc in targets:
        # Fixed deterministic coverage budget per KC; not Agent-conditioned.
        selected.update(sorted(by_kc[kc],key=lambda q:(int(q) if q.isdigit() else float("inf"),q))[:per_kc])
    rows=[]
    for kc in targets:
        resources=[]
        for q in sorted(selected):
            ks={"KC:"+str(k).removeprefix("KC:") for k in mapping[q]}
            if kc in ks:
                resources.append({"question_id":q,"matched_kcs":sorted(ks&wanted)})
        rows.append({"task_id":"KC_ONLY_"+kc,"resources":resources})
    return {"graph":{"tasks":[],"hypothesized_supports":[]},
            "resource_plan":{"candidates":rows},
            "evaluation_targets":targets,"initial_target_kt":dict(state),
            "candidate_source":"full_KC_catalog_not_agent_evidence",
            "candidate_count":len(selected)}
