"""Transparent initial features; no counterfactual gain input."""
from .schema import Relation

FEATURE_NAMES = ("question_probability", "kc_proxy_mean", "kc_proxy_coverage",
                 "target_kc_fraction", "direct_target_competency_count",
                 "prerequisite_count", "prior_attempts", "prior_errors",
                 "remaining_fraction")

def encode(graph, candidates, goal, history, cutoff, kc, probabilities, remaining):
    targets = set(goal.targets)
    prefix = [o for o in history if o.step < cutoff]
    rows = []
    for q in candidates:
        ks = {e.target for e in graph.edges if e.source == q and e.relation == Relation.ASSESSES}
        cs = {e.target for e in graph.edges if e.source == q and e.relation == Relation.REQUIRES
              and e.provenance == "direct_task_evidence:supports"}
        known = [kc[k] for k in ks if k in kc]
        prior = [o for o in prefix if o.question == q]
        prereqs = {e.source for e in graph.edges if e.target in ks and e.relation == Relation.PREREQUISITE_OF}
        rows.append([float(probabilities[q]), sum(known)/len(known) if known else .5,
                     len(known)/max(1,len(ks)), len(ks & targets)/max(1,len(ks)),
                     float(len(cs & targets)), float(len(prereqs)),
                     float(len(prior)), float(sum(not o.correct for o in prior)),
                     remaining/goal.budget])
    return rows
