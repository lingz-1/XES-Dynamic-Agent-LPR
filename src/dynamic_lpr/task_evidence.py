"""Evidence conditioned on target knowledge; not a causal competency estimate."""
from .schema import Relation

def conditioned(index,task,history,cutoff):
    targets=set(task.targets)
    result={}
    for c in task.competencies:
        questions={e.source for e in index.incoming[c] if e.relation==Relation.REQUIRES}
        rows=[o for o in history if o.step<cutoff and targets.intersection(o.kcs)]
        matched=[o for o in rows if o.question in questions]
        other=[o for o in rows if o.question not in questions]
        def stats(rs):
            return {"count":len(rs),"errors":sum(not o.correct for o in rs),
                    "distinct_questions":len({o.question for o in rs})}
        result[c]={"annotated":stats(matched),"other":stats(other),
                   "limitation":"Other means not annotated for this competency; not evidence of absence. Difficulty uncontrolled."}
    return result

def rank_resources(index,need,history,cutoff,probabilities):
    """Diagnostic heuristic: uncertain response, fewer confounding tags, novelty."""
    attempts={}
    for o in history:
        if o.step<cutoff: attempts[o.question]=attempts.get(o.question,0)+1
    candidates=need["candidate_questions"]
    tags={q:0 for q in candidates}
    for e in index.edges:
        if e.source in tags and e.relation in (Relation.ASSESSES,Relation.REQUIRES):
            tags[e.source]+=1
    def score(q):
        p=probabilities.get(q)
        if p is None: return (-1,0,0,q)
        uncertainty=4*p*(1-p)
        novelty=1/(1+attempts.get(q,0))
        if need["kind"]=="diagnosis":
            return (-uncertainty/max(1,tags[q]),-novelty,0,q)
        return (-novelty,-uncertainty,0,q)
    # Missing predictions go last.
    return sorted(candidates,key=lambda q:(q not in probabilities,score(q)))
