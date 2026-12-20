"""Development rollout, not evidence of real learning or a trained policy."""
from .task_agent import construct_tasks
from .task_update import TaskController
from .kt_bridge import initialize, snapshot, eligible_questions, raw_id
from .history import Interaction
from .schema import Relation, Kind

def rollout(index,adapter,goal,policy,metadata,history,cutoff,max_nodes=200,max_calls=4,seed=42):
    import random
    from time import monotonic
    from tqdm import tqdm
    started=monotonic()
    print('Stage: constructing goal tasks...',flush=True)
    from dataclasses import asdict
    rng=random.Random(seed)
    tasks,goal_trace=construct_tasks(index,goal,policy,metadata,max_calls)
    controller=TaskController(index,tasks,policy,metadata,eligible_questions(adapter),max_nodes=max_nodes,max_calls=max_calls)
    history=list(o for o in history if o.step<cutoff)
    state=initialize(adapter,history,cutoff)
    tags={}
    for e in index.edges:
        if e.relation==Relation.ASSESSES: tags.setdefault(e.source,set()).add(e.target)
    steps=[]
    initial=None
    for step in tqdm(range(goal.budget),desc='Learning path',unit='step',dynamic_ncols=True):
        p,kc=snapshot(adapter,state)
        if initial is None: initial=dict(kc)
        values=p[0].cpu().tolist()
        probs={"Q:"+str(q):values[i] for q,i in adapter.mapping.items() if q in adapter.eligible}
        tqdm.write(f'Step {step+1}/{goal.budget}: updating task graph (elapsed {monotonic()-started:.1f}s)')
        graph=controller.update(history,cutoff+step,kc,probs)
        selected={n.id for n in graph.nodes if n.kind==Kind.QUESTION}
        options=[(n,q) for n in controller.needs for q in n["candidate_questions"] if q in selected]
        if not options: raise ValueError("No executable task actions")
        need,q=options[0]
        tqdm.write(f'Task {need["task_id"]} | {need["kind"]} | candidates={len(selected)} | refreshes={len(controller.trace)} | elapsed={monotonic()-started:.1f}s')
        response=int(rng.random()<probs[q])
        state=adapter.advance(state,raw_id(q,"Q:"),response)
        history.append(Interaction(q,tuple(sorted(tags.get(q,()))),bool(response),cutoff+step))
        _,after=snapshot(adapter,state)
        steps.append({"step":step,"task_id":need["task_id"],"kind":need["kind"],"question":q,
                      "probability":probs[q],"simulated_response":response,
                      "needs":[dict(n,candidate_questions=[x for x in n["candidate_questions"] if x in selected]) for n in controller.needs],
                      "candidate_questions":sorted(selected),"target_before":{k:kc.get(k) for k in goal.targets},
                      "target_after":{k:after.get(k) for k in goal.targets},
                      "refresh_count":len(controller.trace)})
    from src.evaluation.metrics import evaluate
    return {"tasks":[asdict(t) for t in tasks],"goal_trace":goal_trace,"refresh_trace":controller.trace,
            "steps":steps,"metrics":evaluate(initial,after,goal.targets),"seed":seed,
            "policy":"priority_then_rank","feedback":"seeded_bernoulli_KT"}
