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
    task_counts={t.id:0 for t in tasks}
    question_counts={}
    task_map={t.id:t for t in tasks}
    previous_kind=None
    for step in tqdm(range(goal.budget),desc='Learning path',unit='step',dynamic_ncols=True):
        p,kc=snapshot(adapter,state)
        if initial is None: initial=dict(kc)
        values=p[0].cpu().tolist()
        probs={"Q:"+str(q):values[i] for q,i in adapter.mapping.items() if q in adapter.eligible}
        tqdm.write(f'Step {step+1}/{goal.budget}: updating task graph (elapsed {monotonic()-started:.1f}s)')
        graph=controller.update(history,cutoff+step,kc,probs,previous_kind=previous_kind)
        selected={n.id for n in graph.nodes if n.kind==Kind.QUESTION}
        options=[(n,q) for n in controller.needs for q in n["candidate_questions"] if q in selected]
        if not options: raise ValueError("No executable task actions")
        # Transparent development heuristic; not a learned value function.
        def task_score(n):
            t=task_map[n["task_id"]]
            gap=sum(max(0.,.5-kc[k]) for k in t.targets if kc.get(k) is not None)/max(1,len(t.targets))
            return n["priority"]/3+2*gap+.5/(1+task_counts[t.id])
        available=[n for n in controller.needs if any(q in selected for q in n["candidate_questions"])]
        need=max(available,key=task_score)
        candidates=[q for q in need["candidate_questions"] if q in selected]
        q=min(candidates,key=lambda q:question_counts.get(q,0))
        scores={n["task_id"]+"|"+n["kind"]+"|"+",".join(n["anchors"]):task_score(n) for n in available}
        task_counts[need["task_id"]]+=1
        question_counts[q]=question_counts.get(q,0)+1
        previous_kind=need["kind"]
        tqdm.write(f'Task {need["task_id"]} | {need["kind"]} | candidates={len(selected)} | refreshes={len(controller.trace)} | elapsed={monotonic()-started:.1f}s')
        response=int(rng.random()<probs[q])
        state=adapter.advance(state,raw_id(q,"Q:"),response)
        history.append(Interaction(q,tuple(sorted(tags.get(q,()))),bool(response),cutoff+step))
        _,after=snapshot(adapter,state)
        steps.append({"step":step,"task_id":need["task_id"],"kind":need["kind"],"question":q,
                      "task_scores":scores,"task_visits":dict(task_counts),"probability":probs[q],"simulated_response":response,
                      "needs":[dict(n,candidate_questions=[x for x in n["candidate_questions"] if x in selected]) for n in controller.needs],
                      "candidate_questions":sorted(selected),"target_before":{k:kc.get(k) for k in goal.targets},
                      "target_after":{k:after.get(k) for k in goal.targets},
                      "refresh_count":len(controller.trace)})
    from src.evaluation.metrics import evaluate
    return {"tasks":[asdict(t) for t in tasks],"goal_trace":goal_trace,"refresh_trace":controller.trace,
            "steps":steps,"metrics":evaluate(initial,after,goal.targets),"seed":seed,
            "task_visits":task_counts,"unique_questions":len(question_counts),"policy":"priority_gap_visit_heuristic","feedback":"seeded_bernoulli_KT"}
