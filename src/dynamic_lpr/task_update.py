"""Event-triggered need refresh; thresholds are experimental, not educational facts."""
from dataclasses import dataclass
from .task_agent import construct_needs, materialize
from .task_evidence import rank_resources

@dataclass
class TaskController:
    index: object
    tasks: tuple
    policy: object
    metadata: dict
    eligible: set
    refresh_interval: int = 3
    mastery_threshold: float = .5
    max_nodes: int = 200
    max_calls: int = 4

    def __post_init__(self):
        if self.refresh_interval<1: raise ValueError("Invalid refresh interval")
        self.needs=[]
        self.last_kt={}
        self.last_refresh=None
        self.trace=[]

    def update(self,history,cutoff,kt,probabilities):
        anchors={k for t in self.tasks for k in t.targets}
        anchors.update(k for n in self.needs for k in n["anchors"] if k in kt)
        crossed=sorted(k for k in anchors if k in self.last_kt and k in kt
                       and (self.last_kt[k]>=self.mastery_threshold)!=(kt[k]>=self.mastery_threshold))
        reasons=[]
        if self.last_refresh is None: reasons.append("initial")
        elif cutoff-self.last_refresh>=self.refresh_interval: reasons.append("interval")
        if crossed: reasons.append("knowledge_threshold_crossing")
        if self.last_refresh is not None:
            diagnosed={q for n in self.needs if n["kind"]=="diagnosis" for q in n["candidate_questions"]}
            if any(self.last_refresh<=o.step<cutoff and o.question in diagnosed for o in history):
                reasons.append("diagnostic_feedback")
        if reasons:
            self.needs,raw=construct_needs(self.index,self.tasks,self.policy,history,cutoff,kt,
                                            self.eligible,self.metadata,self.max_calls,probabilities)
            self.last_refresh=cutoff
            self.trace.append({"cutoff":cutoff,"reasons":reasons,"crossed":crossed,"agent":raw})
        else:
            for n in self.needs:
                n["candidate_questions"]=rank_resources(self.index,n,history,cutoff,probabilities)
        self.last_kt=dict(kt)
        return materialize(self.index,self.tasks,self.needs,history,cutoff,self.max_nodes)
