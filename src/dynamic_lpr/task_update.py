"""Event-triggered need refresh; thresholds are experimental, not educational facts."""
from dataclasses import dataclass
from .task_agent import construct_needs, materialize
from .task_evidence import rank_resources
from .task_structure import activate

@dataclass
class TaskController:
    index: object
    tasks: tuple
    policy: object
    metadata: dict
    eligible: set
    refresh_interval: int = 3
    mastery_threshold: float = .5
    hysteresis: float = .05
    min_refresh_interval: int = 2
    max_nodes: int = 200
    max_calls: int = 4

    def __post_init__(self):
        if self.refresh_interval<1: raise ValueError("Invalid refresh interval")
        self.needs=[]
        self.last_kt={}
        self.last_refresh=None
        self.trace=[]
        self.bands={}
        self.pending=set()

    def update(self,history,cutoff,kt,probabilities,previous_kind=None):
        anchors={k for t in self.tasks for k in t.targets}
        anchors.update(k for n in self.needs for k in n["anchors"] if k in kt)
        for k in anchors:
            v=kt.get(k)
            if v is None: continue
            old=self.bands.get(k)
            new=1 if v>=self.mastery_threshold+self.hysteresis else (-1 if v<=self.mastery_threshold-self.hysteresis else old)
            if old is not None and new!=old: self.pending.add(k)
            self.bands[k]=new
        crossed=sorted(self.pending)
        reasons=[]
        if self.last_refresh is None: reasons.append("initial")
        elif cutoff-self.last_refresh>=self.min_refresh_interval:
            if cutoff-self.last_refresh>=self.refresh_interval: reasons.append("interval")
            if crossed: reasons.append("knowledge_band_crossing")
            if previous_kind=="diagnosis": reasons.append("diagnostic_feedback")
        if previous_kind=="diagnosis": self.pending_diagnosis=True
        if self.last_refresh is not None and cutoff-self.last_refresh>=self.min_refresh_interval and getattr(self,"pending_diagnosis",False) and "diagnostic_feedback" not in reasons:
            reasons.append("diagnostic_feedback")
        if reasons:
            try:
                self.needs,raw=construct_needs(self.index,self.tasks,self.policy,history,cutoff,kt,
                                                self.eligible,self.metadata,self.max_calls,probabilities)
            except ValueError as exc:
                if not self.needs: raise
                self.trace.append({"cutoff":cutoff,"reasons":reasons,"crossed":crossed,"status":"fallback_previous_needs","error":str(exc),"agent":getattr(exc,"agent_trace",[])})
                print(f'Graph refresh failed at {cutoff}: {exc}; retaining validated needs',flush=True)
            else:
                self.trace.append({"cutoff":cutoff,"reasons":reasons,"crossed":crossed,"status":"success","agent":raw})
                print(f'Graph refresh at {cutoff}: {reasons}',flush=True)
            self.last_refresh=cutoff
            self.pending.clear()
            self.pending_diagnosis=False
        self.needs=activate(self.index,self.tasks,self.needs,history,cutoff,kt,self.eligible)
        for n in self.needs:
            n["candidate_questions"]=rank_resources(self.index,n,history,cutoff,probabilities)
        self.last_kt=dict(kt)
        return materialize(self.index,self.tasks,self.needs,history,cutoff,self.max_nodes)
