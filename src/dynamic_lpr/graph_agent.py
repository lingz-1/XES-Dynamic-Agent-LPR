"""Policy-driven graph construction with batched local tools."""
import time
from .graph_tools import Workspace

def construct(index, goal, policy, history=(), cutoff=0, kt=None,
              max_nodes=200, max_calls=30, phase="goal", seed=None, metadata=None, task_context=None):
    if phase not in ("goal","learner") or max_calls<1:
        raise ValueError("Invalid phase or call budget")
    ws=Workspace(index,goal,history if phase=="learner" else (),cutoff,max_nodes,metadata,kt if phase=="learner" else None)
    for args in seed or ():
        ws.expand(**args)
    trace=[]
    # Retain latest retrieval per query rather than replaying the full transcript.
    results={}
    for turn in range(max_calls):
        ctx={"task_context":task_context or {}, "phase":phase,
             "targets":sorted(ws.targets),"nodes":sorted(ws.keep),
             "target_metadata":[ws.describe(k) for k in sorted(ws.targets)],
             "trace":list(results.values())[-24:],
             "kt":{k:v for k,v in (kt or {}).items() if k in ws.keep} if phase=="learner" else {},
             "round":turn+1,"remaining_rounds":max_calls-turn-1}
        start=time.perf_counter()
        command=policy(ctx)
        api_seconds=time.perf_counter()-start
        commands=command.get("commands",[command])
        if not isinstance(commands,list) or not 1<=len(commands)<=20:
            raise ValueError("Expected 1-20 commands")
        for i,cmd in enumerate(commands):
            op=cmd["op"]
            args=cmd.get("args",{})
            start=time.perf_counter()
            if op=="finish":
                if i!=len(commands)-1: raise ValueError("finish must be last")
                trace.append({"op":op,"args":args,"round":turn+1,"api_seconds":api_seconds if i==0 else 0})
                return ws.graph(),trace
            try:
                if op=="batch":
                    raise ValueError("Use commands array instead")
                if op not in ("neighbors","expand","prune","evidence","describe","diagnose"):
                    raise ValueError("Unsupported tool")
                if phase=="goal" and op in ("evidence","diagnose"):
                    raise ValueError("Learner evidence unavailable in goal phase")
                result=getattr(ws,op)(**args)
            except (ValueError,TypeError,KeyError) as exc:
                result={"error":str(exc)}
            record={"op":op,"args":args,"result":result,"round":turn+1,
                    "api_seconds":api_seconds if i==0 else 0,"tool_seconds":time.perf_counter()-start}
            trace.append(record)
            results[(op,str(args))]=record
    raise RuntimeError("Graph policy exhausted call budget without finishing")
