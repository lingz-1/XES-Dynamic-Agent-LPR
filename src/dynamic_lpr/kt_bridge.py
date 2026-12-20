"""Bridge to the existing frozen qDKT adapter, without copying weights."""
import sys
from pathlib import Path

def raw_id(value, prefix):
    if not value.startswith(prefix):
        raise ValueError("Unexpected ID namespace: " + value)
    return value[len(prefix):]

def load_qdkt(lpr_root, kt_root, device="cuda"):
    root = Path(lpr_root).resolve()
    sys.path.insert(0, str(root))
    from scripts.qdkt_adapter import load_adapter
    adapter, lock = load_adapter(Path(kt_root).resolve(),
                        root / "artifacts/tasks/v2_qdkt_window", device)
    return adapter

def initialize(adapter, history, cutoff):
    prefix = [o for o in history if o.step < cutoff]
    state = adapter.initialize([raw_id(o.question, "Q:") for o in prefix],
                               [int(o.correct) for o in prefix])
    return state

def snapshot(adapter, state):
    p = adapter.predict(state)
    kc = {"KC:" + str(k): float(v) for k, v in adapter.diagnose(p).items()
          if v is not None}
    return p, kc

def eligible_questions(adapter):
    return {"Q:" + str(q) for q in adapter.eligible}

def gains(adapter, state, p, targets, candidates):
    return dict(zip(candidates, adapter.counterfactual_gains(
        state, p, [raw_id(k, "KC:") for k in targets],
        [raw_id(q, "Q:") for q in candidates])))
