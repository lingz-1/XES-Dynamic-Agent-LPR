"""Model-sensitive decision rules; disagreement is not ground-truth risk."""
import math

def rank_actions(model_gains, mode="minimum", penalty=1.0):
    if not model_gains or penalty < 0 or not math.isfinite(penalty):
        raise ValueError("Invalid configuration")
    keys = set(model_gains[0])
    if not keys or any(set(g) != keys for g in model_gains):
        raise ValueError("Models must score identical nonempty candidates")
    if mode not in ("primary", "mean", "minimum", "penalized"):
        raise ValueError("Unknown rule")
    scores = {}
    for q in keys:
        v = [float(g[q]) for g in model_gains]
        if not all(math.isfinite(x) for x in v):
            raise ValueError("Nonfinite gain")
        mean = sum(v)/len(v)
        spread = max(v)-min(v)
        scores[q] = {"primary": v[0], "mean": mean, "minimum": min(v),
                     "penalized": mean-penalty*spread}[mode]
    return sorted(scores, key=lambda q: (-scores[q], q))
