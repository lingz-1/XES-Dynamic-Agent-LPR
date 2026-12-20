"""Summarize comparable rollout JSON files without asserting causal effects.

Example:
python -m dynamic_lpr.competency_discovery.compare_rollouts \
  artifacts/competency_discovery/rollout_no_regen.json \
  artifacts/competency_discovery/rollout_dynamic_threshold.json
"""
import argparse
import json
from pathlib import Path


def summarize(path):
    r=json.loads(Path(path).read_text(encoding="utf-8"))
    targets=r["evaluation_targets"]
    history=r.get("history",[])
    first_full=next((h["step"] for h in history
                     if all(float(h["target_state_after"][k])>=0.5 for k in targets)),None)
    return {"file":str(path),"task_id":r.get("task_id"),
            "targets":targets,"initial_ep":r.get("initial_ep"),
            "final_ep":r.get("final_ep"),"delta_ep":r.get("delta_ep"),
            "steps":r.get("steps_executed"),"first_ep_1_step":first_full,
            "mean_probability":r.get("final_target_mean_probability"),
            "attempted_regenerations":r.get("attempted_regenerations",0),
            "accepted_regenerations":r.get("accepted_regenerations",0),
            "feedback_rule":r.get("feedback_rule","threshold"),
            "seed":r.get("seed"),"trigger":r.get("trigger","legacy"),
            "questions":[h["question_id"] for h in history]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",type=Path,nargs="+")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    rows=[summarize(f) for f in a.files]
    reference=rows[0]
    warnings=[]
    for row in rows[1:]:
        if row["task_id"]!=reference["task_id"] or row["targets"]!=reference["targets"]:
            warnings.append("Nonidentical task or evaluation targets: "+row["file"])
        if row["feedback_rule"]!=reference["feedback_rule"] or row["seed"]!=reference["seed"]:
            warnings.append("Feedback rule or seed differs: "+row["file"])
    result={"runs":rows,"comparison_warnings":warnings,
            "interpretation":"KT simulator proxies only; regeneration changes candidate pools and Agent compute."}
    payload=json.dumps(result,ensure_ascii=False,indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(payload,encoding="utf-8")
    print(payload)


if __name__=="__main__":
    main()
