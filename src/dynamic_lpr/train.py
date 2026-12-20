"""Reusable training entry point with explicit environment factory."""
from pathlib import Path
import random
import torch
from .rl_policy import GraphActorCritic
from .rl_features import FEATURE_NAMES
from .ppo import collect, update

def train(env_factory, tasks, updates=20, episodes_per_update=8,
          device="cpu", seed=42, lr=3e-4, checkpoint=None):
    if not tasks or updates<1 or episodes_per_update<1:
        raise ValueError("Invalid training configuration")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = GraphActorCritic(len(FEATURE_NAMES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    reports = []
    for i in range(updates):
        trajectories = []
        metrics = []
        for _ in range(episodes_per_update):
            env = env_factory(rng.choice(tasks))
            trajectories.append(collect(env,model,device))
            metrics.append(dict(env.metrics))
        report = update(model,optimizer,trajectories)
        report.update(update=i+1, mean_proxy_return=sum(
            sum(t.reward for t in tr) for tr in trajectories)/len(trajectories))
        valid = [m["ep"] for m in metrics if m["ep"] is not None]
        report.update(ep=sum(valid)/len(valid) if valid else None,
                      valid_ep_episodes=len(valid),
                      initially_mastered_episodes=len(metrics)-len(valid),
                      initial_mastery=sum(m["initial_score"]/m["target_count"] for m in metrics)/len(metrics),
                      final_mastery=sum(m["target_mastery_rate"] for m in metrics)/len(metrics),
                      episode_metrics=metrics)
        reports.append(report)
        if checkpoint is not None:
            path = Path(checkpoint)
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix(path.suffix+".tmp")
            torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                        "features":FEATURE_NAMES,"seed":seed,"reports":reports},tmp)
            tmp.replace(path)
    return model,reports
