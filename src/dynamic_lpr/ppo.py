"""Small episodic PPO trainer for variable candidate sets."""
from dataclasses import dataclass
import torch

@dataclass
class Transition:
    features: torch.Tensor
    action: int
    log_prob: float
    value: float
    reward: float
    done: bool

def collect(env, model, device="cpu"):
    obs = env.reset()
    trajectory = []
    while True:
        x = torch.as_tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            dist, value = model(x.unsqueeze(0))
            action = dist.sample()
            log_prob = dist.log_prob(action)
        obs, reward, done, _ = env.step(int(action.item()))
        trajectory.append(Transition(x.detach(), int(action.item()),
                                     float(log_prob.item()), float(value.item()),
                                     float(reward), done))
        if done:
            return trajectory

def update(model, optimizer, trajectories, gamma=.99, lam=.95,
           clip=.2, epochs=4, value_coef=.5, entropy_coef=.01):
    samples, advantages, returns = [], [], []
    for trajectory in trajectories:
        if not trajectory or not trajectory[-1].done:
            raise ValueError("Complete episodes required")
        gae, next_value = 0., 0.
        local = []
        for t in reversed(trajectory):
            continuation = 1.-float(t.done)
            delta = t.reward+gamma*next_value*continuation-t.value
            gae = delta+gamma*lam*continuation*gae
            local.append((t,gae,gae+t.value))
            next_value = t.value
        for t,a,r in reversed(local):
            samples.append(t); advantages.append(a); returns.append(r)
    if not samples:
        raise ValueError("Empty PPO batch")
    device = samples[0].features.device
    adv = torch.tensor(advantages,device=device)
    adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    targets = torch.tensor(returns,device=device)
    old = torch.tensor([s.log_prob for s in samples],device=device)
    actions = torch.tensor([s.action for s in samples],device=device)
    width = max(s.features.shape[0] for s in samples)
    x = samples[0].features.new_zeros((len(samples),width,samples[0].features.shape[-1]))
    mask = torch.zeros((len(samples),width),dtype=torch.bool,device=device)
    for i,s in enumerate(samples):
        n = s.features.shape[0]
        x[i,:n] = s.features
        mask[i,:n] = True
    for _ in range(epochs):
        dist, values = model(x,mask)
        ratio = (dist.log_prob(actions)-old).exp()
        actor = -torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv).mean()
        critic = (values-targets).square().mean()
        entropy = dist.entropy().mean()
        loss = actor+value_coef*critic-entropy_coef*entropy
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
        optimizer.step()
    return {"loss":float(loss.detach()),"actor":float(actor.detach()),
            "critic":float(critic.detach()),"entropy":float(entropy.detach()),
            "transitions":len(samples)}
