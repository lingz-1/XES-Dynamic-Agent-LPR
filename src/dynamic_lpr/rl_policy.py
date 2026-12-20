"""Variable-size candidate actor critic. Requires PyTorch."""
import torch
from torch import nn
from torch.distributions import Categorical

class GraphActorCritic(nn.Module):
    def __init__(self, feature_dim, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(),
                                     nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(hidden*2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, features, mask=None):
        # features: [batch, candidates, feature_dim]
        if features.ndim != 3 or features.shape[1] == 0:
            raise ValueError("Expected nonempty batched candidate features")
        if mask is None:
            mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
        if not mask.any(dim=1).all():
            raise ValueError("Every state needs an eligible action")
        h = self.encoder(features)
        pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        context = pooled.unsqueeze(1).expand_as(h)
        logits = self.actor(torch.cat([h, context], -1)).squeeze(-1)
        logits = logits.masked_fill(~mask, -torch.inf)
        return Categorical(logits=logits), self.critic(pooled).squeeze(-1)
