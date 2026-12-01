import torch
from torch import nn

class SpatialQKV(nn.Module):
    def __init__(self,input_dim,attention_dim=64):
        super().__init__()

        self.q_proj = nn.Linear(input_dim, attention_dim)
        self.k_proj = nn.Linear(input_dim,attention_dim)
        self.v_proj = nn.Linear(input_dim,attention_dim)

    def forward(self,x):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        return q,k,v


class SpatialSelfAttention(nn.Module):
    def __init__(self, input_dim, attention_dim,heads=1):
        super().__init__()

        self.qkv = SpatialQKV(input_dim, attention_dim)
        if attention_dim % heads != 0:
            raise ValueError(f"attention_dim {attention_dim} must be divisible by heads {heads}")

        self.heads = heads

    def forward(self, x):
        q,k,v = (t.unflatten(-1,(self.heads,-1)).transpose(-2,-3) for t in self.qkv(x))


        scores = q @ k.transpose(-2,-1)
        scores = scores / (q.shape[-1] ** 0.5)


        weights = torch.softmax(scores, dim = -1)

        output = (weights @ v).transpose(-2,-3).flatten(-2)

        return output, weights
