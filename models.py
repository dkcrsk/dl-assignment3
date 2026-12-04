
import torch
from torch import nn
import torch.nn.functional as F


class Baseline(nn.Module):
    #Q2-3

    def __init__(self, vocab_size, numcls, emb=300, pool="mean"):
        super().__init__()
        self.pool = pool
        self.embedding = nn.Embedding(vocab_size, emb)
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):                  
        x = self.embedding(x)              
        if self.pool == "mean":
            x = x.mean(dim=1)              
        elif self.pool == "max":
            x = x.max(dim=1).values       
        elif self.pool == "select":
            x = x[:, 0, :]                 
        return self.linear(x)


def simple_self_attention(x):
    # x: (batch, time, emb)
    raw_weights = torch.bmm(x, x.transpose(1, 2))   # (batch, time, time)
    weights = F.softmax(raw_weights, dim=2)         # each row sums to 1
    return torch.bmm(weights, x)                    # (batch, time, emb)


class SelfAttention(nn.Module):
    """Q6: multi-head self-attention with key/query/value projections and 1/sqrt(d) scaling.
    causal=True is used by Person C (Q11): mask weights above the diagonal with -inf."""

    def __init__(self, emb, heads=6, causal=False):
        super().__init__()
        assert emb % heads == 0, "emb must be divisible by heads"
        ...

    def forward(self, x):          # (batch, time, emb) -> (batch, time, emb)
        ...


class TransformerBlock(nn.Module):
    """Q9: attention + residual + layernorm + feedforward (4*emb hidden, ReLU) + residual
    + layernorm, with dropout."""

    def __init__(self, emb, heads=6, ff_mult=4, dropout=0.1, causal=False):
        super().__init__()
        ...

    def forward(self, x):          # (batch, time, emb) -> (batch, time, emb)
        ...


def global_pool(x, pool):
    # x: (batch, time, emb) -> (batch, emb)
    if pool == "mean":
        return x.mean(dim=1)
    if pool == "max":
        return x.max(dim=1).values
    if pool == "select":
        return x[:, 0, :]
    raise ValueError(f"unknown pool: {pool}")


class AttentionClassifier(nn.Module):
    #Q4-9

    def __init__(self, vocab_size, numcls, emb=300, pool="select",
                 attention="simple", depth=1, max_len=256, pos_emb=False):
        super().__init__()
        self.pool = pool
        self.attention = attention
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, emb)
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):                      # (batch, time) long
        x = x[:, :self.max_len]                # cut to at most max_len tokens
        x = self.embedding(x)                  # (batch, time, emb)
        if self.attention == "simple":
            x = simple_self_attention(x)       # (batch, time, emb)
        x = global_pool(x, self.pool)          # (batch, emb)
        return self.linear(x)                  # (batch, numcls)
