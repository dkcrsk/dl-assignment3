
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
    """Q4: no parameters. x: (batch, time, emb) -> (batch, time, emb).
    Weight matrix must be (batch, time, time), softmax over the last dim."""
    raise NotImplementedError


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


class AttentionClassifier(nn.Module):
    """Q4–Q9: token embedding (+ optional position embedding, Q8) -> attention/blocks
    -> global pool -> linear."""

    def __init__(self, vocab_size, numcls, emb=300, pool="select",
                 attention="simple", depth=1, max_len=256, pos_emb=False):
        super().__init__()
        ...

    def forward(self, x):          # x: (batch, time) long -> (batch, numcls)
        ...
